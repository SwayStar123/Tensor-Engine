"""The pool's values and logits read through fresh Gaussian maps of one input at logit RMS > 0 (`pool._shared_input`):
the certified moments (`gram_softmax`: P476's reduction, P475's certificate), their Stein tables and zero-logit limits,
the first-step gains against execution (`validate.measure_first_step`, float64, hashed seeds) and the refusals."""
import dataclasses
import functools
import itertools
import math

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, derive_for
from tensor_engine.defn import memo
from tensor_engine.errors import FirstStepRefused
from tensor_engine.gram_softmax import moment, stein
from tensor_engine.primitives import pool as pool_module
from tensor_engine.primitives.gaussian_input import covariance_moments
from tensor_engine.step_constants import Coupling, Stat, _total
from tensor_engine.validate import measure_first_step
from tests.first_step_graphs import BASE, BATCH, SEQ, pool_graph
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict

SEED_BLOCK = 23                     # `hashed_seeds` block of this file
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
# allowances on top of the seeds' k SE (`assert_gains_within`). Adam: the budget master applied to this shared pool graph
# (9c0bad2d9c^:tests/test_first_step_pool.py, `BUDGETS[opt, True]`), inherited, not computed: the sign step's
# E ||G||_1 reads W_z's coupled gradient at one use's kurtosis (measured 6.0-6.7), about 10 points of W_z's 1.09-1.14;
# the rest is open, and K = 3's 1.14 passes only on this allowance plus k SE (findings 2026-12-13). SGD: at READOUT
# K = 2 reads 0.995-1.005, K = 3 0.974-0.991 (960 seeds, SE 0.01; findings 2026-12-13); its allowance must exceed its
# seeds' k SE (0.03, 0.039)
BUDGETS = {("adam", False): 0.12, ("adam", True): 0.12, ("sgd", False): 0.03, ("sgd", True): 0.04}   # (optimizer, chain)
SEEDS = {"adam": 120, "sgd": 960}
RMS = (0.5, 1.0, 2.0)
BASES = {False: BASE, True: dict(BASE, d1=16)}    # chain widths (16, 32) and, through W_a, (16, 16, 32)
# a readout this small keeps the bound on the target mean's coherent part under 5 % (`coupled_population`: 0.33-0.70
# at 0.05); at the default readout the refusal holds (findings 2026-12-13)
READOUT = 0.01


def _graph(rms: float, chain: bool = False, readout: float | None = READOUT, **kw):
    """`pool_graph`'s values and logits of h (blocks of 4), the logits at RMS ``rms``, read out at ``readout`` (None:
    the default readout)."""
    g = pool_graph(shared=True, chain=chain, **kw)
    g.tensors["pooled"].producer.inputs[1].producer.attrs["base_factor"] = rms
    if readout is not None:
        g.tensors["W_out"].producer.attrs["base_factor"] = readout
    return g


@functools.cache
def _measured(optimizer: str, rms: float, chain: bool = False):
    g = _graph(rms, chain)
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    with memo.scope():       # the seeds share one graph and derivation
        return [measure_first_step(g, OPTIMIZERS[optimizer], BASES[chain], {}, batch=BATCH, seq=SEQ, seed=s,
                                   derivation=derivation, groups={"all": list(g.params)})
                for s in hashed_seeds(SEEDS[optimizer], SEED_BLOCK)]


def _symmetric(table: dict, p: np.ndarray) -> float:
    """A canonical-monomial table {partition: coefficient} as the symmetric polynomial's value at ``p``."""
    def monomial(lam):
        repeats = math.prod(math.factorial(lam.count(x)) for x in set(lam))
        return sum(math.prod(p[i] ** e for i, e in zip(idx, lam))
                   for idx in itertools.permutations(range(len(p)), len(lam))) / repeats
    return sum(float(c) * monomial(lam) for lam, c in table.items())


def test_the_stein_tables_are_p476s_power_sum_forms_and_keep_the_two_slot_identities():
    """`stein`'s E_a f(a, p) as powers of t (Gaussian integration by parts) against P476's refereed power-sum forms
    (P_k = sum p^k), at a point of the simplex; at m = 2, R = A T and U = T^2 sample by sample, so their tables agree."""
    p = np.random.default_rng(0).dirichlet(np.ones(5))
    P2, P3, P4, P5 = ((p ** k).sum() for k in (2, 3, 4, 5))
    forms = {"b2": {0: P2, 2: 1 - P2 - 6 * P3 + 6 * P2 ** 2}, "Z": {1: P2 - 4 * P3 + 3 * P2 ** 2},
             "bA": {1: 1 - 10 * P3 + 9 * P2 ** 2, 3: 78 * P4 - 14 * P3 - P2 + 9 * P2 ** 2 - 132 * P2 * P3 + 60 * P2 ** 3},
             "Pb2": {0: P2 ** 2, 2: P2 + 4 * P3 + 8 * P4 - 5 * P2 ** 2 - 28 * P2 * P3 + 20 * P2 ** 3},
             "b4": {0: 3 * P2 ** 2, 2: 6 * P2 + 24 * P3 + 48 * P4 - 30 * P2 ** 2 - 168 * P2 * P3 + 120 * P2 ** 3,
                    4: (1 + 2 * P2 - 4 * P3 - 114 * P4 - 500 * P5 + 3 * P2 ** 2 + 232 * P2 * P3 + 1280 * P2 * P4
                        + 540 * P3 ** 2 - 120 * P2 ** 3 - 2160 * P2 ** 2 * P3 + 840 * P2 ** 4)},
             "P": {0: P2}, "P2": {0: P2 ** 2}}
    for name, form in forms.items():
        assert stein(name).keys() == form.keys(), name
        for k, value in form.items():
            assert _symmetric(stein(name)[k], p) == pytest.approx(value, rel=1e-12, abs=1e-12), (name, k)
    pair = np.array([0.3, 0.7])
    for left, right in (("R", "AT"), ("U", "T2")):
        for k in stein(left).keys() | stein(right).keys():
            assert _symmetric(stein(left).get(k, {}), pair) == pytest.approx(_symmetric(stein(right).get(k, {}), pair),
                                                                              rel=1e-12, abs=1e-12), (left, k)


@pytest.mark.parametrize("m,widths", [(2, (4,)), (4, (16, 32)), (16, (64, 8, 4))])
def test_the_certified_moments_at_vanishing_logits_hold_their_wishart_limits(m, widths):
    """At sigma = 2^-40 (uniform weights) each enclosure holds P476 (34)-(35): E p^T C p = 1 / m, E_l = w_l / m (maps),
    E (p^T C p)^2 = prod (1 + 2 / w) / m^2, and E tr(J C J C) over tr(J^2) = (m - 1) / m^2 the pool's zero-logit factor
    a + b m (`covariance_moments`)."""
    a, b = covariance_moments(widths)
    limits = {"V": 1 / m, "W": math.prod(1 + 2 / w for w in widths) / m ** 2, "Q": (a + b * m) * (m - 1) / m ** 2,
              **{f"E{l}": w / m for l, w in enumerate(widths, 1) if l > 1}}
    for name, limit in limits.items():
        low, high = moment(name, m, widths, 2.0 ** -40)
        assert low <= limit <= high, name
        assert high - low <= 1e-8 * low, name


@pytest.mark.parametrize("rms", RMS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_maps_of_one_input_at_random_logits_match_the_executed_first_step(optimizer, rms):
    """Every parameter's gain within its budget: W_z from E tr(J C J C), W_v and W_out from E p^T C p, W_in from its
    map energy (`pool._shared_input`)."""
    sc = predict(_graph(rms), OPTIMIZERS[optimizer], BASES[False], {}, BATCH, SEQ)
    assert pool_module.POOLED_SHARED_INPUT in sc.stated
    assert_gains_within(sc, _measured(optimizer, rms), lambda key: True, lambda key: BUDGETS[optimizer, False])


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_a_three_width_chain_passes_each_map_its_energy(optimizer):
    """h = W_in W_a x: W_in and W_a read E_3 / w_3 and E_2 / w_2 through `Coupling.below` (h's two paths merged, then
    W_in's one), every gain within its budget."""
    sc = predict(_graph(1.0, chain=True), OPTIMIZERS[optimizer], BASES[True], {}, BATCH, SEQ)
    assert_gains_within(sc, _measured(optimizer, 1.0, True), lambda key: True, lambda key: BUDGETS[optimizer, True])


def test_the_gain_gate_catches_the_chain_maps_read_independent(monkeypatch):
    """Mutant: every `Coupling.below` energy 1 (W_in 14 %, W_a 8 % low here): SGD's gains leave their band."""
    shared_input = pool_module._shared_input

    def independent(coupling):
        return dataclasses.replace(coupling, below=tuple((t, 1.0, paths) for t, _, paths in coupling.below))

    def mutant(*args):
        shared = shared_input(*args)
        return dataclasses.replace(shared, logits=independent(shared.logits), values=independent(shared.values))
    monkeypatch.setattr(pool_module, "_shared_input", mutant)
    with pytest.raises(AssertionError) as caught:
        assert_gains_within(predict(_graph(1.0, chain=True), SGD, BASES[True], {}, BATCH, SEQ),
                            _measured("sgd", 1.0, True), lambda key: key in {("W_in", 0), ("W_a", 0)},
                            lambda key: BUDGETS["sgd", True])
    assert "('W_in', 0), 'off'" in str(caught.value) and "('W_a', 0), 'off'" in str(caught.value)


@pytest.mark.parametrize("chain", (False, True))
def test_random_logits_at_the_default_readout_are_refused(chain):
    """At the default readout (logit RMS 0.65-0.67) the loss gradient's target mean follows the pooled input: over 64
    uses its coherent part (measured 0.9-5.9 % of each map's gradient energy with widths (16, 32), 5.4-8.3 % with
    (16, 16, 32); findings 2026-12-13) is not derived (`coupled_population`)."""
    with pytest.raises(FirstStepRefused, match="coupled to its input whose loss gradient's target mean"):
        predict(_graph(1.0, chain, readout=None), SGD, BASES[chain], {}, BATCH, SEQ)


@pytest.mark.parametrize("rms", RMS)
def test_the_output_reads_the_chain_s_power_and_kurtosis_over_uncorrelated_rows(rms):
    """The pooled output's mean square is the values' times E p^T C p, its kurtosis 3 E (p^T C p)^2 / (E p^T C p)^2,
    and its rows uncorrelated within and across sequences, so no correlation is normalised by the independent power."""
    sc = predict(_graph(rms), SGD, BASE, {}, BATCH, SEQ)
    out, values = sc.forward["pooled"][0], sc.forward["W_v"][0]
    power, square = (sum(moment(name, 4, (16, 32), rms)) / 2 for name in ("V", "W"))
    assert out.rms ** 2 == pytest.approx(values.rms ** 2 * power, rel=1e-9)
    assert out.kurt == pytest.approx(3 * square / power ** 2, rel=1e-9)
    assert np.array_equal(out.uses.within, np.eye(len(out.uses.within))) and out.rho_across == 0


def test_a_merge_takes_one_coupling_over_exactly_the_paths_it_sums():
    """`_total`: two paths carrying one coupling of their sum merge with it; a lone such path, or two couplings, refuse."""
    coupling = Coupling(None, 1.2, (), 2)
    assert _total([Stat(1.0, coupled=coupling), Stat(1.0, coupled=coupling)]).coupled == coupling
    for parts in ([Stat(1.0, coupled=coupling), Stat(0.0, coupled=coupling)],
                  [Stat(1.0, coupled=coupling), Stat(1.0, coupled=dataclasses.replace(coupling, energy=1.3))]):
        with pytest.raises(FirstStepRefused, match="not exactly the paths its coupling sums"):
            _total(parts)


@pytest.mark.parametrize("rms", RMS)
def test_the_gain_gate_catches_the_logit_map_energy_factor_read_as_one(monkeypatch, rms):
    """Mutant: the independent maps' factor 1 (14-32 % low here); SGD's gain is linear in it (Adam's reads its root,
    within its budget)."""
    shared_input = pool_module._shared_input

    def mutant(*args):
        shared = shared_input(*args)
        return dataclasses.replace(shared, logits=dataclasses.replace(shared.logits, energy=1.0))
    monkeypatch.setattr(pool_module, "_shared_input", mutant)
    with pytest.raises(AssertionError, match=r"\('W_z', 0\), 'off'"):
        assert_gains_within(predict(_graph(rms), SGD, BASES[False], {}, BATCH, SEQ), _measured("sgd", rms),
                            lambda key: key == ("W_z", 0), lambda key: BUDGETS["sgd", False])


@pytest.mark.parametrize("rms", (1.0, 2.0))
def test_the_gain_gate_catches_the_value_readings_at_independent_logits(monkeypatch, rms):
    """Mutant: the value map's factor 1 and the output's independent power (E p^T p, 8 % below E p^T C p here): SGD's
    W_v and W_out gains, linear in them, leave their budget."""
    shared_input = pool_module._shared_input

    def mutant(*args):
        shared = shared_input(*args)
        return dataclasses.replace(shared, values=dataclasses.replace(shared.values, energy=1.0), power=None, kurt=None)
    monkeypatch.setattr(pool_module, "_shared_input", mutant)
    with pytest.raises(AssertionError) as caught:
        assert_gains_within(predict(_graph(rms), SGD, BASES[False], {}, BATCH, SEQ), _measured("sgd", rms),
                            lambda key: key in {("W_v", 0), ("W_out", 0)}, lambda key: BUDGETS["sgd", False])
    assert "('W_v', 0), 'off'" in str(caught.value) and "('W_out', 0), 'off'" in str(caught.value)


@pytest.mark.parametrize("graph,base,refusal", [
    (lambda: _graph(1.0, overlap=True), BASE, "the overlap pools two channel halves"),
    (lambda: _graph(1.0), dict(BASE, feats=2), r"chain widths \(2, 32\) outside"),
    (lambda: _graph(1.0), dict(BASE, d=128), r"chain widths \(16, 128\) outside"),
    (lambda: _graph(1.0), dict(BASE, block=32), "32 slots, beyond"),
    (lambda: _graph(5.0), BASE, "logit RMS 5 outside"),
], ids=["overlap", "narrow_source", "wide_map", "slots", "rms"])
def test_random_shared_logits_outside_the_certificate_are_refused(graph, base, refusal):
    with pytest.raises(FirstStepRefused, match=refusal):
        predict(graph(), SGD, base, {}, BATCH, max(SEQ, base["block"]))
