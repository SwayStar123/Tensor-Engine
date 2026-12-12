"""The pool's values and logits read through fresh Gaussian maps of one input at logit RMS > 0: the logit map's energy
factor (`pool._shared_input`) from the certified E tr(J C J C) (`gram_softmax`), its zero-logit limit, its first-step
gains against execution (`validate.measure_first_step`, float64, hashed seeds) and its refusals."""
import functools

import pytest

from tensor_engine import ADAM, SGD, derive_for
from tensor_engine.errors import FirstStepRefused
from tensor_engine.gram_softmax import energy
from tensor_engine.primitives import pool as pool_module
from tensor_engine.primitives.gaussian_input import covariance_moments
from tensor_engine.step_constants import Coupling
from tensor_engine.validate import measure_first_step
from tests.first_step_graphs import BASE, BATCH, SEQ, pool_graph
from tests.known_misses import listed
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict

SEED_BLOCK = 23                     # `hashed_seeds` block of this file
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
# the gain budgets of the zero-logit shared pool (findings 2026-11-12): Adam's Gamma root at one use's kurtosis and the
# sign step's Jensen gap; SGD's not-derived W_v / W_in / W_out readings; SGD's 480 seeds resolve its 0.09
BUDGETS, SEEDS = {"adam": 0.12, "sgd": 0.09}, {"adam": 120, "sgd": 480}
RMS = (0.5, 1.0, 2.0)


def _graph(rms: float, **kw):
    """`pool_graph`'s values and logits of h = W_in x (widths 16, 32; blocks of 4), the logits at RMS ``rms``."""
    g = pool_graph(shared=True, **kw)
    g.tensors["pooled"].producer.inputs[1].producer.attrs["base_factor"] = rms
    return g


@functools.cache
def _measured(optimizer: str, rms: float):
    g = _graph(rms)
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], BASE, {}, batch=BATCH, seq=SEQ, seed=s, derivation=derivation,
                               groups={"all": list(g.params)}) for s in hashed_seeds(SEEDS[optimizer], SEED_BLOCK)]


@pytest.mark.parametrize("m,widths", [(2, (4,)), (4, (16, 32)), (16, (64, 8, 4))])
def test_the_certified_energy_at_vanishing_logits_holds_the_zero_logit_factor(m, widths):
    """E tr(J C J C) at sigma = 2^-40 over tr(J^2) = (m - 1) / m^2 encloses the zero-logit factor a + b m
    (`covariance_moments`): the reduction's coefficients and the pool's two readings agree."""
    low, high = energy(m, widths, 2.0 ** -40)
    a, b = covariance_moments(widths)
    assert low * m ** 2 / (m - 1) <= a + b * m <= high * m ** 2 / (m - 1)
    assert high - low <= 1e-9 * low


@pytest.mark.parametrize("rms", RMS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_maps_of_one_input_at_random_logits_match_the_executed_first_step(optimizer, rms):
    """Every parameter's gain within its budget; SGD's value and output readings at independent logits
    (`POOLED_SHARED_INPUT`) are listed misses."""
    sc = predict(_graph(rms), OPTIMIZERS[optimizer], BASE, {}, BATCH, SEQ)
    assert pool_module.POOLED_SHARED_INPUT in sc.stated
    gaps = {key for opt, r, key in listed("pool shared gram gain gaps") if (opt, r) == (optimizer, rms)}
    assert_gains_within(sc, _measured(optimizer, rms), lambda key: True, lambda key: BUDGETS[optimizer], gaps)


@pytest.mark.parametrize("rms", RMS)
def test_the_gain_gate_catches_the_logit_map_energy_factor_read_as_one(monkeypatch, rms):
    """Mutant: the independent maps' factor 1 (14-32 % low here); SGD's gain is linear in it (Adam's reads its root,
    within its budget)."""
    shared_input = pool_module._shared_input
    monkeypatch.setattr(pool_module, "_shared_input", lambda *args: Coupling(shared_input(*args).input, 1.0))
    with pytest.raises(AssertionError, match=r"\('W_z', 0\), 'off'"):
        assert_gains_within(predict(_graph(rms), SGD, BASE, {}, BATCH, SEQ), _measured("sgd", rms),
                            lambda key: key == ("W_z", 0), lambda key: BUDGETS["sgd"])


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
