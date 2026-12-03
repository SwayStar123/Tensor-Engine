"""`Pool.first_step` against the executed path: first-step gains (`validate.measure_first_step`, float64, hashed seeds)
and the logits' and values' backward signals (`validate.measure_signals_batched`) of a pool read out at the T / r
pooled positions, plain, overlapped and with a positional bias, at random and at zero logits.

The values and the logits are maps of independent inputs, or (``shared``) maps of one input h = W_in x, whose logit
map's gradient energy carries the derived factor F (`pool._shared_input`).
"""
from tensor_engine.objectives import CROSS_ENTROPY
import functools
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.graph import DENSE
from tensor_engine.primitives import pool as pool_module
from tensor_engine.primitives import softmax
from tensor_engine.errors import FirstStepRefused, QuadratureRefused
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.norm import Norm
from tensor_engine.softmax_moments import PowerSums, Row, set_partitions
from tensor_engine.step_constants import GAUSSIAN_ROWS, Coupling, Stat, _total, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import measure_first_step, measure_signals_batched
from tests import bands
from tests.known_misses import listed
from tests.step_constants_cases import assert_gains_within, hashed_seeds, norm_sds, predict, sampling_sds

BASE = {"feats": 16, "d": 32, "d2": 64, "block": 4, "classes": 8}
BATCH, SEQ = 4, 16                  # four blocks of four positions
SEED_BLOCK = 11                     # `hashed_seeds` block of this file
# the model error of a gain (achieved: the measured predicted / executed range). Adam: `expected_l1`'s Gamma root
# reads one use's kurtosis while a block's r uses share one signal (+5 to +8%, findings 2026-11-12; achieved 0.99-1.08);
# with a shared input times the sign step's Jensen gap over the entries' unequal shares (+3.4%, numpy: 1.08 x 1.034 =
# 1.117; achieved 1.00-1.13). SGD: an exact second moment, yet W_v, W_in and W_out read 0.92-0.96 (not derived; achieved
# 0.94-1.02, shared 0.92-1.02; shared at random logits on the overlapping biased pool 0.80-0.83, listed gaps); its 0.09
# is that and the 120 seeds' resolution floor (2.6 se of up to 0.033)
BUDGETS = {("adam", False): 0.08, ("adam", True): 0.12, ("sgd", False): 0.09, ("sgd", True): 0.09}
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
GROUPS = {"pool": ("W_v", "W_z", "pooled_bias"), "readout": ("W_out",)}
# (overlap, bias, zero logits)
VARIANTS = {"plain": (False, False, False), "uniform": (False, False, True), "overlap bias": (True, True, False),
            "uniform overlap bias": (True, True, True)}


def gamma(n):
    """Higham's gamma_n: the relative error of n rounded operations on one path (3.5)."""
    unit = np.finfo(float).eps / 2
    return n * unit / (1 - n * unit)


def pool_graph(overlap=False, bias=False, zero_logits=False, shared=False, random_bias=False):
    """x -> W_in -> W_v (values) and x_z -> W_z (logits) pooled over blocks of r, read out by W_out at the pooled
    positions; ``shared``: both maps read W_in's output h ("norm": both read its RMS norm)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W_in")
    if shared == "norm":
        h = g.norm(h, "t", gain=False)
    source = h if shared else g.input("x_z", d, encoding=DENSE)
    wide = g.dim("d2", width=1) if overlap else d
    values, logits = g.linear(h, wide, "W_v"), g.linear(source, wide, "W_z", zero_init=zero_logits)
    pooled = g.pool(values, logits, g.dim("block"), "pooled", overlap=overlap, out=(d,), bias=bias,
                    zero_init=not random_bias)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


@functools.cache
def measured(optimizer, variant, seeds=120, shared=False, block=BASE["block"]):
    g = pool_graph(*VARIANTS[variant], shared=shared)
    base = dict(BASE, block=block)
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], base, {}, batch=BATCH, seq=SEQ, seed=s,
                               derivation=derivation, groups={"all": list(g.params)})
            for s in hashed_seeds(seeds, SEED_BLOCK)]


def predicted(optimizer, variant, shared=False, block=BASE["block"]):
    return predict(pool_graph(*VARIANTS[variant], shared=shared), OPTIMIZERS[optimizer], dict(BASE, block=block), {},
                   BATCH, SEQ)


def budget(optimizer, shared=False):
    return lambda key: BUDGETS[optimizer, shared]


def assert_aligned(sc, ms, tol):
    """The loss-aligned step of all parameters (`StepConstants.function_space`: the gain over ||dL/df|| on the loss's
    batch x T / r uses) against the measured, within the gain budget and the sampling margin."""
    values = np.array([m.aligned["all"] for m in ms])
    ratio = sc.function_space()["aligned"] / values.mean()
    assert abs(ratio - 1) <= tol + sampling_sds(len(ms), 1) * values.std() / np.sqrt(len(ms)) / values.mean()


def assert_group_constants(sc, ms, tol):
    """`StepConstants.group_constants` (the readout's gain over each group's) against the measured gains' ratio, within
    twice the gain budget (a ratio of two gains) and the sampling margin."""
    constants = sc.group_constants(GROUPS, "readout")

    def gains(names):
        values = np.array([sum(v for key, v in m.gain.items() if key[0] in names) for m in ms])
        return values.mean(), values.std() / np.sqrt(len(ms)) / values.mean()
    reference, reference_se = gains(GROUPS["readout"])
    k = sampling_sds(len(ms), len(GROUPS))
    for group, names in GROUPS.items():
        mean, se = gains(names)
        assert abs(constants[group] * mean / reference - 1) <= 2 * tol + k * np.hypot(se, reference_se)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_pool_gains_match_the_executed_first_step(optimizer, variant):
    sc, ms = predicted(optimizer, variant), measured(optimizer, variant)
    assert sc.uses == BATCH * SEQ // BASE["block"]
    tol = BUDGETS[optimizer, False]
    assert_gains_within(sc, ms, lambda key: True, budget(optimizer))
    assert_group_constants(sc, ms, tol)
    assert {s.name for s in sc.stated} >= {"independent score rows", "pooled first-step law"}
    assert pool_module.POOLED_SHARED_INPUT not in sc.stated
    if VARIANTS[variant][1]:        # the bias is used at the T / r blocks, W_v and W_z at the T positions
        with pytest.raises(FirstStepRefused, match="needs both templates on the loss's positions"):
            sc.function_space()
    else:
        assert_aligned(sc, ms, tol)


def test_the_gain_gate_catches_a_rule_that_drops_the_logits_law(monkeypatch):
    """Mutant: weights read uniform whatever the logits (each row's centred share 0): the pooled output's power falls
    from E sum p^2 = 0.39 to 1/4 and the gains with it."""
    monkeypatch.setattr(softmax, "centred_share", lambda visible, cov: np.zeros(len(visible)))
    with pytest.raises(AssertionError, match="off"):
        assert_gains_within(predicted("adam", "plain"), measured("adam", "plain"), lambda key: True,
                            budget("adam"))


def test_the_gain_gate_catches_overlap_halves_summed(monkeypatch):
    """Mutant: the two channel halves' covariances summed, not averaged, on the positions (`_SlotKeys.fold`)."""
    fold = pool_module._SlotKeys.fold
    monkeypatch.setattr(pool_module._SlotKeys, "fold", lambda self, m: fold(self, m) * self.halves)
    with pytest.raises(AssertionError, match="off"):
        assert_gains_within(predicted("sgd", "overlap bias"), measured("sgd", "overlap bias"), lambda key: True,
                            budget("sgd"))


def test_the_aligned_gate_catches_the_unpooled_use_count(monkeypatch):
    """Mutant: the loss's uses read as batch x T, not batch x T / r (the pre-pool count): the aligned step is off by
    sqrt(r)."""
    sc, ms = predicted("adam", "plain"), measured("adam", "plain")
    monkeypatch.setattr(type(sc), "uses", property(lambda self: float(self.batch * self.seq_len)))
    with pytest.raises(AssertionError):
        assert_aligned(sc, ms, BUDGETS["adam", False])


@functools.cache
def measured_profiles():
    """Per-position mean squares of the executed values' and logits' gradients at uniform weights with overlap (the
    boundary blocks: block 0's current half pooled over r slots, the last block's first half unread): (mean, se)."""
    seeds = hashed_seeds(200, SEED_BLOCK + 1)
    signals = measure_signals_batched(pool_graph(*VARIANTS["uniform overlap bias"]), ADAM, BASE, {}, batch=BATCH,
                                      seq=SEQ, seeds=seeds)
    energies = {name: (signals[name][0] ** 2).mean(axis=(1, 3)) for name in ("W_v", "W_z")}     # (seed, position)
    return {name: (e.mean(axis=0), e.std(axis=0) / np.sqrt(len(seeds))) for name, e in energies.items()}


def profile_error(name):
    """The predicted profile's distance from the measured one, and the allowance: 3% for the finite width (the
    profile is exact at uniform weights) plus the sampling margin of `norm_sds`."""
    delta = predicted("adam", "uniform overlap bias").params[(name, 0)].law.delta
    mean, se = measured_profiles()[name]
    engine = delta.rms ** 2 * np.diag(delta.uses.within)
    return np.linalg.norm(engine - mean), 0.03 * np.linalg.norm(mean) + norm_sds(2) * np.linalg.norm(se)


@pytest.mark.parametrize("name", ["W_v", "W_z"])
def test_overlap_boundary_gradient_profiles_match_the_executed_signals(name):
    error, allowance = profile_error(name)
    assert error <= allowance


def test_the_profile_gate_catches_a_wrapped_boundary(monkeypatch):
    """Mutant: block 0 pools the last block's first half (a wrap-around), so the first output reads 2r slots and the
    last block's first half is read."""
    init = pool_module._SlotKeys.__init__

    def wrapped(self, ratio, overlap, positions):
        init(self, ratio, overlap, positions)
        self.visible[0, (self.rows - 1) * ratio:self.rows * ratio] = overlap
    monkeypatch.setattr(pool_module._SlotKeys, "__init__", wrapped)
    error, allowance = profile_error("W_z")
    assert error > allowance


def coupling(graph, base):
    """The `Coupling` the pool's rule derives on ``graph`` at ``base`` (SGD)."""
    found = []
    shared_input = pool_module._shared_input

    def spy(*args):
        found.append(shared_input(*args))
        return found[-1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pool_module, "_shared_input", spy)
        predict(graph, SGD, base, {}, BATCH, SEQ)
    (c,) = found
    return c


def chain_graph(widths, overlap, logit_scale=0.0):
    """A Gaussian map chain feeding the pool's value and logit maps."""
    g = Graph()
    h = g.input("x", g.dim("feats"), encoding=DENSE)
    for i, _ in enumerate(widths):
        h = g.linear(h, g.dim(f"h{i}", width=1), f"W_{i}")
    d = h.dims[0]
    wide = g.dim("d2", width=1) if overlap else d
    values, logits = g.linear(h, wide, "W_v"), g.linear(h, wide, "W_z", zero_init=logit_scale == 0)
    if logit_scale:
        logits.producer.attrs["base_factor"] = logit_scale
    pooled = g.pool(values, logits, g.dim("block"), "pooled", overlap=overlap, out=(d,), bias=False)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


def sampled_factor(graph, base, seeds=4000):
    """Execute the shared pool and the i.i.d. baseline, each with its own Gaussian output gradient."""
    gen = torch.Generator().manual_seed(0)
    derivation = derive_for(graph, SGD, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, SGD), Shape(base, {"width": 1.0}, {}))
    pool = graph.tensors["pooled"].producer
    values, logits = pool.inputs

    def randn(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)
    def weight_std(op):
        return model.weight_std(op) * model.factor(op)

    def linear(x, t):
        w = weight_std(t.producer) * randn(seeds, 1, model.ctx.numel(t.dims), x.shape[-1])
        return x @ w.transpose(-1, -2)

    h = randn(seeds, BATCH, SEQ, base["feats"])
    variance = 1.0
    for op in graph.ops:
        if op is values.producer:
            break
        variance *= h.shape[-1] * weight_std(op) ** 2
        h = linear(h, op.output)
    channels = model.ctx.numel(values.dims)
    shape = (seeds * BATCH, SEQ, channels)
    fan_rms = (variance * h.shape[-1]) ** 0.5
    value_rms = fan_rms * weight_std(values.producer)
    logit_rms = fan_rms * weight_std(logits.producer)

    def energy(v, z, x):
        z.requires_grad_()
        out = pool_module.pool(v, z, base["block"], overlap=pool.attrs["overlap"])
        (dz,) = torch.autograd.grad((out * randn(*out.shape)).sum(), z)
        dz = dz.reshape(seeds, BATCH, SEQ, channels)
        return (torch.einsum("sbtc,sbtj->scj", dz, x) ** 2).sum(dim=(1, 2)).numpy()
    shared = energy(linear(h, values).reshape(shape), linear(h, logits).reshape(shape), h)
    independent = energy(randn(*shape) * value_rms, randn(*shape) * logit_rms, randn(*h.shape) * variance ** 0.5)
    ratio_ = shared.mean() / independent.mean()
    se = np.std(shared - ratio_ * independent, ddof=1) / (independent.mean() * np.sqrt(seeds))
    return ratio_, se


# (feats, map widths, r, overlap, logit scale)
FACTOR_CASES = [(16, (32,), 4, False, 0.0), (16, (32,), 4, True, 0.0), (8, (12, 16), 4, True, 0.0)] + [
    (8, (12, 16), r, False, 0.0) for r in (2, 4, 8)] + [
    (8, (12, 16), r, overlap, 1.0) for r in (2, 4, 8) for overlap in (False, True)] + [
    (16, (4, 16), 8, False, 1.0)]


@pytest.mark.parametrize("case", FACTOR_CASES)
def test_shared_input_factor_matches_the_sampled_energy_ratio(case):
    """`pool._shared_input`'s F against W_z's gradient energy ratio sampled on the executed op (4000 draws)."""
    feats, widths, ratio, overlap, scale = case
    base = {"feats": feats, "block": ratio, "classes": 8, "d2": 2 * widths[-1],
            **{f"h{i}": w for i, w in enumerate(widths)}}
    graph = chain_graph(widths, overlap, scale)
    factor = coupling(graph, base)
    sampled, se = sampled_factor(graph, base)
    margin = sampling_sds(4000, len(FACTOR_CASES)) * np.hypot(se, factor.energy_se)
    assert abs(factor.energy - sampled) <= margin
    assert min(abs(factor.energy - 1), abs(sampled - 1)) > 3 * margin


@pytest.mark.parametrize("overlap", [False, True])
def test_conditional_gram_evaluator_matches_the_uniform_closed_form(overlap):
    widths = (BASE["feats"], BASE["d"])
    r, rows = BASE["block"], SEQ // BASE["block"]
    layouts = (((r,), 1), ((r, r), rows - 1)) if overlap else (((r,), rows),)
    baseline = sum(count * (sum(layout) - 1) / sum(layout) ** 2 for layout, count in layouts) / rows
    shared, relative_se = pool_module._shared_gram_energy(layouts, widths, 0.0)
    sampled = shared / baseline
    closed = coupling(pool_graph(overlap=overlap, zero_logits=True, shared=True), BASE).energy
    assert abs(sampled - closed) <= sampling_sds(pool_module.GRAM_SAMPLES, 2) * sampled * relative_se


def test_random_pool_factor_multiplies_the_enclosed_score_row_baseline():
    d, r = BASE["d"], BASE["block"]
    graph = chain_graph((d,), overlap=True, logit_scale=1.23449)
    result = predict(graph, SGD, dict(BASE, h0=d), {}, BATCH, SEQ)
    score_rms = result.forward["W_z"][-1].rms
    layouts = (((r,), 1), ((r, r), SEQ // r - 1))
    baseline = sum(count * SOFTMAX_BACKWARD_SECOND_MOMENT.formula.expect(Row(sum(layout), 0, score_rms)).value
                   for layout, count in layouts)
    widths = BASE["feats"], d
    shared = sum(count * np.concatenate(list(pool_module._gram_energy_draws(layout, widths, score_rms))).mean()
                 for layout, count in layouts)
    factor = result.params[("W_z", 0)].law.delta.coupled
    assert 0 < factor.energy_se <= pool_module.GRAM_MAX_RELATIVE_SE * factor.energy
    # one baseline, positive terms: the factor's per-layout products, fsum, division by the rows, the rows' mean (one
    # add per row, its division), the ratio; the test's per-layout products and adds on each side; the final product
    rows = sum(count for _, count in layouts)
    scalar = 3 + rows + 1 + 4 * len(layouts) + 1
    assert abs(factor.energy * baseline - shared) <= gamma(scalar) * shared
    # the backward reads the row law's sandwich (`ScoreRows.source`), the baseline the claim's power sums: two linear
    # maps of the moment tables, so they agree within both enclosures (per row composition) and the sandwich's
    # roundoff, gamma of the deepest rounding path to one output entry (Higham 3.5) times its condition. On it: one
    # einsum's non-zero terms (its 0/1 key masks make every key outside a summed row an exact zero, so a row letter
    # takes at most the rows seeing a key and a summed key letter the keys of one row; across's two rows, two key
    # pairs), a product's factors (V, the weights, across's row mask, two kappas, a mask per key letter, two
    # diagonals), the patterns added one by one, the four terms, across plus within, the halves' fold, the diagonal mean
    keys = pool_module._SlotKeys(r, True, SEQ)
    rows_per_key, keys_per_row = keys.visible.sum(axis=0).max(), keys.visible.sum(axis=1).max()
    patterns = len(list(set_partitions(tuple(range(softmax.DEGREE)))))
    path = (rows_per_key ** 2 * keys_per_row ** 2 + softmax.DEGREE + 6 + patterns + len(softmax._SANDWICH) + 1
            + keys.halves + 1 + keys.positions + 1)
    relative = 0.0
    for layout, _ in layouts:
        slots = sum(layout)
        law = softmax.row_law(np.ones((1, slots), dtype=bool), score_rms, softmax.DEGREE)
        eye = np.eye(slots)
        terms = [(sign, law.enclose((("t", a + b),), [(eye, s), (eye, "ji")], "t")) for sign, a, b, s in
                 softmax._SANDWICH]
        value = sum(sign * part[0] for sign, part in terms).item()
        error, magnitude = (sum(part[i] for _, part in terms).item() for i in (1, 2))
        powers = SOFTMAX_BACKWARD_SECOND_MOMENT.formula.expect(Row(slots, 0, score_rms))
        relative = max(relative, (error + powers.bound) / value + gamma(path) * magnitude / value)
    # the backward's scalars (unit times scale, its root, its square), the test's scale and shared products, the factor
    scale = result.forward["W_v"][-1].rms ** 2 * result.backward["pooled"][-1] / (2 * SEQ)
    band = relative + gamma(3 + 2 + 1 + scalar)
    assert abs(factor.energy * result.backward["W_z"][-1] - scale * shared) <= band * scale * shared


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_maps_of_one_input_match_the_executed_first_step(optimizer, variant):
    """First-step gains of two maps of h = W_in x. At random logits, test the group reading F at its original
    per-comparison margin and gate the groups still reading independent values and logits for known misses."""
    sc = predicted(optimizer, variant, shared=True)
    assert pool_module.POOLED_SHARED_INPUT in sc.stated
    ms, tol = measured(optimizer, variant, shared=True), budget(optimizer, True)
    gaps = {key for opt, case, key in listed("pool shared input gain gaps") if (opt, case) == (optimizer, variant)}
    if VARIANTS[variant][2]:
        assert_gains_within(sc, ms, lambda key: True, tol, gaps)
    else:
        logit_map = ("W_z", 0)
        assert logit_map in sc.params
        assert_gains_within(sc, ms, lambda key: key == logit_map, tol)
        assert_gains_within(sc, ms, lambda key: key != logit_map, tol, gaps)


@pytest.mark.parametrize("variant,block,seeds,uniform", [
    ("uniform", BASE["block"], 120, False), ("plain", SEQ, 480, False), ("plain", SEQ, 480, True)])
def test_the_gain_gate_catches_the_wrong_shared_input_factor(monkeypatch, variant, block, seeds, uniform):
    # A long block separates the uniform and random factors at random logits.
    ms = measured("sgd", variant, seeds, shared=True, block=block)
    tol = budget("sgd", True)

    def keep(key):
        return key == ("W_z", 0)

    assert_gains_within(predicted("sgd", variant, shared=True, block=block), ms, keep, tol)
    shared_input = pool_module._shared_input

    def mutate(op, sc, keys, rms, rows):
        if uniform:
            return shared_input(op, sc, keys, 0.0, rows)
        return Coupling(shared_input(op, sc, keys, rms, rows).input, 1.0)

    monkeypatch.setattr(pool_module, "_shared_input", mutate)
    with pytest.raises(AssertionError, match=r"\('W_z', 0\), 'off'"):
        assert_gains_within(predicted("sgd", variant, shared=True, block=block), ms, keep, tol)


def test_the_independent_reading_fails_where_the_shared_input_is_refused(monkeypatch):
    """Executed negative control just outside the rule: both maps read h's RMS norm (rank 16, as h), which it refuses;
    read as independent (the guard bypassed), W_z's gain is off (0.83 +- 0.03 at 120 seeds: E|h|^4 fixed by the norm
    keeps F near 1.24; 240 seeds resolve it). The norm itself refuses first (h's rows carry the dense input's per-use
    energy, `Stat.gated`); its at-mean reading is kept for both reads."""
    with pytest.raises(UnsupportedFirstStepError, match=r"\}: t: its rows. mean square carries per-use factors"):
        predicted("sgd", "uniform", shared="norm")
    monkeypatch.setattr(Norm, "_concentrates", lambda self, op, x, *rest: None)
    with pytest.raises(UnsupportedFirstStepError, match="t is not a Gaussian map"):
        predicted("sgd", "uniform", shared="norm")
    monkeypatch.setattr(pool_module, "_sources", lambda t: {t})
    with pytest.raises(AssertionError, match=r"\('W_z', 0\), 'off'"):
        assert_gains_within(predicted("sgd", "uniform", shared="norm"), measured("sgd", "uniform", 240, shared="norm"),
                            lambda key: True, budget("sgd", True))


def test_coupled_gradients_are_refused_where_not_derived(monkeypatch):
    """A spectral step, a coupled path merged with another, and a coupling to a tensor that is not the map's input."""
    with pytest.raises(FirstStepRefused, match="under muon"):
        predict(pool_graph(zero_logits=True, shared=True), MUON, BASE, {}, BATCH, SEQ)
    graph = pool_graph(zero_logits=True, shared=True)
    with pytest.raises(FirstStepRefused, match="merged with other paths"):
        _total([Stat(1.0, coupled=Coupling(graph.tensors["x"], 1.4)), Stat(1.0)])
    monkeypatch.setattr(pool_module, "_shared_input", lambda *args: Coupling(graph.tensors["x"], 1.4))
    with pytest.raises(UnsupportedFirstStepError, match="a gradient coupled to x, not its input"):
        predict(graph, SGD, BASE, {}, BATCH, SEQ)


def _slot_weights(draws: int, rng) -> np.ndarray:
    """Softmax weights of rows of 4 i.i.d. N(0, 1) scores."""
    s = rng.standard_normal((draws, 4))
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def _explicit_slot_moments(p, sigma, kappa):
    """Per weight draw, (output, weight, logit factor) x (E x^2, E x^4) of x = Sum_k c_k v_k from the explicit coefficient
    matrices (output c = p sigma; slot s's logit factor c_k = p_s (delta_sk - p_k) sigma_k, summed over the slots), read
    by claims.WEIGHTED_SUM_FOURTH_MOMENT."""
    from tensor_engine.claims import WEIGHTED_SUM_FOURTH_MOMENT

    def moments(c):
        return (c ** 2).sum(-1), WEIGHTED_SUM_FOURTH_MOMENT.formula((c ** 2).sum(-1), (c ** 4).sum(-1), kappa)
    logit2, logit4 = moments(p[:, :, None] * (np.eye(p.shape[1]) - p[:, None, :]) * sigma)     # (draw, slot s, k)
    return np.array([moments(p * sigma), ((p ** 2).sum(-1), (p ** 4).sum(-1)), (logit2.sum(-1), logit4.sum(-1))])


def test_the_fourth_moment_claim_is_the_two_coefficients_slot_polynomials_reads():
    """`pool.slot_polynomials` reads claims.WEIGHTED_SUM_FOURTH_MOMENT at (1, 0) and (0, 1) and sums it over slots, so
    the claim must be a (Sum c^2)^2 + b Sum c^4: exactly, in rationals, at points off any special value."""
    from tensor_engine.claims import WEIGHTED_SUM_FOURTH_MOMENT
    formula = WEIGHTED_SUM_FOURTH_MOMENT.formula
    for kappa in (Fraction(9), Fraction(3), Fraction(-7, 3)):
        a, b = formula(Fraction(1), Fraction(0), kappa), formula(Fraction(0), Fraction(1), kappa)
        for c2, c4 in ((Fraction(2), Fraction(3)), (Fraction(5, 7), Fraction(-11, 2)), (Fraction(-3), Fraction(13, 5))):
            assert formula(c2, c4, kappa) == a * c2 ** 2 + b * c4


def test_slot_polynomials_are_the_explicit_coefficients_moments():
    """`pool.slot_polynomials` (the per-row moments `_slot_kurtoses` takes the expectation of) equal the explicit
    coefficient matrices' moments at every weight draw, at unequal value variances: an identity, up to roundoff (Higham
    3.5: gamma_n of the absolute sum for n rounded operations on a term's path, pow counted as two units)."""
    kappa, variances = 9.0, (1.0, 4.0, 0.25, 1.0)
    p = _slot_weights(1000, np.random.default_rng(5))
    explicit = _explicit_slot_moments(p, np.sqrt(variances), kappa)
    polynomials = pool_module.slot_polynomials(variances, kappa)
    slots = p.shape[1]
    # explicit (positive terms): c = p_s (delta - p_k) sigma_k, its square and fourth, the sum over k, the fourth
    # moment's formula, the sum over slots
    explicit_ops = 3 + 2 + (slots - 1) + 4 + (slots - 1)
    for row, pair in zip(explicit, polynomials):
        for value, poly in zip(row, pair):
            terms = PowerSums(tuple((abs(c), f) for c, f in poly.terms))(p)
            # a term: pow, weight, the sum over the slots, the product of its factors, its coefficient, the sum of terms
            ops = 2 + 1 + (slots - 1) + max(len(f) for _, f in poly.terms) - 1 + 1 + len(poly.terms) - 1
            assert np.all(np.abs(poly(p) - value) <= gamma(ops) * terms + gamma(explicit_ops) * np.abs(value))


def test_slot_kurtoses_match_explicit_coefficients_at_unequal_value_variances():
    """`pool._slot_kurtoses` (exact over the row law) against the explicit coefficient matrices' moments over 2 * 10^6
    independent weight draws at kurtosis 9, value variances (1, 4, 1/4, 1) assigned to the slots unsorted (the rule sorts
    them: the draws are exchangeable) and a fifth key no row reads (its gradients exactly zero). The band is the
    reference's own: the spread of its 20 blocks' kurtoses."""
    kappa, variances = 9.0, np.array([1.0, 4.0, 0.25, 1.0, 1.0])
    predicted = pool_module._slot_kurtoses(softmax.row_law([[True] * 4 + [False]], 1.0, 2), variances, kappa)
    rng = np.random.default_rng(11)
    keys = 5                                        # every key, the unread one's moments zero
    blocks = []
    for _ in range(20):
        (out2, out4), (p2, p4), (logit2, logit4) = _explicit_slot_moments(_slot_weights(100_000, rng),
                                                                          np.sqrt(variances[:4]), kappa)
        blocks.append([out4.mean() / out2.mean() ** 2, keys * p4.mean() / p2.mean() ** 2,
                       keys * logit4.mean() / logit2.mean() ** 2])
    for value, draws in zip(predicted, np.array(blocks).T):
        assert abs(value - draws.mean()) <= bands.mean(draws, tests=3), (value, draws.mean())
    with pytest.raises(ValueError, match="constant keys"):
        pool_module._slot_kurtoses(softmax.row_law([[True, True]], 1.0, 2, constant=[False, True]), np.ones(2), kappa)


def strided_graph():
    """No pool: x -> W_in, every other position kept, read out by W_out: the logits sit at T / 2 positions."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("feats"), encoding=DENSE), g.dim("d", width=1), "W_in")
    g.loss(g.linear(g.slice(h, h.dims, "strided", position_index=(1, slice(0, None, 2))), g.dim("classes"), "W_out"),
        CROSS_ENTROPY)
    return g


def test_the_loss_uses_are_the_logits_positions_without_a_pool():
    """`StepConstants.uses` is the loss's rows, batch x the logits' positions, for any op that changes the extent (here
    a strided slice to T / 2), so `function_space`'s aligned step reads those uses, against the executed one."""
    g = strided_graph()
    sc = predict(g, ADAM, BASE, {}, BATCH, SEQ)
    assert sc.uses == BATCH * SEQ // 2
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    ms = [measure_first_step(g, ADAM, BASE, {}, batch=BATCH, seq=SEQ, seed=s, derivation=derivation,
                             groups={"all": list(g.params)}) for s in hashed_seeds(120, SEED_BLOCK + 2)]
    assert_aligned(sc, ms, BUDGETS["adam", False])


def test_random_logits_of_a_shared_input_state_the_conditional_gram_law():
    sc = predict(pool_graph(shared=True), SGD, BASE, {}, BATCH, SEQ)
    assert pool_module.POOLED_SHARED_INPUT in sc.stated


def test_shared_pool_refuses_a_shared_output_gradient():
    data = DataLaw(targets=(0.5,) + (0.5 / 7,) * 7)
    with pytest.raises(UnsupportedFirstStepError, match="output gradient correlations within and between sequences"):
        predict(pool_graph(shared=True, zero_logits=True), SGD, BASE, {}, BATCH, SEQ, data=data)


def test_shared_pool_refuses_diagonal_but_unequal_output_gradient_variances():
    graph = pool_graph(shared=True, zero_logits=True)
    logits = graph.loss_inputs.pop()
    selected = graph.slice(logits, logits.dims, "strided", position_index=(1, slice(0, None, 2)))
    graph.loss(selected, CROSS_ENTROPY)    # independent gradients on the kept rows, zero gradients on the dropped rows
    with pytest.raises(UnsupportedFirstStepError, match="requires equal per-row output gradient variances"):
        predict(graph, SGD, BASE, {}, BATCH, SEQ)


def test_shared_pool_refuses_a_fixed_projection_pseudo_input():
    graph = pool_graph(shared=True)
    graph.tensors["x"].origin = "fixed_map"   # the frontend's marker for a fixed projection such as x @ B
    with pytest.raises(UnsupportedFirstStepError, match="x is a fixed_map pseudo-input"):
        predict(graph, SGD, BASE, {}, BATCH, SEQ)


def test_shared_pool_refuses_a_nondrawn_nonzero_logit_map():
    graph = pool_graph(shared=True)
    graph.params["W_z"].init_law = "const"
    with pytest.raises(UnsupportedFirstStepError, match="requires .* a fresh Gaussian logit map"):
        predict(graph, SGD, BASE, {}, BATCH, SEQ)


@pytest.mark.parametrize("rho,reason", [(0.0, "x is supplied by input_stats"),
                                       (0.25, "x lacks the independent Gaussian position statistics")])
def test_shared_pool_refuses_overridden_gaussian_input_moments(rho, reason):
    graph = pool_graph(shared=True, zero_logits=True)
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, SGD), Shape(BASE, {"width": 1.0}, {}))
    with pytest.raises(UnsupportedFirstStepError, match=reason):
        step_constants(model, SGD, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS,
                       input_stats={"x": Stat(1.0, rho=rho, row=GAUSSIAN_ROWS)})


def test_a_pool_refuses_score_rows_beyond_the_certified_quadrature():
    graph = chain_graph((BASE["d"],), overlap=False, logit_scale=1e12)
    base = dict(BASE, h0=BASE["d"])
    with pytest.raises(QuadratureRefused, match="beyond the quadrature's reach"):
        predict(graph, SGD, base, {}, BATCH, SEQ)


def test_shared_pool_refuses_positive_energy_with_large_sampling_error(monkeypatch):
    def rare_draws(*args):
        draws = np.zeros(pool_module.GRAM_SAMPLES)
        draws[0] = 1.0
        yield draws

    monkeypatch.setattr(pool_module, "_gram_energy_draws", rare_draws)
    monkeypatch.setattr(pool_module, "_shared_gram_energy", pool_module._shared_gram_energy.__wrapped__)
    with pytest.raises(UnsupportedFirstStepError, match="logit-map energy factor is unresolved .*relative SE"):
        predict(pool_graph(shared=True), SGD, BASE, {}, BATCH, SEQ)


def test_refusals_name_what_is_missing():
    with pytest.raises(UnsupportedFirstStepError, match="random positional bias"):
        predict(pool_graph(bias=True, random_bias=True), ADAM, BASE, {}, BATCH, SEQ)
    g = Graph()
    d = g.dim("d")
    h = g.linear(g.input("x", d, encoding=DENSE), d, "W")
    g.loss(g.linear(g.pool(h, h, g.dim("block"), "pooled", bias=False), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    with pytest.raises(FirstStepRefused, match="pool reads W and W as independent.*no rule for correlated"):
        predict(g, ADAM, {"d": 8, "block": 2, "classes": 4}, {}, 2, 4)
    with pytest.raises(UnsupportedFirstStepError, match="no complete block"):
        predict(pool_graph(), ADAM, BASE, {}, BATCH, 2)
    g = Graph()
    d = g.dim("d", width=1)
    h = g.act(g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W_in"), "tanh", name="h")
    g.loss(g.linear(g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z", zero_init=True), g.dim("block"), "pooled",
                           bias=False), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    with pytest.raises(UnsupportedFirstStepError, match="h is not a Gaussian map"):
        predict(g, SGD, BASE, {}, BATCH, SEQ)
    g = Graph()                         # one weight on two independent inputs
    d, feats = g.dim("d", width=1), g.dim("feats")
    h, h2 = (g.linear(g.input(x, feats, encoding=DENSE), d, f"W_{x}", shared=None if x == "x" else "W_x")
             for x in ("x", "x2"))
    g.loss(g.linear(g.pool(g.linear(h, d, "W_v"), g.linear(h2, d, "W_z", zero_init=True), g.dim("block"), "pooled",
                           bias=False), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    with pytest.raises(UnsupportedFirstStepError, match="through a shared input or weight"):
        predict(g, SGD, BASE, {}, BATCH, SEQ)
