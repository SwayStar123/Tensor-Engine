import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments import seeded_escape_shipped as shipped
from tensor_engine import ADAM, SGD, Mono, derive_for, lint
from tensor_engine.calculus import Identity
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp
from tensor_engine.onset import linearized_log_growth_factor
from tensor_engine.sde import TrainingScale, parameter_exposures, schedule
from tensor_engine.seeded import (coupling, escape_scaling, escape_steps, momentum_log_growth, path_reductions,
                                  product_pair, reduction_seed, reductions, reordered_sum_seed,
                                  stochastic_rounding_seed, stored_seed, symmetric_pairs)

pytestmark = pytest.mark.usefixtures("one_thread")


def _pair_escape(left_lr, right_lr, cross, seed, threshold, beta=0.0):
    """First step at which GD (heavy ball) on the product pair, seeded on its unstable direction, reaches threshold."""
    direction = np.array([math.sqrt(left_lr), math.sqrt(right_lr)])
    state = seed * direction / np.linalg.norm(direction)
    momentum = np.zeros(2)
    for step in range(10_000):
        if np.linalg.norm(state) >= threshold:
            return step
        grad = cross * state[::-1]
        momentum = beta * momentum + grad
        state = state - np.array([left_lr, right_lr]) * momentum
    raise AssertionError("no escape")


def test_escape_steps_is_the_executed_product_pair_crossing():
    lam = linearized_log_growth_factor(0.5, 0.125, -0.75, -0.75)
    for seed in (1e-3, 1e-7, 1e-12):
        assert _pair_escape(0.5, 0.125, -0.75, seed, 1.0) == math.ceil(escape_steps(lam, seed))
    with pytest.raises(ValueError, match="0 < seed < threshold"):
        escape_steps(lam, 2.0)


def test_reseeded_escape_matches_the_rms_of_fresh_seeds_every_step():
    lam, seed, trials = 0.1, 1e-6, 20_000
    target = escape_steps(lam, seed, reseeded=True)
    rng = np.random.default_rng(0)
    y = seed * rng.normal(size=trials)
    for _ in range(math.floor(target)):
        y = math.exp(lam) * y + seed * rng.normal(size=trials)
    rms = math.sqrt(np.mean(y ** 2))
    # sqrt(2 / N) relative error on the mean square: 1%; the -1 in the finite geometric sum is ~1e-11
    assert rms == pytest.approx(math.exp(-lam * (target - math.floor(target))), rel=0.03)
    assert escape_steps(lam, seed) - target == pytest.approx(-0.5 * math.log(-math.expm1(-2 * lam)) / lam)


def test_momentum_growth_matches_executed_heavy_ball():
    lam = linearized_log_growth_factor(0.2, 0.2, -0.5, -0.5)
    assert momentum_log_growth(lam, 0.0) == pytest.approx(lam)
    for beta in (0.5, 0.9):
        grown = momentum_log_growth(lam, beta)
        early, late = (_pair_escape(0.2, 0.2, -0.5, 1e-12, threshold, beta) for threshold in (1e-6, 1e-2))
        assert (late - early) == pytest.approx(math.log(1e4) / grown, abs=1.5)


def _ordered_sums(terms, rng):
    order = np.argsort(rng.random(terms.shape), axis=1)
    shuffled = np.take_along_axis(terms, order, axis=1)
    total = np.zeros(terms.shape[0], np.float32)
    for k in range(terms.shape[1]):
        total = total + shuffled[:, k]
    return total.astype(np.float64)


@pytest.mark.parametrize("coherent", [True, False])
def test_reordered_float32_sums_follow_the_seed_estimate(coherent):
    rng = np.random.default_rng(1)
    u, entries = 2.0 ** -24, 2000
    measured = {}
    for k in (64, 256, 1024):
        terms = (rng.uniform(0.5, 1.5, (entries, k)) if coherent else rng.normal(size=(entries, k))).astype(np.float32)
        diff = _ordered_sums(terms, rng) - _ordered_sums(terms, rng)
        measured[k] = math.sqrt(np.mean(diff ** 2)) / (k if coherent else math.sqrt(k))
        ratio = measured[k] / reordered_sum_seed(u, k, coherent)
        assert 0.6 < ratio < 1.0, (k, ratio)        # an upper estimate, within an O(1) factor
    assert math.log(measured[1024] / measured[64]) / math.log(16) == pytest.approx(0.5, abs=0.08)


def test_stochastic_and_stored_seeds_match_executed_rounding():
    rng = np.random.default_rng(2)
    x = np.exp(rng.uniform(-5, 5, 200_000))

    def rounded(values, bits, noise):
        m, e = np.frexp(values)
        return np.ldexp(np.floor(np.ldexp(m, bits) + noise), e - bits)

    for bits in (8, 11):
        u = 2.0 ** -bits
        diff = (rounded(x, bits, rng.random(x.shape)) - rounded(x, bits, rng.random(x.shape))) / x
        assert math.sqrt(np.mean(diff ** 2)) == pytest.approx(stochastic_rounding_seed(u), rel=0.02)
        for seed in (1e-4, 1e-5):      # >= 500 differing entries each: a 2% standard error on the RMS
            y = x * (1 + seed * rng.normal(size=x.shape))
            diff = (rounded(x, bits, 0.5) - rounded(y, bits, 0.5)) / x
            assert math.sqrt(np.mean(diff ** 2)) == pytest.approx(stored_seed(seed, u), rel=0.07)


def _linear_chain(stop: bool = False):
    """x -> W_1 -> W_2 -> W_3 (hidden widths grow), no nonlinearity; ``stop``: a detach between W_1 and W_2."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_1")
    h = g.linear(g.stop_gradient(h) if stop else h, n, "W_2")
    g.loss(g.linear(h, d_out, "W_3"))
    return g


def _residual_pair(branch_scale=None):
    """Pre-norm residual stack whose block is two linear maps with nothing between them."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.linear(g.norm(h, "ln"), d_ff, "W_a"), d, "W_b"), "res", scale=branch_scale)
    g.loss(g.linear(g.norm(h, "ln_f"), d_out, "W_out"))
    return g


def _skip_pair(residual: bool = False):
    """h = W_0 x; z = h + W_1 h (an add, or a residual without a norm); loss(W_2 z): affine, not linear, in W_1's
    output, so W_2 z is not bilinear in (W_1, W_2)."""
    g = Graph()
    d_in, d, d_out = g.dim("in"), g.dim("d", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), d, "W_0")
    if residual:
        h = g.stream(h, "stream", depth=Mono.of(depth=1))
        z = g.residual(h, g.linear(h, d, "W_1"), "z")
    else:
        z = g.add(h, g.linear(h, d, "W_1"), "z")
    g.loss(g.linear(z, d_out, "W_2"))
    return g


def _copied_pair(right_zero: bool = True):
    """x -> W_0 -> expand into copies -> per-copy gain W_1 (ones) -> W_2 over (copies, d): identical copies along
    ``copies`` while W_2's slices along it start equal (``right_zero``)."""
    g = Graph()
    d_in, d, copies, d_out = g.dim("in"), g.dim("d", width=1), g.dim("copies"), g.dim("out")
    h = g.expand(g.linear(g.input("x", d_in), d, "W_0"), (copies, d), "h")
    h = g.gain(h, "W_1", (copies, d))
    g.loss(g.linear(h, d_out, "W_2", zero_init=right_zero))
    return g


def test_product_pair_is_read_from_the_graph():
    product_pair(_linear_chain(), "W_1", "W_2")
    product_pair(_residual_pair(), "W_a", "W_b")
    rejected = [
        (mlp(depth=3, biases=False), "W_h1", "W_h2", "h1 .act. after W_h1 is not affine"),
        (mlp(depth=3), "W_h1", "W_h2", "b_h1 .bias. after W_h1 is affine, not linear, in input 0"),
        (_linear_chain(), "W_1", "W_3", "W_2 .linear. after W_1 trains"),
        (_linear_chain(), "W_2", "W_1", "W_3 .linear. after W_2 trains"),
        (_linear_chain(stop=True), "W_1", "W_2", "stop_gradient.* after W_1 stops the gradient"),
        (_residual_pair(), "W_b", "W_out", "W_b reaches the loss|after W_b is not affine"),
        (_skip_pair(), "W_1", "W_2", r"z \(add\) after W_1 is affine, not linear, in input 1"),
        (_skip_pair(residual=True), "W_1", "W_2", r"z \(residual\) after W_1 is not affine"),
    ]
    for graph, left, right, why in rejected:
        with pytest.raises(ValueError, match=why):
            product_pair(graph, left, right)


def test_coupling_exponents_follow_the_derivation():
    d = derive_for(_linear_chain(), SGD)
    assert coupling(d, SGD, "W_1", "W_2") == Mono()
    lr = schedule(Identity(), TrainingScale.weak_force()).lr
    assert coupling(d, SGD, "W_1", "W_2", {"W_1": lr, "W_2": lr}) == lr
    with pytest.raises(ValueError, match="undetermined"):
        coupling(derive_for(_linear_chain(), ADAM), ADAM, "W_1", "W_2")
    with pytest.raises(ValueError, match="not affine"):
        coupling(derive_for(mlp(depth=3, biases=False), SGD), SGD, "W_h1", "W_h2")
    half = derive_for(_residual_pair(Mono.of(depth=Fraction(-1, 2))), SGD)
    assert coupling(half, SGD, "W_a", "W_b") == Mono.of(depth=Fraction(-1, 2))
    complete = derive_for(_residual_pair(), SGD)
    assert coupling(complete, SGD, "W_a", "W_b") == Mono()


def test_reduction_seed_is_the_longest_reduction():
    graph = _linear_chain()
    batch = Mono.of(batch=1)
    # W_1: forward over the fixed input, backward over the growing hidden width; every weight gradient over the batch
    assert reductions(graph, "W_1") == {"fan-in": Mono(), "fan-out": Mono.of(width=1), "examples": batch}
    assert reductions(graph, "W_3") == {"fan-in": Mono.of(width=1), "fan-out": Mono(), "examples": batch}
    half = Mono.of(width=Fraction(1, 2)).max(Mono.of(batch=Fraction(1, 2)))
    for left, right in (("W_1", "W_2"), ("W_2", "W_3")):
        assert reduction_seed(derive_for(graph, SGD), left, right) == half
    assert half.at({"width": Fraction(1)}) == half.at({"batch": Fraction(1)}) == Fraction(1, 2)
    # a gain applies no matrix: only its gradient's sum over examples
    assert reductions(_copied_pair(), "W_1") == {"examples": batch}


def test_reduction_seed_counts_the_reductions_between_the_factors():
    bottleneck = shipped.bottleneck()
    # neither parameter op reduces over the width (a gain; W_2 maps the copies to the outputs): the width sum does
    for name in ("W_1", "W_2"):
        assert "width" not in {axis for length in reductions(bottleneck, name).values() for axis in length.axes}
    d = derive_for(bottleneck, SGD)
    assert path_reductions(d, "W_1", "W_2") == {"z": Mono.of(width=1)}
    assert reduction_seed(d, "W_1", "W_2") == Mono.of(width=Fraction(1, 2)).max(Mono.of(batch=Fraction(1, 2)))
    # a mean's 1/n multiplier does not shorten the sum
    assert path_reductions(derive_for(shipped.bottleneck("mean"), SGD), "W_1", "W_2") == {"z": Mono.of(width=1)}


def test_reduction_seed_counts_positions_and_exposure():
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    g.loss(g.route(scores, g.grouped(x, experts, d, "expert"), experts, g.dim("top", base_size=2, top=1), "routed"))
    assert parameter_exposures(g)["expert"].scale == Mono.of(experts=-1)     # B a / N, a fixed
    for name in ("router", "expert"):
        assert reductions(g, name)["examples"] == Mono.of(batch=1, positions=1) + parameter_exposures(g)[name].scale
    assert reductions(_linear_chain(), "W_2")["examples"] == Mono.of(batch=1)      # positions fixed, no routing


def test_symmetric_pairs_need_copies_and_equal_right_slices():
    assert symmetric_pairs(_copied_pair()) == [("W_1", "W_2", "copies")]
    assert symmetric_pairs(_copied_pair(right_zero=False)) == []     # W_2's distinct slices split the copies
    assert symmetric_pairs(_linear_chain()) == []                     # a pair, but no copies
    zero = Graph()
    d_in, n, d_out = zero.dim("in"), zero.dim("hidden", width=1), zero.dim("out")
    h = zero.linear(zero.input("x", d_in), n, "W_1", zero_init=True)
    zero.loss(zero.linear(h, d_out, "W_2", zero_init=True))
    assert symmetric_pairs(zero) == []          # the exact deadlock: no rounding seeds it


def test_lint_reports_the_seeded_escape():
    graph = _copied_pair()
    (sgd,) = [f for f in lint(graph, SGD) if f.kind == "seeded"]
    d = derive_for(graph, SGD)
    seed = reduction_seed(d, "W_1", "W_2")
    assert sgd.params == ("W_1", "W_2") and "'copies'" in sgd.reason
    assert sgd.scaling == (f"escapes after ln(c / s) / ln(1 + x) steps, coupling x ~ {coupling(d, SGD, 'W_1', 'W_2')}, "
                           f"seed s ~ u {seed} (u the unit roundoff)")
    (adam,) = [f for f in lint(graph, ADAM) if f.kind == "seeded"]
    assert adam.scaling.startswith("escape time undetermined") and "not linear in the gradient" in adam.scaling
    assert not [f for f in lint(_copied_pair(right_zero=False), SGD) if f.kind == "seeded"]


def test_escape_scaling_steps_are_the_pair_crossing_at_its_scaled_coupling_and_seed():
    """Algebra only: `EscapeScaling.steps` at each width is the executed crossing of a two-factor pair given the
    coupling and seed its exponents scale to (lr fed in as x0 n^c). Whether a network's escape follows the engine's
    exponents is `test_shipped_escape_is_width_free_and_the_null_never_escapes`."""
    x0, s0, cross = 0.3, 1e-6, -0.5
    for pair_coupling, seed in ((Mono(), Mono.of(width=Fraction(1, 2))), (Mono.of(width=-1), Mono())):
        scaling = escape_scaling(pair_coupling, seed)
        assert scaling.power == -pair_coupling
        assert [item.name for item in scaling.stated] == ["product-pair saddle", "uniform rounding position"]
        for n in (1, 4, 16, 64):
            lr = x0 * pair_coupling.value({"width": n}) / -cross       # x = lr |cross| for equal rates
            executed = _pair_escape(lr, lr, cross, s0 * seed.value({"width": n}), 1.0)
            assert executed == math.ceil(scaling.steps(x0, s0, {"width": n}))
    fixed = escape_scaling(Mono(), Mono.of(width=Fraction(1, 2)))
    times = [fixed.steps(x0, s0, {"width": 4 ** k}) for k in range(4)]
    # x = Theta(1): only the log carries width, t falls by (1/2) ln 4 / lambda per factor 4
    assert np.diff(times) == pytest.approx([-0.5 * math.log(4) / math.log1p(x0)] * 3)
    vanishing = escape_scaling(Mono.of(width=-1), Mono())
    # x -> 0: t ~ n ln(1/s0) / x0, the power law n^power times the log
    assert vanishing.steps(x0, s0, {"width": 1e6}) / 1e6 == pytest.approx(math.log(1 / s0) / x0, rel=1e-5)
    with pytest.raises(ValueError, match="grows along width"):
        escape_scaling(Mono.of(width=1), Mono())


def _width_gap_tolerance(lam: float, seeds: int) -> float:
    """4 standard deviations of a difference of two seed-means of escape steps: one seed's step varies by
    ln|Z| / lambda (Z the Gaussian projection of the seed on the mode, sd pi / sqrt(8)) plus the integer crossing
    (uniform, variance 1/12)."""
    return 4 * math.sqrt(2 / seeds * (math.pi ** 2 / 8 / lam ** 2 + 1 / 12))


def test_shipped_escape_is_width_free_and_the_null_never_escapes():
    """`GraphModel` + `EngineOptimizer` (SGD, heavy ball) under the engine's rules, from the symmetric saddle of
    `shipped.bottleneck` (`symmetric_pairs` finds its pair): fixed-order fp32 and native bf16 keep the copies bitwise
    identical and never escape; stochastic rounding of the stored weights to bf16's grid seeds the escape, at the step
    `shipped.predicted_steps` gives from x read off the shipped lrs (Theta(1) in width), the same at n = 64 and 1024."""
    assert symmetric_pairs(shipped.bottleneck()) == [("W_1", "W_2", "copies")]
    for width in (64, 1024):
        for dtype in (torch.float32, torch.bfloat16):
            assert shipped.run(shipped.saddle(width, 0, dtype), 100) == (None, True)
    seeds = range(10)
    runs = {width: [shipped.stochastic_escape(width, seed, 8, 100) for seed in seeds] for width in (64, 1024)}
    measured = {width: np.mean([t for _, (t, _) in r]) for width, r in runs.items()}
    predicted = {width: np.mean([shipped.predicted_steps(s, 2.0 ** -8) for s, _ in r]) for width, r in runs.items()}
    lam = min(shipped.log_growth(s) for r in runs.values() for s, _ in r)
    gap = (measured[1024] - measured[64]) - (predicted[1024] - predicted[64])
    assert abs(gap) < _width_gap_tolerance(lam, len(seeds)), (measured, predicted)


def test_injected_seed_escapes_at_the_mode_steps():
    """The copies split by a known mode coordinate mu in fixed-order float64 on the shipped path: the escape is the
    first step at or after `shipped.mode_steps` (seed to threshold under the executed heavy ball, ln(1 / mu) / lambda
    up to a constant), at both widths."""
    for width in (64, 1024):
        for mu in (1e-3, 1e-6, 1e-9):
            s, (escaped, identical) = shipped.injected_escape(width, 0, mu, 200)
            steps = shipped.mode_steps(s, mu)
            assert not identical and 0 <= escaped - steps < 1, (width, mu, escaped, steps)


def test_shipped_escape_slope_in_the_format_is_one_over_lambda():
    """Two stochastic-rounding grids 6 bits apart: the escape step moves by 6 ln 2 / lambda; shuffled fp32
    reductions on the shipped path split the copies too."""
    seeds = range(10)
    runs = {bits: [shipped.stochastic_escape(64, seed, bits, 100) for seed in seeds] for bits in (11, 17)}
    lam = np.mean([shipped.log_growth(s) for r in runs.values() for s, _ in r])
    shift = np.mean([t for _, (t, _) in runs[17]]) - np.mean([t for _, (t, _) in runs[11]])
    assert abs(shift - 6 * math.log(2) / lam) < _width_gap_tolerance(lam, len(seeds))
    _, (escaped, identical) = shipped.shuffled_escape(64, 0, 100)
    assert escaped is not None and not identical


def test_engine_coupling_exponent_matches_the_shipped_coupling():
    _, d = shipped.derived()
    exponent = coupling(d, SGD, "W_1", "W_2")
    assert exponent == Mono()
    x = {width: np.mean([shipped.saddle(width, seed).coupling for seed in range(3)]) for width in (64, 1024)}
    assert x[1024] / x[64] == pytest.approx(exponent.value({"width": 16}), rel=0.2)
