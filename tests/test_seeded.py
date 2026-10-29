import math
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Mono, derive_for
from tensor_engine.calculus import Identity
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp
from tensor_engine.onset import linearized_log_growth_factor
from tensor_engine.sde import TrainingScale, schedule
from tensor_engine.seeded import (coupling, escape_scaling, escape_steps, momentum_log_growth, product_pair,
                                  reduction_seed, reordered_sum_seed, stochastic_rounding_seed, stored_seed)
from experiments.seeded_escape import LR, S2, THRESHOLD, Arithmetic, run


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


def test_copies_are_the_product_pair_and_need_a_seed():
    lam = linearized_log_growth_factor(LR, LR, -S2, -S2)
    for bits in (8, 24):
        escaped, identical = run(16, 0, Arithmetic(bits, shuffled=True), 400)
        assert escaped is not None and not identical
        assert run(16, 0, Arithmetic(bits), 2 * escaped) == (None, True)   # the same arithmetic in a fixed order
    times = {s: run(16, 0, Arithmetic(), 300, inject=s)[0] for s in (1e-3, 1e-6, 1e-9)}
    for s, t in times.items():
        assert t - escape_steps(lam, s, math.sqrt(THRESHOLD)) == pytest.approx(1.0, abs=1.0)
    assert times[1e-9] - times[1e-3] == pytest.approx(math.log(1e6) / lam, abs=1.0)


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


def test_product_pair_is_read_from_the_graph():
    product_pair(_linear_chain(), "W_1", "W_2")
    product_pair(_residual_pair(), "W_a", "W_b")
    rejected = [
        (mlp(depth=3, biases=False), "W_h1", "W_h2", "h1 .act. after W_h1 is not affine"),
        (mlp(depth=3), "W_h1", "W_h2", "b_h1 .bias. after W_h1 trains"),
        (_linear_chain(), "W_1", "W_3", "W_2 .linear. after W_1 trains"),
        (_linear_chain(), "W_2", "W_1", "W_3 .linear. after W_2 trains"),
        (_linear_chain(stop=True), "W_1", "W_2", "stop_gradient.* after W_1 stops the gradient"),
        (_residual_pair(), "W_b", "W_out", "W_b reaches the loss|after W_b is not affine"),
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


def test_reduction_seed_is_half_the_fan_in():
    graph = _linear_chain()
    assert reduction_seed(graph, "W_1") == Mono()                         # contracts the fixed input
    assert reduction_seed(graph, "W_2") == Mono.of(width=Fraction(1, 2))   # contracts the growing hidden width


def test_escape_scaling_is_the_executed_crossing_at_each_width():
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
