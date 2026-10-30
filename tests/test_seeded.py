import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments import seeded_escape_shipped as shipped
from tensor_engine import ADAM, SGD, Mono, derive_for, lint
from tensor_engine.calculus import (Assignment, Chain, Grafted, Identity, ManifoldStep, Orthogonal, SpectralBall, Sphere,
                                    Stiefel)
from tensor_engine.graph import Graph
from tensor_engine.linting import _seeded
from tensor_engine.model_zoo.models import mlp
from tensor_engine.onset import DegenerateInit, linearized_log_growth_factor
from tensor_engine.parameterize import parameterize
from tensor_engine.sde import TrainingScale, parameter_exposures, schedule
from tensor_engine.seeded import (EscapeScaling, coupling, escape_scaling, escape_steps, momentum_log_growth,
                                  path_reductions, product_pair, reduction_seed, reductions, reordered_sum_seed,
                                  stochastic_rounding_seed, symmetric_pairs)
from tensor_engine.update_norms import UnitRMS

pytestmark = pytest.mark.usefixtures("one_thread")


def _pair_escape(left_lr, right_lr, cross, seed, threshold, beta=0.0, decay=0.0):
    """First step at which GD (heavy ball, decoupled decay: both factors times 1 - decay before the step, as
    `EngineOptimizer`) on the product pair, seeded on its unstable direction, reaches threshold."""
    direction = np.array([math.sqrt(left_lr), math.sqrt(right_lr)])
    state = seed * direction / np.linalg.norm(direction)
    momentum = np.zeros(2)
    for step in range(10_000):
        if np.linalg.norm(state) >= threshold:
            return step
        grad = cross * state[::-1]
        momentum = beta * momentum + grad
        state = (1 - decay) * state - np.array([left_lr, right_lr]) * momentum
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
    x = math.expm1(lam)
    for beta, decay in ((0.0, 0.05), (0.9, 0.3)):
        grown = momentum_log_growth(lam, beta, decay)
        early, late = (_pair_escape(0.2, 0.2, -0.5, 1e-12, threshold, beta, decay) for threshold in (1e-6, 1e-2))
        assert (late - early) == pytest.approx(math.log(1e4) / grown, abs=1.5)
    # escape iff x > (1 - beta) decay
    assert momentum_log_growth(lam, 0.5, 2 * x * 1.01) < 0 < momentum_log_growth(lam, 0.5, 2 * x * 0.99)


def test_momentum_growth_is_theta_of_its_regimes():
    """z - 1 = Theta(x / max(sqrt x, 1 - beta, decay)) wherever x - (1 - beta) decay >= x / 2: the ratio stays within
    fixed bounds over twelve decades of each (`EscapeScaling.growth`)."""
    grid = 10.0 ** np.arange(-12, 0.5, 1.0)
    ratios = [math.expm1(momentum_log_growth(math.log1p(x), 1 - e, d)) / (x / max(math.sqrt(x), e, d))
              for x in grid for e in grid for d in (0.0, *grid[grid < 1]) if e * d <= x / 2]
    assert 0.5 < min(ratios) and max(ratios) < 1.7         # 0.55 and 1.62 (the golden ratio, at x = 1)


def test_the_schedule_puts_heavy_ball_in_the_square_root_regime():
    """The engine's batch/duration schedule for SGD (weak force, batch fixed): lr ~ D^-1/2, 1 - beta1 ~ D^-1, so
    x / (1 - beta1)^2 grows and lambda ~ sqrt(x) ~ D^-1/4, not x (GD) or x / (1 - beta1) (small x); an executed
    heavy-ball pair at those lr and beta1 grows at that rate."""
    exponents = schedule(Identity(), TrainingScale.weak_force())
    x, momentum = (Mono.of(tokens=e.get("tokens")) for e in (exponents.lr, exponents.one_minus_beta1))
    assert (x, momentum) == (Mono.of(tokens=Fraction(-1, 2)), Mono.of(tokens=-1))
    assert EscapeScaling(x, Mono(), momentum).growth == Mono.of(tokens=Fraction(-1, 4))
    rates = {}
    for tokens in (4 ** 6, 4 ** 8):
        lr = 0.2 * x.value({"tokens": tokens})              # x = lr |cross| = lr / 2
        beta = 1 - 0.1 * momentum.value({"tokens": tokens})
        early, late = (_pair_escape(lr, lr, -0.5, 1e-12, threshold, beta) for threshold in (1e-8, 1e-2))
        rates[tokens] = math.log(1e6) / (late - early)
    assert math.log(rates[4 ** 8] / rates[4 ** 6]) / math.log(16) == pytest.approx(-0.25, abs=0.03)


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


def test_stochastic_seed_matches_executed_rounding():
    rng = np.random.default_rng(2)
    x = np.exp(rng.uniform(-5, 5, 200_000))

    def rounded(values, bits, noise):
        m, e = np.frexp(values)
        return np.ldexp(np.floor(np.ldexp(m, bits) + noise), e - bits)

    for bits in (8, 11):
        u = 2.0 ** -bits
        diff = (rounded(x, bits, rng.random(x.shape)) - rounded(x, bits, rng.random(x.shape))) / x
        assert math.sqrt(np.mean(diff ** 2)) == pytest.approx(stochastic_rounding_seed(u), rel=0.02)


def _linear_chain(stop: bool = False):
    """x -> W_1 -> W_2 -> W_3 (hidden widths grow), no nonlinearity; ``stop``: a detach between W_1 and W_2."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_1")
    h = g.linear(g.stop_gradient(h) if stop else h, n, "W_2")
    g.loss(g.linear(h, d_out, "W_3"))
    return g


def _residual_pair(branch_scale=None, frozen: bool = False):
    """Pre-norm residual stack whose block is two linear maps with nothing between them (``frozen``: a frozen
    d_ff x d_ff matrix W_f)."""
    g = Graph()
    d_in, d, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    hidden = g.linear(g.norm(h, "ln"), d_ff, "W_a")
    if frozen:
        hidden = g.linear(hidden, d_ff, "W_f")
        g.freeze("W_f")
    h = g.residual(h, g.linear(hidden, d, "W_b"), "res", scale=branch_scale)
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
    training = TrainingScale.weak_force()
    exponents = schedule(Identity(), training)
    rules = parameterize(d, SGD, training=training)
    assert coupling(d, SGD, "W_1", "W_2", rules) == exponents.lr
    scaling = escape_scaling(d, SGD, "W_1", "W_2")
    # the derivation's own rules: fixed beta1, and lr wd fixed in width (decay radius "update")
    assert (scaling.coupling, scaling.momentum, scaling.decay, scaling.growth) == (Mono(), Mono(), Mono(), Mono())
    assert escape_scaling(d, SGD, "W_1", "W_2", decayed=False).decay is None
    with pytest.raises(ValueError, match="B D\\^\\(-1/2\\) grows along batch"):     # lr ~ B: no stable step map
        escape_scaling(d, SGD, "W_1", "W_2", rules)
    with pytest.raises(ValueError, match="undetermined: W_1's lr is undetermined"):     # A / sigma not stated
        escape_scaling(d, SGD, "W_1", "W_2", parameterize(d, SGD, training=TrainingScale()))
    with pytest.raises(ValueError, match="undetermined"):
        coupling(derive_for(_linear_chain(), ADAM), ADAM, "W_1", "W_2")
    with pytest.raises(ValueError, match="not affine"):
        coupling(derive_for(mlp(depth=3, biases=False), SGD), SGD, "W_h1", "W_h2")
    half = derive_for(_residual_pair(Mono.of(depth=Fraction(-1, 2))), SGD)
    assert coupling(half, SGD, "W_a", "W_b") == Mono.of(depth=Fraction(-1, 2))
    complete = derive_for(_residual_pair(), SGD)
    assert coupling(complete, SGD, "W_a", "W_b") == Mono()


def _frozen_between():
    """x -> W_1 -> W_f (frozen, n x n) -> W_2: the pair's path runs through a fixed random matrix."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.linear(g.input("x", d_in), n, "W_1"), n, "W_f")
    g.freeze("W_f")
    g.loss(g.linear(h, d_out, "W_2"))
    return g


def test_a_frozen_matrix_between_the_factors_rotates_the_change_and_sums_its_fans():
    """The change W_1's update sets reaches W_2's input rotated by W_f (`rules.Channel.LOCAL`) at its own relative
    size, so the coupling is the direct pair's; W_f sums n terms forward and backward, so the seed is n^(1/2)."""
    graph = _frozen_between()
    d = derive_for(graph, SGD)
    assert product_pair(graph, "W_1", "W_2") and coupling(d, SGD, "W_1", "W_2") == Mono()
    assert path_reductions(graph, "W_1", "W_2") == {"W_f forward": Mono.of(width=1), "W_f backward": Mono.of(width=1)}
    assert reduction_seed(graph, "W_1", "W_2") == Mono.of(width=Fraction(1, 2)).max(Mono.of(batch=Fraction(1, 2)))
    # in a residual block the other blocks' feedback stays off the pair's path: W_f keeps the relative change, so the
    # coupling is the block's without W_f
    for branch_scale, expected in ((None, Mono()), (Mono.of(depth=Fraction(-1, 2)), Mono.of(depth=Fraction(-1, 2)))):
        d = derive_for(_residual_pair(branch_scale, frozen=True), SGD)
        assert coupling(d, SGD, "W_a", "W_b") == expected


def test_coupling_on_a_stream_loop_without_a_random_matrix():
    """Pre-norm block of two gains: the stream feeds W_a's input back through gains only. Each lr is
    mu / grad = L n (mu 1, grad (L n)^-1), and one W_a step moves W_b's input by its own size (rho = 1), so
    ||C|| = grad_b rho / mu_a = (L n)^-1 (both factors n entries) and x = L n (L n)^-1 = 1."""
    g = Graph()
    d_in, d, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.gain(g.gain(g.norm(h, "ln"), "W_a", (d,)), "W_b", (d,)), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), d_out, "W_out"))
    d = derive_for(g, SGD)
    assert [d.scales[n].mu - d.params[n].grad for n in ("W_a", "W_b")] == [Mono.of(depth=1, width=1)] * 2
    assert coupling(d, SGD, "W_a", "W_b") == Mono()


def test_gradient_linearity_is_declared_not_read_from_the_degree():
    """SGD#Muon has output homogeneity degree 1 (the norm's) but is not linear in the gradient."""
    d = derive_for(_linear_chain(), SGD)
    r = d.params["W_1"]
    for transform, linear in ((Identity(), True), (Grafted(Identity(), Identity()), True),
                              (Grafted(Identity(), Orthogonal()), False), (Orthogonal(), False),
                              (UnitRMS(Identity()), True), (UnitRMS(Identity(), by="actual"), False)):
        assert Chain(transform).gradient_linear(r.param, r.geometry) == linear, transform
    assert sum(Grafted(Identity(), Orthogonal()).output_homogeneity) == 1
    assert not ADAM.gradient_linear(r.param, r.geometry)
    # a normalised sphere step rescales the update to lr * radius; a raw one keeps it to first order
    assert not Sphere(SGD).gradient_linear(r.param, r.geometry)
    assert Sphere(SGD, step=ManifoldStep.RAW).gradient_linear(r.param, r.geometry)
    for manifold, linear in ((Stiefel(), False), (Stiefel(step=ManifoldStep.RAW), True), (SpectralBall(), True)):
        assert Assignment([(lambda p, g: True, SGD, manifold)], "m").gradient_linear(r.param, r.geometry) == linear


def test_reduction_seed_is_the_longest_reduction():
    graph = _linear_chain()
    batch = Mono.of(batch=1)
    # W_1: forward over the fixed input, backward over the growing hidden width; every weight gradient over the batch
    assert reductions(graph, "W_1") == {"fan-in": Mono(), "fan-out": Mono.of(width=1), "examples": batch}
    assert reductions(graph, "W_3") == {"fan-in": Mono.of(width=1), "fan-out": Mono(), "examples": batch}
    half = Mono.of(width=Fraction(1, 2)).max(Mono.of(batch=Fraction(1, 2)))
    for left, right in (("W_1", "W_2"), ("W_2", "W_3")):
        assert reduction_seed(graph, left, right) == half
    assert half.at({"width": Fraction(1)}) == half.at({"batch": Fraction(1)}) == Fraction(1, 2)
    # a gain applies no matrix: only its gradient's sum over examples
    assert reductions(_copied_pair(), "W_1") == {"examples": batch}


def test_reduction_seed_counts_the_reductions_between_the_factors():
    bottleneck = shipped.bottleneck()
    # neither parameter op reduces over the width (a gain; W_2 maps the copies to the outputs): the width sum does
    for name in ("W_1", "W_2"):
        assert "width" not in {axis for length in reductions(bottleneck, name).values() for axis in length.axes}
    # the width sum forward; its backward broadcasts
    summed = {"z forward": Mono.of(width=1), "z backward": Mono()}
    assert path_reductions(bottleneck, "W_1", "W_2") == summed
    assert reduction_seed(bottleneck, "W_1", "W_2") == Mono.of(width=Fraction(1, 2)).max(Mono.of(batch=Fraction(1, 2)))
    # a mean's 1/n multiplier does not shorten the sum
    assert path_reductions(shipped.bottleneck("mean"), "W_1", "W_2") == summed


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
    assert symmetric_pairs(derive_for(_copied_pair(), SGD)) == [("W_1", "W_2", "copies")]
    distinct = _copied_pair(right_zero=False)
    assert symmetric_pairs(derive_for(distinct, SGD)) == []           # W_2's distinct slices split the copies
    assert symmetric_pairs(derive_for(distinct, SGD, init={"W_2": "zero"})) == [("W_1", "W_2", "copies")]
    assert symmetric_pairs(derive_for(_linear_chain(), SGD)) == []    # a pair, but no copies
    zero = Graph()
    d_in, n, d_out = zero.dim("in"), zero.dim("hidden", width=1), zero.dim("out")
    h = zero.linear(zero.input("x", d_in), n, "W_1", zero_init=True)
    zero.loss(zero.linear(h, d_out, "W_2", zero_init=True))
    with pytest.raises(DegenerateInit):        # the exact deadlock, which no rounding seeds: no derivation to read
        derive_for(zero, SGD)


def test_lint_reports_the_seeded_escape():
    graph = _copied_pair()
    (sgd,) = [f for f in lint(graph, SGD) if f.kind == "seeded"]
    scaling = escape_scaling(derive_for(graph, SGD), SGD, "W_1", "W_2")
    assert sgd.params == ("W_1", "W_2") and "'copies'" in sgd.reason and "EXACT_COPIES" in sgd.reason
    assert sgd.scaling == (f"escapes after ln(c / s) / lambda steps, lambda ~ {scaling.growth} (heavy ball: coupling "
                           f"x ~ {scaling.coupling}, 1 - beta1 ~ {scaling.momentum}, decay lr wd ~ {scaling.decay}), "
                           f"seed s ~ u {scaling.seed} (u the unit roundoff); assumes product-pair saddle, uniform "
                           "rounding position")
    (adam,) = [f for f in lint(graph, ADAM) if f.kind == "seeded"]
    assert adam.scaling.startswith("escape time undetermined") and "not linear in the gradient" in adam.scaling
    # where only the decay leaves lambda undetermined (here unequal lr wd exponents), the finding is conditional on it
    d = derive_for(graph, SGD)
    rules = parameterize(d, SGD)
    rules["W_2"] = dataclasses.replace(rules["W_2"], weight_decay=rules["W_2"].weight_decay + Mono.of(width=-1))
    undecayed = escape_scaling(d, SGD, "W_1", "W_2", rules, decayed=False)
    (finding,) = _seeded(d, SGD, rules)
    assert finding.scaling.startswith(f"at base weight decay 0 escapes after ln(c / s) / lambda steps, lambda ~ "
                                      f"{undecayed.growth} (heavy ball: coupling x ~ {undecayed.coupling}, 1 - beta1 ~ "
                                      f"{undecayed.momentum}), seed")
    assert "; under a nonzero one undetermined (lambda is undetermined: W_1 and W_2 have different" in finding.scaling
    assert not [f for f in lint(_copied_pair(right_zero=False), SGD) if f.kind == "seeded"]


def test_escape_scaling_steps_are_the_pair_crossing_at_its_scaled_coupling_and_seed():
    """Algebra only: `EscapeScaling.steps` at each width is the executed crossing of a two-factor pair given the
    coupling and seed its exponents scale to (lr fed in as x0 n^c). Whether a network's escape follows the engine's
    exponents is `test_shipped_escape_is_width_free_and_the_null_never_escapes`."""
    x0, s0, cross = 0.3, 1e-6, -0.5
    for pair_coupling, seed in ((Mono(), Mono.of(width=Fraction(1, 2))), (Mono.of(width=-1), Mono())):
        scaling = EscapeScaling(pair_coupling, seed)
        assert scaling.power == -pair_coupling
        assert [item.name for item in scaling.stated] == ["product-pair saddle", "uniform rounding position"]
        for n in (1, 4, 16, 64):
            lr = x0 * pair_coupling.value({"width": n}) / -cross       # x = lr |cross| for equal rates
            executed = _pair_escape(lr, lr, cross, s0 * seed.value({"width": n}), 1.0)
            assert executed == math.ceil(scaling.steps(x0, s0, {"width": n}))
    fixed = EscapeScaling(Mono(), Mono.of(width=Fraction(1, 2)))
    times = [fixed.steps(x0, s0, {"width": 4 ** k}) for k in range(4)]
    # x = Theta(1): only the log carries width, t falls by (1/2) ln 4 / lambda per factor 4
    assert np.diff(times) == pytest.approx([-0.5 * math.log(4) / math.log1p(x0)] * 3)
    vanishing = EscapeScaling(Mono.of(width=-1), Mono())
    # x -> 0: t ~ n ln(1/s0) / x0, the power law n^power times the log
    assert vanishing.steps(x0, s0, {"width": 1e6}) / 1e6 == pytest.approx(math.log(1 / s0) / x0, rel=1e-5)
    # heavy ball with decay: steps are the executed crossing, lambda ~ x / max(sqrt x, 1 - beta1, lr wd)
    decayed = EscapeScaling(Mono.of(width=-1), Mono(), Mono.of(width=Fraction(-1, 2)), Mono.of(width=-1))
    assert decayed.growth == Mono.of(width=Fraction(-1, 2))
    for n in (1, 16, 256):
        lr = x0 * decayed.coupling.value({"width": n}) / -cross
        beta, decay = 1 - 0.1 * decayed.momentum.value({"width": n}), 0.2 * decayed.decay.value({"width": n})
        # between two thresholds, past the empty buffer's transient (as `test_momentum_growth_matches_executed_heavy_ball`)
        early, late = (_pair_escape(lr, lr, cross, s0, threshold, beta, decay) for threshold in (1e-3, 1.0))
        steps = [decayed.steps(x0, s0, {"width": n}, threshold, 0.9, 0.2) for threshold in (1e-3, 1.0)]
        assert late - early == pytest.approx(steps[1] - steps[0], abs=1.5)
    with pytest.raises(ValueError, match="grows along width"):
        EscapeScaling(Mono.of(width=1), Mono())
    with pytest.raises(ValueError, match="outgrows the coupling"):
        EscapeScaling(Mono.of(width=-1), Mono(), Mono(), Mono.of(width=Fraction(-1, 2)))


def _tolerance(lam: float, seeds: int, means: int = 2) -> float:
    """4 standard deviations of a seed-mean of escape steps (``means`` = 2: of a difference of two): one seed's step
    varies by ln|Z| / lambda (Z the Gaussian projection of the seed on the mode, sd pi / sqrt(8)) plus the integer
    crossing (uniform, variance 1/12). Measured on the shipped path at 40 seeds: per-seed sd of measured minus
    predicted steps 1.5-2.3 against this 2.0."""
    return 4 * math.sqrt(means / seeds * (math.pi ** 2 / 8 / lam ** 2 + 1 / 12))


def test_shipped_escape_is_width_free_and_the_null_never_escapes():
    """`GraphModel` + `EngineOptimizer` (SGD, heavy ball) under the engine's rules, from the symmetric saddle of
    `shipped.bottleneck` (`symmetric_pairs` finds its pair): fixed-order fp32 and native bf16 keep the copies bitwise
    identical and never escape; stochastic rounding of the stored weights to bf16's grid seeds the escape, at the step
    `shipped.predicted_steps` gives from x read off the shipped lrs (Theta(1) in width), the same at n = 64 and 1024."""
    assert symmetric_pairs(shipped.derived()[1]) == [("W_1", "W_2", "copies")]
    for width in (64, 1024):
        for dtype in (torch.float32, torch.bfloat16):
            assert shipped.run(shipped.saddle(width, 0, dtype), 100) == (None, True)
    seeds = range(10)
    runs = {width: [shipped.stochastic_escape(width, seed, 8, 100) for seed in seeds] for width in (64, 1024)}
    measured = {width: np.mean([t for _, (t, _) in r]) for width, r in runs.items()}
    predicted = {width: np.mean([shipped.predicted_steps(s, 2.0 ** -8) for s, _ in r]) for width, r in runs.items()}
    lam = min(shipped.log_growth(s) for r in runs.values() for s, _ in r)
    for width in runs:
        assert abs(measured[width] - predicted[width]) < _tolerance(lam, len(seeds), 1), (measured, predicted)
    gap = (measured[1024] - measured[64]) - (predicted[1024] - predicted[64])
    assert abs(gap) < _tolerance(lam, len(seeds)), (measured, predicted)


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
    """Two stochastic-rounding grids 6 bits apart: the escape step moves by 6 ln 2 / lambda."""
    seeds = range(10)
    runs = {bits: [shipped.stochastic_escape(64, seed, bits, 100) for seed in seeds] for bits in (11, 17)}
    lam = np.mean([shipped.log_growth(s) for r in runs.values() for s, _ in r])
    shift = np.mean([t for _, (t, _) in runs[17]]) - np.mean([t for _, (t, _) in runs[11]])
    assert abs(shift - 6 * math.log(2) / lam) < _tolerance(lam, len(seeds))


def test_shuffled_escape_shift_is_the_reduction_seed_ratio():
    """Shuffled fp32 reductions on the shipped path split the copies; from n = 64 to 512 the seed grows as the engine's
    `reduction_seed` (the width sum, n^(1/2)), so the escape comes ln(seed(512) / seed(64)) / lambda steps earlier.
    Each step reseeds at the same relative size at both widths, a constant that cancels in the shift."""
    graph, _ = shipped.derived()
    grown = reduction_seed(graph, "W_1", "W_2").value({"width": 512 / 64, "batch": 1.0})
    seeds = range(16)
    runs = {width: [shipped.shuffled_escape(width, seed, 100) for seed in seeds] for width in (64, 512)}
    assert all(escaped is not None and not identical for r in runs.values() for _, (escaped, identical) in r)
    lam = np.mean([shipped.log_growth(s) for r in runs.values() for s, _ in r])
    shift = np.mean([t for _, (t, _) in runs[64]]) - np.mean([t for _, (t, _) in runs[512]])
    lowest = min(shipped.log_growth(s) for r in runs.values() for s, _ in r)
    assert abs(shift - math.log(grown) / lam) < _tolerance(lowest, len(seeds)), (shift, math.log(grown) / lam)


def test_engine_coupling_exponent_matches_the_shipped_coupling():
    _, d = shipped.derived()
    exponent = coupling(d, SGD, "W_1", "W_2")
    assert exponent == Mono()
    x = {width: np.mean([shipped.saddle(width, seed).coupling for seed in range(3)]) for width in (64, 1024)}
    assert x[1024] / x[64] == pytest.approx(exponent.value({"width": 16}), rel=0.2)
