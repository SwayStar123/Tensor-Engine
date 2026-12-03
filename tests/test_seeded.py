import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments import seeded_escape_curved as curved
from experiments import seeded_escape_shipped as shipped
from tensor_engine import ADAM, SGD, Mono, derive_for, lint, primitives, seeded, torch_ops
from tensor_engine.assumptions import ATTAINED_ACT_CHANGE, ATTAINED_ACT_VJP
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.calculus import (Assignment, Chain, Grafted, Identity, ManifoldStep, MemoryClass, Orthogonal,
                                    SpectralBall, Sphere, Stiefel)
from tensor_engine.errors import DerivationError, LimitRefusal
from tensor_engine.filter_transforms import Corrected
from tensor_engine.graph import ONE_HOT, POSITION_INDEX, Graph, along_scale
from tensor_engine.linting import _seeded
from tensor_engine.model_zoo.models import mlp
from tensor_engine.onset import DegenerateInit, linearized_log_growth_factor
from tensor_engine.param_geometry import LOOKUP_ENCODINGS, op_share, sequence_uses
from tensor_engine.parameterization import parameterize
from tensor_engine.relative import Relative
from tensor_engine.sde import TrainingScale, schedule
from tensor_engine.seeded import (EscapeScaling, NotAPair, blocks, coupling, escape_scaling, escape_steps, momentum_log_growth,
                                  pair_path, path_reductions, reduction_seed, reductions, reordered_sum_seed,
                                  stochastic_rounding_seed, symmetric_pairs)
from tensor_engine.solve import StateReadings
from tensor_engine.update_norms import Clipped, UnitRMS
from tests import bands
from tools.desiderata_scan import MODEL_ZOO

pytestmark = pytest.mark.usefixtures("one_thread")


def _pair_escape(left_lr, right_lr, cross, seed, threshold, beta=0.0, decay=0.0):
    """First step at which GD (heavy ball, decoupled decay: both factors times 1 - decay before the step, as
    `EngineOptimizer`) on the bilinear pair, seeded on its unstable direction, reaches threshold."""
    direction = np.array([math.sqrt(left_lr), math.sqrt(right_lr)])
    state = seed * direction / np.linalg.norm(direction)
    momentum = np.zeros(2)
    for step in range(400_000):
        if np.linalg.norm(state) >= threshold:
            return step
        grad = cross * state[::-1]
        momentum = beta * momentum + grad
        state = (1 - decay) * state - np.array([left_lr, right_lr]) * momentum
    raise AssertionError("no escape")


def test_escape_steps_is_the_executed_bilinear_pair_crossing():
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
    # y is Gaussian: the mean square over N draws has relative error sqrt(2 / N), the RMS half of it; the -1 in the
    # finite geometric sum is ~1e-11
    assert rms == pytest.approx(math.exp(-lam * (target - math.floor(target))),
                                rel=bands.second_moment_rel(trials, 3) / 2)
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
    """The engine's batch/duration schedule for SGD (weak force, batch fixed) grows x / (1 - beta1)^2, so its heavy-ball
    pair is in the square-root regime, lambda ~ sqrt(x) (`EscapeScaling.growth`), not x (GD) or x / (1 - beta1); an
    executed heavy-ball pair at the schedule's lr and beta1 grows at that rate. (Only the regime is checked here: the
    lr's heavy-ball gain is checked by `test_heavy_ball_displacement_is_iso_horizon`.)"""
    exponents = schedule(Identity(), TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
    x, momentum = (Mono.of(tokens=e.get("tokens")) for e in (exponents.lr, exponents.one_minus_beta1))
    growth = EscapeScaling(x, Mono(), momentum, gradient_regimes=()).growth
    assert growth == x * Fraction(1, 2)      # the sqrt(x) branch of x / max(sqrt x, 1 - beta1, lr wd)
    rates = {}
    for tokens in (4 ** 6, 4 ** 8):
        lr = 0.2 * x.value({"tokens": tokens})              # x = lr |cross| = lr / 2
        beta = 1 - 0.1 * momentum.value({"tokens": tokens})
        early, late = (_pair_escape(lr, lr, -0.5, 1e-12, threshold, beta) for threshold in (1e-8, 1e-2))
        rates[tokens] = math.log(1e6) / (late - early)
    assert math.log(rates[4 ** 8] / rates[4 ** 6]) / math.log(16) == pytest.approx(float(growth.get("tokens")), abs=0.03)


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
        # the RMS's band is half the mean square's, read from the draws (x is iid)
        seed = stochastic_rounding_seed(u)
        assert math.sqrt(np.mean(diff ** 2)) == pytest.approx(seed, rel=bands.mean_rel(diff ** 2, seed ** 2, tests=2) / 2)


def _linear_chain(stop: bool = False):
    """x -> W_1 -> W_2 -> W_3 (hidden widths grow), no nonlinearity; ``stop``: a detach between W_1 and W_2."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_1")
    h = g.linear(g.stop_gradient(h) if stop else h, n, "W_2")
    g.loss(g.linear(h, d_out, "W_3"), CROSS_ENTROPY)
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
    h = g.expand(g.linear(g.input("x", d_in), d, "W_0"), (copies, d), "h", new=(0,))
    h = g.gain(h, "W_1", (copies, d))
    g.loss(g.linear(h, d_out, "W_2", zero_init=right_zero))
    return g


def _curved_pair(between: str):
    """x -> W_1 -> ``between`` -> W_2: "square" multiplies W_1's output by itself, "norm" normalises it (no gain),
    "dropout" and "rope" are linear in it, "dead end" also feeds an activation that reaches nothing."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_1")
    if between == "dead end":
        g.act(h, "tanh", "unused")
    else:
        h = {"square": lambda: g.mul(h, h, "sq"), "norm": lambda: g.norm(h, "ln", gain=False),
             "dropout": lambda: g.dropout(h, 0.1, "drop"), "rope": lambda: g.rope(h, "rot", n)}[between]()
    g.loss(g.linear(h, d_out, "W_2"))
    return g


def _neuron(between: str):
    """`curved.neuron("tanh")` with ``between`` on the copies before phi: a frozen random "bias" over them, or a "mul"
    by an input carrying them; either splits the copies at first order."""
    g = Graph()
    d_in, d, copies, d_out = g.dim("in"), g.dim("d", width=1), g.dim("copies"), g.dim("out")
    x = g.linear(g.input("x", d_in, encoding="dense"), d, "W_0")
    g.freeze("W_0")
    h = g.gain(g.expand(x, (copies, d), "h", new=(0,)), "W_1", (copies, d))
    z = g.feature_reduce(h, d, copies, "z", "sum", (-1,), False)
    if between == "bias":
        z = g.bias(z, "b", (copies,), zero_init=False)
        g.freeze("b")
    else:
        z = g.mul(z, g.input("r", copies, encoding="dense"), "rz")
    g.loss(g.linear(g.act(z, "tanh", "a"), d_out, "W_2", zero_init=True))
    return g


def test_pair_path_is_read_from_the_graph():
    frozen_bias = mlp(depth=3)
    frozen_bias.freeze("b_h1")
    accepted = [
        (_linear_chain(), "W_1", "W_2", []),
        (_residual_pair(), "W_a", "W_b", []),
        (mlp(depth=3, biases=False), "W_h1", "W_h2", ["act"]),
        (frozen_bias, "W_h1", "W_h2", ["bias", "act"]),
        (_skip_pair(), "W_1", "W_2", ["add"]),           # affine in the path input: a constant Jacobian
        (_curved_pair("norm"), "W_1", "W_2", ["norm"]),
        (_curved_pair("dropout"), "W_1", "W_2", ["dropout"]),
        (_curved_pair("rope"), "W_1", "W_2", ["rope"]),
        (_curved_pair("dead end"), "W_1", "W_2", []),     # a branch that never reaches W_2 is no part of the path
        (curved.neuron("tanh"), "W_1", "W_2", ["feature_reduce", "act"]),
    ]
    for graph, left, right, kinds in accepted:
        assert [op.kind for op, _ in pair_path(graph, left, right)] == kinds
    rejected = [
        (mlp(depth=3), "W_h1", "W_h2", r"b_h1 \(bias\) after W_h1 trains"),
        (_linear_chain(), "W_1", "W_3", r"W_2 \(linear\) after W_1 trains"),
        (_linear_chain(), "W_2", "W_1", r"W_3 \(linear\) after W_2 trains"),
        (_linear_chain(stop=True), "W_1", "W_2", "stop_gradient.* after W_1 stops the gradient"),
        (_residual_pair(), "W_b", "W_out", "after W_b enters the depth-repeated stream"),
        (_skip_pair(residual=True), "W_1", "W_2", r"z \(residual\) after W_1 enters the depth-repeated stream"),
        (_curved_pair("square"), "W_1", "W_2", r"sq \(mul\) after W_1 is reached through two of its inputs"),
    ]
    for graph, left, right, why in rejected:
        with pytest.raises(NotAPair, match=why):
            pair_path(graph, left, right)


def _mode_x(cross: np.ndarray, curvature: np.ndarray) -> float:
    """-lambda_min of the mode map's M = [[Y, X^T], [X, 0]] (`seeded.blocks`)."""
    zero = np.zeros((cross.shape[0], cross.shape[0]))
    return -np.linalg.eigvalsh(np.block([[curvature, cross.T], [cross, zero]]))[0]


def test_mode_eigenvalue_follows_the_block_exponents():
    """x = -lambda_min(M) lies in [s^2 / (|y| + s), |y| + s] (s = sigma_max(X), |y| = ||Y||) whatever Y's sign, so
    x ~ s wherever ||Y|| = O(s) (ties included); beyond, Y's sign picks the end: x ~ s^2 / y for Y >= 0, x ~ |y| for
    Y <= 0, which is why `coupling` reports those rays undetermined."""
    rng = np.random.default_rng(3)
    cross = rng.normal(size=(3, 6))
    cross /= np.linalg.norm(cross, 2)
    root = rng.normal(size=(6, 6))
    indefinite = (root + root.T) / np.linalg.norm(root + root.T, 2)
    positive = np.eye(6) + indefinite / 2          # eigenvalues in [1/2, 3/2]
    for name, curvature in (("positive", positive), ("negative", -positive), ("indefinite", indefinite)):
        for c, a in ((-1, -1), (-1, -1.5), (-1, -0.5)):
            xs = []
            for n in (1e4, 1e6):
                s, y = n ** c, n ** a * np.linalg.norm(curvature, 2)
                x = _mode_x(s * cross, n ** a * curvature)
                assert s * s / (y + s) <= x * (1 + 1e-9) and x <= (y + s) * (1 + 1e-9), (name, c, a, n)
                xs.append(x)
            slope = math.log(xs[1] / xs[0]) / math.log(100)
            expected = c if a <= c else {"positive": 2 * c - a, "negative": a}.get(name)
            if expected is not None:
                assert slope == pytest.approx(expected, abs=0.02), (name, c, a, slope)
            else:       # indefinite: its negative part sets x ~ y
                assert 2 * c - a - 0.02 <= slope <= a + 0.02


def test_curvature_outgrowing_the_cross_block_leaves_lambda_undetermined():
    """Slowing the right factor's lr by n^-1 shrinks the cross block to n^(-1/2) while the left's curvature block
    stays Theta(1): lambda then hangs on the curvature's sign. Without a curved op there is no such block."""
    d = curved.derived("bounded_decay")[1]
    rules = parameterize(d, SGD)
    assert tuple(r.value for r in blocks(d, SGD, "W_1", "W_2", rules)) == (Mono(), Mono())
    slow = dict(rules, W_2=dataclasses.replace(rules["W_2"], lr=rules["W_2"].lr + Mono.of(width=-1)))
    assert tuple(r.value for r in blocks(d, SGD, "W_1", "W_2", slow)) == (Mono.of(width=Fraction(-1, 2)), Mono())
    with pytest.raises(DerivationError, match="curvature block y ~ 1 outgrows the cross block"):
        coupling(d, SGD, "W_1", "W_2", slow)
    with pytest.raises(DerivationError, match="curvature block"):
        escape_scaling(d, SGD, "W_1", "W_2", slow, decayed=False)
    linear = derive_for(_copied_pair(), SGD)
    rules = parameterize(linear, SGD)
    slow = dict(rules, W_2=dataclasses.replace(rules["W_2"], lr=rules["W_2"].lr + Mono.of(width=-1)))
    cross, diagonal = blocks(linear, SGD, "W_1", "W_2", slow)
    assert cross.value == Mono.of(width=Fraction(-1, 2)) and diagonal is None
    for between in ("dropout", "rope"):          # linear in the path input, though not affine: no curvature block
        assert blocks(derive_for(_curved_pair(between), SGD), SGD, "W_1", "W_2")[1] is None, between


def test_coupling_exponents_follow_the_derivation():
    d = derive_for(_linear_chain(), SGD)
    assert coupling(d, SGD, "W_1", "W_2").value == Mono()
    training = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    exponents = schedule(Identity(), training)
    rules = parameterize(d, SGD, training=training)
    assert coupling(d, SGD, "W_1", "W_2", rules).value == exponents.lr
    scaling = escape_scaling(d, SGD, "W_1", "W_2")
    # the derivation's own rules: fixed beta1, and lr wd fixed in width (decay radius "update")
    assert (scaling.coupling, scaling.momentum, scaling.decay, scaling.growth) == (Mono(), Mono(), Mono(), Mono())
    assert escape_scaling(d, SGD, "W_1", "W_2", decayed=False).decay is None
    with pytest.raises(DerivationError, match="B\\^2 D\\^\\(-3/2\\) grows along batch"):     # lr ~ B^2: no stable step map
        escape_scaling(d, SGD, "W_1", "W_2", rules)
    with pytest.raises(DerivationError, match="undetermined: W_1's lr is undetermined"):     # A / sigma not stated
        escape_scaling(d, SGD, "W_1", "W_2", parameterize(d, SGD, training=TrainingScale()))
    with pytest.raises(DerivationError, match="undetermined"):
        coupling(derive_for(_linear_chain(), ADAM), ADAM, "W_1", "W_2")
    # an activation between the factors: its curvature block ties the cross block (both Theta(1) under muP)
    curved_d = derive_for(mlp(depth=3, act="bounded_decay", biases=False), SGD)
    assert tuple(r.value for r in blocks(curved_d, SGD, "W_h1", "W_h2")) == (Mono(), Mono())
    half = derive_for(_residual_pair(Mono.of(depth=Fraction(-1, 2))), SGD)
    assert coupling(half, SGD, "W_a", "W_b").value == Mono.of(depth=Fraction(-1, 2))
    complete = derive_for(_residual_pair(), SGD)
    assert coupling(complete, SGD, "W_a", "W_b").value == Mono()


def test_the_seeded_escape_states_the_training_backward_reading_it_evaluates():
    """The escape reads the pair's training-scale gradients, so its statements carry that scale's backward reading,
    whatever scale the derivation itself was read at."""
    from dataclasses import replace

    from tensor_engine.assumptions import GradientScale, TRAINED_RANDOM_BACKWARD_INDEPENDENCE
    from tensor_engine.solve import evaluate_resolved

    graph = _linear_chain()
    derived = derive_for(graph, SGD)
    at_init = evaluate_resolved(graph, derived.scales, replace(derived.assumptions, gradient_scale=GradientScale.INIT),
                                derived.evaluated_factors)
    assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE not in at_init.stated
    for d in (derived, at_init):
        assert TRAINED_RANDOM_BACKWARD_INDEPENDENCE in escape_scaling(d, SGD, "W_1", "W_2", decayed=False).stated


@pytest.mark.parametrize("fn", ["tanh", "relu6"])
def test_seeded_state_gradient_reads_matched_vjp_energy(fn):
    """The executed controls: a VJP keeps a vanishing share (tanh saturated at log(n) / 2) or none (relu6 past 6) of a
    cotangent, what `ATTAINED_ACT_VJP` excludes; the blocks read the VJP attained only given it, stated on each."""
    for n in (16, 256):
        x0 = math.log(n) / 2 if fn == "tanh" else 8.
        h = torch.ones(n, dtype=torch.float64)
        right = h.new_tensor([x0 + 1, x0 - 1]).reshape(2, 1).expand(2, n).clone().div_(n).requires_grad_()
        projection = h.new_full((n, 2), 0.5)
        projection[1:, 1] = -0.5
        z = torch_ops.linear(torch_ops.linear(h, right, 1, 1), projection, 1, 1)
        torch.testing.assert_close(z[1:], torch.ones_like(z[1:]))
        dy = torch.zeros_like(z)
        dy[0] = math.sqrt(n)
        (unfiltered,) = torch.autograd.grad(z, right, dy, retain_graph=True)
        activated = torch_ops.act(z, fn)
        assert activated.square().mean() >= activated[1].square() / 2
        (actual,) = torch.autograd.grad(activated, right, dy)
        if fn == "tanh":
            assert actual.count_nonzero() == actual.numel()
            torch.testing.assert_close(actual / unfiltered, torch.full_like(actual, 4 * n / (n + 1) ** 2))
        else:
            assert actual.count_nonzero() == 0 and unfiltered.count_nonzero() == unfiltered.numel()

    g = Graph()
    one, two, n = g.dim("in", base_size=1), g.dim("two", base_size=2), g.dim("width", width=1)
    left = g.linear(g.input("x", one, encoding="dense"), n, "W_1")
    right = g.linear(left, two, "W_2")
    g.loss(g.act(g.linear(right, n, "P"), fn), MSE)
    g.freeze("P")
    d = derive_for(g, SGD)
    d = dataclasses.replace(d, stated=tuple(s for s in d.stated if s != ATTAINED_ACT_VJP))
    cross, diagonal = blocks(d, SGD, "W_1", "W_2")
    assert diagonal is None and ATTAINED_ACT_VJP in cross.stated
    assert ATTAINED_ACT_VJP in coupling(d, SGD, "W_1", "W_2").stated
    assert ATTAINED_ACT_VJP in escape_scaling(d, SGD, "W_1", "W_2", decayed=False).stated


def test_seeded_reads_an_activation_change_between_the_factors_given_its_premise():
    """Saturated tanh keeps a vanishing share of a change (the executed control), what `ATTAINED_ACT_CHANGE` excludes:
    the blocks read the change attained only given it, stated on the cross block."""
    for n in (16, 256):
        z = torch.tensor([math.log(n) / 2], dtype=torch.float64)
        change = torch_ops.act(z + 1, "tanh") - torch_ops.act(z, "tanh")
        assert 0 < change.item() < 2 / n
    cross, _ = blocks(curved.derived("tanh")[1], SGD, "W_1", "W_2")
    assert ATTAINED_ACT_CHANGE in cross.stated


def test_a_training_state_the_engine_cannot_evaluate_leaves_lambda_undetermined(monkeypatch):
    """Each failure of `blocks`' training state is a reported undetermined lambda, as `path_change`'s is: a factor
    no gradient reaches (held at its init: `onset.untrained`), a frozen one, a state without its gradient, and the
    state's own `DerivationError` (also through lint)."""
    def chain(stop: bool, freeze: str | None = None):
        g = Graph()
        d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
        h = g.linear(g.linear(g.input("x", d_in), n, "W_1"), n, "W_2")
        g.loss(g.linear(g.stop_gradient(h) if stop else h, d_out, "W_3"))
        if freeze:
            g.freeze(freeze)
        return derive_for(g, SGD)

    with pytest.raises(DerivationError, match=r"W_1: lambda is undetermined: it has no update \(no gradient reaches it: "
                                         r"held at its init\)"):
        blocks(chain(stop=True), SGD, "W_1", "W_2")
    with pytest.raises(DerivationError, match=r"W_2: lambda is undetermined: it has no update \(frozen\)"):
        blocks(chain(stop=False, freeze="W_2"), SGD, "W_1", "W_2")

    def failing(*args):
        raise DerivationError("invalid training state: probe")

    monkeypatch.setattr(seeded, "state", failing)
    with pytest.raises(DerivationError, match="lambda is undetermined: invalid training state: probe"):
        blocks(derive_for(_copied_pair(), SGD), SGD, "W_1", "W_2")
    (finding,) = [f for f in lint(_copied_pair(), SGD) if f.kind == "seeded"]
    assert finding.scaling.startswith("escape time undetermined (lambda is undetermined: invalid training state: probe")
    monkeypatch.setattr(seeded, "state", lambda *args: StateReadings({}, {}, {}, {}, ()))
    with pytest.raises(DerivationError, match="W_1: lambda is undetermined: no gradient reaches it at the training state"):
        blocks(derive_for(_copied_pair(), SGD), SGD, "W_1", "W_2")


def _frozen_between():
    """x -> W_1 -> W_f (frozen, n x n) -> W_2: the pair's path runs through a fixed random matrix."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.linear(g.input("x", d_in), n, "W_1"), n, "W_f")
    g.freeze("W_f")
    g.loss(g.linear(h, d_out, "W_2"))
    return g


def test_a_frozen_matrix_between_the_factors_rotates_the_change_and_sums_its_fans():
    """The change W_1's update sets reaches W_2's input rotated by W_f (`rules.Channel.LOCAL`), read upper-only (a
    random matrix on a change built through it: no lower bound), so the coupling refuses; W_f sums n terms forward and
    backward, so the seed is n^(1/2)."""
    graph = _frozen_between()
    d = derive_for(graph, SGD)
    assert pair_path(graph, "W_1", "W_2")
    # the change through W_f reads `propagation_split` / `linear_init_forward`, upper_only: no premise attains it
    with pytest.raises(DerivationError, match="W_1's change at W_f is upper bound"):
        coupling(d, SGD, "W_1", "W_2")
    assert path_reductions(graph, "W_1", "W_2") == {"W_f forward": Mono.of(width=1), "W_f backward": Mono.of(width=1)}
    assert reduction_seed(graph, "W_1", "W_2") == Mono.of(width=Fraction(1, 2)).max(Mono.of(batch=Fraction(1, 2)))
    # in a residual block too, the pair's path runs through W_f's upper-only propagation
    for branch_scale in (None, Mono.of(depth=Fraction(-1, 2))):
        d = derive_for(_residual_pair(branch_scale, frozen=True), SGD)
        with pytest.raises(DerivationError, match="W_a's change at W_f is upper bound"):
            coupling(d, SGD, "W_a", "W_b")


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
    assert coupling(d, SGD, "W_a", "W_b").value == Mono()


def test_gradient_linearity_is_declared_not_read_from_the_degree():
    """SGD#Muon has output gradient grade 1 (the norm's) but is not linear in the gradient; a wrapper is linear
    only where its own map is (a prefilter, a constant or weight-set scale) and its inner is."""
    d = derive_for(_linear_chain(), SGD)
    r = d.params["W_1"]
    fixed = Identity(memory_class=MemoryClass.FIXED)
    for transform, linear in ((Identity(), True), (Grafted(Identity(), Identity()), True),
                              (Grafted(Identity(), Orthogonal()), False), (Orthogonal(), False),
                              (UnitRMS(Identity()), True), (UnitRMS(fixed, by="actual"), False),
                              (Corrected(Identity()), True), (Corrected(), False),
                              (Relative(Identity(), normalised=False), True), (Relative(fixed), False),
                              (Clipped(Identity()), False)):
        assert Chain(transform).gradient_linear(r.param, r.geometry) == linear, transform
    assert Grafted(Identity(), Orthogonal()).output.grade.gradient == 1
    assert not ADAM.gradient_linear(r.param, r.geometry)
    # a normalised sphere step rescales the update to lr * radius; a raw one keeps it to first order
    assert not Sphere(SGD).gradient_linear(r.param, r.geometry)
    assert Sphere(SGD, step=ManifoldStep.RAW).gradient_linear(r.param, r.geometry)
    for manifold, linear in ((Stiefel(), False), (Stiefel(step=ManifoldStep.RAW), True), (SpectralBall(), True)):
        assert Assignment([(lambda p, g: True, SGD, manifold)], "m").gradient_linear(r.param, r.geometry) == linear


def test_reduction_seed_is_the_longest_reduction():
    graph = _linear_chain()
    batch = Mono.of(batch=1)
    # W_1 reads the one-hot input: a column, no forward sum; backward over the growing hidden width; every weight
    # gradient over the batch (W_1's rows: one fixed-size id's share of it)
    assert reductions(graph, "W_1") == {"fan-out": Mono.of(width=1), "examples": batch}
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


def test_a_detached_use_has_no_weight_gradient_reduction():
    g = _linear_chain()
    next(op for op in g.ops if op.param is not None and op.param.name == "W_2").attrs["parameter_detached"] = True
    with pytest.raises(DerivationError, match="W_2: its use is detached"):
        reductions(g, "W_2")


def test_reduction_seed_counts_the_selected_addends_of_a_routed_use():
    """A use carrying a route's selection sums nonzero addends only at the positions selecting the member, its share
    k / N (`op_share`) of its hard uses (P_eff is no addend count): counted for the router, full support apart from the
    selection; a stack of members declares no support, so its count is refused."""
    g = Graph(positions=Mono.of(coherent=1), uses=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    g.loss(g.route(scores, g.grouped(x, experts, d, "expert"), experts, g.dim("top", base_size=2, top=1), "routed"),
           CROSS_ENTROPY)
    router = next(op for op in g.ops if op.param is not None and op.param.name == "router")
    share = op_share(router).scale
    assert share == Mono.of(experts=-1)     # B a / N, a fixed
    assert reductions(g, "router")["examples"] == g.batch + sequence_uses(router) + share == Mono.of(
        batch=1, positions=1, experts=-1)
    with pytest.raises(DerivationError, match="expert: grouped expert declares no full or column gradient support"):
        reductions(g, "expert")
    assert reductions(_linear_chain(), "W_2")["examples"] == Mono.of(batch=1)      # one use per example, no routing


def test_examples_are_the_weight_gradients_hard_addends():
    """A gain then a linear over seq positions per example sum their weight gradients over B seq addends (the hard
    `uses`), whatever P_eff; a frontend-style count holding the batch counts it once (`sequence_uses`), also after
    `Graph.along` merges the batch with seq (it records the batch factor before projecting: t^2, not B t^2)."""
    rates = {"batch": Fraction(1), "seq": Fraction(1)}
    for uses in (Mono.of(seq=1), Mono.of(batch=1, seq=1)):
        g = Graph(uses=uses)
        d = g.dim("d", width=1)
        g.loss(g.linear(g.gain(g.input("x", d, encoding="dense"), "W_1", (d,)), d, "W_2"))
        hard = Mono.of(batch=1, seq=1)
        for graph, expected in ((g, hard), (g.along(rates), along_scale(hard, rates))):
            for op in graph.ops:
                assert primitives.of(op).gradient_positions(op, graph) == Mono()     # P_eff fixed: the old reading's B
                assert reductions(graph, op.param.name)["examples"] == graph.batch + sequence_uses(op) == expected
    # a scalar gain broadcast over the width sums over its copies too (`Graph._parameter_uses`)
    g = Graph()
    d = g.dim("d", width=1)
    g.loss(g.linear(g.gain(g.input("x", d, encoding="dense"), "W_1", ()), d, "W_2"))
    assert reductions(g, "W_1")["examples"] == Mono.of(batch=1, width=1)


def test_a_lookups_examples_count_one_entrys_addends():
    """A table read at position ids gives each entry one use per sequence: B addends, not B seq; a token table's row
    the uses holding its id (`LookupLaw`, under `UNIFORM_IDS`). The forward selects a column: no fan-in sum."""
    seq = Mono.of(seq=1)
    for encoding, ids in ((POSITION_INDEX, Mono.of(seq=1)), (ONE_HOT, Mono.of(vocab=1))):
        g = Graph(seq=seq, uses=seq)
        d = g.dim("d", width=1)
        x = g.input("ids", g.dim("ids", **dict(ids.powers)), encoding=encoding)
        g.loss(g.linear(g.linear(x, d, "table"), d, "W"))
        table = next(op for op in g.ops if op.param.name == "table")
        assert reductions(g, "table") == {
            "fan-out": Mono.of(width=1),
            "examples": g.batch + sequence_uses(table) + LOOKUP_ENCODINGS[encoding].share(ids, sequence_uses(table))}
        assert reductions(g, "W")["examples"] == Mono.of(batch=1, seq=1)
    assert reductions(g, "table")["examples"] == Mono.of(batch=1, seq=1, vocab=-1)
    # a gain on the ids declares no column gradient: refused, not counted densely
    g = Graph(seq=seq, uses=seq)
    d = g.dim("d", width=1)
    g.loss(g.linear(g.gain(g.input("ids", d, encoding=POSITION_INDEX), "G", (d,)), d, "W"))
    with pytest.raises(DerivationError, match="G: gain .* reads lookup input ids without declaring a column gradient"):
        reductions(g, "G")


def test_reductions_refuse_a_use_whose_gradient_carries_its_own_share():
    """A pool's bias reads a share of the positions (its slots), a depth read's query sums its sources within one
    use: neither declares full or column `gradient_support`, so the plain count would be wrong and is refused; the
    plain linear and gain beside them are counted."""
    g = Graph(uses=Mono.of(seq=1))
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "W_in")
    pooled = g.pool(h, g.linear(h, d, "W_logits", zero_init=True), g.dim("block", compression=1), "pooled",
                    zero_init=False)
    g.loss(g.linear(g.gain(pooled, "G", (d,)), g.dim("classes"), "W_out"))
    bias = next(op for op in g.ops if op.kind == "pool")
    with pytest.raises(DerivationError, match=f"{bias.param.name}: pool pooled declares no full or column gradient"):
        reductions(g, bias.param.name)
    for name in ("W_in", "W_logits", "G", "W_out"):
        assert reductions(g, name)["examples"] == Mono.of(batch=1, seq=1)
    g = Graph()
    stack = g.depth_stack(g.input("x", g.dim("hidden", width=1)), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_read(stack, "read", zero_init=False))
    with pytest.raises(DerivationError, match="read: depth_read read declares no full or column gradient"):
        reductions(g, "read")


def test_symmetric_pairs_map_the_limits_index_space_refusal_to_the_derivation_layers(monkeypatch):
    def refuse(graph):
        raise LimitRefusal("axis links join different dims")
    d = derive_for(_copied_pair(), SGD)
    monkeypatch.setattr("tensor_engine.seeded.index_spaces", refuse)
    with pytest.raises(DerivationError, match="join different dims"):
        symmetric_pairs(d)


def _twice_used_pair() -> Graph:
    """W_1 used by two gains before W_2: a pair whose seeded escape the theory cannot read."""
    g = Graph()
    d_in, d, copies, d_out = g.dim("in"), g.dim("d", width=1), g.dim("copies"), g.dim("out")
    h = g.expand(g.linear(g.input("x", d_in), d, "W_0"), (copies, d), "h", new=(0,))
    h = g.gain(g.gain(h, "W_1", (copies, d)), "W_1b", (copies, d), param_name="W_1")
    g.loss(g.linear(h, d_out, "W_2", zero_init=True))
    return g


def test_a_factor_used_twice_is_a_pair_with_an_undetermined_escape():
    g = _twice_used_pair()
    assert symmetric_pairs(derive_for(g, SGD)) == [("W_1", "W_2", "copies")]
    (finding,) = [f for f in lint(g, SGD) if f.kind == "seeded"]
    assert finding.params == ("W_1", "W_2")
    assert finding.scaling == ("escape time undetermined (W_1: a seeded escape needs a parameter with one use, "
                               "found 2)")


def test_symmetric_pairs_need_copies_and_equal_right_slices():
    assert symmetric_pairs(derive_for(_copied_pair(), SGD)) == [("W_1", "W_2", "copies")]
    distinct = _copied_pair(right_zero=False)
    assert symmetric_pairs(derive_for(distinct, SGD)) == []           # W_2's distinct slices split the copies
    assert symmetric_pairs(derive_for(distinct, SGD, init={"W_2": "zero"})) == [("W_1", "W_2", "copies")]
    assert symmetric_pairs(derive_for(_linear_chain(), SGD)) == []    # a pair, but no copies
    for fn in ("relu", "tanh"):                                         # a neuron's phi between the factors
        assert symmetric_pairs(curved.derived(fn)[1]) == [("W_1", "W_2", "copies")]
    for between in ("bias", "mul"):         # a pair, but the copies are split before W_2: no saddle to escape
        graph = _neuron(between)
        assert [op.kind for op, _ in pair_path(graph, "W_1", "W_2")] == ["feature_reduce", between, "act"]
        assert symmetric_pairs(derive_for(graph, SGD)) == []
    kept, third = Graph(), Graph()
    for g, w_2 in ((kept, "gain"), (third, "linear")):
        d_in, d, copies, d_out = g.dim("in"), g.dim("d", width=1), g.dim("copies"), g.dim("out")
        h = g.expand(g.linear(g.input("x", d_in), d, "W_0"), (copies, d), "h", new=(0,))
        if g is third:
            h = g.gain(h, "W_3", (copies, d))
        h = g.gain(h, "W_1", (copies, d))
        g.loss(g.gain(h, "W_2", (copies, d)) if w_2 == "gain" else g.linear(h, d_out, "W_2", zero_init=True),
               CROSS_ENTROPY)
    # W_2 keeps the copy axis (the mode moves its output: Gauss-Newton enters); W_3 is a third factor of the mode
    assert symmetric_pairs(derive_for(kept, SGD)) == symmetric_pairs(derive_for(third, SGD)) == []
    zero = Graph()
    d_in, n, d_out = zero.dim("in"), zero.dim("hidden", width=1), zero.dim("out")
    h = zero.linear(zero.input("x", d_in), n, "W_1", zero_init=True)
    zero.loss(zero.linear(h, d_out, "W_2", zero_init=True))
    with pytest.raises(DegenerateInit):        # the exact deadlock, which no rounding seeds: no derivation to read
        derive_for(zero, SGD)


@pytest.mark.parametrize("model", MODEL_ZOO)
def test_no_zoo_model_has_a_symmetric_saddle_for_lint_to_report(model):
    """`lint`'s seeded stage finds nothing in any zoo graph: a pair needs a computed copy axis indexing both factors,
    the right one starting equal along it, and the IR expresses equal slices only through `expand` and zero init
    (an init override marking slices equal is open in `todo.md`). The finding has no real-model trigger yet."""
    d = derive_for(MODEL_ZOO[model](), SGD)
    assert _seeded(d, SGD, parameterize(d, SGD)) == []


def test_lint_reports_the_seeded_escape():
    graph = _copied_pair()
    (sgd,) = [f for f in lint(graph, SGD) if f.kind == "seeded"]
    scaling = escape_scaling(derive_for(graph, SGD), SGD, "W_1", "W_2")
    assert sgd.params == ("W_1", "W_2") and "'copies'" in sgd.reason and "EXACT_COPIES" in sgd.reason
    assert sgd.scaling == (f"escapes after ln(c / s) / lambda steps, lambda ~ {scaling.growth} (heavy ball: coupling "
                           f"x ~ {scaling.coupling}, 1 - beta1 ~ {scaling.momentum}, decay lr wd ~ {scaling.decay}), "
                           f"seed s ~ u {scaling.seed} (u the unit roundoff); assumes "
                           f"{', '.join(item.name for item in scaling.stated)}")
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
    graph, d = curved.derived("bounded_decay")
    (gated,) = [f for f in lint(graph, SGD) if f.kind == "seeded"]
    scaling = escape_scaling(d, SGD, *gated.params)
    assert ATTAINED_ACT_CHANGE in scaling.stated
    assert "coupling x ~ 1, path curvature ~ 1," in gated.scaling and gated.scaling.endswith(
        f"assumes {', '.join(item.name for item in scaling.stated)}")


def test_escape_scaling_steps_are_the_pair_crossing_at_its_scaled_coupling_and_seed():
    """Algebra only: `EscapeScaling.steps` at each width is the executed crossing of a two-factor pair given the
    coupling and seed its exponents scale to (lr fed in as x0 n^c). Whether a network's escape is within about one step of
    the engine's exponents is `test_shipped_escape_is_width_free_and_the_null_never_escapes`."""
    x0, s0, cross = 0.3, 1e-6, -0.5
    for pair_coupling, seed in ((Mono(), Mono.of(width=Fraction(1, 2))), (Mono.of(width=-1), Mono())):
        scaling = EscapeScaling(pair_coupling, seed, gradient_regimes=())
        assert scaling.power == -pair_coupling
        assert [item.name for item in scaling.stated] == ["pair saddle", "uniform rounding position"]
        for n in (1, 4, 16, 64):
            lr = x0 * pair_coupling.value({"width": n}) / -cross       # x = lr |cross| for equal rates
            executed = _pair_escape(lr, lr, cross, s0 * seed.value({"width": n}), 1.0)
            assert executed == math.ceil(scaling.steps(x0, s0, {"width": n}))
    fixed = EscapeScaling(Mono(), Mono.of(width=Fraction(1, 2)), gradient_regimes=())
    times = [fixed.steps(x0, s0, {"width": 4 ** k}) for k in range(4)]
    # x = Theta(1): only the log carries width, t falls by (1/2) ln 4 / lambda per factor 4
    assert np.diff(times) == pytest.approx([-0.5 * math.log(4) / math.log1p(x0)] * 3)
    vanishing = EscapeScaling(Mono.of(width=-1), Mono(), gradient_regimes=())
    # x -> 0: t ~ n ln(1/s0) / x0, the power law n^power times the log
    assert vanishing.steps(x0, s0, {"width": 1e6}) / 1e6 == pytest.approx(math.log(1 / s0) / x0, rel=1e-5)
    # heavy ball with decay: steps are the executed crossing, lambda ~ x / max(sqrt x, 1 - beta1, lr wd)
    decayed = EscapeScaling(Mono.of(width=-1), Mono(), Mono.of(width=Fraction(-1, 2)), Mono.of(width=-1),
                            gradient_regimes=())
    assert decayed.growth == Mono.of(width=Fraction(-1, 2))
    for n in (1, 16, 256):
        lr = x0 * decayed.coupling.value({"width": n}) / -cross
        beta, decay = 1 - 0.1 * decayed.momentum.value({"width": n}), 0.2 * decayed.decay.value({"width": n})
        # between two thresholds, past the empty buffer's transient (as `test_momentum_growth_matches_executed_heavy_ball`)
        early, late = (_pair_escape(lr, lr, cross, s0, threshold, beta, decay) for threshold in (1e-3, 1.0))
        steps = [decayed.steps(x0, s0, {"width": n}, threshold, 0.9, 0.2) for threshold in (1e-3, 1.0)]
        assert late - early == pytest.approx(steps[1] - steps[0], abs=1.5)
    with pytest.raises(DerivationError, match="grows along width"):
        EscapeScaling(Mono.of(width=1), Mono(), gradient_regimes=())
    with pytest.raises(DerivationError, match="outgrows the coupling"):
        EscapeScaling(Mono.of(width=-1), Mono(), Mono(), Mono.of(width=Fraction(-1, 2)), gradient_regimes=())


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
    `shipped.predicted_steps` gives from x read off the shipped lrs (Theta(1) in width), within about one step (the
    derived tolerance), the same at n = 64 and 1024."""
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
    exponent = coupling(d, SGD, "W_1", "W_2").value
    assert exponent == Mono()
    x = {width: [shipped.saddle(width, seed).coupling for seed in range(8)] for width in (64, 1024)}
    expected = exponent.value({"width": 16})
    assert np.mean(x[1024]) / np.mean(x[64]) == pytest.approx(expected, rel=bands.ratio_rel(x[1024], x[64], expected))


def test_curved_pair_escape_on_the_shipped_path_is_width_free_and_the_null_never_escapes():
    """`curved.neuron("tanh")`: phi'' between the factors. From the shipped saddle at n = 64, 256, 1024, fixed-order
    fp32 keeps the copies identical (no escape); stochastic rounding to bf16's grid escapes at the step
    `curved.predicted_steps` gives from x = -lambda_min(M) read off the shipped Hessian, Theta(1) in width,
    within about one step: measured, the curved escapes run
    systematically about one step late (findings 2026-10-29), inside the derived tolerance."""
    seeds, widths = range(10), (64, 256, 1024)
    for width in widths:
        assert curved.run(curved.saddle("tanh", width, 0), 60) == (None, True)
    runs = {width: [curved.stochastic_escape("tanh", width, seed, 8, 200) for seed in seeds] for width in widths}
    assert all(t is not None and not identical for r in runs.values() for _, (t, identical) in r)
    measured = {width: np.mean([t for _, (t, _) in r]) for width, r in runs.items()}
    predicted = {width: np.mean([curved.predicted_steps(s, 2.0 ** -8) for s, _ in r]) for width, r in runs.items()}
    lam = min(s.log_growth() for r in runs.values() for s, _ in r)
    for width in widths:
        assert abs(measured[width] - predicted[width]) < _tolerance(lam, len(seeds), 1), (measured, predicted)
    gap = (measured[1024] - measured[64]) - (predicted[1024] - predicted[64])
    assert abs(gap) < _tolerance(lam, len(seeds)), (measured, predicted)
    x = {width: np.mean([s.coupling for s, _ in r]) for width, r in runs.items()}
    assert x[1024] / x[64] == pytest.approx(1.0, rel=0.2)
    assert max(s.right_block for r in runs.values() for s, _ in r) == 0       # the right's block vanishes exactly


def test_the_curvature_block_sets_the_shipped_growth():
    """The injected mode's per-step growth on the shipped path (fixed-order float64) is `momentum_log_growth` at
    x = -lambda_min(M), not at the cross block alone: equal for ReLU (no curvature on a finite batch off its kink),
    larger under GELU's negative curvature here."""
    for fn in ("relu", "gelu"):
        s = curved.saddle(fn, 64, 0, torch.float64)
        measured = curved.measured_growth(s, 1e-10, 60)
        assert measured == pytest.approx(s.log_growth(), abs=1e-5), fn
        if fn == "relu":
            assert max(map(abs, s.curvature)) == 0 and s.coupling == pytest.approx(s.cross, rel=1e-12)
        else:
            assert min(s.curvature) < 0 and measured - s.log_growth(s.cross) > 0.005


def test_a_positive_curvature_block_lets_decay_hold_the_saddle():
    """Plain GD with decoupled decay lr wd = 0.12 (beta 0): at its fixed point the tanh pair's curvature block is
    positive definite, so x = -lambda_min(M) ~ 0.106 sits below the decay while the cross block alone (~0.169) is
    above it: the block rule predicts a decaying mode, the bilinear one an escape. The injected mode decays at the
    predicted rate and stochastic rounding never escapes; without the decay it escapes."""
    s = curved.saddle("tanh", 64, 0, torch.float64, decay=0.12, momentum=0.0)
    assert min(s.curvature) > 0 and s.coupling < s.decay < s.cross
    assert s.log_growth() < 0 < s.log_growth(s.cross)
    assert curved.measured_growth(s, 1e-10, 60) == pytest.approx(s.log_growth(), abs=1e-5)
    for seed in range(3):
        held = curved.saddle("tanh", 64, seed, decay=0.12, momentum=0.0)
        assert held.log_growth() < 0
        assert curved.run(held, 300, 8, torch.Generator().manual_seed(seed)) == (None, False)
        free = curved.saddle("tanh", 64, seed, momentum=0.0)
        assert curved.run(free, 300, 8, torch.Generator().manual_seed(seed))[0] is not None
