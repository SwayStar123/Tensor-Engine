"""Adam and AdEMAMix step bounds along moving beta clocks (claims `adam_clock_bound`, `ademamix_slow_moment`; pro
answer P45), on the executed steps (`Elementwise.execute`, `AdEMAMix.execute`) with
per-step betas. Each refutation runs its counterexample; each bound is checked at the extremal history attaining it."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND, Rung
from tensor_engine.calculus import ADAM, LION, Assignment, BaseHyperparameters, Chain, Elementwise, Sphere
from tensor_engine.claims import ADAM_CLOCK_BOUND
from tensor_engine.filter_transforms import ADEMAMIX_SLOW_BOUND, AdEMAMix, Corrected
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parameterization import Status, parameterize
from tensor_engine.relative import LAMB, started_matrices
from tensor_engine.sde import TrainingScale, schedule
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import PROVED_STEP_BOUND, EngineOptimizer
from tensor_engine.validate import _rebased


def _steps(transform, gradients, betas, eps=0.0):
    """The executed step after each update; ``betas``: one (b1, b2) pair, or one per update."""
    state, out = {}, []
    for t, g in enumerate(gradients, start=1):
        pair = betas if isinstance(betas[0], float) else betas[t - 1]
        out.append(transform.execute(torch.tensor([[g]], dtype=torch.float64), state, t, pair, eps).item())
    return out


def _adam_dir_s(gradients, betas, eps):
    """Lean `adamDirS` at each count: per-step EMAs, each corrected by 1 minus the product of its betas."""
    m = v = 0.0
    pa = pb = 1.0
    out = []
    for g, (a, b) in zip(gradients, betas):
        m, v, pa, pb = a * m + (1 - a) * g, b * v + (1 - b) * g * g, pa * a, pb * b
        out.append(m / (1 - pa) / (math.sqrt(v / (1 - pb)) + eps))
    return out


def _ademamix_dir(gradients, a, c, b, alpha, eps):
    """Lean `ademamixDir` at each count: (m_hat_1 + alpha m_2) / (sqrt(v_hat) + eps), m_2 the uncorrected slow EMA."""
    m = m2 = v = 0.0
    out = []
    for t, g in enumerate(gradients, start=1):
        m, m2, v = a * m + (1 - a) * g, c * m2 + (1 - c) * g, b * v + (1 - b) * g * g
        out.append((m / (1 - a ** t) + alpha * m2) / (math.sqrt(v / (1 - b ** t)) + eps))
    return out


def test_the_lean_mirrors_are_the_executed_steps():
    """`adamDirS` (per-step betas) and `ademamixDir` have no Lean differential: their recursions are checked here against
    `Elementwise.execute` and `AdEMAMix.execute` (past the warmup)."""
    rng = torch.Generator().manual_seed(2)
    g = torch.randn(200, generator=rng).tolist()
    pairs = [(0.5 + 0.49 * torch.rand(1, generator=rng).item(), 0.5 + 0.499 * torch.rand(1, generator=rng).item())
             for _ in g]
    for eps in (0.0, 1e-3):
        assert _steps(Elementwise(), g, pairs, eps) == pytest.approx(_adam_dir_s(g, pairs, eps), rel=1e-12)
        transform = AdEMAMix(alpha=5.0, memory=10.0)
        assert _steps(transform, g, (0.9, 0.99), eps) == pytest.approx(
            _ademamix_dir(g, 0.9, 1 - 0.1 / 10.0, 0.99, 5.0, eps), rel=1e-12)


def _cs_squared(a, b, t):
    """S_t^2 in closed form: (1 - a)^2 (1 - b^t) / ((1 - a^t)^2 (1 - b)) Sum_{j<t} (a^2/b)^j."""
    return (1 - a) ** 2 * (1 - b ** t) / ((1 - a ** t) ** 2 * (1 - b)) * sum((a * a / b) ** j for j in range(t))


def _extremal(a, b, t):
    """g_k = w_k / u_k (the history attaining S_t), up to a positive factor: (a/b)^(t-1-k)."""
    return [(a / b) ** (t - 1 - k) for k in range(t)]


def _K(a, b):
    return (1 - a) ** 2 * b / ((1 - b) * (b - a * a))


@pytest.mark.parametrize("a, b", [(0.9, 0.99), (0.9, 0.999), (0.5, 0.8), (0.9, 0.85)])
def test_the_extremal_history_attains_S_t_and_S_t_tends_to_K(a, b):
    """(b), (c): the executed step at g_k ~ (a/b)^(t-1-k), eps = 0, is S_t from the closed form; S_t^2 rises to K."""
    for t in (1, 5, 40, 300):
        got = _steps(Elementwise(), _extremal(a, b, t), (a, b))[-1]
        assert got == pytest.approx(math.sqrt(_cs_squared(a, b, t)), rel=1e-9)
    assert a * a < b
    assert _cs_squared(a, b, 20_000) == pytest.approx(_K(a, b), rel=1e-6)
    assert all(_cs_squared(a, b, t) <= _K(a, b) * (1 + 1e-12) for t in (1, 10, 100, 1000))


def test_c0_as_first_posed_contains_unstable_pairs():
    """Refutation (f): kappa = 3/2 with h0 = 1/2 (k+ h0 < 1) contains (1/2, 1/4), where g_k = 2^-k gives exactly
    S_t^2 = t/3 (1 - 4^-t)/(1 - 2^-t)^2 -> infinity; h0 = 3/5 contains (2/5, 1/10), where a spike grows like
    (8/5)^(t/2). The schedule leaves the bound unproved at both; on one clock with b1 < b2 it is proved."""
    for t in (1, 10, 100, 300):     # 4^-t underflows float64 near t = 500
        got = _steps(Elementwise(), [2.0 ** -k for k in range(t)], (0.5, 0.25))[-1]
        assert got == pytest.approx(math.sqrt(t / 3 * (1 - 4.0 ** -t) / (1 - 2.0 ** -t) ** 2), rel=1e-9)
    spike = _steps(Elementwise(), [1.0] + [0.0] * 59, (0.4, 0.1))
    assert all(u >= 0.6 * math.sqrt(1.6) ** (t - 1) * (1 - 1e-12) for t, u in enumerate(spike, start=1))
    assert spike[-1] > 1e5

    scale = TrainingScale(Mono.of(tokens=-1))

    def bound(betas):
        assumes = schedule(Elementwise(), scale, betas=betas).assumes
        found = [s for s in assumes if s.name == MOVING_BETA_STEP_BOUND.name]
        assert len(found) == 1
        return found[0]

    for unstable in ((0.5, 0.25), (0.4, 0.1)):
        assert bound(unstable).proved == ()
    assert bound((0.9, 0.999)).proved == ()          # eps not given: `test_the_clock_discharge_needs_a_positive_eps`


def test_the_clock_discharge_needs_a_positive_eps():
    """At eps = 0 a zero state and g = 0 make the executed step 0/0 = nan where Lean's `adamDir` reads x/0 = 0, so
    `adam_clock_bound` (e) proves the bound only for a group whose base eps (scaled by a positive factor) is > 0."""
    assert math.isnan(_steps(Elementwise(), [0.0], (0.9, 0.999))[0])
    assert _steps(Elementwise(), [0.0], (0.9, 0.999), eps=1e-8)[0] == 0.0
    scale = TrainingScale(Mono.of(tokens=-1))

    def proved(**kwargs):
        found = [s for s in schedule(Elementwise(), scale, betas=(0.9, 0.999), **kwargs).assumes
                 if s.name == MOVING_BETA_STEP_BOUND.name]
        assert len(found) == 1
        return found[0].proved

    assert proved() == ()
    assert proved(eps=0.0) == ()
    assert proved(eps=1e-8) == (ADAM_CLOCK_BOUND.name,)


def test_equal_betas_are_proved_at_a_positive_eps_only():
    """Equal betas are kappa = 1 of `adam_clock_bound` (e), and (g) where they render to zero: proved at eps > 0, else
    stated: at eps = 0 a zero state and g = 0 are 0/0 = nan on the executed step."""
    assert math.isnan(_steps(Elementwise(), [0.0], (0.9, 0.9))[0])
    scale = TrainingScale(Mono.of(tokens=-1))

    def proved(betas, **kwargs):
        found = [s.proved for s in schedule(Elementwise(), scale, betas=betas, **kwargs).assumes
                 if s.name == MOVING_BETA_STEP_BOUND.name]
        assert len(found) == 1
        return found[0]

    assert proved((0.9, 0.9)) == ()
    assert proved((0.9, 0.9), eps=0.0) == ()
    assert proved((0.9, 0.9), eps=1e-8) == (ADAM_CLOCK_BOUND.name,)
    assert proved((0.0, 0.0), eps=1e-8) == (ADAM_CLOCK_BOUND.name,)


@pytest.mark.parametrize("kappa", [0.01, 0.5, 1.0])
def test_one_clock_with_beta2_slower_keeps_the_step_below_kappa_to_minus_half(kappa):
    """(e), (a): any schedule moving h over (0, 1] along 1 - b2 = kappa (1 - b1) (here h jumps every step) keeps the
    executed step below kappa^-1/2 on random and extremal histories; at h = 1 it is approached (K = 1/kappa)."""
    rng = torch.Generator().manual_seed(0)
    hs = [min(1.0, 10 ** (-3 * torch.rand(1, generator=rng).item())) for _ in range(400)]
    hs = [h for h in hs if kappa * h < 1]
    pairs = [(1 - h, 1 - kappa * h) for h in hs]
    histories = [torch.randn(len(hs), generator=rng).tolist(), [1.0] + [0.0] * (len(hs) - 1),
                 [(-1.0) ** k * 2.0 ** (k % 7) for k in range(len(hs))]]
    for g in histories:
        assert max(abs(u) for u in _steps(Elementwise(), g, pairs)) <= kappa ** -0.5 * (1 + 1e-12)
    if kappa < 1:
        assert _K(0.0, 1 - kappa) == pytest.approx(1 / kappa)
        assert _steps(Elementwise(), _extremal(0.0, 1 - kappa, 5000), (0.0, 1 - kappa))[-1] ** 2 == pytest.approx(
            1 / kappa, rel=1e-6)


def test_a_monotone_warmup_to_safe_targets_does_not_bound_the_step():
    """Refutation (f): b2 rising from 1/2 to 0.999 after L steps at b1 = 0.9 (target 0.81 < 0.999) steps above any M
    before its switch for long enough L: at count L the executed step at the extremal history is S_L(0.9, 1/2) >=
    0.1 sqrt(L)."""
    previous = 0.0
    for L in (10, 30, 60):
        pairs = [(0.9, 0.5 if i < L else 0.999) for i in range(L + 50)]
        assert all(p[1] <= q[1] for p, q in zip(pairs, pairs[1:]))
        got = abs(_steps(Elementwise(), _extremal(0.9, 0.5, L), pairs[:L])[-1])
        assert got == pytest.approx(math.sqrt(_cs_squared(0.9, 0.5, L)), rel=1e-9)
        assert got >= 0.1 * math.sqrt(L) and got > previous
        previous = got


def test_the_local_criterion_bounds_a_switching_schedule():
    """(a): pairs switching inside the corrected box (kappa in [1/2, 3/2], h in (0, 0.4]: h0 < 2 - k+, k+ h0 < 1) meet
    (1 - b1)^2 <= C (1 - b2)(1 - b1^2/b2) with C = max of K(k-, h0), K(k+, h0); the executed step stays below sqrt C."""
    def clock_k(kappa, h):
        return (1 - kappa * h) / (kappa * (2 - kappa - h))

    h0 = 0.4
    c = max(clock_k(0.5, h0), clock_k(1.5, h0))
    rng = torch.Generator().manual_seed(1)
    pairs = []
    for _ in range(300):
        h = h0 * (1 - torch.rand(1, generator=rng).item())
        kappa = 0.5 + torch.rand(1, generator=rng).item()
        pairs.append((1 - h, 1 - kappa * h))
        a, b = pairs[-1]
        assert (1 - a) ** 2 <= c * (1 - b) * (1 - a * a / b) * (1 + 1e-12)
    for g in (torch.randn(300, generator=rng).tolist(), [1.0] + [0.0] * 299):
        assert max(abs(u) for u in _steps(Elementwise(), g, pairs)) <= math.sqrt(c) * (1 + 1e-12)
    # sharp: a fixed endpoint pair approaches it
    assert _cs_squared(1 - h0, 1 - 1.5 * h0, 20_000) == pytest.approx(clock_k(1.5, h0), rel=1e-6)


def _slow(transform, gradients, betas):
    """AdEMAMix's slow term alpha m2 / sqrt(v_hat): its executed step minus Adam's on the same history."""
    return [u - v for u, v in zip(_steps(transform, gradients, betas), _steps(transform.inner, gradients, betas))]


def test_ademamix_defaults_are_unbounded_along_a_forward_decaying_history():
    """`ademamix_slow_moment` (a), (d): at (0.9, 0.999, 0.9999), alpha = 5, the history g_k = (b/c)^k = (1110/1111)^k
    (decaying forward in time) gives the slow term alpha (1 - c^t) S_t(c, b) exactly, unbounded since c^2 > b; a
    history decaying into the past (|g| largest last) stays below alpha / sqrt(1 - b)."""
    b1, b2, alpha = 0.9, 0.999, 5.0
    transform = AdEMAMix(alpha=alpha, memory=1000.0)
    c = 1 - (1 - b1) / 1000.0
    assert Fraction(9999, 10000) ** 2 > Fraction(999, 1000)
    assert Fraction(999, 1000) / Fraction(9999, 10000) == Fraction(1110, 1111)
    for t in (100, 3000, 20_000):
        got = _slow(transform, [(b2 / c) ** k for k in range(t)], (b1, b2))[-1]
        assert got == pytest.approx(alpha * (1 - c ** t) * math.sqrt(_cs_squared(c, b2, t)), rel=1e-7)
    assert got > 50
    past = _slow(transform, [0.999 ** (5000 - 1 - k) for k in range(5000)], (b1, b2))
    assert max(abs(u) for u in past) <= alpha / math.sqrt(1 - b2) * (1 + 1e-12)


@pytest.mark.parametrize("memory, kappa", [(10.0, 0.1), (1.5, 1.0), (40.0, 0.1)])
def test_ademamix_slow_term_threshold_on_the_clocks(memory, kappa):
    """(b): on 1 - beta3 = h/mu, 1 - beta2 = kappa h, mu kappa < 2 and h < mu (2 - mu kappa) bound the slow term by
    sqrt((1 - kappa h)/(kappa (mu (2 - mu kappa) - h))), approached by the extremal history; mu kappa >= 2 does not."""
    h = 0.1
    c, b = 1 - h / memory, 1 - kappa * h
    stable = memory * kappa < 2 and h < memory * (2 - memory * kappa)
    assert stable == (c * c < b)
    t = 20_000
    s3 = (1 - c ** t) * math.sqrt(_cs_squared(c, b, t))
    if stable:
        limit = math.sqrt((1 - kappa * h) / (kappa * (memory * (2 - memory * kappa) - h)))
        assert s3 <= limit * (1 + 1e-12) and s3 == pytest.approx(limit, rel=1e-3)
    else:
        assert s3 > 100
    transform = AdEMAMix(alpha=1.0, memory=memory)
    got = _slow(transform, _extremal(c, b, 2000), (1 - h, b))[-1]
    assert got == pytest.approx((1 - c ** 2000) * math.sqrt(_cs_squared(c, b, 2000)), rel=1e-7)


def test_the_paper_warmups_do_not_restore_uniformity_in_the_duration():
    """P45 R6: with the paper's alpha / beta3 schedulers over T steps at the defaults, a unit gradient at step
    ceil(T/2) leaves the executed slow term at T at least alpha (1 - c) sqrt((1 - b^T)/(1 - b))
    (c^2/sqrt(b))^floor(T/2), c^4 > b exactly: it grows without bound in T."""
    b1, b2, alpha = 0.9, 0.999, 5.0
    c = 1 - (1 - b1) / 1000.0
    assert Fraction(9999, 10000) ** 4 - Fraction(999, 1000) == Fraction(6000599960001, 10 ** 16)
    finals = []
    for T in (10_000, 30_000):
        transform = AdEMAMix(alpha=alpha, memory=1000.0, warmup=T)
        assert all(transform.mixture(i, b1)[1] >= c * c for i in range(math.ceil(T / 2), T + 1))
        n = math.ceil(T / 2)
        got = _slow(transform, [1.0 if t == n else 0.0 for t in range(1, T + 1)], (b1, b2))[-1]
        lower = alpha * (1 - c) * math.sqrt((1 - b2 ** T) / (1 - b2)) * (c * c / math.sqrt(b2)) ** (T // 2)
        assert got >= lower
        finals.append(got)
    assert finals[1] > 20 * finals[0]


# the shipped path: descriptor base betas -> `parameter_schedules` -> `parameterize` rules -> `param_groups` ->
# `EngineOptimizer`, on a small model whose beta complements both scale with the duration (`one_minus_beta` ~ B / D)
TRAINING = TrainingScale.weak_force()
BASE = {"in": 8, "hidden": 6, "out": 4}


def _ratios(tokens):
    return {"width": 2.0, "depth": 1.0, "batch": 1.0, "tokens": tokens}


def _shipped(optimizer, tokens=4.0, dtype=torch.float64):
    """(rules, engine groups) for ``optimizer`` on the small mlp, the groups read from the descriptor's base."""
    graph = mlp(depth=1)
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer, training=TRAINING)
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(BASE, _ratios(tokens), {})).to(dtype)
    return rules, model, param_groups(model, 1e-3, optimizer=optimizer)


def _bound_rungs(rules):
    """The rung of `MOVING_BETA_STEP_BOUND` at every stepped parameter."""
    return {rule.param: s.rung for rule in rules.values() if rule.status is Status.STEPPED
            for s in rule.assumes if s.name == MOVING_BETA_STEP_BOUND.name}


def _clock_hypotheses(group):
    """`adam_clock_bound` (e)'s hypotheses on the executed group's constant rendered betas and eps."""
    a, b = group["betas"]
    h, kappa = 1 - a, (1 - b) / (1 - a)
    return 0 < kappa <= 1 and 0 < h <= 1 and kappa * h < 1 and group["eps"] >= 0


def _run(model, groups, history):
    """Step an `EngineOptimizer` on the gradient history (every entry of every parameter gets g_t): the largest
    entry of the last step per unit lr (0 at the first step of a zero gradient with eps 0 is nan)."""
    optimizer = EngineOptimizer(groups)
    last = 0.0
    for g in history:
        before = {k: p.detach().clone() for k, p in model.params.items()}
        for p in model.params.values():
            p.grad = torch.full_like(p, g)
        optimizer.step()
        lrs = {group["name"]: group["lr"] for group in groups}
        last = max(((p.detach() - before[k]).abs().max() / lrs[k]).item() if not torch.isnan(p).any() else math.nan
                   for k, p in model.params.items())
    return last


def test_the_descriptors_base_betas_prove_the_moving_beta_bound_through_the_shipped_path():
    """ADAM at base betas (0.9, 0.999), eps 1e-8, both on the duration clock: every stepped parameter's bound is proved
    exactly where `adam_clock_bound` (e)'s hypotheses hold on its executed group, and the step on the extremal history
    stays below kappa^-1/2 (kappa = 1/10 at the rendered betas, which the rule's factor keeps)."""
    rules, model, groups = _shipped(ADAM.with_base((0.9, 0.999), 1e-8))
    rungs = _bound_rungs(rules)
    assert set(rungs) == {group["name"].rsplit("__", 1)[0] for group in groups}
    assert all(_clock_hypotheses(group) for group in groups)
    assert set(rungs.values()) == {Rung.PROVED}
    a, b = groups[0]["betas"]
    assert (a, b) == pytest.approx((1 - 0.1 / 4, 1 - 0.001 / 4))
    got = _run(model, groups, _extremal(a, b, 400))
    assert got == pytest.approx(math.sqrt(_cs_squared(a, b, 400)), rel=1e-6)
    assert got <= ((1 - b) / (1 - a)) ** -0.5


def _rung_of_the_bound(optimizer):
    return set(_bound_rungs(_shipped(optimizer)[0]).values())


def test_eps_zero_stays_stated_and_executes_to_nan():
    """Base eps 0: stated (a zero state and gradient are 0/0 on the executed step); the same group at eps > 0 is
    proved and its zero-gradient step is 0."""
    stated = ADAM.with_base((0.9, 0.999), 0.0)
    rules, model, groups = _shipped(stated)
    assert set(_bound_rungs(rules).values()) == {Rung.STATED}
    assert math.isnan(_run(model, groups, [0.0]))
    rules, model, groups = _shipped(ADAM.with_base((0.9, 0.999), 1e-8))
    assert set(_bound_rungs(rules).values()) == {Rung.PROVED}
    assert _run(model, groups, [0.0]) == 0.0


@pytest.mark.parametrize("betas", [(0.9, 0.8), (0.9, 0.81), (0.7, 0.55)])
def test_betas_outside_the_clock_box_stay_stated_and_the_step_outgrows_it(betas):
    """b1 >= b2 at a duration ratio 1/2 (the complements double, so the rendered b2 <= b1^2, `adam_clock_bound` (c)): the
    bound stays stated, and the executed step on the extremal history exceeds the proved case's bound kappa^-1/2 =
    sqrt(10) tenfold (at its closed form S_t, still growing)."""
    rules, model, groups = _shipped(ADAM.with_base(betas, 1e-8), tokens=0.5)
    assert set(_bound_rungs(rules).values()) == {Rung.STATED}
    a, b = groups[0]["betas"]
    assert not _clock_hypotheses(groups[0]) and b <= a * a
    got = _run(model, groups, _extremal(a, b, 200))
    assert got == pytest.approx(math.sqrt(_cs_squared(a, b, 200)), rel=1e-6) and got > 10 * math.sqrt(10)


def test_a_second_moment_of_another_clock_or_family_stays_stated():
    """The descriptor's base betas never discharge a step that is not Adam's per-entry one."""
    for transform in (Elementwise(moment="rows"), Corrected(Elementwise()), AdEMAMix()):
        rules, _, _ = _shipped(Chain(transform).with_base((0.9, 0.999), 1e-8))
        assert set(_bound_rungs(rules).values()) == {Rung.STATED}, transform


@pytest.mark.parametrize("memory", [1000.0, 10.0])
def test_ademamix_slow_bound_stays_stated_and_is_executed_unbounded_only_past_mu_kappa_2(memory):
    """Base betas (0.8, 0.99) at a duration ratio 1/2, kappa = 1/20 rendered: at memory 1000 (mu kappa = 50 >= 2) the
    forward-decaying history takes the executed step past 20 along the Lean mirror; at memory 10 (mu kappa = 1/2) it stays
    below `ademamix_slow_moment` (d)'s bound. Both keep the slow-moment bound and the moving-beta bound stated (no
    discharge covers AdEMAMix)."""
    transform = AdEMAMix(alpha=5.0, memory=memory)
    rules, model, groups = _shipped(Chain(transform).with_base((0.8, 0.99), 1e-8), tokens=0.5)
    for name in (ADEMAMIX_SLOW_BOUND.name, MOVING_BETA_STEP_BOUND.name):
        assert {s.rung for rule in rules.values() if rule.status is Status.STEPPED
                for s in rule.assumes if s.name == name} == {Rung.STATED}
    a, b = groups[0]["betas"]
    c = 1 - (1 - a) / memory
    history = [1e6 * (b / c) ** k for k in range(1500)]
    got = _run(model, groups, history)
    assert got == pytest.approx(_ademamix_dir(history, a, c, b, 5.0, 1e-8)[-1], rel=1e-6)
    if memory * (1 - b) / (1 - a) >= 2:
        assert c * c > b and got > 20
    else:
        assert c * c < b and got <= math.sqrt(_K(a, b)) + 5.0 * math.sqrt(_K(c, b))


def test_the_rules_recorded_base_is_the_only_source_of_the_executed_betas():
    """The groups render from the base the derivation's claims were made at (`Rule.base`): another descriptor's base (eps
    0, b2 <= b1^2), or a base mutated after `parameterize`, is refused (each would run the proved bound at a step that is NaN
    or grows without bound), and so is a stepped rule without a recorded base."""
    graph = mlp(depth=1)
    declared = ADAM.with_base((0.9, 0.999), 1e-8)
    d = derive_for(graph, declared)
    rules = parameterize(d, declared, training=TRAINING)
    model = GraphModel(graph, d, rules, Shape(BASE, _ratios(0.5), {})).double()
    for other in (ADAM.with_base((0.9, 0.999), 0.0), ADAM.with_base((0.9, 0.81), 1e-8)):
        with pytest.raises(ValueError, match="rule was derived at"):
            param_groups(model, 1e-3, optimizer=other)
    mutated = ADAM.with_base((0.9, 0.999), 1e-8)
    mutated.base = ADAM.with_base((0.9, 0.81), 0.0).base
    with pytest.raises(ValueError, match="rule was derived at"):
        param_groups(model, 1e-3, optimizer=mutated)
    groups = param_groups(model, 1e-3, optimizer=declared)
    assert all(group["eps"] > 0 and _clock_hypotheses(group) for group in groups)
    plain = parameterize(derive_for(graph, ADAM), ADAM, training=TRAINING)
    unrecorded = GraphModel(graph, d, {name: replace(rule, base=None) for name, rule in plain.items()},
                            Shape(BASE, _ratios(0.5), {}))
    with pytest.raises(ValueError, match="records no base"):
        param_groups(unrecorded, 1e-3, optimizer=ADAM)
    default = GraphModel(graph, d, plain, Shape(BASE, _ratios(0.5), {}))
    with pytest.raises(ValueError, match="rule was derived at"):
        param_groups(default, 1e-3, optimizer=declared)
    assert set(_bound_rungs(plain).values()) == {Rung.PROVED}     # the default base is inside the proved box too


def test_every_optimizer_carries_a_base_and_with_base_overrides_a_copy():
    assert ADAM.base == BaseHyperparameters((0.9, 0.99), 1e-12)
    declared = ADAM.with_base((0.8, 0.95), 1e-6)
    assert declared.base == BaseHyperparameters((0.8, 0.95), 1e-6) and ADAM.base == BaseHyperparameters()
    assert declared.with_settings().base == declared.base


def test_a_sphere_runs_its_directions_base_and_refuses_an_edge_that_declares_another():
    declared = ADAM.with_base((0.8, 0.95), 1e-6)
    sphere = Sphere(declared, per="row")
    assert sphere.base == declared.base and sphere.with_base((0.9, 0.99), 1e-8).base.eps == 1e-8
    assert Sphere(ADAM).base == BaseHyperparameters()
    with pytest.raises(ValueError, match="direction and edge declare different bases"):
        Sphere(declared, edge=ADAM)
    rules = parameterize(derive_for(mlp(depth=1), sphere), sphere)
    assert {rule.base for rule in rules.values() if rule.status is Status.STEPPED} == {declared.base}


def test_an_assignment_runs_its_optimizers_shared_base_and_refuses_different_ones():
    declared = ADAM.with_base((0.8, 0.95), 1e-6)
    assignment = Assignment([(lambda param, geometry: param.is_matrix, declared, None),
                             (lambda param, geometry: True, LION.with_base((0.8, 0.95), 1e-6), None)], "shared")
    rules = parameterize(derive_for(mlp(depth=1), assignment), assignment)
    assert {rule.base for rule in rules.values() if rule.status is Status.STEPPED} == {declared.base}
    assert started_matrices(LAMB.with_base((0.8, 0.95), 1e-6)).base == declared.base
    with pytest.raises(ValueError, match="declare different bases"):
        Assignment([(lambda param, geometry: param.is_matrix, declared, None),
                    (lambda param, geometry: True, ADAM, None)], "mixed")


def test_a_base_without_eps_is_refused():
    with pytest.raises(TypeError):
        ADAM.with_base((0.9, 0.999))
    with pytest.raises(ValueError, match="eps"):
        ADAM.with_base((0.9, 0.999), -1e-8)


@pytest.mark.parametrize("betas, eps", [((1.0, 1.0), 1e-8), ((-0.1, 0.5), 1e-8), ((0.9, 1.5), 1e-8), ((0.9, 0.99), -1.0)])
def test_the_engine_optimizer_refuses_groups_outside_the_clock_domain(betas, eps):
    """Hand-edited groups run NaN (betas 1) or a growing state: refused at construction and, if edited, at the step."""
    _, model, groups = _shipped(ADAM.with_base((0.9, 0.999), 1e-8))
    bad = [{**group, "betas": betas, "eps": eps} for group in groups]
    with pytest.raises(ValueError, match="betas|eps"):
        EngineOptimizer(bad)
    optimizer = EngineOptimizer(groups)
    for p in model.params.values():
        p.grad = torch.ones_like(p)
    optimizer.param_groups[0].update(betas=betas, eps=eps)
    with pytest.raises(ValueError, match="betas|eps"):
        optimizer.step()


def test_an_eps_below_the_dtype_floor_is_refused_where_the_bound_is_proved_and_runs_where_it_is_stated():
    """fp32 at eps 1e-30, g = 1e-25: g^2 = 1e-50 underflows, V = 0 and the step is m_hat / eps, far past kappa^-1/2."""
    with pytest.raises(ValueError, match="underflows"):
        _shipped(ADAM.with_base((0.9, 0.999), 1e-30), dtype=torch.float32)
    rules, model, groups = _shipped(ADAM.with_base((0.9, 0.999), 1e-8), dtype=torch.float32)
    assert set(_bound_rungs(rules).values()) == {Rung.PROVED}
    assert all(group[PROVED_STEP_BOUND] for group in groups)
    with pytest.raises(ValueError, match="underflows"):
        EngineOptimizer([{**group, "eps": 1e-30} for group in groups])
    rules, model, groups = _shipped(ADAM.with_base((0.9, 0.81), 1e-30), dtype=torch.float32)
    assert set(_bound_rungs(rules).values()) == {Rung.STATED}
    assert not any(PROVED_STEP_BOUND in group for group in groups)
    a, b = groups[0]["betas"]
    assert _run(model, groups, [1e-25] * 3) > 1e3 * ((1 - b) / (1 - a)) ** -0.5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_at_the_eps_floor_an_underflowing_gradient_stays_within_the_bound(dtype):
    """At eps = sqrt(tiny) / (1 - b2) (rendered) the executed step on g^2 below tiny is within kappa^-1/2."""
    probe = _shipped(ADAM.with_base((0.9, 0.999), 1.0), dtype=dtype)[2]
    b2 = probe[0]["betas"][1]
    base_eps = math.sqrt(torch.finfo(dtype).tiny) / (1 - b2) / probe[0]["eps"]
    rules, model, groups = _shipped(ADAM.with_base((0.9, 0.999), base_eps), dtype=dtype)
    assert all(_clock_hypotheses(group) for group in groups)
    a, b = groups[0]["betas"]
    g = math.sqrt(torch.finfo(dtype).tiny) / 8
    assert torch.tensor(g, dtype=dtype) ** 2 < torch.finfo(dtype).tiny
    # 1e-2: the step is a few rounded ops (unit roundoff 2^-8 in bf16, 2^-24 in fp32), so it may exceed the real bound
    assert _run(model, groups, [g] * 3) <= (1 + 1e-2) * ((1 - b) / (1 - a)) ** -0.5


def test_a_later_dtype_conversion_below_the_floor_is_refused_at_the_step():
    """eps 1e-8 clears fp32's floor (~4e-16 at the rendered b2) but not fp16's (sqrt(tiny) = 8e-3): `.half()` after
    construction is caught at the step."""
    rules, model, groups = _shipped(ADAM.with_base((0.9, 0.999), 1e-8), dtype=torch.float32)
    optimizer = EngineOptimizer(groups)
    model.half()
    for p in model.params.values():
        p.grad = torch.ones_like(p)
    with pytest.raises(ValueError, match="underflows"):
        optimizer.step()


def test_equal_betas_are_proved_and_bounded_by_one_and_refused_below_the_floor():
    """(0.9, 0.9) at eps 1e-8: PROVED, the executed step stays within kappa^-1/2 = 1; at eps 1e-30 in fp32 the floor
    refuses it (g = 1e-25 would step m_hat / eps)."""
    rules, model, groups = _shipped(ADAM.with_base((0.9, 0.9), 1e-8), tokens=1.0)
    assert set(_bound_rungs(rules).values()) == {Rung.PROVED}
    a, b = groups[0]["betas"]
    assert a == b and all(_clock_hypotheses(group) for group in groups)
    assert _run(model, groups, _extremal(a, b, 400)) <= 1 + 1e-9
    with pytest.raises(ValueError, match="underflows"):
        _shipped(ADAM.with_base((0.9, 0.9), 1e-30), dtype=torch.float32)


def test_rendered_zero_betas_are_proved_by_g_and_the_executed_step_stays_within_one():
    """Equal base betas 1/2 at half the tokens render (0, 0): kappa h = 1, outside (e) and inside (g), |step| <= 1."""
    rules, model, groups = _shipped(ADAM.with_base((0.5, 0.5), 1e-8), tokens=0.5)
    assert {group["betas"] for group in groups} == {(0.0, 0.0)} and all(PROVED_STEP_BOUND in g for g in groups)
    assert set(_bound_rungs(rules).values()) == {Rung.PROVED}
    assert 0.5 < _run(model, groups, [1e3, -1e-3, 1.0, 1e-6]) <= 1


def test_editing_a_proved_groups_betas_mid_run_is_refused_at_the_next_step():
    """A proved group pins the (betas, eps) the bound was proved at: a warmup moving beta2 alone leaves it, so the next
    step refuses. A group the proof does not cover (no pin) may be edited."""
    _, model, groups = _shipped(ADAM.with_base((0.9, 0.999), 1e-8))
    assert all(group[PROVED_STEP_BOUND] == (group["betas"], group["eps"]) for group in groups)
    optimizer = EngineOptimizer(groups)
    for p in model.params.values():
        p.grad = torch.ones_like(p)
    optimizer.step()
    a, b = optimizer.param_groups[0]["betas"]
    optimizer.param_groups[0]["betas"] = (a, 0.5 * (b + 1))
    with pytest.raises(ValueError, match="differ from the proved step bound"):
        optimizer.step()
    optimizer.param_groups[0]["betas"] = (a, b)
    optimizer.param_groups[0]["eps"] *= 2
    with pytest.raises(ValueError, match="differ from the proved step bound"):
        optimizer.step()
    _, model, unpinned = _shipped(ADAM.with_base((0.9, 0.81), 1e-8))
    assert not any(PROVED_STEP_BOUND in group for group in unpinned)
    optimizer = EngineOptimizer(unpinned)
    for p in model.params.values():
        p.grad = torch.ones_like(p)
    optimizer.param_groups[0]["betas"] = (0.9, 0.5)
    optimizer.step()


def test_a_proved_group_with_beta1_above_beta2_is_refused():
    """kappa > 1 is outside `adam_clock_bound` (e) and (g), whatever the group's rule claimed."""
    proved = ((0.5, 0.0), 1.0)
    group = {"params": [torch.zeros(1)], "direction": "adam", "betas": (0.5, 0.0), "eps": 1.0, PROVED_STEP_BOUND: proved}
    with pytest.raises(ValueError, match="0 <= beta1 <= beta2"):
        EngineOptimizer([group])


def test_validate_rebases_only_eps_to_another_positive_value():
    """`validate`'s measurement replaces the rules' base eps; the betas and the sign of eps are what the schedule's
    claims were derived at, so changing either is refused."""
    rules, _, _ = _shipped(ADAM)
    assert set(_bound_rungs(rules).values()) == {Rung.PROVED}
    rebased = _rebased(rules, BaseHyperparameters(ADAM.base.betas, 1e-6))
    assert {rule.base.eps for rule in rebased.values() if rule.base is not None} == {1e-6}
    for base in (BaseHyperparameters(ADAM.base.betas, 0.0), BaseHyperparameters((0.9, 0.81), ADAM.base.eps)):
        with pytest.raises(ValueError, match="would change what its claims were derived at"):
            _rebased(rules, base)


def test_a_loaded_rule_whose_base_leaves_the_proof_is_refused_at_render():
    """A proved rung read back from JSON is not re-derived: rendering checks (e)'s hypotheses on the executed betas, so
    an edited base (b1 > b2 executes a step of ~1e7 by t = 60 on the extremal history) is refused."""
    import json
    from tensor_engine import export_rules, load_rules
    from tensor_engine.torch_bridge import param_groups as bridge_groups
    training = TrainingScale.weak_force("width")
    d = derive_for(mlp(depth=1), ADAM)
    rules = parameterize(d, ADAM, training=training)
    sizes = {"width": 32, "batch": 8, "tokens": 100}
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes=sizes, training=training)))
    for parameter in data["parameters"].values():
        if parameter.get("base"):
            parameter["base"]["betas"] = [0.99, 0.5]
    loaded = load_rules(data).rules
    params = {name: torch.nn.Parameter(torch.zeros(4, 4)) for name in loaded}
    with pytest.raises(ValueError, match="0 <= beta1 <= beta2"):
        bridge_groups(params, loaded, {"width": 1.0, "batch": 1.0, "tokens": 1.0}, 1e-3)


def test_a_proved_group_running_another_step_is_refused():
    _, _, groups = _shipped(ADAM)
    group = next(group for group in groups if PROVED_STEP_BOUND in group)
    with pytest.raises(ValueError, match="needs Adam's step"):
        EngineOptimizer([{**group, "transform": LION.transform, "direction": LION.transform.name}])


def test_generated_groups_refuse_a_dtype_that_puts_a_proved_eps_below_its_floor():
    """`codegen`'s groups run under torch optimizers, which read no engine flag: the generated `param_groups` checks
    the floor at the model's dtype when called (fp16: tiny ~ 6e-5, so eps 1e-12 underflows to a 0/0 step)."""
    from tensor_engine.codegen import generate
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo.torch_models import MLP
    traced = trace(MLP, lambda m: (torch.randn(4, 32),), widths=(32, 64), layouts={"x": "BF"},
                   scale_bases={"batch": 8.0, "tokens": 1000.0})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM, training=TrainingScale.weak_force("width"))
    model = MLP(128)
    generated = generate(traced, model, rules, {"width": 128, "batch": 8.0, "tokens": 1000.0}, 3e-3,
                         numeric_scales={}).load()["param_groups"]
    assert any("proved_step_bound" in group for group in generated(model))
    with pytest.raises(ValueError, match="outside the proved step bound"):
        generated(model.half())
