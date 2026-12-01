"""Weight decay from the equilibrium-radius principle (claim `weight_decay_equilibrium`, todo P2.16).

Coupled decay settles at a radius set by the long-run update contribution; momentum correlations inflate it.
`parameterize(decay_radius=...)` reads the rule at the update scale ("update", the lr * wd invariant) or the init
scale ("init", the principle)."""
import dataclasses
import itertools
import math
import re
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import (ADAFACTOR, ADAM, ADEMAMIX, MARS, MUON, SGD, DerivationError, Mono, MultiplierFree, Sphere,
                           UnitInit, derive_for, parameterize, sde)
from tensor_engine import calculus
from tensor_engine import Envelope, solve
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.geometry import HYPERP, NGPT, SYNTHESIS, MOONLIGHT, DEEPSEEK_V41
from tensor_engine.param_geometry import is_vector
from tensor_engine.claims import WEIGHT_DECAY_EQUILIBRIUM
from tensor_engine.sde import TrainingScale, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.step_correlation import decay_correlation_factor
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.relative import Relative
from tests import bands
from tests.patching import patch_claim
from tests.slope_null import LEVEL

pytestmark = pytest.mark.usefixtures("one_thread")


F = Fraction
n = Mono.of(width=1)


def _rules(opt, graph=None, **kw):
    d = derive_for(graph or mlp(2), opt)
    return d, parameterize(d, opt, **kw)


@pytest.mark.parametrize("opt", [ADAM, SGD, MUON], ids=lambda o: o.name)
def test_update_reading_is_the_lr_wd_invariant(opt):
    """The default reading (radius = the updates' scale) gives back wd = -lr for every parameter."""
    _, rules = _rules(opt, deep_transformer(modern=True))
    for r in rules.values():
        if r.lr is not None and r.weight_decay is not None:
            assert r.weight_decay == -r.lr, r.param


def _tangent(rule) -> bool:
    """Whether ``rule`` records its decay coherence decided at its use (`decay_tangent_momentum`, `Rule.decided`)."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM_TANGENT, Decision
    return (DECAY_EQUILIBRIUM_TANGENT.name, Decision.DERIVED) in {(o.name, o.outcome) for o in rule.decided}


def test_derived_decay_states_its_equilibrium_assumption():
    """A rule carries the decay's step stationarity and one coherence statement exactly when it has a derived decay; a
    sphere's radius replaces decay; the coherence is stated or decided at the use. On a graph with no norm (no op of
    degree 0 in a weight, so no weight is scale-invariant) it is the stated `DECAY_EQUILIBRIUM`."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM, DECAY_STEP_STATIONARITY
    for opt in (ADAM, SGD, MUON, Sphere(MUON, edge=ADAM)):
        _, rules = _rules(opt, deep_transformer(modern=True))
        decayed = [r for r in rules.values() if r.weight_decay is not None]
        assert decayed
        for r in rules.values():
            coherence = (DECAY_EQUILIBRIUM in r.assumes) + _tangent(r)
            assert coherence == (r.weight_decay is not None) == (DECAY_STEP_STATIONARITY in r.assumes)
        graph = mlp(2)
        assert not any(op.kind == "norm" for op in graph.ops)
        assert all(DECAY_EQUILIBRIUM in r.assumes for r in _rules(opt, graph)[1].values() if r.weight_decay is not None)
    sphere_rules = _rules(Sphere(MUON, edge=ADAM), deep_transformer(modern=True))[1]
    assert any(r.weight_decay is None and r.lr is not None for r in sphere_rules.values())


def _norm_without_eps(eps):
    from tensor_engine.graph import Graph
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    g.loss(g.linear(g.norm(h, "bare", eps=eps), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("opt,eps,proved", [(SGD, 0.0, True), (SGD, 1e-6, False), (ADAM, 0.0, False),
                                            (calculus.LION, 0.0, False)], ids=["sgd", "sgd-eps", "adam", "lion"])
def test_decay_coherence_is_proved_only_where_the_graph_and_step_decide_it(opt, eps, proved):
    """`decay_tangent_momentum` discharges the coherence where the loss is exactly invariant under scaling the weight
    alone (an eps-free norm of W_in x) and the step is a one-pole linear filter (SGD's heavy ball); an eps, a sign or
    an Adam step leaves it stated: sign and Adam updates of a scale-invariant weight admit K_a = Theta(N). Discharged,
    it is a derived record on the rule (`Rule.decided`), not a statement."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM, DECAY_STEP_STATIONARITY, Rung
    rules = parameterize(derive_for(_norm_without_eps(eps), opt), opt)
    assert DECAY_EQUILIBRIUM.rung is Rung.STATED
    assert _tangent(rules["W_in"]) is proved and (DECAY_EQUILIBRIUM in rules["W_in"].assumes) is not proved
    assert DECAY_STEP_STATIONARITY in rules["W_in"].assumes
    # the readout is not scale-invariant
    assert DECAY_EQUILIBRIUM in rules["W_out"].assumes and not _tangent(rules["W_out"])


@pytest.fixture
def negative_pole(monkeypatch):
    """Heavy ball with pole -beta1: one-pole and linear, outside `decay_tangent_momentum`'s beta in [0, 1). Defined
    against a copy of the transform registry, so the probe never reaches `executed_transforms` or later tests."""
    monkeypatch.setattr(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS))

    @dataclasses.dataclass(frozen=True)
    class AlternatingMomentum(calculus.Identity):
        def momentum_filter(self, betas):
            return calculus.Momentum.HEAVY_BALL.filter(-betas[0])

    return AlternatingMomentum()


@pytest.mark.parametrize("probe", ["weight-relative", "negative-pole"])
def test_decay_coherence_stays_stated_outside_the_theorem_step(probe, request):
    """A linear one-pole step the theorem does not cover keeps the stated `DECAY_EQUILIBRIUM` on a scale-invariant
    weight: an RMS(W)-scaled step (no constant eta) and a negative pole."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM
    transform = (Relative(calculus.Identity(), normalised=False) if probe == "weight-relative"
                 else request.getfixturevalue("negative_pole"))
    opt = calculus.Chain(transform, "probe")
    assert transform.linear
    rules = parameterize(derive_for(_norm_without_eps(0.0), opt), opt)
    assert DECAY_EQUILIBRIUM in rules["W_in"].assumes and not _tangent(rules["W_in"])


def test_tangent_momentum_counts_the_coherence_once():
    """Heavy-ball SGD (the shipped step) on tangent gradients, and the induced radial share and the temporal coherence
    are one correction. The executed step is m' = beta m + g, W' = a W - eta m' entry by entry (to its rounding). With g
    the projection of an independent standard Gaussian onto W's tangent space (<W, g> = 0, E|g|^2 = N - 1,
    E<m, g'> = 0), (E|W|^2, E<W,m>, E|m|^2) follow `decay_tangent_momentum`'s linear recursions exactly, whose fixed
    point has radius eta^2 E|m|^2 K / (1 - a^2) with K = (1 + a beta) / (1 - a beta), `decay_correlation_factor`'s K for
    the step (not K times a radial factor), and radial share -beta sqrt((1 - a^2) / (1 - a^2 beta^2))."""
    beta, eta, a, size = F(7, 8), F(1, 128), F(63, 64), 32      # dyadic: lr * wd = 1 - a exactly
    K = (1 + a * beta) / (1 - a * beta)
    gen = torch.Generator().manual_seed(1)
    weight = torch.zeros(size, size, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([{"betas": (float(beta), 0.99), "params": [weight], "lr": float(eta),
                            "weight_decay": float((1 - a) / eta), "direction": "sgd"}])
    # truncation where a^n reaches machine epsilon (tail <= 2 eps beta / (1 - a beta)), plus n terms' rounding
    unit = 2.0 ** -53
    terms = math.ceil(math.log(2 * unit) / math.log(a))
    budget = 4 * unit * float(beta / (1 - a * beta)) + (terms + 8) * unit * float(K)
    factor = decay_correlation_factor(opt.param_groups[0]["transform"], (float(beta), 0.99), float(a), size, size)
    assert abs(factor - float(K)) <= budget
    with torch.no_grad():
        weight.add_(torch.randn(size, size, generator=gen, dtype=torch.float64))
    m = torch.zeros(size, size, dtype=torch.float64)
    for _ in range(200):
        w = weight.detach().clone()
        xi = torch.randn(size, size, generator=gen, dtype=torch.float64)
        g = xi - (xi * w).sum() / w.square().sum() * w
        weight.grad = g
        opt.step()
        m_next = opt.state[weight]["m"].clone()
        # each side takes at most three roundings, each within one unit of the bracket, and the difference one more
        assert ((m_next - (float(beta) * m + g)).abs() <= 8 * unit * (float(beta) * m.abs() + g.abs())).all()
        assert ((weight.detach() - (float(a) * w - float(eta) * m_next)).abs()
                <= 8 * unit * (float(a) * w.abs() + float(eta) * m_next.abs())).all()
        m = m_next
    steps = (size * size - 1) / (1 - beta ** 2)                  # E|m|^2 = beta^2 E|m|^2 + N - 1
    inner = -beta * eta * steps / (1 - a * beta)                  # E<W,m> = beta (a E<W,m> - eta E|m|^2)
    radius = (eta ** 2 * steps - 2 * a * eta * inner) / (1 - a ** 2)    # E|W|^2 = a^2 E|W|^2 - 2 a eta E<W,m> + eta^2 E|m|^2
    assert (1 - a ** 2) * radius / (eta ** 2 * steps) == K
    assert inner < 0 and inner ** 2 / (radius * steps) == beta ** 2 * (1 - a ** 2) / (1 - a ** 2 * beta ** 2)


def _sign_teacher_entry_moments(size: int, burn: int, steps: int) -> tuple[float, float]:
    """Exact mean and variance of one entry's Q = sum over t in (burn, burn + steps] of w_t^2, for
    w_t = -eta sum_{j <= t} a^(t-j) s_j from w_0 = 0 (eta = 1 / size, a = 1 - eta), s_j i.i.d. -1 (3/4), +1 (1/4).
    With e_j = s_j - mu, w_t = m_t + sum_j c_tj e_j, c_tj = -eta a^(t-j) for j <= t, and
    Q = sum_t m_t^2 + 2 sum_j b_j e_j + e'Ae (b_j = sum_t m_t c_tj, A = C'C), so
    var Q = 4 v |b|^2 + 4 mu3 sum_j b_j A_jj + (mu4 - 3 v^2) sum_j A_jj^2 + 2 v^2 |A|_F^2, where for
    m = max(j, k, burn + 1) A_jk = eta^2 a^(2m - j - k) (1 - a^(2 (end - m + 1))) / (1 - a^2). A's lags are summed to
    where a^(2 lag) is below 1e-50 (|A_jk| <= eta^2 a^|j-k| / (1 - a^2))."""
    eta = 1 / size
    a = 1 - eta
    probs = torch.tensor([0.75, 0.25], dtype=torch.float64)
    values = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    mu = float(probs @ values)
    v, mu3, mu4 = (float(probs @ (values - mu) ** k) for k in (2, 3, 4))
    end = burn + steps
    times = torch.arange(burn + 1, end + 1, dtype=torch.float64)
    mean_t = -eta * mu * (1 - a ** times) / (1 - a)
    expected = float((mean_t ** 2 + v * eta ** 2 * (1 - a ** (2 * times)) / (1 - a ** 2)).sum())
    j = torch.arange(1, end + 1, dtype=torch.float64)
    b = torch.zeros(end, dtype=torch.float64)
    for t, m in zip(range(burn + 1, end + 1), mean_t):      # b_j = -eta sum_{t >= max(j, burn + 1)} m_t a^(t - j)
        b[:t] += -eta * m * a ** (t - j[:t])

    def entries(lag: int) -> torch.Tensor:
        low, high = j[:end - lag], j[lag:]
        m = torch.clamp(high, min=burn + 1.0)
        return eta ** 2 * a ** (2 * m - low - high) * (1 - a ** (2 * (end - m + 1))) / (1 - a ** 2)

    diag = entries(0)
    frobenius = (diag ** 2).sum()
    for lag in range(1, min(end - 1, int(math.log(1e-50) / (2 * math.log(a)))) + 1):
        frobenius += 2 * (entries(lag) ** 2).sum()
    variance = (4 * v * (b ** 2).sum() + 4 * mu3 * (b * diag).sum() + (mu4 - 3 * v ** 2) * (diag ** 2).sum()
                + 2 * v ** 2 * frobenius)
    return expected, float(variance)


def _sign_teacher_moments(size: int, burn: int, steps: int) -> tuple[float, float]:
    """Exact mean and sd of the sign-teacher test's statistic (1 - a^2) / (eta N)^2 times the mean over t in
    (burn, burn + steps] of the sum over the N^2 independent entries of w_t^2."""
    expected, variance = _sign_teacher_entry_moments(size, burn, steps)
    scale = (1 - (1 - 1 / size) ** 2) / (1 / size * size) ** 2 / steps
    return scale * size ** 2 * expected, scale * size * variance ** 0.5


@pytest.mark.parametrize("size", [16, 64])
def test_unbiased_noise_sign_teacher_refutes_width_independent_coherence(size):
    """P46's asymmetric teacher through the shipped sign step (Lion at beta1 = 0): unbiased noise xi = -3 (3/4), 9 (1/4)
    on the raw gradient W - W*, eta = 1 - a = 1/N. On |W - W*| <= 2 the sign is i.i.d. with mean -1/2 and variance 3/4
    whatever W is, so each entry is an AR(1) with stationary mean 1/2 and variance (3/4) / (2N - 1): K_a = (N + 1) / 2
    exactly (`decay_coherence_certificate` (d)), while the engine's i.i.d.-gradient K_a for the step is 1. Hence
    `DECAY_EQUILIBRIUM` stays stated for sign steps."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM
    eta = 1 / size
    a = 1 - eta
    gen = torch.Generator().manual_seed(size)
    target = torch.full((size, size), size ** -0.5, dtype=torch.float64)
    weight = torch.zeros(size, size, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([{"betas": (0.0, 0.5), "params": [weight], "lr": eta, "weight_decay": 1.0,
                            "direction": "lion"}])
    assert decay_correlation_factor(opt.param_groups[0]["transform"], (0.0, 0.5), a, size, size) == 1.0
    radii, burn, steps, offset = [], 20 * size, 200 * size, 0.0
    for t in range(burn + steps):
        noise = torch.where(torch.rand(size, size, generator=gen, dtype=torch.float64) < 0.75, -3.0, 9.0)
        weight.grad = weight.detach() - target + noise
        offset = max(offset, weight.grad.sub(noise).abs().max().item())
        opt.step()
        if t >= burn:
            radii.append(float(weight.detach().square().sum()))
    assert offset <= 2.0        # the i.i.d. sign reading's premise held at every step
    measured = (1 - a ** 2) * (sum(radii) / len(radii)) / (eta * size) ** 2    # |u| = N: N^2 unit-sign entries
    # the exact finite-history mean and sd of this statistic under the i.i.d. sign law (all of w^2's cumulants)
    mean, sd = _sign_teacher_moments(size, burn, steps)
    assert mean == pytest.approx((size + 1) / 2, rel=1e-6)      # the stationary value, the transient from w_0 = 0 gone
    assert abs(measured - mean) < bands.z() * sd, (measured, mean, sd)
    rules = parameterize(derive_for(mlp(2), calculus.LION), calculus.LION)
    assert all(DECAY_EQUILIBRIUM in r.assumes for r in rules.values() if r.weight_decay is not None)


@pytest.mark.parametrize("a", [F(7, 8), F(15, 16)])
@pytest.mark.parametrize("law", [(0.0, 2.0), (-1.0, 1.0)], ids=["mean-one", "centred"])
def test_iid_gradients_hold_the_radius_only_when_centred(a, law):
    """The shipped SGD step (beta1 = 0) with coupled decay on gradients i.i.d. uniform on ``law``, independent of W.
    The parameter's 2^T entries enumerate every gradient path and every executed value is a dyadic rational float64
    holds exactly, so the entries' mean square IS E W_T^2 and equals the exact moment recurrence. Its stationary
    K_a = (1 - a^2) E W^2 / (eta^2 E g^2) is 1 + 2 a mu^2 / ((1 - a) E g^2): 1 when centred (the engine's i.i.d. K,
    `decay_correlation_factor`) and 1 / (1 - a) for {0, 2}, unbounded as a -> 1. Independence alone does not give
    K_a = Theta(1), so the texts claim it only for mean-zero gradients."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM
    steps, eta = 12, 1 - a                          # lr = 1 - a, wd = 1: every value has at most 4 T + 2 bits
    g0, g1 = law
    paths = torch.arange(2 ** steps)
    weight = torch.zeros(1, 2 ** steps, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([{"betas": (0.0, 0.99), "params": [weight], "lr": float(eta), "weight_decay": 1.0,
                            "direction": "sgd"}])
    for t in range(steps):
        weight.grad = torch.where((paths >> t) & 1 == 1, g1, g0).to(torch.float64).reshape(1, -1)
        opt.step()
    executed = sum(F(w) ** 2 for w in weight.detach().flatten().tolist()) / 2 ** steps
    mu, g2 = (F(g0) + F(g1)) / 2, (F(g0) ** 2 + F(g1) ** 2) / 2
    mean, square = F(0), F(0)
    for _ in range(steps):
        mean, square = a * mean - eta * mu, a * a * square - 2 * a * eta * mu * mean + eta * eta * g2
    assert executed == square
    stationary_mean = -eta * mu / (1 - a)
    stationary = (eta * eta * g2 - 2 * a * eta * mu * stationary_mean) / (1 - a * a)
    K = (1 - a * a) * stationary / (eta * eta * g2)
    assert K == (1 / (1 - a) if mu else 1)
    assert decay_correlation_factor(opt.param_groups[0]["transform"], (0.0, 0.99), float(a), 1, 2 ** steps) == 1.0
    for text in (WEIGHT_DECAY_EQUILIBRIUM.statement, DECAY_EQUILIBRIUM.statement,
                 calculus.Optimizer.weight_decay.__doc__, decay_correlation_factor.__doc__):
        for sentence in re.split(r"\.\s+(?=[A-Z(])", text):
            if "Theta(1)" in sentence and ("i.i.d." in sentence or "independent" in sentence):
                assert "mean zero" in sentence, sentence


@pytest.mark.parametrize("eps", [0.25, 1e-8])
def test_adam_tangent_orbit_runs_on_the_shipped_step(eps):
    """`decay_adam_tangent_orbit` on the shipped Adam step with coupled decay: from the orbit's state at t (stationary
    buffers, bias corrections at their limit 1, i.e. zero beta products), with autograd's gradient of
    F = log(y^2 / x^2) / 2, one step gives the orbit's state at t + 1. Adam from zero buffers is not the orbit. The
    claim's identity proves the loss's gradient, not only the vector field it names."""
    from tensor_engine.claims import DECAY_ADAM_TANGENT_ORBIT
    assert "HasDerivAt (fun x' : ℝ => Real.log (y ^ 2 / x' ^ 2) / 2) (-1 / x) x" in DECAY_ADAM_TANGENT_ORBIT.lean_identity
    a, eta, beta1, beta2 = 0.5, 0.1, 0.5, 0.75
    kappa = (1 - beta1) / (1 + beta1)
    c, d = eta / (1 - a), eta * kappa / (1 + a)
    H, b = 2 * c / (1 + math.sqrt(1 + 4 * eps * c)), 2 * d / (1 + math.sqrt(1 + 4 * eps * d))
    weight = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([{"betas": (beta1, beta2), "params": [weight], "lr": eta, "weight_decay": (1 - a) / eta,
                            "direction": "adam", "eps": eps}])
    sign = lambda t: (-1.0) ** t
    point = lambda t: torch.tensor([[H, sign(t) * b]], dtype=torch.float64)
    first = lambda t: torch.tensor([[-1 / H, kappa * sign(t) / b]], dtype=torch.float64)
    second = torch.tensor([[1 / H ** 2, 1 / b ** 2]], dtype=torch.float64)
    # every quantity is at most 16 roundings deep, and the alternating coordinate's two cancellations (its buffer and
    # its decayed step) each lose at most a factor 1 + 2 max(a, beta1) = 2: 4 * 16 ulps
    tol = 64 * 2.0 ** -53
    for t in range(1, 5):
        with torch.no_grad():
            weight.copy_(point(t))
        opt.state[weight] = {"t": t, "m": first(t - 1), "v": second.clone(), "m_beta_product": 0.0,
                             "m_constant_beta": None, "v_beta_product": 0.0, "v_constant_beta": None}
        x, y = weight[0, 0], weight[0, 1]
        (weight.grad,) = torch.autograd.grad(torch.log(y ** 2 / x ** 2) / 2, weight)
        opt.step()
        state = opt.state[weight]
        for executed, orbit in ((weight.detach(), point(t + 1)), (state["m"], first(t)), (state["v"], second)):
            assert ((executed - orbit).abs() <= tol * orbit.abs()).all(), (executed, orbit)


def test_schedule_undetermined_decay_states_no_equilibrium_assumption():
    """A schedule that leaves the decay undetermined leaves nothing for the equilibrium assumption to cover."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM
    from tensor_engine.calculus import Chain, Identity
    from tensor_engine.sde import StationaryResponse, Undetermined
    from tests.test_batch_duration import ranged
    optimizer = Chain(Identity(memory_class="fixed"))
    derivation = derive_for(mlp(biases=False), optimizer)
    training = ranged(stationary_response=StationaryResponse.UNDETERMINED)
    rule = parameterize(derivation, optimizer, training=training)["W_h1"]
    assert isinstance(rule.weight_decay, Undetermined)
    assert DECAY_EQUILIBRIUM not in rule.assumes


@pytest.mark.parametrize("opt", [ADAM, SGD, MUON], ids=lambda o: o.name)
def test_init_reading_holds_the_init_radius(opt):
    """wd = 2 (mu - sigma) - lr; zero-initialised weights fall back to the grown scale (wd = -lr)."""
    d, rules = _rules(opt, deep_transformer(modern=True), decay_radius="init")
    for name, r in rules.items():
        p = d.params[name]
        if r.lr is None or r.weight_decay is None:
            continue
        radius = p.sigma if p.sigma is not None else p.mu
        assert r.weight_decay == (p.mu - radius) * 2 - r.lr, name


def test_hidden_matrix_decays_weaker_under_the_init_reading():
    """muP MLP: the hidden matrix (sigma n^-1/2, mu n^-1) gets wd ~ n^0 under Adam (lr n^-1) instead of n^1, and
    n^-1 instead of n^0 under SGD; the readout (sigma = mu = n^-1) and the zero-init biases do not change."""
    for opt, before, after in ((ADAM, n, Mono()), (SGD, Mono(), -n)):
        _, update = _rules(opt)
        _, init = _rules(opt, decay_radius="init")
        assert (update["W_h1"].weight_decay, init["W_h1"].weight_decay) == (before, after)
        for name in ("W_out", "b_in", "b_h1", "b_out", "W_in"):
            assert update[name].weight_decay == init[name].weight_decay, name


def test_init_reading_is_gauge_invariant():
    """lr * wd (the per-step decay) does not depend on how sigma is split between multiplier and init."""
    d = derive_for(deep_transformer(modern=True), ADAM)
    a = parameterize(d, ADAM, MultiplierFree(), decay_radius="init")
    b = parameterize(d, ADAM, UnitInit(), decay_radius="init")
    for name in a:
        if a[name].weight_decay is not None:
            assert a[name].weight_decay + a[name].lr == b[name].weight_decay + b[name].lr, name


def test_sphere_needs_no_weight_decay():
    d, rules = _rules(Sphere(MUON), deep_transformer(stream="normalized", logit_scale=True, modern=True),
                      decay_radius="init")
    on_sphere = [r for name, r in rules.items() if d.params[name].param.is_matrix and r.weight_decay is None]
    assert on_sphere


def test_envelopes_scale_through_the_claim():
    """An lr that is an envelope (positions-dependent Adam lr) goes through the claim's coefficient -1."""
    lr = mono_min([n * F(-1, 2), Mono.of(width=-1, positions=F(1, 2))])
    assert lr * -1 == -lr and (lr * 2).kind == "min" and (lr * 2).terms == tuple(t * 2 for t in lr.terms)
    (wd,) = WEIGHT_DECAY_EQUILIBRIUM.exponent(ratio=Mono(), lr=lr)
    assert wd == -lr


@pytest.mark.parametrize("skew", [Mono(), Mono.of(depth=-1)])
def test_envelope_weight_decay_is_exact_on_every_ray(skew):
    """The init reading wd = 2 (mu - sigma) - lr with envelope mu and lr is exact on every ray, whether or not the same
    regime wins in both (envelopes are closed under the claim's arithmetic; nothing is paired branch by branch)."""
    mu = mono_min([n * F(-1, 2), Mono.of(width=-1, positions=F(1, 2))])
    sigma = n * F(-1, 2)
    first, second = (mu - sigma).terms
    lr = mono_min([first + Mono.of(depth=-1), second + Mono.of(depth=-1) + skew])
    wd = calculus.Optimizer().weight_decay(SimpleNamespace(mu=mu, sigma=sigma), lr, "init")
    for w in ({"width": F(a), "positions": F(b), "depth": F(c)} for a in range(3) for b in range(3) for c in range(3)):
        assert wd.at(w) == 2 * (mu.at(w) - sigma.at(w)) - lr.at(w)


def test_adam_with_positions_envelopes():
    """With a positions-dependent lr = min(n^-1/2, positions^1/2 n^-1) (a sampled envelope), the init reading gives
    wd = lr - 2 sigma and the update reading -lr, exactly on every ray of the returned rule."""
    d = derive_for(deep_transformer(modern=True, positions=Mono.of(positions=1)), ADAM)
    init = parameterize(d, ADAM, decay_radius="init")
    update = parameterize(d, ADAM)
    pos = Mono.of(positions=F(1, 2))
    assert init["W_q"].weight_decay == mono_min([n * F(1, 2), pos])
    assert init["unembed"].weight_decay == mono_min([n * F(3, 2), pos + n])       # sigma = n^-1
    for name in ("W_q", "W_down", "unembed"):
        assert isinstance(init[name].lr, Envelope) and f"mu[{name}]" in d.coupled
        assert update[name].weight_decay == -init[name].lr == mono_max([-t for t in init[name].lr.terms])
        assert init[name].weight_decay == init[name].lr - 2 * d.params[name].sigma, name


def test_budget_exhaustion_keeps_the_sampled_rule(monkeypatch):
    """Exhausting exact exploration returns the complete sampled rule, never a partial atlas."""
    monkeypatch.setattr(solve, "PARAMETRIC_REGION_BUDGET", 0)
    d = derive_for(deep_transformer(modern=True, positions=Mono.of(positions=1)), ADAM)
    trained = ("W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down", "unembed")
    assert all("sampled-on-budget" in d.coupled[f"mu[{name}]"].reason
               and "budget exhausted after 0 work units" in d.coupled[f"mu[{name}]"].reason for name in trained)
    init = parameterize(d, ADAM, decay_radius="init")
    assert init["W_q"].lr == mono_min([Mono.of(width=-1, positions=F(1, 2)), Mono.of(width=F(-1, 2))])


def test_unknown_radius_is_rejected():
    with pytest.raises(ValueError):
        _rules(ADAM, decay_radius="half")


# needs rule integration
def test_weight_decay_comes_from_the_claim(monkeypatch):
    patched = WEIGHT_DECAY_EQUILIBRIUM.__class__(**{**WEIGHT_DECAY_EQUILIBRIUM.__dict__,
                                                   "terms": ((("ratio", F(1)), ("lr", F(-1))),)})
    patch_claim(monkeypatch, calculus, "WEIGHT_DECAY_EQUILIBRIUM", patched)
    _, rules = _rules(ADAM, decay_radius="init")
    assert rules["W_h1"].weight_decay == n * F(1, 2)          # (mu - sigma) - lr = -1/2 + 1


# ------------------------------------------------------------------ the claim's identities, numerically

def _decay_for(eta, U, r0):
    x = (eta * U / r0) ** 2
    return (1 - math.sqrt(1 - x)) / eta


def test_norm_recursion_settles_at_the_claimed_radius():
    """Normalised steps on a scale-invariant loss (the gradient of f(W / |W|) is orthogonal to W) with the claim's
    decay: |W_t| converges to the init radius r0 from above and below, as (1 - eta wd)^(2t)."""
    gen = torch.Generator().manual_seed(0)
    dim, eta, U, r0 = 512, 0.1, 1.0, 0.5
    wd = _decay_for(eta, U, r0)
    target = torch.randn(dim, generator=gen, dtype=torch.float64)
    for start in (0.2, 2.0):
        W = torch.randn(dim, generator=gen, dtype=torch.float64)
        W = W / W.norm() * start
        q2 = (1 - eta * wd) ** 2
        r_star2 = eta ** 2 * U ** 2 / (1 - q2)
        assert r_star2 == pytest.approx(r0 ** 2)
        for t in range(1, 400):
            W.requires_grad_(True)
            noise = torch.randn(dim, generator=gen, dtype=torch.float64)
            loss = ((W / W.norm()) * (target + noise)).sum()        # scale-invariant in W
            (g,) = torch.autograd.grad(loss, W)
            W = W.detach()
            assert abs(float(g @ W)) < 1e-9 * float(g.norm() * W.norm())
            W = (1 - eta * wd) * W - eta * U * g / g.norm()
            predicted = r_star2 + q2 ** t * (start ** 2 - r_star2)
            assert float(W.norm() ** 2) == pytest.approx(predicted, rel=1e-9)
        assert float(W.norm()) == pytest.approx(r0, rel=1e-3)


def test_decay_is_within_a_factor_two_of_the_exponent_reading():
    for eta, U, r0 in ((0.1, 1.0, 2.0), (1e-3, 3.0, 0.01), (0.5, 1.0, 0.6)):
        x = (eta * U / r0) ** 2
        wd = _decay_for(eta, U, r0)
        assert x / 2 <= eta * wd <= x


def test_executed_equilibrium_is_two_sided_in_its_coherence():
    """Claim (e) on an executed run: heavy-ball SGD through `EngineOptimizer` on tangent Gaussian gradients settles at a
    mean radius R^2 within [K eta U^2 / (2 wd), K eta U^2 / wd] at the measured step size U^2 = E|u|^2, with
    k0 = k1 = K the step's derived K_a (`decay_correlation_factor`, `decay_tangent_momentum`'s step); the bound read
    at 4 wd or wd / 4 (a wrong decay scaling) misses it. The operational K_a = (1 - a^2) R^2 / (eta U)^2 also satisfies
    it."""
    beta, eta, a, size, burn, steps = 0.9, 1 / 64, 0.5, 16, 100, 2000
    wd = (1 - a) / eta
    gen = torch.Generator().manual_seed(3)
    weight = torch.randn(size, size, generator=gen, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([{"betas": (beta, 0.99), "params": [weight], "lr": eta, "weight_decay": wd,
                            "direction": "sgd"}])
    radii, moved = [], []
    for t in range(burn + steps):
        old = weight.detach().clone()
        xi = torch.randn(size, size, generator=gen, dtype=torch.float64)
        weight.grad = xi - (xi * old).sum() / old.square().sum() * old
        opt.step()
        if t >= burn:
            radii.append(float(weight.detach().square().sum()))
            moved.append(float(((a * old - weight.detach()) / eta).square().sum()))
    R2, U2 = np.mean(radii), np.mean(moved)
    derived = decay_correlation_factor(opt.param_groups[0]["transform"], (beta, 0.99), a, size, size)

    def within(K, decay):
        return K * eta * U2 / (2 * decay) <= R2 <= K * eta * U2 / decay

    assert 0 < eta * wd <= 1 and within(derived, wd)
    assert not within(derived, 4 * wd) and not within(derived, wd / 4)
    assert within((1 - a ** 2) * R2 / (eta ** 2 * U2), wd)


def test_sphere_decay_is_an_lr_rescaling():
    gen = torch.Generator().manual_seed(1)
    W, u = torch.randn(64, generator=gen, dtype=torch.float64), torch.randn(64, generator=gen, dtype=torch.float64)
    eta, wd, r = 0.1, 0.3, 2.0

    def retract(v):
        return r * v / v.norm()

    assert torch.allclose(retract(W - eta * (u + wd * W)), retract(W - eta / (1 - eta * wd) * u))


def test_negative_norm_eps_is_refused_so_unfloored_means_eps_free():
    """eps = -1 under an RMS norm of a two-entry column read as exactly scale-invariant (not floored) while its loss
    w_1 / sqrt(|w|^2 / 2 - 1) has <w, g> = -2 at w = (2, 0): the builder refuses eps < 0."""
    from tensor_engine.graph import Graph
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    with pytest.raises(ValueError, match="eps -1.0 < 0"):
        g.norm(h, "bare", eps=-1.0)
    w = torch.tensor([2.0, 0.0], dtype=torch.float64, requires_grad=True)
    (w[0] / (w.square().mean() - 1).sqrt()).backward()
    assert float(w.grad @ w.detach()) == pytest.approx(-2.0)


@pytest.mark.slow
@pytest.mark.parametrize("direction,momentum", [("adam", 0.0), ("adam", 0.9), ("adam", 0.99),
                                                  ("muon", 0.0), ("muon", 0.95)])
def test_shipped_optimizer_momentum_inflates_weight_decay_equilibrium(direction, momentum):
    """The free-weight equilibrium includes correlations between shipped optimizer steps, not only their norms. Eight
    independent runs (seeds 1729, 1730, ...) are the replicates of the paired ratio of their post-burn-in radius and
    update contribution, tested against K."""
    eta, wd, size, runs = 0.01, 1.0, 64, 8
    a = 1 - eta * wd
    burn = max(1000, round(10 / (1 - momentum)))        # ten memories: the start is forgotten
    radius, moved = np.zeros(runs), np.zeros(runs)
    for run in range(runs):
        torch.manual_seed(1729 + run)
        weight = torch.zeros(size, size, dtype=torch.float64, requires_grad=True)
        betas, kwargs = ((momentum, 0.99), {}) if direction == "adam" else ((0.9, 0.99), {"momentum": momentum})
        opt = EngineOptimizer([{"betas": betas, "params": [weight], "lr": eta, "eps": DEFAULT_EPS,
                                "weight_decay": wd, "direction": direction, "sphere": False, "out_ndim": 1}], **kwargs)
        radii, steps = [], []
        for t in range(3 * burn):
            old = weight.detach().clone()
            weight.grad = torch.randn_like(weight)
            opt.step()
            if t >= burn:
                radii.append(float(weight.detach().square().sum()))
                steps.append(float(((a * old - weight.detach()) / eta).square().sum()))
        radius[run], moved[run] = np.mean(radii), eta ** 2 * np.mean(steps) / (1 - a ** 2)
    K = decay_correlation_factor(opt.param_groups[0]["transform"], opt.param_groups[0]["betas"], a, size, size)
    measured = radius.mean() / moved.mean()
    assert measured == pytest.approx(K, rel=bands.ratio_rel(radius, moved, K))
    if direction == "adam" and momentum == 0.9:
        assert measured > 10


def test_adam_ema_correlation_closed_form():
    """Adam's EMA filter has rho_d = beta1^d and the finite geometric expression for K_a."""
    a, beta = 0.97, 0.9
    transform = calculus.group_transform({"direction": "adam"})
    rho = transform.momentum_filter((beta, 0.99)).autocorrelation()
    assert rho.taps == (1.0,) and len(rho.tails) == 1 and rho.tails[0] == pytest.approx((1.0, beta))
    closed = (1 + a * beta) / (1 - a * beta)
    numeric = 1 + 2 * sum((a * beta) ** d for d in range(1, 10000))
    assert closed == pytest.approx(numeric, rel=1e-14)


# Expected flags in graph order (input matrix, hidden matrix, vector, zero-init head), or a geometry predicate.
@pytest.mark.parametrize("opt, expected", [
    (calculus.ADAM, (True, True, True, True)),
    (calculus.SGD, (True, True, True, True)),
    (calculus.LION, (True, True, True, True)),
    # Factored and block second moments read row / column statistics: not entrywise, so EngineOptimizer runs them.
    (ADAFACTOR, (False, False, False, False)),
    (calculus.ADAM_MINI, (False, False, False, False)),
    (calculus.MUON, (False, False, True, False)),
    (calculus.SHAMPOO, (False, False, True, False)),
    (calculus.SHAMPOO2, (False, False, True, False)),
    (calculus.SOAP, (False, False, True, False)),
    (HYPERP, (True, False, True, True)),
    (NGPT, (False, False, True, True)),
    (SYNTHESIS, (False, False, True, True)),
    (MOONLIGHT, (True, False, True, True)),
    (DEEPSEEK_V41, is_vector),
    (Sphere(ADAM), (False, False, True, True)),
    (Sphere(SGD), (False, False, True, True)),
    (Sphere(calculus.LION, per="row"), (False, False, True, True)),
    (Sphere(MUON), (False, False, True, False)),
    (Sphere(calculus.SHAMPOO), (False, False, True, False)),
    (Sphere(ADAM, per="row", step="raw"), (False, False, True, True)),
    (Sphere(MUON, edge=ADAM), (False, False, True, True)),
    (Sphere(MUON, edge=ADAM, exclude_input=True), (True, False, True, True)),
    (calculus.Chain(calculus.Grafted(calculus.Elementwise(), calculus.Elementwise())),
     (False, False, True, False)),
    (calculus.Chain(calculus.Grafted(calculus.Orthogonal(), calculus.Orthogonal())),
     (False, False, True, False)),
    (ADEMAMIX, (False, False, False, False)),
    (MARS, (False, False, False, False)),
], ids=lambda value: value.name if isinstance(value, calculus.Optimizer) else None)
def test_plain_step_matches_each_optimizer_geometry(opt, expected):
    from tensor_engine import Graph

    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in")), n, "input")
    h = g.act(h, "relu")
    h = g.bias(g.linear(h, n, "hidden"), "bias")
    g.loss(g.linear(h, g.dim("out"), "head", zero_init=True))
    d, rules = _rules(opt, g)
    assert not calculus.Manifold.holds(d.params["head"].param)
    for i, (name, p) in enumerate(g.params.items()):
        r = d.params[name]
        plain = expected(p, r.geometry) if callable(expected) else expected[i]
        transform = opt.transform_for(r.param, r.geometry)
        assert (opt.manifold_for(r.param, r.geometry) is None and transform.plain_step) is plain, name
        assert rules[name].stock == (transform.stock if plain else None), name


def test_rule_requires_stock_and_frozen_rules_have_no_step():
    from tensor_engine.parameterization import Rule, Status
    from tensor_engine.roles import parameter_roles

    g = mlp(2)
    with pytest.raises(TypeError, match="stock"):
        Rule("W_h1", "n", Mono(), Mono(), Mono(), None, role=parameter_roles(g)["W_h1"])
    g.freeze("W_h1")
    _, rules = _rules(Sphere(MUON), g)
    assert rules["W_h1"].lr is None and rules["W_h1"].status is Status.FROZEN
    assert rules["W_h1"].stock is None


def test_decay_coherence_is_not_certified_through_a_spectral_ball_projection():
    """`decay_tangent_momentum` models W' = a W - eta g with no projection. On a two-entry column with an eps-free L2
    normalisation, readout w_1 / |w|, beta1 = 0, radius 1, a = 1/2, eta = sqrt 6, the shipped spectral-ball step
    alternates between w_pm = (-sqrt(2/3), +-1/sqrt 3) exactly (the raw proposal is 1.5 w_mp, clipped to w_mp), with
    K_a = (1 - a^2) R^2 / (eta^2 |g|^2) = 3/8, not the theorem's 1. So the certification is withheld under SpectralBall."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM
    from tensor_engine.calculus import Assignment, SpectralBall
    eta, a = math.sqrt(6.0), 0.5
    plus = torch.tensor([[-math.sqrt(2 / 3)], [1 / math.sqrt(3)]], dtype=torch.float64)
    minus = plus * torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    weight = plus.clone().requires_grad_(True)
    opt = EngineOptimizer([{"betas": (0.0, 0.5), "params": [weight], "lr": eta, "weight_decay": (1 - a) / eta,
                            "direction": "sgd", "sphere": False, "step": "raw", "constraint": "spectral_ball"}])
    for expected in (minus, plus, minus):
        w = weight.detach().clone().requires_grad_(True)
        (w[0, 0] / w.norm()).backward()
        grad = w.grad
        assert abs(float(grad.reshape(-1) @ w.detach().reshape(-1))) < 1e-12        # tangent: <w, g> = 0
        weight.grad = grad
        opt.step()
        assert torch.allclose(weight.detach(), expected, atol=1e-12)
    assert (1 - a ** 2) * 1.0 / (eta ** 2 * float(grad.square().sum())) == pytest.approx(3 / 8)
    ball = Assignment([(lambda param, geometry: True, SGD, SpectralBall())], "spectral-ball probe")
    rules = parameterize(derive_for(_norm_without_eps(0.0), ball), ball)
    assert DECAY_EQUILIBRIUM in rules["W_in"].assumes and not _tangent(rules["W_in"])


@pytest.mark.parametrize("size, burn, steps", [(2, 1, 1), (3, 2, 2), (4, 3, 3), (2, 0, 4), (3, 4, 2)])
def test_sign_teacher_entry_moments_are_the_enumerated_ones(size, burn, steps):
    """`_sign_teacher_entry_moments` against enumeration of every sign path with exact rationals (size 2, burn 1,
    steps 1: Var Q = 60 / 1024), burn-in innovations included."""
    eta = F(1, size)
    a = 1 - eta
    mean = second = F(0)
    for path in itertools.product((-1, 1), repeat=burn + steps):
        prob, w, q = F(1), F(0), F(0)
        for t, s in enumerate(path, 1):
            prob *= F(3, 4) if s == -1 else F(1, 4)
            w = a * w - eta * s
            q += w * w if t > burn else 0
        mean, second = mean + prob * q, second + prob * q * q
    expected, variance = _sign_teacher_entry_moments(size, burn, steps)
    assert expected == pytest.approx(float(mean), rel=1e-12)
    assert variance == pytest.approx(float(second - mean ** 2), rel=1e-12)
    assert (size, burn, steps) != (2, 1, 1) or second - mean ** 2 == F(60, 1024)


SIGN_GROUPS = 20    # unbiased group variances behind one studentised variance z


def _sign_teacher_studentised(size: int, seed: int, entries: int = 20000, groups: int = SIGN_GROUPS) -> tuple[float, float, float]:
    """The pure sign AR(1) (no optimizer) at the test's burn = 20 N, steps = 200 N over ``entries`` independent entries:
    (z for Q's mean, z for its variance, with the exact moments): the variance's z studentises the mean of ``groups``
    unbiased group variances (E = Var Q exactly) by their spread."""
    burn, steps = 20 * size, 200 * size
    eta = 1 / size
    a = 1 - eta
    gen = torch.Generator().manual_seed(seed)
    w = torch.zeros(entries, dtype=torch.float64)
    q = torch.zeros(entries, dtype=torch.float64)
    for t in range(burn + steps):
        s = torch.where(torch.rand(entries, generator=gen, dtype=torch.float64) < 0.75, -1.0, 1.0)
        w = a * w - eta * s
        if t >= burn:
            q += w.square()
    expected, variance = _sign_teacher_entry_moments(size, burn, steps)
    group_variances = q.reshape(groups, -1).var(1, unbiased=True)
    error = group_variances.std().item() / math.sqrt(groups)
    return ((q.mean().item() - expected) / math.sqrt(variance / entries),
            (group_variances.mean().item() - variance) / error, error)


@pytest.mark.parametrize("seed", [101, 202])
@pytest.mark.parametrize("size", [16, 64])
def test_sign_teacher_entry_moments_match_simulation_at_the_operating_point(size, seed):
    """20000 independent entries at the test's operating point: the sample mean of Q is within its band of its exact
    mean (normal z), and the mean of 20 unbiased group variances within its band of the exact variance (Student t with 19
    degrees of freedom, the studentising spread's); the band is checked against 40 further null seeds per size by the
    slow calibration test below."""
    mean_z, variance_z, _ = _sign_teacher_studentised(size, seed)
    assert abs(mean_z) < bands.z(tests=2), mean_z
    assert abs(variance_z) < bands.t(SIGN_GROUPS - 1, tests=2), variance_z


def _t_law_rejected(draws, df: int) -> np.ndarray:
    """One predeclared family over each row of ``draws`` claimed iid Student t(df): their normal scores
    Phi^-1(F_t(z)) are iid N(0, 1) exactly under that law, so their mean (z band), sd (chi band) and largest |score|
    (each draw a z band) each get an exact third of the level. The studentised draws are t(df) only as far as their
    group variances are Gaussian: an approximation, stated."""
    scores = stats.norm.ppf(stats.t.cdf(np.asarray(draws, dtype=float), df))
    n = scores.shape[-1]
    low, high = bands.std_ratio(n, tests=3)
    spread = scores.std(-1, ddof=1)
    return ((np.abs(scores.mean(-1)) > bands.gaussian_mean(n, 1.0, tests=3)) | (spread < low) | (spread > high)
            | (np.abs(scores).max(-1) > bands.z(tests=3 * n)))


def test_the_t_law_family_rejects_at_the_level():
    """`_t_law_rejected` on 40 iid t19 draws (the calibration's law and n): over 100000 null replicates it rejects
    within the exact binomial interval of the level (Bonferroni's union of three thirds, just under it)."""
    rng = np.random.default_rng([20261125, 707])
    replicates = 100000
    fired = _t_law_rejected(rng.standard_t(SIGN_GROUPS - 1, (replicates, 40)), SIGN_GROUPS - 1).sum()
    lo, hi = stats.binom.interval(LEVEL, replicates, 1 - LEVEL)
    assert lo <= fired <= hi, (fired, lo, hi)


@pytest.mark.slow
@pytest.mark.parametrize("size", [16, 64])
def test_sign_teacher_studentised_variance_is_calibrated_at_the_operating_point(size):
    """Calibration of the actual statistic, 40 null seeds (1000..1039) at entries = 20000 per size: its z values are
    iid Student t with 19 degrees of freedom (the studentising spread's), by `_t_law_rejected`'s mean, scale and
    extremes."""
    draws = [_sign_teacher_studentised(size, 1000 + k)[1] for k in range(40)]
    assert not _t_law_rejected(draws, SIGN_GROUPS - 1), draws
