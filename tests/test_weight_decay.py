"""Weight decay from the equilibrium-radius principle (claim `weight_decay_equilibrium`, todo P2.16).

Coupled decay settles at a radius set by the long-run update contribution; momentum correlations inflate it.
`parameterize(decay_radius=...)` reads the rule at the update scale ("update", the lr * wd invariant) or the init
scale ("init", the principle)."""
import dataclasses
import itertools
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import (ADAFACTOR, ADAM, ADEMAMIX, MARS, MUON, SGD, DerivationError, Mono, MultiplierFree, Sphere,
                           UnitInit, derive_for, parameterize, sde)
from tensor_engine import calculus
from tensor_engine import Envelope, solve
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.geometry import HYPERP, NGPT, SYNTHESIS, MOONLIGHT, DEEPSEEK_V41
from tensor_engine.claims import WEIGHT_DECAY_EQUILIBRIUM
from tensor_engine.sde import TrainingScale, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.step_correlation import decay_correlation_factor
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.relative import Relative
from tests.patching import patch_claim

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


def test_derived_decay_states_its_equilibrium_assumption():
    """A rule carries the decay's step stationarity and one coherence statement exactly when it has a derived decay; a
    sphere's radius replaces decay. On a graph with no norm (no op of degree 0 in a weight, so no weight is
    scale-invariant) the coherence is the stated `DECAY_EQUILIBRIUM`."""
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, DECAY_STEP_STATIONARITY
    for opt in (ADAM, SGD, MUON, Sphere(MUON, edge=ADAM)):
        _, rules = _rules(opt, deep_transformer(modern=True))
        decayed = [r for r in rules.values() if r.weight_decay is not None]
        assert decayed
        for r in rules.values():
            coherence = (DECAY_EQUILIBRIUM in r.assumes) + (DECAY_EQUILIBRIUM_TANGENT in r.assumes)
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
    an Adam step leaves it stated: sign and Adam updates of a scale-invariant weight admit K_a = Theta(N)."""
    from tensor_engine.assumptions import (DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, DECAY_STEP_STATIONARITY,
                                           Rung)
    rules = parameterize(derive_for(_norm_without_eps(eps), opt), opt)
    assert DECAY_EQUILIBRIUM_TANGENT.rung is Rung.PROVED and DECAY_EQUILIBRIUM.rung is Rung.STATED
    expected = DECAY_EQUILIBRIUM_TANGENT if proved else DECAY_EQUILIBRIUM
    assert expected in rules["W_in"].assumes and DECAY_STEP_STATIONARITY in rules["W_in"].assumes
    assert DECAY_EQUILIBRIUM in rules["W_out"].assumes        # the readout is not scale-invariant
    assert DECAY_EQUILIBRIUM_TANGENT not in rules["W_out"].assumes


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
    from tensor_engine.assumptions import DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT
    transform = (Relative(calculus.Identity(), normalised=False) if probe == "weight-relative"
                 else request.getfixturevalue("negative_pole"))
    opt = calculus.Chain(transform, "probe")
    assert transform.linear
    rules = parameterize(derive_for(_norm_without_eps(0.0), opt), opt)
    assert DECAY_EQUILIBRIUM in rules["W_in"].assumes and DECAY_EQUILIBRIUM_TANGENT not in rules["W_in"].assumes


def test_tangent_momentum_counts_the_coherence_once():
    """Heavy-ball SGD (the shipped step) on tangent gradients runs `decay_tangent_momentum`'s recursions exactly, and
    the induced radial share and the temporal coherence are one correction. The radius is eta^2 E|m|^2 K / (1 - a^2)
    with K = (1 + a beta) / (1 - a beta), which is `decay_correlation_factor`'s K for the step (not K times a radial
    factor), and the radial share is -beta sqrt((1 - a^2) / (1 - a^2 beta^2))."""
    beta, eta, a, size = 0.9, 0.01, 0.98, 32
    K = (1 + a * beta) / (1 - a * beta)
    gen = torch.Generator().manual_seed(1)
    weight = torch.zeros(size, size, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([{"betas": (beta, 0.99), "params": [weight], "lr": eta, "weight_decay": (1 - a) / eta,
                            "direction": "sgd"}])
    assert decay_correlation_factor(opt.param_groups[0]["transform"], (beta, 0.99), a, size, size) == pytest.approx(K)
    with torch.no_grad():
        weight.add_(torch.randn(size, size, generator=gen, dtype=torch.float64))
    radii, steps, inner = [], [], []
    for t in range(12000):
        w = weight.detach().clone()
        xi = torch.randn(size, size, generator=gen, dtype=torch.float64)
        weight.grad = xi - (xi * w).sum() / w.square().sum() * w       # tangent: <W_t, g_t> = 0
        opt.step()
        m = (a * w - weight.detach()) / eta
        radii.append(float(w.square().sum()))
        steps.append(float(m.square().sum()))
        inner.append(float((w * m).sum()))
    for t in range(len(radii) - 1):         # (b): exact up to float64 rounding
        assert inner[t + 1] == pytest.approx(beta * (a * inner[t] - eta * steps[t]), rel=1e-9, abs=1e-9 * steps[t])
        assert radii[t + 1] == pytest.approx(a * a * radii[t] - 2 * a * eta * inner[t] + eta * eta * steps[t],
                                             rel=1e-9)
    R2, U2 = sum(radii[2000:]) / 10000, sum(steps[2000:]) / 10000
    # error budget: over 12 seeds the relative errors of K and the share have sd 9e-5 and 2e-5, so 1e-3 is >= 10 sd
    assert (1 - a ** 2) * R2 / (eta ** 2 * U2) == pytest.approx(K, rel=1e-3)
    share = sum(inner[2000:]) / 10000 / math.sqrt(R2 * U2)
    assert share == pytest.approx(-beta * math.sqrt((1 - a ** 2) / (1 - a ** 2 * beta ** 2)), rel=1e-3)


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
    # error budget: 2 mu z dominates w^2's fluctuation (var 4 mu^2 v, integrated autocorrelation (1 + a) / (1 - a)),
    # so the mean radius has relative sd sqrt(3 / (4 T)) / (N (1/4 + v)) over N^2 independent entries; tolerance 5 sd
    sd = math.sqrt(3 / (4 * steps)) / (size * (0.25 + 0.75 / (2 * size - 1)))
    assert measured == pytest.approx((size + 1) / 2, rel=5 * sd)
    rules = parameterize(derive_for(mlp(2), calculus.LION), calculus.LION)
    assert all(DECAY_EQUILIBRIUM in r.assumes for r in rules.values() if r.weight_decay is not None)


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
    assert all("sampled-on-budget" in d.coupled[f"mu[{name}]"]
               and "budget exhausted after 0 work units" in d.coupled[f"mu[{name}]"] for name in trained)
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


def test_sphere_decay_is_an_lr_rescaling():
    gen = torch.Generator().manual_seed(1)
    W, u = torch.randn(64, generator=gen, dtype=torch.float64), torch.randn(64, generator=gen, dtype=torch.float64)
    eta, wd, r = 0.1, 0.3, 2.0

    def retract(v):
        return r * v / v.norm()

    assert torch.allclose(retract(W - eta * (u + wd * W)), retract(W - eta / (1 - eta * wd) * u))


@pytest.mark.slow
@pytest.mark.parametrize("direction,momentum", [("adam", 0.0), ("adam", 0.9), ("adam", 0.99),
                                                  ("muon", 0.0), ("muon", 0.95)])
def test_shipped_optimizer_momentum_inflates_weight_decay_equilibrium(direction, momentum):
    """The free-weight equilibrium includes correlations between shipped optimizer steps, not only their norms."""
    torch.manual_seed(1729)
    eta, wd, size = 0.01, 1.0, 64
    weight = torch.zeros(size, size, dtype=torch.float64, requires_grad=True)
    betas, kwargs = ((momentum, 0.99), {}) if direction == "adam" else ((0.9, 0.99), {"momentum": momentum})
    opt = EngineOptimizer([{"betas": betas, "params": [weight], "lr": eta, "eps": DEFAULT_EPS, "weight_decay": wd,
                            "direction": direction, "sphere": False, "out_ndim": 1}], **kwargs)
    transform = opt.param_groups[0]["transform"]
    betas = opt.param_groups[0]["betas"]
    a = 1 - eta * wd
    K = decay_correlation_factor(transform, betas, a, size, size)

    radii, steps = [], []
    burn = max(1000, round(10 / (1 - momentum)))
    for t in range(burn + 2000):
        old = weight.detach().clone()
        weight.grad = torch.randn_like(weight)
        opt.step()
        update = (a * old - weight.detach()) / eta
        if t >= burn:
            radii.append(float(weight.detach().square().sum()))
            steps.append(float(update.square().sum()))
    measured = sum(radii) / len(radii) / (eta ** 2 * (sum(steps) / len(steps)) / (1 - a ** 2))
    assert measured == pytest.approx(K, rel=0.03)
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


# Expected flags are (input matrix, hidden matrix, vector, zero-init head).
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
    (DEEPSEEK_V41, (False, False, True, False)),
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
    for name, plain in zip(("input", "hidden", "bias", "head"), expected):
        r = d.params[name]
        assert rules[name].plain_step is plain, name
        transform = opt.transform_for(r.param, r.geometry)
        assert (opt.manifold_for(r.param, r.geometry) is None
                and transform.plain_step) is plain, name


def test_rule_requires_plain_step_and_frozen_rules_have_no_step():
    from tensor_engine.parameterization import Rule, Status
    from tensor_engine.roles import parameter_roles

    g = mlp(2)
    with pytest.raises(TypeError, match="plain_step"):
        Rule("W_h1", "n", Mono(), Mono(), Mono(), None, role=parameter_roles(g)["W_h1"])
    g.freeze("W_h1")
    _, rules = _rules(Sphere(MUON), g)
    assert rules["W_h1"].lr is None and rules["W_h1"].status is Status.FROZEN
    assert rules["W_h1"].plain_step is False
