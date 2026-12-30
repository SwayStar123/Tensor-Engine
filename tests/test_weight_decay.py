"""Weight decay from the equilibrium-radius principle (claim `weight_decay_equilibrium`; its GPU transfer
validation is open).

Coupled decay settles at a radius set by the long-run update contribution; momentum correlations inflate it.
`parameterize(decay_radius=...)` reads the rule at the update scale ("update", the lr * wd invariant) or the init
scale ("init", the principle)."""
import dataclasses
import math
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import (ADAFACTOR, ADAM, ADEMAMIX, MARS, MUON, SGD, Mono, MultiplierFree, Sphere,
                           UnitInit, derive_for, parameterize)
from tensor_engine import calculus
from tensor_engine import Envelope, solve
from tensor_engine.exponents import ONE, mono_max, mono_min
from tensor_engine.geometry import HYPERP, NGPT, SYNTHESIS, MOONLIGHT, DEEPSEEK_V41
from tensor_engine.param_geometry import is_vector
from tensor_engine.claims import WEIGHT_DECAY_EQUILIBRIUM
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.primitives.route import moe_block
from tensor_engine.relative import Relative
from tests.cached import cache
from tests.patching import patch_claim

pytestmark = pytest.mark.usefixtures("one_thread")


F = Fraction
n = Mono.of(width=1)


def _rules(opt, graph=None, **kw):
    d = derive_for(graph or mlp(2), opt)
    return d, parameterize(d, opt, **kw)


@cache
def _transformer(opt):
    """The default decay reading and its derivation, shared across radius and gauge comparisons."""
    return _rules(opt, deep_transformer(modern=True))


@cache
def _mlp(opt):
    graph = mlp(2)
    assert not any(op.kind == "norm" for op in graph.ops)
    return _rules(opt, graph)


@pytest.mark.parametrize("opt", [ADAM, SGD, MUON], ids=lambda o: o.name)
def test_update_reading_is_the_lr_wd_invariant(opt):
    """The default reading (radius = the updates' scale) gives back wd = -lr for every parameter."""
    _, rules = _transformer(opt)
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
    sphere = Sphere(MUON, edge=ADAM)
    for opt in (ADAM, SGD, MUON, sphere):
        _, rules = _transformer(opt)
        decayed = [r for r in rules.values() if r.weight_decay is not None]
        assert decayed
        for r in rules.values():
            coherence = (DECAY_EQUILIBRIUM in r.assumes) + _tangent(r)
            assert coherence == (r.weight_decay is not None) == (DECAY_STEP_STATIONARITY in r.assumes)
        _, plain = _mlp(opt)
        assert all(DECAY_EQUILIBRIUM in r.assumes for r in plain.values() if r.weight_decay is not None)
    _, sphere_rules = _transformer(sphere)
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
        contract_key = "alternating_momentum@1"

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
    d, _ = _transformer(opt)
    rules = parameterize(d, opt, decay_radius="init")
    for name, r in rules.items():
        p = d.params[name]
        if r.lr is None or r.weight_decay is None:
            continue
        radius = p.sigma if p.sigma is not None else p.mu
        assert r.weight_decay == (p.mu - radius).min(ONE) * 2 - r.lr, name


@pytest.mark.parametrize("opt", [SGD, MUON], ids=lambda o: o.name)
def test_init_reading_never_holds_a_radius_below_the_step(opt):
    """No decay holds a radius below its step (claim `weight_decay_equilibrium` (a): r*^2 >= eta^2 U^2), so lr wd
    never grows where a group steps above its init (a MoE's under SGD and Muon), which the init radius would make
    grow."""
    d, rules = _rules(opt, moe_block(), decay_radius="init")
    grown = [name for name, p in d.params.items() if p.sigma is not None and p.mu is not None
             and not (p.mu - p.sigma).le(ONE)]
    assert grown, "no group steps above its init: the case is vacuous"
    for name, r in rules.items():
        if r.lr is not None and r.weight_decay is not None:
            assert (r.lr + r.weight_decay).le(ONE), name


def test_hidden_matrix_decays_weaker_under_the_init_reading():
    """muP MLP: the hidden matrix (sigma n^-1/2, mu n^-1) gets wd ~ n^0 under Adam (lr n^-1) instead of n^1, and
    n^-1 instead of n^0 under SGD; the readout (sigma = mu = n^-1) and the zero-init biases do not change."""
    for opt, before, after in ((ADAM, n, Mono()), (SGD, Mono(), -n)):
        d, update = _mlp(opt)
        init = parameterize(d, opt, decay_radius="init")
        assert (update["W_h1"].weight_decay, init["W_h1"].weight_decay) == (before, after)
        for name in ("W_out", "b_in", "b_h1", "b_out", "W_in"):
            assert update[name].weight_decay == init[name].weight_decay, name


def test_init_reading_is_gauge_invariant():
    """lr * wd (the per-step decay) does not depend on how sigma is split between multiplier and init."""
    d, _ = _transformer(ADAM)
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
    wd = lr - 2 sigma where the step is at most the init (W_q) and -lr where it outgrows it (the unembedding, sigma =
    n^-1: no decay holds a radius below the step), and the update reading -lr, exactly on every ray."""
    d = derive_for(deep_transformer(modern=True, positions=Mono.of(positions=1)), ADAM)
    init = parameterize(d, ADAM, decay_radius="init")
    update = parameterize(d, ADAM)
    pos = Mono.of(positions=F(1, 2))
    assert init["W_q"].weight_decay == mono_min([n * F(1, 2), pos])
    assert init["unembed"].weight_decay == -init["unembed"].lr                   # sigma = n^-1, below the step
    for name in ("W_q", "W_down", "unembed"):
        assert isinstance(init[name].lr, Envelope) and f"mu[{name}]" in d.coupled
        assert update[name].weight_decay == -init[name].lr == mono_max([-t for t in init[name].lr.terms])
        assert init[name].weight_decay == (init[name].lr - d.params[name].sigma).min(ONE) * 2 - init[name].lr, name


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
    patched = dataclasses.replace(WEIGHT_DECAY_EQUILIBRIUM, terms=((("ratio", F(1)), ("lr", F(-1))),))
    patch_claim(monkeypatch, calculus, "WEIGHT_DECAY_EQUILIBRIUM", patched)
    _, rules = _rules(ADAM, decay_radius="init")
    assert rules["W_h1"].weight_decay == n * F(1, 2)          # (mu - sigma) - lr = -1/2 + 1


# ------------------------------------------------------------------ the claim's identities, numerically

def _decay_for(eta, U, r0):
    x = (eta * U / r0) ** 2
    return (1 - math.sqrt(1 - x)) / eta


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


