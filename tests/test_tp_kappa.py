"""`tp.kappa`: the first-step quadratic model in the width limit against the executed one at growing width
(`GraphModel` + `EngineOptimizer`), against the step constants' first-order gain, under a Jacobian-only rescale, and
its refusals; `architecture_part` on identical models."""
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.assumptions import (KAPPA_LIMIT_READOUT, KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_NORMAL,
                                      KAPPA_STEP_EXPANSION, KERNEL_FIRST_ORDER_ERROR, DataLaw)
from tensor_engine.errors import LimitRefusal, UnsupportedMeasurementError
from tensor_engine.graph import Dim, Reduction
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives import of
from tensor_engine.primitives.norm import Orders, _degenerate, _reach, _row_verdict
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
from tensor_engine.tp import kappa, kernel, limits
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.tp.nested import Leading
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.select import UNTRACKED
from tensor_engine.tp.series import Series, Term
from tensor_engine.validate import _ratios_of, expected_loss, mean_loss

from .tp_checks import data
from .tp_models import mlp_zero_readout

BATCH, SEQ = 8, 4
PROBE = {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(8)}
Z = 3.0         # every band: z standard errors (two-sided 0.27% under the null)
REPLICAS = 64   # the held-out a's scatter needs them for a bound below kappa
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def mlp() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "tanh", name="h1")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def _model(graph, optimizer, base, width=1.0, rules=None, ratios=None) -> GraphModel:
    derivation = derive_for(graph, optimizer)
    return GraphModel(graph, derivation, rules or parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": width, **(ratios or {})}), {}))


def finite_kappa(graph, optimizer, base, width: float, group: str, seeds, rules=None) -> tuple[float, float]:
    """`tp.kappa.executed`'s kappa and standard error at width ratio ``width``."""
    found = executed(_model(graph, optimizer, base, width, rules), optimizer, group, **PROBE, seeds=seeds)
    return found.kappa, found.se


def limit(graph, optimizer, base, group: str, replicas: int, rules=None, ratios=None) -> FirstStep:
    (found,) = first_steps(_model(graph, optimizer, base, rules=rules, ratios=ratios), optimizer, **PROBE,
                           replicas=replicas, groups={group}).values()
    assert isinstance(found, FirstStep), found
    return found


def _zero_branch(factor: float | None) -> Graph:
    """A hidden layer h plus a zero-initialised hidden map Z h, Z's output times a fixed ``factor``, read by W."""
    g = Graph()
    x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    z = g.linear(h, n, "Z", zero_init=True)
    g.loss(g.linear(g.add(h, z if factor is None else g.scale(z, Mono.of(), base_factor=factor), "hz"), g.dim("out"),
                    "W"))
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_jacobian_only_rescale_scales_kappa_by_its_power(optimizer):
    """A fixed factor s on a tensor zero at init changes no value at init and scales Z's Jacobian by s: Z's step moves
    the logits s^(1+d) times as far per unit constant (d its update's gradient degree), so kappa_Z scales by s^(1+d)
    and every other group's by 1. Paired on shared draws (`tp.kappa.ratio`), the models differ only by s: each ratio
    is its power to rounding, inside its interval to rounding (no Monte Carlo spread: the interval is the value)."""
    base, s = {"in": 8, "hidden": 16, "out": 8}, 2.0
    target = _zero_branch(s)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    part = architecture_part(_model(_zero_branch(None), optimizer, base), _model(target, optimizer, base), optimizer,
                             **PROBE, replicas=REPLICAS)
    for name, scale in (("Z", s), ("W", 1.0), ("W_in", 1.0)):
        (match,) = part.groups[name].matches
        expected = scale ** -(1 + d)
        assert math.isclose(match.ratio, expected, rel_tol=1e-9), name
        low, high = match.ratio_bounds
        assert low - 1e-12 * expected <= expected <= high + 1e-12 * expected, name


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on shared replicas (`LimitModel.stream`): every ratio is exactly 1, with no Monte Carlo
    spread and no step term (to rounding)."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, **PROBE,
                             replicas=REPLICAS)
    for name, group in part.groups.items():
        (match,) = group.matches
        assert match.ratio == pytest.approx(1, abs=1e-12) and match.ratio_se == pytest.approx(0, abs=1e-12), name
        assert match.ratio_bounds == pytest.approx((1, 1), abs=1e-12), name


def _estimate(replicas: torch.Tensor) -> FirstStep:
    """A `FirstStep` carrying only ``replicas`` (columns a, b at h, h/2, at V/2, V, 2V) and no controls."""
    n = len(replicas)
    return FirstStep(kappa=1.0, se=0.0, a=1.0, a_se=0.0, a_error=0.0, b=1.0, b_se=0.0, b_error=0.0, correction=0.0,
                     step_error=0.0, error=2.0, stated=(), reach=0.0, seeds=tuple(range(n)), virtual=16,
                     replicas=replicas, controls=torch.zeros(n, 3, dtype=torch.float64))


def test_a_ratio_pairs_kappas_unbounded_by_their_own_bounds():
    """Each side's b at V/2, V, 2V is 5/2, 3/2, 1 times a common value (a 1/V particle bias, b = b_inf (1 + 32 / V) at
    V = 16) on draws shared across the sides (a common factor per replica, sd 0.3) plus each side's own noise (sd 0.02):
    the paired ratio of a target scaled by 2 is 1/2, its interval under 0.15 wide. A target without the particle bias
    leaves R its own 1/V series (5/4, 3/4, 1/2), which the width extrapolation takes to its limit 1/4. Negative
    control: a target whose kappa the Monte Carlo alone does not bound away from 0 (a's mean 0.6 against its sd 1):
    undetermined."""
    gen = torch.Generator().manual_seed(0)
    shared = 1 + 0.3 * torch.randn(32, 1, generator=gen, dtype=torch.float64)

    def side(scale_b: float, widths=(2.5, 1.5, 1.0), noise_a: float = 0.02, mean_a: float = 1.0) -> torch.Tensor:
        blocks = []
        for factor in widths:
            a = mean_a + noise_a * torch.randn(32, 2, generator=gen, dtype=torch.float64)
            b = shared * scale_b * factor * (1 + 0.02 * torch.randn(32, 2, generator=gen, dtype=torch.float64))
            blocks.append(torch.stack((a[:, 0], b[:, 0], a[:, 1], b[:, 1]), 1) * shared)
        return torch.cat(blocks, 1)
    source = kappa.Unbounded("own bound", _estimate(side(1.0)))
    paired = kappa.ratio(source, kappa.Unbounded("own bound", _estimate(side(2.0))))
    assert paired.value == pytest.approx(0.5, abs=0.02), paired
    assert paired.bounds[0] <= 0.5 <= paired.bounds[1] and paired.bounds[1] - paired.bounds[0] < 0.15, paired
    unbiased = kappa.ratio(source, _estimate(side(2.0, widths=(1.0, 1.0, 1.0))))
    assert abs(unbiased.value - 0.25) <= Z * unbiased.se and unbiased.bounds[0] <= 0.25 <= unbiased.bounds[1], unbiased
    vanishing = _estimate(side(2.0, noise_a=1.0, mean_a=0.6))
    assert "not bounded away from 0" in kappa.ratio(source, vanishing).reason


def test_a_keyed_stream_draws_a_shared_parameter_alike_whatever_precedes_it():
    """Common random numbers: a parameter's init is drawn from its own stream at the run's seed, so a model with an
    extra parameter traced before it draws it identically; another seed does not."""
    def graph(extra: bool) -> Graph:
        g = Graph()
        x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
        h = g.act(g.linear(x, n, "W_in"), "tanh")
        if extra:
            h = g.add(h, g.linear(x, n, "E"), "plus")
        g.loss(g.linear(h, g.dim("out"), "W_out"))
        return g

    def draws(extra: bool, seed: int) -> dict:
        m = _model(graph(extra), ADAM, MLP_BASE)
        limit = LimitModel(m.graph, m.derivation, m.rules, ADAM, MLP_BASE, seed=seed)
        return {k: v.coef(v.lead) for k, v in limit.param_init.items() if k.startswith(("W_in", "W_out"))}
    plain, extra, other = draws(False, 0), draws(True, 0), draws(False, 1)
    assert plain.keys() == extra.keys() and plain
    assert all(torch.equal(plain[k], extra[k]) for k in plain)
    assert not any(torch.equal(plain[k], other[k]) for k in plain)


@pytest.mark.parametrize("law", [DataLaw(), DataLaw(targets=(1 / 8,) * 8)], ids=["undeclared", "explicit"])
def test_uniform_targets_make_every_groups_first_order_gain_a_structural_zero(law, monkeypatch):
    """Under uniform targets the limit readout's held-out residual has mean 1/K - pi = 0: a reduced class space's gain
    (`kappa._Classes.gain`, integrated or sampled) is 0 for any logit change, so every group reports E[a] = 0 as a
    structural zero (`kappa._ZERO_GAIN`) without a run; the executed network with a zero readout (class-constant init
    logits) refuses for its vanishing population gradient."""
    gen = torch.Generator().manual_seed(0)
    uniform = torch.full((8,), 1 / 8, dtype=torch.float64)
    targets = torch.randint(0, 8, (BATCH, SEQ), generator=gen)
    for integrated in (True, False):
        classes = kappa._classes(uniform, targets, BATCH * SEQ, integrated, gen)
        f = torch.randn(BATCH * SEQ, len(classes.scales), generator=gen, dtype=torch.float64)
        assert classes.gain(f, torch.randn(BATCH * SEQ, generator=gen, dtype=torch.float64)).item() == 0, integrated
    monkeypatch.setattr(kappa, "_run", lambda *args: pytest.fail("a structural zero needs no run"))
    probe = {**PROBE, "data": law}
    found = first_steps(_model(mlp(), SGD, MLP_BASE), SGD, **probe, replicas=2)
    assert set(found) == {"W_in", "W_h", "W_out"}
    assert all(type(f) is Undetermined and f.reason == kappa._ZERO_GAIN for f in found.values()), found
    with pytest.raises(UnsupportedMeasurementError, match="init logits are class-constant"):
        executed(_model(mlp_zero_readout(), SGD, MLP_BASE), SGD, "W_out", **probe, seeds=range(2))


def test_an_input_dependent_init_prediction_is_outside_the_structural_zero():
    """A frozen, nonzero-init linear path into the loss gives the init logits an input-dependent Theta(1) term: the
    limit readout's vanishing init logits, on which the uniform targets' zero rests, do not hold, so the limit refuses
    the loss input rather than report that zero; the executed network's population gradient p(x) - uniform does not
    vanish, so its E[a] is positive."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "tanh")
    g.loss(g.add(g.linear(h, out, "Z", zero_init=True), g.linear(x, out, "F"), "sum"))
    g.freeze("F")
    model = _model(g, SGD, MLP_BASE)
    probe = {**PROBE, "data": DataLaw()}
    found = first_steps(model, SGD, **probe, replicas=2)
    assert set(found) == {"W_in", "Z"}
    for group in found.values():
        assert group.reason.startswith("the loss input sum is not a plain linear readout's output"), group
    run = executed(model, SGD, "Z", **probe, seeds=range(16))
    assert run.a > Z * run.a_se, run


def test_the_first_order_gain_matches_the_executed_one_across_groups():
    """E[a] is the held-out first-order loss decrease of the step: the groups' E[a] ratios match the executed first
    step's (`tp.kappa.executed`'s a, 400 seeds at width ratio 64; its shift to ratio 256 is below its se) within Z
    standard errors of the two combined. (The step constants' gain, a Gaussian model of the training batch's gain, puts
    W_in / W_out 5% below both.)"""
    found = first_steps(_model(mlp(), SGD, MLP_BASE), SGD, **PROBE, replicas=REPLICAS)
    model = _model(mlp(), SGD, MLP_BASE, width=64.0)
    run = {name: executed(model, SGD, name, **PROBE, seeds=range(400)) for name in found}

    def ratio(x, y) -> tuple[float, float]:
        return x.a / y.a, x.a / y.a * math.hypot(x.a_se / x.a, y.a_se / y.a)
    for name in ("W_in", "W_h"):
        (limit, limit_se), (finite, finite_se) = ratio(found[name], found["W_out"]), ratio(run[name], run["W_out"])
        assert abs(limit - finite) <= Z * math.hypot(limit_se, finite_se), (name, limit, finite)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_the_limit_kappa_bounds_the_executed_one_at_width_16(optimizer):
    """Positive control: the executed first step (`tp.kappa.executed`, held-out loss) at width ratio 16 lies within the
    limit's error bound plus Z of its own standard errors."""
    graph = mlp()
    for group in ("W_h", "W_out"):
        found = limit(graph, optimizer, MLP_BASE, group, REPLICAS)
        kappa, se = finite_kappa(graph, optimizer, MLP_BASE, 16.0, group, range(64))
        assert abs(kappa - found.kappa) - Z * se <= found.error, (group, kappa, se, found)


def test_an_sgd_group_reads_its_exact_row_kernels_and_matches_the_particle_path(monkeypatch):
    """SGD on the tanh MLP: every group's `FirstStep` comes from `tp.kernel.row_kernels` through `kappa.kernel_step`
    (stated `KERNEL_FIRST_ORDER_ERROR`, no particle-bias or step-expansion premise, no width correction or step term);
    the particle path on the same seeds (`row_kernels` refused) agrees within the two error bounds for E[a], E[b] and
    kappa, and is the wider of the two. The executed control is `test_the_limit_kappa_bounds_the_executed_one_at_width_16`
    (SGD now on this path)."""
    model = _model(mlp(), SGD, MLP_BASE)
    exact = first_steps(model, SGD, **PROBE, replicas=16, virtual=16)
    monkeypatch.setattr(kernel, "row_kernels",
                        lambda model, optimizer, groups, **kw: {h: Undetermined("refused here") for h in groups})
    particle = first_steps(model, SGD, **PROBE, replicas=16, virtual=16)
    for h in ("W_in", "W_h", "W_out"):
        e, p = (x.estimate if isinstance(x, kappa.Unbounded) else x for x in (exact[h], particle[h]))
        assert KERNEL_FIRST_ORDER_ERROR in e.stated and KAPPA_PARTICLE_BIAS not in e.stated, (h, e.stated)
        assert KAPPA_STEP_EXPANSION not in e.stated and e.correction == 0 and e.step_error == 0, (h, e)
        assert KAPPA_PARTICLE_BIAS in p.stated, (h, p.stated)
        for value, error in (("a", "a_error"), ("b", "b_error"), ("kappa", "error")):
            gap = abs(getattr(e, value) - getattr(p, value))
            assert gap <= getattr(e, error) + getattr(p, error), (h, value, getattr(e, value), getattr(p, value))
        assert e.error < p.error, (h, e.error, p.error)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_layer_norm_after_a_nonzero_mean_activation_matches_the_executed_first_step(optimizer):
    """sigmoid -> LayerNorm (eps 0.3) -> readout, whose closed-form first step over-states the readout's 2.7x (Adam) /
    7x (SGD): the limit's E[a] and kappa lie within their bounds of the executed ones at width ratio 16."""
    g = Graph()
    s = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "sigmoid", name="sg")
    g.loss(g.linear(g.norm(s, "ln", gain=False, kind="layer", eps=0.3), g.dim("out"), "W"))
    found = limit(g, optimizer, MLP_BASE, "W", REPLICAS)
    model = _model(g, optimizer, MLP_BASE, 16.0)
    run = executed(model, optimizer, "W", **PROBE, seeds=range(64))
    assert abs(run.a - found.a) <= Z * math.hypot(run.a_se, found.a_se), (run, found)
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


def test_a_planted_lr_factor_scales_kappa_and_fails_the_conformance():
    """A constant factor 4 on W_h's lr rule (carried by an axis the graph does not scale) makes its step 4 times as
    long per unit constant: kappa x 4 (b ~ m^2, a ~ m); the executed model's kappa, under the true rules, is then far
    outside the planted limit's band."""
    graph = mlp()
    rules = parameterize(derive_for(graph, SGD), SGD)
    planted = {**rules, "W_h": replace(rules["W_h"], lr=rules["W_h"].lr + Mono.of(plant=1))}
    true = limit(graph, SGD, MLP_BASE, "W_h", REPLICAS)
    wrong = limit(graph, SGD, MLP_BASE, "W_h", REPLICAS, rules=planted, ratios={"plant": 4.0})
    ratio = wrong.kappa / true.kappa
    assert abs(ratio - 4) <= Z * ratio * math.hypot(wrong.se / wrong.kappa, true.se / true.kappa)
    kappa, se = finite_kappa(graph, SGD, MLP_BASE, 16.0, "W_h", range(64))
    assert abs(kappa - wrong.kappa) > Z * math.hypot(se, wrong.se)


def test_a_step_that_does_not_move_the_logits_at_leading_order_is_refused():
    """muP's zero-init readout: the hidden layers get no gradient at the first step, so their steps leave the logits."""
    found = first_steps(_model(mlp_zero_readout(), SGD, MLP_BASE), SGD, **PROBE, replicas=2, groups={"W_in", "W_h1"})
    assert found == dict.fromkeys(("W_in", "W_h1"), Undetermined(
        "its first step does not move the logits at leading order (a -> 0 in the limit)"))


def test_a_normaliser_of_a_vanishing_input_is_refused():
    """An RMS norm after a zero-initialised map: its input is exactly zero at init, so the loss along the map's step
    is eps-dominated (b ~ 1 / eps), not quadratic at any step the logits resolve."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh")
    g.loss(g.linear(g.norm(g.linear(h, n, "Z", zero_init=True), "nz"), d_out, "W_out"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, groups={"Z"})
    assert refused(found["Z"]) == ("nz@0: its mean square is zero at init (its input is exactly zero): along a step its "
                                   "singularity in c sits at the eps scale, below what the logits resolve, and the step "
                                   "moves it")


def _constant_layer_norm(control: float | None, level: float = 1.0) -> Graph:
    """LayerNorm (eps 1e-12) of e + Z h, e one value ``level`` S x copied into every hidden entry and Z
    zero-initialised: its input is nonzero at init, its centred mean square zero; ``control`` adds that multiple of h,
    making the statistic control^2 Theta(1)."""
    g = Graph()
    x, n, one = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("one")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    e = g.reshape(g.expand(g.linear(x, one, "S"), (n, one), "copies", new=(0,)), (n,), "e")
    e = e if level == 1 else g.scale(e, Mono.of(), base_factor=level)
    inner = g.add(e, g.linear(h, n, "Z", zero_init=True), "ez")
    if control is not None:
        inner = g.add(inner, h if control == 1 else g.scale(h, Mono.of(), base_factor=control), "ezh")
    g.loss(g.linear(g.norm(inner, "ln", gain=False, kind="layer", eps=1e-12), g.dim("out"), "W"))
    return g


CONSTANT_BASE = {**MLP_BASE, "one": 1}
CONSTANT_PROBE = {**PROBE, "batch": 32}


def test_a_layer_norm_of_a_constant_refuses_a_step_moving_it():
    """The exploit: the statistic, not the raw input, is zero at init, so the loss along Z's step is smooth only below
    c ~ sqrt(eps / m): refused as a cancellation."""
    found = first_steps(_model(_constant_layer_norm(None), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=REPLICAS, groups={"Z"})
    assert refused(found["Z"]).startswith("ln@0: its centred mean "
                                        "square is zero at init (a cancellation"), found["Z"]


def test_a_layer_norm_of_a_large_constant_refuses_a_step_moving_its_statistic():
    """The constant at 1e6: Z's step at c = 1 moves the centred input by ~10, ~1e-5 of its ~1e6 entries (above
    rounding's 1e-12), taking the centred mean square off 0: movement is read in the statistic, so refused."""
    found = first_steps(_model(_constant_layer_norm(None, 1e6), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=2, groups={"Z"})
    assert refused(found["Z"]).startswith("ln@0: its centred mean "
                                        "square is zero at init (a cancellation"), found["Z"]
    assert found["Z"].reason.endswith("below what the logits resolve, and the step moves it"), found["Z"]


def test_a_step_shifting_a_large_near_constant_equally_is_not_refused_for_moving_it():
    """LayerNorm of 1e6 S x copied over the hidden entries (a cancellation), S also read by R: S's Adam eps is
    n^(1/2) (the copy sum read as coherent), so its step leaves r^0 unmoved; S has no growing dim, so its Adam step on
    particle-averaged gradient entries is refused before any forward (`_averaged`), not for moving the statistic; the
    shift's rounding is tested at `_reach` (`test_a_uniform_shift_of_a_large_row_is_rounding_not_movement`)."""
    g = Graph()
    x, n, one, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("one"), g.dim("out")
    s = g.linear(x, one, "S")
    e = g.scale(g.reshape(g.expand(s, (n, one), "copies", new=(0,)), (n,), "e"), Mono.of(), base_factor=1e6)
    g.loss(g.add(g.linear(g.norm(e, "ln", gain=False, kind="layer", eps=1e-12), out, "W"),
                 g.linear(s, out, "R"), "logits"))
    found = first_steps(_model(g, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=2, groups={"S"})["S"]
    assert isinstance(found, Undetermined) and found.reason.startswith("a step not linear in the gradient on a "
                                                                       "parameter of no growing dim"), found


def test_a_layer_norm_of_a_constant_plus_a_live_input_matches_the_executed_first_step():
    """The exploit's control: with h added the statistic is Theta(1), and the executed kappa at width ratio 16 lies
    within the limit's bound plus Z of its own standard errors."""
    graph = _constant_layer_norm(1)
    (found,) = first_steps(_model(graph, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=REPLICAS,
                           groups={"Z"}).values()
    assert isinstance(found, FirstStep), found
    run = executed(_model(graph, ADAM, CONSTANT_BASE, 16.0), ADAM, "Z", **CONSTANT_PROBE, seeds=range(64))
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


def test_a_stencil_inside_the_smooth_region_widens_the_step_error_by_its_remainder(monkeypatch):
    """The control with h scaled by 1e-3: Z's stencil reaches rho ~ 0.5 of the way to the normaliser's singularity, so
    it is admissible, and the step term in each of E[a]'s and E[b]'s bounds (`kappa._bounded`, in that order) is its
    own removed h^2 term (|(m_(h/2) - m_h) / 3| of the width-extrapolated means m = m_(V/2) / 3 - 2 m_V + 8 m_(2V) / 3,
    plus its t-quantile se, from the adjusted replicas) times 4 q / (3 - 4 q), q = rho^2 / (1 - rho^2): the
    extrapolation's remainder alone."""
    seen = []

    def spy(term, reach):
        seen.append((term, reach, step_bound(term, reach)))
        return seen[-1][2]
    step_bound = kappa._step_bound
    monkeypatch.setattr(kappa, "_step_bound", spy)
    found = first_steps(_model(_constant_layer_norm(1e-3), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=8,
                        groups={"Z"})["Z"]
    assert isinstance(found, FirstStep), found
    y, z = kappa._adjusted(found.replicas, found.controls), kappa._quantile(8)
    assert len(seen) == 2, seen
    for column, (term, reach, bound), error in zip((0, 1), seen, (found.a_error, found.b_error)):
        def extrapolated(m, j):
            return m[j] / 3 - 2 * m[4 + j] + 8 * m[8 + j] / 3
        step, psi, _ = kappa._delta(lambda m: (extrapolated(m, column + 2) - extrapolated(m, column)) / 3, y)
        assert term == pytest.approx(abs(step) + z * kappa._se(psi), rel=1e-12), column
        q = reach ** 2 / (1 - reach ** 2)
        assert reach == found.reach and 0.3 < reach < math.sqrt(3 / 7), found
        assert math.isclose(bound, 4 * q * term / (3 - 4 * q)) and bound > 0
        assert error >= bound, column


@pytest.mark.parametrize("reach", [0.66, 0.9, 1.0, 1.5])
def test_a_reach_at_or_past_rho_squared_three_sevenths_refuses_the_step_bound(reach):
    """rho^2 >= 3/7 refuses, including rho >= 1 (where q = rho^2 / (1 - rho^2) is negative or undefined)."""
    with pytest.raises(LimitRefusal, match="at rho\\^2 >= 3/7"):
        kappa._step_bound(1.0, reach)


def test_a_stencil_whose_h2_term_no_longer_bounds_its_remainder_is_refused():
    """The control with h scaled by 5e-4: rho ~ 0.75 is inside the smooth region but past rho^2 = 3/7 (rho near the
    threshold moves with the particles, so the scale keeps it clear)."""
    found = first_steps(_model(_constant_layer_norm(5e-4), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=8,
                        groups={"Z"})["Z"]
    assert isinstance(found, Undetermined), found
    assert "at rho^2 >= 3/7 the removed h^2 term no longer bounds the step's remainder" in found.reason, found


def refused(found) -> str:
    """The refusals a group's stepped logits read (`kappa.REFUSES`), or "" where it is not refused for them."""
    return found.reason.partition(kappa.REFUSES)[2] if isinstance(found, Undetermined) else ""


def _not_crossing(found) -> bool:
    """Determined, or refused only by the estimate (too few replicas here, or a sign-like step on particle averages),
    not for a crossed backward."""
    return isinstance(found, FirstStep) or found.reason.startswith(("kappa ", "no quadratic optimum",
                                                                     "a step not linear in the gradient"))


def _delta_readout(eps: float = 1e-12) -> Graph:
    """Token embedding -> per-head delta rule (l2-normalised q, k) -> RMS norm over dv (``eps``) -> readout."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W_in")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,),
               eps=eps)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g


DELTA_BASE = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}


def test_a_group_whose_gradient_crosses_a_delta_rules_output_norm_through_q_or_k_is_refused_and_v_is_not():
    """The delta rule's output vanishes with order min(t + 1, d_k, d_v) at position t (`DeltaRule.degenerate_rows`):
    over SEQ = 4 positions every one is degenerate (order <= 4). Its per-head RMS norm's backward along q or k moves
    those rows across their zero set, which no row theory derives beyond position 0: W_q, W_k and W_in upstream of
    them are refused, naming the input; v moves them by O(|o| / sigma_min(V_t)), its tail of order d_v - 3 = 5 > 4:
    W_v is not refused for it, nor is the readout, whose gradient does not cross it. 16 particles per unit: at 8 the
    particle bound's smallest count (half of it) saturates W_q's, W_k's and W_v's Gaussian bases (`program.SATURATED`),
    refusals that would precede W_in's asserted one."""
    found = first_steps(_model(_delta_readout(), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=2, virtual=16)
    for name, through in (("W_in", "q"), ("W_q", "q"), ("W_k", "k")):
        why = refused(found[name])
        assert f"on@0: its input o (it vanishes with order 1), through {through}: no theory of these rows" in why, \
            (name, why)
    assert _not_crossing(found["W_v"]) and _not_crossing(found["W_out"]), (found["W_v"], found["W_out"])


def test_the_radial_value_path_matches_the_executed_step_and_the_refused_query_path_is_eps_dominated():
    """Positive control: W_v's limit kappa bounds the executed one at width ratios 1 and 4, which does not move with
    the norm's eps (1e-12, 1e-3). Negative control: W_q's executed kappa, refused in the limit, scatters over 10 times
    as widely at eps 1e-12 as at 1e-3 (its b reads the eps-scale rows: 1250 +- 1180 against 13 +- 52)."""
    found = limit(_delta_readout(), ADAM, DELTA_BASE, "W_v", 16)
    for width in (1.0, 4.0):
        runs = [executed(_model(_delta_readout(eps), ADAM, DELTA_BASE, width), ADAM, "W_v", **PROBE, seeds=range(64))
                for eps in (1e-12, 1e-3)]
        for run in runs:
            assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (width, run, found)
        assert abs(runs[0].kappa - runs[1].kappa) <= Z * math.hypot(runs[0].se, runs[1].se), (width, runs)
    tail, smooth = (executed(_model(_delta_readout(eps), ADAM, DELTA_BASE), ADAM, "W_q", **PROBE, seeds=range(64))
                    for eps in (1e-12, 1e-3))
    assert tail.se > 10 * smooth.se, (tail, smooth)


def test_under_a_step_linear_in_the_gradient_the_value_path_is_refused_too():
    """SGD on token rows that can coincide: its step moves a held-out row equal to a step row through its own
    gradient, so b reads the norm's tail twice and the threshold doubles to 8; v's tail of order d_v - 3 = 5 is at most
    it, so W_v's update is refused as well (`LimitModel.refuse_steps`)."""
    found = first_steps(_model(_delta_readout(), SGD, DELTA_BASE), SGD, **PROBE, replicas=2, virtual=16,
                        groups={"W_v"})
    why = refused(found["W_v"])
    assert ("on@0: its input o (it vanishes with order 1), through W_v: it moves the degenerate rows by O(|row|) over a "
            "factor vanishing with order 5, at most 8") in why, why


def test_a_single_sampled_row_below_eps_is_a_tail_draw_and_two_are_not():
    """Rows over 16 particles (axis 1) of an RMS statistic over 4 features: one particle below eps in its slice is a
    tail draw, not eps-dominated; two in a slice read a sub-population at eps (negative control), refused on those rows;
    without particles every row below eps is (marked on each of a row's 4 entries)."""
    op = _over_rows({"norm_kind": "rms"})
    a = torch.ones(2, 16, 4, dtype=torch.float64)
    a[0, 3] = 1e-5
    a[1, 5:7] = 1e-5
    found = _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None, (1,))
    assert found[1] and found[2][0].sum() == 0 and found[2][1].sum() == 2 * 4
    assert _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None)[2].sum() == 3 * 4


class _Eights(Orders):
    """`Orders` with every dim of 8 entries."""

    def numel(self, dims) -> int:
        return 8 ** len(dims)


@pytest.mark.parametrize("decay, erase, threshold, kept", [
    ("head", True, 4, {"v", "decay"}),
    ("channel", True, 4, {"v"}),
    ("head", False, 4, {"v", "decay", "beta"}),
    ("head", True, 8, set()),
], ids=["head-decay", "channel-decay", "no-erase", "threshold-at-dv"])
def test_the_delta_rules_slots_kept_beyond_position_0(decay, erase, threshold, kept):
    """Over four positions, v and a per-head decay scale o_t's coefficients (`DeltaRule.degenerate_rows`: radial, order
    d_v - 3 = 5), beta too without erasure; an erasing beta and a per-channel decay do not (open); none is kept once
    the threshold reaches 8 (`norm._row_verdict`)."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W_in")
    q, k, v = (g.linear(h, (heads, d), f"W_{n}") for n, d in (("q", dk), ("k", dk), ("v", dv)))
    rates = g.act(g.linear(h, (heads, dk) if decay == "channel" else (heads,), "W_a"), "sigmoid", name="a")
    b = g.act(g.linear(h, (heads,), "W_b"), "sigmoid", name="b")
    op = g.delta_rule(q, k, v, rates, b, "o", erase=erase).producer
    rows = of(op).degenerate_rows(op, _Eights(None), threshold, 4)
    assert {s for s, row in zip(op.attrs["slots"], rows) if not _row_verdict(row, threshold, False)} == kept, rows


def test_in_a_repeated_block_a_parameter_after_the_refused_norm_is_refused_too():
    """Two layers of one block: W_m sits after the delta rule's output norm in its layer, but feeds the next layer's
    copy of it through the stream, so its gradient crosses it; the readout after the blocks does not. 16 particles per
    unit, as `test_a_group_whose_gradient_crosses_a_delta_rules_output_norm_through_q_or_k_is_refused_and_v_is_not`."""
    g = Graph()
    heads, dk, dv, d = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,))
    h = g.residual(h, g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), d, "W_m"), "res",
                   scale=Mono.of(depth=-1))
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    base = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": 1.0}),
                                                                             {"stream": 2}))
    found = first_steps(model, ADAM, **PROBE, replicas=2, virtual=16, groups={"W_m", "W_out"})
    assert "the gradient through it reads E ||x||^-2" in refused(found["W_m"]), found["W_m"]
    assert _not_crossing(found["W_out"]), found["W_out"]


def test_a_step_leaving_a_normalisers_smooth_region_is_refused():
    """The control with h scaled by 1e-4: the statistic is 1e-8, above eps, but Z's stencil moves the input past
    sqrt((s + eps) / m), where its normalisation stops being analytic in c: no admissible step."""
    found = first_steps(_model(_constant_layer_norm(1e-4), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=2,
                        groups={"Z"})
    assert found["Z"].reason.startswith("no admissible step: at c = "), found["Z"]
    assert "the smooth region of ln@0 (reach " in found["Z"].reason, found["Z"]


@pytest.mark.parametrize("gap, crossed", [(1e-6, True), (1e-2, False)], ids=["crossed", "control"])
def test_a_kink_on_fixed_dims_the_step_crosses_is_refused_naming_the_op(gap, crossed):
    """abs(s - gap), s the mean of (Z h)^2 over the hidden features (one fixed-size entry per token, which the limit
    does not average), gates the readout's input: Z (zero-initialised) moves s from 0 by c^2 times a Theta(1) amount,
    so at gap 1e-6 its step crosses the kink on every replica (rho >> 1, about 125 at seed 0), the loss along it
    piecewise; at gap 1e-2 it stays inside. W_out's step leaves s at 0."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    z = g.linear(h, n, "Z", zero_init=True)
    s = g.feature_reduce(g.mul(z, z, "zz"), n, (), "s", "mean", (-1,), False)
    k = g.act(g.offset(s, "s0", value=-gap), "abs", name="k")
    gate = g.expand(g.offset(k, "k1", value=1.0), (n,), "gate", new=(0,))
    g.loss(g.linear(g.mul(g.add(h, z, "hz"), gate, "y"), out, "W_out"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"Z", "W_out"})
    if crossed:
        assert found["Z"].reason.startswith("no admissible step: at c = "), found["Z"]
        assert "the smooth region of k@0 (reach " in found["Z"].reason, found["Z"]
    else:
        assert _not_crossing(found["Z"]), found["Z"]
    assert _not_crossing(found["W_out"]), found["W_out"]


def test_a_width_coordinate_on_a_kink_at_init_is_refused_and_a_relu_hidden_layer_is_not():
    """hardswish(3 + Z h), Z zero-initialised, added to h before the readout: every width coordinate sits on the kink
    at 3 (an atom of their law, which averaging does not smooth: b ~ 1 / h), so Z's step is refused; a relu MLP's
    hidden kinks are averaged."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    y = g.act(g.offset(g.linear(h, n, "Z", zero_init=True), "z3", value=3.0), "hardswish", name="y")
    g.loss(g.linear(g.add(y, h, "yh"), out, "W"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"Z"})
    assert found["Z"].reason.startswith("no admissible step: at c = "), found["Z"]
    assert "the smooth region of y@0 (reach inf)" in found["Z"].reason, found["Z"]
    relu = Graph()
    d_in, n, d_out = relu.dim("in"), relu.dim("hidden", width=1), relu.dim("out")
    h = relu.act(relu.linear(relu.input("x", d_in), n, "W_in"), "relu", name="h0")
    relu.loss(relu.linear(relu.act(relu.linear(h, n, "W_h"), "relu", name="h1"), d_out, "W_out"))
    found = first_steps(_model(relu, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"W_in", "W_h"})
    assert all(_not_crossing(f) for f in found.values()), found


def test_a_top_k_selection_the_step_moves_is_refused_and_a_step_leaving_the_scores_is_not():
    """Top-2 of 4 sigmoid(A h) scores per token routing V x into the readout's input: A's step makes the selector's
    noise untracked (`select.UNTRACKED`: a stepped weight's sampled moments), so the selection along it is refused; V's
    step leaves the scores."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    experts, top = g.dim("experts", base_size=4), g.dim("topk", base_size=2)
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    scores = g.act(g.linear(h, experts, "A"), "sigmoid", name="s")
    routed = g.route(scores, g.linear(x, (experts, n), "V"), experts, top, "routed")
    g.loss(g.linear(g.add(h, routed, "y"), out, "W_out"))
    found = first_steps(_model(g, ADAM, {**MLP_BASE, "experts": 4, "topk": 2}), ADAM, **CONSTANT_PROBE, replicas=2,
                        groups={"A", "V"})
    assert refused(found["A"]).startswith(f"routed: {UNTRACKED} A__0 (updated)"), found["A"]
    assert _not_crossing(found["V"]), found["V"]


def _tanh_norm(kind: str, eps: float, factor: float = 1.0, clamp: bool = False) -> Graph:
    """A ``kind`` norm (eps ``eps``) over the hidden features of ``factor`` tanh(W_in x), read by W."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "tanh")
    h = h if factor == 1 else g.scale(h, Mono.of(), base_factor=factor)
    g.loss(g.linear(g.norm(h, "n", gain=False, kind=kind, eps=eps, clamp=clamp), g.dim("out"), "W"))
    return g


def test_an_rms_norm_whose_statistic_sits_below_eps_refuses_a_step_moving_it():
    """tanh's mean square (below 1) against eps 10: nonzero but eps-dominated at init, so W_in's step is refused."""
    found = first_steps(_model(_tanh_norm("rms", 10.0), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W_in"})
    assert refused(found["W_in"]).startswith("n@0: its mean square is "
                                           "eps-dominated at init (order r^0"), found["W_in"]
    assert found["W_in"].reason.endswith("the loss along a step is eps-dominated, and the step moves it"), found["W_in"]


@pytest.mark.parametrize("eps, clamp, what", [(1e-12, False, "sum of squares"), (1e-7, True, "norm")],
                         ids=["l2", "clamp"])
def test_an_l2_norm_eps_dominated_at_the_base_shape_refuses_even_a_group_not_moving_it(eps, clamp, what):
    """1e-10 tanh's sum of squares over the growing hidden features (~1e-19 at the base shape) against eps 1e-12 (a
    clamp's eps^2 1e-14): the limit drops eps (the sum grows like r), the base shape's output is set by it, so even
    the readout, whose step leaves the norm's input, is refused."""
    found = first_steps(_model(_tanh_norm("l2", eps, 1e-10, clamp), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W"})
    assert refused(found["W"]).startswith(f"n@0: its {what} is eps-dominated at init (order r^1, "
                                        "smallest value at the base shape "), found["W"]
    assert found["W"].reason.endswith("which the limit (where the statistic outgrows eps) does not describe"), found


def test_an_l2_norm_with_a_zero_row_no_step_moves_refuses_no_group_for_it():
    """An l2 norm over the growing hidden features of rope(h) - h, exactly zero at position 0 for every step: its
    statistic is zero there at init and its order is r^1, but it is not eps-dominated, so no group is refused for it:
    W leaves the norm's input, and W_in moves only the other rows."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    d = g.add(g.rope(h, "r", over=n), g.scale(h, Mono.of(), base_factor=-1.0), "d")
    g.loss(g.linear(g.add(g.norm(d, "n", gain=False, kind="l2"), h, "y"), out, "W"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2)
    assert set(found) == {"W_in", "W"}, found
    assert all(_not_crossing(f) for f in found.values()), found


def test_a_clamped_l2_norm_above_its_clamp_at_the_base_shape_is_not_refused_for_eps():
    """The clamp at eps 1e-12 (eps^2 1e-24, below the ~1e-19 sum): the limit's dropped eps is negligible already."""
    found = first_steps(_model(_tanh_norm("l2", 1e-12, 1e-10, True), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W"})
    assert _not_crossing(found["W"]), found["W"]


def _over_rows(attrs: dict) -> SimpleNamespace:
    """A stand-in norm op with ``attrs``, its statistic over the trailing dim."""
    return SimpleNamespace(attrs={**attrs, "over": Reduction((Dim("d", Mono.of()),))})


def test_a_uniform_shift_of_a_large_row_is_rounding_not_movement(monkeypatch):
    """A LayerNorm row of entries ~1e6 across binades, shifted equally by 0.3: the centred change is float64 rounding
    (~1e-11, within `MOVED_TOL` of the row's largest entry) and reaches 0; with no tolerance the rounding reads as
    movement; a non-uniform change of 1e-3 is movement."""
    x0 = Series.of(torch.tensor([[1e6 + 0.1, -1e6 + 0.7, 5e5 + 1.3, 2e6 - 0.37]], dtype=torch.float64))
    layer = _over_rows({"norm_kind": "layer"})
    shifted = Series.of(x0.coef(0) + 0.3)
    assert not _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).any()
    moved = Series.of(x0.coef(0) + torch.tensor([[1e-3, 0.0, -1e-3, 0.0]], dtype=torch.float64))
    assert _reach(layer, moved, x0, (1, 4), 1.0, 0, 1e-12).gt(0).all()
    monkeypatch.setattr(norm_module, "MOVED_TOL", 0.0)
    assert _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).gt(0).any()


def test_the_reach_is_the_distance_ratio_to_the_nearest_singularity():
    """Rows x0 of norms 5 and 2, a change of norm 0.5 on each, eps 1, per row: a clamp's rho = |dx| / (|x0| - eps),
    0.5 / 4 and 0.5 / 1; an l2 norm's sqrt(s(dx) / (s(x0) + eps)), sqrt(0.25 / 26) and sqrt(0.25 / 5); no change
    reaches 0."""
    x0 = Series.of(torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.float64))
    x = Series.of(x0.coef(0) + torch.tensor([[0.3, 0.4], [0.0, 0.5]], dtype=torch.float64))
    clamp, l2 = (_over_rows({"norm_kind": "l2", "clamp": c}) for c in (True, False))
    assert torch.allclose(_reach(clamp, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.125] * 2, [0.5] * 2], dtype=torch.float64))
    assert torch.allclose(_reach(l2, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.25 / 26] * 2, [0.25 / 5] * 2], dtype=torch.float64).sqrt())
    assert not _reach(clamp, x0, x0, (2, 2), 1.0, 0, 1.0).any()


def test_a_zero_row_does_not_hide_an_eps_dominated_one():
    """RMS rows over 4 entries at eps 1e-2: one exactly zero (a cancellation), one of mean square 1e-8
    (eps-dominated), one O(1): both degenerate rows are marked, the O(1) one is not."""
    x = Series.of(torch.tensor([[0.0] * 4, [1e-4] * 4, [1.0, -1.0, 2.0, 0.5]], dtype=torch.float64))
    why, dominated, rows = _degenerate(_over_rows({"norm_kind": "rms"}), x, (3, 4), 1.0, 0, 1e-2, None)
    assert "a cancellation" in why and "eps-dominated" in why and dominated, why
    assert rows.tolist() == [[True] * 4, [True] * 4, [False] * 4]


def _growing(*names: str) -> SimpleNamespace:
    """A stand-in `LimitModel` carrying `crossing_reach`: the dims named grow."""
    model = SimpleNamespace(layout=SimpleNamespace(grows=lambda d: d.name in names))
    model.crossing_reach = lambda *args, **kwargs: LimitModel.crossing_reach(model, *args, **kwargs)
    return model


def test_a_crossing_entry_is_averaged_only_where_its_deciding_order_varies_along_a_growing_dim():
    """Rows over a fixed axis, columns a growing dim: row 0's leading gap is constant along it, row 1's varies; a
    subleading term varies on both. Row 0 keeps its finite rho, row 1 is averaged to 0."""
    hidden = Graph().dim("hidden", width=1)
    lead0 = torch.tensor([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    sub = torch.tensor([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]], dtype=torch.float64)
    gap0 = Series({Fraction(0): Term(lead0, {}), Fraction(-1, 2): Term(sub, {})})
    gap = Series({Fraction(0): Term(lead0 - 0.5, {}), Fraction(-1, 2): Term(sub, {})})
    reach = _growing("hidden").crossing_reach(("row", hidden), (2, 3), gap0, gap)
    assert reach.tolist() == [[0.25, 0.25, 0.25], [0.0, 0.0, 0.0]]


def test_the_ratio_bias_is_the_ratio_of_means_second_order_bias():
    """Independent a, b ~ N(1, 0.2^2) over R = 8 replicas: E[b-bar / a-bar] - 1 ~ Var a / R = 0.005; the mean of
    `_delta`'s second-order bias of b / a over 20000 replica sets matches the mean of the realised b-bar / a-bar - 1
    within z standard errors plus the third-order term."""
    gen = torch.Generator().manual_seed(0)
    a, b = (1 + 0.2 * torch.randn(20000, 8, generator=gen, dtype=torch.float64) for _ in range(2))
    realised = b.mean(1) / a.mean(1) - 1
    estimated = torch.tensor([kappa._delta(lambda m: m[1] / m[0], torch.stack((x, y), 1))[2] for x, y in zip(a, b)])
    tolerance = Z * realised.std().item() / math.sqrt(len(realised)) + 3 * (0.04 / 8) ** 2
    assert abs(realised.mean().item() - estimated.mean().item()) <= tolerance
    assert abs(estimated.mean().item() - 0.005) <= 0.001


def _sixth_power(v: int, draw) -> torch.Tensor:
    """Q_V = xbar^6, xbar the mean of V particles N(1/2, 1) (``draw(v)``: replicas x V): E Q_V = mu^6 + 15 mu^4 / V +
    45 mu^2 / V^2 + 15 / V^3 exactly, a known polynomial law in 1/V with c1, c2, c3 all nonzero."""
    return (0.5 + draw(v).mean(1)) ** 6


def _sixth_moment(v: float) -> float:
    return 0.5 ** 6 + 15 * 0.5 ** 4 / v + 45 * 0.5 ** 2 / v ** 2 + 15 / v ** 3


def test_nested_richardson_leaves_the_cube_of_the_width_series():
    """`kappa._nested` on the exact law above: c1 / V and c2 / V^2 cancel, leaving c3 (1/3 (2/V)^3 - 2 / V^3 + 8/3
    (1/2V)^3) = 15 / V^3 exactly, so doubling V cuts the bias 8-fold; Q_2V alone (its 15 mu^4 / 2V) and the two-width
    Richardson 2 Q_2V - Q_V (a V^-2 term left) are over twice as biased at every V."""
    for v in (16, 32, 64):
        m = torch.tensor([_sixth_moment(v // 2), _sixth_moment(v), _sixth_moment(2 * v)], dtype=torch.float64)
        bias = kappa._nested(lambda m, i: m[i])(m) - 0.5 ** 6
        assert bias == pytest.approx(15 / v ** 3, rel=1e-9), v
        assert abs(m[2] - 0.5 ** 6) > 2 * bias and abs(2 * m[2] - m[1] - 0.5 ** 6) > 2 * bias, v


def test_nested_widths_share_one_draw_and_cut_the_extrapolations_variance():
    """Q at V/2, V, 2V from the leading particles of one 2V draw (`nested.Leading`, as `LimitModel(nest=2V)` draws):
    each width's particles are exact draws at that width (their mean of Q_V matches E Q_V), the extrapolated mean is
    within z standard errors of its exact value mu^6 + 15 / V^3, and its replica variance is below half the wrong
    variant's, independent draws per width (the same estimator, its variance the weights' sum of squares)."""
    v, replicas = 16, 40000
    gen = torch.Generator().manual_seed(0)
    nest = torch.randn(replicas, 2 * v, generator=gen, dtype=torch.float64)
    nested = [_sixth_power(n, lambda n: nest[:, _leading(n, 2 * v)]) for n in (v // 2, v, 2 * v)]
    independent = [_sixth_power(n, lambda n: torch.randn(replicas, n, generator=gen, dtype=torch.float64))
                   for n in (v // 2, v, 2 * v)]
    for q, n in zip(nested, (v // 2, v, 2 * v)):
        assert abs(q.mean().item() - _sixth_moment(n)) <= Z * q.std().item() / math.sqrt(replicas), n
    extrapolate = kappa._nested(lambda m, i: m[i])
    r3, wrong = (extrapolate(torch.stack(qs)) for qs in (nested, independent))
    assert abs(r3.mean().item() - 0.5 ** 6 - 15 / v ** 3) <= Z * r3.std().item() / math.sqrt(replicas)
    assert r3.var().item() < wrong.var().item() / 2, (r3.var().item(), wrong.var().item())


def _leading(n: int, drawn: int) -> torch.Tensor:
    """The leading ``n`` of ``drawn`` particles of one growing dim, as `nested.Leading` indexes them."""
    index = Leading.of([n], [drawn]).index
    return torch.arange(n) if index is None else index


def test_a_width_extrapolation_below_eight_particles_is_refused():
    """V/2 >= 8 (P122: the remainder bound fails at V/2 <= 4): virtual 14 is refused before any run, 16 is accepted."""
    model = _model(mlp(), SGD, MLP_BASE)
    with pytest.raises(ValueError, match="V/2 >= 8"):
        first_steps(model, SGD, **PROBE, replicas=2, virtual=14, groups=set())
    assert first_steps(model, SGD, **PROBE, replicas=2, virtual=16, groups=set()) == {}


def test_a_nested_run_draws_its_parameters_as_the_leading_block_of_the_wider_run():
    """`LimitModel(virtual=V, nest=2V)` at one seed: every explicit init is the leading block of the 2V run's (exactly),
    and the entries' law is the width's own: the same std as an un-nested run at V (no width-dependent rescale, the
    limit's coefficients being width-free), within 4 standard errors over its entries."""
    model = _model(mlp(), SGD, MLP_BASE)
    def run(virtual, nest=None):
        return LimitModel(model.graph, model.derivation, model.rules, SGD, MLP_BASE, virtual=virtual, nest=nest, seed=5)
    nested, wide, own = run(64, 128), run(128), run(64, None)
    for key, series in nested.param_init.items():
        x, y = series.coef(series.lead), wide.param_init[key].coef(series.lead)
        assert torch.equal(x, y[tuple(slice(0, n) for n in x.shape)]), key
        z = own.param_init[key].coef(series.lead)
        assert abs(x.std().item() / z.std().item() - 1) <= 4 * math.sqrt(2 / x.numel()), key


def test_a_nonlinear_step_on_particle_averaged_gradient_entries_is_refused():
    """A gain over a fixed dim read through a growing hidden layer: each of its gradient entries is a particle average,
    whose sign has a V^-1/2 bias. Flagged and refused under Adam (before any run), not under SGD (linear) nor for
    W_in (a growing dim), nor where no growing dim lies on its way to the loss (its entries not averaged)."""
    def graph(width: int) -> Graph:
        g = Graph()
        d_in = g.dim("in")
        hidden = g.dim("hidden", width=width)
        h = g.act(g.linear(g.gain(g.input("x", d_in), "A", (d_in,)), hidden, "W_in"), "tanh")
        g.loss(g.linear(h, g.dim("out"), "W_out"))
        return g
    g = graph(1)
    assert kappa._averaged(_model(g, ADAM, MLP_BASE), "A", ADAM)
    assert not kappa._averaged(_model(g, SGD, MLP_BASE), "A", SGD)
    assert not kappa._averaged(_model(g, ADAM, MLP_BASE), "W_in", ADAM)
    assert not kappa._averaged(_model(graph(0), ADAM, MLP_BASE), "A", ADAM)
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, virtual=16, groups={"A"})["A"]
    assert "particle averages" in found.reason, found


def test_leave_one_out_controls_keep_the_mean_unbiased_and_cut_its_variance():
    """x = 2 + 3 c + noise (sd 1), c of mean exactly 0 and sd 1, R = 16, 4000 replica sets: the adjusted mean is
    unbiased (within z standard errors of 2) and its variance near the noise's (1 / R, not 10 / R); a control
    uncorrelated with x (negative control) inflates the variance by at most the leave-one-out fit's p / (R - p - 2)."""
    gen = torch.Generator().manual_seed(0)
    c, noise = (torch.randn(4000, 16, 1, generator=gen, dtype=torch.float64) for _ in range(2))
    x = 2 + 3 * c + noise
    adjusted = torch.stack([kappa._adjusted(xs, cs).mean() for xs, cs in zip(x, c)])
    raw = x.mean((1, 2))
    assert abs(adjusted.mean().item() - 2) <= Z * adjusted.std().item() / math.sqrt(len(adjusted))
    assert adjusted.var().item() <= 1.25 / 16 < raw.var().item() / 4
    unrelated = torch.stack([kappa._adjusted(xs, cs).mean() for xs, cs in zip(noise, c)])
    assert unrelated.var().item() <= noise.mean((1, 2)).var().item() * (1 + 1 / 13) * 1.1


def test_the_held_out_loss_integrates_its_target_exactly():
    """`validate.expected_loss` is the target law's mixture of `mean_loss` over every constant target, for a class
    loss, and the uniform mixture over the visible keys for a pairwise one."""
    gen = torch.Generator().manual_seed(0)
    g = mlp()
    logits = [torch.randn(3, 4, 8, generator=gen, dtype=torch.float64)]
    law = torch.softmax(torch.randn(5, generator=gen, dtype=torch.float64), 0)
    mixture = sum(p * mean_loss(g, logits, torch.full((3, 4), k), 3) for k, p in enumerate(law))
    assert torch.allclose(expected_loss(g, logits, law, 3), mixture)
    scores = Graph()
    pair = scores.input("s", scores.dim("keys"), encoding="dense")
    scores.loss(pair)
    y = torch.randn(2, 3, 4, generator=gen, dtype=torch.float64).unsqueeze(-1)
    y[0, 1, 2] = -math.inf
    rows = y.squeeze(-1).reshape(-1, 4)
    visible = [torch.isfinite(r) for r in rows]
    exact = sum(-(torch.log_softmax(r, 0)[v]).mean() for r, v in zip(rows, visible)) / (2 * 3)
    assert torch.allclose(expected_loss(scores, [y], law, 2), exact)


def test_a_group_bounds_kappa_by_its_extrapolated_means_from_the_same_seeds_at_every_width(monkeypatch):
    """`kappa._run` replaced by replicas of known a_h = a + 2 / V + 3 h^2, b_h = b + 3 / V + 5 h^2 (a, b by seed): the
    seeds run at V/2, V and 2V are the same, each width's run nested in one 2V draw; E[a] and E[b] are the replicas' means
    Richardson-extrapolated in h (exact here) and over the widths (Q_(V/2) / 3 - 2 Q_V + 8 Q_(2V) / 3), kappa their
    ratio, its error P115 (92)'s (e_b + kappa e_a) / (E[a] - e_a) of their error bounds; the limit readout,
    step-expansion, particle-bias and sampling assumptions are stated."""
    seen = []

    def run(model, group, rules, optimizer, betas, virtual, nest, seed, data, batches, step, atoms):
        seen.append((virtual, nest, seed))
        u, w = torch.rand(2, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).tolist()
        a, b, h = 1 + 0.3 * u + 2 / virtual, 2 + 0.5 * w + 3 / virtual, 0.3
        return kappa._Replica([a + 3 * h * h, b + 5 * h * h, a + 0.75 * h * h, b + 1.25 * h * h], (), h, 0.0)
    monkeypatch.setattr(kappa, "_run", run)
    monkeypatch.setattr(kappa, "_controls", lambda *args: torch.zeros(3, dtype=torch.float64))
    found = kappa._group(_model(mlp(), SGD, MLP_BASE), "W_h", SGD, DEFAULT_BETAS, BATCH, SEQ, PROBE["data"], 6, 16, 3)
    assert seen == [(v, 32, s) for v in (8, 16, 32) for s in range(3, 9)]
    found = found.estimate if isinstance(found, kappa.Unbounded) else found

    draws = [torch.rand(2, generator=torch.Generator().manual_seed(s), dtype=torch.float64) for s in range(3, 9)]
    a = math.fsum(1 + 0.3 * x[0].item() for x in draws) / 6
    b = math.fsum(2 + 0.5 * x[1].item() for x in draws) / 6
    assert (found.a, found.b) == (pytest.approx(a), pytest.approx(b)) and found.kappa == pytest.approx(b / a)
    assert found.correction == pytest.approx(b / a - (b + 3 / 32) / (a + 2 / 32))
    assert found.error == pytest.approx((found.b_error + found.kappa * found.a_error) / (found.a - found.a_error))
    assert {KAPPA_LIMIT_READOUT, KAPPA_STEP_EXPANSION, KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_NORMAL} <= set(found.stated)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_run_at_a_full_vocabulary_holds_no_class_sized_array(optimizer):
    """K = 50304 classes on the MLP: a stepped run's readout writes the reduced class space (2 rows integrated under
    SGD, the step's D <= 32 target classes plus the rest under Adam), so no parameter, activation or reduced logit has
    an axis of K entries."""
    k = 50304
    model = _model(mlp(), optimizer, {**MLP_BASE, "out": k})
    data = DataLaw.zipf(k)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, data, gen) for _ in range(2)]
    rules = {n: r if n == "W_h" else replace(r, lr=None) for n, r in model.rules.items()}
    line = kappa._stepped(model, "W_h", rules, optimizer, DEFAULT_BETAS, 4, 4, 0, data, *batches, {})
    classes = 2 if optimizer is SGD else len(torch.unique(batches[0][1])) + 1
    shapes = [n.shape for n in line.limit.params.values() if hasattr(n, "shape")]
    shapes += [n.shape for n in line.limit.values.values()]
    assert shapes and max(max(s, default=0) for s in shapes) < k
    assert line.forward(0.0).shape == (2, BATCH * SEQ, classes)


def test_the_integrated_curvature_matches_the_exact_kernels_over_replicas():
    """SGD on W_out (targets integrated): per replica the per-row kernel k is read off a run seeding each step row on
    its own reduced class (`kappa.kernel_step` then gives B exactly); the integrated run's b, whose Rademacher signs
    must be independent of the probe batch, matches the mean of those B within z standard errors (a sign stream shared
    with the batch's tokens gave 3.5 B)."""
    model = _model(mlp(), SGD, MLP_BASE)
    rules = {n: r if n == "W_out" else replace(r, lr=None) for n, r in model.rules.items()}
    law = torch.tensor(PROBE["data"].targets, dtype=torch.float64)
    rows = BATCH * SEQ
    weights = torch.full((rows,), 1 / rows, dtype=torch.float64)
    exact, found = [], []
    for seed in range(24):
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)]
        lines = []
        for unit in (True, False):
            classes = kappa._classes

            def reduced(*args, unit=unit, classes=classes):
                c = classes(*args)
                return replace(c, seeds=torch.eye(rows, dtype=torch.float64) / rows,
                               scales=torch.ones(rows, dtype=torch.float64)) if unit else c
            kappa._classes = reduced
            try:
                lines.append(kappa._stepped(model, "W_out", rules, SGD, DEFAULT_BETAS, 64, 64, seed, PROBE["data"],
                                            *batches, {}))
            finally:
                kappa._classes = classes
        f_unit, f = ((line.forward(1e-3) - line.forward(-1e-3)) / 2e-3 for line in lines)
        k = -f_unit.mean(0) * rows
        exact.append(kappa.kernel_step(k, torch.zeros_like(k), 1.0, weights, weights, law)[1])
        found.append(lines[1].readout.classes.curvature(f[0], f[1], 0, 0).item())
    gap = torch.tensor(found) - torch.tensor(exact)
    assert abs(gap.mean().item()) <= Z * gap.std().item() / math.sqrt(len(gap)), (found, exact)


# ----- the network curvature r0^T fddot (`KAPPA_LIMIT_READOUT`, `kappa._odd_step`) -----------------------------------

def _network_curvature(optimizer, group: str, seeds) -> torch.Tensor:
    """Per replica (E_y[r0^T fddot], b) of ``group``'s first step through the shipped run (`kappa._stepped` at V = 16):
    fddot the second central difference of the reduced logits at the pilot's step, the held-out target integrated
    (E_y r0 = 1/K - pi, so -`_Classes.gain` of fddot), b the Gauss-Newton term as `_replica` reads it."""
    model = _model(mlp(), optimizer, MLP_BASE)
    rules = {n: r if n == group else replace(r, lr=None) for n, r in model.rules.items()}
    rows = []
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)]
        line = kappa._stepped(model, group, rules, optimizer, DEFAULT_BETAS, 16, 16, seed, PROBE["data"], *batches, {})
        c = kappa._pilot(lambda c: [line.forward(c).mean(0)], torch.zeros(()))
        zero, plus, minus = (line.forward(s) for s in (0.0, c, -c))
        fddot, fdot = (plus + minus - 2 * zero) / c ** 2, (plus - minus) / (2 * c)
        none = torch.zeros(2, fdot.shape[1], dtype=torch.float64)
        classes = line.readout.classes
        rows.append([-classes.gain(fddot.mean(0), none.mean(0)).item(),
                     classes.curvature(fdot[0], fdot[1], none[0], none[1]).item()])
    return torch.tensor(rows, dtype=torch.float64)


@pytest.mark.parametrize("group", ["W_in", "W_h"])
@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_the_network_curvature_has_zero_mean_under_an_odd_step(optimizer, group):
    """P122 §1.1 / (6): b = fdot^T H0 fdot + r0^T fddot; at frozen residuals R -> -R negates fddot under a step odd in
    its gradient, so the second term's mean is zero and E[b] is the Gauss-Newton term's. Through the shipped run, an
    explicit (W_in) and a grown (W_h) matrix under SGD, Adam and Muon: its replica mean is within z standard errors of
    0, a resolution below a quarter of E[b] (the decayed control below sits at 1.3 E[b])."""
    x = _network_curvature(optimizer, group, range(32))
    mean, se = x[:, 0].mean().item(), x[:, 0].std().item() / math.sqrt(len(x))
    assert abs(mean) <= Z * se < 0.25 * x[:, 1].mean().item(), (mean, se, x[:, 1].mean().item())


def test_a_step_declared_not_odd_is_refused(monkeypatch):
    """Wiring only (the declaration is set here, so this is not evidence for the premise): `first_steps` refuses a
    group whose `LimitRule.odd` is False. The premise itself is tested by the executed control below."""
    monkeypatch.setattr(limits.Linear, "odd", False)
    found = first_steps(_model(mlp(), SGD, MLP_BASE), SGD, **PROBE, replicas=2, virtual=16, groups={"W_in"})["W_in"]
    assert "not odd in its gradient" in found.reason, found


def _decayed_curvature(width: float, weight_decay: float, seeds) -> tuple[float, float, float]:
    """(mean, z, E[b]) over ``seeds`` of the executed network curvature E[r0^T fddot] at the finite-width residual
    r0 = softmax(f0) - pi (held-out target integrated), of W_in's first SGD step through `GraphModel` +
    `EngineOptimizer` (coupled ``weight_decay``): fddot the second central difference of the held-out logits along
    theta0 + c step, b = fdot^T H fdot + r0^T fddot. (With r0 frozen at its limit 1/K - pi the ratio is only 0.15-0.26,
    z -2.6 to -3.7: the control's signal is the finite-width residual's.)"""
    model = _model(mlp(), SGD, MLP_BASE, width)
    law = kappa._laws(model.graph, model.shape.base, PROBE["data"])[1]
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = GraphModel(model.graph, model.derivation, model.rules, model.shape).double()
        gen = torch.Generator().manual_seed(seed)
        (tok, tgt, inp), held = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, PROBE["data"], gen)
                                 for _ in range(2)]
        mean_loss(model.graph, net(tok, inputs=inp or None)[0], tgt, BATCH).backward()
        before = {k: p.detach().clone() for k, p in net.params.items()}
        groups = [g for g in param_groups(net, 1.0, DEFAULT_EPS, optimizer=SGD, base_betas=DEFAULT_BETAS,
                                          base_weight_decay=weight_decay)
                  if g["name"].rsplit("__", 1)[0] == "W_in"]
        EngineOptimizer(groups).step()
        step = {k: net.params[k].detach() - before[k] for k in before}

        @torch.no_grad()
        def logits(c):
            for k, p in net.params.items():
                p.copy_(before[k] + c * step[k])
            (y,) = net(held[0], inputs=held[2] or None)[0]
            return y.reshape(-1, y.shape[-1])
        f0 = logits(0.0)
        h = 1e-2 / (logits(1.0) - f0).pow(2).mean().sqrt().item()
        fp, fm = logits(h), logits(-h)
        fdot, fddot = (fp - fm) / (2 * h), (fp + fm - 2 * f0) / h ** 2
        p0 = torch.softmax(f0, -1)
        weighted = p0 * fdot
        gauss_newton = ((fdot * weighted).sum(-1) - weighted.sum(-1) ** 2).mean()
        full = ((p0 - law) * fddot).sum(-1).mean()
        rows.append([full.item(), (gauss_newton + full).item()])
    x = torch.tensor(rows, dtype=torch.float64)
    return x[:, 0].mean().item(), x[:, 0].mean().item() / (x[:, 0].std().item() / math.sqrt(len(x))), x[:, 1].mean().item()


@pytest.mark.parametrize("width", [1.0, 4.0])
def test_a_coupled_weight_decay_gives_a_network_curvature_through_torch(width):
    """Negative control for the oddness premise of `kappa._odd_step`, executed: SGD with coupled weight decay 0.5 on
    W_in is not odd in its gradient, and E[r0^T fddot] is then of E[b]'s order (measured 1.34, z -20 at width x1;
    1.28, z -16 at x4) and does not shrink with width, while the odd steps above sit within z of 0."""
    mean, z, b = _decayed_curvature(width, 0.5, range(48))
    assert abs(z) > 2 * Z, (mean, z, b)
    assert abs(mean) > 0.5 * abs(b), (mean, z, b)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_every_limit_rule_declared_odd_negates_its_step_with_the_gradient(optimizer):
    """`LimitRule.odd` as executed: the explicit step of W_in (fixed x growing) on a gradient and on its negation."""
    model = _model(mlp(), optimizer, MLP_BASE)
    limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, MLP_BASE, virtual=8)
    node, h = limit.params["W_in__0"], limit.hyper["W_in"]
    rule = h.transform.limit_rule()
    assert rule.odd
    g = Series.of(torch.randn(node.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64), -1)
    steps = [rule.explicit_step(limit, "W_in__0", node, sign, 1, h, rule.new_state()) for sign in (g, -g)]
    assert steps[0].terms and steps[0].terms.keys() == steps[1].terms.keys()
    for e in steps[0].terms:
        assert torch.allclose(steps[1].coef(e), -steps[0].coef(e), rtol=1e-12, atol=0), e


@pytest.mark.parametrize("tie", [False, True])
def test_a_depth_tied_readout_is_refused(tie):
    """`kappa._readout` reads one use of an untied readout (the R -> -R argument): a depth-tied one is refused."""
    g = mlp()
    if tie:
        g.tie_depth("W_out")
        with pytest.raises(LimitRefusal, match="not an untied map"):
            kappa._readout(g)
    else:
        assert kappa._readout(g).param.name == "W_out"


def _sign_mlp(fn: str, eps: float | None, zero_readout: bool = False) -> LimitModel:
    """Adam with no eps (None) or ``eps`` one width order above each gradient's (damped at every width)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.act(g.linear(g.input("x", d_in), n, "W_in"), fn, name="h0"), d_out, "W_out",
                    zero_init=zero_readout))
    d = derive_for(g, ADAM)
    rules = {h: replace(r, eps=r.eps + Mono.of(width=1)) for h, r in parameterize(d, ADAM).items()}
    return LimitModel(g, d, rules, ADAM, {"in": 8, "hidden": 16, "out": 8}, virtual=8, sample=32, seed=0,
                      base_eps=eps)


SIGN_ATOM = ("an undamped sign step on a gradient whose leading-order entries are exactly zero (its rows cancel its "
             "leading gradient exactly): their sign is read from orders the limit drops")


@pytest.mark.parametrize("fn, eps, balanced, zero_readout, refused", [
    ("relu", None, True, False, ["W_in__0", "W_out__0"]), ("tanh", None, True, False, ["W_in__0", "W_out__0"]),
    ("relu", None, False, False, []), ("relu", 1e-8, True, False, []), ("relu", None, True, True, [])])
def test_an_undamped_sign_step_on_a_batch_its_rows_cancel_is_refused(fn, eps, balanced, zero_readout, refused):
    """Adam undamped in the limit (no eps) is sign descent: one token at 8 positions labelled with each of the 8
    classes cancels every leading gradient entry exactly (r_0 = 1/K - e_y summed over equal rows), whose finite-width
    sign the readout's fluctuation sets (E b moves at O(1), `tp.atoms`): refused for both groups, behind relu or tanh
    alike. Controls: a random batch behind relu (its dead units' zeros cancel nothing: no refusal, the flat piece alone
    is harmless), eps an order above the gradient's (damped at every width), and a zero-init readout."""
    tokens, targets, _ = data(positions=4, vocab=8)
    if balanced:
        tokens, targets = torch.zeros(1, 8, dtype=torch.long), torch.arange(8).reshape(1, 8)
    trace = _sign_mlp(fn, eps, zero_readout).train(tokens, targets, 1)
    signs = [why for why in trace.refusals if SIGN_ATOM in why]     # damped, the exactly cancelled change refuses too
    assert signs == [f"{key}: {SIGN_ATOM}" for key in refused]
    assert {key[2] for key, read in trace.refused.items() if key[0] == "update" and set(signs) & read} == set(refused)


@pytest.mark.parametrize("eps, lower, refused", [(None, 1.0, True), (None, 0.0, False), (1e-8, 1.0, False)])
def test_an_undamped_sign_step_on_a_zero_leading_entry_with_a_lower_order_is_refused(eps, lower, refused):
    """`LimitModel._sign_check` on a gradient whose second coordinate is 0 at r^0 and ``lower`` at r^-1/2: refused
    under sign descent where the lower order is nonzero; controls: a zero lower order, and eps an order above the
    gradient's."""
    model = _sign_mlp("tanh", eps)
    model._sign_check("W_out__0", [[(Fraction(0), torch.tensor([[1.0], [0.0]])),
                                    (Fraction(-1, 2), torch.tensor([[0.0], [lower]]))]])
    assert model.step_refusals == ({"W_out__0": {"W_out__0: an undamped sign step on a gradient whose leading-order "
                                                 "entries are exactly zero (a gradient factor's coordinate is exactly "
                                                 "zero at the leading order, not at a lower one): their sign is read "
                                                 "from orders the limit drops"}}
                                   if refused else {})
