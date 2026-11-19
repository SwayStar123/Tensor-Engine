"""`tp.kappa`: the first-step quadratic model in the width limit against the executed one at growing width
(`GraphModel` + `EngineOptimizer`), against the step constants' first-order gain, under a Jacobian-only rescale, and
its refusals; `architecture_part` on identical models."""
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.assumptions import KAPPA_PARTICLE_BIAS, KAPPA_STEP_EXPANSION, DataLaw
from tensor_engine.errors import LimitRefusal, UnsupportedMeasurementError
from tensor_engine.graph import Dim, Reduction
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives import of
from tensor_engine.primitives.norm import Orders, _degenerate, _reach, _row_verdict
from tensor_engine.sde import Undetermined
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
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
    """A hidden layer read by a readout W and a zero-initialised readout Z, Z's output times a fixed ``factor``."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "tanh")
    z = g.linear(h, out, "Z", zero_init=True)
    g.loss(g.add(g.linear(h, out, "W"), z if factor is None else g.scale(z, Mono.of(), base_factor=factor), "sum"))
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_jacobian_only_rescale_scales_kappa_by_its_power(optimizer):
    """A fixed factor s on a tensor zero at init changes no value at init and scales Z's Jacobian by s: Z's step moves
    the logits s^(1+d) times as far per unit constant (d its update's gradient degree), so kappa_Z scales by s^(1+d)
    and every other group's by 1. Paired on shared draws (`tp.kappa.ratio`), the models differ only by s: each ratio
    is its power to rounding, inside its interval."""
    base, s = {"in": 8, "hidden": 16, "out": 8}, 2.0
    target = _zero_branch(s)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    part = architecture_part(_model(_zero_branch(None), optimizer, base), _model(target, optimizer, base), optimizer,
                             **PROBE, replicas=REPLICAS)
    for name, scale in (("Z", s), ("W", 1.0), ("W_in", 1.0)):
        (match,) = part.groups[name].matches
        expected = scale ** -(1 + d)
        assert math.isclose(match.ratio, expected, rel_tol=1e-9), name
        assert match.ratio_bounds[0] <= expected <= match.ratio_bounds[1], name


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
    """A `FirstStep` carrying only ``replicas`` (columns a, b at h, h/2, at V then 2V) and no controls."""
    n = len(replicas)
    return FirstStep(kappa=1.0, se=0.0, a=1.0, a_se=0.0, b=1.0, bias=0.0, step_error=0.0, ratio_bias=0.0, error=2.0,
                     stated=(), reach=0.0, seeds=tuple(range(n)), virtual=8, replicas=replicas,
                     controls=torch.zeros(n, 3, dtype=torch.float64))


def test_a_ratio_pairs_kappas_unbounded_by_their_own_bounds():
    """Each side's b at V/2, V, 2V is 5/2, 3/2, 1 times a common value (a 1/V particle bias, b = b_inf (1 + 16 / V))
    on draws shared across the sides (a common factor per replica, sd 0.3) plus each side's own noise (sd 0.02): the
    paired ratio of a target scaled by 2 is 1/2, its interval under 0.15 wide. Negative controls: the target without the
    shared particle bias (the ratio's own is then 3/2 to 1 of R: its interval over 5 times as wide), and a target whose
    kappa the Monte Carlo alone does not bound away from 0 (a's mean 0.6 against its sd 1): undetermined."""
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
    unshared = kappa.ratio(source, _estimate(side(2.0, widths=(1.0, 1.0, 1.0))))
    assert unshared.bounds[1] - unshared.bounds[0] > 5 * (paired.bounds[1] - paired.bounds[0]), unshared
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
def test_uniform_targets_with_class_constant_init_logits_refuse_every_group_saying_why(law):
    """The zero readout makes the init logits class-constant: under uniform targets the population gradient vanishes at
    init, so every group is refused for that reason at its first run; `executed` refuses too."""
    model = _model(mlp_zero_readout(), SGD, MLP_BASE)
    probe = {**PROBE, "data": law}
    found = first_steps(model, SGD, **probe, replicas=2)
    assert set(found) == {"W_in", "W_h1", "W_out"}
    for group in found.values():
        assert isinstance(group, Undetermined)
        assert "targets' law is uniform and the init logits are class-constant" in group.reason
        assert "skewed target law" in group.reason
    with pytest.raises(UnsupportedMeasurementError, match="init logits are class-constant"):
        executed(model, SGD, "W_out", **probe, seeds=range(2))


def test_uniform_targets_with_an_input_dependent_init_prediction_are_not_refused_for_it():
    """A frozen, nonzero-init linear path into the loss gives the init logits an input-dependent Theta(1) term: the
    population gradient p(x) - uniform does not vanish, so no group is refused for uniform targets."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "tanh")
    g.loss(g.add(g.linear(h, out, "Z", zero_init=True), g.linear(x, out, "F"), "sum"))
    g.freeze("F")
    model = _model(g, SGD, MLP_BASE)
    found = first_steps(model, SGD, **{**PROBE, "data": DataLaw()}, replicas=2)
    assert set(found) == {"W_in", "Z"}
    for group in found.values():
        assert not (isinstance(group, Undetermined) and "init logits are class-constant" in group.reason)


def test_the_first_order_gain_matches_the_step_constants_across_groups():
    """E[a] is exact to first order in the step constants (`StepConstants.function_space` gain, at width ratio 64 where
    its finite-width terms are small): the groups' ratios agree within their standard errors."""
    model = _model(mlp(), SGD, MLP_BASE)
    found = first_steps(model, SGD, **PROBE, replicas=REPLICAS)
    constants = step_constants(_model(mlp(), SGD, MLP_BASE, width=64.0), SGD, **PROBE)
    gain = {name: constants.function_space({name})["gain"] for name in found}
    for name in ("W_in", "W_h"):
        ratio = found[name].a / found["W_out"].a
        se = ratio * math.hypot(found[name].a_se / found[name].a, found["W_out"].a_se / found["W_out"].a)
        assert abs(ratio - gain[name] / gain["W_out"]) <= Z * se, name


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_the_limit_kappa_bounds_the_executed_one_at_width_16(optimizer):
    """Positive control: the executed first step (`tp.kappa.executed`, held-out loss) at width ratio 16 lies within the
    limit's error bound plus Z of its own standard errors."""
    graph = mlp()
    for group in ("W_h", "W_out"):
        found = limit(graph, optimizer, MLP_BASE, group, REPLICAS)
        kappa, se = finite_kappa(graph, optimizer, MLP_BASE, 16.0, group, range(64))
        assert abs(kappa - found.kappa) - Z * se <= found.error, (group, kappa, se, found)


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
    it is admissible, and the step term in its bound is the removed h^2 term times 4 q / (3 - 4 q),
    q = rho^2 / (1 - rho^2): the extrapolation's remainder alone."""
    seen = []

    def spy(term, reach):
        seen.append((term, reach, step_bound(term, reach)))
        return seen[-1][2]
    step_bound = kappa._step_bound
    monkeypatch.setattr(kappa, "_step_bound", spy)
    found = first_steps(_model(_constant_layer_norm(1e-3), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=8,
                        groups={"Z"})["Z"]
    assert isinstance(found, FirstStep), found
    ((term, reach, bound),) = seen
    q = reach ** 2 / (1 - reach ** 2)
    assert reach == found.reach and 0.3 < reach < math.sqrt(3 / 7), found
    assert math.isclose(bound, 4 * q * term / (3 - 4 * q)) and bound > 0
    assert found.error >= bound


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
    found = first_steps(_model(_delta_readout(), SGD, DELTA_BASE), SGD, **PROBE, replicas=2, virtual=8,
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


def test_a_kink_on_fixed_dims_the_step_crosses_is_refused_naming_the_op():
    """0.01 abs(A x) over the fixed out dim, added to the logits: its entries are not averaged in the limit, and the
    factor makes A's step (sized to move the logits by `kappa.MOVE`) move A x by ~100 times that, past abs's kink on
    every replica (rho >> 1, about 20 to 250 over seeds 0, 2, 5, 11), so the loss along it is piecewise; W_out's step
    leaves the kinks."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    k = g.scale(g.act(g.linear(x, out, "A"), "abs", name="k"), Mono.of(), base_factor=0.01)
    g.loss(g.add(g.linear(h, out, "W_out"), k, "sum"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"A", "W_out"})
    assert found["A"].reason.startswith("no admissible step: at c = "), found["A"]
    assert "the smooth region of k@0 (reach " in found["A"].reason, found["A"]
    assert _not_crossing(found["W_out"]), found["W_out"]


def test_a_width_coordinate_on_a_kink_at_init_is_refused_and_a_relu_hidden_layer_is_not():
    """hardswish(3 + Z h), Z zero-initialised: every width coordinate sits on the kink at 3 (an atom of their law, which
    averaging does not smooth: b ~ 1 / h), so Z's step is refused; a relu MLP's hidden kinks are averaged."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    y = g.act(g.offset(g.linear(h, n, "Z", zero_init=True), "z3", value=3.0), "hardswish", name="y")
    g.loss(g.add(g.linear(y, out, "W"), g.linear(h, out, "W_h"), "logits"))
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
    """Top-2 of 4 sigmoid(A x) scores per token routing V x into the logits: A's step makes the selector's noise
    untracked (`select.UNTRACKED`: a stepped weight's sampled moments), so the selection along it is refused; V's step
    leaves the scores."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    experts, top = g.dim("experts", base_size=4), g.dim("topk", base_size=2)
    scores = g.act(g.linear(x, experts, "A"), "sigmoid", name="s")
    routed = g.route(scores, g.linear(x, (experts, out), "V"), experts, top, "routed")
    routed = g.scale(routed, Mono.of(), base_factor=0.01)
    g.loss(g.add(g.linear(g.act(g.linear(x, n, "W_in"), "tanh"), out, "W_out"), routed, "sum"))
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
    W and W_h leave the norm's input, and W_in moves only the other rows."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    d = g.add(g.rope(h, "r", over=n), g.scale(h, Mono.of(), base_factor=-1.0), "d")
    g.loss(g.add(g.linear(g.norm(d, "n", gain=False, kind="l2"), out, "W"), g.linear(h, out, "W_h"), "logits"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2)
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


def test_the_particle_bias_from_three_widths_is_exact_to_second_order_and_bounded():
    """kappa_V = 2 + 3 / V + 5 / V^2 exactly (no noise) at V = 4, 8, 16: `_particle` gives the 2V value's bias
    3 / 16 + 5 / 256 exactly and bounds it by the c2 term 5 / 256 more; with a third-order term 400 / V^3 (twenty times
    the second's at 2V: outside the premise, negative control) its estimate misses by over 1.1 times that remainder
    (the remainder grows with the cubic too, so the miss is never large)."""
    def at(m, i, cubic=0.0):
        v = 4 * 2 ** i
        return 2 + 3 / v + 5 / v ** 2 + cubic / v ** 3 + 0 * m.sum()
    y = torch.zeros(4, 1, dtype=torch.float64)
    bias, bound = kappa._particle(y, at, 3.0)
    assert bias == pytest.approx(3 / 16 + 5 / 256) and bound - abs(bias) == pytest.approx(5 / 256)
    bias, bound = kappa._particle(y, lambda m, i: at(m, i, 400.0), 3.0)
    assert abs(bias - (3 / 16 + 5 / 256 + 400 / 16 ** 3)) > 1.1 * (bound - abs(bias))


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
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, virtual=4, groups={"A"})["A"]
    assert "particle averages" in found.reason, found


def test_the_readout_ratio_counts_the_particles_of_the_readouts_growing_fan_in():
    """K / N at V/2 = 2: 8 classes over 16 x 2 particles (1/4), 16 classes (exactly 1/2: refused at the boundary),
    the same behind a scale after the readout; a readout over a fixed hidden dim samples nothing (0)."""
    def model(classes: int, scaled: bool = False, width: int = 1):
        g = Graph()
        h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=width), "W_in"), "tanh")
        logits = g.linear(h, g.dim("out"), "W_out")
        g.loss(g.scale(logits, Mono.of(), base_factor=2.0) if scaled else logits)
        return _model(g, ADAM, {**MLP_BASE, "out": classes})
    assert kappa._readout_ratio(model(8), 2) == 0.25
    assert kappa._readout_ratio(model(16), 2) == 0.5 and kappa._readout_ratio(model(16, scaled=True), 2) == 0.5
    assert kappa._readout_ratio(model(64, width=0), 2) == 0.0
    found = first_steps(model(16), ADAM, **{**PROBE, "data": DataLaw.zipf(16)}, replicas=2, virtual=4)
    assert found and all("K / N = 0.5 classes per particle" in f.reason for f in found.values()), found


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


def test_a_group_reports_richardson_on_kappa_from_the_same_seeds_at_both_widths(monkeypatch):
    """`kappa._run` replaced by replicas of known losses L(c) = -a c + 3 c^3 + b c^2 / 2 + 5 c^4 (a, b by seed, b with
    a 1/V and a 1/V^2 term): the seeds run at V/2, V and 2V are the same, kappa is (4 kappa_(h/2) - kappa_h) / 3 of
    the 2V replicas (not the ratio of the extrapolated means; the controls held at 0), the particle bias is
    (6 kappa_V - kappa_(V/2) - 5 kappa_2V) / 3 of the three widths' kappas and, kappa being quadratic in 1/V, exactly
    kappa_2V - kappa_inf; the error carries |ratio bias| and |bias|, and the step-expansion and particle-bias
    assumptions are stated."""
    seen = []

    def run(model, group, rules, optimizer, betas, virtual, seed, data, batches, step, atoms):
        seen.append((virtual, seed))
        u, w = torch.rand(2, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).tolist()
        a, b, h = 1 + 0.3 * u, 2 + 0.5 * w + 2 / virtual - 8 / virtual ** 2, 0.3

        def loss(c):
            return -a * c + 3.0 * c ** 3 + b * c * c / 2 + 5.0 * c ** 4
        return kappa._Replica(0.0, (), h, [[loss(h), loss(-h)], [loss(h / 2), loss(-h / 2)]], 0.0)
    monkeypatch.setattr(kappa, "_run", run)
    monkeypatch.setattr(kappa, "_controls", lambda *args: torch.zeros(3, dtype=torch.float64))
    found = kappa._group(_model(mlp(), SGD, MLP_BASE), "W_h", SGD, DEFAULT_BETAS, BATCH, SEQ, PROBE["data"], 6, 8, 3)
    assert seen == [(v, s) for v in (4, 8, 16) for s in range(3, 9)]
    found = found.estimate if isinstance(found, kappa.Unbounded) else found
    kappas = []
    for v in (4, 8, 16):
        stencils = []
        for i, h in enumerate((0.3, 0.15)):
            runs = [run(None, None, None, None, None, v, s, None, None, None, None) for s in range(3, 9)]
            a = [(r.losses[i][1] - r.losses[i][0]) / (2 * h) for r in runs]
            b = [(r.losses[i][0] + r.losses[i][1]) / h ** 2 for r in runs]
            stencils.append(math.fsum(b) / math.fsum(a))
        kappas.append((4 * stencils[1] - stencils[0]) / 3)
    assert math.isclose(found.kappa, kappas[2])
    assert math.isclose(found.bias, (6 * kappas[1] - kappas[0] - 5 * kappas[2]) / 3)
    a_sum = math.fsum(1 + 0.3 * torch.rand(2, generator=torch.Generator().manual_seed(s), dtype=torch.float64)[0]
                      for s in range(3, 9))
    per_b = (4 / (a_sum - 6 * 3 * 0.15 ** 2) - 1 / (a_sum - 6 * 3 * 0.3 ** 2)) / 3     # kappa's slope in sum(b)
    assert math.isclose(found.bias, 6 * (2 / 16 - 8 / 16 ** 2) * per_b, rel_tol=1e-9)
    runs = [run(None, None, None, None, None, 16, s, None, None, None, None) for s in range(3, 9)]
    a_h, a_half = ([(r.losses[i][1] - r.losses[i][0]) / (2 * h) for r in runs] for i, h in enumerate((0.3, 0.15)))
    assert math.isclose(found.a, math.fsum((4 * y - x) / 3 for x, y in zip(a_h, a_half)) / 6)
    assert not math.isclose(found.kappa, found.b / found.a, rel_tol=1e-9)
    assert found.ratio_bias != 0 and found.error >= abs(found.ratio_bias) + abs(found.bias)
    assert {KAPPA_STEP_EXPANSION, KAPPA_PARTICLE_BIAS} <= set(found.stated)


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
