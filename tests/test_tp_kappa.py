"""`tp.kappa`: the first-step quadratic model in the width limit against the executed one at growing width
(`GraphModel` + `EngineOptimizer`), against the step constants' first-order gain, under a Jacobian-only rescale, and
its refusals; `architecture_part` on identical models."""
import math
from dataclasses import replace

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.param_geometry import param_geometry
from tensor_engine.sde import Undetermined
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.validate import _ratios_of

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
    and every other group's by 1; within the ratios' standard errors (independent replicas)."""
    base, s = {"in": 8, "hidden": 16, "out": 8}, 2.0
    target = _zero_branch(s)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    part = architecture_part(_model(_zero_branch(None), optimizer, base), _model(target, optimizer, base), optimizer,
                             **PROBE, replicas=REPLICAS)
    for name, scale in (("Z", s), ("W", 1.0), ("W_in", 1.0)):
        (match,) = part.groups[name].matches
        assert abs(match.ratio - scale ** -(1 + d)) <= Z * match.ratio_se, name


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on independent replicas: every ratio is 1 within its standard error."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, **PROBE,
                             replicas=REPLICAS)
    for name, group in part.groups.items():
        (match,) = group.matches
        assert abs(match.ratio - 1) <= Z * match.ratio_se, name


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
    with pytest.raises(ValueError, match="init logits are class-constant"):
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
def test_the_limit_kappa_bounds_the_executed_one_at_growing_width(optimizer):
    """Positive control: the executed first step (`tp.kappa.executed`, held-out loss) at width ratio 16 lies within the
    limit's error bound plus Z of its own standard errors."""
    graph = mlp()
    for group in ("W_h", "W_out"):
        found = limit(graph, optimizer, MLP_BASE, group, REPLICAS)
        gaps = []
        for width in (1.0, 16.0):
            kappa, se = finite_kappa(graph, optimizer, MLP_BASE, width, group, range(64))
            gaps.append(abs(kappa - found.kappa) - Z * se)
        assert gaps[1] <= found.error, (group, gaps, found)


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
    assert found["Z"] == Undetermined("its first step leaves what the limit determines: nz@0: its mean square is zero "
                                      "at init (its input is exactly zero), and the step moves its input: the loss "
                                      "along it is eps-dominated")


def _constant_layer_norm(control: float | None) -> Graph:
    """LayerNorm (eps 1e-12) of e + Z h, e one value S x copied into every hidden entry and Z zero-initialised: its
    input is nonzero at init, its centred mean square zero; ``control`` adds that multiple of h, making the statistic
    control^2 Theta(1)."""
    g = Graph()
    x, n, one = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("one")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    e = g.reshape(g.expand(g.linear(x, one, "S"), (n, one), "copies", new=(0,)), (n,), "e")
    inner = g.add(e, g.linear(h, n, "Z", zero_init=True), "ez")
    if control is not None:
        inner = g.add(inner, h if control == 1 else g.scale(h, Mono.of(), base_factor=control), "ezh")
    g.loss(g.linear(g.norm(inner, "ln", gain=False, kind="layer", eps=1e-12), g.dim("out"), "W"))
    return g


CONSTANT_BASE = {**MLP_BASE, "one": 1}
CONSTANT_PROBE = {**PROBE, "batch": 32}


def test_a_layer_norm_of_a_constant_refuses_a_step_moving_it():
    """The exploit: the statistic, not the raw input, is zero at init, so the loss along Z's step is smooth only below
    c ~ sqrt(eps / m) (the executed kappa converges near 1e7 as the step shrinks, the h-difference reads 1e5)."""
    found = first_steps(_model(_constant_layer_norm(None), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=REPLICAS, groups={"Z"})
    assert found["Z"].reason.startswith("its first step leaves what the limit determines: ln@0: its centred mean "
                                        "square is zero at init (a cancellation"), found["Z"]


def test_a_layer_norm_of_a_constant_plus_a_live_input_matches_the_executed_first_step():
    """The exploit's control: with h added the statistic is Theta(1), and the executed kappa at width ratio 16 lies
    within the limit's bound plus Z of its own standard errors."""
    graph = _constant_layer_norm(1)
    (found,) = first_steps(_model(graph, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=REPLICAS,
                           groups={"Z"}).values()
    assert isinstance(found, FirstStep), found
    run = executed(_model(graph, ADAM, CONSTANT_BASE, 16.0), ADAM, "Z", **CONSTANT_PROBE, seeds=range(64))
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


def test_an_op_without_a_limit_rule_is_refused_with_the_op_named():
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    s = g.scan(g.linear(g.input("x", d_in), n, "W_in"), "prefix", "sum", 1)
    g.loss(g.linear(g.act(s, "tanh"), d_out, "W_out"))
    found = first_steps(_model(g, SGD, MLP_BASE), SGD, **PROBE, replicas=2)
    assert found == dict.fromkeys(("W_in", "W_out"), Undetermined(
        "the limit does not run this model: op scan prefix has no limit rule"))


def _not_crossing(found) -> bool:
    """Determined, or refused only by the estimate (too few replicas here), not for a crossed backward."""
    return isinstance(found, FirstStep) or found.reason.startswith(("kappa ", "no quadratic optimum"))


def test_a_group_whose_gradient_crosses_a_delta_rules_output_norm_is_refused_and_one_downstream_is_not():
    """The delta rule's output vanishes with order 1 (`Primitive.vanishing_order`): its per-head RMS norm's backward
    reads E ||o||^-2, eps-dominated, which the particles do not sample. The projections upstream are refused with it;
    the readout, whose gradient does not cross it, is not refused for it."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,))
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    base = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}
    found = first_steps(_model(g, ADAM, base), ADAM, **PROBE, replicas=2, virtual=8)
    for name in ("W_in", "W_q", "W_k", "W_v"):
        assert found[name].reason.startswith("its gradient flows back through what the limit refuses: on@0: its input "
                                             "o: it vanishes with order 1:"), name
    assert _not_crossing(found["W_out"]), found["W_out"]


def test_in_a_repeated_block_a_parameter_after_the_refused_norm_is_refused_too():
    """Two layers of one block: W_m sits after the delta rule's output norm in its layer, but feeds the next layer's
    copy of it through the stream, so its gradient crosses it; the readout after the blocks does not."""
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
    found = first_steps(model, ADAM, **PROBE, replicas=2, virtual=8, groups={"W_m", "W_out"})
    assert found["W_m"].reason.startswith("its gradient flows back through what the limit refuses"), found["W_m"]
    assert _not_crossing(found["W_out"]), found["W_out"]


def test_a_step_leaving_a_normalisers_smooth_region_is_refused():
    """The control with h scaled by 1e-4: the statistic is 1e-8, above eps, but Z's stencil moves the input past
    sqrt((s + eps) / m), where its normalisation stops being analytic in c: no admissible step."""
    found = first_steps(_model(_constant_layer_norm(1e-4), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=2,
                        groups={"Z"})
    assert found["Z"].reason.startswith("no admissible step: at c = "), found["Z"]
    assert "the smooth region of ln@0 (reach " in found["Z"].reason, found["Z"]


def test_a_kink_on_fixed_dims_the_step_crosses_is_refused_naming_the_op():
    """abs(A x) over the fixed out dim, added to the logits: its entries are not averaged in the limit, and A's step
    moves some past abs's kink (|change| >= |distance|), so the loss along it is piecewise; W_out's step leaves them."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    g.loss(g.add(g.linear(h, out, "W_out"), g.act(g.linear(x, out, "A"), "abs", name="k"), "sum"))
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


def test_a_top_k_selection_the_step_flips_is_refused_and_a_step_leaving_the_scores_is_not():
    """Top-2 of 4 sigmoid(A x) scores per token (fixed dims: not averaged), routing fixed-size values V x into the
    logits: over a batch of 32 x 4 tokens A's step moves some margin between a selected and an unselected score past
    its init value, so the selection flips on the stencil; V's step leaves the scores."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    experts, top = g.dim("experts", base_size=4), g.dim("topk", base_size=2)
    scores = g.act(g.linear(x, experts, "A"), "sigmoid", name="s")
    routed = g.route(scores, g.linear(x, (experts, out), "V"), experts, top, "routed")
    g.loss(g.add(g.linear(g.act(g.linear(x, n, "W_in"), "tanh"), out, "W_out"), routed, "sum"))
    found = first_steps(_model(g, ADAM, {**MLP_BASE, "experts": 4, "topk": 2}), ADAM, **CONSTANT_PROBE, replicas=2,
                        groups={"A", "V"})
    assert found["A"].reason.startswith("no admissible step: at c = "), found["A"]
    assert "the smooth region of routed@0 (reach " in found["A"].reason, found["A"]
    assert _not_crossing(found["V"]), found["V"]
