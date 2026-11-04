"""Mixture of experts as general primitives: `grouped` (a stack of independent matrices) and `route` (top-k routing).


* rules on tiny graphs: a group's fans are a member's; a broadcast group's backward sums over its members (G / 2 at
  init, (active + G) / 2 for an aligned grown part); routing carries each member's exposure k / N into the values'
  gradient, the members' parameter gradients and Adam's eps; the derived route scale (aligned vs independent changes);
* the executor against closed forms: the torch computations, per-member Muon / spheres in `EngineOptimizer`;
* the frontend: an nn.Module MoE traced along width and an experts axis derives with no issues and trains a step;
* under scale-invariant updates the router's per-axis product is degenerate where width and the experts grow
  together; the sampled joint rule `derive` returns is not;
* conformance along the granularity axis (forward, gradients, parameter gradients);
* the router-score activations (softplus, sqrt_softplus).
"""
from __future__ import annotations

import copy
import functools
import io
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binom

from tensor_engine import (ADAM, MUON, SGD, Assumptions, Exposure, Graph, Mono, Propagation,
                           derive_for, export_rules, rules)
from tensor_engine.activations import ACTIVATIONS, sqrt_softplus
from tensor_engine.assumptions import BALANCED_EXPOSURE, ROUTED_FLAT_RISE, ROUTED_SIGN_COHERENCE
from tensor_engine.capture import ROW_SPACE_SHARE
from tensor_engine.geometry import HYPERP
from tensor_engine.parameterize import UnitInit, parameterize
from tensor_engine.graph import Count, Reduction
from tensor_engine.primitives import of
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.model_zoo.models import topk_moe
from tensor_engine.primitives.linear import POSITIONS
from tensor_engine.primitives.route import (MOE_BASE, MOE_EXPECTED, SELECTED_MEAN_CENTERING, SPREAD_ROUTING, moe_block,
                                            route)
from tensor_engine.torch_routing import AuxFreeBias, HashRouting, QuantileBalancing
from tensor_engine import torch_ops
from tensor_engine.primitives.linear import read_fans
from tensor_engine.rulelang import semantics
from tensor_engine.solve import evaluate
from tests import references as ref
from tests.cached import cache, copied

F_ = Fraction


def _positions(op):
    """P_eff the use's weight gradient sums over (`primitives.linear.POSITIONS`)."""
    return semantics.quantity(POSITIONS, op)


class RoutingModule(nn.Module):
    def __init__(self, configuration, k, token_ids=None):
        super().__init__()
        self.configuration = configuration
        self.k = k
        self.token_ids = token_ids

    def forward(self, scores, values):
        return route(scores, values, self.k, normalize=False, configuration=self.configuration,
                     token_ids=self.token_ids, update_state=self.training)


# ----- IR --------------------------------------------------------------------------------------------------------

def test_param_shape_and_fans_of_a_group():
    g = Graph()
    d, e, f = g.dim("d", width=1), g.dim("experts", experts=1), g.dim("f", width=1)
    g.grouped(g.input("x", d, encoding="dense"), e, f, "W")
    p = g.params["W"]
    assert p.shape == (e, f, d) and p.group_dims == (e,) and p.group == e.size
    assert (p.fan_in, p.fan_out) == (d.size, f.size)        # a member's fans: the group is not a fan
    assert read_fans(g.ops[0]) == (d.size, f.size)


def test_batched_and_broadcast_dims():
    g = Graph()
    d, e, f = g.dim("d", width=1), g.dim("experts"), g.dim("f", width=1)
    h = g.grouped(g.input("x", d), e, f, "W1")
    y = g.grouped(h, e, d, "W2")
    op1, op2 = g.ops
    assert h.dims == (e, f) and y.dims == (e, d)
    assert (op1.attrs["batched"], op2.attrs["batched"]) == (False, True)
    assert g.params["W2"].in_dims == (f,)                    # batched: the group is not part of the fan-in


def test_route_marks_the_ops_that_sum_a_routed_gradient():
    g = moe_block()
    ops = {op.output.name: op for op in g.ops}
    topk = g.dims["topk"].size
    for name in ("W_router", "W_gate", "W_up", "W_down"):
        assert ops[name].attrs["support_over"] is g.dims["experts"] and ops[name].attrs["support"] == topk, name
    for name in ("embed", "W_shared_up", "W_shared_down", "unembed"):
        assert "support" not in ops[name].attrs, name


# ----- rules -------------------------------------------------------------------------------------------------------

def _along(m, axis: str) -> float:
    """The exponent of a scale (a Mono or an envelope) along one axis, the others at their base."""
    ratios = {"width": 1.0, "experts": 1.0, "granularity": 1.0, axis: 2.0 ** 10}
    return round(math.log2(m.value(ratios)) / 10, 6)


def _derive(graph, optimizer=ADAM, **assumptions):
    d = derive_for(graph, optimizer, Assumptions(**assumptions))
    return d, parameterize(d, optimizer)


@copied
def _moe_derived(router, optimizer=ADAM):
    """`_derive` of the MoE block with one router activation, once per case."""
    return _derive(moe_block(router), optimizer)


def test_router_rule_is_derived_from_fans_and_records_paper_comparisons():
    """Fixed fan-out is output-like; fan-out growing with fan-in is hidden-like, independent of parameter names."""
    fixed_derivation, fixed_adam = _derive(topk_moe(False), ADAM)
    _, fixed_sgd = _derive(topk_moe(False), SGD)
    _, fixed_topk_adam = _derive(topk_moe(True), ADAM)
    _, fixed_topk_sgd = _derive(topk_moe(True), SGD)
    _, regime_iii_adam = _derive(topk_moe(True, growing_topk=True), ADAM)
    _, regime_iii_sgd = _derive(topk_moe(True, growing_topk=True), SGD)
    one, minus_half, minus_one = Mono(), Mono.of(width=F_(-1, 2)), Mono.of(width=-1)

    assert fixed_adam["gate"].init_std == minus_one and fixed_adam["gate"].multiplier == one
    assert fixed_adam["gate"].lr == minus_one and fixed_adam["gate"].eps == one
    assert fixed_sgd["gate"].lr == minus_one
    assert fixed_topk_adam["gate"].init_std == minus_half
    assert fixed_topk_adam["gate"].multiplier == one
    assert fixed_topk_adam["gate"].lr == minus_one and fixed_topk_adam["gate"].eps == minus_half
    assert fixed_topk_sgd["gate"].lr == minus_half

    # The paper agrees on effective init and epsilon-negligible Adam updates.
    # Exact equivalence requires stored epsilon = multiplier * effective epsilon.
    effective = lambda table, quantity: table[quantity] + table["multiplier"]  # noqa: E731
    assert fixed_adam["gate"].init_std + fixed_adam["gate"].multiplier == effective(
        ref.MUP_MOE_ROUTER_FIXED, "init_std")
    assert fixed_adam["gate"].lr + fixed_adam["gate"].multiplier == effective(
        ref.MUP_MOE_ROUTER_FIXED, "adam_lr")
    unit = parameterize(fixed_derivation, ADAM, UnitInit())["gate"]
    for quantity, field in (("init_std", "init_std"), ("multiplier", "multiplier"), ("adam_lr", "lr")):
        assert getattr(unit, field) == ref.MUP_MOE_ROUTER_FIXED[quantity]
    assert unit.eps == unit.multiplier + fixed_adam["gate"].eps == minus_one

    # MSSP Regime III grows M, K, N and N_e together. Under that assumption all five
    # attributed router rules agree; the former two disagreements came from holding K fixed.
    for adam, sgd, table in (
        (fixed_adam, fixed_sgd, ref.MSSP_ROUTER_REGIME_I),
        (regime_iii_adam, regime_iii_sgd, ref.MSSP_ROUTER_REGIME_III),
    ):
        engine = {"init_std": adam["gate"].init_std, "multiplier": adam["gate"].multiplier,
                  "adam_lr": adam["gate"].lr, "adam_eps": adam["gate"].eps, "sgd_lr": sgd["gate"].lr}
        assert engine == table

    # Complete-μE disagrees when experts are fixed, but agrees on init/LR when they grow with width.
    for adam, disagreements in ((fixed_adam, {"init_std"}), (fixed_topk_adam, set())):
        engine = {"init_std": adam["gate"].init_std, "multiplier": adam["gate"].multiplier, "adam_lr": adam["gate"].lr}
        assert engine.keys() == ref.COMPLETE_MUE_ROUTER.keys()
        for quantity, expected in ref.COMPLETE_MUE_ROUTER.items():
            assert (engine[quantity] != expected) == (quantity in disagreements), quantity


@pytest.mark.parametrize("growing_experts", [False, True])
@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_router_rules_are_independent_of_parameter_names(growing_experts, optimizer):
    names = {"embed": "head", "gate": "expert_up", "expert_up": "gate",
             "expert_down": "embed", "head": "expert_down"}
    _, original = _derive(topk_moe(growing_experts), optimizer)
    _, renamed = _derive(topk_moe(growing_experts, names), optimizer)
    for name, other in names.items():
        for field in ("shape", "init_std", "multiplier", "lr", "eps", "weight_decay",
                      "one_minus_beta1", "one_minus_beta2", "plain_step"):
            assert getattr(original[name], field) == getattr(renamed[other], field), (name, field)


def test_broadcast_backward_sums_the_members_at_init():
    """dx = sum_g W_g^T dy_g: at init the stacked (G out x in) matrix's CLT, independent of the active count."""
    g = Graph()
    d, e, f = g.dim("d"), g.dim("groups", groups=1), g.dim("f")
    y = g.grouped(g.input("x", d), e, f, "W")
    op = y.producer
    sigma, gy = Mono.of(width=F_(-1, 2)), Mono.of(groups=F_(-1, 2))
    p = rules.ParamScales(sigma, None)
    (dx,) = rules.backward(op, [Mono()], gy, p, Mono(), Assumptions(gradient_scale="init"))
    assert dx == sigma + e.size / 2 + gy                     # the group adds G / 2
    op.attrs.update(support_over=e, support=Mono())          # one active member: unchanged at init
    assert rules.backward(op, [Mono()], gy, p, Mono(), Assumptions(gradient_scale="init")) == [dx]


def test_broadcast_backward_grown_part_sums_the_active_members_aligned():
    g = Graph()
    d, e, f = g.dim("d"), g.dim("groups", groups=1), g.dim("f")
    op = g.grouped(g.input("x", d), e, f, "W").producer
    grown, gy = Mono.of(width=-1), Mono()
    p = rules.ParamScales(None, None, grown)
    assert rules.backward(op, [Mono()], gy, p, Mono(), Assumptions()) == [grown + e.size + gy]   # dense: G
    k = Mono.of(groups=F_(1, 2))
    op.attrs.update(support_over=e, support=k)
    assert rules.backward(op, [Mono()], gy, p, Mono(), Assumptions()) == [grown + (k + e.size) / 2 + gy]


def test_batched_backward_does_not_sum_the_members():
    g = Graph()
    d, e, f = g.dim("d", width=1), g.dim("groups", groups=1), g.dim("f", width=1)
    h = g.input("x", (e, d))
    op = g.grouped(h, e, f, "W").producer
    sigma, gy = Mono.of(width=F_(-1, 2)), Mono()
    (dx,) = rules.backward(op, [Mono()], gy, rules.ParamScales(sigma, None), Mono(), Assumptions(gradient_scale="init"))
    assert dx == sigma + f.size / 2 + gy                     # the member's fan-out only


def test_per_head_muon_lr_uses_the_member_shape():
    """A q projection as a group over heads (per-head Muon) is the same function as a linear map, but Muon's derived
    lr is sqrt(fan_out / fan_in) of one head's matrix: sqrt(head_dim / d) instead of sqrt(heads head_dim / d)."""
    def block(grouped: bool):
        g = Graph()
        vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
        heads, head_dim = g.dim("heads", heads=1), g.dim("head_dim", width=1)
        merged = g.dim("merged", width=1, heads=1)
        h = g.linear(g.input("tokens", vocab), d, "embed")
        x = g.norm(h, "ln")
        q = g.grouped(x, heads, head_dim, "W_q") if grouped else g.linear(x, (heads, head_dim), "W_q")
        h = g.add(h, g.linear(g.reshape(g.act(q, "silu", "a"), (merged,), "m"), d, "W_o"), "res")
        g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
        return g
    _, per_head = _derive(block(True), MUON)
    _, full = _derive(block(False), MUON)
    assert per_head["W_q"].lr == Mono()                       # sqrt(head_dim / d): width cancels, heads do not enter
    assert full["W_q"].lr == Mono.of(heads=F_(1, 2))          # sqrt(heads head_dim / d)
    assert per_head["W_q"].init_std == full["W_q"].init_std   # the same function at init


def test_expert_exposure_enters_the_gradients_and_adams_eps():
    """Along the experts axis (N grows, k fixed) each expert sees k / N of the positions: its gradient RMS carries
    (k / N)^(1/2), so Adam's eps does, while its lr and init are a dense FFN's (Adam's update is scale-free)."""
    d, r = _moe_derived("sigmoid")
    for name in ("W_gate", "W_up", "W_down"):
        assert _along(d.params[name].grad, "experts") == -0.5, name
        assert _along(r[name].eps, "experts") == -0.5, name
        assert _along(r[name].lr, "experts") == 0 and _along(r[name].init_std, "experts") == 0, name
    assert _along(d.grad["W_down"], "experts") == -0.5        # the values' gradient: exposure k / N
    assert _along(d.forward["routed"], "experts") == 0 and _along(d.delta["routed"], "experts") == 0


def test_mono_top_requires_and_uses_an_exact_reference_size():
    def graph(top_base_size=None):
        g = Graph()
        experts = g.dim("experts", base_size=8)
        width = g.dim("width")
        x = g.input("x", width)
        scores = g.input("scores", experts, encoding="dense")
        values = g.grouped(x, experts, width, "W")
        routed = g.route(scores, values, experts, Mono(), "routed", top_base_size=top_base_size)
        g.loss(routed)
        return g

    with pytest.raises(ValueError, match="route routed: top_base_size must be a positive integer"):
        graph()
    derivation = derive_for(graph(2), ADAM)
    rendered = parameterize(derivation, ADAM)
    assert rendered["W"].exposure == Exposure(Mono(), Fraction(1, 4))
    data = export_rules(derivation, rendered, optimizer=ADAM, base_sizes={})
    assert data["parameters"]["W"]["exposure"]["constant"] == {"numerator": 1, "denominator": 4}


def test_dim_top_requires_and_uses_exact_reference_sizes():
    def graph(expert_base=8, top_base=2):
        g = Graph()
        experts = g.dim("experts", base_size=expert_base, experts=1)
        top = g.dim("top", base_size=top_base)
        width = g.dim("width")
        values = g.grouped(g.input("x", width), experts, width, "W")
        routed = g.route(g.input("scores", experts, encoding="dense"), values, experts, top, "routed")
        g.loss(routed)
        return g

    rules = parameterize(derive_for(graph(), ADAM), ADAM)
    assert rules["W"].exposure == Exposure(Mono.of(experts=-1), Fraction(1, 4))
    with pytest.raises(ValueError, match="route routed: exact reference size.*experts"):
        graph(expert_base=None)
    with pytest.raises(ValueError, match="route routed: exact reference size.*top"):
        graph(top_base=None)


def _minimal_routed_positions():
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    top = g.dim("top", base_size=2, top=1)
    router_x = g.input("router_x", d, encoding="dense")
    value_x = g.input("value_x", d, encoding="dense")
    scores = g.act(g.linear(router_x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(value_x, experts, d, "expert")
    g.loss(g.route(scores, values, experts, top, "routed"))
    return g


def _op_of(graph, name):
    return next(op for op in graph.ops if op.param is not None and op.param.name == name)


def _signed_mean(positions, q):
    """E[sign-weighted selected observation] for uniform weights: sqrt(2/pi) E[M^-1/2], M = 1 + Binomial(P-1, q)."""
    extra = np.arange(positions)                                     # M - 1 ~ Binomial(P - 1, q)
    return math.sqrt(2 / math.pi) * float(np.sum(binom.pmf(extra, positions - 1, q) / np.sqrt(extra + 1)))


@pytest.mark.parametrize("rates,expected", [
    ({"positions": 1, "top": 0, "experts": 2}, Mono()),
    ({"positions": 1, "top": 1, "experts": 1}, Mono()),
    ({"positions": 2, "top": 0, "experts": 1}, Mono.of(t=1)),
])
@pytest.mark.parametrize("name", ["expert", "router"])
def test_routed_member_effective_positions_has_the_conditional_single_token_regime(rates, expected, name):
    """A routed member's parameters (values and router alike) have P_eff ~ 1 below Pk/N = 1 and ~ Pk/N above it,
    rather than the graph's P."""
    assert _positions(_op_of(_minimal_routed_positions().along(rates), name)) == expected


@pytest.mark.parametrize("rates", [
    {"positions": 1, "top": 0, "experts": 0},
    {"positions": 1, "top": 0, "experts": 1},
    {"positions": 2, "top": 0, "experts": 1},
])
def test_engine_effective_positions_follow_the_exact_conditional_law_asymptotically(rates):
    """The engine's max(0, p + k - n) exponent is the large-T slope of the exact effective count 2/pi / E^2."""
    op = _op_of(_minimal_routed_positions().along(rates), "expert")
    at = {}
    for t in (16.0, 64.0):
        positions, k = round(op.attrs["positions"].value({"t": t})), op.attrs["support"].value({"t": t})
        n = op.attrs["support_over"].size.value({"t": t})
        at[t] = _positions(op).value({"t": t}), 2 / math.pi / _signed_mean(positions, k / n) ** 2
    slope = lambda i: math.log(at[64.0][i] / at[16.0][i]) / math.log(4)    # noqa: E731
    assert slope(1) == pytest.approx(slope(0), abs=0.1)


@pytest.mark.parametrize("positions", [Mono.of(positions=1), Mono()], ids=["growing_positions", "fixed_positions"])
def test_routed_parameters_through_router_dependent_weights_and_nonlinear_paths(positions):
    """The shipped block's router-dependent weights, score activation and gated experts keep the selection on every
    routed parameter's gradient path: each is routed and its rule states the routed conditions it rests on; the
    coherence over a member's M positions only where they grow."""
    block = moe_block("sqrt_softplus", shared_act="softplus", positions=positions)
    rules_by_param = parameterize(derive_for(block, ADAM), ADAM)
    for name in ("W_router", "W_gate", "W_up", "W_down"):
        assert _op_of(block, name).attrs["support_over"] is block.dims["experts"], name
        assert {BALANCED_EXPOSURE, SPREAD_ROUTING} <= set(rules_by_param[name].assumes), name
        assert (ROUTED_SIGN_COHERENCE in rules_by_param[name].assumes) == (positions != Mono()), name
    assert not {ROUTED_SIGN_COHERENCE, BALANCED_EXPOSURE} & set(rules_by_param["W_shared_up"].assumes)


def _router_with(extra):
    """The minimal routed graph whose router logits pass through ``extra(graph, logits, experts)`` before the score;
    ``extra`` may also return a dense term added to the output."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", d, encoding="dense")
    logits, dense = extra(g, g.linear(x, experts, "router"), experts)
    scores = g.act(logits, "sigmoid", "scores")
    routed = g.route(scores, g.grouped(x, experts, d, "expert"), experts, g.dim("top", base_size=2, top=1), "routed")
    g.loss(routed if dense is None else g.add(routed, dense(scores, d), "out"))
    return g


@pytest.mark.parametrize("extra", [
    lambda g, logits, experts: (logits, lambda scores, d: g.linear(scores, d, "readout")),
    lambda g, logits, experts: (g.norm(logits, "mixed", gain=False, over=(experts,)), None),
], ids=["second consumer", "member-mixing norm"])
def test_router_support_needs_every_consumer_and_op_to_keep_the_selection(extra):
    """A score read by a dense readout (or an auxiliary loss), or logits normalised over the members, give the router
    a dense gradient: it is not routed (P_eff and exposure of the graph), while the experts stay routed."""
    graph = _router_with(extra).along({"positions": 1, "experts": 1, "top": 0})
    rules_by_param = parameterize(derive_for(graph, ADAM), ADAM)
    router, expert = _op_of(graph, "router"), _op_of(graph, "expert")
    assert "support_over" not in router.attrs and _positions(router) == Mono.of(t=1)    # the graph's P
    assert rules_by_param["router"].exposure == Exposure()
    assert _positions(expert) == Mono() and rules_by_param["expert"].exposure != Exposure()   # routed count 1


def test_member_vectors_and_detached_reads_keep_routed_support():
    """A member's bias is routed like its matrix (its gradient sums over the positions selecting the member); a
    detached read of the scores passes them no gradient, so the router stays routed."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(x, experts, d, "expert")
    values = g.bias(values, "expert_bias", values.dims)
    routed = g.route(scores, values, experts, g.dim("top", base_size=2, top=1), "routed")
    g.loss(g.add(routed, g.linear(g.stop_gradient(scores, "detached"), d, "readout"), "out"))
    graph = g.along({"positions": 1, "experts": 1, "top": 0})
    derive_for(graph, ADAM)
    for name in ("router", "expert", "expert_bias"):
        assert _op_of(graph, name).attrs["support_over"] is graph.dims["experts"], name


def _reshaped_values(order):
    """A minimal route whose values are a (d, experts) projection regrouped to (experts, d)."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.reshape(g.linear(x, (d, experts), "proj"), (experts, d), "values", order=order)
    g.loss(g.route(scores, values, experts, g.dim("top", base_size=2, top=1), "routed"))
    return g


def test_a_reshape_keeps_the_selection_only_where_it_keeps_the_member_coordinate():
    """A permutation keeps each member's coordinate; a row-major reinterpretation of (d, experts) as (experts, d) mixes
    the members, so the projection's gradient is dense."""
    assert _op_of(_reshaped_values((1, 0)), "proj").attrs["support_over"].name == "experts"
    assert "support_over" not in _op_of(_reshaped_values(None), "proj").attrs


def _locality(build):
    """`Primitive.local_along` of the op ``build(graph, x, experts)`` returns (a (experts, d) input x), along experts."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1)
    x = g.grouped(g.input("x", d, encoding="dense"), experts, d, "expert")
    op, index = build(g, x, experts)
    return of(op).local_along(op, experts, index)


@pytest.mark.parametrize("build,expected", [
    (lambda g, x, e: (g.contract(x, x, x.dims[1], "s").producer, 0), True),       # a query keeps its position
    (lambda g, x, e: (g.contract(x, x, x.dims[1], "s").producer, 1), False),      # a key feeds every query
    (lambda g, x, e: (g.norm(x, "n", over=(x.dims[1],)).producer, 0), True),
    (lambda g, x, e: (g.norm(x, "n", over=x.dims).producer, 0), False),
    (lambda g, x, e: (g.norm(x, "n", over=Reduction.of(g, (Count(Mono.of(batch=1), "batch"), x.dims[1]), "n",
                                                        ((0, 3), 4))).producer, 0), None),
    (lambda g, x, e: (g.linear(x, x.dims[1], "w").producer, 0), False),          # sums over the members
    (lambda g, x, e: (g.rope(x, "r", x.dims[1]).producer, 0), True),
    (lambda g, x, e: (g.residual(g.stream(x, "s", Mono.of(depth=1)), x, "res").producer, 1), True),
    (lambda g, x, e: (g.residual(g.stream(x, "s", Mono.of(depth=1)), x, "res", normalized="step").producer, 1), False),
    (lambda g, x, e: (g.expand(x, (g.dim("n", base_size=2), *x.dims), "copies").producer, 0), True),
    (lambda g, x, e: (g.expand(g.input("y", x.dims[1], encoding="dense"), x.dims, "spread").producer, 0), False),
    (lambda g, x, e: (g.reshape(x, (g.dim("flat", base_size=8 * 1, experts=1, width=1),), "flat").producer, 0), False),
], ids=["contract query", "contract key", "norm over features", "norm over members", "batch statistics",
        "linear over members", "rope", "residual", "normalised residual", "expand kept",
        "expand new", "reshape merging members"])
def test_primitive_locality_declarations(build, expected):
    """Each primitive's declaration: whether a member's selected gradient keeps its support through it (None: not
    determined, rejected on a routed path)."""
    assert _locality(build) is expected


def test_a_member_keeping_flatten_keeps_the_selection():
    """(experts, h, hd) -> (experts, d) with h hd = d keeps every member's coordinate."""
    g = Graph(positions=Mono.of(positions=1))
    d, h, hd = g.dim("d", base_size=8, width=1), g.dim("h", base_size=2, width=1), g.dim("hd", base_size=4)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.reshape(g.grouped(x, experts, (h, hd), "expert"), (experts, d), "values")
    g.loss(g.route(scores, values, experts, g.dim("top", base_size=2, top=1), "routed"))
    assert _op_of(g, "expert").attrs["support_over"] is experts


@pytest.mark.parametrize("read", [lambda g, v, name: v, lambda g, v, name: g.act(v, "silu", name)],
                         ids=["direct", "through an op"])
def test_values_reaching_two_routes_are_rejected(read):
    """Two routes over one group reaching the same values give each member the union of two selections, whose count
    the engine does not derive: rejected rather than read as dense."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    top = g.dim("top", base_size=2, top=1)
    x = g.input("x", d, encoding="dense")
    values = g.grouped(x, experts, d, "expert")
    g.route(g.act(g.linear(x, experts, "router_a"), "sigmoid", "a"), read(g, values, "va"), experts, top, "first")
    with pytest.raises(ValueError, match="carries the selections of routes first and second over experts: the count"):
        g.route(g.act(g.linear(x, experts, "router_b"), "sigmoid", "b"), read(g, values, "vb"), experts, top, "second")


def test_an_undeclared_op_on_a_routed_path_is_rejected(monkeypatch):
    """Whether an op keeps the selection is a primitive rule; an undeclared one fails loudly rather than reading as
    dense."""
    from tensor_engine.primitives.act import Act
    monkeypatch.setattr(Act, "elementwise", False)
    with pytest.raises(ValueError, match="does not determine whether its input 0 keeps route routed.s selection"):
        _minimal_routed_positions()


def test_sparse_routing_changes_adams_expert_lr_below_one_routed_position():
    """Graph P_eff = t gave lr t^-1/2; routed P_eff = 1 gives the maximal-update lr t^-1."""
    graph = _minimal_routed_positions().along({"width": 1, "positions": 1, "experts": 2, "top": 0})
    rules_by_param = parameterize(derive_for(graph, ADAM), ADAM)
    assert rules_by_param["expert"].lr == Mono.of(t=-1)
    assert rules_by_param["expert"].eps == Mono.of(t=-1)


def _measure_sign_coherence(observe, experts, top, positions):
    """Mean of the selected observations times the sign of the summed gradient, and its standard error."""
    trials = 4000
    theta = torch.zeros(trials, experts, dtype=torch.float64, requires_grad=True)
    bias = torch.rand(trials, positions, experts, dtype=torch.float64)
    observed = observe(theta, bias)
    selected = bias.topk(top, dim=-1).indices
    mask = torch.zeros_like(bias, dtype=torch.bool).scatter_(-1, selected, True)
    observations = (observed * theta.grad.sign()[:, None, :])[mask]
    return observations.mean().item(), observations.std().item() / math.sqrt(observations.numel())


def _assert_matches_conditional_law(measured, standard_error, experts, top, positions):
    assert abs(measured - _signed_mean(positions, top / experts)) < 5 * standard_error + 0.003
    assert abs(measured - math.sqrt(2 / math.pi / positions)) > 5 * standard_error     # not the graph's P


@pytest.mark.parametrize("experts,top,positions", [(64, 1, 8), (16, 2, 32), (8, 4, 64)])
def test_routed_effective_positions_matches_measured_sign_coherence(experts, top, positions):
    """With uniform weights the executed route's value gradient obeys the exact count law."""
    torch.manual_seed(1729 + experts + positions)
    x = torch.randn(4000, positions, experts, dtype=torch.float64)

    def observe(theta, bias):
        route(torch.ones_like(bias), (x * theta[:, None, :]).unsqueeze(-1), top, normalize=False,
              bias=bias).sum().backward()
        return x

    measured, error = _measure_sign_coherence(observe, experts, top, positions)
    _assert_matches_conditional_law(measured, error, experts, top, positions)


@pytest.mark.parametrize("experts,top,positions", [(64, 1, 8), (16, 2, 32), (8, 4, 64)])
def test_router_effective_positions_matches_measured_sign_coherence(experts, top, positions):
    """With uniform values the executed route's score gradient obeys the exact count law."""
    torch.manual_seed(2718 + experts + positions)
    values = torch.randn(4000, positions, experts, 1, dtype=torch.float64)

    def observe(theta, bias):
        route(theta[:, None, :].expand(-1, positions, -1), values, top, normalize=False,
              bias=bias).sum().backward()
        return values[..., 0]

    measured, error = _measure_sign_coherence(observe, experts, top, positions)
    _assert_matches_conditional_law(measured, error, experts, top, positions)


COHERENCE_CASES = tuple((branch, uniform) for branch in ("value", "score") for uniform in (False, True))


@cache
def _inverse_coherences(experts, top, positions, seed, cases=COHERENCE_CASES, trials=1600, chunk=100, d=64):
    """{(branch, uniform): (1 / kappa^2, its standard error over chunk replicates)} for one member's sign update in the
    shipped-style executed route: scores sigmoid(x R) of the positions' own inputs select and (normalised) weight the
    members, values silu(x U). ``branch`` "value": a scalar per (position, member) gating the value's pre-activation;
    "score": one gating the router logit. kappa = E[o sign(sum_p o_p)] / rms(o) over the selected (position, member)
    summands o; ``uniform`` keeps the selection but replaces the weights by 1/k (the exact-law case). Every case reads
    the same draws, which a seed fixes."""
    estimates = {case: [] for case in cases}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(trials // chunk):
            x = torch.randn(chunk, positions, d, dtype=torch.float64)
            router = torch.randn(chunk, d, experts, dtype=torch.float64) / math.sqrt(d)
            up = torch.randn(chunk, d, experts, dtype=torch.float64) / math.sqrt(d)
            cotangent = torch.randn(chunk, positions, 1, dtype=torch.float64)    # centred given the position's input
            drawn_logits, pre = x @ router, x @ up
            for branch, uniform in cases:
                theta = torch.ones(chunk, positions, experts, dtype=torch.float64, requires_grad=True)
                logits, bias = drawn_logits, None
                if uniform:     # equal scores (weights 1/k), the same selection imposed through the bias
                    bias = torch.zeros_like(logits).scatter_(-1, logits.topk(top, dim=-1).indices, 1.0)
                    logits = torch.ones_like(logits)
                scores = torch.sigmoid(theta * logits if branch == "score" else logits)
                values = torch.nn.functional.silu(theta * pre if branch == "value" else pre).unsqueeze(-1)
                route(scores, values, top, normalize=True, bias=bias).backward(cotangent)
                o = theta.grad
                selected = o != 0
                coherence = (o * o.sum(1, keepdim=True).sign())[selected].mean() / o[selected].square().mean().sqrt()
                estimates[branch, uniform].append(1 / coherence.item() ** 2)
    return {case: (torch.tensor(values).mean().item(), torch.tensor(values).std().item() / math.sqrt(len(values)))
            for case, values in estimates.items()}


def _inverse_coherence(branch, experts, top, positions, uniform, seed):
    return _inverse_coherences(experts, top, positions, seed)[branch, uniform]


def test_the_shared_draws_give_each_case_its_own_measurement():
    """Cases computed together equal each computed alone (the cache's key is every argument); a changed seed misses."""
    args = (4, 2, 3, 11)
    together = _inverse_coherences(*args, trials=200)
    assert together == {case: _inverse_coherences(*args, cases=(case,), trials=200)[case] for case in COHERENCE_CASES}
    assert _inverse_coherences(*args, trials=200) is together
    assert _inverse_coherences(*args[:3], 12, trials=200) != together


def _slope(low, high, ratio):
    """d log(1/kappa^2) / d log(axis) between two measurements, and its standard error."""
    (a, sa), (b, sb) = low, high
    return math.log(b / a) / math.log(ratio), math.hypot(sa / a, sb / b) / math.log(ratio)


@pytest.mark.parametrize("branch", ["value", "score"])
def test_router_dependent_weights_follow_the_routed_count_exponent(branch):
    """The executed route with router-dependent normalised weights and nonlinear value / score paths: the measured
    effective count has the slopes of the same selection with uniform weights, and is not the graph's P (slopes 1 and
    0). The gap of both to the count's slopes (0.12 along P, -0.98 along N) is open (findings 2026-10-24)."""
    top, ratio = 2, 4
    measured = {}
    for uniform in (False, True):
        along_p = [_inverse_coherence(branch, 64, top, positions, uniform, positions) for positions in (2, 8)]
        along_n = [_inverse_coherence(branch, experts, top, 1024, uniform, experts) for experts in (16, 64)]
        measured[uniform] = {"positions": _slope(*along_p, ratio), "experts": _slope(*along_n, ratio)}
    for axis in ("positions", "experts"):
        (routed, routed_error), (uniform, uniform_error) = measured[False][axis], measured[True][axis]
        assert abs(routed - uniform) < 4 * math.hypot(routed_error, uniform_error), axis
    assert measured[False]["positions"][0] < 0.5 and measured[False]["experts"][0] < -0.5     # not the graph's P


def test_normalised_routing_shrinks_the_routed_output_with_k():
    """Normalised weights are ~1/k each: the routed output at init is k^(-1/2) of a member's (claims.ROUTE_FORWARD)."""
    d, _ = _moe_derived("sigmoid")
    k_axis = moe_block().dims["topk"].size
    assert k_axis == Mono.of(granularity=1)
    # granularity: the members' outputs stay O(1) (the narrow experts' gate / up take the CLT init: the derived share of
    # the stream's change built through their transposes is g^-1/2, not the whole change; under the whole-change-built
    # reading they would start at g^-1/2 and shrink the members' outputs to g^-1), the normalised sum of k = granularity
    # of them by k^(-1/2)
    assert d.forward["W_down"].get("granularity") == 0 and d.forward["routed"].get("granularity") == F_(-1, 2)
    spectral, _ = _derive(moe_block(), propagation=Propagation())
    assert spectral.forward["W_down"].get("granularity") == -1 and spectral.forward["routed"].get("granularity") == F_(-3, 2)


@pytest.mark.parametrize("normalize,alignment,scale", [
    (True, "aligned", Mono()), (True, "independent", Mono.of(topk=F_(1, 2))),
    (False, "aligned", Mono.of(topk=-1)), (False, "independent", Mono.of(topk=F_(-1, 2)))])
def test_derived_route_scale(normalize, alignment, scale):
    """With the route scale left to the engine: when the k selected members' changes add aligned (they are trained by
    the same output gradient), normalised weights need no scale (the change is k (1/k) dv); if they add independently,
    the scale must grow like k^(1/2) (HyperP's SqrtGate, DeepSeek's route_scale ~ sqrt(k) are this choice)."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts = g.dim("experts", base_size=1, topk=1, experts=1)
    topk = g.dim("topk", base_size=1, topk=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    s = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    y = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "relu", "hid"), experts, d, "W_down")
    h = g.add(h, g.route(s, y, experts, topk, "routed", normalize=normalize, scale=None), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    deriv, _ = _derive(g, activation_alignment=alignment)
    assert deriv.factors["routed"] == scale
    assert deriv.delta["routed"] == Mono()


@pytest.mark.parametrize("opt", [ADAM, MUON, HYPERP], ids=lambda o: o.name)
def test_moe_block_derives_and_states_its_assumptions(opt):
    d, _ = _moe_derived("sqrt_softplus", opt)
    names = {s.name for s in d.stated}
    assert {"spread routing weights", "uncorrelated selected members", "selection fixed over a step",
            "balanced exposure", "aligned members"} <= names


# ----- executor ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("opt", [MUON, HYPERP], ids=lambda o: o.name)
def test_the_routers_sampled_rule_avoids_the_products_joint_ray_degeneracy(opt):
    """Under scale-invariant updates the router's per-axis product reads its scores degenerately where width and the
    experts grow together. Its unattained change bound makes the sampled rule unknown rather than nondegenerate."""
    d, _ = _moe_derived("sqrt_softplus", opt)
    sampled = d.params["W_router"].mu
    assert "mu[W_router]" in d.coupled
    router_read = next(read for read in d.reads if read.tensor == "W_router")
    assert d.regimes()[router_read] == "unknown"
    product = Mono.from_dict({axis: sampled.get(axis) for axis in sampled.axes})
    scales = {name: replace(s, mu=product, grown=product) if name == "W_router" else s for name, s in d.scales.items()}
    evaluated = evaluate(d.graph, scales, d.assumptions, d.factors)
    product_reads = {read.tensor: verdict for read, verdict in evaluated.regimes().items()}
    assert product_reads["W_router"] == {"experts": Fraction(1, 2), "width": Fraction(1, 2)}
    assert product_reads["W_gate"] is None       # its attained Theta(1) change keeps it nondegenerate


def test_grouped_matches_per_member_matmuls():
    torch.manual_seed(0)
    w = torch.randn(3, 5, 4)
    x = torch.randn(2, 7, 4)
    y = torch_ops.grouped(x, w, 1, 1, 1, batched=False)
    assert y.shape == (2, 7, 3, 5)
    for gi in range(3):
        assert torch.allclose(y[:, :, gi], x @ w[gi].T, atol=1e-6)
    xb = torch.randn(2, 7, 3, 4)
    yb = grouped_linear(xb, w, batched=True)
    for gi in range(3):
        assert torch.allclose(yb[:, :, gi], xb[:, :, gi] @ w[gi].T, atol=1e-6)


def test_route_matches_a_loop_and_selects_by_the_biased_scores():
    torch.manual_seed(1)
    s = torch.rand(4, 6) + 0.1
    v = torch.randn(4, 6, 3)
    bias = torch.zeros(6)
    bias[0] = 10.0                                           # member 0 is always selected, its weight unchanged
    out = route(s, v, 2, normalize=True, scale=1.5, bias=bias)
    for t in range(4):
        biased = s[t] + bias
        top = biased.topk(2).indices
        w = s[t, top] / s[t, top].sum()
        assert 0 in top.tolist()
        assert torch.allclose(out[t], 1.5 * (w[:, None] * v[t, top]).sum(0), atol=1e-6)
    raw = route(s, v, 2, normalize=False)
    top = s.topk(2, -1).indices
    assert torch.allclose(raw, (s.gather(-1, top)[..., None] * v.gather(1, top[..., None].expand(4, 2, 3))).sum(1))


def test_hash_routing_uses_a_frozen_balanced_token_table():
    table = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]])
    config = HashRouting(table)
    token_ids = torch.tensor([[0, 1], [2, 3]])
    scores = torch.arange(1, 17, dtype=torch.float32).reshape(2, 2, 4)
    values = torch.eye(4).expand(2, 2, 4, 4)
    out = route(scores, values, 2, normalize=False, configuration=config, token_ids=token_ids)
    for index in torch.cartesian_prod(torch.arange(2), torch.arange(2)):
        i, j = index.tolist()
        selected = table[token_ids[i, j]]
        want = (scores[i, j, selected, None] * values[i, j, selected]).sum(0)
        assert torch.equal(out[i, j], want)

    reordered = torch.full_like(scores, 10)
    reordered.scatter_(-1, config.selection(scores, 2, token_ids), 1)
    rerouted = route(reordered, values, 2, normalize=False, configuration=config, token_ids=token_ids)
    selected_coordinates = rerouted.ne(0).nonzero()[:, -1].reshape(2, 2, 2)
    assert torch.equal(selected_coordinates.sort(-1).values, table[token_ids].sort(-1).values)


def test_hash_routing_rejects_nonuniform_structural_exposure():
    with pytest.raises(ValueError, match="exposure k/N"):
        HashRouting([[0], [0], [1]])


def test_hash_routing_rejects_an_empty_token_table():
    with pytest.raises(ValueError, match=r"shape \(tokens, k\)"):
        HashRouting(torch.empty(0, 2, dtype=torch.long))


def test_aux_free_bias_is_nonmutating_by_default_and_updates_explicitly_during_training():
    config = AuxFreeBias(3, step=0.25)
    scores = torch.tensor([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]], requires_grad=True)
    values = torch.eye(3).expand(2, 3, 3)
    first = route(scores, values, 1, normalize=False, configuration=config)
    second = route(scores, values, 1, normalize=False, configuration=config)
    assert torch.equal(first, second)
    assert torch.equal(config.bias, torch.zeros(3))

    out = route(scores, values, 1, normalize=False, configuration=config, update_state=True)
    out.sum().backward()
    assert torch.equal(config.bias, torch.tensor([-0.25, 0.25, 0.25]))
    assert config.bias.requires_grad is False
    assert scores.grad is not None
    with pytest.raises(ValueError, match="not derivable"):
        AuxFreeBias(3, step=None)


@pytest.mark.parametrize("experts", [True, 1.5, 0])
def test_routing_state_rejects_non_integer_expert_counts(experts):
    with pytest.raises(ValueError, match="aux-free routing"):
        AuxFreeBias(experts, step=0.25)
    with pytest.raises(ValueError, match="quantile balancing"):
        QuantileBalancing(experts)


@pytest.mark.parametrize("configuration", [None, AuxFreeBias(3, step=0.25)], ids=["ordinary", "aux-free"])
@pytest.mark.parametrize("k", [0, 4])
def test_route_rejects_invalid_k_before_routing_configuration(configuration, k):
    scores = torch.ones(2, 3)
    values = torch.ones(2, 3, 1)
    with pytest.raises(ValueError, match=r"positive integer.*3 experts"):
        route(scores, values, k, configuration=configuration)


def test_quantile_balancing_executes_the_exact_scale_free_update():
    scores = torch.tensor([[0.9, 0.5, 0.2], [0.8, 0.4, 0.1], [0.7, 0.6, 0.3]])
    values = torch.randn(3, 3, 2)
    config = QuantileBalancing(3)
    route(scores, values, 1, configuration=config, update_state=True)
    cutoff = scores.topk(2, dim=-1).values[:, -1]
    want = -torch.quantile(scores - cutoff[:, None], 2 / 3, dim=0)
    want -= want.mean()
    assert torch.allclose(config.bias, want)


@pytest.mark.parametrize("configuration, k, token_ids", [
    (HashRouting([[0, 1], [2, 3], [0, 2], [1, 3]]), 2, torch.arange(4)),
    (AuxFreeBias(4, step=0.25), 1, None),
    (QuantileBalancing(4), 1, None),
])
def test_routing_configuration_round_trips_as_a_torch_module(configuration, k, token_ids):
    router = RoutingModule(configuration, k, token_ids).eval()
    scores = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
    values = torch.eye(4).expand(4, 4, 4)
    expected = router(scores, values)
    serialized = io.BytesIO()
    torch.save(router, serialized)
    serialized.seek(0)
    restored = torch.load(serialized, weights_only=False)
    assert type(restored.configuration) is type(configuration)
    assert torch.equal(restored(scores, values), expected)


@pytest.mark.parametrize("configuration_type, kwargs", [(AuxFreeBias, {"step": 0.25}), (QuantileBalancing, {})])
def test_routing_module_registers_and_round_trips_balancing_state(configuration_type, kwargs):
    class Router(torch.nn.Module):
        def __init__(self, configuration):
            super().__init__()
            self.configuration = configuration

        def forward(self, scores, values):
            return route(scores, values, 1, configuration=self.configuration, update_state=self.training)

    router = Router(configuration_type(3, **kwargs))
    router.configuration.bias.copy_(torch.tensor([2.0, -1.0, 0.5]))
    buffers = dict(router.named_buffers())
    assert list(buffers) == ["configuration.bias"]
    assert buffers["configuration.bias"] is router.configuration.bias
    state = {name: value.clone() for name, value in router.state_dict().items()}
    restored = Router(configuration_type(3, **kwargs))
    restored.load_state_dict(state)
    assert torch.equal(restored.configuration.bias, router.configuration.bias)
    restored.to(device="cpu", dtype=torch.float64)
    assert restored.configuration.bias.device.type == "cpu"
    assert restored.configuration.bias.dtype == torch.float64


def test_routing_module_registers_and_round_trips_hash_table():
    class Router(torch.nn.Module):
        def __init__(self, table):
            super().__init__()
            self.configuration = HashRouting(table)

    table = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]])
    router = Router(table)
    buffers = dict(router.named_buffers())
    assert list(buffers) == ["configuration.table"]
    assert buffers["configuration.table"] is router.configuration.table
    state = {name: value.clone() for name, value in router.state_dict().items()}
    restored = Router(torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]]))
    restored.load_state_dict(state)
    assert torch.equal(restored.configuration.table, table)
    assert restored.configuration.experts == 4
    restored.to(device="cpu", dtype=torch.float64)
    assert restored.configuration.table.device.type == "cpu"
    assert restored.configuration.table.dtype == torch.long


def test_routing_module_updates_balance_only_in_training_mode():
    class Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.configuration = AuxFreeBias(3, step=0.25)

        def forward(self, scores, values):
            return route(scores, values, 1, configuration=self.configuration, update_state=self.training)

    router = Router()
    scores = torch.tensor([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]])
    values = torch.eye(3).expand(2, 3, 3)
    router.eval()
    assert torch.equal(router(scores, values), router(scores, values))
    assert torch.equal(router.configuration.bias, torch.zeros(3))
    router.train()
    router(scores, values)
    assert torch.equal(router.configuration.bias, torch.tensor([-0.25, 0.25, 0.25]))


@pytest.mark.parametrize("configuration, token_ids", [
    (HashRouting([[0], [1], [2], [3]]), torch.arange(2)),
    (AuxFreeBias(4, step=0.25), None),
    (QuantileBalancing(4), None),
], ids=["hash", "aux-free", "quantile"])
def test_frontend_rejects_routing_configurations_it_cannot_lower(configuration, token_ids):
    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace

    def build(width):
        module = RoutingModule(copy.deepcopy(configuration), 1, token_ids)
        module.width = width
        return module.eval()

    def example(module):
        scores = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
        values = torch.arange(8 * module.width, dtype=torch.float32).reshape(2, 4, module.width)
        return scores, values

    with pytest.raises(FrontendError, match=rf"route.*{type(configuration).__name__} cannot be lowered exactly"):
        trace(build, example, (2, 4), {"scores": "BF", "values": "BFF"})


def test_route_rejects_state_update_without_configuration():
    with pytest.raises(ValueError, match="requires a routing configuration"):
        route(torch.ones(1, 2), torch.ones(1, 2, 1), 1, update_state=True)


def test_values_gradient_carries_the_exposure():
    """The values' gradient is c w_e g on the k selected members and 0 elsewhere: its RMS over the members is
    (k / N)^(1/2) of a dense member's (claims.ROUTE_BACKWARD_VALUES), exactly k of N entries per position."""
    torch.manual_seed(2)
    rms = {}
    for n in (4, 16):
        s = (torch.rand(3000, n) + 0.5).requires_grad_()
        v = torch.randn(3000, n, 8, requires_grad=True)
        out = route(s, v, 2)
        out.backward(torch.randn_like(out))
        assert ((v.grad != 0).any(-1).sum(-1) == 2).all()
        rms[n] = v.grad.pow(2).mean().sqrt().item()
    assert math.isclose(rms[16] / rms[4], 0.5, rel_tol=0.05)


def _muon_group(param, rows_ndim=1, group_ndim=1, sphere=False):
    from tensor_engine.torch_optim import EngineOptimizer
    return EngineOptimizer([{"betas": (0.9, 0.99), "params": [param], "lr": 0.1, "transform": MUON.transform,
                             "out_ndim": rows_ndim,
                             "group_ndim": group_ndim, "sphere": sphere, "per": "matrix", "step": "normalized",
                             "eps": 1e-7}], momentum=0.0)


def test_muon_orthogonalises_each_member():
    from tensor_engine.newton_schulz import orthogonalise
    torch.manual_seed(3)
    p = torch.nn.Parameter(torch.randn(3, 6, 4))
    p.grad = torch.randn(3, 6, 4)
    before = p.detach().clone()
    _muon_group(p).step()
    for gi in range(3):
        want = before[gi] - 0.1 * orthogonalise(p.grad[gi], eps=1e-7)
        assert torch.allclose(p[gi], want, atol=1e-5)
    # one matrix of the stacked shape would mix the members: a different update
    whole = orthogonalise(p.grad.reshape(18, 4), eps=1e-7).reshape(3, 6, 4)
    assert not torch.allclose(before - 0.1 * whole, p.detach(), atol=1e-3)


def test_a_sphere_is_per_member():
    torch.manual_seed(4)
    p = torch.nn.Parameter(torch.randn(3, 6, 4) * torch.tensor([0.5, 1.0, 2.0])[:, None, None])
    radii = p.detach().flatten(1).norm(dim=1)
    opt = _muon_group(p, sphere=True)
    for _ in range(3):
        p.grad = torch.randn_like(p)
        opt.step()
    assert torch.allclose(p.detach().flatten(1).norm(dim=1), radii, rtol=1e-5)


# ----- frontend ----------------------------------------------------------------------------------------------------

class MoE(nn.Module):
    """A pre-norm MoE block in plain torch: router -> sigmoid, sqrt(softplus) or softmax over the experts -> top-k route
    over SwiGLU experts (grouped_linear), plus a shared expert, into a residual add."""

    def __init__(self, width=32, experts=4, k=2, router="sigmoid", vocab=64, normalize=True):
        super().__init__()
        d, ff = width, width
        self.embed = nn.Embedding(vocab, d)
        self.norm = nn.RMSNorm(d)
        self.router = nn.Linear(d, experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(experts, ff, d) / d ** 0.5)
        self.w_up = nn.Parameter(torch.randn(experts, ff, d) / d ** 0.5)
        self.w_down = nn.Parameter(torch.randn(experts, d, ff) / ff ** 0.5)
        self.register_buffer("balance", torch.zeros(experts))
        self.shared_up = nn.Linear(d, ff, bias=False)
        self.shared_down = nn.Linear(ff, d, bias=False)
        self.norm_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.k, self.router_act, self.normalize = k, router, normalize

    def forward(self, idx):
        h = self.embed(idx)
        x = self.norm(h)
        logits = self.router(x)
        if self.router_act == "softmax":
            scores = logits.softmax(-1)
        else:
            scores = torch.sigmoid(logits) if self.router_act == "sigmoid" else sqrt_softplus(logits)
        hidden = F.silu(grouped_linear(x, self.w_gate)) * grouped_linear(x, self.w_up)
        values = grouped_linear(hidden, self.w_down, batched=True)
        out = route(scores, values, self.k, normalize=self.normalize, scale=1.5, bias=self.balance)
        out = out + self.shared_down(F.silu(self.shared_up(x)))
        return self.head(self.norm_f(h + out))


def _trace(router, normalize=True):
    from tensor_engine.frontend import trace
    return trace(lambda width, experts: MoE(width, experts, router=router, normalize=normalize),
                 lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "experts": (4, 8)})


@pytest.mark.parametrize("router", ["sigmoid", "sqrt_softplus"])
def test_an_nn_module_moe_traces_along_width_and_experts(router):
    t = _trace(router)
    kinds = [op.kind for op in t.graph.ops]
    assert kinds.count("grouped") == 3 and kinds.count("route") == 1
    route_op = next(op for op in t.graph.ops if op.kind == "route")
    assert route_op.attrs["base_scale"] == 1.5 and route_op.inputs[0].dims[0].size == Mono.of(experts=1)
    assert any(op.kind == "act" and op.attrs["fn"] == router for op in t.graph.ops)
    for opt in (ADAM, MUON, HYPERP):
        d = derive_for(t.graph, opt)
        assert not d.issues, (opt.name, d.issues)
    rules_ = parameterize(derive_for(t.graph, ADAM), ADAM)
    assert rules_["w_down"].eps.get("experts") == F_(-1, 2)


COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay")


@pytest.mark.parametrize("normalize", [True, False])
def test_a_softmax_router_traces_as_a_softmax_over_the_experts(normalize):
    """probs = softmax(router(x)) over the experts feeds the route (Mixtral renormalises the selected k; Qwen3-MoE
    does not at transformers' default norm_topk_prob=False): renormalised, the softmax's 1/N cancels and every
    parameter's coefficients are the sigmoid router's under Adam, Muon and SGD (the router keeps its routed support
    through the softmax, `FeatureSoftmax.local_along`); read raw, the routed output and every expert's gradient carry
    it."""
    t = _trace("softmax", normalize)
    softmax = next(op for op in t.graph.ops if op.kind == "feature_softmax")
    route_op = next(op for op in t.graph.ops if op.kind == "route")
    assert route_op.inputs[0] is softmax.output and softmax.attrs["over"].size == Mono.of(experts=1)
    sigmoid = _trace("sigmoid").graph
    for opt in (ADAM, MUON, SGD):
        d = derive_for(t.graph, opt)
        assert not d.issues, (opt.name, d.issues)
        rules_, reference = parameterize(d, opt), parameterize(derive_for(sigmoid, opt), opt)
        assert set(rules_) == {name for name, _ in MoE().named_parameters()}
        differ = {(name, c) for name in rules_ for c in COEFFICIENTS
                  if getattr(rules_[name], c) != getattr(reference[name], c)}
        assert bool(differ) != normalize, (opt.name, sorted(differ))
    d = derive_for(t.graph, ADAM)
    assert _along(d.forward[route_op.output.name], "experts") == (0 if normalize else -1)
    assert parameterize(d, ADAM)["w_down"].eps.get("experts") == (F_(-1, 2) if normalize else F_(-3, 2))


def test_traced_param_groups_step_each_member():
    from tensor_engine.torch_optim import EngineOptimizer
    t = _trace("sigmoid")
    model = MoE(32, 4)
    d = derive_for(t.graph, MUON)
    groups = t.param_groups(model, parameterize(d, MUON), {"width": 32, "experts": 4}, 1e-2, 1e-8, optimizer=MUON,
                            base_betas=(0.9, 0.99))
    by_name = {g["name"]: g for g in groups}
    assert by_name["w_gate"]["group_ndim"] == 1 and by_name["w_gate"]["out_ndim"] == 1
    assert by_name["router.weight"]["group_ndim"] == 0
    opt = EngineOptimizer(groups)
    loss = F.cross_entropy(model(torch.randint(0, 64, (2, 8))).flatten(0, 1), torch.randint(0, 64, (16,)))
    loss.backward()
    before = model.w_gate.detach().clone()
    opt.step()
    assert not torch.allclose(before, model.w_gate.detach())


# ----- routes held fixed through measured passes -------------------------------------------------------------------

UP, DOWN = torch.tensor([[0.0, 1.0, 2.0]]), torch.tensor([[2.0, 1.0, 0.5]])


@pytest.mark.parametrize("configuration", [None, AuxFreeBias(3, step=0.25)], ids=["ordinary", "configured"])
def test_held_selection_replays_a_routes_first_draw(configuration):
    from tensor_engine.validate import HeldSelection
    values = torch.eye(3).expand(1, 3, 3)

    def routed(scores):
        return route(scores, values, 1, normalize=False, configuration=configuration)

    with HeldSelection() as held:
        routed(UP)
        held.rewind()
        assert torch.equal(routed(DOWN), torch.tensor([[0.0, 0.0, 0.5]]))     # member 2 again (DOWN picks 0 afresh)
    assert torch.equal(routed(DOWN), torch.tensor([[2.0, 0.0, 0.0]]))


def test_module_conformance_holds_each_route_selection_fixed_through_the_measured_step(monkeypatch):
    from tensor_engine.frontend import trace
    from tensor_engine.validate import HeldSelection, module_conformance
    example = lambda m: (torch.randint(0, 64, (2, 8)),)  # noqa: E731
    build = lambda width: MoE(width)  # noqa: E731
    traced = trace(build, example, None, {"idx": "BT"}, axes={"width": (32, 64)})
    derivation = derive_for(traced.graph, ADAM)
    draws = []
    mask = HeldSelection.mask

    def spy(self, draw):
        used = mask(self, draw)
        draws.append((used, draw()))                                # (the selection used, the one drawn afresh)
        return used

    monkeypatch.setattr(HeldSelection, "mask", spy)
    module_conformance(build, example, traced, derivation, parameterize(derivation, ADAM), ADAM, seeds=1)
    assert len(draws) == 3 * 3                                      # probe, step, after for each of three ratios
    moved = False
    for probe, step, after in (draws[i:i + 3] for i in range(0, len(draws), 3)):
        assert (step[0] == probe[0]).all() and (after[0] == probe[0]).all()
        moved |= bool((step[1] != probe[0]).any() or (after[1] != probe[0]).any())
    assert moved, "no selection moved: the test would not tell holding from redrawing"


# ----- conformance along granularity --------------------------------------------------------------------------------

def _routed(checks, name="routed"):
    (check,) = [c for c in checks if (c.quantity, c.name) == ("delta", name)]
    return check


def _top(graph, axis: str) -> Fraction:
    """How the route's k grows along ``axis``: the aligned and sqrt(k) readings of its member sum differ by top/2."""
    return next(op for op in graph.ops if op.kind == "route").attrs["top"].get(axis)


def _engine(graph, optimizer, axis: str, name: str = "routed", **assumptions) -> float:
    """The derivation's exponent of tensor ``name``'s change along ``axis``."""
    return _along(derive_for(graph, optimizer, Assumptions(**assumptions)).delta[name], axis)


def _scores_frozen(graph):
    graph.freeze("embed", "ln", "W_router")
    return graph


def test_granularity_conformance():
    """Fine-grained experts (N and k grow, each expert's hidden width shrinks): forward scales, gradients, parameter
    gradients and the changes conform with Adam, except the routed output's change (pre-asymptotic,
    `route.MOE_EXPECTED`): the engine's exponent is the router's own descent (k^0), and at k = 2-8 the members' term,
    the derivation's routed change with the scores frozen, dominates the measurement.

    Under the whole-change-built reading the changes did not: it started the
    experts' hidden activations at granularity^(-1/2) (the spectral init of a narrowing matrix), so the second-order term
    d(gate) d(up) bounded the glu's change, which a first step at a small lr does not reach (glu engine 0, measured -0.64;
    W_down -0.76). The derived reading gives the narrow experts the CLT init, their built share of the stream's change being
    g^-1/2 (`provenance.derive_propagation`), and the glu's change measures +0.02 against the engine's 0."""
    from tensor_engine.validate import conformance, expected_quantities, measured
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    checks = conformance(graph, ADAM, "granularity", ratios=(1, 2, 4), base=MOE_BASE, batch=2, seq=16, seeds=3,
                         gradient_scale="init")
    # the router's scores: measured 0.3 above the engine (0.23 before the share was derived), as in the route case
    # (`route.MOE_EXPECTED`)
    along = {key[1:] for key, _ in MOE_EXPECTED if key[0] == "granularity"}
    known = {("param", "W_router"), ("param", "ln_f"), ("grad", "W_router"), ("grad", "scores")} | along
    off = [str(c) for c in checks if c.exceeds(0.25) and (c.quantity, c.name) not in known]
    assert measured(checks) == expected_quantities(graph)
    assert off == []
    assert sum(c.quantity == "delta" for c in checks) > 10
    routed = _routed(checks)
    members = _engine(_scores_frozen(moe_block("sqrt_softplus", shared_act="softplus")), ADAM, "granularity")
    assert ("delta", "routed") in along and routed.exceeds(0.25) and abs(routed.measured - members) <= 0.25, routed


def test_granularity_conformance_scores_frozen():
    """With the scores fixed (embedding, norm and router frozen) the routed change is the members' term alone: their
    coherent parts shrink as k^-1/2 (a narrowing expert's update and built parts) and their own parts (the local
    channel: CLT actions and sign fluctuations) add as an uncorrelated sum (`Route.delta`); the aligned reading of the
    member sum (top/2 above) is excluded."""
    from tensor_engine.validate import conformance
    graph = _scores_frozen(moe_block("sqrt_softplus", shared_act="softplus"))
    checks = conformance(graph, ADAM, "granularity", ratios=(1, 2, 4), base=MOE_BASE, batch=2, seq=16, seeds=3,
                         gradient_scale="init")
    routed = _routed(checks)
    assert not routed.exceeds(0.25) and abs(routed.measured - (routed.engine + _top(graph, "granularity") / 2)) > 0.25
    assert [str(c) for c in checks if c.quantity == "delta" and c.exceeds(0.25)] == []


def _down_projection_block(inputs: str) -> Graph:
    """A routed down projection of a member-private hidden (``inputs`` "private": each member's own silu(W_u x)), of a
    shared input drawn from SIGN_UPDATE_COHERENCE's law ("iid": dense i.i.d. Gaussian, positions independent) or of
    one hidden all members share, off that law ("tokens": silu(W_u x) of an embedded token, so tokens repeat and the
    frozen W_u correlates the hidden's coordinates). The scores are a fixed i.i.d. input ("tokens": the router's of
    the same stream), so the routed change is the members' term."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    experts = g.dim("experts", base_size=1, experts=1, granularity=1)
    topk = g.dim("topk", base_size=1, granularity=1)
    if inputs == "tokens":
        h = g.linear(g.input("tokens", vocab), d, "embed")
        x = g.norm(h, "ln")
        scores = g.act(g.linear(x, experts, "W_router"), "sqrt_softplus", "scores")
        u = g.act(g.linear(x, ff, "W_u"), "silu", "u")
        g.freeze("embed", "ln", "W_router", "W_u")
    else:
        h = x = g.input("x", d, encoding="dense")
        scores = g.act(g.input("logits", experts, encoding="dense"), "sqrt_softplus", "scores")
        if inputs == "private":
            u = g.act(g.grouped(g.norm(x, "ln"), experts, ff, "W_u"), "silu", "u")
            g.freeze("ln", "W_u")
        else:
            u = g.input("u", ff, encoding="dense")
    h = g.add(h, g.route(scores, g.grouped(u, experts, d, "W_down"), experts, topk, "routed"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def _shared_input_moment(k: int, members: int, n: int, positions: int) -> float:
    """E[(sum_e w_e x . sign(G_e))^2] / n over k equal-weight members on one shared input of fan-in n
    (findings 2026-10-31): SIGN_UPDATE_COHERENCE's model per member, the members' R jointly Gaussian with correlation
    r = (k-1) / (N-1) (the positions they share), first order in q = E[1/M], M = 1 + Binomial(P - 1, k / N)."""
    extra = np.arange(positions)
    q = float(np.sum(binom.pmf(extra, positions - 1, k / members) / (extra + 1)))
    r = (k - 1) / (members - 1)
    rho = 2 / math.pi * (math.asin(r) + 3 * q * math.sqrt((1 - r) / (1 + r)))     # Sheppard, plus the own position
    return 2 / math.pi * (n - 1) * q + 1 / k + (1 - 1 / k) * rho


def test_member_private_input_is_structural():
    """The members' own fluctuations are uncorrelated only on a member-private input (`route.member_private`): a
    member-private matrix use's output, through ops local along the group; an input the members share (no group dim, or
    a broadcast) is not. The values' CLT action needs only member-private rows (``member_values``)."""
    from tests.rulecheck_differential_shared import route_graph
    flags = lambda g: {op.output.name: op.attrs["private_input"] for op in g.ops if "support_over" in op.attrs}  # noqa: E731
    assert flags(moe_block()) == {"W_router": False, "W_gate": False, "W_up": False, "W_down": True}
    g = route_graph()
    (r,) = [op for op in g.ops if op.kind == "route"]
    assert flags(g) == {"W_scores": False, "W_values": False} and r.attrs["member_values"]
    assert {kind: flags(_down_projection_block(kind))["W_down"] for kind in ("private", "iid", "tokens")} == {
        "private": True, "iid": False, "tokens": False}


@pytest.mark.parametrize("inputs, experts", [("private", 4), ("iid", 4), ("iid", 16), ("tokens", 4)],
                         ids=["private", "shared-half", "shared-eighth", "off-law"])
def test_granularity_conformance_member_input(inputs, experts):
    """The members' sign fluctuations add as sqrt(k) on a member-private input, so the routed change conforms and the
    aligned reading (top/2 above) is excluded. On a shared input they correlate through the positions the members
    share: (2/pi) arcsin((k-1)/(N-1)) per pair, fixed along granularity, so the engine's aligned reading is the exponent
    and `_shared_input_moment` the finite-k approach: since the lr makes lr^2 n constant, the slope is the engine's plus
    half the moment's log slope, within three standard errors of the slope (24 seeds; the router's unequal weights,
    k sum w^2 = 1.03, move it by about 0.006, below one). Off the claim's law (``tokens``: 64 tokens repeat over 256
    positions and the frozen W_u correlates the hidden's coordinates) the closed form does not apply: the slope lies
    between the sqrt(k) reading and the engine's aligned one, each within three standard errors."""
    from tensor_engine.validate import conformance
    base = {"vocab": 64, "d_model": 32, "ff": 64, "experts": experts, "topk": 2}
    ratios = (4, 8, 16)
    graph = _down_projection_block(inputs)
    checks = conformance(graph, ADAM, "granularity", ratios=ratios, base=base, batch=16, seq=16,
                         seeds=6 if inputs == "private" else 24, gradient_scale="init")
    routed, top = _routed(checks), _top(graph, "granularity")
    if inputs == "private":
        assert not routed.exceeds(0.25) and abs(routed.measured - (routed.engine + top / 2)) > 0.25, routed
    elif inputs == "tokens":
        assert routed.engine - top / 2 - 3 * routed.se <= routed.measured <= routed.engine + 3 * routed.se, routed
    else:
        moments = [_shared_input_moment(2 * r, experts * r, base["ff"] // r, 16 * 16) for r in ratios]
        predicted = routed.engine + 0.5 * float(np.polyfit(np.log(ratios), np.log(moments), 1)[0])
        assert abs(routed.measured - predicted) <= 3 * routed.se, (routed, predicted)


@pytest.mark.parametrize("normalize", [True, False])
def test_routed_weights_change_along_width_and_granularity(normalize):
    """Only the router trains (members, shared expert, embedding and norm frozen), so the routed change is the weights'
    change sum_e dw_e (v_e - u). At the init reading (<g, v_e - u> a CLT sum over the D value coordinates) its part
    along the output gradient is D^-1/2 of a member's term and the rest adds as sqrt(k) (`Route.delta`): normalised,
    along width x granularity (D and k grow together) the change conforms and the training reading's aligned one (the
    derivation under `gradient_scale="training"`) is excluded; unnormalised weights grow with k, the router's lr
    follows and both readings agree. SGD and Muon: the next test."""
    checks = _router_only_conformance(ADAM, normalize, seeds=3)
    routed = _routed(checks)
    aligned = _engine(_router_only(normalize), ADAM, "t")
    assert not routed.exceeds(0.25), routed
    assert (aligned != routed.engine) == normalize, aligned
    if normalize:
        assert abs(routed.measured - aligned) > 0.25, (routed, aligned)


def _router_only(normalize: bool) -> Graph:
    """The router-only MoE block along width x granularity jointly (axis "t")."""
    graph = moe_block("sqrt_softplus", shared_act="softplus", normalize=normalize)
    graph.freeze("embed", "ln", "W_gate", "W_up", "W_down", "W_shared_up", "W_shared_down")
    return graph.along({"width": Fraction(1), "granularity": Fraction(1)}, axis="t")


def _router_only_conformance(optimizer, normalize: bool, seeds: int, base=MOE_BASE, batch=2, seq=16):
    """`_router_only` measured at the init reading."""
    from tensor_engine.validate import conformance
    return conformance(_router_only(normalize), optimizer, "t", ratios=(1, 2, 4), base=base, batch=batch, seq=seq,
                       seeds=seeds, gradient_scale="init", assumptions=Assumptions(gradient_scale="init"))


def _routed_and_scores(checks):
    return _routed(checks), _routed(checks, "scores")


@functools.lru_cache(maxsize=None)
def _router_only_derivation(optimizer, normalize: bool):
    return derive_for(_router_only(normalize), optimizer, Assumptions(gradient_scale="init"))


def _row_space_share(derivation) -> bool:
    """Whether the router's capture reading states `ROW_SPACE_SHARE` (a flat update's)."""
    capture = derivation.capture.get("W_router")
    return capture is not None and ROW_SPACE_SHARE in capture.own.stated


def _factor_slope(factor, ratios) -> float:
    return float(np.polyfit(np.log(ratios), np.log(factor), 1)[0])


def _sizes(graph, base: dict, name: str, axis: str, ratios):
    return np.array([base[name] * t ** float(graph.dims[name].size.get(axis)) for t in ratios])


def _centering_rise(graph, optimizer, axis: str, base: dict, ratios) -> float:
    """`SELECTED_MEAN_CENTERING`'s rise: (k - 1) / k of a member's square, to the power (1 + degree) / 2 (degree: the
    update's homogeneity in the gradient)."""
    k = _sizes(graph, base, "topk", axis, ratios)
    return _factor_slope(((k - 1) / k) ** ((1 + sum(optimizer.transform.output_homogeneity)) / 2), ratios)


def _row_space_rise(graph, axis: str, base: dict, positions: int, ratios) -> float:
    """`ROW_SPACE_SHARE`'s rise: (r / s)^1/2, rank r = min(P, d, N) of the router's flat update against the
    s = min(P, d) directions its P inputs per step span."""
    d, n = (_sizes(graph, base, name, axis, ratios) for name in ("d_model", "experts"))
    return _factor_slope(np.sqrt(np.minimum(np.minimum(positions, d), n) / np.minimum(positions, d)), ratios)


def _stated_rise(graph, derivation, optimizer, axis: str, base: dict, positions: int, ratios=(1, 2, 4)) -> float:
    """The most the stated finite-size factors raise the router's change's slope along ``axis`` at these sizes (sizes
    from the graph's dims): the centering where the derivation states it, the row-space share where the router's
    capture states it."""
    centering = SELECTED_MEAN_CENTERING in derivation.stated
    return ((_centering_rise(graph, optimizer, axis, base, ratios) if centering else 0)
            + (_row_space_rise(graph, axis, base, positions, ratios) if _row_space_share(derivation) else 0))


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_routed_weights_factor(optimizer):
    """At the base (k = 2, N = 4, 32 positions; router-only, normalised, along width x granularity, 12 seeds) the
    routed change and the scores' rise toward the rules from below by the same weights' factor under all three (their
    errors within the conformance tolerance of each other), by no more than the stated finite-size factors allow
    (`_stated_rise`: the selected-mean centering and, under Muon, the router update's row-space share). Muon's scores
    need the row-space share: they rise more than the centering alone allows. The next test removes both factors."""
    routed, scores = _routed_and_scores(_router_only_conformance(optimizer, True, seeds=12))
    graph, derivation = _router_only(True), _router_only_derivation(optimizer, True)
    rise = _stated_rise(graph, derivation, optimizer, "t", MOE_BASE, 2 * 16)
    assert abs(routed.error - scores.error) < 0.25, (routed, scores)
    assert routed.error <= rise + 3 * routed.se and scores.error <= rise + 3 * scores.se, (routed, scores, rise)
    if optimizer is MUON:
        centering = _centering_rise(graph, MUON, "t", MOE_BASE, (1, 2, 4))
        assert scores.error > centering + 3 * scores.se, (scores, centering)
    else:
        assert not scores.exceeds(0.25), scores


PAST_FACTORS_BASE = {**MOE_BASE, "experts": 16, "topk": 8}


def _past_factors_conformance(optimizer, positions: int, seeds: int, normalize: bool = True):
    """`_router_only` at k_base = 8 (N_base = 16), ``positions`` positions per step."""
    return _routed_and_scores(_router_only_conformance(optimizer, normalize, seeds=seeds, base=PAST_FACTORS_BASE,
                                                       batch=1, seq=positions))



@pytest.mark.parametrize("optimizer, seeds", [(ADAM, 12), (SGD, 128), (MUON, 48)], ids=["adam", "sgd", "muon"])
def test_routed_change_conforms_past_its_finite_size_factors(optimizer, seeds):
    """With k_base = 8 (centering 7/8 -> 31/32) and 4 positions per step (at most 4 distinct inputs, below N_base = 16:
    Muon's row-space share is 1) the routed change and the scores' conform under all three: each error lies between
    three standard errors below 0 and three above the remaining stated rise (`_stated_rise`). ``seeds`` is the fewest
    giving a standard error that separates the errors from the conformance tolerance (SGD's gradient-linear step is
    the noisiest). The derivation states the centering for normalised weights only. More positions break Muon's
    conformance: the next test."""
    routed, scores = _past_factors_conformance(optimizer, positions=4, seeds=seeds)
    derivations = {normalize: _router_only_derivation(optimizer, normalize) for normalize in (True, False)}
    rise = _stated_rise(_router_only(True), derivations[True], optimizer, "t", PAST_FACTORS_BASE, 4)
    for c in (routed, scores):
        assert -3 * c.se <= c.error <= rise + 3 * c.se, (c, rise)
    assert {n: SELECTED_MEAN_CENTERING in d.stated for n, d in derivations.items()} == {True: True, False: False}
    assert _row_space_share(derivations[True]) == (optimizer is MUON)


@pytest.mark.parametrize("normalize", [True, False], ids=["normalised", "unnormalised"])
def test_muon_routed_change_exceeds_the_rule_past_both_stated_factors(normalize):
    """Past the two stated factors Muon's routed change still sits above the rule at 16 positions per step (k_base = 8,
    N_base = 16; 64 seeds): its error exceeds the stated rise (`_stated_rise`: the centering where normalised, no
    row-space share at 16 positions) by more than three standard errors, normalised or not, while the scores conform.
    The unnormalised weights have no centering and show the same rise, so it is not the centering factor: the
    derivation states it for every flat update of a routed use (`ROUTED_FLAT_RISE`)."""
    routed, scores = _past_factors_conformance(MUON, 16, seeds=64, normalize=normalize)
    derivation = _router_only_derivation(MUON, normalize)
    rise = _stated_rise(_router_only(normalize), derivation, MUON, "t", PAST_FACTORS_BASE, 16)
    assert routed.error > rise + 3 * routed.se and not scores.exceeds(0.25), (routed, scores, rise)
    assert _row_space_share(derivation) and (SELECTED_MEAN_CENTERING in derivation.stated) == normalize
    assert ROUTED_FLAT_RISE in derivation.stated
    assert ROUTED_FLAT_RISE not in _router_only_derivation(ADAM, normalize).stated


def test_granularity_conformance_muon():
    """Muon along granularity, except the listed quantities.
    The listed router entries (parameter, gradients) are the pre-asymptotic score normaliser of `route.MOE_EXPECTED`;
    the router's change and the scores' rise above the engine (`route.MOE_EXPECTED` ("delta", "W_router")) by more than
    three standard errors and no more than the stated factors allow (`_stated_rise`: the row-space share, N = fan_out
    growing toward the 32 inputs per step, and the selected-mean centering). The experts' changes (gate, glu, W_down)
    and everything downstream of them (routed, moe, res) measure 0.3-1.0 below the engine's exponent 0, identically on
    master and at 8x the positions per step (so not the rank regime): an open Muon deviation along granularity, not
    covered by the theory; routed also carries the members' term read aligned under Muon (no coherent / fluctuation
    split of a flat update: with the scores frozen it measures -0.54 for the engine's 0, findings 2026-10-31) and the
    Adam test's pre-asymptotic weights' term."""
    from tensor_engine.validate import conformance, expected_quantities, measured
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    checks = conformance(graph, MUON, "granularity", ratios=(1, 2, 4), base=MOE_BASE, batch=2, seq=16, seeds=3,
                         gradient_scale="init")
    known = {("param", "W_router"), ("param", "ln_f"), ("grad", "W_router"), ("grad", "scores"),
             ("delta", "gate"), ("delta", "glu"), ("delta", "W_down"), ("delta", "routed"), ("delta", "moe"),
             ("delta", "res"), ("delta", "W_router"), ("delta", "scores")}
    off = [str(c) for c in checks if c.exceeds(0.25) and (c.quantity, c.name) not in known]
    assert measured(checks) == expected_quantities(graph)
    assert off == []
    assert sum(c.quantity == "delta" and not c.exceeds(0.25) for c in checks) > 5
    ray = graph.along({"granularity": Fraction(1)}, axis="granularity")     # capture is read on one ray
    rise = _stated_rise(ray, derive_for(ray, MUON), MUON, "granularity", MOE_BASE, 2 * 16)
    rising = [_routed(checks, name) for name in ("W_router", "scores")]
    assert all(3 * c.se < c.error <= rise + 3 * c.se for c in rising), (rising, rise)


# ----- router-score activations -------------------------------------------------------------------------------------

@pytest.mark.parametrize("fn", ["softplus", "sqrt_softplus"])
def test_router_score_activations(fn):
    import numpy as np
    from tensor_engine.activations import resolve
    a = ACTIVATIONS[fn]
    x = torch.linspace(-6, 6, 101, dtype=torch.float64)
    assert np.allclose(resolve(a.torch)(x).numpy(), a.numpy(x.numpy()), atol=1e-12)
    assert a.forward_claim == "ACT_SOFTPLUS_FORWARD" and a.lipschitz_claim == "ACT_SOFTPLUS_LIPSCHITZ"
    assert a.backward_claim == "ACT_SOFTPLUS_BACKWARD" and not a.odd and not a.zero_at_zero
    # Lipschitz constants 1 and 1/2 (claims.ACT_SOFTPLUS_LIPSCHITZ), numerically
    xs = torch.linspace(-8, 8, 2001, dtype=torch.float64, requires_grad=True)
    (dy,) = torch.autograd.grad(resolve(a.torch)(xs).sum(), xs)
    assert dy.min() > 0 and dy.max() <= (1.0 if fn == "softplus" else 0.5) + 1e-12
    g = Graph()
    h = g.act(g.input("x", g.dim("d", width=1), encoding="dense"), fn, "h")
    op = h.producer
    assert rules.forward(op, [Mono()], None, _Ctx()) == [Mono()]
    assert rules.backward(op, [Mono()], Mono.of(width=-1), None, None, Assumptions()) == [Mono.of(width=-1)]


class _Ctx:
    assumptions = Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


@pytest.mark.parametrize("table", [[[0.9], [1.1]], [[True], [False]]])
def test_hash_routing_rejects_non_integer_tables(table):
    with pytest.raises(ValueError, match="integer expert indices"):
        HashRouting(table)


@pytest.mark.parametrize("token_ids", [torch.tensor([[0.9, 1.1]]), torch.tensor([[True, False]])])
def test_hash_routing_rejects_non_integer_token_ids(token_ids):
    config = HashRouting([[0], [1]])
    with pytest.raises(ValueError, match="token_ids must be integer"):
        config.selection(torch.zeros(1, 2, 2), 1, token_ids)


def test_a_parameter_used_with_different_exposures_is_rejected():
    g = Graph()
    width = g.dim("width")
    h = g.linear(g.input("x", width), width, "W")
    g.loss(g.linear(h, width, "V", shared="W"))
    op = g.ops[-2]
    op.attrs.update(support_over=g.dim("experts", experts=1), support=Mono(), exposure_scale=Mono.of(experts=-1),
                    exposure_constant=Fraction(1, 2))
    with pytest.raises(ValueError, match="W: parameter uses have different data exposures"):
        parameterize(derive_for(g, ADAM), ADAM)


def test_a_routed_use_without_its_support_is_rejected():
    # `Graph.route` sets the group and the support together; one without the other must not read as a dense use
    g = Graph()
    d, e, f = g.dim("d"), g.dim("experts", experts=1), g.dim("f")
    op = g.linear(g.input("x", d), f, "W").producer
    op.attrs["support_over"] = e
    p = rules.ParamScales(Mono.of(width=F_(-1, 2)), Mono.of(width=-1))
    with pytest.raises(KeyError, match="attrs\\[support\\]"):
        rules.delta(op, [Mono()], [None], p, _Ctx())


@pytest.mark.parametrize("normalize", [True, False])
def test_route_invariance_holds_on_the_executed_op(normalize):
    """`Route.invariance`: a small positive per-position factor on the scores (the selection kept) leaves normalised
    weights s_e / sum s unchanged and scales unnormalised ones, so the output; one on the values scales the output."""
    from tensor_engine.primitives.base import SCALE
    op = next(op for op in moe_block("sigmoid", normalize=normalize).ops if op.kind == "route")
    blank = [frozenset(), frozenset()]
    scores, values = of(op).invariance(op, frozenset(), blank)
    assert (SCALE in scores, SCALE in values) == (normalize, False)
    assert all(SCALE in kinds for kinds in of(op).invariance(op, frozenset({SCALE}), blank))
    gen = torch.Generator().manual_seed(0)
    s = torch.rand(2, 5, 6, generator=gen, dtype=torch.float64) + 0.1
    v = torch.randn(2, 5, 6, 3, generator=gen, dtype=torch.float64)
    c = 1 + 1e-3 * torch.rand(2, 5, 1, generator=gen, dtype=torch.float64)
    out = torch_ops.route(s, v, 2, normalize)
    torch.testing.assert_close(torch_ops.route(s * c, v, 2, normalize), out if normalize else out * c, rtol=1e-14,
                               atol=0)
    torch.testing.assert_close(torch_ops.route(s, v * c[..., None], 2, normalize), out * c, rtol=1e-14, atol=0)
