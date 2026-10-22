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
import io
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import (ADAM, MUON, SGD, Assumptions, DerivationError, Graph, Mono, Propagation,
                           Undetermined, derive_for, rules)
from tensor_engine.activations import ACTIVATIONS, sqrt_softplus
from tensor_engine.geometry import HYPERP
from tensor_engine.parameterize import UnitInit, parameterize
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.linear import _positions
from tensor_engine.primitives.route import MOE_BASE, moe_block, route
from tensor_engine.torch_routing import AuxFreeBias, HashRouting, QuantileBalancing
from tensor_engine import torch_ops
from tensor_engine.solve import evaluate
from tests import references as ref

F_ = Fraction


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
    g.grouped(g.input("x", d), e, f, "W")
    p = g.params["W"]
    assert p.shape == (e, f, d) and p.group_dims == (e,) and p.group == e.size
    assert (p.fan_in, p.fan_out) == (d.size, f.size)        # a member's fans: the group is not a fan
    assert Graph.fans(g.ops[0]) == (d.size, f.size)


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


def _router_rule_graph(growing_experts: bool, names=None, growing_topk: bool = False):
    """The same top-k MoE with independently fixed or growing expert and active counts."""
    names = names or {name: name for name in ("embed", "gate", "expert_up", "expert_down", "head")}
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    experts = g.dim("experts", width=1) if growing_experts else g.dim("experts")
    ff = g.dim("ff", width=1)
    topk = g.dim("topk", width=1) if growing_topk else g.dim("topk")
    h = g.linear(g.input("tokens", vocab), d, names["embed"])
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, names["gate"]), "sigmoid", "scores")
    hidden = g.act(g.grouped(x, experts, ff, names["expert_up"]), "relu", "expert_hidden")
    values = g.grouped(hidden, experts, d, names["expert_down"])
    routed = g.route(scores, values, experts, topk, "routed")
    for op in g.ops:
        if "routed_sign_coherence" in op.attrs:
            op.attrs["action_positions"] = Mono()
    h = g.add(h, routed, "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, names["head"]))
    return g


def test_router_rule_is_derived_from_fans_and_records_paper_comparisons():
    """Fixed fan-out is output-like; fan-out growing with fan-in is hidden-like, independent of parameter names."""
    fixed_derivation, fixed_adam = _derive(_router_rule_graph(False), ADAM)
    _, fixed_sgd = _derive(_router_rule_graph(False), SGD)
    _, fixed_topk_adam = _derive(_router_rule_graph(True), ADAM)
    _, fixed_topk_sgd = _derive(_router_rule_graph(True), SGD)
    _, regime_iii_adam = _derive(_router_rule_graph(True, growing_topk=True), ADAM)
    _, regime_iii_sgd = _derive(_router_rule_graph(True, growing_topk=True), SGD)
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
    _, original = _derive(_router_rule_graph(growing_experts), optimizer)
    _, renamed = _derive(_router_rule_graph(growing_experts, names), optimizer)
    for name, other in names.items():
        for field in ("shape", "init_std", "multiplier", "lr", "eps", "weight_decay",
                      "one_minus_beta1", "one_minus_beta2", "plain_step"):
            left, right = getattr(original[name], field), getattr(renamed[other], field)
            if isinstance(left, Undetermined):
                assert isinstance(right, Undetermined) and left.reason.split(": ", 1)[1] == right.reason.split(": ", 1)[1]
            else:
                assert left == right, (name, field)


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


def test_expert_exposure_does_not_determine_adams_weighted_sign_coherence():
    """Balanced exposure determines gradient RMS but not Adam's weighted sign coherence, so lr and eps remain
    undetermined."""
    graph = moe_block()
    with pytest.raises(DerivationError, match="W_router.*routed sign coherence"):
        derive_for(graph, ADAM)
    d = derive_for(graph, SGD)
    r = parameterize(d, SGD)
    for name in ("W_gate", "W_up", "W_down"):
        assert _along(d.params[name].grad, "experts") == -0.5, name
        assert _along(r[name].init_std, "experts") == 0, name
    assert _along(d.grad["W_down"], "experts") == -0.5        # the values' gradient: exposure k / N
    assert _along(d.forward["routed"], "experts") == 0 and _along(d.delta["routed"], "experts") == 0


def _minimal_routed_positions(*, declared=True, unrelated=False):
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", experts=1, top=1)
    top = g.dim("top", top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(x, experts, d, "expert")
    kwargs = ({"selection_counts": "independent", "gradient_weights": "uniform_independent",
               "score_gradient_weights": "uniform_independent"}
              if declared else {})
    routed = g.route(scores, values, experts, top, "routed", **kwargs)
    if unrelated:
        routed = g.add(routed, g.linear(x, d, "unrelated"), "combined")
    g.loss(routed)
    return g


@pytest.mark.parametrize("rates,expected", [
    ({"positions": 1, "top": 0, "experts": 2}, Mono()),
    ({"positions": 1, "top": 1, "experts": 1}, Mono()),
    ({"positions": 2, "top": 0, "experts": 1}, Mono.of(t=1)),
])
def test_routed_member_effective_positions_has_the_conditional_single_token_regime(rates, expected):
    """A routed member has P_eff ~ 1 below Pk/N=1 and ~Pk/N above it, rather than the graph's P."""
    graph = _minimal_routed_positions().along(rates)
    expert = next(op for op in graph.ops if op.param is not None and op.param.name == "expert")
    router = next(op for op in graph.ops if op.param is not None and op.param.name == "router")
    assert _positions(expert) == expected
    assert _positions(router) == expected


def test_routed_explicit_effective_positions_take_precedence():
    graph = _minimal_routed_positions().along({"positions": 1, "top": 0, "experts": 2})
    expert = next(op for op in graph.ops if op.param is not None and op.param.name == "expert")
    expert.attrs["action_positions"] = Mono.of(measured=1)
    expert.attrs["backward_action_positions"] = Mono.of(backward_measured=1)
    from tensor_engine.primitives.linear import _backward_positions
    assert _positions(expert) == Mono.of(measured=1)
    assert _backward_positions(expert) == Mono.of(backward_measured=1)


def test_routed_sign_coherence_fails_derivation_without_both_laws():
    with pytest.raises(DerivationError, match=r"router \(parameter router\): routed sign coherence"):
        derive_for(_minimal_routed_positions(declared=False), ADAM)
    with pytest.raises(ValueError, match="gradient-weight laws require selection_counts='independent'"):
        g = _minimal_routed_positions(declared=False)
        g.route(g.tensors["scores"], g.tensors["expert"], g.dims["experts"], g.dims["top"], "bad",
                gradient_weights="uniform_independent")


def test_value_gradient_law_does_not_determine_router_score_coherence():
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", experts=1, top=1)
    top = g.dim("top", top=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    values = g.grouped(x, experts, d, "expert")
    g.loss(g.route(scores, values, experts, top, "routed", selection_counts="independent",
                   gradient_weights="uniform_independent"))
    with pytest.raises(DerivationError, match=r"router \(parameter router\): routed sign coherence"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("declared_first", [False, True])
def test_shared_parameter_routing_combines_sign_coherence_premises_conservatively(declared_first):
    """One unsupported routed use rejects a shared parameter before dependent results are published."""
    g = Graph(positions=Mono.of(positions=1))
    d = g.dim("d", width=1)
    experts = g.dim("experts", experts=1, top=1)
    top = g.dim("top", top=1)
    x = g.input("x", d, encoding="dense")
    values = g.grouped(x, experts, d, "expert")
    declared = {"selection_counts": "independent", "gradient_weights": "uniform_independent",
                "score_gradient_weights": "uniform_independent"}
    routes = []
    for index, kwargs in enumerate((declared, {}) if declared_first else ({}, declared)):
        scores = g.act(g.linear(x, experts, f"router_{index}"), "sigmoid", f"scores_{index}")
        routes.append(g.route(scores, values, experts, top, f"routed_{index}", **kwargs))
    g.loss(g.add(*routes, "combined"))

    with pytest.raises(DerivationError, match=r"expert \(parameter expert\): routed sign coherence"):
        derive_for(g, ADAM)


def test_sparse_routing_changes_adams_expert_lr_below_one_routed_position():
    """Old graph P_eff=t gave lr t^-1/2; routed P_eff=1 gives the maximal-update lr t^-1."""
    graph = _minimal_routed_positions().along({"width": 1, "positions": 1, "experts": 2, "top": 0})
    derivation = derive_for(graph, ADAM)
    rules_by_param = parameterize(derivation, ADAM)
    assert rules_by_param["expert"].lr == Mono.of(t=-1)
    assert rules_by_param["expert"].eps == Mono.of(t=-1)
    assert rules_by_param["router"].lr == Mono.of(t=-1)
    assert rules_by_param["router"].eps == Mono()
    assert any(a.name == "iid uniform routed sign coherence" for a in derivation.stated)


def test_routed_sign_coherence_premise_follows_only_dependent_parameter_rules():
    graph = _minimal_routed_positions(unrelated=True)
    rules_by_param = parameterize(derive_for(graph, ADAM), ADAM)
    premise = "iid uniform routed sign coherence"
    for name in ("router", "expert"):
        assert premise in {item.name for item in rules_by_param[name].assumes}
    assert premise not in {item.name for item in rules_by_param["unrelated"].assumes}

    shipped = moe_block(selection_counts="independent", gradient_weights="uniform_independent",
                        score_gradient_weights="uniform_independent")
    shipped_rules = parameterize(derive_for(shipped, ADAM), ADAM)
    for name in ("W_router", "W_gate", "W_up", "W_down"):
        assert premise in {item.name for item in shipped_rules[name].assumes}
    for name in ("embed", "W_shared_up", "W_shared_down", "unembed"):
        assert premise not in {item.name for item in shipped_rules[name].assumes}


@pytest.mark.parametrize("experts,top,positions", [(64, 1, 8), (16, 2, 32), (8, 4, 64)])
def test_routed_effective_positions_matches_measured_sign_coherence(experts, top, positions):
    """The shipped route/autograd path matches the declared iid, uniform-weight conditional law."""
    torch.manual_seed(1729 + experts + positions)
    trials = 4000
    x = torch.randn(trials, positions, experts, dtype=torch.float64)
    theta = torch.zeros(trials, experts, dtype=torch.float64, requires_grad=True)
    values = x * theta[:, None, :]
    scores = torch.ones(trials, positions, experts, dtype=torch.float64)
    bias = torch.rand_like(scores)
    out = route(scores, values.unsqueeze(-1), top, normalize=False, bias=bias)
    out.sum().backward()
    selected = bias.topk(top, dim=-1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)
    observations = (x * theta.grad.sign()[:, None, :])[mask]
    measured = observations.mean().item()
    standard_error = observations.std().item() / math.sqrt(observations.numel())
    q = top / experts
    inverse_root = sum(
        math.comb(positions - 1, m - 1) * q ** (m - 1) * (1 - q) ** (positions - m) / math.sqrt(m)
        for m in range(1, positions + 1))
    predicted = math.sqrt(2 / math.pi) * inverse_root
    assert abs(measured - predicted) < 5 * standard_error + 0.003
    old_graph_positions = math.sqrt(2 / math.pi / positions)
    assert abs(measured - old_graph_positions) > 5 * standard_error


@pytest.mark.parametrize("experts,top,positions", [(64, 1, 8), (16, 2, 32), (8, 4, 64)])
def test_router_effective_positions_matches_measured_sign_coherence(experts, top, positions):
    """The score branch obeys the separately declared uniform-gradient conditional law."""
    torch.manual_seed(2718 + experts + positions)
    trials = 4000
    theta = torch.zeros(trials, experts, dtype=torch.float64, requires_grad=True)
    scores = theta[:, None, :].expand(-1, positions, -1)
    values = torch.randn(trials, positions, experts, 1, dtype=torch.float64)
    bias = torch.rand_like(scores)
    route(scores, values, top, normalize=False, bias=bias).sum().backward()
    selected = bias.topk(top, dim=-1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)
    observations = (values[..., 0] * theta.grad.sign()[:, None, :])[mask]
    measured = observations.mean().item()
    standard_error = observations.std().item() / math.sqrt(observations.numel())
    q = top / experts
    inverse_root = sum(
        math.comb(positions - 1, m - 1) * q ** (m - 1) * (1 - q) ** (positions - m) / math.sqrt(m)
        for m in range(1, positions + 1)
    )
    predicted = math.sqrt(2 / math.pi) * inverse_root
    assert abs(measured - predicted) < 5 * standard_error + 0.003
    old_graph_positions = math.sqrt(2 / math.pi / positions)
    assert abs(measured - old_graph_positions) > 5 * standard_error


def test_normalised_routing_shrinks_the_routed_output_with_k():
    """Normalised weights are ~1/k each: the routed output at init is k^(-1/2) of a member's (claims.ROUTE_FORWARD)."""
    d, _ = _derive(moe_block(selection_counts="independent", gradient_weights="uniform_independent",
                             score_gradient_weights="uniform_independent"))
    k_axis = moe_block().dims["topk"].size
    assert k_axis == Mono.of(granularity=1)
    # granularity: the members' outputs stay O(1) (the narrow experts' gate / up take the CLT init: the derived share of
    # the stream's change built through their transposes is g^-1/2, not the whole change; under the whole-change-built
    # reading they would start at g^-1/2 and shrink the members' outputs to g^-1), the normalised sum of k = granularity
    # of them by k^(-1/2)
    assert d.forward["W_down"].get("granularity") == 0 and d.forward["routed"].get("granularity") == F_(-1, 2)
    spectral, _ = _derive(moe_block(selection_counts="independent", gradient_weights="uniform_independent",
                                    score_gradient_weights="uniform_independent"), propagation=Propagation())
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
    experts, topk = g.dim("experts", topk=1, experts=1), g.dim("topk", topk=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    s = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    y = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "relu", "hid"), experts, d, "W_down")
    h = g.add(h, g.route(s, y, experts, topk, "routed", normalize=normalize, scale=None,
                         selection_counts="independent", gradient_weights="uniform_independent",
                         score_gradient_weights="uniform_independent"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    deriv, _ = _derive(g, activation_alignment=alignment)
    assert deriv.factors["routed"] == scale
    assert deriv.delta["routed"] == Mono()


@pytest.mark.parametrize("opt", [ADAM, MUON, HYPERP], ids=lambda o: o.name)
def test_moe_block_derives_and_states_its_assumptions(opt):
    d, _ = _derive(moe_block("sqrt_softplus", selection_counts="independent",
                             gradient_weights="uniform_independent",
                             score_gradient_weights="uniform_independent"), opt)
    names = {s.name for s in d.stated}
    assert {"spread routing weights", "uncorrelated selected members", "selection fixed over a step",
            "balanced exposure", "aligned members"} <= names


# ----- executor ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("opt", [MUON, HYPERP], ids=lambda o: o.name)
def test_the_routers_sampled_rule_avoids_the_products_joint_ray_degeneracy(opt):
    """Under scale-invariant updates the router's per-axis product reads its scores degenerately where width and the
    experts grow together. Its unattained change bound makes the sampled rule unknown rather than nondegenerate."""
    d = derive_for(moe_block("sqrt_softplus"), opt)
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
    from tensor_engine.frontend import FrontendError, trace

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
    return EngineOptimizer([{"params": [param], "lr": 0.1, "transform": MUON.transform, "out_ndim": rows_ndim,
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
    """A pre-norm MoE block in plain torch: router -> sigmoid or sqrt(softplus) -> top-k route over SwiGLU experts
    (grouped_linear), plus a shared expert, into a residual add."""

    def __init__(self, width=32, experts=4, k=2, router="sigmoid", vocab=64):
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
        self.k, self.router_act = k, router

    def forward(self, idx):
        h = self.embed(idx)
        x = self.norm(h)
        logits = self.router(x)
        scores = torch.sigmoid(logits) if self.router_act == "sigmoid" else sqrt_softplus(logits)
        hidden = F.silu(grouped_linear(x, self.w_gate)) * grouped_linear(x, self.w_up)
        values = grouped_linear(hidden, self.w_down, batched=True)
        out = route(scores, values, self.k, normalize=True, scale=1.5, bias=self.balance)
        out = out + self.shared_down(F.silu(self.shared_up(x)))
        return self.head(self.norm_f(h + out))


def _trace(router):
    from tensor_engine.frontend import trace
    return trace(lambda width, experts: MoE(width, experts, router=router), lambda m: (torch.randint(0, 64, (2, 8)),),
                 None, {"idx": "BT"}, axes={"width": (32, 64), "experts": (4, 8)})


@pytest.mark.parametrize("router", ["sigmoid", "sqrt_softplus"])
def test_an_nn_module_moe_traces_along_width_and_experts(router):
    t = _trace(router)
    kinds = [op.kind for op in t.graph.ops]
    assert kinds.count("grouped") == 3 and kinds.count("route") == 1
    route_op = next(op for op in t.graph.ops if op.kind == "route")
    assert route_op.attrs["base_scale"] == 1.5 and route_op.inputs[0].dims[0].size == Mono.of(experts=1)
    assert any(op.kind == "act" and op.attrs["fn"] == router for op in t.graph.ops)
    for opt in (MUON, HYPERP):
        d = derive_for(t.graph, opt)
        assert not d.issues, (opt.name, d.issues)
    with pytest.raises(DerivationError, match=r"router\.weight.*routed sign coherence"):
        derive_for(t.graph, ADAM)


def test_traced_param_groups_step_each_member():
    from tensor_engine.torch_optim import EngineOptimizer
    t = _trace("sigmoid")
    model = MoE(32, 4)
    d = derive_for(t.graph, MUON)
    groups = t.param_groups(model, parameterize(d, MUON), {"width": 32, "experts": 4}, 1e-2, 1e-8, optimizer=MUON)
    by_name = {g["name"]: g for g in groups}
    assert by_name["w_gate"]["group_ndim"] == 1 and by_name["w_gate"]["out_ndim"] == 1
    assert by_name["router.weight"]["group_ndim"] == 0
    opt = EngineOptimizer(groups)
    loss = F.cross_entropy(model(torch.randint(0, 64, (2, 8))).flatten(0, 1), torch.randint(0, 64, (16,)))
    loss.backward()
    before = model.w_gate.detach().clone()
    opt.step()
    assert not torch.allclose(before, model.w_gate.detach())


# ----- conformance along granularity --------------------------------------------------------------------------------

@pytest.mark.slow
def test_granularity_conformance():
    """The shipped MoE's declared iid routing law gives numerical granularity coverage, including expert changes."""
    from tensor_engine.validate import conformance, expected_quantities, measured
    graph = moe_block(
        "sqrt_softplus",
        shared_act="softplus",
        selection_counts="independent",
        gradient_weights="uniform_independent",
        score_gradient_weights="uniform_independent",
    )
    checks = conformance(graph, ADAM, "granularity", ratios=(1, 2, 4), base=MOE_BASE,
                         batch=2, seq=16, seeds=3, gradient_scale="init")
    excluded = {
        ("param", "W_router"): "known finite-size router-score deviation",
        ("grad", "W_router"): "known finite-size router-score deviation",
        ("grad", "scores"): "known finite-size router-score deviation",
    }
    assert measured(checks) == expected_quantities(graph)
    failures = [str(check) for check in checks
                if check.exceeds(0.25) and (check.quantity, check.name) not in excluded]
    assert failures == []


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
