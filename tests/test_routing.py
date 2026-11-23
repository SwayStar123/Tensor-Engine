"""Mixture of experts as general primitives: `grouped` (a stack of independent matrices) and `route` (top-k routing).


* rules on tiny graphs: a group's fans are a member's; a broadcast group's backward sums over its members (G / 2 at
  init, (active + G) / 2 for an aligned grown part); routing carries each member's exposure k / N into the values'
  gradient and the members' parameter gradients; eps is undetermined along the exposure axes;
* the executor against closed forms: the torch computations, per-member Muon / spheres in `EngineOptimizer`;
* the frontend: an nn.Module MoE traced along width and an experts axis derives with no issues and trains a step;
* under scale-invariant updates the router's per-axis product is degenerate where width and the experts grow
  together; the sampled joint rule `derive` returns is not;
* conformance along the granularity axis (forward, gradients, parameter gradients);
* the router-score activations (softplus, sqrt_softplus).
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import itertools
import math
import re
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.stats import binom, poisson

from tensor_engine import (ADAM, MOONLIGHT, MUON, SGD, Assumptions, EngineOptimizer, Exposure, Graph, Mono,
                           Propagation, RouterSources, copies, derive_for, export_rules, load_rules, primitives,
                           provenance, rules, trace)
from tensor_engine.activations import ACTIVATIONS, bounded_decay, sqrt_softplus
from tensor_engine.assumptions import (BALANCED_EXPOSURE, BOUNDARY_AVOIDANCE, DECLARED_ROUTER_SOURCES,
                                       EXACT_CANCELLATION,
                                       FIXED_COUNT_ROUTER_UPDATE, LOSS_INVARIANT_PARAMETER, POLAR_ROUTER_ROWS,
                                       ROUTED_SELECTION, ROUTED_SIGN_COHERENCE, SELECTED_BUILT_ROWS,
                                       SUMMED_ROUTER_UPDATE, TWO_SCALE_SELECTION, UNSPLIT_ROUTED_UPDATE,
                                       UNSPLIT_ROUTER_UPDATE, Decision, ExactRank, GradientScale, NotDerived)
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.calculus import RANK_READING, Assignment, Chain, Elementwise, Orthogonal, Rotated, _outer_products
from tensor_engine.capture import ROW_SPACE_SHARE
from tensor_engine.claims import ROUTER_SOURCE_ACTION, SELECTED_RMS, SPENT_LEVEL
from tensor_engine.geometry import _FIXED_ADAM, HYPERP, SPHERE
from tensor_engine.parameterization import Status, UnitInit, parameterize
from tensor_engine.sde import (ExposureUndetermined, TrainingScale, Undetermined, parameter_exposures,
                               parameter_schedules)
from tensor_engine.assumptions import attained_change_uncancelled
from tensor_engine.graph import Count, Reduction
from tensor_engine.claims import attainment
from tensor_engine.claims.route_flips import ROUTE_FLIP
from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in, is_matrix, is_vector, param_geometry
from tensor_engine.errors import DerivationError
from tensor_engine.onset import cancelled, loss_ignored, orders, untrained
from tensor_engine.primitives import of
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.desiderata import _vanishing_ray
from tensor_engine.exponents import ONE, Envelope, mono_max, ray_label, without_axes
from tensor_engine.linting import lint
from tensor_engine.model_zoo.models import topk_moe
from tensor_engine import onset
from tensor_engine.onset import DegenerateInit
from tensor_engine.primitives.linear import POSITIONS
from tensor_engine.primitives.route import (MOE_BASE, SELECTED_MEAN_CENTERING, SPREAD_ROUTING, row_keeping_use,
                                            moe_block, rebase_routes, route, router_use_splits, support_stated)
from tensor_engine.torch_routing import AuxFreeBias, HashRouting, QuantileBalancing
from tensor_engine import claims, crossover, nondegeneracy, torch_ops
from tensor_engine.primitives.act import _lipschitz_claim
from experiments import route_flips
from experiments.release.coord import fit_passes, law_fit, low_side, row_law, slope_check
from tensor_engine.primitives.linear import read_fans, source_reading
from tensor_engine.rulelang import semantics
from tensor_engine import solve
from tensor_engine.solve import evaluate, evaluate_resolved
from tensor_engine.validate import (BASE_EPS, SMALL_SIZES, Check, compare, expected_quantities, gate, held_reading,
                                    measure, powered_seeds)
from tests import references as ref
from tests import slope_null
from tests.rank_counts import with_base_counts
from tests.patching import patch_claim
from tests.rulecheck_differential_shared import _Context, route_graph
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
    fixed_topk_derivation, fixed_topk_adam = _derive(topk_moe(True), ADAM)
    _, fixed_topk_sgd = _derive(topk_moe(True), SGD)
    regime_iii_derivation, regime_iii_adam = _derive(topk_moe(True, growing_topk=True), ADAM)
    _, regime_iii_sgd = _derive(topk_moe(True, growing_topk=True), SGD)
    one, minus_half, minus_one = Mono(), Mono.of(width=F_(-1, 2)), Mono.of(width=-1)

    assert fixed_adam["gate"].init_std == minus_one and fixed_adam["gate"].multiplier == one
    # eps sits at the gate's init-scale gradient (`solve.size_eps`), below its trained one
    def init_grad(d):
        return evaluate_resolved(d.graph, d.scales, replace(d.assumptions, gradient_scale="init"),
                                 d.evaluated_factors).params["gate"].grad
    scaled_exposures = set()
    for d, rules in ((fixed_derivation, fixed_adam), (fixed_topk_derivation, fixed_topk_adam),
                     (regime_iii_derivation, regime_iii_adam)):
        at_init = init_grad(d)
        gate = rules["gate"]
        assert at_init.strictly_below(d.params["gate"].grad)
        assert ADAM.eps(d.params["gate"], gate.multiplier) == gate.multiplier + at_init
        scaled = gate.exposure.scale != ONE
        scaled_exposures.add(scaled)
        if scaled:
            assert isinstance(gate.eps, Undetermined)
        else:
            assert gate.eps == gate.multiplier + at_init
    assert scaled_exposures == {False, True}
    assert fixed_adam["gate"].lr == minus_one and fixed_adam["gate"].eps == minus_half
    assert fixed_sgd["gate"].lr == minus_one
    assert fixed_topk_adam["gate"].init_std == minus_half
    assert fixed_topk_adam["gate"].multiplier == one
    assert fixed_topk_adam["gate"].lr == minus_one and isinstance(fixed_topk_adam["gate"].eps, Undetermined)
    # The M/P shift cancels the exposure term.
    assert fixed_topk_sgd["gate"].lr == fixed_sgd["gate"].lr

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
    assert unit.eps == unit.multiplier + fixed_adam["gate"].eps == Mono.of(width=F_(-3, 2))

    # MSSP Regime III grows M, K, N and N_e together. Under that assumption the four attributed init / lr rules
    # agree; the former two disagreements came from holding K fixed. Adam's eps is a recorded disagreement: the table's
    # sits at the trained gradient, the engine's at the init one.
    for name, d, adam, sgd in (("MSSP_ROUTER_REGIME_I", fixed_derivation, fixed_adam, fixed_sgd),
                               ("MSSP_ROUTER_REGIME_III", regime_iii_derivation, regime_iii_adam, regime_iii_sgd)):
        table = getattr(ref, name)
        engine = {"init_std": adam["gate"].init_std, "multiplier": adam["gate"].multiplier,
                  "adam_lr": adam["gate"].lr, "adam_eps": adam["gate"].eps, "sgd_lr": sgd["gate"].lr}
        for quantity, value in table.items():
            assert (engine[quantity] != value) is ((name, "gate", quantity) in ref.KNOWN_DISAGREEMENTS), quantity
        assert engine["adam_eps"] == table["adam_eps"] + init_grad(d) - d.params["gate"].grad

    # Complete-μE (weights renormalised over the active experts, `docs/papers/complete_mue.md`, its reference k >= 2)
    # disagrees when experts are fixed, but agrees on init/LR when they grow with width.
    _, normalised_adam = _derive(topk_moe(False, normalize=True, top=2), ADAM)
    _, normalised_growing_adam = _derive(topk_moe(True, normalize=True, top=2), ADAM)
    for adam, disagreements in ((normalised_adam, {"init_std"}), (normalised_growing_adam, set())):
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


def _executed_score_gradient(experts: int, k: int, normalize: bool) -> float:
    """The largest |d out / d scores| of the executed route at positive scores, in float64."""
    torch.manual_seed(0)
    scores = torch.rand(64, experts, dtype=torch.float64).add_(0.1).requires_grad_()
    values = torch.randn(64, experts, 8, dtype=torch.float64)
    route(scores, values, k, normalize).mul(torch.randn(64, 8, dtype=torch.float64)).sum().backward()
    return scores.grad.abs().max().item()


@pytest.mark.parametrize("growing_experts, normalize, growing_topk", [
    (False, True, False), (True, True, False), (False, False, False), (True, False, False), (True, True, True)])
def test_a_normalised_single_selection_gives_the_router_no_gradient(growing_experts, normalize, growing_topk):
    """One selected member at every size (k fixed at base 1) with weights renormalised over the selection: the weight
    s_e / s_e is the constant 1, so the router's gradient cancels exactly (executed: a rounding residue, which no step
    amplifies), for any number of experts; onset, the transient orders and the derivation agree, and the router is
    held at its init like a frozen parameter (it still selects). Unnormalised gates, or k growing, keep it trained."""
    graph = topk_moe(growing_experts, growing_topk=growing_topk, normalize=normalize)
    dead = normalize and not growing_topk
    top = 2 if growing_topk else 1      # executed above the base: a growing k exceeds 1
    for experts in (top, 4):            # k = N included: normalised weights over every member still vary
        assert (_executed_score_gradient(experts, top, normalize) < 1e-12) is dead
    on = onset.onset(graph)
    assert ("gate" in on.unused) is dead and (on.update["gate"] is None) is dead
    assert ("gate" in cancelled(graph)) is dead and ({"gate", "scores"} <= loss_ignored(graph)) is dead
    assert untrained(graph) == ({"gate"} if dead else set())
    d = derive_for(graph, ADAM)
    assert (d.params["gate"].mu is None) is dead and (d.params["gate"].grad is None) is dead
    assert (d.grad["scores"] is None) is dead
    assert (d.unstepped.get("gate", ())[:1] == (LOSS_INVARIANT_PARAMETER,)) is dead
    assert EXACT_CANCELLATION not in d.param_stated.get("gate", ())     # held, it takes no step to amplify a residue
    assert all((orders(d, ADAM).at("tensor_grad", "scores", step) is None) is dead for step in (1, 2, 3))
    rule = parameterize(d, ADAM)["gate"]
    assert rule.init_std is not None and (rule.lr is None) is dead and (rule.eps is None) is dead


def _rebased(graph, sizes):
    """``graph`` with these reference sizes (by dim name) and its routes' exposures re-derived at them."""
    g = copy.deepcopy(graph, {id(d): replace(d, base_size=sizes[n]) for n, d in graph.dims.items() if n in sizes})
    rebase_routes(g, {})
    return g


def test_a_reference_k_of_one_leaves_the_router_untrained_where_k_does_not_grow():
    """moe_block's k grows with granularity only: at its reference k = 2 the renormalised router is trained on every
    ray; at a reference k = 1 it is untrained where only the experts grow (`Graph.along`) and trained where k grows, so
    no single rule exists and derive refuses (frozen too: its gradient has no single power law); a k growing on every
    axis from reference 1 derives with the issue that the reference cannot tune the router."""
    block = moe_block()
    assert not untrained(block) and not untrained(block.along({"experts": F_(1)}))
    assert _moe_derived("sigmoid")[0].params["W_router"].mu is not None
    one = _rebased(block, {"experts": 1, "topk": 1})
    assert untrained(one.along({"experts": F_(1)})) == {"W_router"} and not untrained(one)
    with pytest.raises(DerivationError, match="where only experts grows"):
        derive_for(one, ADAM)
    with pytest.raises(DerivationError, match=r"\['W_router'\] get an identically zero gradient where only experts"):
        derive_for(_scores_frozen(one), ADAM)       # frozen: its gradient is still no single power law
    issues = derive_for(topk_moe(True, growing_topk=True, normalize=True), ADAM).issues
    assert any("k = 1 at the reference" in issue for issue in issues)
    assert not any("k = 1 at the reference" in issue
                   for issue in derive_for(topk_moe(True, growing_topk=True, normalize=True, top=2), ADAM).issues)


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


def test_a_support_declared_without_a_route_states_its_spread():
    """A use declaring a routed support with no route carrying it (support and members on independent axes, which no
    route builds): `refresh_routed_support` records SPREAD_ROUTING, nothing deciding it, and the derivation states it."""
    from tensor_engine.primitives.route import SPREAD_ROUTING
    g = Graph()
    members, active = g.dim("members", base_size=4, groups=1), g.dim("active", experts=1)
    y = g.grouped(g.input("x", g.dim("in", width=1), encoding="dense"), members, g.dim("out", width=1), "W_group",
                  zero_init=True)
    y.producer.attrs.update(support_over=members, support=active.size)
    g.loss(g.linear(g.reshape(y, (g.dim("flat", width=1, groups=1),), "flat"), g.dim("classes"), "W_out"))
    for optimizer in (SGD, ADAM, MUON):
        d = derive_for(g, optimizer)
        assert y.producer.attrs["support_spreads"] == (SPREAD_ROUTING,)
        assert SPREAD_ROUTING in d.stated
    # no route recorded its exposure: the selected count's base stays unknown
    op = y.producer
    assert op.attrs.get("exposure_constant") is None
    (top,) = (c for c in of(op).base_counts(op, g, Assumptions()) if c.input == "top")
    assert top.base is None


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


def test_expert_exposure_enters_the_gradient_rms():
    """Each expert sees k / N of the positions, but Adam's scale-free update leaves its lr and init unchanged."""
    d, r = _moe_derived("sigmoid")
    for name in ("W_gate", "W_up", "W_down"):
        assert _along(d.params[name].grad, "experts") == -0.5, name
        assert _along(r[name].lr, "experts") == 0 and _along(r[name].init_std, "experts") == 0, name
    assert _along(d.grad["W_down"], "experts") == -0.5        # the values' gradient: exposure k / N
    assert _along(d.forward["routed"], "experts") == 0 and _along(d.delta["routed"], "experts") == 0


def test_routed_adam_eps_keeps_its_reading_off_the_exposure_axes():
    d, rules = _moe_derived("sigmoid")
    exposures = parameter_exposures(d.graph, d.trained_uses)
    routed = {op.param.name for op in d.graph.ops if op.param is not None and "support_over" in op.attrs}
    assert routed == {name for name, exposure in exposures.items() if exposure.scale != ONE}
    assert routed and d.stepped - routed
    for name in d.stepped:
        rule = rules[name]
        reading = ADAM.eps(d.params[name], rule.multiplier)
        if name in routed:
            axes = exposures[name].scale.axes
            assert isinstance(rule.eps, ExposureUndetermined), name
            assert rule.eps.axes == axes and rule.eps.known == without_axes(reading, axes), name
        else:
            assert isinstance(rule.eps, Mono) and rule.eps == reading, name


@pytest.mark.parametrize("nonlinear", [MUON, ADAM], ids=["muon", "adam"])
def test_routed_steps_require_the_derivations_gradient_linearity(nonlinear):
    from tensor_engine.rules_data import _ablations

    graph = topk_moe(True, top=2)
    graph.freeze("expert_up", "expert_down")
    linear, normalized = (derive_for(graph, opt, INIT) for opt in (SGD, nonlinear))
    router = _op_of(normalized.graph, "gate")
    assert "support_over" in router.attrs and "gate" in linear.stepped & normalized.stepped
    for d, executed, mismatched in ((linear, SGD, nonlinear), (normalized, nonlinear, SGD)):
        assert parameterize(d, executed)["gate"].lr is not None
        with pytest.raises(ValueError, match=r"gate: routed step gradient-linearity.*derive_for\(graph, optimizer\)"):
            parameterize(d, mismatched)

    ablated = next(a for label, a in _ablations(normalized) if label == "assumption:structures:gate:aligned")
    fan_in, _ = read_fans(router)
    expected, = claims.ALIGNED_UPDATE_ACTION.exponent(update=ONE, fan_in=fan_in, x=ONE)
    ctx = _Context(ablated, factor=ONE)
    assert rules.delta(router, [ONE], [None], rules.ParamScales(None, ONE), ctx) == [expected]


def _aligned_routed_linear_action(router, positions, update, x):
    members = router.attrs["support_over"].size
    top = router.attrs["support"]
    hits = mono_max(claims.ROUTED_EFFECTIVE_POSITIONS.exponent(positions=positions, top=top, members=members))
    mean, = claims.ROUTED_POSITION_MEAN.exponent(hits=hits, positions=positions)
    sparse, = claims.SPARSE_RMS.exponent(x=ONE, active=top, total=members)
    fan_in, _ = read_fans(router)
    aligned, = claims.ALIGNED_UPDATE_ACTION.exponent(update=update, fan_in=fan_in, x=x)
    return aligned - sparse + mean


def test_routed_linear_mean_reads_hard_hits_and_positions():
    graph = topk_moe(True, top=2)
    a = solve.resolve_assumptions(graph, INIT)
    router = _op_of(graph, "gate")
    positions = router.attrs["support_over"].size * 2
    router = replace(router, attrs={**router.attrs, "uses": positions})
    assert router.attrs["positions"] == ONE
    ctx = _Context(a, factor=ONE)
    scales = rules.ParamScales(None, ONE)
    assert rules.delta(router, [ONE], [None], scales, ctx) == [_aligned_routed_linear_action(router, positions, ONE, ONE)]
    del router.attrs["uses"]
    with pytest.raises(KeyError, match=r"hard position count \(uses\)"):
        rules.delta(router, [ONE], [None], scales, ctx)


@pytest.mark.parametrize("plain, exposure_eps", [
    pytest.param(False, None, id="routed"),
    pytest.param(True, None, id="plain"),
    pytest.param(False, 0.0, id="zero-exposure-base"),
    pytest.param(False, -1e-7, id="negative-exposure-base"),
    pytest.param(False, float("nan"), id="nan-exposure-base"),
    pytest.param(False, float("inf"), id="infinite-exposure-base"),
])
def test_limit_refuses_missing_or_invalid_eps_even_without_base_damping(plain, exposure_eps):
    from tensor_engine.errors import LimitRefusal
    from tensor_engine.tp.program import LimitModel

    d, rendered = _derive(moe_block(shared_act=None), ADAM)
    name = next(name for name in d.graph.params if isinstance(rendered[name].eps, ExposureUndetermined))
    eps = rendered[name].eps
    ratios = {axis: 2 for axis in eps.axes}
    message = rf"{re.escape(name)}: eps is undetermined.*exposure_base_eps"
    if plain:
        rendered[name] = replace(rendered[name], eps=Undetermined("no eps schedule"))
        message = rf"{re.escape(name)}: eps is undetermined: no eps schedule"
    elif exposure_eps is not None:
        message = "exposure_base_eps must be finite and positive"
    with pytest.raises(LimitRefusal, match=message):
        LimitModel(d.graph, d, rendered, ADAM, MOE_BASE, ratios=ratios, base_eps=None, exposure_base_eps=exposure_eps,
                   virtual=4, sample=4)


def test_finite_routed_adam_width_sweep_executes_the_explicit_exposure_eps(monkeypatch):
    from tensor_engine.torch_model import AxisRatios
    from tensor_engine.tp import finite

    d, rendered = _derive(moe_block(shared_act=None), ADAM)
    name, eps = next((name, rule.eps) for name, rule in rendered.items()
                     if isinstance(rule.eps, ExposureUndetermined) and "width" in rule.eps.known.axes)
    key = f"{name}__0"
    selected_eps = []

    def record_optimizer(groups, **kwargs):
        selected_eps.append(next(group["eps"] for group in groups if group["name"] == key))
        return EngineOptimizer(groups, **kwargs)

    monkeypatch.setattr(finite, "EngineOptimizer", record_optimizer)
    tokens = torch.tensor([[0, 1, 2, 3]])
    targets = torch.tensor([[1, 2, 3, 4]])
    exposure_eps = 1e-4
    for width in (1, 2):
        ratios = AxisRatios(dict.fromkeys(eps.axes, 2), width=width)
        run = finite.finite_trace(d.graph, d, rendered, ADAM, MOE_BASE, ratios, tokens, targets, 1,
                                  base_eps=1e-8, exposure_base_eps=exposure_eps)
        assert run["exposure_base_eps"] == exposure_eps
        assert selected_eps[-1] == exposure_eps * eps.known.value(ratios)
        before, after = run["params"]
        assert torch.isfinite(after[key]).all() and not torch.equal(before[key], after[key])


def test_tp_comparison_refuses_exposure_only_damping(monkeypatch):
    from tensor_engine.errors import LimitRefusal
    from tensor_engine.tp.compare import compare
    from tensor_engine.tp.program import LimitModel, to_scalar
    from tensor_engine.tp.series import Scalar

    d, rendered = _derive(moe_block(shared_act=None), ADAM)
    name = next(name for name in d.graph.params if isinstance(rendered[name].eps, ExposureUndetermined))
    eps = rendered[name].eps
    ratios = {axis: 2 for axis in eps.axes}
    exposure_eps = 1e-7
    options = dict(ratios=ratios, base_eps=None, exposure_base_eps=exposure_eps, virtual=4, sample=4)
    model = LimitModel(d.graph, d, rendered, ADAM, MOE_BASE, **options)
    assert model.hyper[name].eps == Scalar(exposure_eps) * to_scalar(eps.known, model.ratios)
    assert any(hyper.lr is not None and hyper.eps is None for hyper in model.hyper.values())

    def unexpected_train(*args, **kwargs):
        pytest.fail("comparison trained a limit whose damping it cannot analyse")

    monkeypatch.setattr(LimitModel, "train", unexpected_train)
    with pytest.raises(LimitRefusal, match=rf"cannot represent exposure-only damping for .*{re.escape(name)}"):
        compare(d.graph, d, rendered, ADAM, MOE_BASE, None, None, **options)


def test_tp_comparison_refuses_changed_exposure_eps_exponent_with_both_bases(monkeypatch):
    from tensor_engine.errors import LimitRefusal
    from tensor_engine.tp.compare import compare
    from tensor_engine.tp.program import LimitModel, to_scalar
    from tensor_engine.tp.series import Scalar

    d, rendered = _derive(topk_moe(True, top=2), ADAM)
    base = {**MOE_BASE, "experts": d.graph.dims["experts"].base_size}
    options = dict(base_eps=1e-8, exposure_base_eps=1e-7, virtual=4, sample=4)
    model = LimitModel(d.graph, d, rendered, ADAM, base, **options)
    changed = {}
    for name, rule in rendered.items():
        if isinstance(rule.eps, ExposureUndetermined) and "width" in rule.eps.axes:
            actual = model.hyper[name].eps
            expected = to_scalar(ADAM.eps(d.params[name], rule.multiplier), model.ratios).exp
            assert actual == Scalar(options["exposure_base_eps"]) * to_scalar(rule.eps.known, model.ratios)
            if actual.exp != expected:
                changed[name] = actual.exp, expected
    assert changed

    def unexpected_train(*args, **kwargs):
        pytest.fail("comparison trained a limit whose damping exponent it cannot analyse")

    monkeypatch.setattr(LimitModel, "train", unexpected_train)
    with pytest.raises(LimitRefusal, match="cannot represent the exposure eps scaling") as refused:
        compare(d.graph, d, rendered, ADAM, base, None, None, **options)
    assert any(f"{name} (limit width exponent {actual}, derived {expected})" in str(refused.value)
               for name, (actual, expected) in changed.items())


def test_tp_comparison_accepts_matching_ray_eps_exponents_with_both_bases(monkeypatch):
    from tensor_engine.tp.compare import limit_rows
    from tensor_engine.tp.program import LimitModel, Trace, to_scalar
    from tensor_engine.tp.series import Scalar

    d, rendered = _derive(moe_block(shared_act=None), ADAM)
    ratios = {"experts": 2}
    exposure_eps = 1e-7
    trace = Trace()
    monkeypatch.setattr(LimitModel, "train", lambda *_: trace)
    model, result, _, _ = limit_rows(d.graph, d, rendered, ADAM, MOE_BASE, None, ratios,
                                    tokens=None, targets=None, steps=1, inputs=None, noise=False,
                                    base_eps=1e-8, exposure_base_eps=exposure_eps, virtual=4, sample=4)
    assert result is trace

    changed = set()
    for name, rule in rendered.items():
        if not isinstance(rule.eps, ExposureUndetermined) or rule.eps.at_base(model.eps_ratios):
            continue
        derived = ADAM.eps(d.params[name], rule.multiplier)
        actual = model.hyper[name].eps
        assert actual == Scalar(exposure_eps) * to_scalar(rule.eps.known, model.ratios)
        assert actual.exp == to_scalar(derived, model.ratios).exp
        if rule.eps.known != derived:
            changed.add(name)
    assert changed


def test_mono_top_requires_and_uses_an_exact_reference_size():
    """A Mono k needs its reference size, which the exposure, the claims' base count and the selected-mean centering
    read (k = 2 of N = 8 at the base: centering (1 / 2)^(1/2), the scores being an input, even under SGD, whose
    member update has degree 1)."""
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
    assert rendered["W"].eps == ADAM.eps(derivation.params["W"], rendered["W"].multiplier)
    data = export_rules(derivation, rendered, optimizer=ADAM, base_sizes={})
    assert data["parameters"]["W"]["exposure"]["constant"] == {"numerator": 1, "denominator": 4}
    route = derivation.graph.tensors["routed"].producer
    counts = of(route).base_counts(route, derivation.graph, derivation.assumptions)
    assert [(c.input, c.base) for c in counts][0] == ("top", 2)
    for optimizer in (ADAM, SGD):
        (centering,) = [r for r in derive_for(graph(2), optimizer).rises if r.stated is SELECTED_MEAN_CENTERING]
        assert centering.factor(lambda x: 1.0, 1) == pytest.approx(0.5 ** 0.5), optimizer
    along = {d: centering.stated.rise(centering.op, lambda x: 1.0, 1, lambda t, d=d: d)
             for d in (frozenset({1}), frozenset({0, 1}))}   # along the output gradient: only if every update is linear
    assert along == {frozenset({1}): pytest.approx((3 / 8) ** 0.5), frozenset({0, 1}): pytest.approx(0.5 ** 0.5)}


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


def _poisson_mean(rate):
    """E[N^-1/2], N = 1 + Poisson(rate) (terms to 200: the tail is below double precision at rate <= 4)."""
    extra = np.arange(200)
    return float(np.sum(poisson.pmf(extra, rate) / np.sqrt(extra + 1)))


def _effective_deviation(positions, q, power):
    """(g, d): the asymptotic law g of the exact effective count eff = 1 / E[M^-1/2]^2, M = 1 + Binomial(P - 1, q),
    with Pq ~ t^power, and a bound d on |log eff - log g|. Off the crossover, Jensen and E[1/M] <= 1 / (Pq) bracket
    eff in [max(1, Pq), 1 + (P - 1) q]. At it (Pq constant), Le Cam's |E f - E_Poisson f| <= (P - 1) q^2 and the
    Poisson mean's slope in its rate, at most 1 - 1/sqrt 2 for f = (1 + m)^-1/2, put E[M^-1/2] within D of its
    Poisson(Pq) limit E, so |log eff - log E^-2| <= -2 log(1 - D / E)."""
    lam = (positions - 1) * q
    if power > 0:
        return positions * q, math.log((1 + lam) / (positions * q))
    if power < 0:
        return 1.0, math.log(1 + lam)
    limit = _poisson_mean(positions * q)
    distance = (positions - 1) * q * q + (1 - 1 / math.sqrt(2)) * q
    return limit ** -2, -2 * math.log(1 - distance / limit)


@pytest.mark.parametrize("rates", [
    {"positions": 1, "top": 0, "experts": 0},
    {"positions": 1, "top": 0, "experts": 1},
    {"positions": 2, "top": 0, "experts": 1},
])
def test_engine_effective_positions_follow_the_exact_conditional_law_asymptotically(rates):
    """The engine's max(0, p + k - n) exponent is the large-T slope of the exact effective count 2/pi / E^2: the exact
    law's log-slopes over successive factor-4 windows are it within the law's derived remainder
    (`_effective_deviation`, `slope_null.bounded`), away from the other regime's exponent (0 or p + k - n)."""
    op = _op_of(_minimal_routed_positions().along(rates), "expert")
    engine = float(_positions(op).get("t"))
    power = rates["positions"] + rates["top"] - rates["experts"]
    ts, exact, laws, deviations = np.array([16.0, 64.0, 256.0, 1024.0, 4096.0]), [], [], []
    for t in ts:
        positions, k = round(op.attrs["positions"].value({"t": t})), op.attrs["support"].value({"t": t})
        q = k / op.attrs["support_over"].size.value({"t": t})
        exact.append(2 / math.pi / _signed_mean(positions, q) ** 2)
        law, deviation = _effective_deviation(positions, q, power)
        laws.append(law)
        deviations.append(deviation)
    assert np.allclose(laws / ts ** max(power, 0), laws[0] / ts[0] ** max(power, 0), rtol=1e-12, atol=0), laws
    slope_null.bounded(ts, exact, engine, deviations, 0.0, float(power))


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


@pytest.mark.parametrize("growing", [False, True], ids=["fixed_experts", "growing_experts"])
def test_spread_routing_is_stated_for_a_sigmoid_router_at_any_member_count(growing):
    """topk_moe's sigmoid of unbounded logits has no floor at a positive constant, so even over a fixed member count
    the route and every routed use state spread routing (the discharging contrast, a capped input's sigmoid:
    `test_spread_routing_stays_stated_unless_the_selection_ranks_scores_floored_above_zero`)."""
    graph = topk_moe(growing, normalize=True, top=2)
    route_op = next(op for op in graph.ops if op.kind == "route")
    routed = [op for op in graph.ops if "support_over" in op.attrs]
    assert routed and all(SPREAD_ROUTING in support_stated(op) for op in routed)
    assert SPREAD_ROUTING in primitives.of(route_op).stated(route_op)
    assert SPREAD_ROUTING in derive_for(graph, ADAM).stated


def _spread_route(growing: bool, positive: bool, bias: bool, members: int, top: int) -> Graph:
    """A routed block over ``members`` experts selecting ``top``: scores in a positive capped bracket (``positive``:
    sigmoid(tanh(logits))) or the router's signed logits, selected on the scores plus a bias (``bias``) or on them."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    experts = g.dim("experts", base_size=members, width=1) if growing else g.dim("experts", base_size=members)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    logits = g.linear(x, experts, "router")
    scores = g.act(g.act(logits, "tanh", "capped"), "sigmoid", "scores") if positive else logits
    routed = g.route(scores, g.grouped(x, experts, d, "expert"), experts, g.dim("top", base_size=top), "routed",
                     selection_bias=bias)
    g.loss(g.linear(g.add(x, routed, "res"), vocab, "head"))
    return g


def _top_one_with_aux_scores() -> Graph:
    """A top-1 route whose auxiliary read keeps the router training when its selected weight is 1."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    experts = g.dim("experts", base_size=4, width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    routed = g.route(scores, g.grouped(x, experts, d, "expert"), experts, g.dim("top", base_size=1), "routed")
    g.loss(g.add(g.linear(g.add(x, routed, "res"), vocab, "head"), g.linear(scores, vocab, "aux"), "logits"))
    return g


@pytest.mark.parametrize("held", [True, False])
def test_a_flat_router_the_route_does_not_read_is_not_refused(held):
    """The auxiliary reader makes the router gradient dense, and the top-1 route reads scores only to re-select."""
    d = derive_for(_top_one_with_aux_scores(), MUON, Assumptions(held_selection=held))
    assert "support_over" not in _op_of(d.graph, "router").attrs
    refused = [i for i in d.issues if isinstance(i, NotDerived) and "upstream of its scores" in i]
    assert [i.params for i in refused] == ([] if held else [("router",)])
    if refused:
        assert "without the route's selection on its rows" in refused[0]


SPREAD_CASES = {     # (growing, positive, bias, N, k): the spread brackets hold only fixed, positive, unbiased
    "fixed": (False, True, False, 3, 2),
    "growing": (True, True, False, 3, 2),
    "biased": (False, True, True, 3, 2),      # review #167: scores (1, 1/n, 1/n), bias (-2, 0, 0)
    "signed": (False, False, False, 2, 2),    # review #168: scores (1, -1 + 1/n)
}


@pytest.mark.parametrize("case", SPREAD_CASES)
def test_spread_routing_is_stated_unless_its_brackets_are_decided(case):
    """Over a fixed member count, positive scores selected without a bias keep the weights' brackets
    size-independent: neither the route nor a routed use states spread routing. Growing members, a selection bias or
    signed scores leave it stated by both."""
    growing, positive, bias, members, top = SPREAD_CASES[case]
    graph = _spread_route(growing, positive, bias, members, top)
    route_op = next(op for op in graph.ops if op.kind == "route")
    stated = growing or not positive or bias
    routed = [op for op in graph.ops if "support_over" in op.attrs]
    assert routed and all((SPREAD_ROUTING in support_stated(op)) == stated for op in routed)
    assert (SPREAD_ROUTING in primitives.of(route_op).stated(route_op)) == stated
    d = derive_for(graph, ADAM)
    assert (SPREAD_ROUTING in d.stated) == stated
    assert [o.outcome for o in d.decided if o.name == SPREAD_ROUTING.name] == ([] if stated else ["derived"])


@pytest.mark.parametrize("case", ["fixed", "growing", "growing k"])
def test_a_flat_router_update_uses_the_summed_bound_at_init(case):
    """At init, member-private values read the summed router bound for fixed or growing selections."""
    graph = (topk_moe(True, growing_topk=True, normalize=True, top=2) if case == "growing k"
             else _spread_route(*SPREAD_CASES[case]))
    d = derive_for(graph, MUON, Assumptions(gradient_scale="init"))
    assert not any(isinstance(i, NotDerived) and "upstream of its scores" in i for i in d.issues)
    assert POLAR_ROUTER_ROWS in d.stated and SUMMED_ROUTER_UPDATE in d.stated
    assert FIXED_COUNT_ROUTER_UPDATE not in d.stated


@pytest.mark.parametrize("n", [8, 64, 512])
def test_a_biased_or_signed_route_breaks_the_fixed_member_brackets(n):
    """The executed route on the counterexamples above, over fixed N: a bias selecting the two scores 1/n of
    (1, 1/n, 1/n) gives a score gradient of order n, and signed scores (1, -1 + 1/n) normalise to weights (n, 1 - n),
    though every score is O(1) in RMS: the size-independent brackets need positive scores selected without a bias."""
    values = torch.tensor([[[1.0], [-1.0], [0.5]]], dtype=torch.float64)
    scores = torch.tensor([[1.0, 1 / n, 1 / n]], dtype=torch.float64, requires_grad=True)
    out = torch_ops.route(scores, values, 2, bias=torch.tensor([-2.0, 0.0, 0.0], dtype=torch.float64))
    out.sum().backward()
    assert scores.grad.abs().max().item() == pytest.approx(3 * n / 8)        # (v_e - u) / S, S = 2 / n
    signed = torch.tensor([[1.0, -1 + 1 / n]], dtype=torch.float64)
    assert torch_ops.route(signed, values[:, :2], 2).item() == pytest.approx(2 * n - 1)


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


def _top_router(top, normalize=True, readout=False):
    """A sigmoid router over 8 experts selecting ``top`` (a Dim), into a loss; ``readout``: also a dense read of the
    scores (an auxiliary path)."""
    g = Graph()
    d = g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    routed = g.route(scores, g.grouped(x, experts, d, "expert"), experts, top(g), "routed", normalize=normalize)
    g.loss(g.add(routed, g.linear(scores, d, "readout"), "out") if readout else routed)
    return g


@pytest.mark.parametrize("top, normalize, readout, ignored, executed", [
    (lambda g: g.dim("top", base_size=1), True, False, True, 1),
    (lambda g: g.dim("top", base_size=2), True, False, False, 2),
    (lambda g: g.dim("top", base_size=1), False, False, False, 1),
    (lambda g: g.dim("top", base_size=1, experts=1), True, False, False, 2),     # executed at twice the experts
    (lambda g: g.dim("top", base_size=1), True, True, False, 1),
], ids=["normalised k=1", "k=2", "unnormalised", "k grows", "auxiliary readout"])
def test_locally_constant_selection_weights_give_the_router_a_zero_gradient(top, normalize, readout, ignored,
                                                                            executed):
    """Normalised weights over a fixed selection vary on a (k - 1)-simplex: where k is one member at every size they
    are locally constant, the scores' gradient is identically zero and the router is invariant
    (`onset.invariant_params`), only locally (a finite change re-selects: not ``finite``); it is not stepped
    (`onset.untrained`, `Derivation.unstepped`); with k growing with the experts only, it is so
    where only width grows, and derive refuses (no single rule).
    Executed, its gradient is 0 up to rounding (float64: ~1e-16 of its terms) exactly where the structure says so, and
    not elsewhere."""
    from tensor_engine.onset import invariant_params
    graph = _top_router(top, normalize, readout)
    assert ("router" in invariant_params(graph)) == ignored
    assert "router" not in invariant_params(graph, finite=True)
    assert ("router" in untrained(graph)) == ignored
    if "router" in untrained(graph.along({"width": F_(1)})) and not ignored:     # k fixed at 1 where only width grows
        with pytest.raises(DerivationError, match=r"\['router'\] get an identically zero gradient where only width"):
            derive_for(graph, ADAM)         # no single rule (`test_a_reference_k_of_one_leaves_the_router_untrained...`)
    else:
        unstepped = derive_for(graph, ADAM).unstepped
        assert unstepped.get("router", ())[:1] == ((LOSS_INVARIANT_PARAMETER,) if ignored else ())
    torch.manual_seed(0)
    x, router = torch.randn(64, 16, dtype=torch.float64), torch.randn(16, 8, dtype=torch.float64, requires_grad=True)
    values = torch.einsum("pd,edf->pef", x, torch.randn(8, 16, 16, dtype=torch.float64))
    out = route(torch.sigmoid(x @ router), values, executed, normalize)
    if readout:
        out = out + torch.sigmoid(x @ router) @ torch.randn(8, 16, dtype=torch.float64)
    out.square().mean().backward()
    largest = router.grad.abs().max().item()
    assert largest < 1e-12 if ignored else largest > 1e-3


def _tied_router(cut: bool, top: int = 1) -> Graph:
    """A router tied to a dense use whose output is cut (``cut``: so the router gets no gradient at all) or read by the
    loss. Normalised top-1 routing (``top`` 1) is loss-invariant (`onset.invariant_params`): its routed use gets
    none."""
    g = Graph()
    d, experts = g.dim("d", width=1), g.dim("experts", base_size=8, experts=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    routed = g.route(scores, g.grouped(x, experts, d, "expert"), experts, g.dim("top", base_size=top), "routed")
    dense = g.linear(x, experts, "router_dense", shared="router")
    g.loss(g.add(routed, g.linear(g.stop_gradient(dense, "dense_cut") if cut else dense, d, "readout"), "out"))
    return g


@pytest.mark.parametrize("cut", [True, False], ids=["unstepped", "trained by its dense use only"])
def test_a_use_no_gradient_reaches_does_not_set_the_exposure(cut):
    """Exposures are read over the uses a gradient reaches (`Derivation.trained_uses`): the routed use's k / N is
    dropped whether the router gets no step (its dense use cut) or is trained by its dense use alone."""
    graph = _tied_router(cut)
    exposures = {op.output.name: op.attrs.get("exposure_scale") for op in graph.ops if op.param is not None
                 and op.param.name == "router"}
    assert exposures == {"router": -graph.dims["experts"].size, "router_dense": None}     # k / N on the routed use
    d = derive_for(graph, ADAM)
    assert d.grad["router"] is None and (d.params["router"].mu is None) == cut
    rules_by_param = parameterize(d, ADAM, training=TrainingScale())
    assert rules_by_param["router"].exposure == Exposure()
    assert (rules_by_param["router"].status is Status.UNSTEPPED) == cut
    assert ("router" in parameter_schedules(d, ADAM, TrainingScale())) != cut


def test_a_weight_trained_through_differently_exposed_uses_is_refused():
    """Top-2 routing reaches the routed use with a gradient too: the router's two trained uses see different data."""
    d = derive_for(_tied_router(cut=False, top=2), ADAM)
    assert {"router", "router_dense"} <= d.trained_uses
    with pytest.raises(DerivationError, match="router: parameter uses have different data exposures"):
        parameterize(d, ADAM, training=TrainingScale())
    with pytest.raises(DerivationError, match="router: parameter uses have different data exposures"):
        parameter_schedules(d, ADAM, TrainingScale())


def test_every_stepped_parameter_has_a_trained_use_read_off_its_own_gradient():
    """multi_stream's pre-projections get their gradient only with the copies broken (`solve._param_uses`' re-read):
    their uses are trained all the same, so every stepped parameter has an exposure and the rules render."""
    from tensor_engine.model_zoo.models import multi_stream
    d = derive_for(multi_stream(), ADAM)
    assert any(d.grad[op.output.name] is None for op in d.graph.ops if op.output.name in d.trained_uses)
    assert set(parameter_exposures(d.graph, d.trained_uses)) == d.stepped
    parameterize(d, ADAM, training=TrainingScale())


def _gated_copies() -> Graph:
    """W_pre shared by a read gate over exact copies (its gradient zero at the copies' symmetric point: identical at the
    block's start, the norm ignores the read's scalar) and a top-2 router's routed use (k / N of the data)."""
    g = Graph()
    width, n, vocab = g.dim("d", width=1), g.dim("experts", base_size=8, experts=1), g.dim("vocab")
    X = g.expand(g.linear(g.input("tokens", vocab), width, "embed"), (n, width), "copies", new=(0,))
    xh = g.norm(X, "xh", gain=False)
    h = g.norm(g.mix(g.act(g.linear(xh, (n,), "W_pre"), "sigmoid", name="A"), X, n, "read"), "ln")
    scores = g.act(g.linear(xh, n, "router", shared="W_pre"), "sigmoid", "scores")
    routed = g.route(scores, g.grouped(h, n, width, "expert"), n, g.dim("top", base_size=2), "routed")
    g.loss(g.linear(g.add(routed, h, "out"), vocab, "head"))
    return g


def test_a_use_zero_at_the_copies_symmetric_point_is_trained_only_where_they_may_break():
    """At the training scale the copies stay exact (their trained deviation is None): the gate use gets no gradient all
    run, so only the routed use's exposure is read. At the init scale the copies may yet break: the gate use is read with
    them broken, stated, and its exposure conflicts with the routed use's."""
    trained = derive_for(_gated_copies(), ADAM)
    assert trained.deviation[("copies", "experts")] is None and "W_pre" not in trained.trained_uses
    rule = parameterize(trained, ADAM, training=TrainingScale())["W_pre"]
    routed = next(op for op in trained.graph.ops if op.output.name == "router")
    assert rule.exposure == Exposure(routed.attrs["exposure_scale"], routed.attrs["exposure_constant"])
    at_init = derive_for(_gated_copies(), ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert at_init.grad["W_pre"] is None and {"W_pre", "router"} <= at_init.trained_uses
    assert any(i.startswith("use W_pre of a parameter is zero at the copies' symmetric point") for i in at_init.issues)
    with pytest.raises(DerivationError, match="W_pre: parameter uses have different data exposures"):
        parameterize(at_init, ADAM, training=TrainingScale())


@pytest.mark.parametrize("uses", ["router", ("not_a_use",)], ids=["bare str", "unknown name"])
def test_exposures_of_names_that_are_not_parameter_uses_are_refused(uses):
    with pytest.raises(ValueError, match="not parameter uses of the graph"):
        parameter_exposures(_tied_router(cut=False), uses)


def test_exposures_read_a_one_shot_iterable_of_uses_once():
    graph = _tied_router(cut=False)
    assert parameter_exposures(graph, iter(("router",))) == parameter_exposures(graph, ("router",)) != {}


@pytest.mark.parametrize("bias", [False, True])
def test_a_locally_invariant_router_keeps_its_gauge(bias):
    """A top-1 router before its selection is invariant only locally, so `rescaling` keeps it in the gauge it carries
    (W1 c, router and expert 1 / c): projected out, W1's rescaling would move the logits xW + b off their ranking."""
    from tensor_engine.calculus import ADAM as adam
    from tensor_engine.rescaling import gauges
    g = Graph()
    d, experts = g.dim("d", width=1), g.dim("experts", base_size=8, experts=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W1")
    logits = g.linear(h, experts, "router")
    if bias:
        logits = g.bias(logits, "router_bias", zero_init=False)
    g.loss(g.route(g.act(logits, "sigmoid", "scores"), g.grouped(h, experts, d, "expert"), experts,
                   g.dim("top", base_size=1), "routed"))
    (gauge,) = gauges(g, adam)
    assert gauge.basis == ({"W1": 1, "expert": -1, "router": -1},)


def _top1_scores(router: bool):
    """A normalised top-1 route whose scores are sigmoid(b + l): l a dense input, or (``router``) a linear of it."""
    g = Graph()
    d, experts = g.dim("d", width=1), g.dim("experts", base_size=8, experts=1)
    h = g.input("x", d, encoding="dense")
    logits = g.linear(h, experts, "router") if router else g.input("l", experts, encoding="dense")
    scores = g.act(g.bias(logits, "router_bias", zero_init=False), "sigmoid", "scores")
    g.loss(g.route(scores, g.grouped(h, experts, d, "expert"), experts, g.dim("top", base_size=1), "routed"))
    return g


@pytest.mark.parametrize("router", [False, True])
def test_locality_reaches_every_parameter_behind_a_top1_route(router):
    """A bias (and router) behind a normalised top-1 route is invariant only locally (a finite change re-selects),
    though the bias's own rule ignores it outright once its output's position shifts are: `finite` drops both, and
    `rescaling`, keeping them, finds no exact gauge."""
    from tensor_engine.onset import invariant_params
    from tensor_engine.rescaling import gauges
    graph = _top1_scores(router)
    assert invariant_params(graph) == ({"router_bias", "router"} if router else {"router_bias"})
    assert invariant_params(graph, finite=True) == frozenset()
    assert gauges(graph, ADAM) == []


def test_an_exactly_invariant_key_bias_stays_finite():
    """A key bias before a softmax is ignored whatever its value (an exact shift invariance, no `LOCAL`)."""
    from tensor_engine.onset import invariant_params
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd", width=1)
    h = g.input("x", d, encoding="dense")
    k = g.bias(g.linear(h, hd, "W_k"), "b_k")
    probs = g.softmax(g.contract(g.linear(h, hd, "W_q"), k, over=hd, name="scores"), "probs")
    g.loss(g.attend(probs, g.linear(h, d, "W_v"), "att"))
    assert invariant_params(g) == invariant_params(g, finite=True) == {"b_k"}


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
    (lambda g, x, e: (g.expand(x, (g.dim("n", base_size=2), *x.dims), "copies", new=(0,)).producer, 0), True),
    (lambda g, x, e: (g.expand(g.input("y", x.dims[1], encoding="dense"), x.dims, "spread", new=(0,)).producer, 0),
     False),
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
    with pytest.raises(DerivationError, match="carries the selections of routes first and second over experts: the count"):
        g.route(g.act(g.linear(x, experts, "router_b"), "sigmoid", "b"), read(g, values, "vb"), experts, top, "second")


def test_an_undeclared_op_on_a_routed_path_is_rejected(monkeypatch):
    """Whether an op keeps the selection is a primitive rule; an undeclared one fails loudly rather than reading as
    dense."""
    from tensor_engine.primitives.act import Act
    monkeypatch.setattr(Act, "elementwise", False)
    with pytest.raises(DerivationError, match="does not determine whether its input 0 keeps route routed.s selection"):
        _minimal_routed_positions()


def test_sparse_routing_changes_adams_expert_lr_below_one_routed_position():
    """Graph P_eff = t gave lr t^-1/2; routed P_eff = 1 gives the maximal-update lr t^-1."""
    graph = _minimal_routed_positions().along({"width": 1, "positions": 1, "experts": 2, "top": 0})
    rules_by_param = parameterize(derive_for(graph, ADAM), ADAM)
    assert rules_by_param["expert"].lr == Mono.of(t=-1)
    assert isinstance(rules_by_param["expert"].eps, Undetermined)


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


def _coherence_terms(logits, pre, cotangent, top, branches, uniform):
    """Selected summands and their squares for both gates through one routed pass."""
    gates = {branch: torch.ones_like(pre, requires_grad=True) for branch in branches}
    bias = None
    if uniform:     # equal weights, with selection imposed through the bias
        bias = torch.zeros_like(logits).scatter_(-1, logits.topk(top, dim=-1).indices, 1.0)
        logits = torch.ones_like(logits)
    scores = torch.sigmoid(gates["score"] * logits if "score" in gates else logits)
    values = torch.nn.functional.silu(gates["value"] * pre if "value" in gates else pre).unsqueeze(-1)
    gradients = torch.autograd.grad(route(scores, values, top, normalize=True, bias=bias),
                                    tuple(gates.values()), cotangent)
    terms = {}
    for branch, o in zip(gates, gradients):
        selected = o != 0
        terms[branch] = (o * o.sum(1, keepdim=True).sign())[selected], o[selected].square()
    return terms


@cache
def _inverse_coherences(experts, top, positions, seed, cases=COHERENCE_CASES, trials=1600, chunk=100, d=64):
    """{(branch, uniform): (1 / kappa^2, its standard error over chunk replicates)} for one member's sign update in the
    shipped-style executed route: scores sigmoid(x R) of the positions' own inputs select and (normalised) weight the
    members, values silu(x U). ``branch`` "value": a scalar per (position, member) gating the value's pre-activation;
    "score": one gating the router logit. kappa = E[o sign(sum_p o_p)] / rms(o) over the selected (position, member)
    summands o; ``uniform`` keeps the selection but replaces the weights by 1/k (the exact-law case). Every case reads
    the same draws, which a seed fixes. The gates share a routed pass per weighting and execution batch, then all
    selected terms of the original chunk are pooled into its estimate."""
    estimates = {case: [] for case in cases}
    batch = max(1, 2**21 // (positions * experts))    # cap the size of the dense gates used by autograd
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(trials // chunk):
            x = torch.randn(chunk, positions, d, dtype=torch.float64)
            router = torch.randn(chunk, d, experts, dtype=torch.float64) / math.sqrt(d)
            up = torch.randn(chunk, d, experts, dtype=torch.float64) / math.sqrt(d)
            cotangent = torch.randn(chunk, positions, 1, dtype=torch.float64)    # centred given the position's input
            drawn_logits, pre = x @ router, x @ up
            del x, router, up
            for uniform in dict.fromkeys(uniform for _, uniform in cases):
                branches = [branch for branch, u in cases if u == uniform]
                terms = [_coherence_terms(logits, v, g, top, branches, uniform)
                         for logits, v, g in zip(drawn_logits.split(batch), pre.split(batch), cotangent.split(batch))]
                for branch in branches:
                    signed, squares = zip(*(part[branch] for part in terms))
                    coherence = torch.cat(signed).mean() / torch.cat(squares).mean().sqrt()
                    estimates[branch, uniform].append(1 / coherence.item() ** 2)
            del drawn_logits, pre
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
    k_axis = moe_block().dims["topk"].size
    assert k_axis == Mono.of(granularity=1)
    # granularity: the members' outputs stay O(1) (the narrow experts' gate / up take the CLT init: their change rule
    # reads the stacked rows the gradient reaches, k x ff = n, not below their fan-in), the normalised sum of
    # k = granularity of them by k^(-1/2)
    d, _ = _moe_derived("sigmoid")
    assert d.forward["W_down"].get("granularity") == 0 and d.forward["routed"].get("granularity") == F_(-1, 2)
    # k fixed: the k x ff rows narrow below the fan-in, a contraction. The derived share of the stream's change built
    # through their transposes is below the whole change, so the members' outputs shrink by granularity^-1/2, not
    # the whole-change-built reading's granularity^-1
    for propagation, member in ((None, F_(-1, 2)), (Propagation(), -1)):
        d, _ = _derive(moe_block(fixed_top=True), propagation=propagation)
        assert d.forward["W_down"].get("granularity") == d.forward["routed"].get("granularity") == member


@pytest.mark.parametrize("normalize,alignment,scale", [
    (True, "aligned", Mono()), (True, "independent", Mono.of(topk=F_(1, 2))),
    (False, "aligned", Mono.of(topk=-1)), (False, "independent", Mono.of(topk=F_(-1, 2)))])
def test_derived_route_scale(normalize, alignment, scale):
    """With the route scale left to the engine: when the k selected members' changes add aligned (they are trained by
    the same output gradient), normalised weights need no scale (the change is k (1/k) dv); if they add independently,
    the scale must grow like k^(1/2) (HyperP's SqrtGate, DeepSeek's route_scale ~ sqrt(k) are this choice)."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts = g.dim("experts", base_size=2, topk=1, experts=1)
    topk = g.dim("topk", base_size=2, topk=1)    # reference k >= 2: a renormalised k = 1 has no router gradient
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
    """Its router's init margin vanishes along width: two-scale selection is stated beside boundary avoidance."""
    d, _ = _moe_derived("sqrt_softplus", opt)
    (_, ray), = _margin_reads(d).items()
    assert ray is not None
    names = {s.name for s in d.stated}
    assert {"spread routing weights", "uncorrelated selected members", "route margin", "router's own maximality",
            "two-scale selection", "boundary avoidance", "resonant base constants", "balanced exposure",
            "aligned members"} <= names


@pytest.mark.parametrize("every", [False, True], ids=["k<N", "k=N"])
def test_a_route_selecting_every_member_has_no_flip_term(every):
    """k = N at every size has no selection boundary: the change has no flip term (`route.FLIP`, the held reading's
    terms) and states none of what it rests on; k < N adds both."""
    graph = route_graph(every=every)
    op = next(op for op in graph.ops if op.kind == "route")
    xs = [Mono.of(width=F_(-1, 2 + i)) for i in range(3)]
    dxs = [Mono.of(width=F_(-1, 5)), None, Mono.of(width=F_(-2, 3))]

    def terms(held):
        return rules.delta(op, xs, dxs, None, _Context(Assumptions(held_selection=held), factor=Mono()))

    assert op.attrs["selects_all"] == every
    assert (terms(False) == terms(True)) == every, (terms(False), terms(True))
    flips = {"route margin"}
    names = {s.name for s in of(op).stated(op, Assumptions())}
    if every:
        assert flips.isdisjoint(names) and "boundary avoidance" not in names
    else:
        assert flips | {"boundary avoidance"} <= names


def test_held_reading_takes_the_held_changes_and_keeps_the_gradients():
    """`validate.held_reading`: the held evaluation's change rows and statements (no flip term, none of what it rests
    on), the derivation's forward and gradient rows. A bias stepping width^-1 depth^-1 over scores of width^-1 +
    depth^-1 re-selects (as test_piecewise's routing counterexample), so the flip term moves the routed change."""
    g = Graph()
    experts = g.dim("experts", base_size=3)
    x = g.input("x", experts)
    width, depth = Mono.of(width=1), Mono.of(depth=1)
    scores = g.add(g.scale(x, -width, "small_width"), g.scale(x, -depth, "small_depth"), "scores")
    g.loss(g.route(g.bias(scores, "b"), g.input("values", (experts, g.dim("fixed"))), experts, Mono(), "routed",
                   top_base_size=2))
    d = evaluate(g, {"b": rules.ParamScales(None, -width - depth)})
    held = held_reading(d)
    alone = evaluate_resolved(d.graph, d.scales, held.assumptions, d.evaluated_factors)
    assert held.assumptions.held_selection and held_reading(held) is held
    assert (held.delta, held.attained_delta, held.own) == (alone.delta, alone.attained_delta, alone.own)
    assert held.delta["routed"] != d.delta["routed"]
    assert (held.forward, held.grad, held.params) == (d.forward, d.grad, d.params)
    names = {s.name for s in held.stated}
    assert "route margin" in {s.name for s in d.stated} and "route margin" not in names
    assert {s.name for s in d.stated} - names == {"route margin"}


def test_the_flip_term_is_an_upper_bound_beside_an_attained_held_part():
    """The flip term rests on route_flip, unattained (`Claim.unattained`): the routed change's attained part is the held
    reading's, the flip's terms left out (`solve._attained_terms`), at any margin exponent; at beta = 2, whose flip
    roles are not beta = 1's, its rows read upper_only (`attainment.Table`), where a table without that default
    leaves them uncited."""
    held = derive_for(moe_block(), ADAM, Assumptions(held_selection=True)).attained_delta["routed"]
    assert held is not None
    assert _moe_derived("sigmoid")[0].attained_delta["routed"] == held
    d, sets = nondegeneracy.witnesses(lambda: derive_for(moe_block(), ADAM, Assumptions(route_margin_exponent=2)))
    assert d.attained_delta["routed"] == held
    flips = [r for s in sets for r in s.rows if any(key.source == ROUTE_FLIP.name for key in r.cited)]
    assert flips and {key.role for r in flips for key in r.cited} & {"dx2+factor+x0+x1-x2", "dx2+factor+x1-x2"}
    assert {nondegeneracy.row_status(r)[0] for r in flips} == {"upper_only"}
    # the reason names the lower sides the reading leaves out, which nothing states
    assert all(any(reason.endswith(ROUTE_FLIP.unattained) for reason in nondegeneracy.row_status(r)[1]) for r in flips)
    assert "Gram hypothesis" in ROUTE_FLIP.unattained and "crossing's lower side" in ROUTE_FLIP.unattained
    listed = dict(attainment.attains_table())
    assert {nondegeneracy.row_status(r, listed)[0] for r in flips} == {"uncited"}


def _margin_reads(d):
    """The derivation's selection-margin reads (`primitives.base.margin_reads`) with their regime (`regimes`)."""
    return {r: ray for r, ray in d.regimes().items() if r.what == "selection margin"}


def test_a_route_ranking_identically_zero_at_init_is_refused():
    """A zero-init router ties every position: the selection's margin is 0 surely (p22 eq. 38), refused as an exact
    degeneracy at init (`onset.Onset.tied`); k = N has no selection boundary, so the same init derives."""
    with pytest.raises(DegenerateInit, match=r"make the ranking of \['routed'\] identically zero at "
                                             r"init in some block"):
        derive_for(moe_block("sigmoid"), ADAM, init={"W_router": "zero"})
    every = derive_for(route_graph(every=True, members_base=2), ADAM, init={"W_scores": "zero"})
    assert not _margin_reads(every) and "boundary avoidance" not in {s.name for s in every.stated}


def test_a_zero_router_with_a_selection_bias_is_refused_on_the_bias_condition():
    """With a selection bias b the ranking is scores + b, b outside the graph: a zero router ties every position only
    while b is equal across members at init, and the refusal says so. It names the zero parameters the ranking is
    computed from (the router), not every zero one (an expert's down projection)."""
    g = Graph()
    members = g.dim("members", base_size=4, experts=1)
    hidden = g.dim("hidden", width=1)
    source = g.input("source", g.dim("in", width=1), encoding="dense")
    scores = g.act(g.linear(source, members, "W_scores"), "sigmoid", "scores")
    values = g.linear(source, (members, hidden), "W_values")
    routed = g.route(scores, values, members, g.dim("top", base_size=1), "routed", selection_bias=True)
    g.loss(g.linear(routed, g.dim("classes"), "W_out"))
    with pytest.raises(DegenerateInit) as refused:
        derive_for(g, ADAM, init={"W_scores": "zero", "W_values": "zero"})
    message = str(refused.value)
    assert message.startswith("zero-initialised parameters ['W_scores'] make the ranking of ['routed']")
    assert "with a selection bias b: while b is equal across members at init" in message


@pytest.mark.parametrize("reshaped", [False, True], ids=["direct", "identity reshape"])
def test_a_route_ranking_copied_across_the_members_is_refused(reshaped):
    """One score per position broadcast to every member (an expand along the members dim) ties every position at any
    init: refused like a zero ranking (`onset.Onset.copied`), naming the copies, also through an identity reshape (a
    copy-carrying op, `Primitive.carries_copies`); member-specific scores derive."""
    def graph(copied):
        g = Graph()
        members = g.dim("members", base_size=4, experts=1)
        source = g.input("source", g.dim("in", width=1), encoding="dense")
        logits = g.expand(g.linear(source, (), "W_s"), (members,), "copies", new=(0,)) if copied else g.linear(
            source, members, "W_s")
        if reshaped:
            logits = g.reshape(logits, (members,), "same")
        values = g.linear(source, (members, g.dim("hidden", width=1)), "W_values")
        routed = g.route(g.act(logits, "sigmoid", "scores"), values, members, g.dim("top", base_size=1), "routed")
        g.loss(g.linear(routed, g.dim("classes"), "W_out"))
        return g

    with pytest.raises(DegenerateInit, match=r"^the ranking of 'routed' is identical copies along 'members' at init "
                                             r".*every position ties"):
        derive_for(graph(True), ADAM)
    derive_for(graph(False), ADAM)


@pytest.mark.parametrize("copied_write", [False, True], ids=["member-specific write", "copied write"])
def test_a_ranking_copied_in_the_first_block_is_refused(copied_write):
    """A stream started as copies along the members, ranked directly: the first block's query ties whatever the later
    blocks write (a member-specific write makes only their rankings differ), so it is refused either way: a later block
    cannot establish boundary avoidance at an earlier query (`onset._init_blocks` reads every block's)."""
    g = Graph()
    members, hidden = g.dim("members", base_size=4, experts=1), g.dim("hidden", width=1)
    start = g.expand(g.linear(g.input("tokens", g.dim("vocab")), (), "embed"), (members,), "copies", new=(0,))
    h = g.stream(start, "stream", depth=Mono.of(depth=1))
    routed = g.route(g.act(h, "sigmoid", "scores"), g.linear(h, (members, hidden), "W_values"), members,
                     g.dim("top", base_size=1), "routed")
    y = (g.expand(g.linear(routed, (), "W_back"), (members,), "write", new=(0,)) if copied_write
         else g.linear(routed, members, "W_back"))
    g.loss(g.linear(g.residual(h, y, "res"), g.dim("classes"), "W_out"))
    with pytest.raises(DegenerateInit, match=r"^the ranking of 'routed' is identical copies along 'members'"):
        derive_for(g, ADAM)


def _consensus_stream(logits: str, eps: float) -> Graph:
    """Member-specific streams mixed by a hyper-residual whose Sinkhorn logits are a zero-init projection
    (``logits="zero"``), a random one ("random") or one member vector of all streams expanded over the rows
    ("expanded": logits z_jk = v_k), and whose write coefficients are sigmoids of zero logits; block two's routing
    scores are one projection shared by the members."""
    g = Graph()
    members, hidden = g.dim("members", base_size=4), g.dim("hidden", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("vocab")), (members, hidden), "embed"), "stream",
                 depth=Mono.of(depth=1))
    x = g.norm(h, "xh", gain=False)
    z = (g.expand(g.linear(x, (members,), "W_mix"), (members, members), "Z", new=(0,)) if logits.startswith("expanded")
         else g.linear(x, (members, members), "W_mix", zero_init=logits == "zero"))
    if logits == "expanded, zero bias":
        z = g.bias(z, "b_mix")
    mixing = g.sinkhorn(z, members, members, "M", eps=eps)
    write = g.act(g.linear(x, (members,), "W_write", zero_init=True), "sigmoid", name="C")
    scores = g.act(g.linear(x, (), "W_scores", over=(hidden,)), "sigmoid", name="scores")
    routed = g.route(scores, g.linear(x, hidden, "W_values", over=(hidden,)), members, g.dim("top", base_size=2),
                     "routed")
    out = g.hyper_residual(h, mixing, write, g.linear(routed, hidden, "W_branch"), "res")
    g.loss(g.linear(g.norm(out, "xf", gain=False), g.dim("classes"), "W_out"))
    return g


@pytest.mark.parametrize("logits,eps,consensus", [("zero", 0.0, True), ("zero", 0.1, True), ("random", 0.0, False),
                                                  ("expanded", 0.0, True), ("expanded", 0.1, False),
                                                  ("expanded, zero bias", 0.0, True)],
                         ids=["uniform mixing", "uniform mixing, positive eps", "random mixing",
                              "expanded logits", "expanded logits, positive eps", "expanded logits, zero bias"])
def test_a_ranking_tied_only_after_a_consensus_block_is_refused(logits, eps, consensus):
    """The first block's streams differ, so its scores do; with zero logits the mixing is constant (at any eps: its
    column sums only scale the consensus) and the writes equal, so every stream is the same after one block and block
    two's scores tie: refused at that query (a first-block check misses it). Logits constant along the rows only (an
    expanded member vector) make the mixing constant too at eps = 0 (every column normalises to 1/n), so they are
    refused; at eps > 0 column k keeps its own m_k and target k reads m_k sum_j X_j: no consensus, as with a random
    mixing, and it derives (`Sinkhorn.copy_flow`). A zero bias after them is one for every copy: still refused."""
    g = _consensus_stream(logits, eps)
    assert 0 not in copies.exact_axes(g)["scores"]
    if consensus:
        with pytest.raises(DegenerateInit, match=r"^the ranking of 'routed' is identical copies along 'members' at "
                                                 "init in some block"):
            derive_for(g, ADAM)
    else:
        assert onset.onset(g, strict=False).copied == {}
        assert derive_for(g, ADAM).params


@pytest.mark.parametrize("zero_embed", [True, False], ids=["zero start", "random start"])
def test_a_ranking_zero_only_in_the_first_block_is_refused(zero_embed):
    """A zero-initialised stream ranked directly, written by a block whose values do not read it: block one's ranking is
    zero (every member ties) though the later blocks' are not, so the stream is not zero at every block, and the first
    query is refused; started random, it derives."""
    g = Graph()
    members, hidden = g.dim("members", base_size=4, experts=1), g.dim("hidden", width=1)
    tokens = g.input("tokens", g.dim("vocab"))
    h = g.stream(g.linear(tokens, members, "embed", zero_init=zero_embed), "stream", depth=Mono.of(depth=1))
    routed = g.route(g.act(h, "sigmoid", "scores"), g.linear(tokens, (members, hidden), "W_values"), members,
                     g.dim("top", base_size=1), "routed")
    g.loss(g.linear(g.residual(h, g.linear(routed, members, "W_back"), "res"), g.dim("classes"), "W_out"))
    assert not onset._zeros(g, {p: p == "embed" and zero_embed for p in g.params})["stream"]
    if zero_embed:
        with pytest.raises(DegenerateInit, match=r"make the ranking of \['routed'\] identically zero at "
                                                 r"init in some block"):
            derive_for(g, ADAM)
    else:
        assert derive_for(g, ADAM).params


def test_a_ranking_member_specific_at_every_query_derives():
    """The same stream started member-specific (a member-indexed embedding): no query's ranking is copies, so it
    derives, and boundary avoidance stays stated."""
    g = Graph()
    members, hidden = g.dim("members", base_size=4, experts=1), g.dim("hidden", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("vocab")), members, "embed"), "stream", depth=Mono.of(depth=1))
    routed = g.route(g.act(h, "sigmoid", "scores"), g.linear(h, (members, hidden), "W_values"), members,
                     g.dim("top", base_size=1), "routed")
    g.loss(g.linear(g.residual(h, g.linear(routed, members, "W_back"), "res"), g.dim("classes"), "W_out"))
    assert 0 not in copies.exact_axes(g)["scores"]
    assert "boundary avoidance" in {s.name for s in derive_for(g, ADAM).stated}


def _stacked_moe(squashed: bool = False) -> Graph:
    """Two MoE blocks whose expert hidden width is fixed (output-like expert maps, init below their trained scale) and
    whose fused up projection is read through a reshape, as Qwen3-MoE's; ``squashed``: each routed sum read by a tanh
    before the residual add."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    experts, top = g.dim("experts", base_size=4), g.dim("top", base_size=2)
    halves, ff, fused = g.dim("halves", base_size=2), g.dim("ff", base_size=8), g.dim("fused", base_size=16)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    for i in range(2):
        x = g.norm(h, f"ln{i}")
        scores = g.feature_softmax(g.linear(x, experts, f"router{i}"), experts, f"scores{i}")
        up = g.reshape(g.grouped(x, experts, fused, f"up{i}"), (experts, halves, ff), f"view{i}")
        hidden = g.reshape(g.act(up, "silu", f"hidden{i}"), (experts, fused), f"merge{i}")
        values = g.grouped(hidden, experts, d, f"down{i}")
        routed = g.route(scores, values, experts, top, f"routed{i}", normalize=False)
        h = g.add(h, g.act(routed, "tanh", f"squash{i}") if squashed else routed, f"res{i}")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    return g


def test_an_unattained_flip_term_keeps_the_attained_change_below_it():
    """The first route's flip term is only an upper bound (`route margin`), so the changes downstream of it are partly
    unattained; their attained part still reaches the second block: the reshape of its expert map keeps the map's
    attained update, so its silu read is nondegenerate and the desiderata do not conflict with stability."""
    d = derive_for(_stacked_moe(), ADAM)
    assert "route margin" in {s.name for s in d.stated}
    # the second route's own change, partly unattained below the first flip, keeps its attained part (master: none)
    assert d.attained_delta["routed1"] == Mono()
    assert d.attained_delta["view1"] == d.delta["view1"] == Mono()
    (read,) = [r for r in d.reads if r.tensor == "view1"]
    assert read.attained_scale(d) == Mono()
    assert not d.desiderata_conflicts


def test_an_attained_change_with_an_unattained_part_is_read_uncancelled_unless_that_part_is_smaller():
    """A read met only through the attained part of a change rests on that part not being cancelled by the unattained
    rest: decided where the rest is strictly smaller (the first route's own change, read by its tanh: the flip term
    n^-1/2 under the held Theta(1)), stated otherwise (the second block's reads below the flip, where the unattained
    part is bounded only by the whole change, and the second route's tanh: its attained change, through an exact
    minimum at the attained-change variables that joins the LP, `solve._attained_change`, is Theta(1) beside an
    unattained part of the same size)."""
    d = derive_for(_stacked_moe(squashed=True), ADAM)
    first, second = ([r for r in d.reads if r.tensor == name] for name in ("routed0", "routed1"))
    assert first[0].change_attained and not Mono().le(d.forward["routed0"] + first[0].gain)
    assert d.attained_delta["routed0"] == Mono() and d.unattained_delta["routed0"] == Mono.of(width=Fraction(-1, 2))
    assert second[0].change_attained and d.regimes()[second[0]] is None
    assert d.attained_delta["routed1"] == d.unattained_delta["routed1"] == Mono()
    uncancelled = solve._uncancelled_reads(d)
    assert {(r.op, r.tensor) for r in uncancelled} == {("scores1", "router1"), ("hidden1", "view1"),
                                                         ("squash1", "routed1")}
    (stated,) = [s for s in d.stated if s.name == "attained change not cancelled"]
    assert stated == attained_change_uncancelled([f"{r.tensor} (read by {r.op})" for r in uncancelled]
                                                 + [f"{name} (non-lazy)" for name in d.uncancelled_non_lazy()])
    assert all(stated in d.param_stated[name] for name in ("router1", "up1"))


def test_a_vanishing_init_margin_is_a_diagnostic_on_its_ray():
    """The MoE block's router is output-like (its fan-out, the experts, fixed in width): its logits' init scale vanishes
    against their trained scale along width, the singular lr -> 0 limit of p22 Counterexample B. `lint` reports it as a
    diagnostic, read from the derivation, apart from the derivation's failures (not enforced)."""
    d, _ = _moe_derived("sigmoid")
    op = next(op for op in d.graph.ops if op.kind == "route")
    ranking = rules.operands(op)[-1].name
    ratio = d.forward[ranking] - d.trained(ranking)
    assert ratio.get("width") < 0
    (read, ray), = _margin_reads(d).items()
    assert read.diagnostic and not read.enforced and read.tensor == ranking and ray == _vanishing_ray(ratio)
    (found,) = [f for f in lint(d.graph, ADAM, derivation=d)
                if f.kind == "vanishing" and "selection margin" in f.reason]
    assert found.scaling == f"the read is {ratio}, vanishing on the ray {ray_label(ray)}"
    assert [i for i in d.diagnostic_issues() if "selection margin" in i] and not d.degenerate_issues()


@pytest.mark.parametrize("graph", [lambda: topk_moe(True), lambda: route_graph(every=True, members_base=2)],
                         ids=["O(1) logits", "k=N"])
def test_a_margin_kept_at_its_trained_scale_or_no_selection_is_not_reported(graph):
    """A hidden-like router (experts growing with width) keeps its logits' init at their trained scale on every ray: its
    margin read is nondegenerate; k = N selects every member at every size and reads no margin."""
    d = derive_for(graph(), ADAM)
    reads = _margin_reads(d)
    assert all(ray is None for ray in reads.values()) and bool(reads) == any(map(rules.reselects, d.graph.ops))
    assert not [issue for issue in d.diagnostic_issues() if "selection margin" in issue]


def _replaced(d):
    """The derivation's failed replacements of boundary avoidance by two-scale selection (`Route.upstream_stated`)."""
    return [o for o in d.decided if o.name == BOUNDARY_AVOIDANCE.name and o.outcome is Decision.FAILED]


@pytest.mark.parametrize("pinned", [False, True], ids=["engine router", "pinned gap"])
def test_a_vanishing_init_margin_states_the_two_scale_selection(pinned):
    """`route_flips`' MoE under the engine's router (init n^-1): its logits' init vanishes against their change, so a
    member never selected keeps coarse score 0 and the derivation states p34 Theorem 8's lexicographic selection beside
    boundary avoidance, which stays (Theorem 8 is not formalised: its replacement is recorded failed); pinned to a
    Theta(1) gap the init does not vanish and boundary avoidance is stated alone. The trigger is the derivation's own
    forward and change at the ranking tensor."""
    _, d, rendered = route_flips.traced_rules(pinned=pinned)
    (read, ray), = _margin_reads(d).items()
    vanishing = not d.trained(read.tensor).le(d.forward[read.tensor])     # the input is Theta(1) either way
    assert vanishing == (ray is not None)
    assert (d.forward[read.tensor] == Mono()) == pinned != vanishing     # pinning holds the logits Theta(1)
    assert BOUNDARY_AVOIDANCE in d.stated and (TWO_SCALE_SELECTION in d.stated) == vanishing
    for statements in (d.param_stated[route_flips.ROUTER], rendered[route_flips.ROUTER].assumes):
        assert ({BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION} & set(statements)) == (
            {BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION} if vanishing else set())
    assert [o.reason for o in _replaced(d)] == ([f"route: two-scale selection would order its vanishing margin's ties "
                                                 "(p34 Theorem 8, not formalised)"] if vanishing else [])


class _AbsRouterMoE(route_flips.MoE):
    """`route_flips.MoE` ranking |router(a)|: not order-preserving, so the ranking is not a linear readout."""

    def forward(self, x):
        h = self.embed(x)
        a = self.norm(h)
        values = grouped_linear(F.gelu(grouped_linear(a, self.w_up)), self.w_down, batched=True)
        return self.head(self.norm_f(h + route(torch.abs(self.router(a)), values, self.top)))


class _BiasedRouterMoE(route_flips.MoE):
    """`route_flips.MoE` selecting on its scores plus a zero buffer bias (`AuxFreeBias`'s init)."""

    def __init__(self, width: int):
        super().__init__(width)
        self.register_buffer("bias", torch.zeros(route_flips.EXPERTS))

    def forward(self, x):
        h = self.embed(x)
        a = self.norm(h)
        values = grouped_linear(F.gelu(grouped_linear(a, self.w_up)), self.w_down, batched=True)
        return self.head(self.norm_f(h + route(torch.sigmoid(self.router(a)), values, self.top, bias=self.bias)))


def _traced_derivation(model, optimizer=ADAM):
    """``model`` (a `route_flips.MoE` class) traced at widths 32, 64, and its derivation."""
    traced = trace(model, route_flips.example, (32, 64), {"x": "BTF"},
                   scale_bases={"batch": route_flips.BATCH, "tokens": route_flips.BASE_TOKENS})
    return traced, derive_for(traced.graph, optimizer)


def test_a_vanishing_margin_off_a_linear_readout_keeps_boundary_avoidance():
    """|U h|'s top-k is not the Gaussian lexicographic rule of (coarse, U h) (it selects by |U h|): its margin still
    vanishes (reported), but two-scale selection is not stated; boundary avoidance stays, unestablished there."""
    _, d = _traced_derivation(_AbsRouterMoE)
    (_, ray), = _margin_reads(d).items()
    assert ray is not None and TWO_SCALE_SELECTION not in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert not _replaced(d)


class _DecreasingRouterMoE(route_flips.MoE):
    """The shipped decreasing retention gate used as router scores."""

    def forward(self, x):
        h = self.embed(x)
        a = self.norm(h)
        values = grouped_linear(F.gelu(grouped_linear(a, self.w_up)), self.w_down, batched=True)
        return self.head(self.norm_f(h + route(bounded_decay(self.router(a)), values, self.top)))


def test_a_decreasing_ranking_map_states_two_scale_selection_on_the_reversed_order():
    """Decreasing scores select the bottom logits: a never-selected row still gets no gradient, and the selection is
    the lexicographic top-k of the negated (coarse, fresh) pair (`route_two_scale` with phi(-x), strictly increasing),
    so two-scale selection is stated beside boundary avoidance as for increasing scores."""
    _, d = _traced_derivation(_DecreasingRouterMoE)
    op = next(op for op in d.graph.ops if op.kind == "route")
    assert rules.ranking_tensor(op.inputs[0]).name == route_flips.ROUTER
    assert row_keeping_use(op, d.graph).output.name == route_flips.ROUTER
    (read, ray), = _margin_reads(d).items()
    assert read.tensor == route_flips.ROUTER and ray is not None
    rule = parameterize(d, ADAM)[route_flips.ROUTER]
    for statements in (d.stated, d.param_stated[route_flips.ROUTER], rule.assumes):
        assert {BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION} <= set(statements)
    logits = torch.tensor([-3.0, 2.0, 1.0, -0.5], dtype=torch.float64) / 8
    assert set(torch.topk(bounded_decay(logits), 2).indices.tolist()) == {0, 3}
    assert set(torch.topk(-logits, 2).indices.tolist()) == {0, 3}


@pytest.mark.parametrize("outer", ["identity", "sigmoid"])
@pytest.mark.parametrize("mu", [Fraction(-3, 2), Fraction(-2)])
def test_a_decreasing_ranking_map_preserves_the_flip_exponent(outer, mu):
    """An O(1) score baseline must not hide the n^-1/2 contrast: equal-size steps allow an O(1) flip;
    smaller steps read the root of their ratio to that contrast, rather than to the baseline."""
    g = Graph()
    members, top = g.dim("members", base_size=4), g.dim("top", base_size=2)
    h = g.input("h", g.dim("hidden", width=1), encoding="dense")
    z = g.linear(h, members, "U")
    scores = g.act(g.act(z, "bounded_decay", "decay"), outer, "scores")
    values = g.input("values", (members, g.dim("features", base_size=4)), encoding="dense")
    routed = g.route(scores, values, members, top, "routed")
    g.loss(routed)
    d = evaluate(g, {"U": rules.ParamScales(Mono.of(width=-1), Mono.of(width=mu), Mono.of(width=mu))})
    margin, step = Mono.of(width=Fraction(-1, 2)), Mono.of(width=mu + 1)
    assert d.forward[z.name] == margin and d.delta[z.name] == step
    assert d.forward[scores.name] == ONE and d.delta[scores.name] == step
    assert d.delta[routed.name] == (step - margin) / 2
    assert {"route margin", "boundary avoidance"} <= {s.name for s in d.stated}


@pytest.mark.parametrize("n", [256, 4096])
def test_a_decreasing_router_has_a_nonvanishing_one_step_flip(n):
    """The sibling test's derived O(1) flip at mu = -3/2, executed: SGD at n^-3/2 swaps an orthonormal member at
    contrast n^-1/2 through the decreasing gate."""
    h = torch.ones(n, dtype=torch.float64)
    z = torch.tensor([-3.0, 2.0, 1.0, -0.5], dtype=torch.float64) / math.sqrt(n)
    w = (z[:, None] / n).expand(4, n).clone().requires_grad_()
    values = torch.eye(4, dtype=torch.float64)
    coefficients = torch.tensor([1.0, 1.0, 1.0, 9.0], dtype=torch.float64)
    scores = bounded_decay(w @ h)
    assert set(scores.topk(2).indices.tolist()) == {0, 3}
    before = route(scores[None], values[None], 2)[0]
    (before * coefficients).sum().backward()
    torch.optim.SGD([w], lr=n ** -1.5).step()
    scores = bounded_decay(w @ h)
    assert set(scores.topk(2).indices.tolist()) == {0, 2}
    after = route(scores[None], values[None], 2)[0]
    # |(log phi)'| <= 5/4 and the initial logit gap is 2.5/sqrt(n) < log(2)/(5/4), so its weight exceeds 1/3.
    assert before[3] > 1 / 3 and after[3] == 0
    assert torch.linalg.vector_norm(after - before) > 1 / 3


def test_a_zero_selection_bias_reads_the_scores_contrast():
    """A zero (equal) selection bias leaves the order the logits': their init reading vanishes as without a bias, so
    two-scale selection is stated; it holds only while the bias stays equal, so no replacement is recorded."""
    _, d = _traced_derivation(_BiasedRouterMoE)
    for statements in (d.stated, d.param_stated[route_flips.ROUTER],
                       parameterize(d, ADAM)[route_flips.ROUTER].assumes):
        assert {BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION} <= set(statements)
    assert not _replaced(d)


def _mixed_ranking_reads():
    """Two routes over a shared input parameter: one keeps its never-selected rows at init, the other's logits a second
    loss also reads; a third loss branch is independent."""
    g = Graph()
    one, hidden = g.dim("one", base_size=1), g.dim("hidden", width=1)
    top = g.dim("top", base_size=2)
    x = g.input("x", one, encoding="dense")
    h = g.linear(x, hidden, "shared")
    for name in ("excluded", "read"):
        members = g.dim(f"{name}_members", base_size=8)
        values = g.input(f"{name}_values", (members, one), encoding="dense")
        z = g.linear(h, members, name)
        g.loss(g.route(g.act(z, "sigmoid", f"{name}_scores"), values, members, top, f"{name}_route"))
    g.loss(g.tensors["read"])
    g.loss(g.linear(x, one, "independent"))
    return g


def test_selection_premises_follow_each_ranking_read_to_its_parameters():
    """Two-scale selection, with boundary avoidance beside it, reaches the parameters upstream of the route whose rows
    stay at init, including one shared with the other route; boundary avoidance stays stated for the derivation."""
    g = _mixed_ranking_reads()
    d = derive_for(g, ADAM, init={"excluded": Mono.of(width=-1), "read": Mono.of(width=-1)})
    for name in ("excluded", "read"):
        assert d.forward[name] == Mono.of(width=Fraction(-1, 2)) and d.trained(name) == ONE
    assert [row_keeping_use(g.tensors[f"{name}_route"].producer, g) is not None for name in ("excluded", "read")] == [
        True, False]
    premises = {BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION}
    assert premises <= set(d.stated)
    for name, expected in (("shared", premises), ("excluded", premises), ("read", set()), ("independent", set())):
        assert premises & set(d.param_stated.get(name, ())) == expected
    assert [o.reason for o in _replaced(d)] == ["excluded_route: two-scale selection would order its vanishing "
                                                "margin's ties (p34 Theorem 8, not formalised)"]


def test_a_schedule_keeps_both_selection_premises():
    """A schedule moving the router's lr along duration keeps both premises on the router's rule: each run still has a
    fixed lr (Theorem 8's setting), and boundary avoidance is never dropped."""
    _, d, _ = route_flips.traced_rules()
    held, scheduled = parameterize(d, ADAM), parameterize(d, ADAM, training=route_flips.WEAK)
    lr = scheduled[route_flips.ROUTER].lr
    assert isinstance(lr, Undetermined) or lr.axes & {"batch", "tokens"}
    for rule in (held[route_flips.ROUTER], scheduled[route_flips.ROUTER]):
        assert {BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION} <= set(rule.assumes)


class _SoftmaxRouterMoE(route_flips.MoE):
    """`route_flips.MoE` ranking a softmax of its logits, gated unnormalised: the shared denominator moves every row."""

    def forward(self, x):
        h = self.embed(x)
        a = self.norm(h)
        values = grouped_linear(F.gelu(grouped_linear(a, self.w_up)), self.w_down, batched=True)
        return self.head(self.norm_f(h + route(torch.softmax(self.router(a), -1), values, self.top, normalize=False)))


class _AuxReadMoE(route_flips.MoE):
    """`route_flips.MoE` whose output also reads tanh of the logits through a head of its own."""

    def __init__(self, width: int):
        super().__init__(width)
        self.aux = torch.nn.Linear(route_flips.EXPERTS, route_flips.CLASSES, bias=False)

    def forward(self, x):
        h = self.embed(x)
        a = self.norm(h)
        values = grouped_linear(F.gelu(grouped_linear(a, self.w_up)), self.w_down, batched=True)
        z = self.router(a)
        return self.head(self.norm_f(h + route(torch.sigmoid(z), values, self.top))) + self.aux(torch.tanh(z))


def _never_selected_rows(model_class, opt):
    """Over five steps of ``opt``'s engine rules (float64, one position, k = 2 of 8): the router rows of the members
    never selected divided entrywise by their init rows, and the router's rule."""
    traced, d = _traced_derivation(model_class, opt)
    rendered = parameterize(d, opt)
    scale = {"width": 64}
    with route_flips.default_dtype(torch.float64):
        torch.manual_seed(0)
        model = model_class(64)
        traced.init_(model, rendered, scale)
        groups = traced.param_groups(model, rendered, scale, base_lr=1e-2, base_eps=1e-8, base_betas=route_flips.BETAS,
                                     optimizer=opt)
        traced.apply_multipliers(model, rendered, scale, factors=d.factors)
        optimizer = EngineOptimizer(groups)
        x, y = torch.randn(1, 1, route_flips.INPUTS), torch.randint(0, route_flips.CLASSES, (1, 1))
        w0, selected = route_flips.router_weight(model).detach().clone(), set()
        for _ in range(5):
            selected |= set(torch.topk(model.router(model.norm(model.embed(x))).flatten(), 2).indices.tolist())
            optimizer.zero_grad()
            F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
            optimizer.step()
        w = route_flips.router_weight(model).detach()
    never = [e for e in range(route_flips.EXPERTS) if e not in selected]
    assert never
    return d, torch.stack([w[e] / w0[e] for e in never]), next(r for n, r in rendered.items() if n.startswith("router."))


@pytest.mark.parametrize("model_class", [_SoftmaxRouterMoE, _AuxReadMoE], ids=["softmax", "aux reader"])
def test_a_ranking_moving_unselected_rows_states_boundary_avoidance_alone(model_class):
    """A softmax's shared denominator under an unnormalised gate, or another reader of the logits, gives a never-selected
    member's row a gradient (p34 Lemma 5 fails): its margin vanishes as for `route_flips.MoE`, yet two-scale selection
    is not stated and boundary avoidance stays; Adam moves those rows off any common factor of their init."""
    d, factors, _ = _never_selected_rows(model_class, ADAM)
    (_, ray), = _margin_reads(d).items()
    assert ray is not None and TWO_SCALE_SELECTION not in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert not torch.allclose(factors, factors[0, 0].expand_as(factors), rtol=1e-3, atol=0)


def test_a_late_auxiliary_loss_on_the_logits_drops_two_scale_selection():
    """A logits loss registered after the route gives every row a gradient: the derivation reads the whole graph, so
    two-scale selection is not stated, though the route kept its rows at init when it was built."""
    g = Graph()
    hidden, one = g.dim("hidden", width=1), g.dim("one", base_size=1)
    members = g.dim("members", base_size=8)
    h = g.input("h", hidden, encoding="dense")
    z = g.linear(h, members, "U")
    values = g.grouped(g.input("x", one, encoding="dense"), members, one, "V")
    g.params["V"].trainable = False
    routed = g.route(g.act(z, "sigmoid", "scores"), values, members, g.dim("top", base_size=2),
                     "routed", scale=ONE)
    g.loss(routed)
    init = {"U": Mono.of(width=-1)}
    assert TWO_SCALE_SELECTION in derive_for(g, ADAM, init=init).stated
    g.loss(z)
    assert row_keeping_use(routed.producer, g) is None
    d = derive_for(g, ADAM, init=init)
    assert d.forward[z.name] == Mono.of(width=Fraction(-1, 2)) and d.trained(z.name) == ONE
    (read, ray), = _margin_reads(d).items()
    assert read.tensor == z.name and ray is not None
    assert BOUNDARY_AVOIDANCE in d.stated and TWO_SCALE_SELECTION not in d.stated and not _replaced(d)


@pytest.mark.parametrize("tied", [False, True], ids=["per layer", "depth-tied"])
def test_a_depth_tied_router_keeps_boundary_avoidance_alone(tied):
    """A router tied across depth is one matrix read by every layer's route: a row one layer never selects moves through
    another layer's selection, so its rows are not kept at init and two-scale selection is not stated."""
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    members, top = g.dim("members", base_size=8), g.dim("top", base_size=2)
    h = g.stream(g.input("x", n, encoding="dense"), "stream", depth=Mono.of(depth=1))
    a = g.norm(h, "ln")
    z = g.linear(a, members, "U")
    routed = g.route(g.act(z, "sigmoid", "scores"), g.grouped(a, members, n, "V"), members, top, "routed")
    g.loss(g.linear(g.residual(h, routed, "res"), g.dim("out", base_size=8), "head"))
    if tied:
        g.tie_depth("U")
    d = derive_for(g, ADAM, init={"U": Mono.of(width=-1)})
    assert (row_keeping_use(routed.producer, g) is None) == tied
    assert BOUNDARY_AVOIDANCE in d.stated and (TWO_SCALE_SELECTION in d.stated) != tied


@pytest.mark.parametrize("coupled", [False, True], ids=["no l2", "gradient-coupled l2"])
def test_gradient_coupled_l2_keeps_boundary_avoidance_alone(coupled):
    """Gradient-coupled L2 gives a never-selected row the gradient lambda w (p34 Lemma 5 fails), read from the
    optimizer: two-scale selection is not stated there and no replacement is recorded; boundary avoidance stays in
    both cases."""
    opt = Chain(Elementwise(), gradient_coupled_l2=coupled)
    _, d = _traced_derivation(route_flips.MoE, opt)
    assert BOUNDARY_AVOIDANCE in d.stated
    assert (TWO_SCALE_SELECTION in d.stated) != coupled and bool(_replaced(d)) != coupled
    rule = parameterize(d, opt, training=route_flips.WEAK)[route_flips.ROUTER]
    assert rule.gradient_coupled_l2 == coupled and (TWO_SCALE_SELECTION in rule.assumes) != coupled


@pytest.mark.parametrize("opt", [ADAM, MUON, HYPERP], ids=lambda o: o.name)
def test_never_selected_router_rows_keep_their_init_up_to_a_common_factor(opt):
    """`TWO_SCALE_SELECTION`'s row exclusion on the shipped optimizer: the rows of members never selected stay their
    init rows up to one factor common to them, exactly 1 where the router has no manifold (a zero gradient row gives a
    zero step row: elementwise or orthogonalised) and a retraction's otherwise."""
    d, factors, rule = _never_selected_rows(route_flips.MoE, opt)
    router = d.params[rule.param]
    assert TWO_SCALE_SELECTION in d.stated and BOUNDARY_AVOIDANCE in d.stated
    assert torch.allclose(factors, factors[0, 0].expand_as(factors), rtol=1e-12, atol=0)
    assert (factors[0, 0] == 1) == (opt.manifold_for(router.param, router.geometry) is None) and 0 < factors[0, 0] <= 1


def _detached_router_graph():
    """A router reading a detached h = A x (x a scalar 1) that a second loss input moves: h and the route over 8 frozen
    distinct member values, k = 2, along width only."""
    g = Graph(positions=Mono.of(positions=1))
    one, d = g.dim("one", base_size=1), g.dim("d", width=1)
    experts = g.dim("experts", base_size=8, experts=1, top=1)
    x = g.input("x", one, encoding="dense")
    h = g.linear(x, d, "A")
    z = g.linear(g.stop_gradient(h, "detached"), experts, "U")
    routed = g.route(g.act(z, "sigmoid", "scores"), g.grouped(x, experts, one, "V"), experts,
                     g.dim("top", base_size=2, top=1), "routed")
    g.loss(h)
    g.loss(routed)
    g = g.along({"width": 1, "positions": 0, "experts": 0, "top": 0})
    g.params["V"].trainable = False
    return g


@pytest.mark.parametrize("ratio", [1, 4])
def test_an_input_moved_by_another_reader_keeps_boundary_avoidance(ratio):
    """Fixed dyadic weights in the shipped executor: h_i = 1/n, sum_i U_ei = c_e, and the auxiliary loss moves each
    h_i by -eta. A predetermined never-selected row stays fixed but its score moves by exactly -eta c_e at both
    widths, rather than vanishing with its init score c_e/n. No sampled survivors or fitted slope."""
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    g = _detached_router_graph()
    d = derive_for(g, SGD, init={"A": Mono.of(t=-1), "U": Mono.of(t=Fraction(-1, 2))})
    (read, ray), = _margin_reads(d).items()
    assert row_keeping_use(next(op for op in g.ops if op.kind == "route"), g).output.name == "U"
    moved = d.forward["U"] - d.trained("U") + d.trained("detached") - d.forward["detached"]
    assert ray is not None and ONE.le(moved)      # the code's trigger: the moved init reading does not vanish
    names = {s.name for s in d.stated}
    assert "boundary avoidance" in names and "two-scale selection" not in names
    rules = parameterize(d, SGD)
    model = GraphModel(g, d, rules, Shape({"one": 1, "d": 64, "experts": 8, "top": 2}, {"t": ratio}, {})).double()
    n, eta, member = 64 * ratio, 0.5, 2
    root = math.isqrt(n)
    signs = torch.ones(n, dtype=torch.float64)
    signs[(n + root) // 2:] = -1
    coefficients = torch.arange(1, 9, dtype=torch.float64) / 8
    with torch.no_grad():
        model.params["A__0"].fill_(1 / n)
        model.params["U__0"].copy_(coefficients[:, None] * signs[None, :] / root)
        model.params["V__0"].copy_(torch.arange(1, 9, dtype=torch.float64).reshape(8, 1, 1))
    u0 = model.params["U__0"].detach().clone()
    optimizer = EngineOptimizer(param_groups(model, eta, optimizer=SGD, base_betas=(0.9, 0.99)))
    x = {"x": torch.ones(1, 1, 1, dtype=torch.float64)}
    optimizer.zero_grad()
    (h, routed), rec = model(None, inputs=x, record=True)
    h0, z0 = h.detach().clone(), rec["U"][0].flatten()
    assert torch.equal(z0, coefficients / n)
    assert set(torch.topk(z0, 2).indices.tolist()) == {6, 7}
    (h.sum() + routed.sum()).backward()
    assert torch.count_nonzero(model.params["U__0"].grad[member]) == 0
    optimizer.step()
    (h, _), rec = model(None, inputs=x, record=True)
    z = rec["U"][0].flatten()
    assert member not in torch.topk(z, 2).indices.tolist()
    assert torch.equal(model.params["U__0"][member], u0[member])
    dh = (h.detach() - h0).flatten()
    assert torch.equal(dh, torch.full_like(dh, -eta))
    contribution = torch.dot(u0[member], dh)
    assert contribution == -eta * coefficients[member]
    assert z[member] - z0[member] == contribution


def _route_case_derivation(optimizer):
    """The route conformance case's graph at its measurement's counts, derived, with the case's (batch, seq)."""
    from tensor_engine import validate
    from tensor_engine.primitives import conformance_cases
    kwargs = dict(conformance_cases()["route"].kwargs)
    graph = validate.at_measurement(moe_block("sqrt_softplus", shared_act="softplus"), kwargs["base"], {},
                                    batch=kwargs["batch"], seq=kwargs["seq"])
    return derive_for(graph, optimizer), kwargs


def test_a_routed_members_selection_ends_where_p_k_over_n_falls_below_one():
    """A7 (docs/research/fuzz_report.md): along the experts at a fixed number of tokens per step each member is selected by
    P k / N positions, which falls with N; below one a member goes unselected at some steps, which `balanced exposure`
    (conditioned on a selected position) does not read. Each member use states it and its change, and what reads it,
    leaves its exponent 0 for -1 at c = P k / N = 1 (B T k / N at the case's counts), along the experts only, and is
    crossed where P(selected) = 1 - (1 - k / N)^P's slope (solved here numerically) departs from 0 by the tolerance
    compared at, not where c / (1 + c)'s would. The router's columns carry the selection too (its gradient for member
    e sums over the positions selecting e)."""
    from scipy.optimize import brentq
    from tensor_engine import validate
    d, kwargs = _route_case_derivation(ADAM)
    selected = kwargs["batch"] * kwargs["seq"] * MOE_BASE["topk"] / MOE_BASE["experts"]
    assert selected > 1
    for name in ("W_router", "W_gate", "W_up", "W_down"):      # the router's column e is selected as member e is
        assert ROUTED_SELECTION in d.param_stated[name]
        (found,) = {(c.axis, c.holds, c.leading, c.dropped, c.crossover) for c in d.crossovers[("delta", name)]
                    if c.claim == ROUTED_SELECTION.name}
        assert found == ("experts", "below", 0, -1, pytest.approx(selected))
    positions, share = kwargs["batch"] * kwargs["seq"], Fraction(MOE_BASE["topk"], MOE_BASE["experts"])

    def slope(ratio, h=1e-6):       # d log P(selected) / d log ratio, N = ratio N_base
        def log_p(x):
            return math.log1p(-(1 - float(share) * math.exp(-x)) ** positions)
        return (log_p(math.log(ratio) + h) - log_p(math.log(ratio) - h)) / (2 * h)
    t = validate.SMALL_SIZES
    last = brentq(lambda r: slope(r) + t, 1, selected, xtol=1e-12)
    assert abs(last / (selected * t / (1 - t)) - 1) > 0.1       # c / (1 + c)'s reading, slope -1 / (1 + c)

    def crossing(ratios):
        return {key for key, found in d.crossed_along("experts", ratios, step=1, tolerance=t).items()
                if any(c.claim == ROUTED_SELECTION.name for c in found)}
    assert {("delta", "W_gate"), ("delta", "routed"), ("delta", "res")} <= crossing((1, last * (1 + 1e-6)))
    assert not crossing((1, last * (1 - 1e-6))) and last > 4        # the case's own ratios (1, 2, 4) stay compared
    assert not any(c.claim == ROUTED_SELECTION.name for found in d.crossovers.values() for c in found
                   if c.axis != "experts")


@pytest.mark.slow
def test_a_routed_members_change_leaves_its_rule_past_one_selecting_position():
    """A7's measurement (the route case, Adam, along the experts across P k / N = 1): the members' and the router's
    changes fall with N there (each goes unselected at some steps), so those rows are undetermined and measured below
    the allowance; every row the derivation still determines conforms."""
    from tensor_engine import validate
    from tensor_engine.primitives import conformance_cases
    case = conformance_cases()["route"]
    selected = dict(case.kwargs)["batch"] * dict(case.kwargs)["seq"] * MOE_BASE["topk"] / MOE_BASE["experts"]
    ratios = tuple(int(selected * f) for f in (0.5, 1, 2, 4))
    checks = validate.conformance(case.graph(), ADAM, "experts", **dict(case.kwargs, ratios=ratios, seeds=8))
    crossed = {c.name: c for c in checks if c.undetermined is not None}
    assert {"W_router", "W_gate", "W_up", "W_down"} <= set(crossed)
    assert all(ROUTED_SELECTION.name in c.undetermined for c in crossed.values())
    assert all(crossed[name].measured < -case.allowance for name in ("W_router", "W_gate", "W_up", "W_down"))
    assert validate.off([c for c in checks if c.undetermined is None], case.allowance) == []


def test_a_softplus_delta_states_the_hypothesis_its_lipschitz_claim_needs():
    """The act delta rule reads a softplus change through `act_softplus_lipschitz`'s floorless bound, which holds
    only while threshold straddles are rare (its `Claim.regime`): every act op whose delta claim has a regime states
    it, and no other graph does."""
    def regime(fn):
        return _lipschitz_claim(fn).regime

    d, _ = _moe_derived("sqrt_softplus", ADAM)
    needed = {regime(op.attrs["fn"]) for op in d.graph.ops if op.kind == "act"} - {None}
    assert needed and needed <= set(d.stated)
    dense, _ = _moe_derived("sigmoid", ADAM)
    assert not {regime(fn) for fn in ACTIVATIONS} & set(dense.stated)


# ----- executor ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("opt", [MUON, HYPERP], ids=lambda o: o.name)
def test_the_routers_sampled_rule_avoids_the_products_joint_ray_degeneracy(opt):
    """With the router init held at its product, the sampled update attains Theta(1) scores on joint rays where the
    per-axis update product gives vanishing scores."""
    derived, _ = _moe_derived("sqrt_softplus", opt)
    sigma = derived.params["W_router"].sigma
    held = Mono.from_dict({axis: sigma.get(axis) for axis in sigma.axes})
    assert held != sigma and derived.regimes()[next(r for r in derived.reads if r.tensor == "W_router")] is None
    d = derive_for(moe_block("sqrt_softplus"), opt, init={"W_router": held})
    sampled = d.params["W_router"].mu
    assert "mu[W_router]" in d.coupled
    router_read = next(read for read in d.reads if read.tensor == "W_router")
    fresh = evaluate(d.graph, d.scales, d.assumptions, d.factors)
    assert d.regimes()[router_read] is None
    assert {read.tensor: v for read, v in fresh.regimes().items() if not read.ratio}["W_router"] is None
    product = Mono.from_dict({axis: sampled.get(axis) for axis in sampled.axes})
    scales = {name: replace(s, mu=product, grown=product) if name == "W_router" else s for name, s in d.scales.items()}
    evaluated = evaluate(d.graph, scales, d.assumptions, d.factors)
    product_reads = {read.tensor: verdict for read, verdict in evaluated.regimes().items() if not read.ratio}
    ray = product_reads["W_router"]
    assert isinstance(ray, dict)
    fan_in, fan_out = read_fans(_op_of(evaluated.graph, router_read.tensor))
    assert fan_in.at(ray) > 0 and fan_out.at(ray) > 0
    product_scale, sampled_scale = (router_read.scale(e) for e in (evaluated, fresh))
    assert all(product_scale.get(axis) == sampled_scale.get(axis) for axis in product_scale.axes | sampled_scale.axes)
    assert product_scale.at(ray) < 0 == sampled_scale.at(ray)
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


def _trace(router, normalize=True, k=2):
    from tensor_engine.frontend import trace
    return trace(lambda width, experts: MoE(width, experts, k, router=router, normalize=normalize),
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
    # it selects on scores + its balancing buffer: the flip term reads the margin at the scores, stated
    assert route_op.attrs["selection_bias"] and rules.operands(route_op)[2] is route_op.inputs[0]
    for opt in (ADAM, MUON, HYPERP):
        d = derive_for(t.graph, opt)
        assert not d.issues, (opt.name, d.issues)
        assert (POLAR_ROUTER_ROWS in d.stated) == (opt is not ADAM), opt.name
        assert "selection bias" in {s.name for s in d.stated}
    # HyperP's sphere steps rest on a full rank, which the trace's counts read: a member's k / N of its uses per step
    # is below its fans and shrinks along the experts, so it is the rank until one term per step, where the member's
    # selection crossover sits too
    geometry = param_geometry(d.graph)
    for name in ("w_gate", "w_up", "w_down"):
        rows = d.crossovers[("delta", name)]
        (selected,) = {c.crossover for c in rows if c.claim == ROUTED_SELECTION.name}
        (end,) = {c.crossover for c in rows if c.claim == RANK_READING.name and c.axis == "experts"
                  and c.holds == "below" and c.regime == "step one"}
        assert ROUTED_SELECTION in d.param_stated[name] and end == pytest.approx(selected)
        share = _outer_products(geometry[name])[0]
        assert dict(d.assumptions.update_ranks)[name] == ExactRank(share.size) and share.size.get("experts") < 0
    # the router's rank read exactly (N, below the width) gives the lr that declaring that rank gives
    counted = dict(d.assumptions.update_ranks)["router.weight"]
    declared = Assignment([(is_vector, _FIXED_ADAM, None), (fixed_fan_in, ADAM, None),
                           (both_fans_grow, Chain(Orthogonal(rank=counted)), SPHERE), (is_matrix, ADAM, SPHERE)],
                          "hyperp, router rank declared")
    assert counted == ExactRank(Mono.of(experts=1))
    assert parameterize(d, HYPERP)["router.weight"].lr == parameterize(derive_for(t.graph, declared), declared)[
        "router.weight"].lr
    rules_ = parameterize(derive_for(t.graph, ADAM), ADAM)
    assert isinstance(rules_["w_down"].eps, Undetermined)


COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay")


@pytest.mark.parametrize("normalize", [True, False])
def test_a_softmax_router_traces_as_a_softmax_over_the_experts(normalize):
    """probs = softmax(router(x)) over the experts feeds the route (Mixtral renormalises the selected k; Qwen3-MoE
    does not at transformers' default norm_topk_prob=False). Renormalising cancels the 1/N and preserves the router's
    support. Read raw, the routed output and expert gradients carry the 1/N, and the router's gradient is dense."""
    t = _trace("softmax", normalize)
    softmax = next(op for op in t.graph.ops if op.kind == "feature_softmax")
    route_op = next(op for op in t.graph.ops if op.kind == "route")
    assert route_op.inputs[0] is softmax.output and softmax.attrs["over"].size == Mono.of(experts=1)
    sigmoid = _trace("sigmoid").graph
    for opt in (ADAM, MUON, SGD):
        d = derive_for(t.graph, opt)
        router = _op_of(d.graph, "router.weight")
        routed = d.graph.tensors[route_op.output.name].producer
        assert (router.attrs.get("support_over") == routed.inputs[0].dims[0]) == normalize
        splits = router_use_splits(routed, router, rules.param_structure(router, d.assumptions))
        refused = [i for i in d.unresolved if isinstance(i, NotDerived) and "upstream of its scores" in i]
        assert [i.params for i in refused] == ([] if splits else [("router.weight",)]), (opt.name, d.unresolved)
        assert [i for i in d.unresolved if i not in refused] == [], (opt.name, d.unresolved)
        assert (POLAR_ROUTER_ROWS in d.stated) == (opt is MUON and normalize), opt.name
        rules_, reference = parameterize(d, opt), parameterize(derive_for(sigmoid, opt), opt)
        assert set(rules_) == {name for name, _ in MoE().named_parameters()}
        differ = {(name, c) for name in rules_ for c in COEFFICIENTS
                  if getattr(rules_[name], c) != getattr(reference[name], c)}
        assert bool(differ) != normalize, (opt.name, sorted(differ))
    d = derive_for(t.graph, ADAM)
    assert _along(d.forward[route_op.output.name], "experts") == (0 if normalize else -1)
    rendered = parameterize(d, ADAM)
    assert isinstance(rendered["w_down"].eps, Undetermined)
    router = rendered["router.weight"]
    if normalize:
        assert isinstance(router.eps, Undetermined)
    else:
        assert router.eps == ADAM.eps(d.params["router.weight"], router.multiplier)


@pytest.mark.parametrize("normalize", [True, False])
def test_a_softmax_router_renormalised_at_top_one_is_held_at_its_init(normalize):
    """Mixtral-style softmax then renormalised top-1: the weight is 1, so the router's gradient is identically zero;
    the library path keeps it at its derived init with no optimizer group (it still selects, against the balancing
    bias). Read raw (Switch), it trains."""
    t = _trace("softmax", normalize, k=1)
    rules_ = parameterize(derive_for(t.graph, ADAM), ADAM)
    assert rules_["router.weight"].init_std is not None and (rules_["router.weight"].lr is None) is normalize
    groups = t.param_groups(MoE(32, 4, 1, router="softmax", normalize=normalize), rules_, {"width": 32, "experts": 4},
                            1e-2, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99))
    assert ("router.weight" in {g["name"] for g in groups}) is not normalize


def test_traced_param_groups_step_each_member():
    from tensor_engine.torch_optim import EngineOptimizer
    t = _trace("sigmoid")
    d = derive_for(t.graph, MUON)
    rendered = parameterize(d, MUON)
    model = MoE(32, 8)
    groups = t.param_groups(model, rendered, {"width": 32, "experts": 8}, 1e-2, 1e-8, optimizer=MUON,
                            base_betas=(0.9, 0.99), exposure_base_eps=1e-7)
    by_name = {g["name"]: g for g in groups}
    assert by_name["w_gate"]["group_ndim"] == 1 and by_name["w_gate"]["out_ndim"] == 1
    assert by_name["router.weight"]["group_ndim"] == 0
    opt = EngineOptimizer(groups)
    loss = F.cross_entropy(model(torch.randint(0, 64, (2, 8))).flatten(0, 1), torch.randint(0, 64, (16,)))
    loss.backward()
    before = model.w_gate.detach().clone()
    opt.step()
    assert not torch.allclose(before, model.w_gate.detach())


def test_traced_eps_renders_the_known_axes_and_refuses_an_undetermined_schedule():
    from tensor_engine.codegen import generate
    from tensor_engine.parameterization import _eps_with_exposure, coefficient_premises

    t = _trace("sigmoid")
    d = derive_for(t.graph, ADAM)
    rules = parameterize(d, ADAM)
    base, moved = {"width": 64, "experts": 4}, {"width": 64, "experts": 8}
    ratios = t.ratios(moved)
    name, rule = next((name, rule) for name, rule in rules.items()
                      if isinstance(rule.eps, ExposureUndetermined) and rule.eps.known.value(ratios) != 1)
    base_eps, exposure_base_eps, betas = 1e-8, 1e-7, (0.9, 0.99)
    options = {"base_betas": betas, "exposure_base_eps": exposure_base_eps}
    groups = t.param_groups(MoE(64, 4), rules, base, 1e-2, base_eps, **options)
    assert next(g["eps"] for g in groups if g["name"] == name) == base_eps * rule.eps.known.value(t.ratios(base))
    model = MoE(64, 8)
    with pytest.raises(DerivationError, match="eps is undetermined"):
        t.param_groups(model, rules, moved, 1e-2, base_eps, base_betas=betas)
    groups = t.param_groups(model, rules, moved, 1e-2, base_eps, **options)
    assert next(g["eps"] for g in groups if g["name"] == name) == exposure_base_eps * rule.eps.known.value(ratios)
    missing = re.escape(str(sorted(rule.eps.axes)))
    with pytest.raises(ValueError, match=rf"missing ratios for exposure axes {missing}"):
        rule.eps.at_base({axis: ratio for axis, ratio in ratios.items() if axis not in rule.eps.axes})

    factor = parameter_schedules(d, ADAM, TrainingScale(epsilon_response="undetermined"))[name].eps
    assert isinstance(factor, Undetermined)
    eps = _eps_with_exposure(ADAM.eps(d.params[name], rule.multiplier), rule.exposure, factor)
    assert eps == Undetermined(factor.reason)
    rules[name] = replace(rule, eps=eps)
    message = re.escape(f"{name}: eps is undetermined: {factor.reason}")
    with pytest.raises(DerivationError, match=message):
        t.param_groups(model, rules, moved, 1e-2, base_eps, **options)
    with pytest.raises(DerivationError, match=message):
        generate(t, model, rules, moved, 1e-2, base_eps, premises=coefficient_premises(d),
                 numeric_scales=d.numeric_scales, **options)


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

TOL = SMALL_SIZES       # the finite-size allowance (`Route.conformance_case`)
INIT = Assumptions(gradient_scale="init")       # a first step measured at init


def _checks_bound() -> int:
    """The most statistical checks one test here makes: a slope margin and a law's F on each forward and change row of
    the largest graph measured (`moe_block`), each Bonferroni share of the family's rate (`LEVEL`)."""
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    return 2 * sum(quantity in ("forward", "delta") for quantity, _ in expected_quantities(graph))


# each statistical check's false-alarm rate under its null: gate 1a.1's whole rate (`claims.SPENT_LEVEL`'s two shares)
# over the most checks one test makes (Bonferroni)
LEVEL = float(SPENT_LEVEL.value("fail") + SPENT_LEVEL.value("pass")) / _checks_bound()


def _measured(graph, optimizer, axis: str, ratios, base: dict, *, seeds: int, batch: int, seq: int,
              assumptions=INIT, exposure_base_eps=None):
    """The derivation (by default at the init reading), its checks along ``axis`` and the per-seed RMS ({ratio: {key:
    [seeds]}})."""
    d, rules, data, executed = measure(graph, optimizer, axis, ratios, base, {}, batch=batch, seq=seq, seeds=seeds,
                                       assumptions=assumptions, exposure_base_eps=exposure_base_eps)
    checks = compare(d.graph, d, axis, ratios, data, rules, step=1, first_step=executed.first_step)
    return d, data, {(c.quantity, c.name): c for c in checks}


def _row(graph, derivation, axis: str, ratios, data, key):
    """``key``'s check against another derivation of the same graph, on the same measurement (every one here runs
    batch x positions > 1 uses: not a first one-use step)."""
    (check,) = compare(graph, derivation, axis, ratios, {r: {key: data[r][key]} for r in ratios}, step=1,
                       first_step=None)
    return check


def _band(check, seeds: int, ratios) -> float:
    """The slope's one-sided Student-t margin at LEVEL (`validate.fit`: the seeds' paired slopes, seeds - 1 degrees of
    freedom)."""
    return float(stats.t.isf(LEVEL, seeds - 1)) * check.se


def _judged(check, derivation, axis: str, ratios, data):
    """(why the crossovers along ``axis`` leave a forward or change row undetermined, else None; its slope check; its
    judged low-side fit, None where no crossover moves it) by the gate's own rule (`coord.row_law`, `coord.slope_check`,
    `coord.law_fit`, `coord.fit_passes`) at TOL plus the slope's margin and LEVEL: two-sided where no crossover moves
    it (`Derivation.crossover_reach`), else one-sided below (above) where they lower (raise) it, with their joint law
    fitted per seed (a mix's against its stated null set; a mix of several gaps undetermined), normalised by its own
    seeds (`coord.low_side`'s pilot mode: no level is claimed, and its error can only fail a correct row, never pass a
    wrong one). The measured passes hold the selections, so the rows are ``derivation``'s held reading
    (`validate.held_reading`)."""
    reached = held_reading(derivation).crossover_reach(axis).get((check.quantity, check.name), ())
    direction, _, _, undetermined, _ = row_law(reached)
    if undetermined:
        return undetermined, False, None
    seeds = [list(s) for s in zip(*(data[r][check.quantity, check.name] for r in ratios))]
    row = {"quantity": check.quantity, "tensor": check.name, "direction": direction, "predicted": check.engine,
           "measured": check.measured, "slope": {"se": check.se, "seeds": len(seeds)}}
    slope = slope_check(row).failure(TOL, LEVEL) is None
    if direction is None:
        return None, slope, None
    undetermined, fits, _ = law_fit(reached, check.engine, ratios, seeds)
    if undetermined:
        return undetermined, slope, None
    (fit,) = fits
    fit_passes(fit, LEVEL, LEVEL)
    return None, slope, fit


def _holds(check, derivation, axis: str, ratios, data) -> bool:
    """Whether a forward or change row conforms to ``derivation`` (`_judged`): determined, its slope check holds and
    its law fits with a leading coefficient significantly positive."""
    undetermined, slope, fit = _judged(check, derivation, axis, ratios, data)
    return undetermined is None and slope and (fit is None or fit["passed"])


@pytest.mark.parametrize("power, gaps, a", [(2.0, [0.5], 0.4), (-2.0, [-0.5], 0.4), (2.0, [0.5, 1.0], 1.0)],
                         ids=["lowers", "raises", "joint"])
def test_the_shared_low_side_checks_err_at_their_level(power, gaps, a):
    """Calibrated at the granularity tests' operating point (sizes 1-8, 12 seeds, multiplicative 2% seed noise) on the
    law RMS^power = a + sum_i n^(-power gaps_i) (lowering, raising with a negative power, and a joint law of two gaps):
    one without its leading term (a = 0) passes `fit_passes` (the t-test), and one that holds at ``a`` fails it (the
    lack of fit), each at LEVEL within four binomial standard errors; at ``a`` the t-test misses at most at LEVEL (its power)."""
    rng = np.random.default_rng(3)
    ratios, draws = np.array([1.0, 2.0, 4.0, 8.0]), 40000
    rates = {}
    for lead in (0.0, a):
        law = (lead + sum(ratios ** (-power * g) for g in gaps)) ** (1 / power)
        noisy = law * (1 + 0.02 * rng.standard_normal((draws, 12, len(ratios))))
        fits = [low_side(0.0, power, gaps, ratios, seeds) for seeds in noisy]
        passed = np.array([fit_passes(fit, LEVEL, LEVEL) for fit in fits])
        rates[lead] = passed.mean(), np.mean([fit["t"] < fit["threshold"] for fit in fits])
    se = 4 * math.sqrt(LEVEL * (1 - LEVEL) / draws)
    assert abs(rates[0.0][0] - LEVEL) <= se, rates
    assert abs(1 - rates[a][0] - LEVEL) <= se and rates[a][1] <= LEVEL, rates


@contextlib.contextmanager
def _aligned_members():
    """The route's reading of values that are not member-private (`route.member_values` false): every member's change
    summed aligned, the reading before task 37."""
    from tensor_engine.primitives import route as module
    saved, module.member_values = module.member_values, lambda op: False
    try:
        yield
    finally:
        module.member_values = saved


def _scores_frozen(graph):
    graph.freeze("embed", "ln", "W_router")
    return graph


GRANULARITY = dict(ratios=(1, 2, 4), base=MOE_BASE, batch=2, seq=16)


def test_granularity_conformance():
    """Fine-grained experts (N and k grow, each expert's hidden width shrinks), Adam, at the init reading: every
    forward and change row conforms (`_holds`), gradients and parameter gradients pass the gate (`validate.gate`,
    powered at 12 seeds). The routed change's leading term is the weights' part along the output gradient (k^0, D^-1/2
    at init); the members' sqrt(k) part (claims.ROUTE_WEIGHTS_SPLIT, k^-1/2) and W_router's propagation split (k^-1)
    reach it lowering (`Derivation.crossover_reach`), tied, so it, moe and res are path mixes of two gaps (1/2 and 1),
    which the gate reads undetermined (`coord.law_fit`: the null set is derived for one gap), their slope checks
    holding. On the gate's own rule the aligned reading of the members (`_aligned_members`) is undetermined the same
    way, so the gate does not tell the readings apart here: only under the stricter exact-law null does the
    aligned law misfit (its law without W_router's term fails the lack of fit; open: a two-gap null set).

    Under the whole-change-built reading the experts' hidden activations started at granularity^(-1/2) and the glu's
    change measured -0.64 against the engine's 0; the derived CLT init gives +0.02 (`provenance.derive_propagation`)."""
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    ratios = (1, 2, 4, 8, 16, 32)
    d, data, checks = _measured(graph, ADAM, "granularity", seeds=12, **{**GRANULARITY, "ratios": ratios})
    assert set(checks) == expected_quantities(graph)
    rows = [c for key, c in checks.items() if c.quantity in ("forward", "delta") and key not in TWO_GAP]
    assert [str(c) for c in rows if not _holds(c, d, "granularity", ratios, data)] == []
    assert gate([c for c in checks.values() if c.quantity in ("grad", "param")], SMALL_SIZES) == ([], [])
    with _aligned_members():
        aligned = derive_for(moe_block("sqrt_softplus", shared_act="softplus"), ADAM, INIT)
    for key in TWO_GAP:
        for derivation, check in ((d, checks[key]), (aligned, _row(graph, aligned, "granularity", ratios, data, key))):
            undetermined, slope, fit = _judged(check, derivation, "granularity", ratios, data)
            assert "several gaps" in undetermined and slope and fit is None, (key, undetermined)
    routed = checks["delta", "routed"]
    seeds = [list(s) for s in zip(*(data[r]["delta", "routed"] for r in ratios))]
    assert not fit_passes(low_side(routed.engine, 2, [0.5], ratios, seeds), LEVEL, LEVEL)    # the exact-law null


TWO_GAP = {("delta", "moe"), ("delta", "res"), ("delta", "routed")}    # `test_granularity_conformance`




def test_granularity_conformance_scores_frozen():
    """With the scores fixed (embedding, norm and router frozen) the routed change is the members' term alone: their
    coherent parts shrink as k^-1/2 (a narrowing expert's update and built parts) and their own parts (the local
    channel: CLT actions and sign fluctuations) add as an uncorrelated sum (`Route.delta`): every change row holds,
    the aligned reading fails. 8 seeds: both fits' a / spread measured >= 4.6, power ~1 at LEVEL (`seeds.power`)."""
    graph = _scores_frozen(moe_block("sqrt_softplus", shared_act="softplus"))
    ratios = (1, 2, 4, 8)    # four sizes: the tied rows' path mix to second order (`coord.law_drops`)
    d, data, checks = _measured(graph, ADAM, "granularity", seeds=8, **{**GRANULARITY, "ratios": ratios})
    assert [str(c) for c in checks.values() if c.quantity == "delta" and not _holds(c, d, "granularity", ratios,
                                                                                    data)] == []
    with _aligned_members():
        aligned = derive_for(_scores_frozen(moe_block("sqrt_softplus", shared_act="softplus")), ADAM, INIT)
    assert not _holds(_row(graph, aligned, "granularity", ratios, data, ("delta", "routed")), aligned, "granularity",
                      ratios, data)


def _watch_routes(patch, observe):
    """Pass each executed unbiased route call and its output to ``observe``."""
    executed = torch_ops.route

    def recorded(scores, values, k, normalize=True, scale=1.0, **kwargs):
        assert kwargs.get("bias") is None and kwargs.get("index") is None      # the unbiased top-k draw
        out = executed(scores, values, k, normalize, scale, **kwargs)
        observe((scores, values, k, normalize, scale, out))
        return out
    patch.setattr(torch_ops, "route", recorded)


def _route_snapshot(call):
    scores, values, k, normalize, scale, out = call
    return scores.detach().double(), values.detach().double(), k, normalize, scale, out.detach()


def _held_weights(call, selecting):
    """``call``'s per-member weights (zero off the selection, scale included) at ``selecting``'s top-k selection (the
    selection a measured step holds), and its values flattened to (..., N, D)."""
    scores, values, k, normalize, scale, _ = call
    held = torch.zeros_like(scores).scatter(-1, selecting[0].topk(k, dim=-1).indices, 1.0)
    weights = scores * held / ((scores * held).sum(-1, keepdim=True) if normalize else 1)
    return weights * scale, values.reshape(*scores.shape, -1)


HELD_CASES = [
    # base builds give a whole routed count k / N x positions (the engine refuses a fractional one)
    pytest.param(SGD, "W_router", "experts", 16, 0, (16, 32, 64), id="sgd-router-sparse"),
    pytest.param(SGD, "W_router", "experts", 8, 1, (1, 2, 4), id="sgd-router-dense"),
    pytest.param(ADAM, "W_router", "experts", 16, 0, (16, 32, 64), id="adam-router-control"),
    pytest.param(SGD, "W_router", "width", 2, 0, (1, 2, 4), id="sgd-width-control"),
    pytest.param(SGD, "W_down", "experts", 16, 0, (16, 32, 64), id="sgd-member"),
]


@pytest.mark.parametrize("optimizer, name, axis, base_positions, position_power, ratios", HELD_CASES)
def test_held_routed_change_of_one_matrix_follows_its_derived_slope(
        optimizer, name, axis, base_positions, position_power, ratios, monkeypatch):
    """Only one matrix moves with the selection held, isolating the weights' or members' term."""
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import DEFAULT_BETAS
    from tensor_engine.validate import HeldSelection, at_measurement, draw_inputs, draw_targets, fit, mean_loss

    position_scale = Mono.of(**{axis: position_power})
    graph = moe_block("sqrt_softplus", shared_act=None, positions=position_scale, uses=position_scale)
    graph.freeze(*(param for param in graph.params if param != name))
    graph = graph.along({axis: 1}, axis=axis)
    base = {**MOE_BASE, "d_model": 64, "ff": 64}
    graph = at_measurement(graph, base, {}, batch=1, seq=base_positions)
    d = derive_for(graph, optimizer, INIT)
    rules = parameterize(d, optimizer)
    held = held_reading(d)
    expected = _along(held.delta["routed"], axis)
    if position_power:
        router = _op_of(d.graph, name)
        action = _aligned_routed_linear_action(router, position_scale, d.scales[name].mu,
                                              d.forward[router.inputs[0].name])
        assert held.own[name] == router.factor + action

    # Keep the initial score response nearly constant across the dense ray's small expert counts.
    base_std = {"W_router": 0.02} if position_power else None
    seeds = 32
    rms = np.empty((len(ratios), seeds))
    calls = []
    _watch_routes(monkeypatch, lambda call: calls.append(_route_snapshot(call)))
    for i, ratio in enumerate(ratios):
        shape = Shape(base, {axis: ratio}, {})
        positions = int(base_positions * position_scale.value({axis: ratio}))
        if axis == "experts":
            hits = Fraction(positions * base["topk"], ratio * base["experts"])
            assert hits >= 4 if position_power else hits <= Fraction(1, 2)
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(d.graph, d, rules, shape, base_std=base_std).double()
            inputs = draw_inputs(model, 1, positions)
            targets = draw_targets(None, 1, positions, base["vocab"])
            groups = param_groups(model, 1e-3, 1e-12, optimizer=optimizer, base_betas=DEFAULT_BETAS,
                                  exposure_base_eps=1e-12 if optimizer is ADAM else None)
            step = EngineOptimizer([group for group in groups if group["name"] == f"{name}__0"])
            with HeldSelection() as held:
                logits, _ = model(None, inputs=inputs)
                mean_loss(d.graph, logits, targets, 1).backward()
                step.step()
                held.rewind()
                with torch.no_grad():
                    model(None, inputs=inputs)
            before, after = calls
            calls.clear()
            w0, v0 = _held_weights(before, before)
            w1, v1 = _held_weights(after, before)
            term = (w1 - w0).unsqueeze(-1) * v0 if name == "W_router" else w0.unsqueeze(-1) * (v1 - v0)
            rms[i, seed] = term.sum(-2).square().mean().sqrt().item()

    assert np.isfinite(rms).all() and (rms > 0).all(), rms
    measured = fit(np.log(ratios), rms, 1)
    # Split the suite's one-sided false-alarm budget across the cases.
    margin = TOL + float(stats.t.isf(float(SPENT_LEVEL.value("fail")) / len(HELD_CASES), seeds - 1)) * measured.se
    assert abs(measured.slope - expected) <= margin, (measured, expected, margin)


def _product_counts(graph, base: dict, base_lr: float, seeds: int, ratios, monkeypatch):
    """The derivation and, per seed, the slope along granularity of half the log effective member count
    |sum_e x_e|^2 / sum_e |x_e|^2 (over the positions) of the routed product x_e = dw_e dv_e (MUL_DELTA's da db) over
    the selected members, read off the scores and values the shipped route op receives around `measure`'s first step.
    The second slopes are the statistic's null at the same operating point: each term's sign drawn at random (per
    position and member), which makes the terms uncorrelated with mean zero and keeps their sizes."""
    calls = []
    with monkeypatch.context() as patch:
        _watch_routes(patch, lambda call: calls.append(_route_snapshot(call)))
        d, _, _, _ = measure(graph, ADAM, "granularity", ratios, base, {}, seeds=seeds, base_lr=base_lr,
                             assumptions=INIT, batch=GRANULARITY["batch"], seq=GRANULARITY["seq"])
    assert len(calls) == 2 * len(ratios) * seeds       # per seed: the passes before and after the step
    halves, nulls = np.empty((len(ratios), seeds)), np.empty((len(ratios), seeds))
    generator = torch.Generator().manual_seed(0)
    for i, (before, after) in enumerate(zip(calls[::2], calls[1::2])):
        (w0, v0), (w1, v1) = _held_weights(before, before), _held_weights(after, before)
        x = (w1 - w0).unsqueeze(-1) * (v1 - v0)                                     # (..., N, D)
        signs = torch.randint(0, 2, x.shape[:-1], generator=generator).double().mul(2).sub(1).unsqueeze(-1)
        for out, terms in ((halves, x), (nulls, signs * x)):
            out.flat[i] = 0.5 * math.log(terms.sum(-2).pow(2).sum().item() / x.pow(2).sum().item())
    return d, *(np.polyfit(np.log(ratios), h, 1)[0] for h in (halves, nulls))


def _subexpressions(expr):
    """``expr`` and every rule-language expression below it."""
    yield expr
    if dataclasses.is_dataclass(expr):
        for field in dataclasses.fields(expr):
            for child in (value if isinstance(value := getattr(expr, field.name), tuple) else (value,)):
                yield from _subexpressions(child)


def _uncorrelated_product():
    """The refuted reading of `route.PRODUCT`: the members' terms uncorrelated (claims.ROUTE_FORWARD)."""
    from tensor_engine import rulelang
    from tensor_engine.primitives import route as module
    return rulelang.present("ROUTE_FORWARD", scale=rulelang.ONE_, weight=module.DWEIGHT, top=module.TOP,
                            value=module.DVALUES)


def _product_excess(monkeypatch) -> set:
    """The granularity exponent by which the shipped route rule's product term (`route.PRODUCT`, a part of
    `Route.rule_set`'s change) exceeds the refuted uncorrelated reading's, both evaluated by `rulelang.semantics` on
    every route use of the unnormalised graph's derivation whose change is a scale (the others are the solve's
    symbolic iterates), with the rule's own arguments there."""
    from tensor_engine import rulelang
    from tensor_engine.primitives import route as module
    from tensor_engine.rulelang import semantics
    assert module.PRODUCT in set(_subexpressions(module.Route.rule_set.delta))
    calls, executed = [], semantics.delta
    with monkeypatch.context() as patch:
        patch.setattr(semantics, "delta", lambda rs, op, *args: calls.append((op, *args))
                      or executed(rs, op, *args))
        derive_for(moe_block(shared_act=None, normalize=False), ADAM, INIT)

    def term(expr, call):
        rules = rulelang.RuleSet("route", forward=module.FORWARD, delta=expr, backward=(), ranks=0)
        return semantics.delta(rules, *call)
    scaled = [call for call in calls if call[0].kind == "route" and all(
        isinstance(t, (Mono, Envelope)) for t in term(module.Route.rule_set.delta, call))]
    return {term(module.PRODUCT, call)[0].get("granularity") - term(_uncorrelated_product(), call)[0].get("granularity")
            for call in scaled if term(module.Route.rule_set.delta, call)}


def test_unnormalised_routed_product_is_not_uncorrelated(monkeypatch):
    """Why the routed product (MUL_DELTA's da db, `route.PRODUCT`) is not read as sqrt(k) (claims.ROUTE_FORWARD): on
    unnormalised weights at d_model 2 its members' terms correlate (`route.ALIGNED_ROUTED_PRODUCT`), so
    the effective member count rises with k (2 to 64) at slope 0.15 ± 0.01 (24 seeds; the statistic's null on randomly
    signed terms reads 0)
    against the uncorrelated 0. The shipped rule reads the product above the uncorrelated one (evaluated on the
    measured graph's route uses). Pins only "above uncorrelated": the count is at most k, so the aligned level the
    rule reads is no checked equality."""
    ratios, seeds, base = (1, 2, 4, 8, 16, 32), 24, {**MOE_BASE, "d_model": 2}
    d, slopes, null = _product_counts(moe_block(shared_act=None, normalize=False), base, 1e-1, seeds, ratios,
                                      monkeypatch)
    rise = _rise(d, "granularity", base, GRANULARITY["batch"] * GRANULARITY["seq"], ratios)

    def reading(values, expected):
        return Check("delta", "routed product", expected, float(values.mean()),
                     float(values.std(ddof=1) / math.sqrt(seeds)), seeds)
    zero, uncorrelated = reading(null, 0.0), reading(slopes, 0.0)       # sqrt(k): exactly k_eff = 1
    assert abs(zero.error) <= _band(zero, seeds, ratios), zero          # the statistic's null: no estimator bias
    assert uncorrelated.error > rise + _band(uncorrelated, seeds, ratios), uncorrelated
    excess = _product_excess(monkeypatch)
    assert min(excess) >= 0 < max(excess), excess      # never below the uncorrelated, above it where k grows


def test_aligned_routed_product_is_stated_where_the_product_is_read():
    """`route.ALIGNED_ROUTED_PRODUCT` (the product read as an upper bound, its members' cross-correlation derived in
    regimes) is in `Derivation.stated` exactly on unnormalised weights with a trained router and trained values: not on
    a normalised route (its weights sum to one), nor where every parameter upstream of the values, or of the scores, is
    frozen. Its statement carries the derived regimes' qualifiers (P106, P107, P117): the optimizer step, eta -> 0,
    each regime's limit and the cases where the count may fall below 1."""
    from tensor_engine.primitives.route import ALIGNED_ROUTED_PRODUCT

    def stated(normalize: bool, frozen: tuple[str, ...] = ()) -> bool:
        graph = moe_block(shared_act=None, normalize=normalize)
        graph.freeze(*frozen)
        return ALIGNED_ROUTED_PRODUCT in derive_for(graph, ADAM).stated
    clauses = ("Under SGD or any other update only this bound is derived", "After one sign step",
               "fixed-eps Adam on raw scores is not derived", "selection held, eta -> 0", "at fixed k by muP rates",
               "C in [-1, D T - 1]",
               "c(F) = F c_1 + O(1), count 1 + O(k F / D)", "two experts give rho < 0 exactly",
               "rho -> 0 once k eps >> 1, no rate", "finite eta is not controlled")
    assert [clause for clause in clauses if clause not in ALIGNED_ROUTED_PRODUCT.statement] == []
    assert stated(False)
    assert not stated(True)
    assert not stated(False, ("embed", "ln", "W_gate", "W_up", "W_down"))       # frozen values
    assert not stated(False, ("embed", "ln", "W_router"))                       # frozen scores


def _routed_terms(monkeypatch, router_lr: float, ratios, seeds: int, step: int):
    """The derivation and, per ratio along granularity and seed, the RMS of the routed change (selection held) and of
    its weights' term sum_e dw_e v_e and members' term sum_e w_e dv_e, read off the shipped route op around `measure`'s
    ``step`` at the training reading (`moe_block` without a shared expert), with W_router's lr scaled by
    ``router_lr``. Each reconstructed routed output is checked against the executed one."""
    from tensor_engine import validate
    grouped = validate.param_groups

    def scaled(*args, **kwargs):
        return [{**g, "lr": g["lr"] * router_lr} if g["name"].startswith("W_router") else g
                for g in grouped(*args, **kwargs)]

    rms = {name: np.empty((len(ratios), seeds)) for name in ("routed", "weights", "members")}
    calls, before = 0, None

    def observe(call):
        nonlocal calls, before
        i, position = divmod(calls, step + 1)
        calls += 1
        if i >= len(ratios) * seeds:
            return
        if position == step - 1:
            before = _route_snapshot(call)
        if position != step:
            return
        after = _route_snapshot(call)
        (w0, v0), (w1, v1) = _held_weights(before, before), _held_weights(after, before)
        out0, out1 = ((w.unsqueeze(-1) * v).sum(-2) for w, v in ((w0, v0), (w1, v1)))
        for out, executed in ((out0, before[-1]), (out1, after[-1])):
            torch.testing.assert_close(out.to(executed.dtype), executed.reshape(out.shape))
        terms = {"routed": out1 - out0, "weights": ((w1 - w0).unsqueeze(-1) * v0).sum(-2),
                 "members": (w0.unsqueeze(-1) * (v1 - v0)).sum(-2)}
        for name, term in terms.items():
            rms[name].flat[i] = term.pow(2).mean().sqrt().item()
        before = None

    with monkeypatch.context() as patch:
        patch.setattr(validate, "param_groups", scaled)
        _watch_routes(patch, observe)
        d, _, _, _ = measure(moe_block("sqrt_softplus", shared_act=None), ADAM, "granularity", ratios, MOE_BASE, {},
                             seeds=seeds, step=step, batch=GRANULARITY["batch"], seq=GRANULARITY["seq"],
                             assumptions=Assumptions(gradient_scale="training"))
    assert calls == (step + 1) * len(ratios) * seeds      # per seed: the preceding steps, then before and after
    return d, rms


@pytest.mark.slow
def test_training_routed_change_along_granularity_is_below_its_unattained_reading(monkeypatch):
    """The training reading's routed change along granularity is the weights' change summed aligned (`route.WEIGHTS`,
    its exponent e); the members' own changes add uncorrelated (the local channel, below e). After 50 Adam steps on
    random labels (8 seeds; margins: paired seeds' one-sided t at LEVEL): the members' term is above 3x the weights'
    at every size and the routed slope is below e; with W_router's lr x30 the routed slope rises (the terms' ratio is
    a base constant), and the weights' term, then the larger at the base, is itself below e (its aligned reading
    unattained). So the measured row is no exponent bug, but neither cause is recorded (todo O9)."""
    ratios, seeds, step = (1, 2, 4, 8, 16, 32), 8, 51
    (d, base), (_, raised) = (_routed_terms(monkeypatch, lr, ratios, seeds, step) for lr in (1.0, 30.0))
    engine, t = float(d.delta["routed"].get("granularity")), float(stats.t.isf(LEVEL, seeds - 1))

    def slope(values):
        return np.polyfit(np.log(ratios), np.log(values), 1)[0]

    def above(x) -> bool:
        return x.mean() > t * x.std(ddof=1) / math.sqrt(seeds)
    assert (base["members"].mean(1) > 3 * base["weights"].mean(1)).all(), base
    assert raised["weights"][0].mean() > raised["members"][0].mean(), raised
    assert above(engine - slope(base["routed"])), slope(base["routed"])
    assert above(slope(raised["routed"]) - slope(base["routed"])), (slope(base["routed"]), slope(raised["routed"]))
    assert above(engine - slope(raised["weights"])), slope(raised["weights"])


def _route_reading(monkeypatch, held) -> None:
    """Patch `Route`'s change at the selection held to ``held`` (the flip term kept)."""
    from tensor_engine import rulelang
    from tensor_engine.primitives import route as module
    monkeypatch.setattr(module.Route, "rule_set", rulelang.RuleSet(
        "route", forward=module.FORWARD, delta=rulelang.Cat(rulelang.Sum(held, module.K), module.FLIP),
        backward=(module.D_SCORES, module.D_VALUES), ranks=0))


def test_routed_sum_coherence_moves_no_coefficient_along_granularity(monkeypatch):
    """Normalised routing: every MUL_DELTA term of the routed change read uncorrelated over the k members
    (claims.ROUTE_FORWARD) leaves the inits and lrs along granularity and width x granularity (no shared expert; Adam,
    SGD; both readings) at the shipped rule's, which each member's own update sets. Only the routed change row moves,
    so the patch bites."""
    from tensor_engine import rulelang
    from tensor_engine.primitives import route as module

    def uncorrelated(weight, value):
        return rulelang.present("ROUTE_FORWARD", scale=rulelang.ONE_, weight=weight, top=module.TOP, value=value)
    reading = rulelang.Cat(uncorrelated(module.DWEIGHT, module.VALUES), uncorrelated(module.WEIGHT, module.DVALUES),
                           uncorrelated(module.DWEIGHT, module.DVALUES))

    def derived(ray: str, optimizer, gradient: str):
        graph = moe_block(shared_act=None).along({axis: Fraction(1) for axis in ray.split("+")}, axis="t")
        d = derive_for(graph, optimizer, Assumptions(gradient_scale=gradient))
        return (tuple(d.unresolved), {n: (p.sigma, p.mu) for n, p in d.params.items()}), d.delta["routed"]
    for ray, optimizer, reading_name in itertools.product(("granularity", "width+granularity"), (ADAM, SGD),
                                                         ("init", "training")):
        shipped, routed = derived(ray, optimizer, reading_name)
        assert shipped[0] == (), (ray, optimizer.name, reading_name)
        with monkeypatch.context() as patch:
            _route_reading(patch, reading)
            patched, moved = derived(ray, optimizer, reading_name)
        assert patched == shipped, (ray, optimizer.name, reading_name)
        assert moved != routed, (ray, optimizer.name, reading_name, moved)


def _down_projection_block(inputs: str) -> Graph:
    """A routed down projection of a member-private hidden (``inputs`` "private": each member's own silu(W_u x)), of a
    shared input drawn from SIGN_UPDATE_COHERENCE's law ("iid": dense i.i.d. Gaussian, positions independent) or of
    one hidden all members share, off that law ("tokens": silu(W_u x) of an embedded token, so tokens repeat and the
    frozen W_u correlates the hidden's coordinates). The scores are a fixed i.i.d. input ("tokens": the router's of
    the same stream), so the routed change is the members' term. Derived at the measured counts (`at_measurement`,
    reference k = 2): at the declared k = 1 the frozen router's gradient is zero where k does not grow, so it is no
    single power law and derive refuses ("tokens")."""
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


def _private_flags(graph) -> dict:
    return {op.output.name: op.attrs["private_input"] for op in graph.ops if "support_over" in op.attrs}


def test_member_private_input_is_structural():
    """The members' own fluctuations are uncorrelated only on a member-private input (`route.member_private`): a
    member-private matrix use's output, through ops local along the group; an input the members share (no group dim, or
    a broadcast) is not. The values' CLT action needs only member-private rows (``member_values``)."""
    from tests.rulecheck_differential_shared import route_graph
    assert _private_flags(moe_block()) == {"W_router": False, "W_gate": False, "W_up": False, "W_down": True}
    g = route_graph()
    (r,) = [op for op in g.ops if op.kind == "route"]
    assert _private_flags(g) == {"W_scores": False, "W_values": False} and r.attrs["member_values"]
    assert {kind: _private_flags(_down_projection_block(kind))["W_down"] for kind in ("private", "iid", "tokens")} == {
        "private": True, "iid": False, "tokens": False}


@contextlib.contextmanager
def _private_inputs():
    """Every routed use's input read member-private (`route.member_private` true): its fluctuations add as sqrt(k)."""
    from tensor_engine.primitives import route as module
    saved, module.member_private = module.member_private, lambda t, over: True
    try:
        yield
    finally:
        module.member_private = saved


@pytest.mark.parametrize("inputs, experts", [("private", 4), ("iid", 4), ("iid", 16), ("tokens", 4)],
                         ids=["private", "shared-half", "shared-eighth", "off-law"])
def test_granularity_conformance_member_input(inputs, experts):
    """On a member-private input the members' sign fluctuations add as sqrt(k): the routed change conforms and the
    aligned reading fails. On a shared input they correlate through the positions the members share, Theta(k / N) per
    pair, fixed along granularity: the engine's aligned reading is the exponent, approached from below as k grows
    (its rate is not derived, findings 2026-10-31), so the row is one-sided above, and the member-private reading
    (`_private_inputs`) fails it, on the claim's input law ("iid", k / N = 1/2 and 1/8) and off it ("tokens").
    Seeds: 6 private (its fits' a / spread measured >= 19, power ~1 at LEVEL); 24 shared, where only the slope's t
    margin is tested, picked by trial for the mutant to clear it (its power not derived)."""
    base = {"vocab": 64, "d_model": 32, "ff": 64, "experts": experts, "topk": 2}
    # private: four sizes, the tied rows' path mix to second order (`coord.law_drops`); shared: the slope only
    ratios, key = (4, 8, 16, 32) if inputs == "private" else (4, 8, 16), ("delta", "routed")
    graph = _down_projection_block(inputs)
    d, data, checks = _measured(graph, ADAM, "granularity", ratios, base, seeds=6 if inputs == "private" else 24,
                                batch=16, seq=16)
    routed, seeds = checks[key], 6 if inputs == "private" else 24
    band = _band(routed, seeds, ratios)
    if inputs == "private":
        assert _holds(routed, d, "granularity", ratios, data), routed
        with _aligned_members():
            aligned = derive_for(copy.deepcopy(d.graph), ADAM, INIT)
        assert not _holds(_row(graph, aligned, "granularity", ratios, data, key), aligned, "granularity", ratios, data)
        return
    assert routed.measured <= routed.engine + band, routed
    with _private_inputs():
        private = derive_for(copy.deepcopy(d.graph), ADAM, INIT)
    mutant = _row(graph, private, "granularity", ratios, data, key)
    assert mutant.measured > mutant.engine + band, mutant


@pytest.mark.parametrize("normalize", [True, False])
def test_routed_weights_change_along_width_and_granularity(normalize):
    """Only the router trains (members, shared expert, embedding and norm frozen), so the routed change is the weights'
    change sum_e dw_e (v_e - u). At the init reading its part along the output gradient is D^-1/2 of a member's term
    and the rest adds as sqrt(k) (claims.ROUTE_WEIGHTS_SPLIT): normalised, along width x granularity (D and k grow
    together) the change conforms and the training reading's aligned one (the derivation under
    `gradient_scale="training"`) fails; unnormalised weights grow with k, the router's lr follows and both readings
    agree (12 seeds: the t margin separates the two readings). SGD and Muon: the next test. The measured passes hold the
    selection, so the rows are the derivation's held reading (`validate.held_reading`)."""
    ratios = (1, 2, 4)
    d, data, checks = _router_only_measured(ADAM, normalize, seeds=12)
    routed = checks["delta", "routed"]
    training = _router_only_training(ADAM, normalize)
    aligned = _row(_router_only(normalize), training, "t", ratios, data, ("delta", "routed"))
    assert _holds(routed, d, "t", ratios, data), routed
    assert (aligned.engine != routed.engine) == normalize, aligned
    if normalize:
        assert not _holds(aligned, training, "t", ratios, data), aligned


def _router_only(normalize: bool) -> Graph:
    """The router-only MoE block along width x granularity jointly (axis "t")."""
    graph = moe_block("sqrt_softplus", shared_act="softplus", normalize=normalize)
    graph.freeze("embed", "ln", "W_gate", "W_up", "W_down", "W_shared_up", "W_shared_down")
    return graph.along({"width": Fraction(1), "granularity": Fraction(1)}, axis="t")


@cache
def _router_only_measured(optimizer, normalize: bool, seeds: int, base_sizes=tuple(MOE_BASE.items()), batch=2, seq=16):
    """`_router_only` measured at the init reading."""
    return _measured(_router_only(normalize), optimizer, "t", (1, 2, 4), dict(base_sizes),
                     seeds=seeds, batch=batch, seq=seq)


@cache
def _router_only_training(optimizer, normalize: bool):
    return derive_for(_router_only(normalize), optimizer)


def _rise(derivation, axis: str, base: dict, uses: int, ratios=(1, 2, 4), without=()) -> float:
    """The most the derivation's finite-size factors (`Derivation.rises`, but those ``without`` states) raise a change's
    slope along ``axis`` at the measured sizes: each factor's log-log slope, summed over all of them (a derived bound
    for every row only where each factor's statement derives every part it reads at 1: not the centering's along part
    under an update not linear in the gradient, where the check tests it)."""
    from tensor_engine.torch_model import Shape
    graph, total = derivation.graph, 0.0
    for rise in derivation.rises:
        if rise.stated not in without:
            factors = [rise.factor(lambda x, r=r: x.value({axis: r}) if isinstance(x, Mono)
                                   else Shape(base, {axis: r}, {}).size(graph, x.name), uses) for r in ratios]
            total += float(np.polyfit(np.log(ratios), np.log(factors), 1)[0])
    return total


def _rising(check, rise: float, seeds: int, ratios=(1, 2, 4)) -> bool:
    """Whether a change's slope lies within TOL below the engine's and at most its finite-size factors' rise above it
    (each side with its Student-t margin)."""
    band = _band(check, seeds, ratios)
    return -TOL - band <= check.error <= rise + band


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_routed_weights_factor(optimizer):
    """At the base (k = 2, N = 4, 32 positions; router-only, normalised, along width x granularity, 12 seeds) the
    routed change and the scores' rise toward the rules from below by the same weights' factor under all three (their
    errors within TOL of each other), by no more than the finite-size factors the derivation reads allow (`_rise`: the
    selected-mean centering and, under Muon, the router update's row-space share). Muon's scores need the row-space
    share: without it the bound fails. The next test removes both factors."""
    d, _, checks = _router_only_measured(optimizer, True, seeds=12)
    routed, scores = checks["delta", "routed"], checks["delta", "scores"]
    rise = _rise(d, "t", MOE_BASE, 2 * 16)
    assert abs(routed.error - scores.error) < TOL, (routed, scores)
    assert _rising(routed, rise, 12) and _rising(scores, rise, 12), (routed, scores, rise)
    if optimizer is MUON:
        assert not _rising(scores, _rise(d, "t", MOE_BASE, 2 * 16, without=(ROW_SPACE_SHARE,)), 12), scores


PAST_FACTORS_BASE = {**MOE_BASE, "experts": 16, "topk": 8}


@pytest.mark.parametrize("optimizer, seeds", [(ADAM, 12), (SGD, 128), (MUON, 48)], ids=["adam", "sgd", "muon"])
def test_routed_change_conforms_past_its_finite_size_factors(optimizer, seeds):
    """With k_base = 8 (centering 7/8 -> 31/32) and 4 positions per step (at most 4 distinct inputs, below N_base = 16:
    Muon's row-space share is 1) the routed change and the scores' conform below and lie within their remaining
    finite-size rise above (`_rising`) under all three, and the training reading's aligned routed change fails.
    ``seeds``: the fewest whose standard error separates the errors from TOL (SGD's step is the noisiest). The
    derivation reads the centering for normalised weights only. Muon at more positions per step: the next test."""
    d, data, checks = _router_only_measured(optimizer, True, seeds=seeds, base_sizes=tuple(PAST_FACTORS_BASE.items()),
                                           batch=1, seq=4)
    rise = _rise(d, "t", PAST_FACTORS_BASE, 4)
    for key in (("delta", "routed"), ("delta", "scores")):
        assert _rising(checks[key], rise, seeds), (checks[key], rise)
    aligned = _row(_router_only(True), _router_only_training(optimizer, True), "t", (1, 2, 4), data, ("delta", "routed"))
    assert not _rising(aligned, rise, seeds), aligned
    stated = {normalize: {r.stated for r in derive_for(_router_only(normalize), optimizer, INIT).rises}
              for normalize in (True, False)}
    assert {n: SELECTED_MEAN_CENTERING in s for n, s in stated.items()} == {True: True, False: False}
    assert (ROW_SPACE_SHARE in stated[True]) == (optimizer is MUON)


@pytest.mark.parametrize("normalize", [True, False])
def test_muon_router_change_exceeds_its_rises(normalize):
    """Open (P0.10.2): Muon still exceeds its rises with or without normalisation. N/k is constant along this ray."""
    seeds, ratios = 32, (1, 2, 4)
    for optimizer, fires in ((MUON, True), (ADAM, False)):
        d, _, checks = _router_only_measured(optimizer, normalize, seeds=seeds,
                                             base_sizes=tuple(PAST_FACTORS_BASE.items()), batch=1, seq=16)
        routed = checks["delta", "routed"]
        excess = routed.error > _rise(d, "t", PAST_FACTORS_BASE, 16) + _band(routed, seeds, ratios)
        assert excess == fires, (optimizer, routed)
        route_op = next(op for op in d.graph.ops if op.kind == "route")
        assert route_op.inputs[0].dims[0].size.get("t") == route_op.attrs["top"].get("t")
        assert not any(isinstance(i, NotDerived) and "upstream of its scores" in i for i in d.issues), optimizer
        assert SUMMED_ROUTER_UPDATE in d.stated
        assert (POLAR_ROUTER_ROWS in d.stated) == (optimizer is MUON)


def _identity_values_moe() -> Graph:
    """`moe_block("sqrt_softplus", shared_act="softplus")` with an identity activation on the route's values."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    experts = g.dim("experts", base_size=MOE_BASE["experts"], experts=1, granularity=1)
    topk = g.dim("topk", base_size=MOE_BASE["topk"], granularity=1)
    shared_ff = g.dim("shared_ff", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "W_router"), "sqrt_softplus", "scores")
    glu = g.mul(g.act(g.grouped(x, experts, ff, "W_gate"), "silu", "gate"), g.grouped(x, experts, ff, "W_up"), "glu")
    values = g.act(g.grouped(glu, experts, d, "W_down"), "identity", "values")
    routed = g.route(scores, values, experts, topk, "routed")
    shared = g.linear(g.act(g.linear(x, shared_ff, "W_shared_up"), "softplus", "shared_h"), d, "W_shared_down")
    h = g.add(h, g.add(routed, shared, "moe"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def _upstream_only_moe() -> Graph:
    """A MoE block training only the square projection into the router."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1)
    experts = g.dim("experts", base_size=MOE_BASE["experts"], experts=1)
    topk = g.dim("topk", base_size=MOE_BASE["topk"])
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    pre = g.linear(x, d, "W_pre")
    scores = g.act(g.linear(pre, experts, "W_router"), "sqrt_softplus", "scores")
    gate = g.act(g.grouped(x, experts, ff, "W_gate"), "silu", "gate")
    up = g.grouped(x, experts, ff, "W_up")
    values = g.grouped(g.mul(gate, up, "glu"), experts, d, "W_down")
    routed = g.route(scores, values, experts, topk, "routed")
    g.loss(g.linear(g.norm(g.add(h, routed, "res"), "ln_f"), vocab, "unembed"))
    g.freeze(*(name for name in g.params if name != "W_pre"))
    return g


@pytest.mark.parametrize("optimizer", [MUON, ADAM], ids=["muon", "adam"])
def test_an_upstream_flat_update_conforms_with_the_router_frozen(optimizer):
    """At fixed k, changing the router input conforms for both the scores and the routed output."""
    graph = _upstream_only_moe().along({"experts": Fraction(1)}, axis="t")
    base, seeds, ratios = {**MOE_BASE, "experts": 16}, 32, (1, 2, 4)
    d, _, checks = _measured(graph, optimizer, "t", ratios, base, seeds=seeds, batch=1, seq=16)
    assert not any(isinstance(i, NotDerived) for i in d.issues), d.issues
    rise = _rise(d, "t", base, 16, ratios)
    for name in ("routed", "scores"):
        check = checks["delta", name]
        margin = TOL + _band(check, seeds, ratios)
        assert -margin <= check.error <= margin + rise, (check, margin, rise)


def _growing_experts_router(identity_values: bool = False) -> Graph:
    """The router-only MoE block along experts (N grows, k = 2 fixed); ``identity_values``: the route reads its values
    through an identity activation, so they are no member-private matrix use (`route.member_values` false)."""
    graph = _identity_values_moe() if identity_values else moe_block("sqrt_softplus", shared_act="softplus")
    graph.freeze("embed", "ln", "W_gate", "W_up", "W_down", "W_shared_up", "W_shared_down")
    return graph.along({"experts": Fraction(1)}, axis="t")


def _fixed_k_growing_experts(optimizer, assumptions=INIT, identity_values: bool = False):
    """Routed change and its slope allowances at 16 positions per step over 32 seeds."""
    graph = _growing_experts_router(identity_values)
    base, seeds, ratios = {**MOE_BASE, "experts": 16}, 32, (1, 2, 4)
    d, _, checks = _measured(graph, optimizer, "t", ratios, base, seeds=seeds, batch=1, seq=16,
                             assumptions=assumptions, exposure_base_eps=BASE_EPS)
    routed = checks["delta", "routed"]
    engine = float(held_reading(d).delta["routed"].get("t"))
    return d, routed, engine, TOL + _band(routed, seeds, ratios), _rise(d, "t", base, 16)


def _rescaled_sign():
    """Adam's sign step rescaled to unit RMS by its own measured RMS: a size of the whole step (`UnitRMS` "actual")."""
    from tensor_engine.update_norms import UnitRMS
    return Chain(UnitRMS(Elementwise(memory_class="fixed"), by="actual"), "adam_rms")


@pytest.mark.parametrize("preset", ["synthesis", "rms"])
def test_a_router_step_rescaled_by_the_whole_step_is_refused_as_experts_grow(preset):
    """Adam's sign step rescaled by a size of the whole step, by a constraint (synthesis: normalised over the whole
    router on a sphere) or by a transform (`UnitRMS` "actual"): it keeps no coherent / own split and is refused, not
    read SIGN (synthesis's routed change measures 0.380 +- 0.012 against a 0.291 ceiling at 16 positions, 96 seeds)."""
    from tensor_engine.geometry import PRESETS
    optimizer = _rescaled_sign() if preset == "rms" else PRESETS[preset].optimizer
    d = derive_for(_growing_experts_router(), optimizer, INIT)
    assert [i.params for i in d.issues if isinstance(i, NotDerived) and "upstream of its scores" in i] == [
        ("W_router",)]
    assert "W_router" in d.assumptions.fraction_steps


@pytest.mark.parametrize("preset", ["mup", "lion", "ngpt", "row_normalized"])
def test_a_router_step_executed_as_its_transform_is_not_refused(preset):
    """Control for the test above: a per-entry normalisation (Adam, sign descent) unconstrained, Adam on nGPT's row
    sphere with raw steps (the executed step is the transform's), or on a row sphere with each row's step normalised by
    its own norm (per=row slope +0.02 against a 0.323 ceiling at 16 positions, 32 seeds; per matrix +0.37 against
    0.313), keeps its sign split and is not refused."""
    from tensor_engine import Structure
    from tensor_engine.calculus import LION, Manifold
    from tensor_engine.geometry import PRESETS
    from tensor_engine.param_geometry import param_geometry
    graph = _growing_experts_router()
    row = Assignment([(lambda p, g: True, ADAM, Manifold(per="row", step="normalized"))], "row_normalized")
    optimizer = {"lion": LION, "row_normalized": row}.get(preset) or PRESETS[preset].optimizer
    manifold = optimizer.manifold_for(graph.params["W_router"], param_geometry(graph)["W_router"])
    assert (manifold is not None) == (preset in ("ngpt", "row_normalized"))
    d = derive_for(graph, optimizer, INIT)
    assert dict(d.assumptions.structures)["W_router"] == Structure.SIGN
    assert not any(isinstance(i, NotDerived) and "upstream of its scores" in i for i in d.issues)


@pytest.mark.parametrize("rescaled", [True, False])
def test_routed_members_stepped_by_the_whole_step_are_refused(rescaled):
    """Members (router frozen, N grows) whose sign step is rescaled by its whole RMS: no reading of their routed change
    is shown a bound, so they are refused (`NotDerived`), not stated as the summed upper bound; Adam's per-entry step
    (control) is not refused."""
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    graph.freeze("embed", "ln", "W_router", "W_shared_up", "W_shared_down")
    d = derive_for(graph.along({"experts": Fraction(1)}, axis="t"), _rescaled_sign() if rescaled else ADAM, INIT)
    refused = [set(i.params) for i in d.issues if isinstance(i, NotDerived) and "its routed members" in i]
    assert refused == ([{"W_gate", "W_up", "W_down"}] if rescaled else [])
    assert UNSPLIT_ROUTED_UPDATE not in d.stated


def test_refused_rescaled_members_count_failed_and_unchecked_in_the_reach_tool():
    """`test_routed_members_stepped_by_the_whole_step_are_refused`'s rescaled members: recorded `rescaled routed
    update` FAILED, which the reach tool counts once more unchecked than the same derivation without that record."""
    from dataclasses import replace
    from tensor_engine.assumptions import RESCALED_ROUTED_UPDATE
    from tools import assumption_reach as reach
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    graph.freeze("embed", "ln", "W_router", "W_shared_up", "W_shared_down")
    optimizer = _rescaled_sign()
    d = derive_for(graph.along({"experts": Fraction(1)}, axis="t"), optimizer, INIT)
    rules_list = [parameterize(d, optimizer)]
    (failed,) = [o for o in d.decided if o.name == RESCALED_ROUTED_UPDATE.name]
    assert failed.outcome is Decision.FAILED and RESCALED_ROUTED_UPDATE not in d.stated
    counted = reach.counts(reach.assess(d, rules_list, "grid:routed", {}))
    without = reach.counts(reach.assess(replace(d, decided=tuple(o for o in d.decided if o is not failed)),
                                        rules_list, "grid:routed", {}))
    assert counted["failed records"] >= 1 and counted["unchecked"] == without["unchecked"] + 1


def test_a_refused_router_counts_failed_and_unchecked_in_the_reach_tool():
    """A whole-step rescaled router's refusal adds one failed and unchecked reach record."""
    from tools import assumption_reach as reach
    optimizer = _rescaled_sign()
    d = derive_for(_growing_experts_router(), optimizer, INIT)
    rules_list = [parameterize(d, optimizer)]
    assert [i.params for i in d.issues if isinstance(i, NotDerived) and "upstream of its scores" in i] == [
        ("W_router",)]
    (failed,) = [o for o in d.decided if o.name == UNSPLIT_ROUTER_UPDATE.name]
    assert failed.outcome is Decision.FAILED and UNSPLIT_ROUTER_UPDATE not in d.stated
    assessed = reach.assess(d, rules_list, "grid:routed", {})
    assert {"name": failed.name, "outcome": Decision.FAILED.value, "reason": failed.reason} in assessed["decided"]
    counted = reach.counts(assessed)
    without = reach.counts(reach.assess(replace(d, decided=tuple(o for o in d.decided if o is not failed)),
                                        rules_list, "grid:routed", {}))
    assert counted["failed records"] == without["failed records"] + 1
    assert counted["unchecked"] == without["unchecked"] + 1


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
@pytest.mark.parametrize("identity_values", [False, True], ids=["member-private", "identity"])
def test_a_fixed_k_flat_router_update_conforms_to_the_selected_rows_reading(
    gradient_scale, identity_values, monkeypatch,
):
    """At fixed k, Muon's routed slope conforms and exceeds the all-rows reading."""
    assumptions = Assumptions(gradient_scale=gradient_scale)
    d, routed, engine, margin, rise = _fixed_k_growing_experts(MUON, assumptions, identity_values)
    route_op = next(op for op in d.graph.ops if op.kind == "route")
    assert route_op.attrs["member_values"] == (not identity_values)

    # Re-evaluate the held selection at the executed scales so both readings use the same coefficients.
    with monkeypatch.context() as patch, provenance.scoped(provenance.zero_set(d)):
        patch_claim(patch, claims, "SELECTED_RMS", replace(SELECTED_RMS, terms=((("x", F_(1)),),)))
        all_rows_reading = evaluate_resolved(d.graph, d.scales, replace(d.assumptions, held_selection=True),
                                             d.evaluated_factors)
    all_rows = float(all_rows_reading.delta["routed"].get("t"))
    assert all_rows < engine, (all_rows, engine)
    old_ceiling = all_rows + margin + rise
    assert routed.measured > old_ceiling, (routed, all_rows, old_ceiling)
    assert engine - margin <= routed.measured <= engine + margin + rise, (routed, engine, margin, rise)

    assert not any(isinstance(i, NotDerived) and "upstream of its scores" in i for i in d.issues)
    assert not any(o.name == UNSPLIT_ROUTER_UPDATE.name and o.outcome is Decision.FAILED for o in d.decided)
    assert POLAR_ROUTER_ROWS in d.stated
    assert (SUMMED_ROUTER_UPDATE in d.stated) == (gradient_scale == "init" and not identity_values)


def test_a_flat_router_update_is_bounded_at_the_training_reading_under_adam():
    """Adam's sign update with identity values respects the training reading's ceiling."""
    d, routed, engine, margin, rise = _fixed_k_growing_experts(ADAM, Assumptions(), identity_values=True)
    assert not any(isinstance(i, NotDerived) for i in d.issues)
    assert POLAR_ROUTER_ROWS not in d.stated
    ceiling = engine + margin + rise
    assert routed.measured <= ceiling, (routed, ceiling)


def test_a_fixed_k_summed_router_update_is_bounded_as_experts_grow():
    """Adam respects the summed router bound as the experts grow at fixed k."""
    d, routed, engine, margin, rise = _fixed_k_growing_experts(ADAM)
    assert SUMMED_ROUTER_UPDATE in d.stated
    assert POLAR_ROUTER_ROWS not in d.stated
    ceiling = engine + margin + rise
    assert routed.measured <= ceiling, (routed, ceiling)


# polar steps declared at rank one (`rank_one_gradient`)
RANK_ONE_STEPS = {"muon": Chain(Orthogonal(rank="one"), "muon_rank_one"),
                  "soap": Chain(Rotated(True, True, rank="one"), "soap_rank_one")}


@pytest.mark.parametrize("step", sorted(RANK_ONE_STEPS))
def test_a_rank_one_polar_router_step_is_refused_at_16_positions_per_step(step):
    """The rank check refuses rank-one Muon and two-sided SOAP when the router reads rank 16."""
    with pytest.raises(ValueError, match="parameter W_router: rank 'one' .* rank 16 at the base"):
        _fixed_k_growing_experts(RANK_ONE_STEPS[step])


# ----- declared router sources (`Assumptions.router_sources`, claims.ROUTER_SOURCE_ACTION) --------------------------

# the declared count V against the rows' R = N (1 - 1 / k) = 2 at `MOE_BASE` and n N / k: at most R (the single-source
# cap), fixed above it (the overlap), growing with n N (the floor), and diffuse inputs (the floor, no count)
SOURCE_REGIMES = {"cap": RouterSources(Mono(), 2), "overlap": RouterSources(Mono(), 64),
                  "floor": RouterSources(Mono.of(width=1, experts=1), 4096),
                  "diffuse": RouterSources(coherent=False)}
ROUTER_STEPS = {"muon": MUON, "rms_matched": MOONLIGHT}       # plain and RMS-matched (`UnitRMS` by shape) polar steps
SOURCED_BASE = {"d_model": 64}      # with `MOE_BASE`'s N = 4, k = 2


def _sourced(regime: str | None) -> Assumptions:
    return Assumptions(router_sources=None if regime is None else (("routed", SOURCE_REGIMES[regime]),))


def _sourced_block(held: bool, base: dict | None = None) -> Graph:
    """The MoE block; ``held``: its router's input frozen (no input change for the grown router to act on)."""
    graph = moe_block()
    if held:
        graph.freeze("embed", "ln")
    return graph if base is None else with_base_counts(graph, base, 16)


@cache
def _sourced_rules(step: str, regime: str | None, held: bool = True, based: bool = False):
    d = derive_for(_sourced_block(held, SOURCED_BASE if based else None), ROUTER_STEPS[step], _sourced(regime))
    return d, parameterize(d, ROUTER_STEPS[step])


def _selected_gain(d):
    """The gain over a unit flat gain that W_router's update reads on its selected rows: the claim's terms at the counts
    its rule reads (`source_reading`; none declared: `SELECTED_RMS`' bound)."""
    op = _op_of(d.graph, "W_router")
    members, top = op.attrs["support_over"].size, op.attrs["support"]
    reading = source_reading(op, d.assumptions)
    if reading is None:
        return mono_max(SELECTED_RMS.exponent(x=Mono(), total=members, active=top))
    counts = {count.input: count.size for count in reading.counts}
    claim = ROUTER_SOURCE_ACTION if "sources" in counts else ROUTER_SOURCE_ACTION.restricted((0,))
    return mono_max(claim.exponent(x=Mono(), fan_in=read_fans(op)[0], members=members, top=top, **counts))


@pytest.mark.parametrize("held", [True, False], ids=["held-input", "trained-input"])
@pytest.mark.parametrize("step", sorted(ROUTER_STEPS))
def test_sources_declared_under_the_rows_keep_the_selected_rows_reading(step, held):
    """V <= N (1 - 1 / k) at the base: the sources are the occupied term, the claim's source term is `SELECTED_RMS`'
    bound and its floor is below it, so every rule is the undeclared one."""
    (d, declared), (plain, undeclared) = _sourced_rules(step, "cap", held), _sourced_rules(step, None, held)
    assert _selected_gain(d) == _selected_gain(plain)
    assert d.delta == plain.delta and d.issues == plain.issues
    for name, rule in undeclared.items():
        assert (declared[name].lr, declared[name].init_std, declared[name].weight_decay) == (
            rule.lr, rule.init_std, rule.weight_decay), name
    # (the grown router on a trained input's change keeps the bound's premise)
    assert DECLARED_ROUTER_SOURCES in d.stated and (POLAR_ROUTER_ROWS in d.stated) == (not held)
    assert POLAR_ROUTER_ROWS in plain.stated and DECLARED_ROUTER_SOURCES not in plain.stated


@pytest.mark.parametrize("regime", ["overlap", "floor", "diffuse"])
@pytest.mark.parametrize("step", sorted(ROUTER_STEPS))
def test_a_declared_regime_moves_the_router_lr_by_the_gain_its_rule_reads(step, regime):
    """With the router's input held, its own step stays Theta(1) (`ROUTER_MAXIMALITY`): the lr moves by exactly the
    gain its rule reads below `SELECTED_RMS`' bound, whatever the step's size reads (the RMS-matched one comes from the
    same lr chain); eps is not re-derived. A consistency of the lr chain with the rule: the executed slopes below are
    the check of the rule itself."""
    (d, declared), (plain, undeclared) = _sourced_rules(step, regime), _sourced_rules(step, None)
    gain, bound = _selected_gain(d), _selected_gain(plain)
    assert gain != bound
    assert declared["W_router"].lr + gain == undeclared["W_router"].lr + bound
    assert declared["W_router"].weight_decay + declared["W_router"].lr == (
        undeclared["W_router"].weight_decay + undeclared["W_router"].lr)
    assert str(declared["W_router"].eps) == str(undeclared["W_router"].eps)
    assert d.issues == [] and DECLARED_ROUTER_SOURCES in d.stated and POLAR_ROUTER_ROWS not in d.stated


@pytest.mark.parametrize("regime", sorted(SOURCE_REGIMES))
@pytest.mark.parametrize("step", sorted(ROUTER_STEPS))
def test_a_trained_router_input_keeps_the_lr_within_the_bound(step, regime):
    """The grown router acts on its input's change at the selected-rows bound (a change is no draw of the declared
    sources), so where that input trains no declaration lifts the lr above the undeclared one."""
    (d, declared), (_, undeclared) = _sourced_rules(step, regime, held=False), _sourced_rules(step, None, held=False)
    assert declared["W_router"].lr.le(undeclared["W_router"].lr)
    assert not any(isinstance(i, NotDerived) for i in d.issues)


RAY_RATES = [dict(zip(("width", "experts", "granularity"), rates)) for rates in itertools.product(range(3), repeat=3)
             if any(rates)]


@pytest.mark.parametrize("regime", ["cap", "overlap", "floor"])
@pytest.mark.parametrize("step", sorted(ROUTER_STEPS))
def test_a_coherent_lr_exceeds_the_bounds_only_on_covered_or_flagged_rays(step, regime):
    """Where a coherent declaration's lr grows faster than the undeclared one's on a ray, the occupied rank stays
    within the fan-in on it (the law is derived there), or the ray is a joint one along which an emitted "below"
    crossover with nothing derived past it grows: never on a single-axis ray. The floor has both kinds of ray."""
    (d, declared), (_, undeclared) = _sourced_rules(step, regime), _sourced_rules(step, None)
    reading = source_reading(_op_of(d.graph, "W_router"), d.assumptions)
    occupied, fan_in = reading.counts[0].size, reading.fan_in.size
    flagged = {c.axis for c in d.crossovers["delta", "W_router"]
               if c.claim == DECLARED_ROUTER_SOURCES.name and c.dropped is None}
    above = [ray for ray in RAY_RATES if declared["W_router"].lr.at(ray) > undeclared["W_router"].lr.at(ray)]
    uncovered = [ray for ray in above if occupied.at(ray) > fan_in.at(ray)]
    for ray in uncovered:
        assert sum(map(bool, ray.values())) > 1 and any(ray[axis] for axis in flagged), ray
    covered = [ray for ray in above if ray not in uncovered]
    assert (bool(covered), bool(uncovered)) == ((True, True) if regime == "floor" else (False, False))


def _source_crossovers(d, kind: str, holds: str) -> dict[str, list[crossover.Crossover]]:
    found: dict[str, list] = {}
    for c in d.crossovers["delta", "W_router"]:
        if (c.kind, c.holds) == (kind, holds) and c.claim in (ROUTER_SOURCE_ACTION.name, DECLARED_ROUTER_SOURCES.name):
            found.setdefault(c.axis, []).append(c)
    return found


def test_declared_sources_report_where_their_regime_ends():
    """At n = 64, N = 4, k = 2 (R = 2) with V = 1024 fixed: the base sits on the floor of the rows' regime and meets
    the source term along the width at n N / k = V (a sum of squares whose constant is not derived); along the experts
    the rows reach the fan-in at R = n, past which nothing is derived, and the sources at R = V, past which the
    sources' law holds; along the granularity k grows, so the rows count whole (the earlier end). Diffuse inputs report
    the counted rank's switch at N = n."""
    n, (members, top) = SOURCED_BASE["d_model"], (MOE_BASE["experts"], MOE_BASE["topk"])
    held = members * (1 - 1 / top)
    graph = _sourced_block(True, SOURCED_BASE)
    fixed = derive_for(graph, MUON, Assumptions(router_sources=(("routed", RouterSources(Mono(), 1024)),)))
    (summed,) = _source_crossovers(fixed, "identity", "above")["width"]
    assert summed.constant is None and summed.power == 2 and summed.under == (DECLARED_ROUTER_SOURCES,)
    assert summed.crossover == pytest.approx(1024 * top / (members * n))
    below = _source_crossovers(fixed, "alternatives", "below")
    assert set(below) == {"experts", "granularity"}
    for axis, rows, exact in (("experts", held, True), ("granularity", members, False)):
        aspect, sources = sorted(below[axis], key=lambda c: c.dropped is not None)
        assert (aspect.dropped, sources.dropped, aspect.conservative, sources.conservative) == (None, 0, exact, exact)
        assert aspect.crossover == pytest.approx(n / rows) and sources.crossover == pytest.approx(1024 / rows)
        assert "not derived past it" in str(aspect) and aspect.max_ratio() == aspect.crossover
    assert not _source_crossovers(fixed, "alternatives", "above")
    rules_ = parameterize(fixed, MUON)
    exported = export_rules(fixed, rules_, optimizer=MUON, base_sizes={"width": 64, "experts": 1, "granularity": 1})
    assert load_rules(exported).crossovers["delta", "W_router"] == fixed.crossovers["delta", "W_router"]
    diffuse = derive_for(graph, MUON, _sourced("diffuse"))
    switch = _source_crossovers(diffuse, "alternatives", "above")
    assert {axis: [c.crossover for c in found] for axis, found in switch.items()} == {
        "experts": [n / members], "granularity": [n / members], "width": [members / n]}


def test_router_sources_are_validated_against_the_graph():
    with pytest.raises(DerivationError, match="router_sources names no route of this graph: \\['scores'\\]"):
        derive_for(moe_block(), MUON, Assumptions(router_sources=(("scores", SOURCE_REGIMES["cap"]),)))
    with pytest.raises(DerivationError, match="not a scaling axis"):
        derive_for(moe_block(), MUON, Assumptions(router_sources=(("routed", RouterSources(Mono.of(batch=1), 2)),)))
    with pytest.raises(ValueError, match="duplicate router_sources"):
        Assumptions(router_sources=(("routed", SOURCE_REGIMES["cap"]), ("routed", SOURCE_REGIMES["floor"])))
    with pytest.raises(ValueError, match="RouterSources instances"):
        Assumptions(router_sources=(("routed", Mono()),))
    with pytest.raises(ValueError, match="have no source count"):
        RouterSources(Mono(), 2, coherent=False)
    with pytest.raises(ValueError, match="need their count's growth"):
        RouterSources(Mono())


UNREAD = "its declared router sources are not read"


def test_sources_declared_for_a_router_that_cannot_read_them_change_nothing():
    """A sign step (Adam) has no flat update; a router whose scores have a dense reader stays refused; sources
    occupying more directions than the fan-in at the base build (R = 2, n = 1) are outside the law; under a rank cap
    the smaller of sources and rows at the base is unknown. Each keeps its undeclared rules and says so."""
    def rows(d, optimizer):
        return {name: (rule.lr, rule.init_std) for name, rule in parameterize(d, optimizer).items()}
    declared = _sourced("floor")
    adam = derive_for(moe_block(), ADAM, declared)
    assert [i for i in adam.issues if UNREAD in i and "no flat update" in i]
    assert rows(adam, ADAM) == rows(derive_for(moe_block(), ADAM), ADAM)
    assert DECLARED_ROUTER_SOURCES not in adam.stated
    dense = derive_for(_top_one_with_aux_scores(), MUON, Assumptions(router_sources=(
        ("routed", RouterSources(coherent=False)),)))
    assert [i.params for i in dense.issues if isinstance(i, NotDerived) and "upstream of its scores" in i] == [
        ("router",)]
    assert [i for i in dense.issues if UNREAD in i] and DECLARED_ROUTER_SOURCES not in dense.stated
    capped = Chain(Orthogonal(rank=Mono.of(width="1/2")), "muon_capped")
    for graph, optimizer, why in ((_sourced_block(True, {"d_model": 1}), MUON, "more than its fan-in 1"),
                                  (_sourced_block(True), capped, "rank cap's base value is")):
        outside = derive_for(graph, optimizer, declared)
        assert [i for i in outside.issues if UNREAD in i and why in i], (why, outside.issues)
        assert rows(outside, optimizer) == rows(derive_for(graph, optimizer), optimizer)
        assert POLAR_ROUTER_ROWS in outside.stated and DECLARED_ROUTER_SOURCES not in outside.stated


def _selected_step(transform, n: int, members: int, sources: int | None, seed: int, top=2, tokens=2048,
                   fresh=2048) -> float:
    """The RMS over fresh tokens' selected logits of one `EngineOptimizer` step (lr 1, no decay) of a router alone
    through the shipped score map and normalised top-k route (loss sum_t g_t y_t over ``tokens`` positions, fixed scalar
    member values): inputs and their adjoints a function of one of ``sources`` uniform types (None: i.i.d., diffuse),
    the fresh tokens new draws of the same population."""
    from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS
    gen = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)
    weight = nn.Parameter((torch.rand(members, n, generator=gen, dtype=torch.float64) * 2 - 1) / math.sqrt(n))
    start, values = weight.detach().clone(), draw(members, 1)
    if sources is None:
        x, adjoint, held_out = draw(tokens, n), draw(tokens), draw(fresh, n)
    else:       # only the drawn types' means are made
        drawn, types = torch.unique(torch.randint(0, sources, (tokens + fresh,), generator=gen), return_inverse=True)
        means, marks = draw(len(drawn), n), draw(len(drawn))
        x, adjoint, held_out = means[types[:tokens]], marks[types[:tokens]], means[types[tokens:]]
    routed = torch_ops.route(sqrt_softplus(x @ weight.T), values.expand(tokens, members, 1), top, normalize=True)
    (adjoint * routed.squeeze(-1)).sum().backward()
    EngineOptimizer([{"params": [weight], "lr": 1.0, "betas": (0.9, 0.99), "eps": NEWTON_SCHULZ_EPS,
                      "transform": transform, "weight_decay": 0.0, "out_ndim": 1}]).step()
    selected = (held_out @ start.T).topk(top, dim=-1).indices
    return (held_out @ (weight.detach() - start).T).gather(1, selected).pow(2).mean().sqrt().item()


# The fixtures of the declared regimes along an axis: (regime, axis) -> (the axis's sizes, the step's arguments at a
# size, the regime whose rule must miss it). Sources against R = N (1 - 1 / k) and n N / k (k = 2): the cap 16 <= 32;
# the overlap 8 < 64 < 8 n along width and 4 E <= 32 < 256 < 1024 E along experts; the floor 512 n > 32 n.
SELECTED_STEPS = {
    ("cap", "width"): ((64, 128, 256, 512), lambda n: dict(n=n, members=64, sources=16), "diffuse"),
    ("diffuse", "width"): ((64, 128, 256, 512), lambda n: dict(n=n, members=64, sources=None), "cap"),
    ("floor", "width"): ((64, 128, 256, 512), lambda n: dict(n=n, members=64, sources=512 * n), "cap"),
    ("overlap", "width"): ((128, 256, 512, 1024), lambda n: dict(n=n, members=16, sources=64), "floor"),
    ("overlap", "experts"): ((8, 16, 32, 64), lambda e: dict(n=1024, members=e, sources=256, tokens=4096), "cap"),
}
# over 5 seeds every fixture's slope sits within 0.061 of its rule's (the overlap along experts, whose floor still
# shows at E = 8) with a spread of at most 0.05, and the i.i.d. and capped nulls along experts within [-0.063, 0.028];
# the rules told apart differ by 0.5
SELECTED_STEP_TOL = 0.1


@cache
def _selected_step_slope(step: str, regime: str, axis: str, seed: int) -> float:
    graph = moe_block()
    transform = ROUTER_STEPS[step].transform_for(graph.params["W_router"], param_geometry(graph)["W_router"])
    sizes, arguments, _ = SELECTED_STEPS[regime, axis]
    steps = [_selected_step(transform, seed=seed, **arguments(size)) for size in sizes]
    return float(np.polyfit(np.log(sizes), np.log(steps), 1)[0])


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("regime,axis", sorted(SELECTED_STEPS))
@pytest.mark.parametrize("step", sorted(ROUTER_STEPS))
def test_the_executed_selected_step_follows_its_declared_regime(step, regime, axis, seed):
    """Per unit lr the fresh tokens' selected logits move as 1 / lr of the regime's derived router rule (its input
    held, its own step Theta(1)), and not as the rule of another regime: told apart on each seed. The RMS-matched step
    is not run along experts: its shape factor reads min(n, N) at its asymptote N > n there, at any declaration."""
    if (step, axis) == ("rms_matched", "experts"):
        pytest.skip("the shape factor's min(fan-in, rows) is read past N = n along experts alone")
    measured = _selected_step_slope(step, regime, axis, seed)
    other = SELECTED_STEPS[regime, axis][2]
    predicted = {r: -float(_sourced_rules(step, r)[1]["W_router"].lr.get(axis)) for r in (regime, other)}
    assert abs(measured - predicted[regime]) <= SELECTED_STEP_TOL, (measured, predicted)
    assert abs(measured - predicted[other]) > SELECTED_STEP_TOL, (measured, predicted)


def test_flat_router_is_a_built_contraction_with_equal_dense_fans():
    graph = topk_moe(True, top=2)
    router = _op_of(graph, "gate")
    fan_in, fan_out = read_fans(router)
    assert fan_in == fan_out and router.attrs["support"] != fan_out
    flat, aligned = (solve.resolve_assumptions(graph, Assumptions(update_alignment=how)) for how in ("flat", "aligned"))
    assert router in provenance.contractions(graph, flat)
    assert router not in provenance.contractions(graph, aligned)


def test_only_flat_route_crosses_init_gains_on_selected_rows():
    graph = Graph()
    inp = graph.dim("in", width=1)
    over = graph.dim("over", width=1)
    rows = graph.dim("rows", outer=1)
    x = graph.input("x", inp, encoding="dense")
    y = graph.linear(x, (over, rows), "W")
    y.producer.attrs.update(support_over=over, support=ONE)
    graph.loss(y)
    flat, aligned = (solve.resolve_assumptions(graph, Assumptions(update_alignment=how)) for how in ("flat", "aligned"))
    fan_in, fan_out = read_fans(y.producer)
    active_rows = fan_out - over.size + y.producer.attrs["support"]
    built, clt = claims.PROPAGATION_SPLIT.exponent(
        sigma=ONE, fan_in=fan_in, fan_out=active_rows, dx=ONE, factor=ONE, share=ONE)
    assert solve._crossed_fans(graph, flat) == {"W": [clt - built]}
    assert solve._crossed_fans(graph, aligned) == {}
    assert y.producer in provenance.contractions(graph, flat)
    assert y.producer not in provenance.contractions(graph, aligned)
    dense_built, _ = claims.PROPAGATION_SPLIT.exponent(
        sigma=ONE, fan_in=fan_in, fan_out=fan_out, dx=ONE, factor=ONE, share=ONE)
    dense_bound, selected_bound = (-clt).min(-dense_built), (-clt).min(-built)
    assert not dense_bound.le(selected_bound)
    issue = solve._crossed_init_held(graph, flat, {}, "W", dense_bound, "joint init held", [])
    assert isinstance(issue, NotDerived) and f"exceeds the largest stable init of its uses {selected_bound}" in issue


@pytest.mark.parametrize("rates", [
    pytest.param({"width": 2, "experts": 1}, id="fixed-k"),
    pytest.param({"width": 3, "experts": 1, "granularity": 1}, id="growing-k"),
])
def test_flat_router_init_reads_the_active_fan_out(rates):
    # Grow fan-in faster than total rows, and total rows faster than k.
    graph = moe_block("sqrt_softplus", shared_act="softplus").along(rates)
    d = derive_for(graph, MUON)
    router = _op_of(d.graph, "W_router")
    fan_in, fan_out = read_fans(router)
    active = router.attrs["support"]
    param = d.params["W_router"]
    assert param.structure == "flat" and POLAR_ROUTER_ROWS in d.stated and SELECTED_BUILT_ROWS in d.stated

    built_gain, clt_gain = claims.PROPAGATION_SPLIT.exponent(
        sigma=ONE, fan_in=fan_in, fan_out=active, dx=ONE, factor=ONE, share=ONE)
    assert param.sigma == -built_gain

    x, dx = d.forward[router.inputs[0].name], d.delta[router.inputs[0].name]
    p = rules.ParamScales(param.sigma, None)
    dense_gain, _ = claims.PROPAGATION_SPLIT.exponent(
        sigma=ONE, fan_in=fan_in, fan_out=fan_out, dx=ONE, factor=ONE, share=ONE)
    assert not built_gain.le(dense_gain) and not built_gain.le(clt_gain)
    clt = param.sigma + clt_gain + dx
    for share, dominant in ((ONE, built_gain), ((clt_gain - built_gain) * 2, clt_gain)):
        built = param.sigma + built_gain + dx + share
        whole = param.sigma + dominant + dx
        assumptions = replace(d.assumptions, propagation=Propagation(((router.output.name, dx + share),)))
        for channel, terms, emits in (("prop", [whole], []), ("prop_grown", [], [(rules.Channel.PROP, whole)]),
                                      ("local", [clt], [(rules.Channel.SHARED, built)]),
                                      ("shared", [built], [(rules.Channel.LOCAL, clt)])):
            ctx = _Context(assumptions, channel=channel, factor=ONE)
            assert rules.delta(router, [x], [dx], p, ctx) == terms
            assert ctx.emits == emits


def test_auto_muon_reads_the_router_on_its_selected_rows_at_16_fixed_positions():
    """A growing expert count with 16 fixed positions per step: the router reads a fixed rank above one, a flat Muon
    update (master read it "one", aligned) whose use carries the selection, so its update is read on the selected
    rows (`POLAR_ROUTER_ROWS`, #336), not refused as unsplit."""
    from tensor_engine.assumptions import UNSPLIT_ROUTER_UPDATE
    from tensor_engine.validate import at_measurement

    graph = at_measurement(_growing_experts_router(), {**MOE_BASE, "experts": 16}, {}, batch=1, seq=16)
    optimizer = MUON.with_settings(rank="auto")
    d = derive_for(graph, optimizer, INIT)
    assert POLAR_ROUTER_ROWS in d.stated
    assert not any(o.name == UNSPLIT_ROUTER_UPDATE.name for o in d.decided)
    assert not any(isinstance(i, NotDerived) and "upstream of its scores" in i for i in d.issues)
    r = d.params["W_router"]
    reading = optimizer.rank_reading(r.param, r.geometry)
    assert (reading.rank, reading.base) == (ExactRank(ONE), 16)


# seeds giving every check of the Muon granularity run k se within the allowance (`validate.gate`'s power rule)
MUON_GRANULARITY_SEEDS = powered_seeds(13)


def _crossover_bounded(checks, derivation, axis: str) -> list:
    """``checks`` with each forward or change row the crossovers along ``axis`` move one way (`coord.row_law`) bounded
    on that side: open below where they lower it, above where they raise it (`validate.bounds` does not read them)."""
    sides = {crossover.LOWERS: UPPER, crossover.RAISES: LOWER}
    out = []
    for c in checks:
        direction = row_law(derivation.crossover_reach(axis).get((c.quantity, c.name), ()))[0]
        if direction is not None and c.bound is not None:
            raise ValueError(f"{c}: bounded already ({c.bound.why})")
        out.append(c if direction is None else replace(c, bound=Bound(sides[direction], f"crossovers {direction} it")))
    return out


def test_granularity_conformance_muon():
    """Muon along granularity, at the init reading: every check but the router's change and the scores' passes the
    gate (`validate.gate`), the rows the crossovers along granularity lower open below (`_crossover_bounded`: W_router's
    and W_down's propagation splits and the route's weights split reach routed, moe, res and W_down; their joint law is
    not identifiable at three sizes, Adam's test fits it at four). The router's change and the scores' rise above the
    engine by no more than the finite-size factors the derivation reads allow (`_rise`: the row-space share, N =
    fan_out growing toward the 32 inputs per step, and the selected-mean centering), and they do rise (beyond the t
    margin). routed also reads the members' flat updates aligned (`unsplit routed update`, an upper bound)."""
    graph = moe_block("sqrt_softplus", shared_act="softplus")
    seeds = MUON_GRANULARITY_SEEDS
    d, _, checks = _measured(graph, MUON, "granularity", seeds=seeds, **GRANULARITY)
    assert set(checks) == expected_quantities(graph)
    rising = [checks.pop(("delta", name)) for name in ("W_router", "scores")]
    assert gate(_crossover_bounded(checks.values(), d, "granularity"), SMALL_SIZES) == ([], [])
    ray = graph.along({"granularity": Fraction(1)}, axis="granularity")     # capture is read on one ray
    rise = _rise(derive_for(ray, MUON, INIT), "granularity", MOE_BASE, 2 * 16)
    assert all(_rising(c, rise, seeds) and c.error > _band(c, seeds, (1, 2, 4)) for c in rising), (rising, rise)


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
    # derivative bounds 1 and 1/2 (claims.ACT_SOFTPLUS_BACKWARD), numerically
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
                    exposure_constant=Fraction(1, 2), support_spreads=(SPREAD_ROUTING,))
    with pytest.raises(DerivationError, match="W: parameter uses have different data exposures"):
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


def _fixed_route(router: tuple[str, ...], biased: bool, members: int = 4, top: int = 2) -> Graph:
    """Top ``top`` of ``members`` fixed members; scores the activations ``router`` of a linear map (none: signed)."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=members), g.dim("topk", base_size=top)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    scores = g.linear(x, experts, "W_router")
    for i, fn in enumerate(router):
        scores = g.act(scores, fn, f"scores{i}")
    values = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "relu", "hidden"), experts, d, "W_down")
    g.loss(g.linear(g.route(scores, values, experts, topk, "routed", selection_bias=biased), vocab, "head"))
    return g


@pytest.mark.parametrize("router, biased, members, top", [
    (("sigmoid",), True, 4, 2), ((), False, 4, 2), ((), True, 4, 2), (("relu",), False, 2, 2),
    (("sigmoid",), False, 4, 2)])
def test_spread_routing_stays_stated_unless_the_selection_ranks_scores_floored_above_zero(router, biased, members, top):
    """Over fixed members the brackets (S / s_max in [1, k], s_max / RMS(scores) in [1, N^1/2]) need the selected
    maximum to be the global one and S > 0: a selection bias picks small scores ((1/n, 1/n, 1) under bias (2, 2, 0):
    S = 2/n, the score gradient grows as n), signed scores rank a small top under large negatives, and relu scores of
    two members, both selected, are both 0 (S = 0) with probability 1/4 at every width. Only a floor at a positive
    constant (`base.entry_floor` POSITIVE) certifies S > 0; a sigmoid of unbounded logits has none derived. Contrast:
    an unbiased sigmoid of a capped input (tanh)."""
    graph = _fixed_route(router, biased, members, top)
    route_op = next(op for op in graph.ops if op.kind == "route")
    routed = [op for op in graph.ops if "support_over" in op.attrs]
    assert not provenance.count_grows(route_op.inputs[0].dims[0].size)
    assert SPREAD_ROUTING in primitives.of(route_op).stated(route_op)
    assert routed and all(SPREAD_ROUTING in support_stated(op) for op in routed)
    contrast = _fixed_route(("tanh", "sigmoid"), False)
    route_op = next(op for op in contrast.ops if op.kind == "route")
    assert SPREAD_ROUTING not in primitives.of(route_op).stated(route_op)
    assert all(SPREAD_ROUTING not in support_stated(op) for op in contrast.ops if "support_over" in op.attrs)


def _population_loads(config, scores, k, experts):
    """Each expert's selected fraction of ``scores`` under the configuration's current bias."""
    picked = config.selection(scores, k, None).flatten()
    return torch.bincount(picked, minlength=experts).double() / scores.shape[0]


def test_aux_free_sign_step_recurs_at_a_balanced_router():
    """E = 2, k = 1, centred Gaussian tokens: a balanced router has load 1/2, but the constant sign step then moves the
    bias difference to +-2 gamma, whose population load is Phi(+-2 gamma / sqrt(v_d)), v_d = ||W0 - W1||^2 / d (the
    score difference is N(0, v_d)). The imbalance recurs: on a fixed batch the bias difference alternates between 0 and
    +-2 gamma, so the load alternates exactly; the two-cycle is that of the sign step, not of the sampling."""
    d, gamma, tokens, population = 64, 0.25, 1001, 100000     # odd: the count never ties the target
    gen = torch.Generator().manual_seed(0)
    weights = torch.randn(2, d, generator=gen)
    v_d = ((weights[0] - weights[1]) ** 2).sum().item() / d
    off = stats.norm.cdf(2 * gamma / math.sqrt(v_d))
    config = AuxFreeBias(2, step=gamma)
    probe = torch.randn(population, d, generator=gen) @ weights.T / math.sqrt(d)
    x = torch.randn(tokens, d, generator=gen) @ weights.T / math.sqrt(d)
    loads = []
    for step in range(6):
        loads.append(_population_loads(config, probe, 1, 2)[0].item())
        route(x, torch.ones(tokens, 2, 1), 1, normalize=False, configuration=config, update_state=True)
    band = 6 * math.sqrt(0.25 / population)       # 6 binomial standard deviations of the population estimate
    assert loads[0::2] == pytest.approx([0.5] * 3, abs=band)
    assert loads[1] == loads[3] == loads[5]
    assert min(abs(loads[1] - off), abs(loads[1] - (1 - off))) < band
    assert abs(loads[1] - 0.5) > 0.1       # an O(1) gap, independent of the sampling band


def _score_clusters(u, v):
    zero = torch.zeros_like(u)
    return ((0.25, torch.stack((10 + u, -10 + v, zero), 1)),
            (0.25, torch.stack((1 + u, zero, -1 - v), 1)),
            (0.5, torch.stack((zero, 5 + u, -5 - v), 1)))


def _cluster_loads(bias, m):
    """Top-1 loads of the three-cluster law under ``bias``: the shared Gaussian shift cancels in the ranking, and the
    clusters' uniform pairs (u, v) are integrated on an m by m midpoint grid."""
    grid = (torch.arange(m, dtype=torch.float64) + 0.5) / m
    u, v = (t.flatten() for t in torch.meshgrid(grid, grid, indexing="ij"))
    loads = torch.zeros(3, dtype=torch.float64)
    for weight, scores in _score_clusters(u, v):
        picked = (scores + bias.double()).argmax(1)
        loads += weight * torch.bincount(picked, minlength=3).double() / len(u)
    return loads


def test_one_quantile_sweep_does_not_balance_top_k():
    """Counterexample 23's law (three score clusters with a shared Gaussian shift): one frozen-cutoff sweep leaves the
    top-1 loads near (3/8, 1/2, 1/8), not 1/3 each. Population sweep quantiles are (5/3, 16/3, -4/3);
    `observe` negates them and centres the biases, so b2 - b0 = 3.
    Only cluster B can change winner near this bias: it compares u + v with b2 - b0 - 2. Its density is at most 1
    and its mass 1/4, giving load error <= |(b2 - b0) - 3|/4 plus midpoint error <= 1/(4m). A separate evaluation
    sample checks the integrated loads within 6 binomial standard deviations."""
    gen = torch.Generator().manual_seed(0)

    def tokens(n):
        u, v, kind = (torch.rand(n, generator=gen) for _ in range(3))
        clusters = _score_clusters(u, v)
        cutoffs = torch.tensor([weight for weight, _ in clusters]).cumsum(0)[:-1]
        index = torch.bucketize(kind, cutoffs, right=True)
        picked = torch.stack([scores for _, scores in clusters])[index, torch.arange(n)]
        return picked + torch.randn(n, 1, generator=gen)

    population = 100000
    config = QuantileBalancing(3)
    sweep = tokens(population)
    route(sweep, torch.ones(len(sweep), 3, 1), 1, normalize=False, configuration=config, update_state=True)
    grid_size = 1000
    exact = _cluster_loads(config.bias, grid_size)
    # At q = 2/3 and density f = 1/4, sd(quantile) ~ sqrt(q(1-q)/(n f^2)); the shared sample gives
    # sd(b2-b0) <= 2 sd(quantile). Propagate 3 sd through load sensitivity 1/4, then add midpoint error.
    q, density = 2 / 3, 0.25
    quantile_sd = math.sqrt(q * (1 - q) / (population * density**2))
    law_band = 3 * (2 * quantile_sd) / 4 + 1 / (4 * grid_size)
    assert exact.tolist() == pytest.approx((3 / 8, 1 / 2, 1 / 8), abs=law_band)
    band = 6 * torch.sqrt((exact * (1 - exact)).max() / population).item()
    loads = _population_loads(config, tokens(population), 1, 3)
    assert loads.tolist() == pytest.approx(exact.tolist(), abs=band)
    assert (exact - 1 / 3).abs().max() > 0.15


# Counterexamples of the #177 reviews to a "boundary avoidance refuted" statement: each router sits on a vanishing
# margin ray (ranking n^-1/2 at init against a trained scale of 1) with N - k = 2 and no selection bias, yet one step
# leaves the cutoff between the k-th and (k+1)-th ranking entries uncontested: the engine must keep stating avoidance.
MEMBERS, TOP = 4, 2
VALUES = (1.0, 1.1, 1.2, 1.3)       # the members' fixed scalar values, a separate input
AUX_WEIGHTS = (-9.0, -3.0, 3.0, 9.0)
ETA = 4.0                           # the maximal-scale rate: W steps ETA / n, the bias ETA
WIDTHS = (1024, 4096, 16384)
SEEDS = 3


def _counterexample(case: str) -> Graph:
    """The review's router: scores of ``z = W x`` over a unit-norm-per-coordinate dense input (``a``: sigmoid, ``b``:
    feature_softmax, ``c``: z + b with an auxiliary loss on z, ``d``: the raw z with an auxiliary loss on it), routed
    unnormalised over the values input."""
    g = Graph()
    members, top = g.dim("members", base_size=MEMBERS, experts=1), g.dim("top", base_size=TOP)
    x = g.norm(g.input("x", g.dim("hidden", width=1), encoding="dense"), "ln")
    values = g.input("values", (members, g.dim("fixed")), encoding="dense")
    z = g.linear(x, members, "W")
    scores = {"a": lambda: g.act(z, "sigmoid", "scores"), "b": lambda: g.feature_softmax(z, members, "scores"),
              "c": lambda: g.bias(z, "b", zero_init=False), "d": lambda: z}[case]()
    if case in "cd":
        g.loss(z)
    g.loss(g.route(scores, values, members, top, "routed", normalize=False))
    return g


def _vanishing_ops(d) -> set[str]:
    return {r.op for r, ray in d.regimes().items() if r.diagnostic and ray not in (None, "unknown")}


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
@pytest.mark.parametrize("case", "abcd")
def test_counterexample_routers_stay_on_a_vanishing_margin_and_state_boundary_avoidance(case, optimizer):
    """The engine does not refute avoidance on the reviews' counterexamples: each is on a vanishing margin ray and
    still states it. The derived bias init is Theta(1) (it would not vanish), so case c sets the review's b ~ n^-1
    through `evaluate`."""
    d = derive_for(_counterexample(case), optimizer)
    if case == "c":
        scales = {**d.scales, "b": replace(d.scales["b"], sigma=Mono.of(width=-1))}
        d = evaluate(d.graph, scales, d.assumptions)
    assert _vanishing_ops(d) == {"routed"}
    names = [s.name for s in d.stated]
    assert names.count("boundary avoidance") == 1


def _one_step(case: str, n: int, seed: int, sign: float, optimizer: str):
    """The initial selection and the cutoff gap after one ``optimizer`` step ("sgd" or "adam", torch's) at rate ETA / n
    (the bias at ETA) on the case's loss through `torch_ops.route`: z = W x with W ~ N(0, n^-2), b likewise, x = 1."""
    gen = torch.Generator().manual_seed(seed)
    weights = (torch.randn(MEMBERS, n, generator=gen, dtype=torch.float64) / n).requires_grad_()
    bias = (torch.randn(MEMBERS, generator=gen, dtype=torch.float64) / n).requires_grad_()
    x, values = torch.ones(n, dtype=torch.float64), torch.tensor(VALUES, dtype=torch.float64)
    aux = torch.tensor(AUX_WEIGHTS, dtype=torch.float64)

    def ranking():
        z = weights @ x
        return z, (z + bias if case == "c" else z)

    z, rank = ranking()
    scores = {"a": torch.sigmoid(z), "b": torch.softmax(z, -1), "c": rank, "d": z}[case]
    routed = torch_ops.route(scores[None], values[None, :, None], TOP, False).sum()
    (sign * routed + (aux * z).sum() * (case in "cd")).backward()
    groups = [{"params": [weights], "lr": ETA / n}, {"params": [bias], "lr": ETA if case == "c" else 0.0}]
    (torch.optim.SGD(groups) if optimizer == "sgd" else torch.optim.Adam(groups, eps=1e-12)).step()
    cut = ranking()[1].detach().sort(descending=True).values[TOP - 1:TOP + 1]
    return rank.detach().topk(TOP).indices, (cut[0] - cut[1]).item()


def _limit_gap(case: str, selected: tuple[int, ...], sign: float, optimizer: str) -> float:
    """The cutoff gap of the n -> infinity ranking after the step, from the loss gradients at a zero ranking (m the
    selected mask, a the values): the routed term's ``sign`` times a m / 4 for ``a`` (sigmoid'(0) = 1/4), the softmax
    Jacobian at p = 1/N's a m / 4 - sum(a m) / 16 for ``b``, a m for ``c`` and ``d`` plus their aux weights; ``c``'s
    bias takes the routed term again. Each moves the ranking by -ETA times the gradient (SGD) or its sign (Adam's first
    step; x = 1 keeps a row's entries one sign)."""
    mask = torch.zeros(MEMBERS, dtype=torch.float64)
    mask[list(selected)] = 1
    a, c = torch.tensor(VALUES, dtype=torch.float64), torch.tensor(AUX_WEIGHTS, dtype=torch.float64)
    routed = sign * {"a": a * mask / 4, "b": a * mask / 4 - (a * mask).sum() / 16}.get(case, a * mask)
    paths = (routed + c, routed) if case == "c" else (routed + c,) if case == "d" else (routed,)
    step = (lambda g: g) if optimizer == "sgd" else torch.sign
    cut = (-ETA * sum(step(g) for g in paths)).sort(descending=True).values[TOP - 1:TOP + 1]
    return (cut[0] - cut[1]).item()


COUNTEREXAMPLE_CASES = [(case, sign) for case in "abcd" for sign in (1.0, -1.0)]



@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
@pytest.mark.parametrize("case, sign", COUNTEREXAMPLE_CASES)
def test_counterexample_routers_keep_an_uncontested_cutoff_through_the_executed_route(case, sign, optimizer):
    """The limit ranking's cutoff gap is positive for every initial selection (Theta(1): no tie), and one step through
    `torch_ops.route` and autograd lands within half of it at every width and seed. ``sign``: the routed output
    minimised or maximised (c, d: beside the reviews' auxiliary loss)."""
    least = min(_limit_gap(case, s, sign, optimizer) for s in itertools.combinations(range(MEMBERS), TOP))
    assert least > 0, (case, sign, optimizer, least)
    for n in WIDTHS:
        for seed in range(SEEDS):
            selected, gap = _one_step(case, n, seed, sign, optimizer)
            limit = _limit_gap(case, tuple(selected.tolist()), sign, optimizer)
            assert abs(gap - limit) < least / 2, (case, n, seed, gap, limit)


@pytest.mark.parametrize("case", "abcd")
def test_held_reading_states_boundary_avoidance_once(case):
    """`validate.held_reading` merges the held evaluation's statements with the derivation's: boundary avoidance of a
    re-selecting route appears once."""
    d = derive_for(_counterexample(case), ADAM)
    names = [s.name for s in held_reading(d).stated]
    assert names.count("boundary avoidance") == 1
