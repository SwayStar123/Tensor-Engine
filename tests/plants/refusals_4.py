"""Planted faults of the engine's refusals: the optimizer calculus's constructors and readings, the coefficient
certificates, the softmax, keymask, position-reduce, hyper-residual, linear and depth-stack primitives, the fixed point,
the activations, liveness, precision ranges, cross-architecture models and the limit references."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from tensor_engine import ADAM, SGD, Graph, Mono, Sphere, derive, derive_for, fixpoint, parameterize
from tensor_engine import calculus
from tensor_engine import liveness as live
from tensor_engine.activations import ACTIVATIONS, Float32Contraction, _parameter, at_zero, member
from tensor_engine.along import Along, summand_cosines
from tensor_engine.calculus import (Assignment, Chain, Elementwise, Grafted, H, Identity, Kronecker, Manifold,
                                    MemoryClocks, Orthogonal, Rotated, SpectralBall, _composed_memory_class,
                                    _outer_products, _rank_cap, _rank_terms, checked_memory_class, falling_step_cap,
                                    full_rank_reading, gap_order, group_transform, transform_named)
from tensor_engine.capture import Law
from tensor_engine.stock_reading import _adam, _asgd, _rmsprop, _sgd, read_optimizer
from tensor_engine.claims import CLAIMS, coefficient_certificates as cc
from tensor_engine.claims.coefficient_certificates import Q, lit, theta
from tensor_engine.errors import DerivationError, FirstStepRefused, FrontendError, UnsupportedMeasurementError
from tensor_engine.exponents import ONE, mono_max, mono_min
from tensor_engine.fixpoint import Diverges, Jumps, Unsolved, _by_cells, _eliminated, _least, _Parametric, bounded
from tensor_engine.formats import E4M3, MXFP8_E4M3
from tensor_engine.frontend import trace
from tensor_engine import lag_enclosure
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import UNRECORDED, ParamGeometry, Share, param_geometry
from tensor_engine.precision.quantity import Open, Quantity
from tensor_engine.precision.range import Kind, Regime, Stored, block_fractions, loss_scale
from tensor_engine.primitives import of
from tensor_engine.primitives.base import MASKED, ZERO, KeyRestriction
from tensor_engine.primitives.depth_stack import depth_stack
from tensor_engine.primitives.hyper_residual import HyperResidual, conformance_graph
from tensor_engine.primitives.keymask import Keymask, Visibility, _within, keymask, members, visible
from tensor_engine.primitives.linear import Linear, _row_gradient, spatial
from tensor_engine.primitives import position_reduce
from tensor_engine.primitives.position_reduce import fixed_reduction_dims, reduction_shape
from tensor_engine.primitives.softmax import (ScoreClasses, classified, first_step_visibility, pairs_of,
                                              row_law, row_visibility, softmax, softmax_pairs, visible_rows)
from tensor_engine.sde import Undetermined
from tensor_engine.step_constants import Coupling, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp.program import LimitModel, LimitRefusal
from tensor_engine.tp.reference import OutOfReach, Reference, limit_reference
from tensor_engine.tp.series import Series
from tensor_engine.tp.tape import Node
from tensor_engine.update_norms import Clipped
from tensor_engine.validate import _ratios_of
from tests.plants import Plant, guards
from tests.step_constants_cases import _law
from tests.test_attnres_residual_reading import SEQ as STACK_SEQ, VOCAB as STACK_VOCAB, Net as StackedNet
from tests.test_frontend_gather import EXAMPLES, NODES, LikeNodes
from tests.test_frontend_reach import _check_at
from tests.test_generality_audit_primitives_a import _routed_lookup
from tests.test_liveness import FUSED, built, fused_attention_graph, generic_model
from tests.tp_primitive_cases import pairwise_scores
from tools.coefficient_certificates import SHIPPED as COEFFICIENT_DERIVATIONS, certify

NOT_CHECKS = {
    f"tensor_engine.calculus:Transform.{name}": "unplantable: the base default refuses unconditionally (every "
                                                 "transform with the rule overrides it), so no clean case returns"
    for name in ("execute", "limit_rule", "first_step", "momentum_filter")} | {
    f"tensor_engine.primitives.position_reduce:PositionReduce.{name}": "unplantable: the primitive refuses "
                                                                        "unconditionally, so no clean case returns"
    for name in ("predict", "limit_fluctuation")}


# ----- calculus -------------------------------------------------------------------------------------------------------
W = Mono.of(width=1)
BETAS = (0.9, 0.99)
RMSPROP = {"alpha": 0.99, "centered": False, "momentum": 0.0, "weight_decay": 0.0}   # a torch.optim.RMSprop group
SGD_GROUP = {"momentum": 0.9, "dampening": 0.0, "nesterov": False, "weight_decay": 0.0}
ADAM_GROUP = {"amsgrad": False, "decoupled_weight_decay": False, "weight_decay": 0.0}


def _read(faults: str | None = None):
    """`read_optimizer` on two linear maps the trace derives as one engine parameter (a stack's), one group each,
    refused by ``faults``."""
    model = nn.ModuleList([nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)])
    params = {"w": SimpleNamespace(trainable=faults != "frozen")}
    if faults == "unmapped":
        params["v"] = SimpleNamespace(trainable=True)
    traced = SimpleNamespace(engine_name=lambda name: "w", graph=SimpleNamespace(params=params))
    first, second = model.parameters()
    groups = [{"params": [first]}, {"params": [second]}]
    kind = {"class": torch.optim.NAdam, "subclass": type("Sub", (torch.optim.SGD,), {})}.get(faults, torch.optim.SGD)
    if faults == "groups":
        groups[1]["lr"] = 0.2
    if faults == "untrained":
        groups.pop()
    if faults == "foreign":
        groups.append({"params": [nn.Parameter(torch.zeros(1))]})
    extra = {"maximize": {"maximize": True}, "setting": {"momentum": 0.9, "dampening": 0.5}}.get(faults, {})
    return read_optimizer(kind(groups, lr=0.1, **extra), traced, model)


@cache
def hidden():
    """W_h1 of an MLP derived under SGD: its param, geometry and result."""
    graph = mlp(2)
    r = derive_for(graph, SGD).params["W_h1"]
    return graph.params["W_h1"], param_geometry(graph)["W_h1"], r


def _geometry(**fields) -> ParamGeometry:
    return replace(ParamGeometry(W, W, base_fan_in=64, base_fan_out=64, base_uses=8), **fields)


def _assigned(applies, optimizer=SGD, manifold=None, settings=False):
    param, geometry, _ = hidden()
    assignment = Assignment([(lambda p, g: applies, optimizer, manifold)], "planted")
    return (assignment.with_settings_for(param, geometry, rank="one") if settings
            else assignment._update(param, geometry))


COUPLED_L2 = Chain(Elementwise(), gradient_coupled_l2=True)


def _normalised_clocks(clocks):
    """Declared ``clocks`` on a normalising manifold's step (fixed memory)."""
    param, geometry, _ = hidden()
    return Assignment([(lambda p, g: True, Chain(Elementwise(), memory_clocks=clocks), Manifold())],
                      "planted").memory_clocks_for(param, geometry)


@cache
def _user_transforms() -> tuple[type, type]:
    """A user's transform whose rule needs a shared-mean input law, and a user's Shampoo without damping (its step
    falls with the gradient); defined outside the engine's registry (`calculus._TRANSFORMS`), which every later
    `executed_transforms` would otherwise read."""
    with mock.patch.object(calculus, "_TRANSFORMS", []):
        class MeanLaw(Identity):
            input_law = Law.MEAN

        class UndampedShampoo(Kronecker):
            def eps(self, g, fi, fo):
                return None
    return MeanLaw, UndampedShampoo


def _assumptions(optimizer):
    param, geometry, _ = hidden()
    return optimizer.assumptions_for(param, geometry)


def _step_reading(optimizer):
    param, geometry, _ = hidden()
    return optimizer.step_reading(param, geometry)


def _graft_step(direction_zero: bool):
    """Two Lion steps grafted onto heavy-ball norms, the second zeroing Lion's argument if ``direction_zero``."""
    graft, state = Grafted(Identity(), Elementwise(damped=False)), {}
    graft.execute(torch.ones(2, 2), state, 1, (0.5, 0.9), 0.0)
    m = state["direction"]["m"]
    return graft.execute(-m if direction_zero else m.clone(), state, 2, (0.5, 0.9), 0.0)


def _blocked_shampoo(executable: bool):
    transform = Kronecker() if executable else Kronecker(block=(W, W))
    return transform.execute(torch.ones(2, 2), {}, 1, BETAS, 1e-8)


def _first_step(transform, matrix=True):
    return transform.first_step(replace(_law(), matrix=matrix), BETAS)


# fans along two axes and a distinct-input cap below their min on the joint ray only
SKEWED = ParamGeometry(W, Mono.of(heads=1), base_fan_in=64, base_fan_out=64,
                       input_sets=((Mono.of(width=Fraction(1, 3), heads=Fraction(1, 3)), 64),))

HALF = Fraction(1, 2)


def _pieces(nodes: int):
    """Muon's trend pieces at momentum 0.99, R = 16, within a budget of ``nodes`` step ranges."""
    with mock.patch.object(lag_enclosure, "_NODES", nodes):
        return lag_enclosure._pieces(Orthogonal(momentum=0.99).lag_lift, (1 / 16, 1 / 16))


CALCULUS = {
    "tensor_engine.calculus:Assignment._update": (
        Plant(lambda: _assigned(True, manifold=Manifold(step="tangent")), lambda: _assigned(True),
              raises=DerivationError),
        Plant(lambda: _assigned(False), lambda: _assigned(True), raises=DerivationError),
        Plant(lambda: _assigned(True, COUPLED_L2, Manifold()), lambda: _assigned(True, COUPLED_L2, SpectralBall()),
              raises=DerivationError)),
    "tensor_engine.calculus:Assignment.with_settings_for": Plant(
        lambda: _assigned(False, settings=True), lambda: _assigned(True, settings=True), raises=DerivationError),
    "tensor_engine.calculus:Chain.__init__": Plant(
        lambda: Chain(Identity(), coupled_decay=0.1),
        lambda: Chain(Identity(), gradient_coupled_l2=True, coupled_decay=0.1), raises=ValueError),
    "tensor_engine.calculus:Chain.step_entry": Plant(
        lambda: Chain(Clipped(Identity())).lr(replace(hidden()[2], grad_peak=W), ONE),
        lambda: Chain(Clipped(Identity())).lr(hidden()[2], ONE), raises=DerivationError),
    "tensor_engine.calculus:Elementwise.__post_init__": tuple(
        Plant(lambda f=f: Elementwise(**f), lambda: Elementwise(memory_class="fixed", moment="factored", power=2),
              raises=ValueError)
        for f in ({"moment": "planted"}, {"power": 3}, {"damped": False, "power": 2}, {"amsgrad": True, "power": 2})),
    "tensor_engine.calculus:Identity.__post_init__": Plant(lambda: Identity(form="planted"),
                                                          lambda: Identity(form=None), raises=ValueError),
    "tensor_engine.stock_reading:_sgd": Plant(lambda: _sgd({**SGD_GROUP, "dampening": 0.5}), lambda: _sgd(SGD_GROUP),
                                              raises=ValueError),
    "tensor_engine.stock_reading:_adam": Plant(lambda: _adam({"amsgrad": False, "weight_decay": 0.0}),
                                               lambda: _adam(ADAM_GROUP), raises=ValueError),
    "tensor_engine.stock_reading:_asgd": Plant(lambda: _asgd({"lambd": 1e-4, "weight_decay": 0.0}),
                                               lambda: _asgd({"lambd": 0.0, "weight_decay": 0.0}), raises=ValueError),
    "tensor_engine.stock_reading:read_optimizer": tuple(
        Plant(lambda f=f: _read(f), _read, raises=ValueError)
        for f in ("class", "subclass", "maximize", "setting", "foreign", "untrained", "groups", "frozen",
                  "unmapped")),
    "tensor_engine.stock_reading:_rmsprop": tuple(
        Plant(lambda f=f: _rmsprop({**RMSPROP, **f}), lambda: _rmsprop(RMSPROP), raises=ValueError)
        for f in ({"centered": True}, {"momentum": 0.9})),
    "tensor_engine.calculus:Elementwise._resolved": Plant(lambda: Elementwise(moment="block").transposed(),
                                                          lambda: Elementwise().transposed(), raises=ValueError),
    "tensor_engine.calculus:Elementwise.limit_rule": Plant(lambda: Elementwise(damped=False).limit_rule(),
                                                           lambda: Elementwise().limit_rule(), raises=LimitRefusal),
    "tensor_engine.calculus:Elementwise.moments": Plant(
        lambda: Elementwise(damped=False).moments(torch.ones(2, 2), {}, BETAS, 1e-8),
        lambda: Elementwise().moments(torch.ones(2, 2), {}, BETAS, 1e-8), raises=ValueError),
    "tensor_engine.calculus:Grafted.execute": Plant(lambda: _graft_step(True), lambda: _graft_step(False),
                                                    raises=ValueError),
    "tensor_engine.calculus:Grafted.input_law": Plant(
        lambda: Grafted(Orthogonal(branch="linear"), _user_transforms()[0]()).input_law,
        lambda: Grafted(Orthogonal(branch="linear"), Identity()).input_law, raises=DerivationError),
    "tensor_engine.calculus:Kronecker.first_step": Plant(lambda: _first_step(Kronecker(block=(W, W))),
                                                         lambda: _first_step(Kronecker()), raises=FirstStepRefused),
    "tensor_engine.calculus:Manifold.__post_init__": Plant(lambda: Manifold(per="planted"),
                                                           lambda: Manifold(per="row"), raises=ValueError),
    "tensor_engine.primitives.base:KeyRestriction.__post_init__": Plant(
        lambda: KeyRestriction(None, MASKED), lambda: KeyRestriction(None, MASKED, "an underived restriction"),
        raises=ValueError),
    "tensor_engine.calculus:Manifold.step_entry": Plant(
        lambda: Manifold().step_entry(replace(hidden()[2], sigma=None), ONE, lambda: ONE),
        lambda: Manifold().step_entry(hidden()[2], ONE, lambda: ONE), raises=DerivationError),
    "tensor_engine.calculus:Optimizer.assumptions_for": Plant(
        lambda: _assumptions(Chain(_user_transforms()[1](HALF, HALF))), lambda: _assumptions(Chain(Kronecker(HALF, HALF))),
        raises=DerivationError),
    "tensor_engine.calculus:Optimizer.step_reading": Plant(
        lambda: _step_reading(Sphere(ADAM)), lambda: _step_reading(ADAM), fired=lambda r: r is None),
    "tensor_engine.calculus:Orthogonal.__post_init__": tuple(
        Plant(lambda f=f: Orthogonal(**f), lambda: Orthogonal(branch="linear", memory_class="slow"), raises=ValueError)
        for f in ({"memory_class": "slow", "momentum": 0.5}, {"form": "planted"}, {"orthogonaliser": "planted"},
                  {"branch": "planted"}, {"branch": "linear", "orthogonaliser": "exact_polar"},
                  {"branch": "linear", "rank": "one"})),
    "tensor_engine.calculus:Orthogonal.first_step": Plant(lambda: _first_step(Orthogonal(), matrix=False),
                                                          lambda: _first_step(Orthogonal()), raises=FirstStepRefused),
    "tensor_engine.calculus:Rotated.__post_init__": tuple(
        Plant(lambda f=f: Rotated(**f), lambda: Rotated(rank="one", spread=Fraction(1, 2)), raises=raises)
        for f, raises in (({"decay": Fraction(1), "spread": Fraction(1, 2)}, ValueError),
                          ({"spread": Fraction(2)}, ValueError),
                          ({"spread": Fraction(1, 2)}, DerivationError),
                          ({"right": False}, DerivationError))),
    "tensor_engine.calculus:Rotated.first_step": Plant(lambda: _first_step(Rotated(right=False, rank="one")),
                                                       lambda: _first_step(Rotated()), raises=FirstStepRefused),
    "tensor_engine.calculus:Rotated.resolved": Plant(lambda: Rotated(right=False, rank="auto").resolved(_geometry()),
                                                     lambda: Rotated(rank="auto").resolved(_geometry()),
                                                     raises=DerivationError),
    "tensor_engine.calculus:Transform._executed": Plant(lambda: _blocked_shampoo(False), lambda: _blocked_shampoo(True),
                                                        raises=UnsupportedMeasurementError),
    "tensor_engine.calculus:Assignment.memory_clocks_for": Plant(
        lambda: _normalised_clocks(MemoryClocks(H, H)), lambda: _normalised_clocks(MemoryClocks(ONE, ONE)),
        raises=ValueError),
    "tensor_engine.calculus:checked_memory_class": guards(
        checked_memory_class, ("planted", "fixed"), (("planted", "planted"), ("planted", "hybrid", False))),
    "tensor_engine.calculus:_composed_memory_class": guards(
        _composed_memory_class, ("planted", Identity(), Kronecker()),
        (("planted",), ("planted", Identity(), Kronecker(memory_class="fixed")))),
    "tensor_engine.calculus:_outer_products": guards(
        _outer_products, (_geometry(routed=(Share(ONE, Fraction(1, 2)),)),),
        ((_geometry(routed=(Share(ONE, Fraction(1, 2)), Share(ONE, Fraction(1, 4)))),),
         (_geometry(routed=(UNRECORDED,)),)), raises=DerivationError),
    "tensor_engine.calculus:_rank_cap": Plant(lambda: _rank_cap("auto"), lambda: _rank_cap("one"), raises=ValueError),
    "tensor_engine.calculus:_rank_terms": Plant(lambda: _rank_terms(_geometry(base_uses=None)),
                                                lambda: _rank_terms(_geometry()), raises=DerivationError),
    "tensor_engine.calculus:Kronecker.matched_memory": (
        Plant(lambda: Kronecker(Fraction(1, 2), Fraction(1, 2)).matched_memory(),       # a root reused for 10 steps
              lambda: Kronecker(Fraction(1, 2), Fraction(1, 2), every=1).matched_memory()),),
    "tensor_engine.calculus:falling_step_cap": Plant(lambda: falling_step_cap(0, 2, 0.5),
                                                     lambda: falling_step_cap(-1, 2, 0.5), raises=ValueError),
    "tensor_engine.calculus:full_rank_reading": guards(
        full_rank_reading, (_geometry(input_sets=((Mono.of(width=2), 4096),)),),
        ((_geometry(input_sets=((ONE, 8),)),), (SKEWED,)), raises=DerivationError),
    "tensor_engine.calculus:gap_order": Plant(lambda: gap_order(Mono.of(batch=-1, tokens=1)),
                                              lambda: gap_order(Mono.of(batch=1, tokens=-1)), raises=ValueError),
    "tensor_engine.calculus:group_transform": guards(
        group_transform, ({"direction": "sgd"},), (({"transform": Identity(), "direction": "adam"},), ({},))),
    "tensor_engine.lag_enclosure:_lags": guards(lag_enclosure._lags.__wrapped__, (Filter.ema(0.95),),
                                                [(Filter((0.0, 1.0)),), (Filter.ema(1 - 1e-9),)], DerivationError),
    "tensor_engine.lag_enclosure:_pieces": guards(_pieces, (1 << 12,), [(1,)], DerivationError),
    "tensor_engine.lag_enclosure:_mean": guards(
        lambda y: lag_enclosure._mean(lag_enclosure._means(Orthogonal().lag_lift), (y, y)),
        (0.5,), [(4.0,)], DerivationError),
    "tensor_engine.calculus:transform_named": Plant(lambda: transform_named("planted"), lambda: transform_named("sgd"),
                                                    raises=ValueError),
}


# ----- coefficient certificates ---------------------------------------------------------------------------------------
@cache
def _certified():
    """MlpSiluSgd's certificate (description, derivation, targets, certificate) and its readout's coefficient call."""
    with mock.patch.object(cc, "_readout_coefficient", wraps=cc._readout_coefficient) as spy:
        certified = certify(COEFFICIENT_DERIVATIONS["MlpSiluSgd"])
    return certified, spy.call_args.args


def _readout(claims: dict):
    """silu's readout coefficient with the claim registry's entries ``claims`` replaced (None: removed)."""
    with mock.patch.dict(CLAIMS, {name: c for name, c in claims.items() if c is not None}):
        for name in [name for name, c in claims.items() if c is None]:
            del CLAIMS[name]
        return cc._readout_coefficient(*_certified()[1])


def _rendered(target_change=None, box_change=None):
    """MlpSiluSgd's Lean file, an assumption ``target_change`` added to its certified targets, its certificate's box of
    ``box_change`` emptied."""
    (description, _, tgts, cert), _ = _certified()
    if target_change is not None:
        tgts = [replace(t, assumptions=(*t.assumptions, target_change)) if t.certified else t for t in tgts]
    if box_change is not None:
        cert = replace(cert, box={**cert.box, box_change: cert.box[box_change][::-1]})
    return cc.render_lean_file("MlpSiluSgd", description, tgts, cert)


def _certify(name, eta_range):
    spec = COEFFICIENT_DERIVATIONS[name]
    return cc.certify_derivation(spec.run, spec.optimizer, spec.gauge, eta_range)


def _wide_box():
    """A constant whose box is not a point."""
    return next(n for n, (lo, hi) in _certified()[0][3].box.items() if lo < hi)


NARROW, WIDE = (Fraction(1, 10 ** 4), Fraction(1, 4)), (Fraction(1, 10 ** 4), Fraction(10))
FALLING, HALF_UP = Mono.of(depth=-2), Mono.of(depth=Fraction(-3, 2))     # a quantity and its exponent, depth^1/2 apart

COEFFICIENTS = {
    "tensor_engine.claims.coefficient_certificates:_at_depth_floor": guards(
        cc._at_depth_floor, (Q(lit(1), FALLING), HALF_UP, 4),
        ((Q(lit(1), HALF_UP), FALLING), (Q(lit(1), FALLING), HALF_UP, 2)), (AssertionError, ValueError)),
    "tensor_engine.claims.coefficient_certificates:_lean_expr": Plant(
        lambda: cc._lean_expr(("planted",), {}), lambda: cc._lean_expr(lit(1), {}), raises=ValueError),
    "tensor_engine.claims.coefficient_certificates:_readout_coefficient": (
        Plant(lambda: _readout({"smooth_readout_bracket_silu": None}), lambda: _readout({}), raises=ValueError),
        Plant(lambda: _readout({"smooth_readout_bracket_silu": CLAIMS["smooth_readout_bracket_gelu"]}),
              lambda: _readout({}), raises=ValueError)),
    "tensor_engine.claims.coefficient_certificates:annotate": Plant(
        lambda: cc.annotate(("pow", theta("a"), 2), {}), lambda: cc.annotate(theta("a"), {}), raises=ValueError),
    "tensor_engine.claims.coefficient_certificates:certify_derivation": tuple(
        Plant(lambda r=r: _certify("MlpGeluAdam", r), lambda: _certify("MlpGeluAdam", NARROW), raises=ValueError)
        for r in ((Fraction(1, 10 ** 9), Fraction(1)), WIDE)),
    "tensor_engine.claims.coefficient_certificates:claim_enclosure": guards(
        cc.claim_enclosure, (("sqrt", ("inv", theta("a"))), {"a": (Fraction(1), Fraction(4))}),
        ((("pi",), {}), (("inv", theta("a")), {"a": (Fraction(-1), Fraction(1))}),
         (("sqrt", theta("a")), {"a": (Fraction(-2), Fraction(-1))}))),
    "tensor_engine.claims.coefficient_certificates:interval": Plant(
        lambda: cc.interval(("planted", lit(1)), {}), lambda: cc.interval(("neg", lit(1)), {}), raises=ValueError),
    "tensor_engine.claims.coefficient_certificates:render_lean": guards(
        cc.render_lean, (("neg", theta("a")), {"a": "a"}), ((theta("a"), {}), (("planted", lit(1)), {}))),
    "tensor_engine.claims.coefficient_certificates:render_lean_file": (
        Plant(lambda: _rendered(box_change=_wide_box()), _rendered, raises=ValueError),
        Plant(lambda: _rendered(target_change="planted"), _rendered, raises=ValueError)),
}


# ----- softmax and keymask --------------------------------------------------------------------------------------------
def _attention(mode: str | None = None, **keymask_args):
    """A fresh graph's (graph, scores, softmax weights): the scores restricted by a keymask of ``mode`` if given."""
    g = Graph()
    scores = pairwise_scores(g, g.dim("feature"))
    if mode is not None:
        scores = g.keymask(scores, "masked", mode, **({"selector": scores} if mode == "topk" else {}), **keymask_args)
    return g, scores, g.softmax(scores, "p", mask="causal" if mode is None else "none")


def _softmax_of(mask: str):
    g = Graph()
    return g.softmax(pairwise_scores(g, g.dim("feature")), "p", mask=mask)


@cache
def _masked(mode: str = "window"):
    return _attention(mode, count=2)


def _keymasked(**args):
    g = Graph()
    return g.keymask(pairwise_scores(g, g.dim("feature")), "masked", **args)


def _lost_keys(through: str):
    g, scores, _ = _masked()
    return softmax_pairs(g, g.act(scores, through, "a"), "none", None, None)


def _causal_key_count(explicit: bool):
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d")
    q, k = (g.input(name, d) for name in ("q", "k"))
    scores = g.contract(q, k, d, "scores", keys=Mono.of(width=1))
    return softmax_pairs(g, scores, "causal", ONE if explicit else None, None)


def _mix_query_count(mask: bool, explicit: bool):
    from tests.test_soundness import keyed_mix_with_unresolved_queries

    g, mixed = keyed_mix_with_unresolved_queries()
    queries = g.counts.seq if explicit else None
    if mask:
        return g.keymask(mixed, "masked", "window", count=2, queries=queries)
    return pairs_of(g, mixed, None, queries, MASKED)


def _stray():
    """A tensor of another graph over a dim no scores have."""
    g = Graph()
    return g.input("stray", g.dim("other"))


@cache
def _limit_softmax():
    """A limit model of a softmax over every key of the scores, and the softmax's weights (`test_tp_primitives`)."""
    g, _, probabilities = _attention()
    probabilities.producer.attrs["mask"] = "none"
    g.loss(probabilities)
    d = derive_for(g, SGD)
    return LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 4, "channel": 2}, virtual=2, sample=8), probabilities


def _softmax_limit(hide_row: bool):
    model, probabilities = _limit_softmax()
    values = torch.randn(2, 3, 4, 4, dtype=torch.float64)
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, 1] = hide_row
    op = probabilities.producer
    feature = op.inputs[0].dims[0]
    return of(op).limit(op, model, [Node(Series.of(values), ("B", "P", "K", feature), values.shape, "x", mask)], 0, "p")


def _score_classes(scales=(1, 1, 1, 1), constant=(False,) * 4, keys=np.eye(4)) -> ScoreClasses:
    return ScoreClasses(np.array(scales, dtype=float), np.array(constant), np.array(keys, dtype=float))


def _shared(off, constant=(True, False, False, False)):
    """Key 0 zero, keys 1-3 with pairwise correlations ``off`` (a 3 x 3 matrix)."""
    return _score_classes(constant=constant, keys=np.block([[np.zeros((1, 4))], [np.zeros((3, 1)), np.array(off)]]))


EQUI = np.full((3, 3), 0.5) + 0.5 * np.eye(3)
CAUSAL4 = np.tril(np.ones((4, 4), dtype=bool))
BLOCKS = Visibility("blocks", block=2)          # query 0 sees no key


def _classified(classes, sink=None):
    return classified(_masked()[2].producer, classes, 1.0, CAUSAL4, sink)


def _first_step_visibility(mask, queries=4):
    return first_step_visibility(_masked()[2].producer, mask, queries, 4, 4)


class _KeymaskedLinear(nn.Module):
    """A window keymask over q k^T, or (``on_features``) over a projection whose last axis is features."""

    def __init__(self, width, length, on_features=False, count=2):
        super().__init__()
        self.length, self.on_features, self.count = length, on_features, count
        self.q, self.k = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        if self.on_features:
            return keymask(self.q(x), "window", count=2)
        return torch.softmax(keymask(self.q(x) @ self.k(x).transpose(-1, -2), "window", count=self.count),
                             dim=-1) @ self.k(x)


def _traced_keymask(on_features: bool, count=2):
    return trace(lambda **config: _KeymaskedLinear(**config, on_features=on_features, count=count),
                 lambda m: (torch.randn(2, m.length, m.q.in_features),), widths=None,
                 axes={"width": (8, 16), "length": (4, 8)}, layouts={"x": "BTF"})


ROWS = np.ones((2, 3), dtype=bool)

ATTENTION = {
    "tensor_engine.primitives.softmax:RowLaw.expect": Plant(
        lambda: row_law(ROWS, 1.0, 2).expect((("t", "abc"),), [], ""),
        lambda: row_law(ROWS, 1.0, 2).expect((("t", "ab"),), [], ""), raises=ValueError),
    "tensor_engine.primitives.softmax:Softmax.limit": Plant(lambda: _softmax_limit(True), lambda: _softmax_limit(False),
                                                            raises=LimitRefusal),
    "tensor_engine.primitives.softmax:Softmax.softmax": Plant(
        lambda: _softmax_of("planted"), lambda: _softmax_of("causal"), raises=ValueError),
    "tensor_engine.primitives.softmax:classified": tuple(
        Plant(lambda c=c: _classified(c), lambda: _classified(_score_classes()), raises=raises)
        for c, raises in ((_score_classes(scales=(1, 1, 1)), ValueError),
                          (_score_classes(keys=[[1, 0.3, 0, 0], [0.3, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                           FirstStepRefused))) + (
        Plant(lambda: _classified(_shared(EQUI), 0.0), lambda: _classified(_shared(EQUI)), raises=FirstStepRefused),),
    "tensor_engine.primitives.softmax:_require_equicorrelated": tuple(
        Plant(lambda c=c: _classified(c), lambda: _classified(_shared(EQUI)), raises=FirstStepRefused)
        for c in (_shared([[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]]), _shared([[1, -0.3, -0.3], [-0.3, 1, -0.3],
                                                                         [-0.3, -0.3, 1]]))),
    "tensor_engine.primitives.softmax:first_step_visibility": guards(
        _first_step_visibility, (Visibility("causal"),),
        ((Visibility.join((Visibility("causal"),)),), (Visibility("causal"), 3), (BLOCKS,)), FirstStepRefused),
    "tensor_engine.primitives.softmax:pairs_of": (
        Plant(lambda: pairs_of(_masked()[0], _masked()[1], None, None, ZERO),
              lambda: pairs_of(_masked()[0], _masked()[1], None, None, MASKED), raises=DerivationError),
        Plant(lambda: _mix_query_count(False, False), lambda: _mix_query_count(False, True), raises=DerivationError),
    ),
    "tensor_engine.primitives.softmax:row_law": guards(
        row_law, (ROWS, 1.0, 2, np.zeros(3)), ((np.ones(3), 1.0, 2), (ROWS, -1.0, 2), (ROWS, 1.0, 2, np.zeros(2)))),
    "tensor_engine.primitives.softmax:row_visibility": Plant(
        lambda: row_visibility(_masked()[2].producer, SimpleNamespace(notes={})),
        lambda: row_visibility(_attention()[2].producer, SimpleNamespace(notes={})), raises=ValueError),
    "tensor_engine.primitives.softmax:softmax": Plant(lambda: softmax(torch.zeros(1, 2, 2), "planted"),
                                                      lambda: softmax(torch.zeros(1, 2, 2), "none"), raises=ValueError),
    "tensor_engine.primitives.softmax:softmax_pairs": (
        Plant(lambda: softmax_pairs(_masked()[0], _masked()[1], "causal", None, None),
              lambda: softmax_pairs(_masked()[0], _masked()[1], "none", None, None), raises=ValueError),
        Plant(lambda: _causal_key_count(False), lambda: _causal_key_count(True), raises=DerivationError),
        Plant(lambda: _lost_keys("tanh"), lambda: softmax_pairs(_masked()[0], _masked()[1], "none", None, None),
              raises=DerivationError),
    ),
    "tensor_engine.primitives.softmax:visible_rows": Plant(lambda: visible_rows(BLOCKS, 4, 2),
                                                           lambda: visible_rows(BLOCKS.with_sink(0.0), 4, 2),
                                                           raises=DerivationError),
    "tensor_engine.primitives.keymask:Keymask.first_step": Plant(
        lambda: Keymask().first_step(_masked("topk")[1].producer, [], None, None),
        lambda: Keymask().first_step(_masked()[1].producer, [], None, None), raises=FirstStepRefused),
    "tensor_engine.primitives.keymask:Keymask.keymask": tuple(
        Plant(lambda a=a: _keymasked(**a), lambda: _keymasked(mode="window", count=2), raises=raises)
        for a, raises in (({"mode": "planted"}, ValueError),
                          ({"mode": "window", "count": 2, "selector": "planted"}, ValueError),
                          ({"mode": "topk", "count": 1, "selector": _stray()}, ValueError),
                          ({"mode": "window", "count": 2, "block": Graph().dim("planted")}, ValueError),
                          ({"mode": "blocks"}, ValueError), ({"mode": "window"}, ValueError),
                          ({"mode": "window", "count": 2, "keys": mono_max([Mono.of(width=1), Mono.of(seq=1)])},
                           DerivationError))) + (
        Plant(lambda: _mix_query_count(True, False), lambda: _mix_query_count(True, True), raises=DerivationError),
    ),
    "tensor_engine.primitives.keymask:Keymask.trace": (
        Plant(lambda: _traced_keymask(True), lambda: _traced_keymask(False), raises=FrontendError),
        Plant(lambda: _traced_keymask(False, 1.5), lambda: _traced_keymask(False), raises=FrontendError)),
    "tensor_engine.primitives.keymask:members": Plant(lambda: members(torch.ones(1, 4, dtype=torch.bool), 3, 11),
                                                      lambda: members(torch.ones(1, 3, dtype=torch.bool), 3, 11),
                                                      raises=ValueError),
    "tensor_engine.primitives.keymask:Visibility.mask": Plant(lambda: Visibility("planted").mask(4),
                                                              lambda: Visibility("window", count=2).mask(4),
                                                              raises=ValueError),
    "tensor_engine.primitives.keymask:_within": Plant(lambda: _within(Mono.of(width=1), Mono.of(seq=1), "planted"),
                                                      lambda: _within(Mono.of(seq=1), Mono.of(seq=1), "planted"),
                                                      raises=DerivationError),
    "tensor_engine.primitives.keymask:visible": Plant(lambda: visible("planted", 4, 4, 2, None, None, "cpu"),
                                                      lambda: visible("window", 4, 4, 2, None, None, "cpu"),
                                                      raises=ValueError),
}


# ----- position reduce ------------------------------------------------------------------------------------------------
SEQ = Mono.of(seq=1)


def _laid(shape=None, linear: bool = False):
    """(graph, x): a width input (through a linear if ``linear``), its physical layout ``shape(graph, width)``."""
    g = Graph()
    width = g.dim("width", width=1)
    x = g.input("x", width, encoding="dense")
    if linear:
        x = g.linear(x, width, "W")
    if shape is not None:
        x = g.reshape(x, x.dims, "laid")
        x.producer.attrs.update(physical_shape=shape(g, width), source_batch_axis=0)
    return g, x


def _unverified():
    g = Graph()
    x = g.input("x", g.dim("fixed"), encoding="dense")
    return g, g.reshape(x, x.dims, "unknown", order=(0,))


def _reduced(laid=_laid, **args):
    g, x = laid()
    return g.position_reduce(x, "m", **{"axes": (1,), **args})


def _growing(**args):
    return _laid(lambda g, width: ("batch", SEQ, width), **args)


@cache
def _table_runs():
    """`_reduce`'s arguments on a traced segment sum at the traced node count and at two more nodes."""
    traced = trace(lambda width: LikeNodes(width, "index_add"), EXAMPLES["TF"], (8, 16), {"x": "TF"})
    runs = []
    for nodes in (NODES, NODES + 2):
        with mock.patch.object(position_reduce, "_reduce", side_effect=position_reduce._reduce) as spy:
            try:
                _check_at(LikeNodes(8, "index_add"), (torch.randn(nodes, 4),), traced)
            except FrontendError:
                pass
        runs.append(spy.call_args.args)
    return runs


def _table_run(more_nodes: bool):
    return position_reduce._reduce(*_table_runs()[more_nodes])


POSITION_REDUCE = {
    "tensor_engine.primitives.position_reduce:PositionReduce.position_reduce": tuple(
        Plant(lambda f=f: _reduced(**f), _reduced, raises=raises)
        for f, raises in (({"laid": _unverified}, ValueError),
                          ({"input_shape": ("batch", ONE, ONE)}, ValueError),
                          ({"operation": "planted"}, ValueError),
                          ({"laid": lambda: _laid(lambda g, width: ("batch", Mono.of(seq=-1), width))}, ValueError),
                          ({"axes": (2,)}, DerivationError),
                          ({"laid": lambda: _laid(lambda g, width: ("batch", g.dim("pos"), width))}, ValueError),
                          ({"laid": lambda: _growing(linear=True)}, DerivationError))),
    "tensor_engine.primitives.position_reduce:_reduce": Plant(
        lambda: _table_run(True), lambda: _table_run(False), raises=UnsupportedMeasurementError),
    "tensor_engine.primitives.position_reduce:fixed_reduction_dims": tuple(
        Plant(lambda x=x, a=a: fixed_reduction_dims(x, a, "m"), lambda: fixed_reduction_dims(_laid()[1], (1,), "m"),
              raises=raises)
        for x, a, raises in ((_laid()[1], (1, 1), ValueError), (_laid()[1], (5,), ValueError),
                             (_laid()[1], (0,), ValueError), (_growing()[1], (1,), DerivationError))),
    "tensor_engine.primitives.position_reduce:reduction_shape": Plant(lambda: reduction_shape(_unverified()[1], "m"),
                                                                      lambda: reduction_shape(_laid()[1], "m"),
                                                                      raises=ValueError),
}


# ----- fixed point (`tests/test_fixpoint.py`'s systems) ---------------------------------------------------------------
X, Y, WIDTH, DEPTH = Mono.of(x=1), Mono.of(y=1), Mono.of(width=1), Mono.of(depth=1)
WAITING = {"x": mono_max([ONE, mono_min([X + Y, WIDTH])]), "y": mono_max([ONE, X + Y])}    # each waits on the other
RISING = mono_max([X, WIDTH])                                                               # x = max(1, width)
CLIMBING = mono_max([ONE, X + WIDTH])                                                       # diverges
JUMPING = mono_max([ONE, mono_min([X + WIDTH - DEPTH, WIDTH])])                           # width or 1 by the ray
BOTH, ONLY_X = frozenset("xy"), frozenset("x")


def _without_fact(claim: str, facts=()):
    return mock.patch.object(fixpoint, claim, replace(getattr(fixpoint, claim), facts=facts))


def _bekic_eliminated(fact: bool):
    with _without_fact("FIXPOINT_BEKIC", fixpoint.FIXPOINT_BEKIC.facts if fact else ()):
        return _eliminated({"x": RISING}, None, 0)


def _bounded_least(scale):
    with bounded():
        return _least("x", scale, BOTH, [], wait=False)


def _enveloped(corrupt: bool):
    """`_by_cells` on x = max(x, width), its envelope corrupted by width^5 if ``corrupt``."""
    with mock.patch.object(fixpoint, "mono_max", lambda items: mono_max(items) + Mono.of(width=5 * corrupt)):
        return _by_cells("x", RISING, ONLY_X, [])


def _candidate(proved: bool):
    with _without_fact("FIXPOINT_LEAST_CANDIDATE", fixpoint.FIXPOINT_LEAST_CANDIDATE.facts if proved else
                       ("threshold_lower_bound",)):
        return _by_cells("x", RISING, ONLY_X, [])


FIXPOINT = {
    "tensor_engine.fixpoint:_eliminated": (
        Plant(lambda: _eliminated(WAITING, None, 0), lambda: _eliminated({"x": RISING}, None, 0), raises=Unsolved),
        Plant(lambda: _bekic_eliminated(False), lambda: _bekic_eliminated(True), raises=Unsolved)),
    "tensor_engine.fixpoint:_least": tuple(
        Plant(fault, lambda: _least("x", RISING, ONLY_X, []), raises=raises)
        for fault, raises in ((lambda: _least("x", WAITING["x"], BOTH, []), _Parametric),
                              (lambda: _least("x", CLIMBING, ONLY_X, [], after_bound="y: planted"), Unsolved),
                              (lambda: _least("x", CLIMBING, ONLY_X, []), Diverges),
                              (lambda: _least("x", JUMPING, ONLY_X, []), Jumps),
                              (lambda: _bounded_least(mono_max([ONE, X + Y - WIDTH])), Unsolved))),
    "tensor_engine.fixpoint:_by_cells": guards(
        lambda least, cells: _by_cells("x", least, cells, []), (RISING, ONLY_X),
        ((WAITING["x"], BOTH), (CLIMBING, ONLY_X), (JUMPING, ONLY_X)), (_Parametric, Diverges, Jumps)) + (
        Plant(lambda: _enveloped(True), lambda: _enveloped(False), raises=RuntimeError),),
    "tensor_engine.fixpoint:_least_candidate": Plant(lambda: _candidate(False), lambda: _candidate(True),
                                                     raises=Unsolved),
}


# ----- activations ----------------------------------------------------------------------------------------------------
def _uncertified_cap(x):
    """A capped tanh claiming a float32 contraction not made by `Float32Contraction.wrap`."""
    return torch.tanh(x)


_uncertified_cap.float32_contraction = Float32Contraction(0.5)

ACTIVATION_PLANTS = {
    "tensor_engine.activations:Activation.__post_init__": tuple(
        Plant(lambda f=f: replace(ACTIVATIONS["tanh"], **f), lambda: replace(ACTIVATIONS["tanh"], lipschitz=2.0),
              raises=raises)
        for f, raises in (({"scale": "planted"}, ValueError), ({"lipschitz": None}, ValueError),
                          ({"positive_floor": "always"}, ValueError), ({"program": None}, ValueError),
                          ({"torch": _uncertified_cap}, TypeError))),
    "tensor_engine.activations:Float32Contraction.__post_init__": tuple(
        Plant(lambda g=g: Float32Contraction(g), lambda: Float32Contraction(0.5), raises=ValueError)
        for g in (2.0, 1e-20)),
    "tensor_engine.activations:_parameter": Plant(lambda: _parameter("relu", {"planted": 1}),
                                                  lambda: _parameter("leaky_relu", {"negative_slope": 0.1}),
                                                  raises=ValueError),
    "tensor_engine.activations:at_zero": Plant(lambda: at_zero.__wrapped__("planted"),
                                               lambda: at_zero.__wrapped__("relu"), raises=DerivationError),
    "tensor_engine.activations:member": Plant(lambda: member("leaky_relu", {"negative_slope": 2.0}),
                                              lambda: member("leaky_relu", {"negative_slope": 0.1}),
                                              raises=DerivationError),
}


# ----- hyper-residual and linear --------------------------------------------------------------------------------------
class _Recorded(Exception):
    """Ends an engine run once a primitive's call is recorded."""


def _first_call(primitive, name: str, run, rule_hook: str | None = None):
    """The arguments of the first call of ``primitive.name`` in ``run()`` (the run then stops); with ``rule_hook``, also
    its returned rule's ``rule_hook`` function and the first argument the engine passes it."""
    real, found = getattr(primitive, name), []

    def record(*args):
        if rule_hook is None:
            found.append(args)
            raise _Recorded
        rule = real(*args)

        def hooked(arg):
            found.append((args, getattr(rule, rule_hook), arg))
            raise _Recorded
        return replace(rule, **{rule_hook: hooked})
    with mock.patch.object(primitive, name, autospec=True, side_effect=record):
        try:
            run()
        except _Recorded:
            pass
    return found[0]


@cache
def _hyper_step():
    """`conformance_graph`'s hyper_residual with four equal-extent inputs: the engine's run refuses at its Sinkhorn
    before reaching it."""
    from tensor_engine.step_constants import Stat, StepContext
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    sizes = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
    ctx = SimpleNamespace(size=lambda dim: sizes[dim.name], numel=lambda dims: int(np.prod([sizes[d.name] for d in dims])),
                          factor=lambda op: 1.0)
    xs = [Stat(1.0, rho=1.0, along=Along(1.0)) for _ in op.inputs]
    return HyperResidual(), op, xs, None, StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())


def _hyper_first_step(underived: bool):
    primitive, op, xs, y, sc = _hyper_step()
    return primitive.first_step(op, [replace(xs[0], along=None) if underived else xs[0], *xs[1:]], y, sc)


def _not_identity(attrs):
    """The actual fixed leaf, including a selection or buffer in place of a literal."""
    from tensor_engine.defn import fold, structure
    g = Graph()
    attrs = dict(attrs)
    n = g.dim("n", base_size=attrs.pop("extent", 2))
    op = g.offset(g.input("D", (n, n), encoding="dense"), "M", table="eye").producer
    op.attrs.update(attrs)
    out = of(op).defn(op).out
    fixed, x = structure.added_input(out)
    return fold._not_identity(fixed, x, out, n)


def _hyper(fault: str | None = None, *, same_extent=False):
    """A copy-constant stream of n copies of d features mixed by a Sinkhorn projection (`tests.test_copies`), with one
    operand of the builder call made wrong by ``fault``."""
    g = Graph()
    d = g.dim("d", base_size=2) if same_extent else g.dim("d", width=1)
    n = g.dim("n", base_size=2, width=fault == "growing streams")
    copies = g.expand(g.input("x", (d,), encoding="dense"), (n, d), "copies", new=(0,))
    stream = g.stream(g.input("raw", (n, d), encoding="dense") if fault == "not copies" else copies, "stream",
                      depth=Mono.of(depth=1))
    logits, write = g.input("logits", (n, n), encoding="dense"), g.input("write", (n,), encoding="dense")
    operands = {"stream": stream, "mixing": g.sinkhorn(logits, n, n, "mixing", eps=0), "write": write,
                "branch": g.input("branch", (d,), encoding="dense")}
    operands |= {"no stream dim": {"stream": g.input("flat", (), encoding="dense")}, "mixing dims": {"mixing": write},
                 "write dims": {"write": logits}, "branch dims": {"branch": copies},
                 "unbounded mixing": {"mixing": logits},
                 "scalar offset": {"mixing": g.offset(logits, "shifted", value=1.0)},
                 "identity table": {"mixing": g.offset(logits, "skip", table="eye", table_value=[[1., 0.], [0., 1.]])},
                 "ones table": {"mixing": g.offset(logits, "ones", table="ones", table_value=[[1., 1.], [1., 1.]])}
                 }.get(fault, {})
    return g.hyper_residual(*operands.values(), "res")


def _live_transport(fault=None, expected=None):
    """Edit a receipt, the program or its producer after binding, without changing the matrix's source token."""
    from tensor_engine import core
    from tensor_engine.defn import fold, memo
    gap = fault in ("eps", "null eps", "infinite eps", "iters", "short matrix", "short logits", "vector logits")
    op = _hyper(None if gap else "identity table", same_extent=True).producer
    state, matrix, _, _ = op.inputs
    port = op.attrs["mixing_port"]
    d = SimpleNamespace(forward={"logits": -op.attrs["depth"]})
    with memo.scope(), ExitStack() as stack:
        if fault == "no core":
            fold.transport(op)
            stack.enter_context(mock.patch.object(core, "_LIB", None))
        elif fault == "unknown":
            stack.enter_context(mock.patch.object(core, "le", return_value=core.UNKNOWN))
        elif fault == "missing scale":
            d.forward.clear()
        elif fault == "stale port":
            op.attrs["mixing_port"] = replace(port, source=state.source)
        elif fault == "negative":
            op.attrs["mixing_port"] = replace(port, index=-1)
        elif fault == "wrong axis":
            op.attrs["mixing_port"] = replace(port, axis=replace(port.axis, name="same_extent"))
        elif fault == "role":
            op.stream_role = None
            del op.attrs["mixing_port"]
        elif fault == "wrong matrix":
            matrix.dims = (port.axis, replace(port.axis, name="other"))
        elif fault == "extra operand":
            op.inputs = (*op.inputs, state)
        elif fault == "extra start operand":
            state.producer.inputs *= 2
        elif fault == "vector logits":
            matrix.producer.inputs[0].dims = (port.axis,)
        elif fault == "short matrix":
            matrix.layout = ("batch", port.axis, port.axis)
        elif fault in ("short logits", "short D"):
            fold.transport(op)
            matrix.producer.inputs[0].layout = ("batch", port.axis, port.axis)
        elif fault == "short weight":
            op.inputs[2].layout = ("batch", port.axis)
        elif fault == "branch layout":
            op.inputs[3].layout = ("batch", *op.inputs[3].dims, ONE)
        elif fault == "unknown layout":
            state.layout = None
        elif fault == "matrix layout":
            matrix.layout = ("batch", port.axis, ONE, port.axis)
        elif fault == "state layout":
            state.layout = ("batch", ONE, *reversed(state.dims))
        elif fault == "count":
            definition = of(op).defn(op)
            wrong = replace(definition, out=replace(definition.out, count=ONE))
            stack.enter_context(mock.patch.object(of(op), "defn", return_value=wrong))
        elif fault == "replaced D":
            matrix.producer.inputs = (replace(matrix.producer.inputs[0]),)
        elif fault == "missing D":
            matrix.producer.inputs = ()
        elif fault == "extra D":
            matrix.producer.inputs *= 2
        elif fault == "short row":
            fold.transport(op)
            matrix.producer.attrs["table_value"][0].pop()
        elif fault == "start depth":
            fold.transport(op)
            del state.producer.attrs["depth"]
        elif fault in ("eps", "iters"):
            del matrix.producer.attrs[fault]
        elif fault in ("null eps", "infinite eps"):
            matrix.producer.attrs["eps"] = None if fault == "null eps" else float("inf")
        elif fault == "depth":
            del op.attrs["depth"]
        elif fault == "stale table":
            fold.transport(op)
            matrix.producer.attrs["table_value"][0][1] = 1.
        elif fault == "flag":
            op.attrs["near_identity"] = False
        elif fault == "defect":
            del op.attrs["defect"]
        try:
            return of(op).post_solve_premises(op, d, {})
        except DerivationError as e:
            assert expected in str(e)
            raise


def _row_floor(eps, duplicate=False):
    from tensor_engine.defn import fold, memo
    g = conformance_graph(near_identity=True, streams=2)
    op = g.tensors["res"].producer
    with memo.scope():
        fold.transport(op)
        if duplicate:
            g.tensors["S_res"].producer.inputs *= 2
        attrs = g.tensors["xh"].producer.attrs
        if eps is None:
            del attrs["eps"]
        else:
            attrs["eps"] = eps
        return fold.transport(op)


@cache
def _linear_gradient_call():
    """A hidden MLP readout's first-step `Linear.first_step` call and its rule's gradient call."""
    graph = mlp(2)
    d = derive_for(graph, SGD)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"in": 8, "hidden": 16, "out": 4}, _ratios_of({}), {}))
    return _first_call(Linear, "first_step", lambda: step_constants(model, SGD, betas=DEFAULT_BETAS), "gradient")


def _linear_first_step(op=None):
    (primitive, recorded, xs, y, sc), _, _ = _linear_gradient_call()
    return primitive.first_step(recorded if op is None else op, xs, y, sc)


def _linear_gradient(coupled_elsewhere: bool):
    (_, op, _, _, _), gradient, g = _linear_gradient_call()
    return gradient(replace(g, coupled=Coupling(op.output, 1.0)) if coupled_elsewhere else g)


def _tied():
    """An embedding E and its transposed (tied) readout U."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tok", vocab, encoding="one_hot"), d, "E")
    return g, h, vocab, g.linear(h, vocab, "U", shared="E")


@cache
def _routed_row(top: str):
    graph = _routed_lookup(top, True)
    return next(o for o in graph.ops if o.output.name == "E_routed"), derive_for(graph, ADAM)


def _row_profile(profile):
    return Linear()._row_profile(_tied()[3].producer, np.array(profile, dtype=float), 2, 2)


def _spatial(attrs):
    op = _tied()[1].producer
    return spatial(replace(op, attrs={**op.attrs, **attrs}), None)


PRIMITIVES = {
    "tensor_engine.primitives.hyper_residual:HyperResidual.first_step": Plant(
        lambda: _hyper_first_step(True), lambda: _hyper_first_step(False), raises=FirstStepRefused),
    "tensor_engine.primitives.hyper_residual:HyperResidual.hyper_residual": tuple(
        Plant(lambda f=f: _hyper(f), _hyper, raises=raises)
        for f, raises in (("no stream dim", ValueError), ("growing streams", DerivationError),
                          ("mixing dims", ValueError), ("write dims", ValueError), ("branch dims", ValueError),
                          ("unbounded mixing", DerivationError), ("scalar offset", DerivationError),
                          ("not copies", DerivationError))) + (
        Plant(lambda: _hyper("ones table"), lambda: _hyper("identity table"), raises=DerivationError),),
    "tensor_engine.primitives.hyper_residual:conformance_graph": Plant(
        lambda: conformance_graph(near_identity=True), lambda: conformance_graph(near_identity=True, streams=4),
        raises=ValueError),
    "tensor_engine.defn.fold:_update": guards(_live_transport, (), [
        ("role", "without a Fold"), ("extra operand", "without a Fold"),
        *((f, "no verified stream write") for f in ("wrong matrix", "stale port", "negative"))
    ], DerivationError),
    "tensor_engine.defn.fold:_transport": guards(_live_transport, (), [
        *((f, "copy axis") for f in ("wrong axis", "matrix layout", "state layout", "short matrix", "unknown layout",
                                     "short weight", "branch layout")),
        *((f, "Fold count") for f in ("count", "depth")),
        *((f, "product bound") for f in ("replaced D", "missing D", "extra D", "stale table", "flag", "defect",
                                         "short logits", "short D"))
    ], DerivationError),
    "tensor_engine._scalar:real_literal": guards(_live_transport, (), [
        ("iters", "iteration count"), *((f, "mixing.eps") for f in ("eps", "null eps", "infinite eps"))
    ], DerivationError),
    "tensor_engine.primitives.sinkhorn:Sinkhorn.defn": guards(_live_transport, (), [
        ("vector logits", "matrix input")
    ], DerivationError),
    "tensor_engine.primitives.stream:Stream.defn": guards(_live_transport, (), [
        (f, "stream start") for f in ("start depth", "extra start operand")
    ], DerivationError),
    "tensor_engine.primitives.norm:Norm.defn": guards(_row_floor, (0.,), [(None,)], DerivationError),
    "tensor_engine.primitives.offset:fixed_table": guards(
        _live_transport, (), [("short row", "rectangular")], DerivationError),
    "tensor_engine.defn.structure:projected_affine": guards(_row_floor, (0.,), [(0., True)], DerivationError),
    "tensor_engine.defn.structure:_projected_state": guards(
        _row_floor, (0.,), [(cast(eps),) for cast in (float, np.float32) for eps in (-0.99, "nan", "inf")],
        DerivationError),
    "tensor_engine.defn.premises:post_solve_premises": guards(_live_transport, (), [
        ("unknown", "cannot decide near-identity mixing"), ("missing scale", "cannot decide near-identity mixing"),
        ("no core", "verified core unavailable")
    ], DerivationError),
    "tensor_engine.defn.fold:_not_identity": tuple(
        Plant(lambda t=t: _not_identity(t), lambda: _not_identity({"table_value": [[[1., 0.], [0., 1.]]]}))
        for t in ({"table_value": [[1., 1.], [1., 1.]]}, {"table_value": [[2., 0.], [0., 2.]]},
                  {"table_value": 1.0}, {}, {"table_value": [[1., 0.], [0., 1.]], "buffer": "eye"},
                  {"table_value": [[1., 0.], [0., 1.]], "extent": None},
                  {"table_value": [[1., 0.], [0., 1.]], "table_selection": ()},
                  {"table_value": [[1., float("nan")], [0., 1.]]}, {"table_value": lambda ctx: np.eye(2)},
                  {"table_value": [np.eye(2).tolist()] * 2})),
    "tensor_engine.primitives.linear:Linear._row_profile": Plant(lambda: _row_profile((1, 2, 3, 4)),
                                                                 lambda: _row_profile((1, 2, 1, 2)),
                                                                 raises=FirstStepRefused),
    "tensor_engine.primitives.linear:Linear.first_step": Plant(lambda: _linear_first_step(_tied()[3].producer),
                                                               _linear_first_step, raises=FirstStepRefused),
    "tensor_engine.primitives.linear:Linear.first_step.<locals>.gradient": Plant(
        lambda: _linear_gradient(True), lambda: _linear_gradient(False), raises=FirstStepRefused),
    "tensor_engine.primitives.linear:Linear.linear": Plant(
        lambda: (t := _tied())[0].linear(t[1], t[2], "V", over=(t[2],)),
        lambda: (t := _tied())[0].linear(t[1], t[2], "V"), raises=ValueError),
    "tensor_engine.primitives.linear:_row_gradient": Plant(lambda: _row_gradient(*_routed_row("top-k")),
                                                           lambda: _row_gradient(*_routed_row("every")),
                                                           raises=DerivationError),
    "tensor_engine.primitives.linear:spatial": Plant(lambda: _spatial({}), lambda: _spatial({"spatial": {"stride": 1}}),
                                                     raises=UnsupportedMeasurementError),
}


# ----- liveness -------------------------------------------------------------------------------------------------------
@cache
def _executed_mlp(without: str | None = None):
    """An executed MLP and its inputs (`tests.test_liveness.built`), its rule for ``without`` dropped."""
    model, _, inputs = built(mlp(2), 0)
    model.rules = {name: rule for name, rule in model.rules.items() if name != without}
    return model, inputs


def _corrupted(name: str, wrong):
    """``liveness``'s ``name`` replaced by ``wrong`` (given the real one first)."""
    real = getattr(live, name)
    return mock.patch.object(live, name, lambda *a: wrong(real, *a))


def _live(without=None, narrow=False, demand=None, covers=None):
    """`liveness` of the executed MLP; ``narrow``: inputs one feature wide; ``demand`` / ``covers``: a corrupted
    `liveness._demand` / `liveness._covers` (each given the real one)."""
    model, inputs = _executed_mlp(without)
    with ExitStack() as patched:
        for name, wrong in (("_demand", demand), ("_covers", covers)):
            if wrong is not None:
                patched.enter_context(_corrupted(name, wrong))
        return live.liveness(model, inputs={k: v[..., :1] for k, v in inputs.items()} if narrow else inputs)


def _uncovered(real, op, finite, kind="scale"):
    """Covers that drop every input's ``kind`` changes yet read the parameter's changes as of that kind."""
    covers = [{k: outs for k, outs in slot.items() if k != kind} for slot in real(op, finite)]
    if op.param is not None:
        covers[-1] = {live.ANY: frozenset({live.ANY, kind})}
    return covers


def _carried(forward=None):
    """`liveness` of the fused attention whose loss reads its keys through a stop-gradient (`tests.test_liveness`):
    the key bias slice is dead to small changes only, carried by that read; ``forward``: a corrupted `_forward`."""
    model, inputs = generic_model(fused_attention_graph(True, True, detached=True), 0, sizes=FUSED)
    with ExitStack() as patched:
        if forward is not None:
            patched.enter_context(_corrupted("_forward", forward))
        return live.liveness(model, inputs=inputs)


LIVENESS = {
    "tensor_engine.liveness:liveness": (
        *(Plant(lambda f=f: _live(**f), _live, raises=raises)
          for f, raises in (({"without": "W_h1"}, DerivationError), ({"narrow": True}, live.Unexecuted),
                            ({"demand": lambda real, step, out: ([m[..., :1] for m in real(step, out)[0]], None,
                                                                 False)}, ValueError),
                            ({"demand": lambda real, step, out: (real(step, out)[0], None, False)}, ValueError),
                            ({"covers": _uncovered}, RuntimeError))),
        # a forward that reads its stopped operand whole without recording the widened read
        Plant(lambda: _carried(lambda real, *a: (*real(*a)[:2], set(), set())), _carried, raises=RuntimeError)),
}


# ----- precision, along, limit references, depth stacks ---------------------------------------------------------------
GRADIENT = Stored("g", Kind.BACKWARD, Regime.TRAINED, Mono.of(width=-1))


def _loss_scale(tensors):
    return loss_scale(tensors, E4M3, {GRADIENT.key: 1.0}, {"width": 1.0}, {}, 1e-6, 1e-6, Regime.TRAINED)


@cache
def _mlp_derivation(optimizer=SGD):
    return derive_for(mlp(1), optimizer) if optimizer is not None else derive(mlp(1))


def _limit_reference(optimizer):
    return limit_reference(_mlp_derivation(optimizer), {"in": 4, "hidden": 8, "out": 4}, lr=0.1, steps=1, robust=0,
                           virtual=8, sample=16)


class _StackedFeatures(nn.Module):
    """An embedding put on a depth stack with its features before its positions, then read out."""

    def __init__(self, width, depth):
        super().__init__()
        self.embed, self.head = nn.Embedding(STACK_VOCAB, width), nn.Linear(width, STACK_VOCAB, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        depth_stack(x.transpose(1, 2))
        return self.head(x)


def _stack_trace(build):
    return trace(build, lambda m: (torch.randint(0, STACK_VOCAB, (2, STACK_SEQ)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


REST = {
    "tensor_engine.precision.range:block_fractions": Plant(lambda: block_fractions(MXFP8_E4M3, 1e60),
                                                           lambda: block_fractions(MXFP8_E4M3, 1.0),
                                                           raises=DerivationError),
    "tensor_engine.precision.range:loss_scale": tuple(
        Plant(lambda t=t: _loss_scale(t), lambda: _loss_scale([GRADIENT]), raises=ValueError)
        for t in ([], [replace(GRADIENT, power=2)])),
    "tensor_engine.along:Along.second": tuple(
        Plant(lambda a=a: a.second(2), lambda: Along(0.0).second(2), raises=ValueError)
        for a in (Along(), Along(0.0, np.eye(3)))),
    "tensor_engine.along:summand_cosines": Plant(lambda: summand_cosines([(Along(2.0), 1.0)] * 2),
                                                 lambda: summand_cosines([(Along(0.5), 1.0)] * 2),
                                                 raises=FirstStepRefused),
    "tensor_engine.precision.quantity:Quantity.at": tuple(
        Plant(lambda q=q: q.at({"width": 2.0}), lambda: Quantity(W, 2.0).at({"width": 2.0}), raises=raises)
        for q, raises in ((Quantity(W), ValueError), (Quantity(mono_max([W, Mono.of(depth=1)]), 1.0), DerivationError),
                          (Quantity(W, 1.0, Open(frozenset({"width"}), Undetermined("planted"))), DerivationError))),
    "tensor_engine.tp.reference:Reference.real": Plant(
        lambda: Reference(out_of_reach=[OutOfReach("run", "run refusal", "LimitRefusal", "planted")]).real,
        lambda: Reference().real, raises=ValueError),
    "tensor_engine.tp.reference:limit_reference": Plant(lambda: _limit_reference(None), lambda: _limit_reference(SGD),
                                                        raises=ValueError),
    "tensor_engine.primitives.depth_stack:DepthStack.trace": Plant(
        lambda: _stack_trace(_StackedFeatures),
        lambda: _stack_trace(lambda width, depth: StackedNet(width, depth, True)), raises=FrontendError),
}

PLANTS = (CALCULUS | COEFFICIENTS | ATTENTION | POSITION_REDUCE | FIXPOINT | ACTIVATION_PLANTS | PRIMITIVES | LIVENESS
          | REST)
