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

from tensor_engine import ADAM, SGD, Graph, Mono, derive, derive_for, fixpoint, parameterize
from tensor_engine import calculus
from tensor_engine import liveness as live
from tensor_engine.activations import ACTIVATIONS, Float32Contraction, _parameter, at_zero, member
from tensor_engine.along import Along, summand_cosines
from tensor_engine.calculus import (Assignment, Chain, Elementwise, Grafted, H, Identity, Kronecker, Manifold,
                                    MemoryClocks, Orthogonal, Rotated, _composed_memory_class, _outer_products,
                                    _rank_cap, _rank_terms, checked_memory_class, falling_step_cap,
                                    full_rank_reading, gap_order, group_transform, transform_named)
from tensor_engine.capture import Law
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
from tensor_engine.primitives.hyper_residual import HyperResidual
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
from tests.plants import Refusal, refusals
from tests.step_constants_cases import _law
from tests.test_attnres_residual_reading import SEQ as STACK_SEQ, VOCAB as STACK_VOCAB
from tests.test_frontend_gather import EXAMPLES, NODES, LikeNodes
from tests.test_frontend_reach import _check_at
from tests.test_generality_audit_primitives_a import _routed_lookup
from tests.test_liveness import FUSED, built, fused_attention_graph, generic_model
from tests.tp_primitive_cases import pairwise_scores
from tools.coefficient_certificates import SHIPPED as COEFFICIENT_DERIVATIONS, certify


# ----- calculus -------------------------------------------------------------------------------------------------------
W = Mono.of(width=1)
BETAS = (0.9, 0.99)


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
        Refusal(lambda: _assigned(True, manifold=Manifold(step="tangent")), raises=DerivationError),
        Refusal(lambda: _assigned(False), raises=DerivationError)),
    "tensor_engine.calculus:Assignment.with_settings_for": Refusal(
        lambda: _assigned(False, settings=True), raises=DerivationError),
    "tensor_engine.calculus:Chain.__init__": Refusal(lambda: Chain(Identity(), coupled_decay=0.1), raises=ValueError),
    "tensor_engine.calculus:Chain.step_entry": Refusal(
        lambda: Chain(Clipped(Identity())).lr(replace(hidden()[2], grad_peak=W), ONE), raises=DerivationError),
    "tensor_engine.calculus:Elementwise.__post_init__": tuple(
        Refusal(lambda f=f: Elementwise(**f), raises=ValueError)
        for f in ({"moment": "planted"}, {"power": 3}, {"damped": False, "power": 2})),
    "tensor_engine.calculus:Elementwise._resolved": Refusal(lambda: Elementwise(moment="block").transposed(),
                                                            raises=ValueError),
    "tensor_engine.calculus:Elementwise.limit_rule": Refusal(lambda: Elementwise(damped=False).limit_rule(),
                                                             raises=LimitRefusal),
    "tensor_engine.calculus:Elementwise.moments": Refusal(
        lambda: Elementwise(damped=False).moments(torch.ones(2, 2), {}, BETAS, 1e-8), raises=ValueError),
    "tensor_engine.calculus:Grafted.execute": Refusal(lambda: _graft_step(True), raises=ValueError),
    "tensor_engine.calculus:Grafted.input_law": Refusal(
        lambda: Grafted(Orthogonal(branch="linear"), _user_transforms()[0]()).input_law, raises=DerivationError),
    "tensor_engine.calculus:Kronecker.first_step": Refusal(lambda: _first_step(Kronecker(block=(W, W))),
                                                           raises=FirstStepRefused),
    "tensor_engine.calculus:Manifold.__post_init__": Refusal(lambda: Manifold(per="planted"), raises=ValueError),
    "tensor_engine.primitives.base:KeyRestriction.__post_init__": Refusal(
        lambda: KeyRestriction(None, MASKED),
        raises=ValueError),
    "tensor_engine.calculus:Manifold.step_entry": Refusal(
        lambda: Manifold().step_entry(replace(hidden()[2], sigma=None), ONE, lambda: ONE), raises=DerivationError),
    "tensor_engine.calculus:Optimizer.assumptions_for": Refusal(
        lambda: _assumptions(Chain(_user_transforms()[1](HALF, HALF))),
        raises=DerivationError),
    "tensor_engine.calculus:Orthogonal.__post_init__": tuple(
        Refusal(lambda f=f: Orthogonal(**f), raises=ValueError)
        for f in ({"memory_class": "slow", "momentum": 0.5}, {"form": "planted"}, {"orthogonaliser": "planted"},
                  {"branch": "planted"}, {"branch": "linear", "orthogonaliser": "exact_polar"},
                  {"branch": "linear", "rank": "one"})),
    "tensor_engine.calculus:Orthogonal.first_step": Refusal(lambda: _first_step(Orthogonal(), matrix=False),
                                                            raises=FirstStepRefused),
    "tensor_engine.calculus:Rotated.__post_init__": tuple(
        Refusal(lambda f=f: Rotated(**f), raises=raises)
        for f, raises in (({"decay": Fraction(1), "spread": Fraction(1, 2)}, ValueError),
                          ({"spread": Fraction(2)}, ValueError),
                          ({"spread": Fraction(1, 2)}, DerivationError),
                          ({"right": False}, DerivationError))),
    "tensor_engine.calculus:Rotated.first_step": Refusal(lambda: _first_step(Rotated(right=False, rank="one")),
                                                         raises=FirstStepRefused),
    "tensor_engine.calculus:Rotated.resolved": Refusal(lambda: Rotated(right=False, rank="auto").resolved(_geometry()),
                                                       raises=DerivationError),
    "tensor_engine.calculus:Transform._executed": Refusal(lambda: _blocked_shampoo(False),
                                                          raises=UnsupportedMeasurementError),
    "tensor_engine.calculus:Assignment.memory_clocks_for": Refusal(
        lambda: _normalised_clocks(MemoryClocks(H, H)),
        raises=ValueError),
    "tensor_engine.calculus:checked_memory_class": refusals(
        checked_memory_class, (("planted", "planted"), ("planted", "hybrid", False))),
    "tensor_engine.calculus:_composed_memory_class": refusals(
        _composed_memory_class,
        (("planted",), ("planted", Identity(), Kronecker(memory_class="fixed")))),
    "tensor_engine.calculus:_outer_products": refusals(
        _outer_products,
        ((_geometry(routed=(Share(ONE, Fraction(1, 2)), Share(ONE, Fraction(1, 4)))),),
         (_geometry(routed=(UNRECORDED,)),)), raises=DerivationError),
    "tensor_engine.calculus:_rank_cap": Refusal(lambda: _rank_cap("auto"), raises=ValueError),
    "tensor_engine.calculus:_rank_terms": Refusal(lambda: _rank_terms(_geometry(base_uses=None)),
                                                  raises=DerivationError),
    "tensor_engine.calculus:Kronecker.matched_memory": (
        Refusal(lambda: Kronecker(Fraction(1, 2), Fraction(1, 2)).matched_memory()),),
    "tensor_engine.calculus:falling_step_cap": Refusal(lambda: falling_step_cap(0, 2, 0.5), raises=ValueError),
    "tensor_engine.calculus:full_rank_reading": refusals(
        full_rank_reading,
        ((_geometry(input_sets=((ONE, 8),)),), (SKEWED,)), raises=DerivationError),
    "tensor_engine.calculus:gap_order": Refusal(lambda: gap_order(Mono.of(batch=-1, tokens=1)), raises=ValueError),
    "tensor_engine.calculus:group_transform": refusals(
        group_transform, (({"transform": Identity(), "direction": "adam"},), ({},))),
    "tensor_engine.lag_enclosure:_lags": refusals(lag_enclosure._lags.__wrapped__,
                                                  [(Filter((0.0, 1.0)),), (Filter.ema(1 - 1e-9),)], DerivationError),
    "tensor_engine.lag_enclosure:_pieces": refusals(_pieces, [(1,)], DerivationError),
    "tensor_engine.lag_enclosure:_mean": refusals(
        lambda y: lag_enclosure._mean(lag_enclosure._means(Orthogonal().lag_lift), (y, y)), [(4.0,)], DerivationError),
    "tensor_engine.calculus:transform_named": Refusal(lambda: transform_named("planted"), raises=ValueError),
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
    "tensor_engine.claims.coefficient_certificates:_at_depth_floor": refusals(
        cc._at_depth_floor,
        ((Q(lit(1), HALF_UP), FALLING), (Q(lit(1), FALLING), HALF_UP, 2)), (AssertionError, ValueError)),
    "tensor_engine.claims.coefficient_certificates:_lean_expr": Refusal(
        lambda: cc._lean_expr(("planted",), {}), raises=ValueError),
    "tensor_engine.claims.coefficient_certificates:_readout_coefficient": (
        Refusal(lambda: _readout({"smooth_readout_bracket_silu": None}), raises=ValueError),
        Refusal(lambda: _readout({"smooth_readout_bracket_silu": CLAIMS["smooth_readout_bracket_gelu"]}),
                raises=ValueError)),
    "tensor_engine.claims.coefficient_certificates:annotate": Refusal(
        lambda: cc.annotate(("pow", theta("a"), 2), {}), raises=ValueError),
    "tensor_engine.claims.coefficient_certificates:certify_derivation": tuple(
        Refusal(lambda r=r: _certify("MlpGeluAdam", r), raises=ValueError)
        for r in ((Fraction(1, 10 ** 9), Fraction(1)), WIDE)),
    "tensor_engine.claims.coefficient_certificates:claim_enclosure": refusals(
        cc.claim_enclosure,
        ((("pi",), {}), (("inv", theta("a")), {"a": (Fraction(-1), Fraction(1))}),
         (("sqrt", theta("a")), {"a": (Fraction(-2), Fraction(-1))}))),
    "tensor_engine.claims.coefficient_certificates:interval": Refusal(
        lambda: cc.interval(("planted", lit(1)), {}), raises=ValueError),
    "tensor_engine.claims.coefficient_certificates:render_lean": refusals(
        cc.render_lean, ((theta("a"), {}), (("planted", lit(1)), {}))),
    "tensor_engine.claims.coefficient_certificates:render_lean_file": (
        Refusal(lambda: _rendered(box_change=_wide_box()), raises=ValueError),
        Refusal(lambda: _rendered(target_change="planted"), raises=ValueError)),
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
    "tensor_engine.primitives.softmax:RowLaw.expect": Refusal(
        lambda: row_law(ROWS, 1.0, 2).expect((("t", "abc"),), [], ""), raises=ValueError),
    "tensor_engine.primitives.softmax:Softmax.limit": Refusal(lambda: _softmax_limit(True), raises=LimitRefusal),
    "tensor_engine.primitives.softmax:Softmax.softmax": Refusal(lambda: _softmax_of("planted"), raises=ValueError),
    "tensor_engine.primitives.softmax:classified": tuple(
        Refusal(lambda c=c: _classified(c), raises=raises)
        for c, raises in ((_score_classes(scales=(1, 1, 1)), ValueError),
                          (_score_classes(keys=[[1, 0.3, 0, 0], [0.3, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                           FirstStepRefused))) + (
        Refusal(lambda: _classified(_shared(EQUI), 0.0), raises=FirstStepRefused),),
    "tensor_engine.primitives.softmax:_require_equicorrelated": tuple(
        Refusal(lambda c=c: _classified(c), raises=FirstStepRefused)
        for c in (_shared([[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]]), _shared([[1, -0.3, -0.3], [-0.3, 1, -0.3],
                                                                         [-0.3, -0.3, 1]]))),
    "tensor_engine.primitives.softmax:first_step_visibility": refusals(
        _first_step_visibility,
        ((Visibility.join((Visibility("causal"),)),), (Visibility("causal"), 3), (BLOCKS,)), FirstStepRefused),
    "tensor_engine.primitives.softmax:pairs_of": (
        Refusal(lambda: pairs_of(_masked()[0], _masked()[1], None, None, ZERO), raises=DerivationError),
        Refusal(lambda: _mix_query_count(False, False), raises=DerivationError),
    ),
    "tensor_engine.primitives.softmax:row_law": refusals(
        row_law, ((np.ones(3), 1.0, 2), (ROWS, -1.0, 2), (ROWS, 1.0, 2, np.zeros(2)))),
    "tensor_engine.primitives.softmax:row_visibility": Refusal(
        lambda: row_visibility(_masked()[2].producer, SimpleNamespace(notes={})), raises=ValueError),
    "tensor_engine.primitives.softmax:softmax": Refusal(lambda: softmax(torch.zeros(1, 2, 2), "planted"),
                                                        raises=ValueError),
    "tensor_engine.primitives.softmax:softmax_pairs": (
        Refusal(lambda: softmax_pairs(_masked()[0], _masked()[1], "causal", None, None), raises=ValueError),
        Refusal(lambda: _causal_key_count(False), raises=DerivationError),
        Refusal(lambda: _lost_keys("tanh"), raises=DerivationError),
    ),
    "tensor_engine.primitives.softmax:visible_rows": Refusal(lambda: visible_rows(BLOCKS, 4, 2),
                                                             raises=DerivationError),
    "tensor_engine.primitives.keymask:Keymask.first_step": Refusal(
        lambda: Keymask().first_step(_masked("topk")[1].producer, [], None, None), raises=FirstStepRefused),
    "tensor_engine.primitives.keymask:Keymask.keymask": tuple(
        Refusal(lambda a=a: _keymasked(**a), raises=raises)
        for a, raises in (({"mode": "planted"}, ValueError),
                          ({"mode": "window", "count": 2, "selector": "planted"}, ValueError),
                          ({"mode": "topk", "count": 1, "selector": _stray()}, ValueError),
                          ({"mode": "window", "count": 2, "block": Graph().dim("planted")}, ValueError),
                          ({"mode": "blocks"}, ValueError), ({"mode": "window"}, ValueError),
                          ({"mode": "window", "count": 2, "keys": mono_max([Mono.of(width=1), Mono.of(seq=1)])},
                           DerivationError))) + (
        Refusal(lambda: _mix_query_count(True, False), raises=DerivationError),
    ),
    "tensor_engine.primitives.keymask:Keymask.trace": (
        Refusal(lambda: _traced_keymask(True), raises=FrontendError),
        Refusal(lambda: _traced_keymask(False, 1.5), raises=FrontendError)),
    "tensor_engine.primitives.keymask:members": Refusal(lambda: members(torch.ones(1, 4, dtype=torch.bool), 3, 11),
                                                        raises=ValueError),
    "tensor_engine.primitives.keymask:Visibility.mask": Refusal(lambda: Visibility("planted").mask(4),
                                                                raises=ValueError),
    "tensor_engine.primitives.keymask:_within": Refusal(lambda: _within(Mono.of(width=1), Mono.of(seq=1), "planted"),
                                                        raises=DerivationError),
    "tensor_engine.primitives.keymask:visible": Refusal(lambda: visible("planted", 4, 4, 2, None, None, "cpu"),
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
        Refusal(lambda f=f: _reduced(**f), raises=raises)
        for f, raises in (({"laid": _unverified}, ValueError),
                          ({"input_shape": ("batch", ONE, ONE)}, ValueError),
                          ({"operation": "planted"}, ValueError),
                          ({"laid": lambda: _laid(lambda g, width: ("batch", Mono.of(seq=-1), width))}, ValueError),
                          ({"axes": (2,)}, DerivationError),
                          ({"laid": lambda: _laid(lambda g, width: ("batch", g.dim("pos"), width))}, ValueError),
                          ({"laid": lambda: _growing(linear=True)}, DerivationError))),
    "tensor_engine.primitives.position_reduce:_reduce": Refusal(
        lambda: _table_run(True), raises=UnsupportedMeasurementError),
    "tensor_engine.primitives.position_reduce:fixed_reduction_dims": tuple(
        Refusal(lambda x=x, a=a: fixed_reduction_dims(x, a, "m"), raises=raises)
        for x, a, raises in ((_laid()[1], (1, 1), ValueError), (_laid()[1], (5,), ValueError),
                             (_laid()[1], (0,), ValueError), (_growing()[1], (1,), DerivationError))),
    "tensor_engine.primitives.position_reduce:reduction_shape": Refusal(lambda: reduction_shape(_unverified()[1], "m"),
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
        Refusal(lambda: _eliminated(WAITING, None, 0), raises=Unsolved),
        Refusal(lambda: _bekic_eliminated(False), raises=Unsolved)),
    "tensor_engine.fixpoint:_least": tuple(
        Refusal(fault, raises=raises)
        for fault, raises in ((lambda: _least("x", WAITING["x"], BOTH, []), _Parametric),
                              (lambda: _least("x", CLIMBING, ONLY_X, [], after_bound="y: planted"), Unsolved),
                              (lambda: _least("x", CLIMBING, ONLY_X, []), Diverges),
                              (lambda: _least("x", JUMPING, ONLY_X, []), Jumps),
                              (lambda: _bounded_least(mono_max([ONE, X + Y - WIDTH])), Unsolved))),
    "tensor_engine.fixpoint:_by_cells": refusals(
        lambda least, cells: _by_cells("x", least, cells, []),
        ((WAITING["x"], BOTH), (CLIMBING, ONLY_X), (JUMPING, ONLY_X)), (_Parametric, Diverges, Jumps)) + (
        Refusal(lambda: _enveloped(True), raises=RuntimeError),),
    "tensor_engine.fixpoint:_least_candidate": Refusal(lambda: _candidate(False), raises=Unsolved),
}


# ----- activations ----------------------------------------------------------------------------------------------------
def _uncertified_cap(x):
    """A capped tanh claiming a float32 contraction not made by `Float32Contraction.wrap`."""
    return torch.tanh(x)


_uncertified_cap.float32_contraction = Float32Contraction(0.5)

ACTIVATION_PLANTS = {
    "tensor_engine.activations:Activation.__post_init__": tuple(
        Refusal(lambda f=f: replace(ACTIVATIONS["tanh"], **f), raises=raises)
        for f, raises in (({"scale": "planted"}, ValueError), ({"lipschitz": None}, ValueError),
                          ({"positive_floor": "always"}, ValueError), ({"program": None}, ValueError),
                          ({"torch": _uncertified_cap}, TypeError))),
    "tensor_engine.activations:Float32Contraction.__post_init__": tuple(
        Refusal(lambda g=g: Float32Contraction(g), raises=ValueError)
        for g in (2.0, 1e-20)),
    "tensor_engine.activations:_parameter": Refusal(lambda: _parameter("relu", {"planted": 1}), raises=ValueError),
    "tensor_engine.activations:at_zero": Refusal(lambda: at_zero.__wrapped__("planted"), raises=DerivationError),
    "tensor_engine.activations:member": Refusal(lambda: member("leaky_relu", {"negative_slope": 2.0}),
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
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.step_constants import Stat, StepContext
    op = next(op for op in conformance_graph().ops if op.kind == "hyper_residual")
    sizes = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
    ctx = SimpleNamespace(size=lambda dim: sizes[dim.name],
                          numel=lambda dims: int(np.prod([sizes[d.name] for d in dims])),
                          factor=lambda op: 1.0)
    xs = [Stat(1.0, rho=1.0, along=Along(1.0)) for _ in op.inputs]
    return HyperResidual(), op, xs, None, StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())


def _hyper_first_step(underived: bool):
    primitive, op, xs, y, sc = _hyper_step()
    return primitive.first_step(op, [replace(xs[0], along=None) if underived else xs[0], *xs[1:]], y, sc)


def _hyper(fault: str | None = None):
    """A copy-constant stream of n copies of d features mixed by a Sinkhorn projection (`tests.test_copies`), with one
    operand of the builder call made wrong by ``fault``."""
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", width=fault == "growing streams")
    copies = g.expand(g.input("x", (d,), encoding="dense"), (n, d), "copies", new=(0,))
    stream = g.stream(g.input("raw", (n, d), encoding="dense") if fault == "not copies" else copies, "stream",
                      depth=Mono.of(depth=1))
    logits, write = g.input("logits", (n, n), encoding="dense"), g.input("write", (n,), encoding="dense")
    operands = {"stream": stream, "mixing": g.sinkhorn(logits, n, n, "mixing", eps=0), "write": write,
                "branch": g.input("branch", (d,), encoding="dense")}
    operands |= {"no stream dim": {"stream": g.input("flat", (), encoding="dense")}, "mixing dims": {"mixing": write},
                 "write dims": {"write": logits}, "branch dims": {"branch": copies},
                 "unbounded mixing": {"mixing": logits}}.get(fault, {})
    return g.hyper_residual(*operands.values(), "res")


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
    "tensor_engine.primitives.hyper_residual:HyperResidual.first_step": Refusal(
        lambda: _hyper_first_step(True), raises=FirstStepRefused),
    "tensor_engine.primitives.hyper_residual:HyperResidual.hyper_residual": tuple(
        Refusal(lambda f=f: _hyper(f), raises=raises)
        for f, raises in (("no stream dim", ValueError), ("growing streams", DerivationError),
                          ("mixing dims", ValueError), ("write dims", ValueError), ("branch dims", ValueError),
                          ("unbounded mixing", DerivationError), ("not copies", DerivationError))),
    "tensor_engine.primitives.linear:Linear._row_profile": Refusal(lambda: _row_profile((1, 2, 3, 4)),
                                                                   raises=FirstStepRefused),
    "tensor_engine.primitives.linear:Linear.first_step": Refusal(lambda: _linear_first_step(_tied()[3].producer),
                                                                 raises=FirstStepRefused),
    "tensor_engine.primitives.linear:Linear.first_step.<locals>.gradient": Refusal(
        lambda: _linear_gradient(True), raises=FirstStepRefused),
    "tensor_engine.primitives.linear:Linear.linear": Refusal(
        lambda: (t := _tied())[0].linear(t[1], t[2], "V", over=(t[2],)), raises=ValueError),
    "tensor_engine.primitives.linear:_row_gradient": Refusal(lambda: _row_gradient(*_routed_row("top-k")),
                                                             raises=DerivationError),
    "tensor_engine.primitives.linear:spatial": Refusal(lambda: _spatial({}), raises=UnsupportedMeasurementError),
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
        *(Refusal(lambda f=f: _live(**f), raises=raises)
          for f, raises in (({"without": "W_h1"}, DerivationError), ({"narrow": True}, live.Unexecuted),
                            ({"demand": lambda real, step, out: ([m[..., :1] for m in real(step, out)[0]], None,
                                                                 False)}, ValueError),
                            ({"demand": lambda real, step, out: (real(step, out)[0], None, False)}, ValueError),
                            ({"covers": _uncovered}, RuntimeError))),
        # a forward that reads its stopped operand whole without recording the widened read
        Refusal(lambda: _carried(lambda real, *a: (*real(*a)[:2], set(), set())), raises=RuntimeError)),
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
    "tensor_engine.precision.range:block_fractions": Refusal(lambda: block_fractions(MXFP8_E4M3, 1e60),
                                                             raises=DerivationError),
    "tensor_engine.precision.range:loss_scale": tuple(
        Refusal(lambda t=t: _loss_scale(t), raises=ValueError)
        for t in ([], [replace(GRADIENT, power=2)])),
    "tensor_engine.along:Along.second": tuple(
        Refusal(lambda a=a: a.second(2), raises=ValueError)
        for a in (Along(), Along(0.0, np.eye(3)))),
    "tensor_engine.along:summand_cosines": Refusal(lambda: summand_cosines([(Along(2.0), 1.0)] * 2),
                                                   raises=FirstStepRefused),
    "tensor_engine.precision.quantity:Quantity.at": tuple(
        Refusal(lambda q=q: q.at({"width": 2.0}), raises=raises)
        for q, raises in ((Quantity(W), ValueError), (Quantity(mono_max([W, Mono.of(depth=1)]), 1.0), DerivationError),
                          (Quantity(W, 1.0, Open(frozenset({"width"}), Undetermined("planted"))), DerivationError))),
    "tensor_engine.tp.reference:Reference.real": Refusal(
        lambda: Reference(out_of_reach=[OutOfReach("run", "run refusal", "LimitRefusal",
                                                   "planted")]).real, raises=ValueError),
    "tensor_engine.tp.reference:limit_reference": Refusal(lambda: _limit_reference(None), raises=ValueError),
    "tensor_engine.primitives.depth_stack:DepthStack.trace": Refusal(
        lambda: _stack_trace(_StackedFeatures), raises=FrontendError),
}

CASES = (CALCULUS | COEFFICIENTS | ATTENTION | POSITION_REDUCE | FIXPOINT | ACTIVATION_PLANTS | PRIMITIVES | LIVENESS
          | REST)
