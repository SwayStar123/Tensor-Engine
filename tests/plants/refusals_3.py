"""Planted faults of the engine's refusals: the solver's, the onset calculator's, the Lipschitz certificate's, the
executor's torch ops, the dual step's and a few primitives' guards."""
from __future__ import annotations

import contextlib
import copy
import functools
import importlib
import itertools
import math
import sys
import types
from dataclasses import replace
from fractions import Fraction
from unittest import mock

import numpy as np
import torch

import tensor_engine
from tensor_engine import core, lipschitz as L, lipschitz_growth as G, onset, primitives, rule_memo, solve, torch_ops
from tensor_engine.assumptions import DESIDERATA, Checked, Propagation, Verdict
from tensor_engine.claims.step_constants import quintic_divided_difference
from tensor_engine.defn import lipschitz as lipschitz_term
from tensor_engine.dual import Dual
from tensor_engine.errors import (DerivationError, EngineBug, FirstStepRefused, FrontendError, LimitRefusal,
                                  ScaleTooComplex, UnsupportedMeasurementError)
from tensor_engine.exponents import Affine, Mono, NotUniform, Var
from tensor_engine.fixpoint import Unsolved
from tensor_engine.formats import BF16
from tensor_engine.frontend import trace
from tensor_engine.graph import Count, Graph, Reduction
from tensor_engine.lp import FeasibleRows, Inexact
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import ONE_HOT, ParamNorm, param_geometry
from tensor_engine.parametric import (InfeasibleCertificate, ParameterRegion, ParametricAtlas, ParametricFamily,
                                      RegionalCertificate)
from tensor_engine.parametric_verify import atlas_envelope
from tensor_engine.precision.accumulation import Rounding, _error
from tensor_engine.primitives.base import Accumulation, UnsupportedFirstStepError
from tensor_engine.primitives.dependence import copies
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.primitives.stop_gradient import stop_gradient
from tensor_engine.step_constants import GAUSSIAN_ROWS, PointMass, Stat, StepContext
from tensor_engine.tangent import normal, steepest
from tensor_engine.torch_ops import delta_rule, sinkhorn      # bare name: fx autowrap sees module globals only
from tensor_engine.tp.series import Series
from tensor_engine.tp.tape import Layout, Node, Tape
from tensor_engine.unit_ball import UnitBall
from tests.lipschitz_harness import SEQ, build
from tests.frontend_cases_heads import Scores
from tests.plants import Plant, calls, guards, raiser
from tests.test_compression import _window_graph
from tests.test_depth_tied import _split_write
from tests.test_dual_max_norm import _packed, _tied
from tests.test_frontend_cases_heads import along_derivation
from tests.test_imposed_scale import _additive_branch_graph
from tests.test_interval_upper import model_c
from tests.test_scalar_temperature import clip
from tests.tp_primitive_cases import pairwise_scores
from tests.test_tp_reference import _keys_joined_from_a_zero_part
from tests.tp_checks import norm_on_tape
from tests.witnessed_rows import witnessed

n = Mono.of(width=1)


# ---- the executor's torch ops ----------------------------------------------------------------------------------
def context(**fields) -> torch_ops.Context:
    """Every dim of size 4, every factor, init scale and multiplier 1, unless ``fields`` say otherwise."""
    return torch_ops.Context(**dict(size=lambda d: 4, base_size=lambda d: 4, factor=lambda op: 1.0,
                                    init_scale=lambda op: 1.0, multiplier=lambda op: 1.0, base_residuals=lambda op: 1,
                                    base_std={}) | fields)


def _count(fields: dict, expr):
    return context(**fields).position_count(expr)


_EXTENTS = {("x", 1): (6, None), ("y", 1): (6, n)}
X = torch.ones(2, 3, 3, 4)

TORCH_OPS = {
    "tensor_engine.torch_ops:Context.position_count.<locals>.leaf": (
        *guards(_count, ({"seq_len": 5}, None), [({}, None)]),
        *guards(_count, ({"position_extents": _EXTENTS, "ratios": {"width": 1.0}}, ("input", "x", 1)), [
            ({"position_extents": _EXTENTS}, ("input", "z", 1)),
            ({"position_extents": _EXTENTS, "ratios": {"width": 2.0}}, ("input", "x", 1))],
                (ValueError, UnsupportedMeasurementError)),
        *guards(_count, ({"position_extents": _EXTENTS, "ratios": {"width": 2.0}}, ("input", "y", 1)),
                [({"position_extents": _EXTENTS}, ("input", "y", 1))])),
    "tensor_engine.torch_ops:_one_hot_ids": guards(torch_ops._one_hot_ids, (torch.eye(3),), [(torch.ones(3, 3),)],
                                                   UnsupportedMeasurementError),
    "tensor_engine.torch_ops:_pre_padded": guards(torch_ops._pre_padded, (torch.ones(1, 2, 5), 0, "reflect", (1, 1)),
                                                  [(torch.ones(1, 2, 5), 0, "reflect", None)]),
    "tensor_engine.torch_ops:indexed_bias": guards(torch_ops.indexed_bias, (X, torch.ones(2, 4), [[0, 1, -1]] * 3),
                                                   [(X, torch.ones(2, 4), [[0, 1]] * 3)]),
    "tensor_engine.torch_ops:norm": (
        *guards(functools.partial(torch_ops.norm, X), ((0, 1, 2), None, 1e-6, "layer", False, -1),
                [((1, 2), None, 1e-6, "rms", False, -1)]),
        *guards(functools.partial(torch_ops.norm, X), ((-1,), None, 1e-6, "rms", False, None, (-1, 2)),
                [((-1,), None, 1e-6, "rms", False, None, (-1, 3))])),
    "tensor_engine.torch_ops:rope": guards(torch_ops.rope, (X, 1), [(torch.ones(2, 3, 3, 5), 1)]),
    "tensor_engine.torch_ops:route": guards(
        lambda index: torch_ops.route(torch.rand(2, 4), torch.rand(2, 4, 3), 2, index=index),
        (torch.tensor([[0, 1], [2, 3]]),), [(torch.tensor([[0], [2]]),)]),
}


# ---- the Lipschitz certificate ----------------------------------------------------------------------------------
def _heads(layout: str):
    """Pairwise scores of two dense head inputs laid (batch, positions, head_dim, heads), or ``layout`` "partial":
    (batch, positions, head_dim) only, "packed": both in one axis, or "other": naming a dim not theirs; the scores' op
    and the query."""
    g = Graph()
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    q, k = (g.input(name, (heads, head_dim), encoding="dense") for name in "qk")
    scores = g.contract(q, k, over=head_dim, name="scores")
    seq = g.counts.seq
    q.layout = k.layout = {"full": ("batch", seq, head_dim, heads), "partial": ("batch", seq, head_dim),
                           "packed": ("batch", seq, ("mul", head_dim, heads)),
                           "other": ("batch", seq, head_dim, g.dim("other"))}[layout]
    return scores.producer, q


def _spread_ratio(layout: str):
    value = torch.zeros(1, 2, 2, 3, dtype=torch.float64)
    return L.spread_ratio(_heads(layout)[0], [value, value], None)


@functools.cache
def _certified():
    """An mlp's float64 model, its derivation and its certificate."""
    graph = M.mlp(depth=2)
    d = tensor_engine.derive(graph)
    model = build(graph, derivation=d)
    return model, d, L.certify(model, SEQ)


def _projected(subset: bool):
    model, _, certificate = _certified()
    params = list(model.parameters())
    return L.projected_norms(certificate, model, torch.optim.SGD(params[:1] if subset else params, lr=0.1))


def _entry(encoding: str):
    """`certify` of the mlp with its input's encoding set to ``encoding``."""
    model = _certified()[0]
    x = model.graph.tensors["x"]
    kept, x.encoding = x.encoding, encoding
    try:
        return L.certify(model, SEQ)
    finally:
        x.encoding = kept


def _factor(scaled: bool):
    op = M.mlp().ops[0]
    return L.factor(context(**({"factor_scale": lambda op: Mono()} if scaled else {})), op)


def _exponents(rays):
    _, d, certificate = _certified()
    return G.exponents(certificate, G.weight_scales(certificate, d), rays=rays)


def _leaf(name: str | None, scaled: bool = False):
    """A symbol's growth along width: ``name``'s, or (None) the first weight's, given the weights' scales if
    ``scaled``."""
    _, d, certificate = _certified()
    scales = G.weight_scales(certificate, d).scales if scaled else {}
    leaf = G._leaves(certificate, {"width": Fraction(1)}, scales, False, False)
    return leaf(name or next(iter(certificate.weights)))


def _blocks(depth: int):
    stack = L.Stack("s", Mono.of(depth=depth), 4, None, None, frozenset(), {})
    return G.blocks_product(L.const(1.0), stack, {"depth": Fraction(1)}, {}.__getitem__)


@functools.cache
def _bias_walk():
    """The mlp certificate's `_Walk` of its hidden bias b_h1, and its term's output."""
    model = _certified()[0]
    seen = calls(lipschitz_term._Walk, "bound", lambda: L.certify(model, SEQ))
    return next(args for args, _ in seen if args[0].op.output.name == "b_h1")


def _bias_bound(norm: str):
    """b_h1's walk in ``norm``: its bias, a column of its use's norm, has a size rule in RMS only."""
    walk, out = _bias_walk()
    return lipschitz_term._Walk(walk.op, walk.xs, walk.weight, walk.ctx, norm).bound(out)


LIPSCHITZ = {
    "tensor_engine.defn.lipschitz:_Walk.bound": guards(_bias_bound, ("rms",), [("max",)], lipschitz_term._NoNorm),
    "tensor_engine.lipschitz:Bound.__pow__": guards(lambda b: b ** 2, (L.largest(L.const(2.0), L.const(3.0, n)),),
                                                    [(L.symbol("s") + L.symbol("t"),)]),
    "tensor_engine.lipschitz:const": guards(L.const, (1.0,), [(-1.0,)]),
    "tensor_engine.lipschitz:convert": (
        *guards(L.convert, ("rms", "max", L.const(4.0)), [("rms", "max", 4.0)], TypeError),
        *guards(L.convert, ("rms", "keys_l1", L.const(4.0), L.const(2.0)), [
            ("rms", "keys_l1", L.const(4.0)), ("rms", "frobenius", L.const(4.0))])),
    "tensor_engine.lipschitz:measure": guards(L.measure, (torch.ones(2, 3), "keys_l1", 1, 0),
                                              [(torch.ones(2, 3), "l7", 1, 0)]),
    "tensor_engine.lipschitz:projected_norms": guards(_projected, (False,), [(True,)]),
    "tensor_engine.lipschitz:certify.<locals>.entry": guards(_entry, (ONE_HOT,), [("bogus",)]),
    "tensor_engine.lipschitz:factor": guards(_factor, (True,), [(False,)]),
    "tensor_engine.lipschitz:feature_entries": guards(lambda layout: L.feature_entries(_heads(layout)[1]), ("packed",),
                                                      [("partial",)]),
    "tensor_engine.lipschitz:feature_axes": guards(lambda layout: L.feature_axes(_heads(layout)[1]), ("full",),
                                                   [("packed",)]),
    "tensor_engine.lipschitz:spread": guards(lambda op: L.spread(op), (_heads("full")[0],),
                                             [(M.mlp().ops[0],)]),
    "tensor_engine.lipschitz:spread_ratio": guards(_spread_ratio, ("full",), [("other",)]),
    "tensor_engine.lipschitz_growth:exponents": guards(_exponents, (None,), [
        ({"r": {"width": -1}},), ({"r": {"bogus": 1}},)]),
    "tensor_engine.lipschitz_growth:_leaves.<locals>.leaf": (
        *guards(_leaf, (None, True), [(None,)]), *guards(_leaf, ("|x|",), [("nothing",)])),
    "tensor_engine.lipschitz_growth:blocks_product": guards(_blocks, (1,), [(-1,)], DerivationError),
}


# ---- the dual step and the tangent step -------------------------------------------------------------------------
def _use(kind: str, span=None) -> ParamNorm:
    return ParamNorm(kind, kind, slice=span, governs=True)


HALVES = (Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))


def _resolved(kind: str, overlapping: bool = False):
    graph, name = ((_packed([(Fraction(0), Fraction(2, 3)), (Fraction(1, 3), Fraction(1))]), "bias") if overlapping
                   else (M.deep_transformer(tied=True), "embed"))
    return Dual(kind=kind).resolved(param_geometry(graph)[name])


_DRAWN = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)   # (g, w)


def _uses(*uses) -> Dual:
    return Dual(kind=uses[0].kind, uses=uses)


DUAL = {
    "tensor_engine.dual:Dual.__post_init__": guards(Dual, ("sign",), [("frobenius",)]),
    "tensor_engine.dual:Dual.resolved": guards(_resolved, ("auto",), [("auto", True), ("sign",)],
                                               DerivationError),
    "tensor_engine.dual:Dual.unit_ball": guards(lambda dual: dual().unit_ball(), (_tied,), [
        (lambda: _tied(solve=True),), (lambda: _uses(_use("columns", HALVES[0]), _use("columns", HALVES[1])),),
        (lambda: _uses(_use("columns", HALVES[0])),)], DerivationError),
    "tensor_engine.tangent:normal": (
        *guards(normal, (torch.eye(4, 2, dtype=torch.float64), "stiefel", "row", "in"),
                [(torch.zeros(4, 2, dtype=torch.float64), "stiefel", "row", "in")], UnsupportedMeasurementError),
        *guards(normal, (torch.eye(2, 3, dtype=torch.float64), None, "row", "in"),
                [(torch.zeros(2, 3, dtype=torch.float64), None, "row", "in")], UnsupportedMeasurementError)),
    "tensor_engine.tangent:steepest": guards(
        lambda gap, iterations: steepest(*_DRAWN, UnitBall.of("columns", False), None, "row", "in", gap, iterations,
                                         {}),
        (1e-3, 1000), [(1e-3, 0), (1e-12, 1)], (ValueError, UnsupportedMeasurementError)),
}


# ---- small numeric guards ---------------------------------------------------------------------------------------
def _accumulated(gain):
    return _error("y", Accumulation("sum", n, gain, forward=True), BF16, Rounding.NEAREST, None)


def _quintic(steps, s, t) -> float:
    """The quintic divided difference at the claim's (3, -4, 1.5): ``1e100`` overflows a power, ``1e77`` a sum."""
    return quintic_divided_difference({"ns_a": 3.0, "ns_b": -4.0, "ns_c": 1.5}, steps=steps, s=s, t=t)


NUMERIC = {
    "tensor_engine.claims.step_constants:quintic_divided_difference": guards(
        _quintic, (2, 0.5, 0.5), [(-1, 0.5, 0.5), (2, math.nan, 0.5), (2, 0.5, -0.5), (1, 1e100, 1e100),
                                  (1, 1e77, 1e77)]),
    "tensor_engine.precision.accumulation:_error": guards(_accumulated, (n / 2,), [(n * 2,)]),
    "tensor_engine.primitives.dependence:copies": guards(
        lambda fn: copies(fn, [(5,)]), (lambda xs: xs[0].flip(0),), [(lambda xs: xs[0].sort().values,)]),
    "tensor_engine.primitives.dependence:_decode": guards(
        lambda fn: copies(fn, [(4,)]), (lambda xs: xs[0][:2],), [(lambda xs: xs[0][:2] + 0.5,)]),
}


# ---- the norm primitive -----------------------------------------------------------------------------------------
def _normed(kind: str = "rms", groups: int = 1, fixed: bool = False, clamp: bool = False, size: int = 2, eps=None):
    """A gainless ``kind`` norm of a dense input over its width (a fixed size-``size`` dim if ``fixed``), in ``groups``
    groups with the positions (`Reduction`) when more than one: the graph and the op."""
    g = Graph()
    width = g.dim("two", base_size=size) if fixed else g.dim("width", width=1)
    x = g.input("x", width, encoding="dense")
    over = Reduction.of(g, (width, Count(g.counts.seq)), "norm", ((2, 1), 3), groups=groups) if groups > 1 else None
    return g, g.norm(x, "norm", gain=False, kind=kind, over=over, clamp=clamp,
                  **({} if eps is None else {"eps": eps})).producer


def _norm_limit(groups: int):
    return norm_on_tape(_normed(groups=groups)[0], {"width": 4}, Series.of(torch.zeros(1, 1, 8, dtype=torch.float64)),
                        (1, 1, 8), virtual=2)


def _first_step(kind: str = "rms", groups: int = 1, gaussian: bool = False, clamp: bool = False, size: int = 2,
                eps=None):
    """`Norm.first_step` on fixed-statistic rows, or on Gaussian rows over a fixed group of ``size`` (``gaussian``)."""
    _, op = _normed(kind, groups, fixed=gaussian, clamp=clamp, size=size, eps=eps)
    x = Stat(1.0, row=GAUSSIAN_ROWS if gaussian else frozenset(op.inputs[0].dims))
    sc = StepContext(context(size=lambda d: size if gaussian else 4), 2, 4, frozenset())
    return primitives.of(op).first_step(op, [x], None, sc)


def _stat(**fields):
    return Stat(1.0, **fields)


def _concentrates(fixed: bool = False, fields=None):
    _, op = _normed(fixed=fixed)
    return primitives.of(op)._concentrates(op, _stat(**fields or {}), frozenset(op.inputs[0].dims), 0.0, 1.0, 4, "rms")


def _radial_share(projected: bool, whole: bool = False, radial: float | None = 0.5):
    _, op = _normed()
    return primitives.of(op)._radial_share(op, _stat(radial=radial, projected=projected), whole)


def _profile_floor(groups: int):
    _, op = _normed(groups=groups)
    return primitives.of(op)._profile_floor(op, _stat(profile=np.ones(4)), "rms", lambda *coefficients: sum(coefficients), 4)


def _norm_of(**options):
    g = Graph()
    d = g.dim("width", base_size=options.pop("size")) if "size" in options else g.dim("width", width=1)
    if "groups" in options:
        options["over"] = Reduction.of(g, (d,), "norm", groups=options.pop("groups"))
    return g.norm(g.input("x", d, encoding="dense"), "norm", **options)


def _atom(floor=0.0):
    return PointMass(0.5, floor)


def _projection_floor(dynamic):
    from tensor_engine.defn.laws import radial
    _, op = _normed()
    row = radial(primitives.of(op).defn(op).out)
    if dynamic:
        row = replace(row, floor=replace(row.floor, value=lambda ctx: ctx.eps))
    return row.against(op)


def _normaliser_refusal(groups=1, positions=False, eps=None, normalisers=1, how=None, counted=False):
    """`_Walk.refusal` of a norm over its width in ``groups`` groups (with the positions if ``positions``), in a term
    of ``normalisers``: against ``eps`` (default its own), its statistic a ``how`` (default its own) and over features
    with a count of their own if ``counted``."""
    from tensor_engine.defn.laws import radial
    op = _normed(groups=groups)[1] if positions else _norm_of(groups=groups, gain=False).producer
    row = radial(primitives.of(op).defn(op).out)
    square = replace(row.square, how=how or row.square.how, over=tuple(
        replace(lab, count=1) if counted else lab for lab in row.square.over))
    walk = lipschitz_term._Walk(op, [], None, context(), "rms")
    walk.normalisers = normalisers
    return walk.refusal(row.source, square, row.against(op) if eps is None else eps)


# `_Walk.refusal`'s reasons: (a part of its text, the fault, its clean twin)
_NORMALISER_REFUSALS = (
    ("is a max", {"how": "max"}, {"how": "sum"}),
    ("batch or position entries", {"groups": 2, "positions": True}, {"groups": 2}),
    ("eps -1.0 is not", {"eps": -1.0}, {"eps": 0.0}),
    ("a count of its own", {"counted": True}, {}),
    ("do not split into 3 equal groups", {"groups": 3}, {"groups": 2}),
    ("several normalisers", {"normalisers": 2}, {}))


def _numerator(normalised):
    graph, op = _normed()
    if not normalised:
        op = graph.act(op.inputs[0], "tanh").producer
    return lipschitz_term.numerator_rms(primitives.of(op), op, [torch.ones(2, 3, 4)], None, context())


NORM = {
    "tensor_engine.defn.laws:Radial.against": guards(_projection_floor, (False,), [(True,)], DerivationError),
    "tensor_engine.defn.lipschitz:_Walk.refusal": tuple(
        Plant(lambda fault=fault: _normaliser_refusal(**fault), lambda clean=clean: _normaliser_refusal(**clean),
              fired=lambda why, reason=reason: why is not None and reason in why, silent=lambda why: why is None)
        for reason, fault, clean in _NORMALISER_REFUSALS),
    "tensor_engine.defn.lipschitz:numerator_rms": guards(_numerator, (True,), [(False,)]),
    "tensor_engine.primitives.norm:Norm.norm": (
        *guards(lambda options: _norm_of(**options), ({"kind": "l2"},), [
            ({"kind": "frobenius"},), ({"constant_gain": math.nan},), ({"eps": -1.0},), ({"eps": math.inf},),
            ({"clamp": True},), ({"kind": "l2", "clamp": True, "default_eps": True},),
            ({"over": Reduction((Count(Mono(), "batch"),), (0,), rank=3)},)]),
        *guards(lambda options: _norm_of(**options), ({"size": 4, "groups": 2},), [
            ({"over": Reduction((Graph().dim("width", width=1),), groups=0)},), ({"size": 3, "groups": 2},)])),
    "tensor_engine.primitives.norm:_projection": guards(
        lambda channel: _norm_of(channel_axis=channel, gain=False), (2,), [(1,)]),
    "tensor_engine.primitives.norm:Norm.predict": guards(
        lambda groups: (lambda op: primitives.of(op).predict(op, [(1.0, 0.0)], context()))(_normed(groups=groups)[1]),
        (1,), [(3,)], DerivationError),
    "tensor_engine.primitives.norm:Norm.limit": guards(_norm_limit, (2,), [(3,)], LimitRefusal),
    "tensor_engine.primitives.norm:Norm.first_step": guards(
        _first_step, ("l2",), [("rms", 3), ("rms", 1, True)], (FirstStepRefused, UnsupportedFirstStepError)),
    "tensor_engine.primitives.norm:Norm._clamp_negligible": guards(_first_step, ("l2", 1, True, True, 64, 1e-6), [
        ("l2", 1, True, True), ("l2", 1, True, True, 4, 1.0), ("l2", 1, False, True, 2, 10.0)], FirstStepRefused),
    "tensor_engine.primitives.norm:Norm._concentrates": guards(_concentrates, (), [
        (False, {"gated": True}), (False, {"atom": _atom()}), (False, {"row_atom": _atom()}), (True, {})],
        UnsupportedFirstStepError),
    "tensor_engine.primitives.norm:Norm._radial_share": guards(_radial_share, (False,), [
        (True,), (True, True, None)], UnsupportedFirstStepError),
    "tensor_engine.primitives.norm:Norm._profile_floor": guards(_profile_floor, (1,), [(3,)],
                                                                UnsupportedFirstStepError),
}


# ---- the score bias and the grouped linear map ------------------------------------------------------------------
_TABLE = [[0, 1], [1, 0]]


def _score_bias(growing: bool = False, layout: bool = False, rows_width: int = 0, index=_TABLE):
    """A score bias of a window's masked scores (``growing`` positions; laid out physically if ``layout``) over rows
    of base size 2 (growing with ``rows_width``) at ``index``."""
    g, masked, _, _, heads = _window_graph(*() if growing else (Mono(),))
    if layout:
        masked.layout = ("batch", Mono(), heads)
    rows = g.dim("rows", width=1) if rows_width else g.dim("rows", base_size=2)
    return g.score_bias(masked, "sb", rows, index, (heads,)).producer


def _score_bias_limit(pairwise: bool):
    g = Graph()
    heads, rows = g.dim("heads"), g.dim("rows", base_size=5)
    op = g.score_bias(pairwise_scores(g, heads), "biased", rows, ((0, 1, 0, -1), (2, 0, -1, 2), (1, 1, 0, 2)),
                      ()).producer
    tape = Tape(Layout(g, {"heads": 3, "rows": 5, "channel": 2}, 1))
    shape, axes = ((2, 3, 4, 3), ("B", "P", "K", heads)) if pairwise else ((2, 3), ("B", heads))
    scores = Node(Series.of(torch.zeros(shape, dtype=torch.float64)), axes, shape, "scores")
    table = Node(Series.of(torch.zeros(5, dtype=torch.float64)), op.param.out_dims, (5,), "table")
    model = types.SimpleNamespace(param=lambda op, layer: table, tape=tape, dtype=torch.float64,
                                  fixed_map=tape.linear_map)
    return primitives.of(op).limit(op, model, [scores], 0, "biased")


def _validate_shape(rows: int):
    op = _score_bias()
    return primitives.of(op).validate_shape(op, types.SimpleNamespace(size=lambda dim: rows))


def _grouped(features: bool):
    g = Graph()
    x = g.input("x", g.dim("d", width=1) if features else (), encoding="dense")
    return g.grouped(x, g.dim("g", base_size=2), g.dim("out", width=1), "W")


def _grouped_conv(split: bool):
    g = Graph()
    group, out, inp, kernel = g.dim("g", base_size=2), g.dim("out", width=1), g.dim("inp", width=1), g.dim("k")
    x = g.input("x", (group, inp) if split else (g.dim("channels", width=1),), encoding="dense")
    return g.grouped_conv(x, group, out, inp, kernel, "W")


SCORE_BIAS = {
    "tensor_engine.primitives.score_bias:ScoreBias.score_bias": guards(lambda o: _score_bias(**o), ({},), [
        ({"growing": True},), ({"layout": True},), ({"rows_width": 1},), ({"index": []},), ({"index": [[0, 1], [0]]},)],
        (DerivationError, DerivationError, DerivationError, ValueError, ValueError)),
    "tensor_engine.primitives.score_bias:ScoreBias.limit": guards(_score_bias_limit, (True,), [(False,)],
                                                                  LimitRefusal),
    "tensor_engine.primitives.grouped:Grouped.grouped": guards(_grouped, (True,), [(False,)]),
    "tensor_engine.primitives.grouped:Grouped.grouped_conv": guards(_grouped_conv, (True,), [(False,)]),
}


# ---- traced grouped linear maps and short convolutions -----------------------------------------------------------
# case -> (its weight's shape at width w, the input's, the input's layout, the weight read, batched; None: a short
# convolution in place of a grouped linear map)
TRACED = {
    "grouped": (lambda w: (2, w, w), lambda w: (3, 8, w), "BTF", "weight", False),
    "grouped_buffer": (lambda w: (2, w, w), lambda w: (3, 8, w), "BTF", "table", False),
    "grouped_rank4": (lambda w: (2, w, 1, w), lambda w: (3, 8, w), "BTF", "weight", False),
    "grouped_batched": (lambda w: (2, w, w), lambda w: (3, 2, w), "BTF", "weight", True),
    "grouped_fan_in": (lambda w: (2, w, 8), lambda w: (3, w, 8), "BFT", "weight", False),
    "grouped_extra": (lambda w: (2, w, w), lambda w: (3, 8, 2, w), "BTFF", "weight", False),
    "conv": (lambda w: (w, 3), lambda w: (3, 8, w), "BTF", "weight", None),
    "conv_buffer": (lambda w: (w, 3), lambda w: (3, 8, w), "BTF", "table", None),
    "conv_layout": (lambda w: (8, 3), lambda w: (3, w, 8), "BFT", "weight", None),
    "conv_tbf": (lambda w: (w, 3), lambda w: (8, 3, w), "TBF", "weight", None),
    "conv_split": (lambda w: (w // 2, 3), lambda w: (3, 8, 2, w // 2), "BTFF", "weight", None),
}


class _Traced(torch.nn.Module):
    """One `TRACED` case's primitive on its input, then a readout."""

    def __init__(self, width: int, case: str):
        super().__init__()
        weight, shape, _, self.read, self.batched = TRACED[case]
        self.width = width
        self.weight = torch.nn.Parameter(torch.randn(weight(width)) / width)
        self.register_buffer("table", self.weight.detach().clone())
        self.out = torch.nn.Linear(width if self.batched is not None else math.prod(shape(width)[2:]), 3, bias=False)

    def forward(self, x):
        w = getattr(self, self.read)
        if self.batched is None:
            return self.out(short_conv(x, w).flatten(2))
        return self.out(grouped_linear(x, w, batched=self.batched).sum(-2))


def _traced(case: str):
    shape, layout = TRACED[case][1:3]
    return trace(lambda w: _Traced(w, case), lambda m: (torch.randn(shape(m.width)),), (16, 32), {"x": layout},
                 check=False)


class _Scan(torch.nn.Module):
    """A delta-rule read of its inputs; ``fault``: its erase flag differs between builds, or its query is its key
    transposed (one tensor, other axes)."""

    def __init__(self, width: int, fault: str | None):
        super().__init__()
        self.width, self.fault = width, fault

    def forward(self, q, k, v):
        if self.fault == "transposed":
            return delta_rule(k.transpose(1, 2), k, v)
        return delta_rule(q, k, v, erase=self.fault == "differs" and self.width > 2)


def _traced_scan(fault: str | None = None, layout: str = "BTFF"):
    return trace(lambda w: _Scan(w, fault), lambda module: tuple(torch.rand(2, 3, 2, module.width) for _ in range(3)),
                 (2, 4), dict.fromkeys("qkv", layout))


def _surface_axes(extra: bool):
    """`surface._axes` of a shortconv trace's own reads, its output labels one label longer at ``extra``."""
    from tensor_engine.defn import surface, term
    reads = surface._reads(*calls(surface, "_reads", lambda: _traced("conv"))[0][0])
    labels, _ = reads[0]
    return surface._axes(labels + ((term.Label("unread", term.FEATURE),) if extra else ()), reads, "conv")


class _Projected(torch.nn.Module):
    """x -> a fixed linear to four features -> Sinkhorn over them as 2 x 2 (``square``) or over (positions,
    features)."""

    def __init__(self, width: int, square: bool = True):
        super().__init__()
        self.square = square
        self.w = torch.nn.Linear(3, 4)

    def forward(self, x):
        h = self.w(x)
        return sinkhorn(h.view(h.size(0), h.size(1), 2, 2) if self.square else h)


def _trace_projected(square: bool):
    return trace(lambda width: _Projected(width, square), lambda m: (torch.randn(2, 6, 3),), (4, 8), {"x": "BTF"},
                 check=False)


class _Detached(torch.nn.Module):
    """A lookup of token ids, detached after it, or before it at ``ids`` (no traced tensor: ids are not embedded)."""

    def __init__(self, width: int, ids: bool):
        super().__init__()
        self.embed, self.ids = torch.nn.Embedding(8, width), ids

    def forward(self, idx):
        return self.embed(stop_gradient(idx)) if self.ids else stop_gradient(self.embed(idx))


def _traced_detached(ids: bool):
    return trace(lambda w: _Detached(w, ids), lambda module: (torch.randint(0, 8, (2, 3)),), (2, 4), {"idx": "BT"},
                 check=False)


TRACES = {
    "tensor_engine.primitives.grouped:Grouped.trace": guards(_traced, ("grouped",), [
        ("grouped_buffer",), ("grouped_rank4",), ("grouped_batched",), ("grouped_fan_in",), ("grouped_extra",)],
        FrontendError),
    # Sinkhorn now binds its two feature axes through the shared surface.
    "tensor_engine.defn.surface:trace": (*guards(_traced, ("conv",), [("conv_buffer",)], FrontendError),
                                         *guards(_traced_scan, (), [("differs",)], FrontendError),
                                         *guards(_trace_projected, (True,), [(False,)], FrontendError),
                                         *guards(_traced_detached, (False,), [(True,)], FrontendError)),
    "tensor_engine.defn.surface:_reads": (*guards(_traced, ("conv",), [("conv_layout",), ("conv_tbf",)], FrontendError),
                                          *guards(_traced_scan, (), [("transposed",), (None, "BTTF")], FrontendError)),
    "tensor_engine.defn.surface:_axes": guards(_surface_axes, (False,), [(True,)], FrontendError),
    "tensor_engine.defn.surface:_check_param": guards(_traced, ("conv",), [("conv_split",)], FrontendError),
}


# ---- the onset calculator ---------------------------------------------------------------------------------------
@functools.cache
def _derived(model: str, optimizer: str = "ADAM"):
    """The derivation of a zoo model (or of tests.test_tp_reference's ``keys_joined`` graph) under an optimizer."""
    graph = _keys_joined_from_a_zero_part() if model == "keys_joined" else getattr(M, model)()
    return tensor_engine.derive_for(graph, getattr(tensor_engine, optimizer))


def _shifted(d, by: int) -> dict:
    """``d``'s parameter scales with every init and grown part ``by`` powers of width larger."""
    shift = Mono.of(width=by)
    return {p: replace(s, sigma=s.sigma and s.sigma + shift, grown=s.grown and s.grown + shift)
            for p, s in d.scales.items()}


def _forward_at(model: str, by: int = 0):
    d = _derived(model)
    if model == "keys_joined":
        return onset.orders(d, tensor_engine.ADAM)
    return onset._forward_at(d, _shifted(d, by), d.assumptions, set(), set(d.graph.tensors))


def _start(unsettled: bool):
    d = _derived("mlp")
    real = onset.evaluate_with_shares

    def evaluated(*args):
        out = copy.copy(real(*args))
        out.unsettled = ("planted: an unsettled evaluation",) if unsettled else out.unsettled
        return out
    with mock.patch.object(onset, "evaluate_with_shares", evaluated):
        return onset._start(d, d.assumptions)


def _undamped(model: str, sized: bool, core_fault: str | None = None):
    """The undamped orders of an SGD derivation, sized at the peak the search starts from if ``sized``, the core not
    stepping its recurrence (``core_fault`` "unbuilt") or refusing it ("refused")."""
    d = _derived(model, "SGD")
    d.orders_memo.clear()       # the shared derivation's memo would skip the recurrence
    sgd = tensor_engine.SGD
    peak = {p: r.grad for p, r in d.params.items() if r.mu is not None and sgd.sized_by_peak(r.param, r.geometry)}
    def refusing(*_):
        raise core.CoreError("planted refusal")
    stepped = {None: None, "unbuilt": lambda *_: core.UNKNOWN, "refused": refusing}[core_fault]
    with mock.patch.object(core, "time_round", stepped) if stepped else contextlib.nullcontext():
        return onset.orders(d, sgd, damping=False, **({"peak": peak} if sized else {}))


def _aligned_only():
    """`_recurrence` refusing its unaligned bracket."""
    real = onset._recurrence

    def refusing(derivation, optimizer, damping, start, peak, aligned):
        if not aligned:
            raise onset.InvalidState("planted refusal")
        return real(derivation, optimizer, damping, start, peak, aligned)
    return refusing


def _peak(fault: str | None):
    """`peak_gradients` of mlp under SGD, its recurrence over-stepping with no gradient, refusing its unaligned
    bracket or over-stepping every round or only the first (``fault``)."""
    d = _derived("mlp", "SGD")
    d.orders_memo.clear()
    real, rounds = onset.orders, itertools.count()

    def over_stepping(derivation, optimizer, damping=True, reading=None, peak=None):
        if fault == "once" and next(rounds):
            return real(derivation, optimizer, damping, reading, peak)
        grown = {} if fault == "no gradient" else {p: g + Mono.of(width=1) for p, g in peak.items()}
        raise onset.Overstep(grown, "planted over-step")
    patched = {None: (), "no gradient": ("orders", over_stepping), "every round": ("orders", over_stepping),
               "once": ("orders", over_stepping), "refused": ("_recurrence", _aligned_only())}[fault]
    with mock.patch.object(onset, *patched) if patched else contextlib.nullcontext():
        return onset.peak_gradients(d, tensor_engine.SGD)


def _boxed_state(box: str, at: int = 1):
    """The aligned recurrence on Model C (`tests.test_interval_upper`) whose interval states diverge through ``box``'s
    box from the ``at``-th on while it is kept (its norm input M's is, and is dropped), or always if it never was; the
    boxes each state read."""
    real, lows = onset.state, []

    def state(*args, low=None, **kwargs):
        if low is not None:
            lows.append(set(low))
            if box not in lows[0] or box in low and len(lows) >= at:
                raise solve.BoxDiverges("planted", frozenset({box}))
        return real(*args, low=low, **kwargs)
    d = model_c(gain=True)
    peak = onset.peak_gradients(d, tensor_engine.SGD)
    d.orders_memo.clear()       # else the run at that peak is a memo hit
    with mock.patch.object(onset, "state", state), mock.patch.object(onset, "_recurrence", _aligned_only()):
        onset.orders(d, tensor_engine.SGD, damping=False, peak=peak)
    return lows


def _dropped_last():
    """`_boxed_state` with M's box diverging at the recurrence's last state, so the last `boxed_state` call drops it."""
    lows = _boxed_state("M", len(_boxed_state("M", sys.maxsize)))
    assert "M" in lows[0] and "M" not in lows[-1], lows


_ORDERS = onset.Orders([{"W": Mono()}], [{}], [{}], [{}], {}, ())
_TINY, _SMALL = (1e-300,) * 4, (1e-152,) * 4

ONSET = {
    "tensor_engine.onset:Orders.at": guards(_ORDERS.at, ("grad", "W", 1), [("grad", "W", 0)]),
    "tensor_engine.onset:_recurrence.<locals>.boxed_state": (
        Plant(lambda: _boxed_state("no such box"), _dropped_last, raises=solve.BoxDiverges),),
    "tensor_engine.onset:zero_params": guards(lambda zero: onset.zero_params(M.mlp(), zero), ((),), [(("nope",),)]),
    "tensor_engine.onset:_linearized_log_increment": guards(onset.linearized_log_growth_factor, (1.0,) * 4, [
        (0.0, 1.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0), (1.0, 1.0, 1.0, -1.0)]),
    "tensor_engine.onset:linearized_log_growth_factor": guards(onset.linearized_log_growth_factor, (1.0,) * 4,
                                                                [_TINY]),
    "tensor_engine.onset:linearized_logarithmic_onset": guards(onset.linearized_logarithmic_onset, (1.0,) * 5, [
        (0.0, 1.0, 1.0, 1.0, 1.0), (1e308, *_SMALL)]),
    # clean: a max whose first term vanishes with z1 and whose second has no zeta
    "tensor_engine.onset:_vanishing": guards(
        lambda v: onset._vanishing(v, {"z1", "z2"}), (Mono.of(z1=-1, width=2).max(Mono.of(depth=1)),), [
            (Mono.of(z1=-1, z2=1),), (Mono.of(z1=1),)], onset.NoLimit),
    "tensor_engine.onset:_forward_at": guards(_forward_at, ("prenorm_mlp_stack",), [
        ("prenorm_mlp_stack", 3), ("keys_joined",)], (onset.InvalidState, onset.NoLimit)),
    "tensor_engine.onset:_start": guards(_start, (False,), [(True,)], onset.Unsettled),
    "tensor_engine.onset:_recurrence": guards(_undamped, ("mlp", False),
                                              [("two_stage_stack", True), ("mlp", False, "unbuilt"), ("mlp", False, "refused")],
                                              (onset.Overstep, DerivationError, DerivationError)),
    "tensor_engine.onset:peak_gradients": guards(_peak, ("once",), [("no gradient",), ("refused",), ("every round",)],
                                                 DerivationError),
}


# ---- the parametric solver's envelope ---------------------------------------------------------------------------
def _envelope(*regions):
    """`atlas_envelope` of mu over (positions, width), each region (`ParameterRegion` arguments, its optimum's affine
    form in (positions, width) or None: infeasible)."""
    found = tuple(InfeasibleCertificate(ParameterRegion(**region), {}) if form is None else
                  RegionalCertificate(ParameterRegion(**region), (form,), (), ()) for region, form in regions)
    family = ParametricFamily(("mu",), ("positions", "width"), (), (), ())
    return atlas_envelope(family, ParametricAtlas(found, None), 0)


def _form(const, positions, width):
    return Fraction(const), (Fraction(positions), Fraction(width))


_ORTHANT = (_form(0, 1, 0), _form(0, 0, 1))
_BELOW = {"nonnegative": _ORTHANT, "positive": (_form(0, -1, 1),)}       # positions < width
_ABOVE = {"nonnegative": _ORTHANT, "positive": (_form(0, 1, -1),)}

PARAMETRIC = {
    "tensor_engine.parametric_verify:atlas_envelope": guards(
        _envelope, ((_BELOW, _form(0, 1, 0)), (_ABOVE, _form(0, 0, 1))), [
            ((_BELOW, None),), ((_BELOW, _form(1, 0, 0)),), ((_BELOW, _form(0, 1, 0)), (_ABOVE, _form(0, 0, 2)))],
        DerivationError),
}


# ---- the solver's LP: rows, bounds and certificates ------------------------------------------------------------
A, B = Var("mu", "a"), Var("mu", "b")


def _row(coefs: dict, bound) -> tuple:
    """``sum coef v <= bound`` (log-width units) as a solver row."""
    return Affine(Mono.of(width=-bound), tuple((v, Fraction(c)) for v, c in coefs.items())), "row"


def _either(*alternatives, why="either"):
    return witnessed("non_lazy", tuple(_row(*a)[0] for a in alternatives), why)


BOX = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]      # 0 <= a, b <= 1
_EITHER = _either(({A: 1}, 0), ({B: 1}, 0))                                       # a <= 0 or b <= 0
EMPTY = [_row({A: 1}, 0), _row({A: -1}, -1)]                                     # a <= 0 and a >= 1
ROUNDED = [_row({A: 1}, 1), _row({A: -1}, -1 - Fraction(1, 2**60))]     # a <= 1, a >= 1 + 2^-60: feasible in floats


def _context_lp(**fields):
    ctx = solve._LPContext(tensor_engine.Assumptions(), {})
    for name, value in fields.items():
        setattr(ctx, name, value)
    return ctx


def _bound_twice(times: int):
    ctx = _context_lp()
    return [solve._bound_var(ctx, [Affine(Mono())], Var("F", "x"), "x is bounded") for _ in range(times)][-1]


@functools.cache
def _attainment(model: str) -> tuple:
    """`_unattained_divisors`' arguments in the derivation of zoo ``model`` under Adam."""
    return calls(solve, "_unattained_divisors",
                 lambda: tensor_engine.derive_for(getattr(M, model)(), tensor_engine.ADAM))[-1][0]


def _unattained(term=None, model: str = "prenorm_mlp_stack"):
    """`_unattained_divisors` as ``model``'s derivation calls it (the stack's records alternatives, mlp's none); with
    ``term`` (built from the derivation and its last op's output), that output's one alternative."""
    d, divided, alternatives = _attainment(model)
    out = d.graph.ops[-1].output
    return solve._unattained_divisors(d, divided, alternatives if term is None else
                                      {**alternatives, out: [(term(d, out), True)]})


def _zero_sigma(d, out):
    return Affine.var(Var("sigma", next(p for p, r in d.params.items() if r.sigma is None)))


def _present_sigma(d, out):
    """A term reading a parameter's init that reproduces ``out``'s forward scale."""
    name, r = next((p, r) for p, r in d.params.items() if r.sigma is not None)
    return Affine(d.forward[out.name] + r.sigma * -1, ((Var("sigma", name), Fraction(1)),))


def _branches(rows, order, pinned, desiderata, result, patches=()):
    with contextlib.ExitStack() as stack:
        _patched(stack, patches)
        return solve._certify_branches(rows, [A, B], order, "width", pinned, desiderata, result)


def _within_cases(limit: int):
    with mock.patch.object(solve, "MAX_CASES", limit):
        return _branches(BOX, [A, B], {}, (_EITHER,), {A: 1, B: 0})


def _empty_branch(corrupt: bool):
    """A certified split one of whose branches is empty, its witness emptied if ``corrupt``."""
    rows = [_row({A: 1}, 1), _row({A: -1}, 0)]
    either = _either(({A: 1}, 0), ({A: -1}, -5))
    witness = solve.infeasibility_witness
    with mock.patch.object(solve, "infeasibility_witness", lambda *a: {} if corrupt else witness(*a)):
        return solve._certify_branches(rows, [A], [A], "width", {}, (either,), {A: 0})


def _patched(stack: contextlib.ExitStack, patches) -> None:
    """Enter each (name, value) patch of the solver's (a dotted name: of that engine module, or of a class in it)."""
    for name, value in patches:
        *owner, attribute = name.split(".")
        found = importlib.import_module(f"tensor_engine.{owner[0]}") if owner else solve
        for part in owner[1:]:
            found = getattr(found, part)
        stack.enter_context(mock.patch.object(found, attribute, value))


def _lp(rows, order=(A,), patches=(), certify: bool = False):
    """`_lexicographic_solve` of ``rows`` over (a, b) with ``patches`` (`_patched`)."""
    with contextlib.ExitStack() as stack:
        _patched(stack, patches)
        token = solve._solve_certificates.set([] if certify else None)
        stack.callback(solve._solve_certificates.reset, token)
        return solve._lexicographic_solve(rows, [A, B], list(order), "width", {})


def _point_off(real):
    """`rational_point` moved off the rows it attains."""
    return lambda *args: [x + 1 for x in real(*args)]


def _infeasible_again():
    """The second solve of infeasible rows in one memo (the first's status remembered)."""
    token = solve._solve_memo.set({})
    try:
        with contextlib.suppress(solve.Infeasible):
            solve._lexicographic_solve(EMPTY, [A, B], [A], "width", {})
        return solve._lexicographic_solve(EMPTY, [A, B], [A], "width", {})
    finally:
        solve._solve_memo.reset(token)


def _axis(desiderata, patches=()):
    """`_solve_axis_unlogged` certifying, with ``patches`` (`_patched`)."""
    with contextlib.ExitStack() as stack:
        _patched(stack, patches)
        for var in (solve._solve_certificates, solve._branch_requests):
            stack.callback(var.reset, var.set([]))
        return solve._solve_axis_unlogged(BOX, [A, B], [A, B], "width", {}, desiderata)


def _lexmax_off(*args, **kwargs):
    """The solver's maximum with its certificate's point moved off it."""
    solution = solve._lexicographic_solve(*args, **kwargs)
    certificates = solve._solve_certificates.get()
    certificates[-1].point = [x + 1 for x in certificates[-1].point]
    return solution


def _cone(const):
    return solve._cone_family([A], [A], [(Affine(const, ((A, Fraction(1)),)), "row")], [], ["width"], lambda w: {})


def _conflict(elements, patches=()):
    with contextlib.ExitStack() as stack:
        _patched(stack, patches)
        return solve._minimal_conflict(elements, 1, {})


_CONFLICT = [[({0: Fraction(1)}, Fraction(0))], [({0: Fraction(-1)}, Fraction(-1))]]     # x <= 0, x >= 1
_POINT = [[({0: Fraction(1)}, Fraction(0))]]
# x <= 1, x >= 1 + 2^-60: feasible in floats
_ROUNDED_CONFLICT = [[({0: Fraction(1)}, Fraction(1))], [({0: Fraction(-1)}, -1 - Fraction(1, 2**60))]]


def _witnessing(real):
    """`_refute` claiming every inexact refutation, its exact one left to ``real``."""
    def refute(elements, subset, n, pins, cores, exact=False):
        return real(elements, subset, n, pins, cores, exact) if exact else (set(subset), None)
    return refute


def _feasible_piece(piece):
    """`_refute` finding ``piece`` feasible for every subset but the whole."""
    real = solve._refute

    def refute(elements, subset, n, pins, cores, exact=False):
        return real(elements, subset, n, pins, cores, exact) if len(subset) == len(elements) else (None, piece)
    return refute


LP = {
    "tensor_engine.solve:_LPContext.read_values": guards(
        lambda kind: _context_lp().read_values(-Affine.var(Var(kind, "x"))), ("F",), [("S",)], DerivationError),
    "tensor_engine.solve:_LPContext.regime": guards(
        lambda index: _context_lp(operands=(None,)).regime(index, "scale", False, Mono()), (0,), [(1,)], EngineBug),
    "tensor_engine.solve:_bound": guards(solve._bound, (Var("mu", "x"),), [(Var("Q", "x"),)]),
    "tensor_engine.solve:_bound_var": guards(_bound_twice, (1,), [(2,)], EngineBug),
    "tensor_engine.solve:_forward_paths": guards(
        lambda owner: solve._forward_paths(M.mlp().ops[0], [Affine.var(Var("F", owner))], {M.mlp().tensors["x"]: [
            Affine(Mono())]}), ("x",), [("nowhere",)], EngineBug),
    "tensor_engine.solve:_require_result_coordinates": guards(
        lambda result: solve._require_result_coordinates(result, [A], {B: 0}, "width"), ({A: 0, B: 0},), [({A: 0},)],
        solve.CertificateValidationError),
    "tensor_engine.solve:_unattained_divisors": guards(_unattained, (), [
        (lambda d, out: Affine(Mono.of(width=7)),)], EngineBug),
    "tensor_engine.solve:_unattained_divisors.<locals>.value": guards(_unattained, (_present_sigma, "mlp"), [
        (_zero_sigma, "mlp"), (lambda d, out: Affine.var(Var("Q", out.name)),)], EngineBug),
    "tensor_engine.solve:_certify_branches": guards(_branches, (BOX, [A, B], {}, (_EITHER,), {A: 1, B: 0}), [
        (BOX, [A], {B: 0}, (_EITHER,), {A: 1, B: 1}),
        (BOX, [A, B], {}, (_EITHER,), {A: 0, B: 0}),
        (EMPTY, [A, B], {}, (_EITHER,), {A: 0, B: 0}),
        (BOX, [A, B], {}, (_EITHER,), {A: 0, B: 0}, [("verify_certificate", lambda *a, **k: [])])],
        solve.CertificateValidationError),
    "tensor_engine.solve:_certify_branches.<locals>.certify": (
        Plant(lambda: _within_cases(0), lambda: _within_cases(10), raises=solve.CaseSplitLimitError),
        # clean: unbounded until the split bounds a
        Plant(lambda: _branches([], [A], {}, (), None),
              lambda: _branches([_row({A: -1}, 0)], [A], {}, (_either(({A: 1}, 0), ({A: 1}, 1)),), {A: 1}),
              raises=solve.Unbounded)),
    "tensor_engine.solve:_certify_branches.<locals>.empty_certificate": guards(_empty_branch, (False,), [(True,)],
                                                                               solve.CertificateValidationError),
    "tensor_engine.solve:_lexicographic_solve": (
        Plant(_infeasible_again, lambda: _lp(BOX), raises=solve.Infeasible),
        *guards(_lp, (BOX, (A,), (), True), [
            (BOX, (A,), [("rational_point", raiser(Inexact("planted")))], True),
            (BOX, (A,), [("rational_point", _point_off(solve.rational_point))], True)],
            solve.CertificateValidationError),
        *guards(_lp, (BOX, (A, B)), [
        ([], (A,)), ([], (A,), [("recession", raiser(Inexact("planted")))]), (EMPTY,),
        (BOX, (A,), [("exact_dual", raiser(ValueError("planted")))]), (EMPTY, ()), (ROUNDED,)],
        (solve.Unbounded, solve.CertificateValidationError, solve.Infeasible, solve.CertificateValidationError,
         solve.Infeasible, solve.Infeasible))),
    "tensor_engine.solve:_solve_axis_unlogged.<locals>.run": guards(_axis, ((_EITHER,),), [
        ((_EITHER,), [("desiderata.MAX_CASES", 0)]), ((_either(({A: 1}, -1), ({A: -1}, -2)),),),
        ((), [("_lexicographic_max", _lexmax_off)])],
        (solve.CaseSplitLimitError, solve.Infeasible, solve.CertificateValidationError)),
    "tensor_engine.solve:_cone_family.<locals>.parametric_row": guards(_cone, (Mono(),), [(Fraction(1),)], EngineBug),
    "tensor_engine.solve:_minimal_conflict": guards(_conflict, (_CONFLICT,), [
        (_POINT,), (_POINT, [("_refute", _witnessing(solve._refute))])]),
    "tensor_engine.solve:_minimal_conflict.<locals>.needed": guards(_conflict, (_CONFLICT,), [
        (_CONFLICT, [("_refute", _feasible_piece(_CONFLICT[0] + _CONFLICT[1]))]),
        (_CONFLICT, [("_refute", _feasible_piece(_CONFLICT[0])), ("rational_point", raiser(ValueError("planted")))])]),
    "tensor_engine.solve:_named_conflict": guards(
        lambda rows: solve._named_conflict(rows, [A, B], "width", {}, (), "planted"), (EMPTY,), [(BOX,)],
        solve.CertificateValidationError),
    "tensor_engine.solve:_refute.<locals>.refute": (
        *guards(_conflict, (_CONFLICT,), [
            (_CONFLICT, [("MAX_CASES", 0)]),
            (_CONFLICT, [("farkas_support", lambda *a: None),
                         ("infeasibility_witness", raiser(FeasibleRows("planted")))])],
            (solve.CaseSplitLimitError, ValueError)),
        *guards(_conflict, (_ROUNDED_CONFLICT,), [(_POINT, [("rational_point", raiser(Inexact("planted")))])])),
}


# ---- the solver's derivation and evaluation ---------------------------------------------------------------------
def _derive(graph, patches=(), options=None):
    """``graph`` (a graph, or the name of one of `GRAPHS` or of a zoo model) derived under Adam with ``options`` and
    ``patches`` (`_patched`)."""
    if isinstance(graph, str):
        graph = (GRAPHS[graph] if graph in GRAPHS else getattr(M, graph))()
    with contextlib.ExitStack() as stack:
        _patched(stack, patches)
        return tensor_engine.derive_for(graph, tensor_engine.ADAM, **options or {})


def _lossless():
    g = Graph()
    g.linear(g.input("x", g.dim("d", width=1), encoding="dense"), g.dim("out"), "W")
    return g


def _temperature():
    """CLIP's paired towers with a learned log-temperature (a parameter of fixed initial constant)."""
    return copy.deepcopy(_traced_clip())


@functools.cache
def _traced_clip():
    return clip(False)[1].graph


def _unit_sum():
    """mlp's two hidden branches added, the sum required exactly unit scale (a max of two terms)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    total = g.add(g.linear(h, d, "W_a"), g.linear(h, d, "W_b"), "total")
    g.require_unit(total)
    g.loss(g.linear(total, g.dim("out"), "W_out"))
    return g


def _split_unit():
    """A unit stream one of whose write's forward terms is unit (`tests.test_depth_tied`)."""
    g = _split_write("injected")
    g.require_unit(g.tensors["res"])
    return g


def _changing(start=0):
    """A function returning a new value on every call (a fixed point never reached)."""
    count = itertools.count(start)
    return lambda *args, **kwargs: {"planted": Mono.of(width=next(count))}


def _minimum_added(real):
    """`_delta_terms` that adds an exact minimum of its own in a scratch build (one reading exact scales)."""
    def terms(op, xs, change, live, frozen, ctx):
        out = real(op, xs, change, live, frozen, ctx)
        if getattr(ctx, "exact", None):
            ctx.minimums[("planted", op.output.name)] = Affine(Mono())
        return out
    return terms


def _pretrained(kind: str):
    """A two-layer graph with its middle weight (``kind`` "weight") or a free multiplier ("multiplier") pretrained,
    or the weight cut from the loss by a stop-gradient ("cut")."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "W_in")
    h = g.stop_gradient(h, "cut") if kind == "cut" else h
    h = g.linear(h, d, "W")
    if kind == "multiplier":
        h = g.scale(h, None, "s")
    g.loss(g.linear(h, d, "W_out"), CROSS_ENTROPY)
    g.freeze("s" if kind == "multiplier" else "W_in" if kind == "cut" else "W", pretrained=True)
    return g


def _derive_pretrained(kind: str, patches=()):
    return _derive(_pretrained(kind), patches)


def _derive_with(patches=(), floated: bool = False):
    """`_derive_with` of mlp (its shares given) with ``patches``; every init floated if ``floated``."""
    graph = M.mlp()
    a = solve.resolve_assumptions(graph, tensor_engine.Assumptions(propagation=Propagation()))
    real = solve._solve

    def floating(*args, **kwargs):
        out = real(*args, **kwargs)
        out.floated_inits = tuple(graph.params) if floated else out.floated_inits
        return out
    with contextlib.ExitStack() as stack:
        _patched(stack, [*patches, ("_solve", floating)])
        stack.enter_context(rule_memo.scope())
        return solve._derive_with(graph, a, (), None, a, {}, True, False)


def _starts_moving(real):
    """`_grown_starts` naming a new stream on every call after the first two."""
    count = itertools.count()
    return lambda graph, d: real(graph, d) if next(count) < 2 else (f"planted{next(count)}",)


def _coupled(real):
    """`derive` whose every update and multiplier is a max over two axes (rules coupling them)."""
    coupled = Mono.of(width=1).max(Mono.of(depth=1))

    def derive(*args, **kwargs):
        d = copy.copy(real(*args, **kwargs))
        d.params = {name: replace(r, mu=r.mu and coupled) for name, r in d.params.items()}
        d.factors = dict.fromkeys(d.factors, coupled)
        return d
    return derive


def _admitted(residual: bool = True, init=None):
    """A stream whose post-norm map follows a residual update (or none), derived under ``init``."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "res", scale=Mono()) if residual else h
    g.loss(g.linear(g.stream_map(h, g.norm(h, "ln", kind="layer"), "map"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return tensor_engine.derive_for(g, tensor_engine.ADAM, init=init)


_FAILED_CHECK = ("_verify_sampled_rules", raiser(solve.CertificateValidationError("planted")))

DERIVE = {
    "tensor_engine.solve:_derive_with": (*guards(_derive, ("temperature",), [
        ("lossless",), ("mlp", (), {"init": {"nope": "zero"}}),
        ("temperature", (), {"init": {"logit_scale": "zero"}}),
        ("temperature", (), {"init": {"logit_scale": Mono.of(width=1)}}),
        ("temperature", [("_pretraining", lambda *a: {"logit_scale": (Mono.of(width=1), None)})]),
        ("mlp", [("_known", lambda graph, d: {}), ("_trained_stream_reads", _changing())]),
        ("mlp", [("_grown_starts", _starts_moving(solve._grown_starts))]),
        ("mlp", [("_known", _changing())])], DerivationError),
        *guards(_derive_with, (), [([_FAILED_CHECK],), ([_FAILED_CHECK], True)],
                (solve.CertificateValidationError, solve._UnverifiedInits))),
    "tensor_engine.solve:_build_rows": (
        *guards(_derive, ("split_write",), [("unit_sum",)], DerivationError),
        *guards(_derive, ("mlp",), [
            ("mlp", [("_delta_terms", _minimum_added(solve._delta_terms))]),
            ("mlp", [("_binding_reads", lambda ctx: [Var("F", "planted")])])], (AssertionError, EngineBug))),
    "tensor_engine.solve:_check_admitted": guards(_admitted, (), [(False,), (True, {"ln": "zero"})],
                                                  DerivationError),
    "tensor_engine.solve:_pretraining": (
        *guards(_derive_pretrained, ("weight",), [("cut",), ("weight", [("derive", _coupled(solve.derive))])],
                DerivationError),
        *guards(_derive_pretrained, ("multiplier",), [("multiplier", [("derive", _coupled(solve.derive))])],
                DerivationError)),
}


def _resolved_assumptions(graph, **fields):
    return solve.resolve_assumptions(graph, tensor_engine.Assumptions(**fields))


def _resolved_with_core(graph, fields, built):
    with mock.patch.object(solve, "core_available", lambda: built):
        return _resolved_assumptions(graph, **fields)


def _dense_values() -> tensor_engine.Graph:
    """Attention over values of a dense input of their own: odd under its sign flip, an average not read coherent."""
    g = tensor_engine.Graph(seq=Mono.of(seq=1))
    d, hd = g.dim("d", width=1), g.dim("hd")
    x = g.linear(g.input("tokens", g.dim("vocab")), d, "embed")
    q, k = (g.linear(x, (hd,), f"W_{c}") for c in "qk")
    v = g.linear(g.input("y", d, encoding="dense"), (hd,), "W_v")
    g.loss(g.linear(g.attend(g.softmax(g.contract(q, k, over=hd, name="scores"), "probs"), v, "attn"), g.dim("out"),
                    "head"))
    return g


def _along(foreign: bool):
    """`_along_assumptions` of mlp onto itself, its sums coherent at init including another graph's tensor if
    ``foreign``."""
    graph = M.mlp()
    coherent = ((M.mlp().tensors["h0"] if foreign else graph.tensors["h0"], ("hidden",)),)
    return solve._along_assumptions(tensor_engine.Assumptions(init_coherent=coherent), {}, graph, graph)


def _cut(zero: bool, added: bool = False):
    """A width map behind a stop-gradient (zero at init if ``zero``), or a zero bias if ``added``, added to a trained
    one."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.stop_gradient(g.bias(x, "b", param_name="b") if added else g.linear(x, d, "W_a", zero_init=zero), "cut")
    g.loss(g.linear(g.add(h, g.linear(g.input("y", d, encoding="dense"), d, "W_y"), "s"), d, "W_out"))
    return solve.unstepped_graph(g, {"b": "zero"} if added else None)


def _role_terms(count: int):
    d = _derived("mlp")
    op = d.graph.ops[0]
    return solve._role_terms(op, d.scales[op.param.name], d.assumptions, {}, count, None, None)


def _settled(unsettled: tuple):
    d = copy.copy(_derived("mlp"))
    d.unsettled = unsettled
    return solve._settled(d, False)


def _free_scale():
    """A width map scaled by a free multiplier, then a readout: the graph and its derivation under Adam."""
    g = Graph()
    d = g.dim("d", width=1)
    g.loss(g.linear(g.scale(g.linear(g.input("x", d, encoding="dense"), d, "W"), None, "s"), g.dim("out"), "W_out"))
    return g, tensor_engine.derive_for(g, tensor_engine.ADAM)


def _evaluation(given: bool):
    g, d = _free_scale()
    return solve.evaluate(g, d.scales, factors=d.evaluated_factors if given else None)


def _alternating(stream: str):
    """`_grown_starts` alternating between none and ``stream``: the starts never settle."""
    count = itertools.count()
    return lambda graph, d: () if next(count) % 2 else (stream,)


def _evaluate(patches=()):
    d = _derived("prenorm_mlp_stack")
    with contextlib.ExitStack() as stack:
        _patched(stack, patches)
        return solve.evaluate(d.graph, d.scales, factors=d.evaluated_factors)


def _state(by: int, unread: bool = False):
    """`solve.state` of the deep transformer shifted ``by``; with ``unread``, an earliest layer giving no reading."""
    d = _derived("deep_transformer")
    with mock.patch.object(solve, "_read_earliest", lambda *args: ({}, {}, ("planted",))) if unread else \
            contextlib.nullcontext():
        return solve.state(d, _shifted(d, by), d.assumptions)


def _swept(field: str):
    """`_sweep` whose context reports one more ``field`` entry (an unsettled stream, or an issue)."""
    real = solve._sweep

    def sweep(*args, **kwargs):
        out = real(*args, **kwargs)
        getattr(out[0], field).append("planted")
        return out
    return sweep


def _path_change(patches=()):
    d = _derived("mlp")
    with contextlib.ExitStack() as stack:
        _patched(stack, patches)
        return solve.path_change(d, "W_in", [])


def _evaluate_returned(refuse: bool, returned=Mono()):
    """`_evaluate_returned` of mlp's derivation, W_in's init a coupled rule returned at ``returned`` times its per-axis
    product, its evaluation outgrowing the scale cap."""
    d = copy.copy(_derived("mlp"))
    d.params = {name: replace(r, sigma=r.sigma + returned) if name == "W_in" else replace(r)
                for name, r in d.params.items()}
    d.coupled = {"sigma[W_in]": Verdict(Checked.SAMPLED, ("W_in",), "planted")}
    d.joint_optimality_unchecked = list(d.joint_optimality_unchecked)
    with mock.patch.object(solve, "_evaluated", raiser(ScaleTooComplex("planted"))):
        return solve._evaluate_returned(d.graph, d, refuse)


_DECAY, _ACROSS = {"sinkhorn_defect_decay": Mono.of(width="1/2")}, {"across_overlaps": (("attn", Mono()),)}

EVALUATE = {
    "tensor_engine.solve:_fill_derived": (
        *guards(_resolved_with_core, (M.multi_stream(), _DECAY, True), [
            (M.multi_stream(), {"sinkhorn_defect_decay": Mono.of(bogus=1)}, True), (M.mlp(), _DECAY, True)],
            DerivationError),
        *guards(_resolved_with_core, (M.attention_block(), _ACROSS, True), [(_dense_values(), _ACROSS, True)],
                DerivationError),
        *guards(_resolved_with_core, (M.attention_block(), {"across_overlaps": (), "mean_collisions": ()}, False), [
            (M.attention_block(), {}, False)], DerivationError)),
    "tensor_engine.solve:_along_assumptions": guards(_along, (False,), [(True,)], DerivationError),
    "tensor_engine.solve:unstepped_graph": guards(_cut, (True, True), [(True,)], DerivationError),
    "tensor_engine.solve:_role_terms": guards(_role_terms, (1,), [(9,)], EngineBug),
    "tensor_engine.solve:_settled": guards(_settled, ((),), [(("planted",),)], solve.Unsettled),
    "tensor_engine.solve:_evaluation": guards(_evaluation, (True,), [(False,)], DerivationError),
    "tensor_engine.solve:_evaluate": guards(_evaluate, (), [([("_grown_starts", _alternating("stream"))],)],
                                            DerivationError),
    "tensor_engine.solve:state": guards(_state, (0,), [(3,), (0, True)], solve.InvalidState),
    "tensor_engine.solve:path_change": guards(_path_change, (), [
        ([("_sweep", _swept("unsettled"))],), ([("_sweep", _swept("issues"))],)], DerivationError),
    "tensor_engine.solve:_evaluate_returned": guards(_evaluate_returned, (False,), [
        (True,), (False, Mono.of(width=-1))], (solve._UnverifiedInits, DerivationError)),
}


# ---- the solver's fixed points and its order's solves -----------------------------------------------------------
# Incomparable envelopes, both valid shares on every ray.
_E1, _E2 = Mono.of(width=-1).max(Mono.of(depth=-2)), Mono.of(width=-2).max(Mono.of(depth=-1))


def _unverified_share():
    with mock.patch.object(core, "_LIB", None):
        return Propagation(default=_E1)


def _share_steps(turns: tuple, fails: int | None = None):
    """`_derived_propagation` of steps re-reading mlp's derivation (its inits floated) at their shares of its readout's
    change: the default shares imply the first of ``turns``, those two each other, any other shares themselves; the
    step outgrows the scale cap at the default shares (``fails`` 0) or at the first of ``turns`` (1)."""
    d, default = _derived("mlp"), Propagation()
    one, two = (Propagation((("W_out", share),)) for share in turns)
    implied = {default: one, one: two, two: one}
    refused = None if fails is None else (default, one)[fails]

    def step(a):
        if a.propagation == refused:
            raise ScaleTooComplex("planted")
        out = copy.copy(d)
        out.assumptions = a
        return out
    return solve._derived_propagation(tensor_engine.Assumptions(), step, default, floated=lambda d: True,
                                      implied=lambda result: implied.get(at := result.assumptions.propagation, at))


_MONOS = Mono.of(width=-1), Mono.of(width=-2)
_STREAMS = {"s": {"c": Mono.of(width=1)}}


def _sweep_to(mapped=None, certified: bool = True, error=None):
    """A sweep (`_least_fixed_point`'s) raising ``error``, else mapping every state to ``mapped`` (default: itself),
    certified or not."""
    def sweep(state, checking):
        if error is not None:
            raise error
        return types.SimpleNamespace(certified_map=certified), state if mapped is None else mapped
    return sweep


def _least(**sweep):
    return solve._least_fixed_point(_sweep_to(**sweep), _STREAMS, {("s", "c")})


def _solve_rows(graph="mlp", patches=(), options=None):
    return _derive(graph, patches, options)


def _imposed():
    return _additive_branch_graph()


def _choices_with(exchanges):
    """`_order_choices` fixing ``exchanges`` (rows) besides its own."""
    real = solve._order_choices

    def choices(*args, **kwargs):
        found = real(*args, **kwargs)
        found.exchanges = [*found.exchanges, *exchanges]
        return found
    return choices


def _probing(real):
    """`_order_choices` probing every variable of the order on its first axis first."""
    def choices(graph, segments, order, axes, values, probe, *rest):
        probe(list(order), axes[0], {})
        return real(graph, segments, order, axes, values, probe, *rest)
    return choices


def _failing_probes(real, error: type[Exception]):
    """`_solve_axis` raising ``error`` in a probe's solve over the desiderata."""
    def solved(*args):
        if solve.probing.get() and any(item.family in DESIDERATA for item in args[5]):
            raise error("planted")
        return real(*args)
    return solved


_DROPOUT_INITS = {"W_out": Mono.of(width="-1/2"), "W_h1": Mono.of(width="-1/2")}
_NO_ROW = (Affine(Mono.of(width=-1)), "planted: always met")
_EMPTY_ROW = (Affine(Mono.of(width=1)), "planted: never met")

FIXED_POINTS = {
    "tensor_engine.assumptions:Propagation.__post_init__": (
        Plant(lambda: Propagation(default=Mono.of(width=1)), lambda: Propagation(default=_E1),
              raises=ValueError, core=True),
        Plant(_unverified_share, lambda: Propagation(default=_E1), raises=ValueError, core=True)),
    "tensor_engine.solve:_derived_propagation.<locals>.iterate": (
        Plant(lambda: _share_steps(_MONOS, 0), lambda: _share_steps(_MONOS, 1), raises=ScaleTooComplex),
        Plant(lambda: _share_steps((_E1, _E2)), lambda: _share_steps(_MONOS), raises=solve._UnverifiedInits)),
    "tensor_engine.solve:_least_fixed_point": guards(lambda fields: _least(**fields), ({},), [
        ({"certified": False},), ({"mapped": {"s": {"c": None}}},), ({"mapped": {"s": {"c": Mono()}}},),
        ({"error": solve.CertificateValidationError("planted")},),
        ({"error": NotUniform("planted")},), ({"error": DerivationError("planted")},)],
        (Unsolved, Unsolved, Unsolved, solve.CertificateValidationError, NotUniform, Unsolved)),
    "tensor_engine.solve:_solve_rows.<locals>.attempt": (
        *guards(_solve_rows, ("mlp",), [
            ("mlp", [("_solve_axis", raiser(solve.CertificateValidationError("planted")))])],
            solve.CertificateValidationError),
        # clean: the enforced solve fails and the order's point is kept
        *guards(_solve_rows, ("dropout_mlp", [("desiderata.MAX_CASES", 0)], {"init": _DROPOUT_INITS}), [
            ("imposed", (), {"init": {"A": Mono.of(depth=1)}}),
            ("mlp", [("_solve_axis", raiser(solve.Infeasible("planted")))])], (DerivationError, solve.Infeasible))),
    "tensor_engine.solve:_solve_rows.<locals>.settle": guards(_solve_rows, ("mlp",), [
        ("mlp", [("MAX_FIXED_POINT_ITERATIONS", 1), ("_violates", lambda *a: ("planted",))])], DerivationError),
    "tensor_engine.solve:_solve_rows.<locals>.probe": guards(_solve_rows, (
        "mlp", [("_solve_axis", _failing_probes(solve._solve_axis, solve.Infeasible)),
                ("_order_choices", _probing(solve._order_choices))]), [
        ("mlp", [("_solve_axis", _failing_probes(solve._solve_axis, solve.CaseSplitLimitError)),
                 ("_order_choices", _probing(solve._order_choices))])], solve.OrderUnchecked),
    "tensor_engine.solve:_solve_rows.<locals>.resolved": guards(_solve_rows, (
        "mlp", [("_order_choices", _choices_with([_NO_ROW])), ("_is_exchange", lambda *a: True)]), [
        ("mlp", [("_order_choices", _choices_with([_EMPTY_ROW]))])], DerivationError),
    "tensor_engine.solve:_solve_rows": guards(_solve_rows, ("mlp", [("_order_choices", _choices_with([_NO_ROW]))]), [
        ("mlp", [("_order_choices", _choices_with([_NO_ROW])), ("_is_exchange", lambda *a: False)]),
        ("mlp", [("_order_choices", _choices_with([_NO_ROW])), ("_is_exchange", lambda *a: True),
                 ("rescaling.Rescalings.moves_stream", lambda self, moved: True)])], EngineBug) + (
        # hand-split q, k trade exactly: their mean is no per-axis rule where inits are solved on joint rays
        Plant(lambda: along_derivation(Scores, ("width", "heads")), lambda: along_derivation(Scores, ("width",)),
              raises=DerivationError),),
}

GRAPHS = {"lossless": _lossless, "temperature": _temperature, "unit_sum": _unit_sum, "split_write": _split_unit,
          "imposed": _imposed}

PLANTS = (TORCH_OPS | LIPSCHITZ | DUAL | NUMERIC | NORM | SCORE_BIAS | TRACES | ONSET | PARAMETRIC | LP | DERIVE
          | EVALUATE | FIXED_POINTS)
