"""Planted faults of the graph's declarations, the TP limit program's, the routing, rope, delta-rule, scan, spatial and
bias primitives', the parametric atlas explorer's, the precision and constants modules' and the claims' refusals."""
from __future__ import annotations

import functools
import math
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from tensor_engine import (ADAM, SGD, Mono, core, compounding, constants, derive, derive_for, init_law,
                           parameterize, parametric_explore)
from tensor_engine.along import Along
from tensor_engine.assumptions import Stated
from tensor_engine.buffers import BufferFamily
from tensor_engine.calculus import Chain, MomentStatistic, Sphere
from tensor_engine.claims import clt
from tensor_engine.claims.coefficients import _smooth_readout_bracket_claim
from tensor_engine.claims.core import Claim, regimes_read
from tensor_engine.compounding import Base, GroupExponents
from tensor_engine.errors import (DerivationError, FirstStepRefused, FrontendError, LimitRefusal,
                                  UnsupportedMeasurementError)
from tensor_engine.defn import term
from tensor_engine.exponents import ONE, Envelope
from tensor_engine.formats import E4M3, FP16
from tensor_engine.frontend import ParameterMap, trace
from tensor_engine.gradient_spectrum import spread_exponent
from tensor_engine.graph import Count, Dim, Graph, IdMap, Reduction, _unreserved, count_value, parameter_axes
from tensor_engine.init_law import InitLaw
from tensor_engine.intervals import I, divide
from tensor_engine.lag_enclosure import _range, _total
from tensor_engine.model_zoo.models import mlp
from tensor_engine.newton_schulz import newton_schulz_energy
from tensor_engine.norm_ball import NormBall
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective
from tensor_engine.param_geometry import param_geometry
from tensor_engine.parametric import (ParameterRegion, ParametricAtlas, ParametricFamily, ParametricPin, ParametricRow,
                                      RegionalCertificate)
from tensor_engine.parametric_explore import (AtlasUncertified, _SparseFactorization, _split_tree, _solve_region,
                                              _unbounded_certificate, _Uncovered, explore)
from tensor_engine.precision import stagnation
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives import feature_softmax, lerp, scan
from tensor_engine.primitives.grouped import grouped_block
from tensor_engine.primitives.rope import rotary
from tensor_engine.primitives.route import _exposure, executed_k, route
from tensor_engine.primitives.spatial_transform import _moved_axes
from tensor_engine.sde import Undetermined
from tensor_engine.softmax_moments import BACKWARD, MehlerSeries
from tensor_engine.step_constants import Stat, StepContext, enclosed_midpoint
from tensor_engine.torch_bridge import _stored_update_config
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import _map, id_reads, input_ids, shared_range
from tensor_engine.torch_routing import AuxFreeBias
from tensor_engine.tp.program import LimitModel, LogitsGrow, Trace, to_scalar, transform_of
from tensor_engine.tp.series import Saturated, Series
from tests.plants import Plant, calls, guards
from tests.plants.engine_rest import CHOSEN, EITHER, INFEASIBLE, SYMBOLIC, UNBOUNDED, form
from tests.plants.refusals_3 import _validate_shape, context
from tests.plants.refusals_5 import _concat_shape
from tests.test_delta_rule_gate_laws import BASE as GATE_BASE, RATIO, T, graph as gated

WIDE = Mono.of(width=1)

_ARC = stagnation.SchedulePiece(0, 1, 1, 0)
_ARC_AFTER_GAP = stagnation.SchedulePiece(0.5, 1, 0, 0)     # leaves (0.4, 0.5) uncovered


# ---- the graph's declarations -----------------------------------------------------------------------------------
def _dense(seq: Mono = Mono()) -> tuple[Graph, object]:
    g = Graph(seq=seq)
    return g, g.input("x", g.dim("d", base_size=4), encoding="dense")


def _graph(act):
    """``act(graph, x)`` on a fresh graph with a dense input ``x``."""
    return lambda: act(*_dense())


def _graph_guard(check, clean, faults) -> tuple[Plant, ...]:
    """`guards` on a fresh graph each call: ``check(graph, x, *args)``."""
    return tuple(Plant(_graph(lambda g, x, a=a: check(g, x, *a)), _graph(lambda g, x: check(g, x, *clean)),
                       raises=ValueError) for a in faults)


def _parameter(g, x, name, shared, *out):
    g._param("W", (g.dims["d"],), (g.dims["d"],))
    return g._param(name, out or (g.dims["d"],), (g.dims["d"],), shared=shared)


def _traced_constant(g, x, value):
    g.init_laws["V"] = "const"
    if value is not None:
        g.init_constants["V"] = value
    return g._param("V", (g.dims["d"],), (g.dims["d"],))


def _lookup(g, x, ball):
    y = g.linear(g.input("ids", g.dim("vocab", base_size=8)), g.dim("e", base_size=4), "E")
    g.limit_columns(y, NormBall(1.0))
    return g.limit_columns(y, ball)


def _free(g, x, pretrained):
    g.scale(x, name="s")
    return g.freeze("s", pretrained=pretrained)


def _reduced(g, x, extents, executed=None, groups=1):
    return Reduction.of(g, tuple(g.dims["d"] if e == "d" else e for e in extents), "r", executed, groups)


def _stream_role(hint):
    g, x = _dense()
    with mock.patch.object(PRIMITIVES["stream"], "stream_hint", hint):
        return g.stream(x, "stream", depth=Mono())


def _after_reduction(reduce: bool):
    g, x = _dense(Mono.of(seq=1))
    return g.linear(g.position_reduce(x, "m", axes=(1,), keepdim=True) if reduce else x, g.dims["d"], "W")


def _uses(g, x, name):
    return g._parameter_uses(x, (), name=name, base=2)


VOCAB = Dim("vocab", Mono(), 8)
TOKEN_INPUT = SimpleNamespace(name="tokens", encoding="one_hot", dims=(VOCAB,), ids=None)    # a plain token input
def _fixed_ids(f):
    """Computed ids of a 4-row count law traced at 8 token ids and 8 rows, mapped by ``f`` at any size."""
    return SimpleNamespace(name="fixed", encoding="one_hot", dims=(VOCAB,),
                           ids=IdMap(VOCAB, Mono(), 0, 4, 1, False, torch.int64, ((8, 8),), ((None, f),)))


SHIFTED_IDS = SimpleNamespace(name="shifted", encoding="one_hot", dims=(VOCAB,), ids=IdMap(       # t - 1: row -1 at 0
    VOCAB, Mono(), 0, 8, 1, False, torch.int64, ((8, 8),), ((None, lambda t: t - 1),)))
GRAPH = {
    "tensor_engine.graph:Dim.validate_extent": guards(Dim("d", Mono(), 4).validate_extent, (4,), [(5,)]),
    "tensor_engine.graph:Graph._op": (
        *guards(_after_reduction, (False,), [(True,)], DerivationError),
        *guards(_stream_role, ("start",), [("update",)], AssertionError)),
    "tensor_engine.graph:Graph._param": (
        *_graph_guard(_parameter, ("V", False), [("W", True, Dim("e", Mono(), 2)), ("W", False)]),
        *_graph_guard(_traced_constant, (1.0,), [(None,)])),
    "tensor_engine.graph:Graph._parameter_uses": _graph_guard(_uses, ("W",), [(None,)]),
    "tensor_engine.graph:Graph._same": _graph_guard(
        lambda g, x, same: g._same(x, g.input("y", g.dims["d"] if same else g.dim("e"))), (True,), [(False,)]),
    "tensor_engine.graph:Graph._suffix": _graph_guard(
        lambda g, x, *names: g._suffix(x, tuple(g.dims[n] for n in names)), ("d",), [()]),
    "tensor_engine.graph:Graph._tensor": _graph_guard(lambda g, x, name: g._tensor(name, (), None), ("z",),
                                                      [("x",)]),
    "tensor_engine.graph:Graph.dim": _graph_guard(lambda g, x, name, size: g.dim(name, base_size=size),
                                                  ("e", 2), [("d", 2), ("#e", 2), ("e", 0)]),
    "tensor_engine.graph:Graph.freeze": _graph_guard(
        lambda g, x, name, pretrained: _free(g, x, pretrained) if name == "s" else g.freeze(name),
        ("s", True), [("nowhere", True), ("s", None)]),
    "tensor_engine.graph:Graph.input": _graph_guard(lambda g, x, *how: g.input("z", g.dims["d"], *how),
                                                    ("dense", "data"), [("bits", "data"), ("dense", "sky")]),
    "tensor_engine.graph:Graph.limit_columns": _graph_guard(
        lambda g, x, ball, linear=False: g.limit_columns(g.linear(x, g.dims["d"], "W"), ball) if linear
        else _lookup(g, x, ball), (NormBall(1.0),), [(NormBall(1.0), True), (NormBall(2.0),)]),
    "tensor_engine.graph:Graph.stream_of": _graph_guard(
        lambda g, x, start: g.stream_of(g.stream(x, "h", WIDE) if start else x), (True,), [(False,)]),
    "tensor_engine.graph:Graph.tie_depth": _graph_guard(lambda g, x, *names: g.tie_depth(*names), (), [("W",)]),
    "tensor_engine.graph:Reduction.of": _graph_guard(_reduced, (("d",),), [
        ((4,),), (("d",), None, 0), (("d", "d"), None, 2), ((Count(Mono()),),), (("d",), ((0, 1), 3))]),
    "tensor_engine.graph:Reduction.of.<locals>.base": _graph_guard(
        _reduced, ((Count(Mono()),), ((1,), 3)), [((Count(Mono(), ("input", "y", 1)),), ((1,), 3))]),
    "tensor_engine.graph:_unreserved": guards(_unreserved, ("dim", ("width",)), [("dim", (":width",))]),
    "tensor_engine.graph:count_value": guards(count_value, (("add", 1, 2), None), [(("bogus", 1), None)]),
    "tensor_engine.graph:IdMap.at": guards(IdMap(VOCAB, Mono(), 0, 4, 5, False, torch.int64, ((8, 8),),
                                                 (((8, 8), abs),)).at,
                                           (8, 8), [(16, 16)]),
    "tensor_engine.torch_ops:id_reads": guards(id_reads, (TOKEN_INPUT, lambda d: 8),
                                             [(TOKEN_INPUT, lambda d: 8, [0.5, 0.5])]),
    "tensor_engine.torch_ops:shared_range": guards(shared_range, ([12, 4],), [([11, 4],)]),
    "tensor_engine.torch_ops:_map": guards(     # 4 rows at the traced 8 ids; at 16, t reaches 16, t % 4 its 4
        _map, (_fixed_ids(lambda t: t % 4), lambda d: 16), [(_fixed_ids(lambda t: t), lambda d: 16)]),
    "tensor_engine.torch_ops:input_ids": guards(
        input_ids, (TOKEN_INPUT, torch.tensor([7]), lambda d: 8),
        [(TOKEN_INPUT, torch.tensor([-1]), lambda d: 8), (TOKEN_INPUT, torch.tensor([8]), lambda d: 8),
         (SHIFTED_IDS, torch.tensor([0]), lambda d: 8)]),
    "tensor_engine.graph:parameter_axes": guards(
        parameter_axes, (((d := Dim("d", Mono(), 4)),), (d,), "W"), [((d,), (Dim("e", Mono(), 4),), "W")]),
}


# ---- precision, constants and claims ----------------------------------------------------------------------------
def _closed_correlation(fn, rho, vanishing=False):
    """`constants._correlation` of a closed-form activation, its second moment patched to 0 if ``vanishing``."""
    with mock.patch.object(constants, "act_moment", return_value=0.0) if vanishing else mock.MagicMock():
        return constants._correlation(fn, 1.0, rho, False)


STATISTIC = MomentStatistic("v", Mono(), Mono(), Mono(), (1, 1))
EXPONENTS = GroupExponents(Mono.of(width=-1), Mono(), Mono.of(width=-1), Mono.of(width=-1), Mono.of(width=-1),
                           STATISTIC)
BASE = Base(update=1e-3, micro_batches=1, one_minus_beta2=1e-2, gradient_rms=1e-2, eps=1e-8)


@functools.cache
def _mlp_adam():
    return derive(mlp())


@functools.cache
def _grouped():
    """`grouped_block`'s per-head stack W_q, its geometry."""
    g = grouped_block()
    return g.params["W_q"], param_geometry(g)["W_q"]


def _matrices(transposed):
    return init_law.matrices(_grouped()[0], lambda dims: 2 ** len(dims), transposed)


def _stored(transposed):
    return _stored_update_config(ADAM, *_grouped(), transposed)


CLAIM = Claim("c", "used", "said", (((("x", Fraction(1)),),)), "True")
TWO = ((("x", Fraction(1)),), (("x", Fraction(2)),))
PREMISE = Stated("premise", "said")
CLAIM_FAULTS = ({"over": "y"}, {"terms": TWO}, {"terms": TWO, "counts": ()}, {"identity_under": PREMISE},
                {"counts": ("y",)}, {"constant_terms": (("k", (0,)),)}, {"term_constants": (1.0, 2.0)},
                {"terms_kind": "bound"}, {"regime": PREMISE, "discharges": ("premise",)})


def _coef(gated: bool):
    claim = replace(CLAIM, regime=PREMISE, over="x")
    with regimes_read(None) if gated else mock.MagicMock():
        return claim.coef(0, "x")


def _decay(ratio):
    return math.exp(-ratio)


def _unit(u):
    return np.ones(u.shape[:-1])


def _gram(inputs, layer, derivatives=None):
    return clt._layered_gram(None, activation=np.tanh, inputs=inputs, layer=layer, tests=[lambda u: u[..., 0] ** 2],
                             derivatives=derivatives)


def _constant_tie(ambiguous: bool):
    rms = float(FP16.min_subnormal / 16)
    peak = 8 if ambiguous else 4
    arc = stagnation.SchedulePiece(0, 1, 1, 1)
    return stagnation.schedule_tail(FP16, rms, peak, stagnation.StepLaw.CONSTANT, 0.5, (arc,))


def _mass_rounding(ambiguous: bool):
    fmt, rms = FP16, 1.0
    points = sorted({x for _, halves in stagnation._cells(fmt, rms) for x in halves})
    step = points[len(points) // 2]
    level = stagnation.unchanged_fraction(fmt, rms, lambda x: float(x > step)) if ambiguous else 0.5
    return stagnation._constant_cutoff(fmt, rms, level)


def _lag_sum(*values):
    row = np.asarray(values)
    return _total((row, row))


NUMERICS = {
    "tensor_engine.constants:_correlation": (
        *guards(_closed_correlation, ("relu", 0.5), [("relu", 1.5)]),
        *guards(_closed_correlation, ("relu", 0.5), [("relu", 0.5, True)], DerivationError),
        *guards(lambda r: constants._correlation("relu", r, 0.5, False), (1.0,), [(0.0,)], DerivationError),
        *guards(lambda fn: constants._correlation(fn, 0.0, 0.5, True), ("gelu",), [("relu",)], DerivationError),
        *guards(constants._correlation, ("exp", 1e-200, 0.5, False), [("abs", 1e-200, 0.5, True)], DerivationError)),
    "tensor_engine.constants:_gaussian": guards(constants._gaussian, ("relu",), [("sqrt",)], DerivationError),
    "tensor_engine.constants:gaussian_mean": guards(constants.gaussian_mean, (np.square,), [(np.square, 0.0)]),
    "tensor_engine.constants:gaussian_mean_vector": guards(
        lambda c: constants.gaussian_mean_vector(lambda u: u[..., 0] ** 2, c), ([[1.0]],), [([[-1.0]],)]),
    "tensor_engine.constants:scalar_moments": (
        *guards(constants.scalar_moments, ("f", np.tanh, 1.0, 0.5), [("f", np.tanh, 1.0, 1.5)]),
        *guards(constants.scalar_moments, ("f", np.tanh, 1.0, 0.5),
                [("f", np.tanh, 0.0, 0.5), ("f", np.zeros_like, 1.0, 0.5)], DerivationError)),
    "tensor_engine.compounding:_block": guards(compounding._block, (STATISTIC,), [(replace(STATISTIC, mean=True),)],
                                               DerivationError),
    "tensor_engine.compounding:flushed_fraction": guards(
        compounding.flushed_fraction, (1e-2, 0.5, FP16.min_subnormal, STATISTIC),
        [(1e-2, 0.5, FP16.min_subnormal, replace(STATISTIC, damped=True))], DerivationError),
    "tensor_engine.compounding:onsets": (
        *guards(compounding.onsets, (EXPONENTS, BASE, {"width": 64.0}, FP16, 0.5), [
            (EXPONENTS, replace(BASE, micro_batches=0), {"width": 64.0}, FP16, 0.5),
            (EXPONENTS, BASE, {"width": 64.0}, FP16, 1.5)], DerivationError),
        *guards(compounding.onsets, (EXPONENTS, BASE, {"width": 64.0}, FP16, 0.5),
                [(EXPONENTS, replace(BASE, eps=None), {"width": 64.0}, FP16, 0.5)])),
    "tensor_engine.compounding:ratchet_path": guards(compounding.ratchet_path, ([1.0], 1.0, 1.0, FP16),
                                                     [([1.0], 0.5, 1.0, FP16)], DerivationError),
    "tensor_engine.compounding:residual_deviation": guards(compounding.residual_deviation, (0.5,), [(1.5,)]),
    "tensor_engine.compounding:rise_band": guards(compounding.rise_band, (1, 1, FP16.unit_roundoff, "two-step"),
                                                  [(0.5, 1, FP16.unit_roundoff, "two-step")], DerivationError),
    "tensor_engine.compounding:update_bias": guards(compounding.update_bias, (0.0, 1.0, FP16), [
        (1e-3, 0.0, FP16), (0.0, 1.0, FP16, 1.0)], DerivationError),
    "tensor_engine.precision.stagnation:_largest_ratio": guards(
        stagnation._largest_ratio, (_decay, 0.5), [(_decay, 1.5), (lambda ratio: 0.25 * _decay(ratio), 0.5)]),
    "tensor_engine.precision.stagnation:stagnation": guards(
        lambda rms: stagnation.stagnation(_mlp_adam(), ADAM, FP16, stagnation.StepLaw.CONSTANT, 0.5,
                                          {"W_h1": (rms, 1e-3)}, {"width": 64}), (0.125,), [(0.0,)]),
    "tensor_engine.precision.stagnation:SchedulePiece.__post_init__": guards(
        stagnation.SchedulePiece, (0, 1, 1, 0), [(0, 0, 1, 0), (0, 1, -1, 0), (0, math.inf, 1, 0),
                                                 (0, 1, 1, 0, "inverse sqrt")]),
    "tensor_engine.precision.stagnation:schedule_tail": (
        *guards(lambda peak, shape: stagnation.schedule_tail(E4M3, 1, peak, stagnation.StepLaw.GAUSSIAN, 0.5, shape),
                (1, (_ARC,)), [(0, (_ARC,)), (1, ()), (1, (stagnation.SchedulePiece(0, 0.4, 1, 0), _ARC_AFTER_GAP))]),
        *guards(_constant_tie, (False,), [(True,)], DerivationError)),
    "tensor_engine.precision.stagnation:unchanged_fraction": guards(
        lambda rms: stagnation.unchanged_fraction(E4M3, rms, lambda x: 1.0), (1.0,), [(0.0,), (math.inf,)]),
    "tensor_engine.lag_enclosure:_total": guards(_lag_sum, (1.0, 2.0),
                                                [(1e308, 1e308), (math.inf, -math.inf)], DerivationError),
    "tensor_engine.precision.stagnation:_constant_cutoff": guards(
        stagnation._constant_cutoff, (FP16, 1, 0.5), [(FP16, 1, 2), (E4M3, 400, 0.99)]),
    "tensor_engine.precision.stagnation:_constant_cutoff.<locals>.below": guards(
        _mass_rounding, (False,), [(True,)], DerivationError),
    "tensor_engine.lag_enclosure:_no_nan": guards(_lag_sum, (0.0, 1.0), [(0.0, math.nan)], DerivationError),
    "tensor_engine.lag_enclosure:_range": guards(_range, (newton_schulz_energy, 1.0), [(newton_schulz_energy, 4.0)]),
    "tensor_engine.intervals:divide": guards(divide, (I.of(1), I.of(2)), [(I.of(1), I(Decimal(-1), Decimal(1)))]),
    "tensor_engine.precision.stagnation:stays": guards(stagnation.stays, (FP16, 1, 0), [(FP16, Fraction(1, 3), 0)]),
    "tensor_engine.gradient_spectrum:spread_exponent": guards(spread_exponent, (1,), [(-1,)]),
    "tensor_engine.init_law:matrices": guards(_matrices, (False,), [(True,)], DerivationError),
    "tensor_engine.torch_bridge:_stored_update_config": guards(_stored, (False,), [(True,)], DerivationError),
    "tensor_engine.claims.coefficients:_smooth_readout_bracket_claim": guards(_smooth_readout_bracket_claim,
                                                                              ("gelu",), [("relu",)]),
    "tensor_engine.claims.clt:_layered_gram": guards(_gram, ([[1.0, 0.0]], 0), [([[1.0, 0.0]], 0, (np.cos,))]),
    "tensor_engine.claims.clt:_layered_gram.<locals>.propagated": guards(_gram, ([[1.0, 0.0]], 0),
                                                                         [([[1.0, 0.0], [1.0, 0.0]], 2)]),
    "tensor_engine.claims.clt:_netsor_cov": guards(
        lambda sigma: clt._netsor_cov(None, sigmas=[sigma], layers=[_unit], tests=[lambda u: u[..., 0]]), (1.0,),
        [(0.0,)]),
    "tensor_engine.claims.core:Claim.__post_init__": (
        *(Plant(lambda f=f: replace(CLAIM, **f), lambda: replace(CLAIM, over="x"), raises=ValueError)
          for f in CLAIM_FAULTS),
        Plant(lambda: replace(CLAIM, term_constants=(1.0,)), lambda: replace(CLAIM, term_constants=(Fraction(1),)),
              raises=TypeError)),
    "tensor_engine.claims.core:Claim._read_regime": guards(_coef, (False,), [(True,)]),
    "tensor_engine.claims.core:Claim.evaluate": guards(
        lambda evaluator: replace(CLAIM, evaluator=evaluator).evaluate(), (lambda constants: 1,), [(None,)]),
}


# ---- the TP limit program ---------------------------------------------------------------------------------------
TOKENS = torch.zeros(2, 3, dtype=torch.long)
DENSE = {"x": torch.ones(2, 3, 2, dtype=torch.float64)}


def _limit(g: Graph, grown: str | None = None, **settings) -> LimitModel:
    """SGD's width limit of ``g`` at its dims' base sizes; ``grown``: that parameter's multiplier one power of width
    too large (a standard-parameterisation-like misuse)."""
    d = derive_for(g, SGD)
    rules = parameterize(d, SGD)
    if grown:
        rules = rules | {grown: replace(rules[grown], multiplier=rules[grown].multiplier + WIDE)}
    return LimitModel(g, d, rules, SGD, {name: dim.base_size for name, dim in g.dims.items()}, virtual=4, sample=8,
                      **settings)


def _mlp(fault: str | None = None, objective: Objective = CROSS_ENTROPY) -> Graph:
    """x (dense) -> W_in -> tanh -> scale -> W_out -> the loss under ``objective``, with a planted misuse or corrupted
    layout."""
    g = Graph()
    fixed, d, out = g.dim("in", base_size=2), g.dim("d", width=1, base_size=2), g.dim("out", base_size=2)
    h = g.linear(g.input("x", d if fault == "grows" else fixed, encoding="dense"), d, "W_in")
    y = g.scale(g.act(h, "tanh", "y"), Mono(), "s")
    logits = g.linear(y, (out, g.dim("more", base_size=2)) if fault == "classes" else out, "W_out")
    g.loss(logits, objective)
    if fault == "counts":
        g.loss(g.position_reduce(logits, "pooled", keepdim=True), objective)
    if fault == "unverified":
        h.layout, y.producer.inputs[0].layout = (h.layout[0], d, h.layout[1]), None
    if fault == "order":
        y.layout = (y.layout[0], d, y.layout[1])
    return g


def _square(constant: bool) -> Graph:
    """x -> W_in -> W (width x width, a traced constant init if ``constant``) -> W_out."""
    g = Graph()
    if constant:
        g.init_laws["W"], g.init_constants["W"] = "const", 1.0
    fixed, d, out = g.dim("in", base_size=2), g.dim("d", width=1, base_size=2), g.dim("out", base_size=2)
    g.loss(g.linear(g.linear(g.linear(g.input("x", fixed, encoding="dense"), d, "W_in"), d, "W"), out, "W_out"))
    return g


def _mapped(fault: str | None = None) -> Graph:
    """A dense chain whose parameter reads go through a `ParameterMap`: valid, on a grown matrix, merging storage axes,
    or dropping a growing storage axis (`tests.test_tp_review_regressions`)."""
    g = Graph()
    fixed, d, out = g.dim("in", base_size=2), g.dim("d", width=1, base_size=1), g.dim("out", base_size=2)
    x = g.input("x", fixed, encoding="dense")
    square = g.linear(g.linear(x, d, "W_in"), d, "W")
    g.loss(g.linear(square, out, "W_out"))
    read = g.linear(x, out, "V")
    g.loss(read)
    target, found = {"grown": (square, ParameterMap(1.0, 1.0, lambda w: w)),
                     "merges": (read, ParameterMap(1.0, 1.0, lambda w: w, storage_shape=(out, fixed), axes=(0, None))),
                     "drops": (read, ParameterMap(1.0, 1.0, lambda w: w[0], storage_shape=(d, out, fixed), axes=(1, 2)))
                     }.get(fault, (read, ParameterMap(1.0, 1.0, lambda w: w, storage_shape=(out, fixed), axes=(0, 1))))
    target.producer.attrs["parameter_map"] = found
    return g


def _scores(masked: bool = False, objective: Objective = CROSS_ENTROPY) -> Graph:
    """Token embeddings' pairwise attention scores (masked to a window) as a loss input under ``objective``, through
    tanh if ``masked``."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=4), g.dim("d", width=1, base_size=2)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    q, k = (g.linear(x, d, f"W_{name}") for name in "qk")
    scores = g.contract(q, k, over=d, name="scores", scale=Mono.of(width=-1))
    g.loss(g.act(g.keymask(scores, "masked", "window", count=2), "tanh", "y") if masked else scores, objective)
    return g


def _forward(fault=None, build=_mlp, grown=None, inputs=DENSE):
    return _limit(build(fault), grown).forward(TOKENS, inputs=inputs)


def _backward(fault=None, build=_mlp, grown=None, targets=TOKENS, objective=CROSS_ENTROPY, **how):
    model = _limit(build(fault, objective), grown)
    model.forward(TOKENS, inputs=DENSE if build is _mlp else None)
    return model.backward(targets, **how)


def _clocked(decay: float | None = None, base: tuple = (0.9, 0.99), **rule):
    """The betas of W_in's limit under its SGD rule, its clocks at factor 1 and ``rule`` replaced; ``decay``: a coupled
    L2 lambda the descriptor declares."""
    model = _forwarded()
    found = replace(model.rules["W_in"], **{"one_minus_beta1": Mono(), "one_minus_beta2": Mono(), **rule})
    optimizer = SGD if decay is None else Chain(SGD.transform, coupled_decay=decay, gradient_coupled_l2=True)
    return model._betas("W_in", found, optimizer, model.graph.params["W_in"], param_geometry(model.graph)["W_in"], base)


def _convolved(kernel: int):
    """A forward through a convolution by a weight whose two sides grow, its window ``kernel`` wide."""
    g = Graph()
    fixed, d, out = g.dim("in", base_size=2), g.dim("d", width=1, base_size=2), g.dim("out", base_size=2)
    h = g.linear(g.input("x", fixed, encoding="dense"), d, "W_in")
    g.loss(g.linear(g.conv(h, d, g.dim("kernel", base_size=kernel), "C"), out, "W_out"))
    return _limit(g).forward(TOKENS, inputs=DENSE)


def _stored_order(fault: str | None = None):
    model = _limit(_mapped(fault))
    return model.stored_order(model.graph.params["V"])


@functools.cache
def _forwarded() -> LimitModel:
    """The dense chain's limit after an init forward pass (its checks read it, never change it)."""
    model = _limit(_mlp(), buffers={"family": BufferFamily("law", lambda op, ctx: 0.0), "fixed": np.zeros(2)})
    model.forward(TOKENS, inputs=DENSE)
    return model


def _op(model: LimitModel, output: str):
    return model.graph.tensors[output].producer


def _node(name: str):
    return _forwarded().values[(name, 0)]


def _map_axes(fault: bool):
    model = _limit(_mlp())
    model.forward(TOKENS, inputs=DENSE)
    op = _op(model, "y")
    if fault:
        op.output.layout = None
    return model.map_axes(op, model.values[("W_in", 0)], "y")


def _init_input(step: int):
    model = _limit(_mlp())
    model.forward(TOKENS, step, DENSE)
    return model.init_input("y", Series.of(torch.zeros(2)))


@functools.cache
def _two_widths() -> tuple[LimitModel, Dim, Dim]:
    """The limit of a chain through two growing dims a and b (W_ab of both), and those dims."""
    g = Graph()
    fixed, a, b = g.dim("in", base_size=2), g.dim("a", width=1, base_size=2), g.dim("b", width=1, base_size=2)
    g.loss(g.linear(g.linear(g.linear(g.input("x", fixed, encoding="dense"), a, "W_in"), b, "W_ab"), fixed, "W_out"))
    model = _limit(g)
    return model, model.graph.dims["a"], model.graph.dims["b"]


def _fluctuation(*summed: str):
    """An init moment odd under W_in (which varies along a only) summed over ``summed``: a CLT along a, an LLN along
    b."""
    model, *dims = _two_widths()
    return model.moment_fluctuation(lambda x, y: x * y, Series.of(torch.ones(2), 0, {"W_in__0": -1}),
                                    Series.of(torch.ones(2)), tuple(dim for dim in dims if dim.name in summed))


def _movement(*key):
    trace = Trace(values=[{("x", 0): Series.of(torch.zeros(2))}, {("x", 0): Series.of(torch.ones(2))}])
    return trace.movement_rms(*key)


def _transform(optimizer):
    g = _mlp()
    return transform_of(optimizer, g.params["W_in"], param_geometry(g)["W_in"])


def _balled():
    """A graph whose embedding columns are kept in a norm ball."""
    g, x = _dense()
    _lookup(g, x, NormBall(1.0))
    return g


def _keyed(check, faults, raises=ValueError) -> tuple[Plant, ...]:
    """One plant per keyword dict of ``faults``, each against ``check()``."""
    return tuple(Plant(lambda f=f: check(**f), check, raises=raises) for f in faults)


LOSS_GRADS = {"W_out": torch.zeros(2, 3, 2)}
VALUE = Objective("value", "sum", "mean", "mean")       # a loss input whose entries are the loss terms
LIMIT = {
    "tensor_engine.tp.program:LimitModel.__init__": (
        Plant(lambda: LimitModel(_balled(), None, {}, None, {}), lambda: _limit(_mlp()), raises=LimitRefusal),
        Plant(lambda: _limit(_mlp(), momentum=0.9), lambda: _limit(_mlp()), raises=ValueError)),
    "tensor_engine.tp.program:LimitModel._init": Plant(lambda: _limit(_square(True)), lambda: _limit(_square(False)),
                                                       raises=LimitRefusal),
    "tensor_engine.tp.program:LimitModel.forward": (
        *_keyed(_forward, [{"fault": "grows"}], LimitRefusal),
        *_keyed(_forward, [{"inputs": None}, {"inputs": {"x": torch.ones(2, 3)}}])),
    "tensor_engine.tp.program:LimitModel._run": (
        *_keyed(_forward, [{"fault": "unverified"}, {"fault": True, "build": _scores}], LimitRefusal),
        *_keyed(_forward, [{"grown": "W_in"}], Saturated),
        *_keyed(_forward, [{"fault": "order"}])),
    "tensor_engine.tp.program:LimitModel.backward": (
        *_keyed(_backward, [{"loss_grads": {"nowhere": torch.zeros(1)}}, {"loss_grads": LOSS_GRADS,
                                                                           "weights": torch.ones(2, 3)},
                            {"loss_grads": {"W_out": torch.zeros(1)}}]),
        *_keyed(_backward, [{"grown": "W_out"}], LogitsGrow),
        *_keyed(_backward, [{"fault": "counts"}, {"build": _scores, "objective": VALUE},
                            {"objective": MSE, "weights": torch.ones(2, 3)}], LimitRefusal)),
    "tensor_engine.tp.program:LimitModel._betas": guards(
        _clocked, (), [(0.1,), (None, (1.0, 0.99))], LimitRefusal),      # a coupled lambda; a beta rendered outside [0, 1)
    "tensor_engine.tp.program:LimitModel._betas.<locals>.read": _keyed(
        _clocked, [{"one_minus_beta1": Undetermined("open")}], LimitRefusal),
    "tensor_engine.tp.program:LimitModel.stored_order": _keyed(_stored_order, [{"fault": "drops"}], LimitRefusal),
    "tensor_engine.primitives.linear:_product": Plant(lambda: _convolved(3), lambda: _convolved(1),
                                                      raises=LimitRefusal),
    "tensor_engine.tp.program:LimitModel._law_seed": Plant(
        lambda: _backward(objective=MSE), lambda: _backward(objective=MSE, targets=LOSS_GRADS["W_out"]),
        raises=ValueError),
    "tensor_engine.tp.program:LimitModel._cross_entropy_seed": (
        *_keyed(_backward, [{"fault": "classes"}, {"build": _scores, "weights": torch.ones(2, 3)}], LimitRefusal),
        *_keyed(_backward, [{"targets": torch.zeros(5, dtype=torch.long)}, {"weights": torch.ones(1)},
                            {"weights": torch.zeros(2, 3)}])),
    "tensor_engine.tp.program:LimitModel.param": _keyed(lambda fault=None: _forward(fault, _mapped),
                                                        [{"fault": "grown"}, {"fault": "drops"}], LimitRefusal),
    "tensor_engine.tp.program:LimitModel._mapped_axes": _keyed(lambda fault=None: _forward(fault, _mapped),
                                                               [{"fault": "merges"}], LimitRefusal),
    "tensor_engine.tp.program:LimitModel.validate_axes": guards(
        lambda name: _forwarded().validate_axes(_node(name), _forwarded().graph.tensors["W_in"],
                                                _op(_forwarded(), "y"), "y"), ("W_in",), [("x",)]),
    "tensor_engine.tp.program:LimitModel.map_axes": guards(_map_axes, (False,), [(True,)], LimitRefusal),
    "tensor_engine.tp.program:LimitModel.fixed_map": guards(
        lambda *expected: _forwarded().fixed_map(_node("x"), lambda v: v, _node("x").axes,
                                                 expected_axes=expected or None), (), [("B",)]),
    "tensor_engine.tp.program:LimitModel.init_input": guards(_init_input, (0,), [(1,)]),
    "tensor_engine.tp.program:LimitModel.moment_fluctuation": guards(_fluctuation, ("a",), [("a", "b")],
                                                                     LimitRefusal),
    "tensor_engine.tp.program:LimitModel.buffer": (
        *guards(lambda name: _forwarded().buffer(name), ("fixed",), [("nowhere",)], LimitRefusal),
        *guards(lambda name: _forwarded().buffer(name), ("fixed",), [("family",)])),
    "tensor_engine.tp.program:LimitModel._runtime_size": guards(lambda name: _forwarded()._runtime_size(name, 0),
                                                                ("x",), [("nowhere",)]),
    "tensor_engine.tp.program:Trace.movement_rms": (*guards(_movement, (("x", 0), 0, 1), [(("x", 0), 1, 1)]),
                                                    *guards(_movement, (("x", 0), 0, 1), [(("y", 0), 0, 1)],
                                                             KeyError)),
    "tensor_engine.tp.program:to_scalar": guards(to_scalar, (Mono(), {}), [(Undetermined("open"), {})], LimitRefusal),
    "tensor_engine.tp.program:transform_of": guards(_transform, (SGD,), [(Sphere(SGD),)], LimitRefusal),
}


# ---- routing ----------------------------------------------------------------------------------------------------
def _route(fault=None):
    """A top-k route of dense scores and values, its arguments misused by ``fault``."""
    g = Graph()
    over = g.dim("experts", base_size=None if fault == "missing" else 4)
    scores, values = g.input("s", over, encoding="dense"), g.input("v", (over, g.dim("d", base_size=2)),
                                                                   encoding="dense")
    top, top_base = {"outgrows": lambda: (WIDE, 2), "base": lambda: (Mono(), None),
                     "derived": lambda: (g.dim("k", base_size=2), 2)}.get(fault,
                                                                          lambda: (g.dim("k", base_size=2), None))()
    misused = {"eps": {"eps": 0.5, "normalize": False}, "negative": {"eps": -0.5}, "buffer": {"buffer": "bias"}}
    return g.route(values if fault == "scores" else scores, scores if fault == "values" else values, over, top,
                   "routed", top_base_size=top_base, **misused.get(fault, {}))


def _routed(fault=None) -> Graph:
    """A dense MoE layer (router, expert stack, route, readout); ``fault`` "wide" / "mono": its top count a Mono growing
    with width / with the experts, "declared": its expert stack declaring a support over another group, "biased":
    selecting on scores + the buffer "bias"."""
    g = Graph()
    over = g.dim("experts", base_size=4, **{"wide": {"width": 1}, "mono": {"experts": 1}}.get(fault, {}))
    x = g.input("x", g.dim("in", base_size=2), encoding="dense")
    scores = g.act(g.linear(x, over, "router"), "sigmoid", "scores")
    values = g.grouped(x, over, g.dim("d", width=1, base_size=2), "W_e")
    if fault == "declared":
        values.producer.attrs["support_over"] = g.dim("other", base_size=2)
    top = {"wide": WIDE, "mono": Mono.of(experts=1)}.get(fault)
    g.route(scores, values, over, top or g.dim("k", base_size=2), "routed", top_base_size=top and 2,
            **({"selection_bias": True, "buffer": "bias"} if fault == "biased" else {}))
    g.loss(g.linear(g.tensors["routed"], g.dim("out", base_size=2), "W_out"))
    return g


def _routed_limit(fault=None):
    buffers = {"bias": torch.arange(4.0)} if fault == "biased" else {}
    return _limit(_routed(fault), buffers=buffers).forward(
        TOKENS, inputs={"x": torch.ones(2, 3, 2, dtype=torch.float64)})


def _executed_k(fault, ratios=None, k=4):
    op = _routed(fault).tensors["routed"].producer
    return executed_k(op, SimpleNamespace(ratios=ratios or {}, size=lambda dim: {"k": k}.get(dim.name, 4)))


def _selections(fault=None):
    """A row-major regroup mixes only part of the member axis; a second route needs a selection union."""
    g = Graph()
    over, d = g.dim("experts", base_size=4), g.dim("d", base_size=2)
    scores, top = g.input("s", over, encoding="dense"), g.dim("k", base_size=2)
    if fault == "mixed":
        source = g.act(g.input("v_in", (d, over), encoding="dense"), "tanh", "v")
        return g.route(scores, g.reshape(source, (over, d), "mixed"), over, top, "r")
    values = g.act(g.input("v_in", (over, d), encoding="dense"), "tanh", "v")
    g.route(scores, values, over, top, "r")
    return g.route(scores, values, over, top, "again") if fault == "twice" else g


class _Routing(nn.Module):
    """`route` of its inputs at its build's width; ``fault`` "configured" / "normalize" / "eps": a routing
    configuration, a normalize flag or an eps differing between builds, "bias": a selection bias that is a parameter."""

    def __init__(self, width: int, fault: str | None):
        super().__init__()
        self.width, self.fault = width, fault
        self.configuration = AuxFreeBias(4, step=0.25) if fault == "configured" else None
        self.offset = nn.Parameter(torch.zeros(4)) if fault == "bias" else None

    def forward(self, scores, values):
        normalize = self.width == 2 if self.fault == "normalize" else True
        eps = 0.5 * (self.width == 2) if self.fault == "eps" else 0.0
        return route(scores, values, 1, normalize=normalize, configuration=self.configuration, eps=eps,
                     bias=self.offset)


ROUTE_LAYOUTS = {"transposed": (((2, 4, 3), (2, 4, 3, 0)), {"scores": "BFT", "values": "BFTF"}),
                 "values": (((2, 3, 4), (2, 3, 4, 0)), {"scores": "BTF", "values": "BTTF"})}


def _route_trace(fault=None):
    """Trace `_Routing`; ``fault`` "transposed": scores whose last axis is a position, "values": values whose group axis
    is a position (0 in a shape: the build's width)."""
    shapes, layouts = ROUTE_LAYOUTS.get(fault, (((2, 4), (2, 4, 0)), {"scores": "BF", "values": "BFF"}))

    def example(module):
        return tuple(torch.rand(*(size or module.width for size in shape)) for shape in shapes)
    return trace(lambda width: _Routing(width, fault).eval(), example, (2, 4), layouts)


ROUTE = {
    "tensor_engine.primitives.route:Route.route": _keyed(lambda fault=None: _route(fault), [
        {"fault": f} for f in ("scores", "values", "outgrows", "base", "derived", "missing", "eps", "negative",
                               "buffer")]),
    "tensor_engine.primitives.route:Route.limit": _keyed(_routed_limit, [{"fault": "wide"}, {"fault": "biased"}],
                                                                  LimitRefusal),
    "tensor_engine.primitives.route:Route.trace": _keyed(_route_trace, [
        {"fault": f} for f in ("configured", "transposed", "values", "normalize", "eps", "bias")], FrontendError),
    "tensor_engine.primitives.route:_exposure": guards(_exposure, ("r", Mono(), Dim("e", Mono(), 4), 2),
                                                       [("r", Mono(), Dim("e", Mono(), 4), 5)]),
    "tensor_engine.primitives.route:carried_selections": _keyed(_selections, [{"fault": "mixed"}, {"fault": "twice"}],
                                                                DerivationError),
    "tensor_engine.defn.term:ScaledCount.resolve": guards(_executed_k, ("mono", {"experts": 1}), [
        ("mono",), ("mono", {"experts": 1.25})]),
    "tensor_engine.primitives.route:executed_k": guards(_executed_k, (None,), [(None, None, 5)]),
    "tensor_engine.primitives.route:refresh_routed_support": _keyed(_routed, [{"fault": "declared"}],
                                                                    DerivationError),
    "tensor_engine.primitives.route:route": guards(
        lambda k, **how: route(torch.ones(1, 2), torch.ones(1, 2, 1), k, **how), (1,), [(3,)]) + _keyed(
        lambda **how: route(torch.ones(1, 2), torch.ones(1, 2, 1), 1, **how),
        [{"bias": torch.zeros(2), "configuration": AuxFreeBias(2, step=0.25)}, {"update_state": True}]),
}


# ---- the parametric atlas explorer ------------------------------------------------------------------------------
BELOW = ParametricFamily(("x",), ("u",), (ParametricRow({0: Fraction(1)}, form(0, 1)),), (), (0,))     # max x <= u
# max x, unbounded, beside y pinned to 1 and bounded by y <= 0, y >= -1 (`fixed` alone decides the witness)
PINNED = ParametricFamily(("x", "y"), ("u",), (ParametricRow({0: Fraction(-1)}, form(0, 0)),
                                               ParametricRow({1: Fraction(1)}, form(0, 0)),
                                               ParametricRow({1: Fraction(-1)}, form(1, 0))),
                          (ParametricPin(1, form(1, 0)),), (0,))
# max x, unbounded, beside y <= -1 and y >= 1
SPLIT = ParametricFamily(("x", "y"), ("u",), (ParametricRow({0: Fraction(-1)}, form(0, 0)),
                                              ParametricRow({1: Fraction(1)}, form(-1, 0)),
                                              ParametricRow({1: Fraction(-1)}, form(-1, 0))), (), (0,))


def _rejected(family: ParametricFamily):
    """`explore` with the atlas check finding a problem in the atlas of ``family`` itself (its relaxations' pass)."""
    def rejected(checked, atlas):
        return ["planted"] * (checked == family)
    with mock.patch.object(parametric_explore, "verify_atlas", rejected):
        return explore(family)


def _uncovered(family: ParametricFamily):
    """`explore` with the cover of ``family`` (not of the families it explores within) always missing the origin: once
    a certificate holds it, nothing is left to explore."""
    nested = []

    def within(inner):
        nested.append(inner)
        try:
            return explore(inner)
        finally:
            nested.pop()

    def split(*args, **kwargs):
        if nested:
            return _split_tree(*args, **kwargs)
        raise _Uncovered((Fraction(0),))
    with mock.patch.multiple(parametric_explore, explore=within, _split_tree=split):
        return explore(family)


def _checked(fault, *families) -> tuple[Plant, ...]:
    """``fault(family)`` against exploring ``family``, for each family."""
    return tuple(Plant(lambda f=f: fault(f), lambda f=f: explore(f), raises=AtlasUncertified) for f in families)


def _without_relaxation():
    """`explore` of `CHOSEN` with its relaxation's atlas empty."""
    with mock.patch.object(parametric_explore, "explore", lambda family: ParametricAtlas((), None)):
        return parametric_explore._explore_disjunction(CHOSEN)


def _factorization(*values, solve=False):
    """x = value for each of ``values`` (the last a required equation), then the solution if ``solve``."""
    f = _SparseFactorization(1, 0, {})
    for value in values[:-1]:
        f.add({0: Fraction(1)}, (Fraction(value), ()))
    added = f.add({0: Fraction(1)}, (Fraction(values[-1]), ()), required=True) if values else None
    return f.solve() if solve else added


def _misplaced(family):
    """`_solve_region` at u = 0 with the LP's point moved to x = 1."""
    with mock.patch.object(parametric_explore, "rational_point", lambda rows, fixed, x: (Fraction(1),)):
        return _solve_region(family, (Fraction(0),))


def _unverified():
    with mock.patch.object(parametric_explore, "_verify_status", return_value=["planted"]):
        return _unbounded_certificate(UNBOUNDED, 0, (Fraction(0),), {}, ())


COVERED = RegionalCertificate(ParameterRegion(), (), (), ())
ORTHANT = (((Fraction(-1),), Fraction(0), False),)
PARAMETRIC = {
    "tensor_engine.parametric_explore:_SparseFactorization.add": guards(_factorization, (1, 1), [(1, 2)]),
    "tensor_engine.parametric_explore:_SparseFactorization.solve": _keyed(
        lambda values=(1,): _factorization(*values, solve=True), [{"values": ()}]),
    "tensor_engine.parametric_explore:_explore": (*_checked(_rejected, BELOW), *_checked(_uncovered, BELOW)),
    "tensor_engine.parametric_explore:_explore_symbolic": (*_checked(_rejected, SYMBOLIC),
                                                            *_checked(_uncovered, SYMBOLIC)),
    "tensor_engine.parametric_explore:_explore_disjunction": _checked(_rejected, CHOSEN),
    "tensor_engine.parametric_explore:_explore_disjunction.<locals>.add_at": Plant(
        _without_relaxation, lambda: explore(CHOSEN), raises=ValueError),
    "tensor_engine.parametric_explore:_explore_branched_relaxation": _checked(_rejected, EITHER),
    "tensor_engine.parametric_explore:_split_tree": guards(
        lambda *certificates: _split_tree((), certificates, 1, path=ORTHANT), (COVERED,), [()], _Uncovered),
    "tensor_engine.parametric_explore:_solve_region": (
        *guards(lambda family: _solve_region(family, (Fraction(0),)), (BELOW,), [(replace(INFEASIBLE, order=()),)]),
        *guards(_misplaced, (BELOW,), [(replace(BELOW, rows=(ParametricRow({0: Fraction(1)}, form(0, 0)),),
                                                           order=()),)])),
    "tensor_engine.parametric_explore:_unbounded_certificate": (
        *guards(lambda family, fixed: _unbounded_certificate(family, 0, (Fraction(0),), fixed, ()),
                (UNBOUNDED, {}), [(BELOW, {}), (SPLIT, {}), (PINNED, {})]),
        Plant(_unverified, lambda: _unbounded_certificate(UNBOUNDED, 0, (Fraction(0),), {}, ()), raises=ValueError)),
}


# ---- the delta rule, rope, scan, spatial transforms and bias ---------------------------------------------------
def _delta(fault=None):
    """q, k, v over (heads, dk / dv) with a per-head decay, through `Graph.delta_rule` misused by ``fault``."""
    g = Graph()
    heads, dk, dv = g.dim("heads", base_size=2), g.dim("dk", base_size=2), g.dim("dv", base_size=2)
    q, k, v = (g.input(name, (heads, dim), encoding="dense") for name, dim in (("q", dk), ("k", dk), ("v", dv)))
    decay, beta = g.input("decay", (heads,), encoding="dense"), g.input("beta", (heads,), encoding="dense")
    other = g.input("other", (dk,), encoding="dense")
    how = {"qk": {"k": v}, "v": {"v": other}, "beta": {"beta": q}, "decay": {"decay": other},
           "structural": {"decay": None, "memory": Mono.of(seq=1)}, "grows": {"memory": Mono.of(seq=1)},
           "envelope": {"memory": Envelope(((Mono(), Mono.of(seq=1)),)), "erase": False},
           "longer": {"memory": Mono.of(seq=1), "erase": False}}.get(fault, {})
    arguments = {"q": q, "k": k, "v": v, "decay": decay, "beta": beta, "memory": None, "erase": True} | how
    return g.delta_rule(arguments["q"], arguments["k"], arguments["v"], arguments["decay"], arguments["beta"], "o",
                        memory=arguments["memory"], erase=arguments["erase"])


@functools.cache
def _gated(decay: str, erase: bool = True):
    """`tests.test_delta_rule_gate_laws`' scan with its gate ``decay``: its op, and its model's context at T."""
    g = gated(decay, erase)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(GATE_BASE, {"width": RATIO}, {}))
    return g.tensors["o"].producer, replace(model.ctx, seq_len=T)


def _gate_law_pass(low=None):
    """A prediction pass through a per-head decay's gate law (`tests/test_delta_rule_gate_laws.graph`); ``low``
    replaces the low end of every certified act moment."""
    from tensor_engine import ADAM, constants, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.test_delta_rule_gate_laws import BASE, RATIO, SCALE, T, graph
    g = graph("head")
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, {"width": RATIO}, {}))
    certified = constants.act_moment_range
    with mock.patch.object(constants, "act_moment_range",
                           certified if low is None else lambda fn, p, r: (low, certified(fn, p, r)[1])):
        return model.predicted_rms(T, inputs={"c": SCALE ** 2})


def _uneven_gate_pass():
    """`_gate_law_pass` with every gate act's input law carrying per-coordinate moments (`laws.Coords`)."""
    from tensor_engine.defn.laws import Coords
    from tensor_engine.primitives import delta_rule
    real = delta_rule.gate_atoms

    def uneven(law, moments, ctx):
        pre = law and law.act and law.act.inputs[0]
        if ctx.moments and pre in ctx.moments:
            law_in = ctx.moments[pre]
            ctx = replace(ctx, moments={**ctx.moments, pre: replace(law_in, coords=Coords((), 0.0, law_in.rms ** 2))})
        return real(law, moments, ctx)
    with mock.patch.object(delta_rule, "gate_atoms", uneven):
        return _gate_law_pass()


def _predict(decay="input", erase=True, beta=(0.5, 0.9), gate=(0.3, 0.8), **fields):
    op, ctx = _gated(decay, erase)
    return PRIMITIVES["delta_rule"].predict(op, [(1.0, 0.0)] * 3 + [beta, gate], replace(ctx, **fields))


def _rope_graph(frequencies=None, size=4) -> Graph:
    """x -> W -> rope over hd (fixed of base ``size``, or growing with width at None) -> W_out -> the loss."""
    g = Graph()
    hd = g.dim("hd", base_size=size, **{} if size else {"width": 1})
    x = g.input("x", g.dim("in", base_size=2), encoding="dense")
    g.loss(g.linear(g.rope(g.linear(x, hd, "W"), "r", hd, frequencies=frequencies), g.dim("out", base_size=2),
                    "W_out"))
    return g


def _rope(fault=None):
    g = Graph()
    hd = g.dim("hd", base_size=4)
    x = g.input("x", hd, encoding="dense")
    if fault == "positions":       # a 2-d position layout (height and width), as a traced BHWF input
        x.layout = ("batch", g.counts.seq, g.counts.seq, hd)
    return g.rope(x, "r", hd, buffer="b" if fault == "both" else None,
                  frequencies=(1.0, 0.5) if fault == "both" else None)


def _rope_model(base: int):
    g = _rope_graph(size=None)
    d = derive_for(g, SGD)
    return GraphModel(g, d, parameterize(d, SGD), Shape({"hd": base, "in": 2, "out": 2}, {"width": 1.0}, {}))


def _rope_backward(profile):
    op = _rope().producer
    rule = PRIMITIVES["rope"].first_step(op, [Stat(1.0)], None, StepContext(context(), 1, 4, frozenset()))
    return rule.backward(replace(Stat(1.0), profile=np.array(profile, dtype=float)))


class _Rotated(nn.Module):
    def __init__(self, width: int, differs: bool):
        super().__init__()
        self.width, self.differs = width, differs

    def forward(self, x):
        return rotary(x, inverse=self.width == 2) if self.differs else rotary(x)


def _rope_trace(fault=None):
    """`rotary` traced on (batch, positions, heads, 2 width); ``fault`` "roles" / "differs": a feature where the
    positions are, an inverse flag differing between builds."""
    return trace(lambda width: _Rotated(width, fault == "differs"),
                 lambda module: (torch.rand(2, 3, 2, 2 * module.width),), (2, 4),
                 {"x": "BFFF" if fault == "roles" else "BTFF"})


@functools.cache
def _rope_trace_call() -> tuple:
    """`Rope.trace`'s arguments in `_rope_trace`."""
    return calls(type(PRIMITIVES["rope"]), "trace", _rope_trace)[0][0]


def _odd_rope_trace():
    """`Rope.trace` again, its builder recording odd widths: a symbolic shape, which the execution's own check
    (`torch_ops.rope`, on int widths only) lets through."""
    rope, builder, node, args = _rope_trace_call()
    with mock.patch.object(builder, "sizes", lambda node, k: (3, 5)):
        return rope.trace(builder, node, args)


def _scan(fn="sum", axis=1, source="input"):
    g = Graph(seq=Mono.of(seq=1) if source == "long" else Mono())
    fixed, wide = g.dim("in", base_size=2), g.dim("d", width=1, base_size=2)
    x = {"unverified": lambda: g.reshape(g.input("x", fixed, encoding="dense"), (fixed,), "u", order=(0,)),
         "wide": lambda: g.input("x", wide, encoding="dense")}.get(source, lambda: g.input("x", fixed,
                                                                                         encoding="dense"))()
    return g.scan(x, "scanned", fn, axis)


def _scan_check(fn="sum", count: Mono = ONE, write: int = 1, available: bool = True):
    """`primitives.scan._check` of a position recurrence on a prefix of count ``count``, writing its state plus its
    input (``write`` 1) or the input alone."""
    d = term.feature(Graph().dim("d"))
    labels = (term.B, term.Label("p", term.POSITION, extent="infer", count=count), d)
    rec = term.recurrence((term.Input(labels, 0),), (term.B, d), labels, ONE,
                          lambda s, v: (term.co("add", s, v) if write else v,) * 2, "prefix")
    with mock.patch.object(core, "available", lambda: available):
        return scan._check(rec, fn, 1, labels)


def _scan_defn(program):
    """`Scan.defn` of a fixed prefix sum whose recorded program is ``program``."""
    op = _scan().producer
    return PRIMITIVES["scan"].defn(replace(op, attrs={**op.attrs, "program": program}))


def _spatial(transform, input_shape=None):
    g = Graph()
    return g.spatial_transform(g.input("x", g.dim("c", base_size=2), encoding="dense"), "t", transform, input_shape)


def _spatial_run(transform, crop=False):
    op = _spatial(transform).producer
    op.attrs["crop"] = crop
    return PRIMITIVES["spatial_transform"].defn(op).executes_as([torch.ones(1, 3)], None, context())


def _bias(**how):
    g = Graph()
    d, e = g.dim("d", base_size=4), g.dim("e", base_size=8)
    return g.bias(g.input("x", d, encoding="dense"), "b", **how).producer, e


def _slice_bounds(expected: int):
    op, _ = _bias(param_slice=(Fraction(0), Fraction(1, 2)), param_dims=(Dim("e", Mono(), 8),))
    ctx = SimpleNamespace(size=lambda d: expected if d in op.output.dims else 8)
    return PRIMITIVES[op.kind].validate_shape(op, ctx)


def _crop_extent(n: int):
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    op = g.slice(x, (g.dim("half", width=1),), "cut", select={0: (0, Fraction(1, 2))}).producer
    return PRIMITIVES[op.kind].validate_shape(op, SimpleNamespace(size=lambda dim: n))


def _repeat_extent(want: int):
    g = Graph()
    d, out = g.dim("d"), g.dim("out")
    op = g.expand(g.input("x", d, encoding="dense"), (out,), "copies", new=()).producer
    return PRIMITIVES[op.kind].validate_shape(op, SimpleNamespace(size=lambda axis: 2 if axis == d else want))


def _offset_first_step(c: float):
    """The first step of the offset ``x + c`` for a deterministic input x = 1 (RMS 1, mean 1 per RMS, kurtosis 1)."""
    g, x = _dense()
    op = g.offset(x, "y", value=c).producer
    return PRIMITIVES["offset"].first_step(op, [Stat(1.0, kurt=1.0, along=Along(1.0))], None,
                                           StepContext(context(), 2, 4, frozenset()))


PRIMITIVE = {
    "tensor_engine.primitives.feature_softmax:_root": guards(feature_softmax._root, (8, 1.0), [(8, 3.0)],
                                                             FirstStepRefused),
    "tensor_engine.primitives.lerp:_root_mean": (
        Plant(lambda: lerp._root_mean(1.0, 1.0, 1e6), lambda: lerp._root_mean(1.0, 1.0, 1.0), raises=FirstStepRefused,
              core=True),),
    "tensor_engine.step_constants:shift_rule": guards(_offset_first_step, (0.5,), [(-1.0,)],
                                                                FirstStepRefused),
    "tensor_engine.step_constants:enclosed_midpoint": guards(
        enclosed_midpoint, ("E x", 1.0, 1.04), [("E x", 1.0, 2.0), ("E x", -1.0, 1.0), ("E x", -2.0, -1.0)],
        FirstStepRefused),
    "tensor_engine.softmax_moments:MehlerSeries.__init__": guards(
        MehlerSeries, (2, 0.0, BACKWARD), [(1, 1.0, BACKWARD)], DerivationError),
    "tensor_engine.primitives.delta_rule:DeltaRule.delta_rule": (
        *_keyed(_delta, [{"fault": f} for f in ("qk", "v", "beta", "decay", "structural", "longer")]),
        *_keyed(_delta, [{"fault": "grows"}, {"fault": "envelope"}], DerivationError)),
    "tensor_engine.defn.rec:moments": _keyed(
        _predict, [{"beta": (0.5, -0.1)}, {"erase": False, "gate": (2.0, 0.9)}], FirstStepRefused),
    "tensor_engine.primitives.delta_rule:gate_atoms": (
        *_keyed(_predict, [{"decay": "bottleneck", "init_law": InitLaw.UNIFORM}, {"decay": "bottleneck"}],
                DerivationError),
        Plant(lambda: _gate_law_pass(0.0), _gate_law_pass, raises=DerivationError, core=True),
        Plant(_uneven_gate_pass, _gate_law_pass, raises=DerivationError, core=True)),
    "tensor_engine.primitives.rope:Rope.rope": (*_keyed(_rope, [{"fault": "both"}]),
                                                *_keyed(_rope, [{"fault": "positions"}], DerivationError)),
    "tensor_engine.defn.extents:crop_grid": guards(_crop_extent, (6,), [(5,)]),
    "tensor_engine.defn.extents:validate": (
        *guards(_crop_extent, (6,), [(5,)]),
        *guards(_rope_model, (4,), [(3,)]),
        *guards(_slice_bounds, (4,), [(3,)]),
        *guards(_repeat_extent, (4,), [(3,)]),
        *guards(_validate_shape, (2,), [(1,)]),
        Plant(lambda: _concat_shape(both=10), _concat_shape, raises=ValueError)),
    "tensor_engine.primitives.rope:Rope.trace": (Plant(_odd_rope_trace, _rope_trace, raises=ValueError),
                                                 *_keyed(_rope_trace, [{"fault": "roles"}, {"fault": "differs"}],
                                                         FrontendError)),
    "tensor_engine.primitives.rope:Rope.limit": guards(
        lambda *frequencies: _limit(_rope_graph(frequencies)).forward(TOKENS, inputs=DENSE), (1.0, 0.5), [(1.0,)]),
    "tensor_engine.primitives.rope:Rope.first_step.<locals>.backward": guards(
        _rope_backward, ((1, 1, 1, 1),), [((1, 1, 2, 2),)], UnsupportedFirstStepError),
    "tensor_engine.primitives.scan:Scan.scan": (
        *_keyed(_scan, [{"fn": "max"}, {"source": "unverified"}, {"axis": 5}]),
        *_keyed(_scan, [{"axis": 0}, {"axis": 2, "source": "wide"}, {"source": "long"}], DerivationError)),
    "tensor_engine.primitives.scan:Scan.defn": guards(_scan_defn, (None,), [("unchecked",)], DerivationError),
    # no core; a position count that is no fixed nonempty one; no position sum; a write that reads no state
    "tensor_engine.primitives.scan:_check": guards(
        _scan_check, (), [("sum", ONE, 1, False), ("sum", Mono.of(seq=1)), ("prod",), ("sum", ONE, 0)],
        DerivationError),
    "tensor_engine.primitives.spatial_transform:SpatialTransform.spatial_transform": guards(
        _spatial, (("roll", (1,), (1,)), ("batch", 3, 2)), [(("roll", (1,), (1,)),)]),
    "tensor_engine.primitives.spatial_transform:SpatialTransform.defn": guards(
        lambda transform: PRIMITIVES["spatial_transform"].defn(_spatial(transform).producer), (("pad", (1, 1), 0.0),),
        [(("twist",),)]),
    "tensor_engine.primitives.spatial_transform:SpatialTransform.defn.<locals>.execute": guards(
        _spatial_run, ((("pad", (("add", -1, 0), 0), 0.0)), True), [(("pad", (("add", -5, 0), 0), 0.0), True)],
        UnsupportedMeasurementError),
    "tensor_engine.primitives.spatial_transform:_moved_axes": guards(_moved_axes, (("roll", (1,), (1,)), 2),
                                                                      [(("twist",), 2)]),
    "tensor_engine.primitives.bias:Bias.bias": _keyed(lambda **how: _bias(**how), [
        {"param_slice": (Fraction(0), Fraction(1, 2))},
        {"param_slice": (Fraction(1, 2), Fraction(0)), "param_dims": (Dim("e", Mono(), 8),)}]),
    "tensor_engine.defn.extents:crop_bounds": guards(_slice_bounds, (4,), [(3,)]),
}

NOT_CHECKS = {f"tensor_engine.primitives.{key}": "unplantable: it refuses unconditionally, so no clean case returns"
              for key in ("scan:Scan.predict", "spatial_transform:SpatialTransform.predict",
                          "spatial_transform:SpatialTransform.limit_fluctuation")}

PLANTS = GRAPH | NUMERICS | LIMIT | ROUTE | PARAMETRIC | PRIMITIVE
