"""Planted faults of the Core ATen reader's refusals (`tensor_engine.aten_lowering`)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import Graph, aten_lowering, frontend, trace
from tensor_engine.defn import correspondence, term
from tensor_engine.defn.bounds import CountRatio, NominalCount
from tensor_engine.errors import FrontendError
from tensor_engine.exponents import ONE, Mono
from tests.plants import Plant

_GRAPH = Graph()
_D, _E = _GRAPH.dim("d", base_size=6), _GRAPH.dim("e", base_size=6)
_X = (term.B, term.P, term.feature(_D))


def _read(fn, *shapes, labels=(_X, _X)):
    """``fn`` lowered at each build's ``shapes`` (one tuple per build) and read over inputs labelled ``labels``."""
    gms = [aten_lowering.lower(fn, [torch.randn(shape) for shape in build]) for build in shapes]
    return aten_lowering.to_term(gms, [aten_lowering.Lowered(term.Input(lab, k), list(lab))
                                       for k, lab in enumerate(labels[:len(shapes[0])])])


def _listed():
    """A lowered maximum with its second operand wrapped in a list (no Core ATen tensor op lowers with one)."""
    gm = aten_lowering.lower(torch.maximum, [torch.randn(shape) for shape in _TWO])
    node = next(n for n in gm.graph.nodes if n.op == "call_function")
    node.args = (node.args[0], [node.args[1]])
    return aten_lowering.to_term([gm], [aten_lowering.Lowered(term.Input(_X, k), list(_X)) for k in range(2)])


_TABLE = torch.arange(6.0)       # a tensor constant of the lowered graph
_ONE = ((2, 3, 6),)
_TWO = ((2, 3, 6), (2, 3, 6))

_W, _V = _GRAPH.dim("w", base_size=6, width=1), _GRAPH.dim("v", base_size=6, width=1)     # equal counts
_F = term.feature(_W)


def _unscale(how="sum", correction=CountRatio((_W,)), factor=-_W.size):
    """`_checked_unscaled` on a reduction's ``how``, times its ``Fac`` and count ``correction``."""
    body = term.red(how, (_F,), term.Input((*_X[:2], _F), 0))
    emitted = term.co("mul", term.co("mul", body, term.Fac()), term.Const((), correction, scale=ONE))
    return correspondence._checked_unscaled(emitted, SimpleNamespace(factor=factor))


def _refused(out):
    return isinstance(out, term.Co)       # the emission as it came


def _mean(out):
    return isinstance(out, term.Red) and out.how == "mean"


_S = (term.Label("w#0", term.STORAGE), term.Label("w#1", term.STORAGE))         # a parameter's axes
_ROWS = (term.B, term.feature(_D))
_K = term.Label("k", term.KEY)
_PAIR = (term.position(ONE), term.Label("k", term.KEY, count=ONE))
_BOUND = SimpleNamespace(matrix=lambda x, w, axis: x, bias=lambda y, b: y,        # a contraction's binders
                         pair=lambda q, i, k, j, query_sizes, key_sizes: _PAIR)


def _lowered(labels, index=0, torch_order=None):
    return aten_lowering.Lowered(term.Input(labels, index), list(torch_order or labels))


def _scores(subscripts, *operands):
    """`_ein` of ``operands`` (each one build of shape (2, 3, 6)) with the binders above."""
    return aten_lowering._ein(subscripts, *operands, parameters=_BOUND, sizes=[[(2, 3, 6)]] * len(operands))


def _addmm(beta=1, bias=_S[:1]):
    return aten_lowering._addmm({"self": _lowered(bias, 2), "mat1": _lowered(_ROWS), "mat2": _lowered(_S, 1),
                                 "beta": beta, "alpha": 1, "parameters": _BOUND,
                                 "sizes": {"mat1": [(6, 6)], "mat2": [(6, 6)]}})


def _linear_bias(shape=(6,), kind="param"):
    """`_Builder.linear_bias` of a ``kind`` bias of ``shape`` onto 6 output features."""
    bias = frontend.Value(None, [], kind=kind, param="b")
    builder = SimpleNamespace(mapped_parameter=lambda x: [torch.zeros(shape)], params=[{"b": torch.zeros(shape)}],
                              dim=lambda *sizes: _D, parameter_bias=lambda *args, **kwargs: "biased")
    return frontend._Builder.linear_bias(builder, SimpleNamespace(name="linear"), None, bias, (2,), [6])


def _score_pair(roles=("pos", "keys")):
    """`_Builder.score_pair` of scores whose position axes have ``roles`` (a key axis: "keys")."""
    axes = [frontend.Axis("batch"), *(frontend.Axis("pos", keys=role == "keys") for role in roles)]
    builder = SimpleNamespace(score_counts=lambda n, q, k, qs, ks: dict(keys=ONE, queries=ONE, key_count=None),
                              sizes=lambda m, k: (3,))
    return frontend._Builder.score_pair(builder, SimpleNamespace(name="bmm", target=torch.bmm),
                                        SimpleNamespace(name="scores"), frontend.Value(None, axes))


def _region_axis(operand):
    region = SimpleNamespace(inputs=[(_lowered(_X), frontend.Value(None, [frontend.Axis("batch"), frontend.Axis("pos"),
                                                                          frontend.Axis("feat", _D)]))])
    return frontend._LoweredRegion.axis(region, operand, 1)


def _scale(free=False):
    """`_LoweredRegion.scale` of a traced linear op, its multiplier made free if ``free``."""
    traced = trace(lambda w: nn.Sequential(nn.Linear(8, w), nn.Linear(w, 4)), lambda m: (torch.randn(2, 8),), (8, 16),
                   {"input_1": "BF"})
    op = next(op for op in traced.graph.ops if op.has_factor)
    if free:
        op.attrs["factor"] = None
    region = SimpleNamespace(bound=lambda y: SimpleNamespace(tensor=SimpleNamespace(producer=op)),
                             b=SimpleNamespace(factor=lambda *values: Mono.from_dict({}), records=[None]))
    return frontend._LoweredRegion.scale(region, "y", 2.0)


def _bound(torch_order=None):
    return frontend._LoweredRegion.bound(SimpleNamespace(inputs=[(None, "value")]), _lowered(_X, 0, torch_order))


NOT_CHECKS = {"tensor_engine.aten_lowering:activation": "the registry activation an ATen call executes, or None"}

PLANTS = {
    "tensor_engine.defn.correspondence:_checked_unscaled": tuple(
        Plant(fault, clean, fired=_refused, silent=_mean) for fault, clean in (
            (lambda: _unscale("mean"), _unscale),                     # mean / n executed is no mean
            (lambda: _unscale(factor=ONE), _unscale),
            (lambda: _unscale(correction=CountRatio((_V,))), _unscale),
            (lambda: _unscale("sum", NominalCount(_W.size)), lambda: _unscale("mean", NominalCount(_W.size))))),
    "tensor_engine.aten_lowering:_expand": Plant(
        lambda: aten_lowering._expand(term.Input(_X[::2], 0), list(_X)),        # a position axis
        lambda: aten_lowering._expand(term.Input(_X[:2], 0), list(_X)), raises=FrontendError),
    "tensor_engine.aten_lowering:_maximum": Plant(
        lambda: _read(lambda x: x.amax(-1), _ONE, ((2, 3, 12),)), lambda: _read(lambda x: x.amax(-1), _ONE),
        raises=FrontendError),
    "tensor_engine.aten_lowering:_broadcast": Plant(
        lambda: _read(torch.add, _TWO, labels=(_X, (term.B, term.P, term.feature(_E)))),
        lambda: _read(torch.add, _TWO), raises=FrontendError),
    "tensor_engine.aten_lowering:_reduce": tuple(
        Plant(fault, lambda: _read(lambda x: x.var(-1), _ONE), raises=FrontendError) for fault in (
            lambda: _read(lambda x: x.sum(-1, dtype=torch.float64), _ONE),
            lambda: _read(lambda x: x.mean(0), _ONE))),
    "tensor_engine.aten_lowering:_variance": tuple(
        Plant(fault, lambda: _read(lambda x: x.var(-1), _ONE), raises=FrontendError) for fault in (
            lambda: _read(lambda x: x.var(-1), _ONE, ((2, 3, 12),)),
            lambda: _read(lambda x: x.var(-1), ((2, 3, 1),)))),
    "tensor_engine.aten_lowering:literal": Plant(
        lambda: _read(lambda x: F.hardtanh(x, -math.inf, 1), _ONE), lambda: _read(lambda x: F.hardtanh(x, -1, 1), _ONE),
        raises=FrontendError),
    "tensor_engine.aten_lowering:result_axes": Plant(
        lambda: aten_lowering.result_axes(_lowered(_X), list(_X), set(_X[:2])),
        lambda: aten_lowering.result_axes(_lowered(_X), list(_X), set(_X)), raises=FrontendError),
    "tensor_engine.aten_lowering:_ein": tuple(
        Plant(fault, clean, raises=FrontendError) for fault, clean in (
            (lambda: aten_lowering._ein("ij,jk->ik", _lowered(_S, 1), _lowered(_ROWS), parameters=_BOUND),
             lambda: aten_lowering._ein("ij,jk->ik", _lowered(_ROWS), _lowered(_S, 1), parameters=_BOUND)),
            (lambda: aten_lowering._ein("ij,jk->ki", _lowered(_ROWS), _lowered(_S, 1), parameters=_BOUND),
             lambda: aten_lowering._ein("ij,jk->ik", _lowered(_ROWS), _lowered(_S, 1), parameters=_BOUND)),
            (lambda: _scores("bji,bjk->bik", _lowered(_X), _lowered(_X, 1)),             # a feature twice
             lambda: _scores("bij,bkj->bik", _lowered(_X), _lowered(_X, 1))),            # pairwise scores
            (lambda: _scores("bij,bkj->bik", _lowered(_X), _lowered((*_X[:2], term.feature(_E)), 1)),
             lambda: _scores("bij,bkj->bik", _lowered(_X), _lowered(_X, 1))),
            (lambda: _scores("bij,bjk->bik", _lowered(_X, 0, (term.B, None, _X[2])),
                             _lowered(_X[::-1], 1, (term.B, _X[2], term.P))),
             lambda: _scores("bij,bjk->bik", _lowered(_X), _lowered(_X[::-1], 1, (term.B, _X[2], term.P)))))),
    "tensor_engine.aten_lowering:_named": Plant(
        lambda: aten_lowering._named(term.co("mul", term.Input(_X, 0), term.Input(_X, 0)), {term.P: _K}),
        lambda: aten_lowering._named(term.Input(_X, 0), {term.P: _K}), raises=FrontendError),
    "tensor_engine.aten_lowering:_addmm": tuple(
        Plant(fault, _addmm, raises=FrontendError) for fault in (lambda: _addmm(beta=0.5), lambda: _addmm(bias=_S))),
    "tensor_engine.frontend:_Builder.linear_bias": tuple(
        Plant(fault, _linear_bias, raises=FrontendError) for fault in (
            lambda: _linear_bias((1,)), lambda: _linear_bias(kind="float"))),
    "tensor_engine.frontend:_Builder.score_pair": Plant(
        lambda: _score_pair(("keys", "pos")), _score_pair, raises=FrontendError),
    "tensor_engine.frontend:_LoweredRegion.axis": Plant(
        lambda: _region_axis(aten_lowering.Lowered(term.co("neg", term.Input(_X, 0)), list(_X))),
        lambda: _region_axis(_lowered(_X)), raises=FrontendError),
    "tensor_engine.frontend:_LoweredRegion.scale": Plant(lambda: _scale(free=True), _scale, raises=FrontendError),
    "tensor_engine.frontend:_LoweredRegion.bound": Plant(
        lambda: _bound((term.B, _X[2], term.P)), _bound, raises=FrontendError),
    "tensor_engine.aten_lowering:to_term": tuple(
        Plant(fault, lambda: _read(torch.expm1, _ONE), raises=FrontendError) for fault in (
            lambda: _read(torch.atan, _ONE), lambda: _read(lambda x: torch.complex(x, x), _ONE), _listed,
            lambda: _read(torch.pow, _TWO),
            lambda: _read(lambda x: x + _TABLE, _ONE),
            lambda: _read(lambda x: torch.aminmax(x, dim=-1), _ONE),
            lambda: _read(lambda x: x.dim(), _ONE),
            lambda: aten_lowering.to_term([aten_lowering.lower(torch.exp, [torch.randn(6, 6)])], [_lowered(_S)]))),
}
