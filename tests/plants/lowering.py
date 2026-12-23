"""Planted faults of the Core ATen reader's refusals (`tensor_engine.aten_lowering`)."""
from __future__ import annotations

import math
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from tensor_engine import Graph, aten_lowering, core
from tensor_engine.defn import correspondence, term
from tensor_engine.defn.bounds import CountRatio, NominalCount
from tensor_engine.errors import FrontendError
from tensor_engine.exponents import ONE
from tests.plants import Plant
from tests.test_aten_lowering import _dim

_GRAPH = Graph()
_D, _E = _GRAPH.dim("d", base_size=6), _GRAPH.dim("e", base_size=6)
_X = (term.B, term.P, term.feature(_D))


def _read(fn, *shapes, labels=(_X, _X)):
    """``fn`` lowered at each build's ``shapes`` (one tuple per build) and read over inputs labelled ``labels``."""
    gms = [aten_lowering.lower(fn, [torch.randn(shape) for shape in build]) for build in shapes]
    return aten_lowering.to_term(gms, [aten_lowering.Lowered(term.Input(lab, k), list(lab))
                                       for k, lab in enumerate(labels[:len(shapes[0])])], _dim)


_A = torch.ops.aten
_G = (term.B, term.P, term.feature(_dim((2,))), term.feature(_dim((3,))))     # a (2, 3, 2, 3) operand
_N = term.feature(_dim((4,)))


def _certify(law=aten_lowering._permute, target=None):
    """`certify` of ``law`` proposed for a feature transpose lowered at one build, its call's target ``target``."""
    gm = aten_lowering.lower(lambda x: _A.permute(x, [0, 1, 3, 2]), [torch.randn(2, 3, 2, 3)])
    node = next(n for n in gm.graph.nodes if n.op == "call_function")
    a = aten_lowering.arguments(node)
    if target:
        node.target, node.args = target, node.args[:1]
    return aten_lowering.certify(node, [node], aten_lowering.Lowered(term.Input(_G, 0), list(_G)),
                                 lambda x: law(x, a, None, None, _dim))


def _copied(x, *rest):
    """The transpose proposed with a copy along an axis the output lacks."""
    t = aten_lowering._permute(x, *rest)
    return aten_lowering.Lowered(term.move([*t.term.labels, _N], term.Bc(_N, _N.dim), t.term), t.labels)


def _without_core():
    with mock.patch.object(core, "_LIB", None):
        return _certify()


def _axes(labels, torch_order, operand=_X[:2]):
    """`result_axes` of a term labelled ``labels`` read in ``torch_order`` from an operand labelled ``operand``."""
    out = aten_lowering.Lowered(term.Input(labels, 0), list(torch_order))
    return aten_lowering.result_axes(out, [(list(operand), ["axis"] * len(operand))], lambda lab: "feat", "singleton")


def _listed():
    """A lowered maximum with its second operand wrapped in a list (no Core ATen tensor op lowers with one)."""
    gm = aten_lowering.lower(torch.maximum, [torch.randn(shape) for shape in _TWO])
    node = next(n for n in gm.graph.nodes if n.op == "call_function")
    node.args = (node.args[0], [node.args[1]])
    return aten_lowering.to_term([gm], [aten_lowering.Lowered(term.Input(_X, k), list(_X)) for k in range(2)], _dim)


def _replayed(other):
    """A feature split read at a (2, 3, 6) build and certified on ``other`` lowered at a replayed (5, 3, 6)."""
    split = lambda x: x.view(*x.shape[:2], 2, 3)        # noqa: E731
    return aten_lowering.to_term([aten_lowering.lower(split, [torch.randn(2, 3, 6)])],
                                 [aten_lowering.Lowered(term.Input(_X, 0), list(_X))], _dim,
                                 [aten_lowering.lower(other or split, [torch.randn(5, 3, 6)])])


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


NOT_CHECKS = {"tensor_engine.aten_lowering:activation": "the registry activation an ATen call executes, or None"}

PLANTS = {
    "tensor_engine.defn.correspondence:_checked_unscaled": tuple(
        Plant(fault, clean, fired=_refused, silent=_mean) for fault, clean in (
            (lambda: _unscale("mean"), _unscale),                     # mean / n executed is no mean
            (lambda: _unscale(factor=ONE), _unscale),
            (lambda: _unscale(correction=CountRatio((_V,))), _unscale),
            (lambda: _unscale("sum", NominalCount(_W.size)), lambda: _unscale("mean", NominalCount(_W.size))))),
    "tensor_engine.aten_lowering:_view": tuple(
        Plant(fault, lambda: _read(lambda x: x.view(2, 3, 2, 3), _ONE), raises=FrontendError) for fault in (
            lambda: _read(lambda x: x.view(2, 1, 6), ((2, 1, 6),)),      # a labelled axis of extent 1
            lambda: _read(lambda x: x.view(6, 6), _ONE),                 # batch and positions merged
            lambda: _read(lambda x: x.view(2, 6, 3), ((2, 6, 3),), labels=((term.B, term.feature(_D), term.P),)))),
    "tensor_engine.aten_lowering:_squeeze": tuple(
        Plant(fault, lambda: _read(lambda x: x.unsqueeze(1).squeeze(1), _ONE), raises=FrontendError) for fault in (
            lambda: _read(lambda x: x.squeeze(1), ((2, 1, 6),)),)),
    "tensor_engine.aten_lowering:_fixed_feature": tuple(
        Plant(fault, lambda: _read(lambda x: x.select(-1, 2), _ONE), raises=FrontendError) for fault in (
            lambda: _read(lambda x: x.select(1, 0), _ONE),
            lambda: _read(lambda x: x.select(-1, 0), _ONE, labels=((*_X[:2], _F),)))),
    "tensor_engine.aten_lowering:certify": tuple(
        Plant(fault, _certify, raises=FrontendError) for fault in (
            lambda: _certify(lambda x, *rest: x),                      # the identity proposed for a transpose
            lambda: _certify(_copied),
            lambda: _certify(target=_A.neg.default), _without_core)),   # an op reading values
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
    "tensor_engine.aten_lowering:result_axes": tuple(
        Plant(fault, lambda: _axes(_X, _X), raises=FrontendError) for fault in (
            lambda: _axes(_X, _X[::-1]), lambda: _axes(_X[:2], _X[:2], _X[:1]))),
    "tensor_engine.aten_lowering:to_term": tuple(
        Plant(fault, lambda: _read(torch.expm1, _ONE), raises=FrontendError) for fault in (
            lambda: _read(torch.atan, _ONE), lambda: _read(lambda x: torch.complex(x, x), _ONE), _listed,
            lambda: _read(torch.pow, _TWO),
            lambda: _read(lambda x: x + _TABLE, _ONE),
            lambda: _read(lambda x: torch.aminmax(x, dim=-1), _ONE),
            lambda: _read(lambda x: x.dim(), _ONE),
            lambda: _read(lambda x: x.squeeze(1), ((2, 1, 6),), ((2, 3, 6),)))) +      # its rank differs by build
    (Plant(lambda: _replayed(lambda x: x.view(*x.shape[:2], 2, 3).neg()), lambda: _replayed(None),
           raises=FrontendError),),
}
