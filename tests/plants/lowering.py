"""Planted faults of the Core ATen reader's refusals (`tensor_engine.aten_lowering`)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from tensor_engine import Graph, aten_lowering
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


def _unscale(how="sum", correction=CountRatio((_W,)), factor=-_W.size, facs=1, groups=1, scale=ONE):
    """`_checked_unscaled` on a reduction's ``how`` in ``groups``, times ``facs`` ``Fac``s and the count ``correction``
    (None: none) growing as ``scale``."""
    emitted = term.red(how, (_F,), term.Input((*_X[:2], _F), 0), groups=groups)
    for _ in range(facs):
        emitted = term.co("mul", emitted, term.Fac())
    if correction is not None:
        emitted = term.co("mul", emitted, term.Const((), correction, scale=scale))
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
            (lambda: _unscale("sum", NominalCount(_W.size)), lambda: _unscale("mean", NominalCount(_W.size))),
            (lambda: _unscale(facs=2), _unscale),                     # two multipliers
            # no count correction: only a unit multiplier leaves the mean as it is
            (lambda: _unscale("mean", None), lambda: _unscale("mean", None, ONE)),
            (lambda: _unscale(groups=2), _unscale),                   # a grouped sum's count is no mean's
            # a correction growing, not nominal / executed: past the cases, against the last one matching
            (lambda: _unscale(scale=Mono.of(width=1)), lambda: _unscale("mean", NominalCount(_W.size))))),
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
        lambda: aten_lowering.result_axes(aten_lowering.Lowered(term.Input(_X, 0), list(_X)), list(_X[:2])),
        lambda: aten_lowering.result_axes(aten_lowering.Lowered(term.Input(_X, 0), list(_X)), list(_X)),
        raises=FrontendError),
    "tensor_engine.aten_lowering:to_term": tuple(
        Plant(fault, lambda: _read(torch.expm1, _ONE), raises=FrontendError) for fault in (
            lambda: _read(torch.atan, _ONE), lambda: _read(lambda x: torch.complex(x, x), _ONE), _listed,
            lambda: _read(torch.pow, _TWO),
            lambda: _read(lambda x: x + _TABLE, _ONE),
            lambda: _read(lambda x: torch.aminmax(x, dim=-1), _ONE),
            lambda: _read(lambda x: x.dim(), _ONE))),
}
