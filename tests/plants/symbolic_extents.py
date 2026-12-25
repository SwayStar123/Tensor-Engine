"""Plants of `tensor_engine.symbolic_extents`: a scalar's exact expression over the extents, constant or not."""
from __future__ import annotations

import sympy
import torch
import torch.fx as fx
from torch import nn

from tensor_engine import symbolic_extents
from tensor_engine.symbolic_extents import Unread
from tests.plants import Plant, guards

T = sympy.Symbol("T", integer=True)


class _Scaled(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale(x.shape[0], x.shape[1])


def _scale(scale) -> tuple[symbolic_extents.Run, str]:
    """A symbolic run of ``x * scale(B, T)`` traced at B = 4, T = 16, and the scale's node."""
    run = symbolic_extents.run(fx.symbolic_trace(_Scaled(scale)), {"x": torch.randn(4, 16, 3)},
                               {"x": {0: "batch", 1: "pos"}}, str)
    return run, [name for name, value in run.values.items() if isinstance(value, symbolic_extents.SCALARS)][-1]


def _refutation(scale) -> str | None:
    run, name = _scale(scale)
    return run.refutation(name)


def _varies(scale) -> str | None:
    run, name = _scale(scale)
    return run.varies(run.values[name])


def _sparse(b, t):
    return t // 100 + 1


def _constant(b, t):
    return (2 * t + 2) // (t + 1)


PLANTS = {
    # 1 + T // 100 is 2 at T = 100, (B + 100) // 100 at B = 100
    "tensor_engine.symbolic_extents:Run.refutation": Plant(fault=lambda: _refutation(_sparse),
                                                           clean=lambda: _refutation(_constant)),
    "tensor_engine.symbolic_extents:Run.varies": tuple(
        Plant(fault=lambda scale=scale: _varies(scale), clean=lambda: _varies(_constant))
        for scale in (_sparse, lambda b, t: (b + 100) // 100)),
    "tensor_engine.symbolic_extents:converted": guards(symbolic_extents.converted, (T // 2 + 1,), [(sympy.sin(T),)],
                                                       Unread),
    "tensor_engine.symbolic_extents:_negated": guards(symbolic_extents._negated, (sympy.Le(T, 3),), [(T,)], Unread),
}
