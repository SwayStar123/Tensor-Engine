"""Plants of `tensor_engine.symbolic_extents`: a scalar's exact expression over the extents, constant or not, and a
run that is another run at other extents."""
from __future__ import annotations

import sympy
import torch
import torch.fx as fx
from torch import nn

from tensor_engine import symbolic_extents
from tensor_engine.symbolic_extents import Unread
from tests.plants import Plant, guards

T = sympy.Symbol("x_1", integer=True)
SYMBOLS = {("x", 0): sympy.Symbol("batch", integer=True), ("x", 1): T}


class _Body(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, x):
        return self.body(x)


def _run(body, positions: int = 16) -> symbolic_extents.Run:
    """A symbolic run of ``body`` traced at B = 4, T = ``positions``."""
    return symbolic_extents.run(fx.symbolic_trace(_Body(body)), {"x": torch.randn(4, positions, 3)}, SYMBOLS)


def _refutation(scale) -> str | None:
    """Why ``x * scale(B, T)``'s scale is not one number wherever its run's guards hold."""
    run = _run(lambda x: x * scale(x.shape[0], x.shape[1]))
    name = [name for name, value in run.values.items() if isinstance(value, symbolic_extents.SCALARS)][-1]
    return run.refutation(name, sympy.And(*run.guards()[0].values()), lambda s: [frozenset([s])], str)


def _differs(body) -> str | None:
    return _run(body).differs(_run(body, 17))


def _constant(b, t):
    return (2 * t + 2) // (t + 1)


PLANTS = {
    # 1 + T // 100 is 2 at T = 100, (B + 100) // 100 at B = 100
    "tensor_engine.symbolic_extents:Run.refutation": tuple(
        Plant(fault=lambda scale=scale: _refutation(scale), clean=lambda: _refutation(_constant))
        for scale in (lambda b, t: t // 100 + 1, lambda b, t: (b + 100) // 100)),
    # T read as a literal into a tensor (torch then computes with 16: the later T // 100 + 1 is the number 1); 2 T
    # after it, the number 32; a table of 16 rows, where the run stops at T = 17
    "tensor_engine.symbolic_extents:Run.differs": tuple(
        Plant(fault=lambda body=body: _differs(body), clean=lambda: _differs(lambda x: x * (x.shape[1] // 100 + 1)))
        for body in (lambda x: x * x.new_tensor(x.shape[1]) * (x.shape[1] // 100 + 1),
                     lambda x: x * x.new_tensor(x.shape[1]) * (x.shape[1] * 2),
                     lambda x: x[:, :, :1] + torch.ones(16, 3))),
    "tensor_engine.symbolic_extents:converted": guards(symbolic_extents.converted, (T // 2 + 1,), [(sympy.sin(T),)],
                                                       Unread),
    "tensor_engine.symbolic_extents:_negated": guards(symbolic_extents._negated, (sympy.Le(T, 3),), [(T,)], Unread),
}
