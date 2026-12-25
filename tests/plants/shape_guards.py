"""Plants of `tensor_engine.shape_guards`: reading a Dynamo guard and deciding where it is false."""
from __future__ import annotations

import sympy

from tensor_engine import shape_guards
from tensor_engine.shape_guards import Unsolved
from tests.plants import Plant, guards

T, U = (sympy.Symbol(name, integer=True) for name in "TU")
SIZES = {("x", 1): T}


def _formula(guard: str, fixed=lambda source: 3):
    return shape_guards.formula(guard, SIZES, fixed)


def _no_base(source: str) -> int:
    if "_base" in source:
        raise AttributeError("no view base")
    return 3


NOT_CHECKS = {"tensor_engine.shape_guards:_encoded": "a guard in the core's syntax, or None outside it"}

PLANTS = {
    "tensor_engine.shape_guards:formula": Plant(           # not Python source
        fault=lambda: _formula("L['x'].size()[1] <="), clean=lambda: _formula("L['x'].size()[1] <= 64"),
        raises=Unsolved),
    "tensor_engine.shape_guards:formula.<locals>.read": (
        Plant(fault=lambda: _formula("L['n'] <= L['x'].size()[1]"),      # a read outside the guard language
              clean=lambda: _formula("L['x'].size()[2] <= L['x'].size()[1]"), raises=Unsolved),
        Plant(fault=lambda: _formula("L['x'].size()[2] <= L['x'].size()[1]", lambda source: 2.5),   # a size not an int
              clean=lambda: _formula("L['x'].size()[2] <= L['x'].size()[1]"), raises=Unsolved),
        Plant(fault=lambda: _formula("L['x']._base.size()[1] <= 64", _no_base),      # a read that does not evaluate
              clean=lambda: _formula("L['x'].size()[2] <= 64", _no_base), raises=Unsolved)),
    # false at the traced T = 8: misread
    "tensor_engine.shape_guards:holding": guards(shape_guards.holding, (sympy.Le(T, 64), {T: 8}),
                                                 [(sympy.Le(T, 4), {T: 8})], Unsolved),
    # a zero modulus (sympy raises); a zero divisor (sympy gives zoo)
    "tensor_engine.shape_guards:_at": guards(
        shape_guards._at, (sympy.floor(T / 2), {T: 4}, {}),
        [(shape_guards.mod(T, U), {T: 3, U: 0}, {}), (1 / T, {T: 0}, {})], shape_guards._Undefined),
    "tensor_engine.shape_guards:decided": guards(shape_guards.decided, (sympy.Eq(T, U), {T: 3, U: 3}),
                                                 [(sympy.Eq(T, U), {T: 3})], Unsolved),       # U left free
}
