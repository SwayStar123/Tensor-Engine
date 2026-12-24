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


def _false_points(guard):
    return shape_guards.false_points(guard, {T: 8}, lambda s: [frozenset([s])])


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
    # false only at T = 1000002, beyond every extent tried, and not proved true
    "tensor_engine.shape_guards:false_points": guards(_false_points, (sympy.Le(T, 64),),
                                                      [(sympy.Ne(sympy.Mod(T, 1000003), 1000002),)], Unsolved),
    "tensor_engine.shape_guards:_decided": guards(shape_guards._decided, (sympy.Eq(T, U), {T: 3, U: 3}),
                                                  [(sympy.Eq(T, U), {T: 3})], Unsolved),       # U left free
}
