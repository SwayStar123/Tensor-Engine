"""Planted faults of a scalar region's first-step law's refusals (`tensor_engine.scalar_law`)."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

from tensor_engine import core, gauss_quad, scalar_law
from tensor_engine.defn import term
from tensor_engine.errors import FirstStepRefused
from tensor_engine.gauss_quad import Program
from tensor_engine.scalar_law import Region, Scalar
from tests.plants import Plant

X = term.Input((), 0)
RELU = term.Co((), "mul", (X, term.Co((), "positive", (X,))))


def _program(out):
    b = Program()
    z = b.var()
    return Scalar(out).program(b, lambda: z, False)


def _step(fn: str):
    b = Program()
    return scalar_law._step(b, fn, b.var())


def _without_core():
    with mock.patch.object(core, "available", lambda: False):
        return Region(RELU, 1.0)


def _moments(low: str):
    """`_moments` of relu with the core's enclosures replaced by [low, 1/2] (afresh: its cache cleared)."""
    scalar_law._moments.cache_clear()
    try:
        with mock.patch.object(gauss_quad, "expectations", lambda *a, **k: [(Fraction(low), Fraction(1, 2))] * 5):
            return scalar_law._moments(RELU, 1.0, False)
    finally:
        scalar_law._moments.cache_clear()


def _corr(low: str):
    """relu's value correlation at rho 1/2 with the core's Mehler enclosure replaced by [low, 1/2]."""
    with mock.patch.object(gauss_quad, "act_corr_bound", lambda *a, **k: (Fraction(low), Fraction(1, 2))):
        return Region(RELU, 1.0).corr()(0.5)


PLANTS = {
    "tensor_engine.scalar_law:Region.__post_init__": (
        Plant(_without_core, lambda: Region(RELU, 1.0), raises=FirstStepRefused, core=True),
        Plant(lambda: Region(RELU, 0.0), lambda: Region(RELU, 1.0), raises=FirstStepRefused, core=True)),
    "tensor_engine.scalar_law:Region.corr.<locals>.scalar": Plant(lambda: _corr("1/10"), lambda: _corr("1/2"),
                                                                 raises=FirstStepRefused, core=True),
    "tensor_engine.scalar_law:Scalar.program.<locals>.value": (
        Plant(lambda: _program(term.Co((), "positive", (RELU,))), lambda: _program(RELU), raises=FirstStepRefused),
        Plant(lambda: _program(term.Co((), "log", (X,))), lambda: _program(RELU), raises=FirstStepRefused)),
    "tensor_engine.scalar_law:_moments": Plant(lambda: _moments("1/10"), lambda: _moments("1/2"),
                                              raises=FirstStepRefused),
    "tensor_engine.scalar_law:_step": Plant(lambda: _step("floor"), lambda: _step("positive"),
                                           raises=FirstStepRefused),
}
NOT_CHECKS = {
    "tensor_engine.scalar_law:Region.at_zero": "always refuses: a region's value at an input's point mass is not read",
}
