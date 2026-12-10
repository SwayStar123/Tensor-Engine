"""The verified core's certified Gaussian expectations (`gauss_quad`): the activation programs compute the executed
functions, the enclosures contain independent 30-digit references and the engine's own quadrature, and Mehler's
series encloses the correlation map."""
from __future__ import annotations

import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest

from tensor_engine import constants, gauss_quad
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.errors import DerivationError
from tensor_engine.gauss_quad import Program, act_corr_bound, act_moment_bound, expectation

PROGRAMS = sorted(name for name, entry in ACTIVATIONS.items() if entry.program is not None)
SMOOTH = ("tanh", "sigmoid", "silu", "gelu_tanh")


def _run(instructions, x, ops):
    """The slots of a program at var = x under the scalar operations ``ops`` (floats or mpmath)."""
    slots = []
    for text in instructions:
        op, *args = text.split()
        a = [slots[int(i)] for i in args] if op not in ("r",) else []
        slots.append({"r": lambda: ops["rat"](Fraction(int(args[0]), int(args[1]))), "x": lambda: x,
                      "pi": lambda: ops["pi"], "+": lambda: a[0] + a[1], "-": lambda: a[0] - a[1],
                      "*": lambda: a[0] * a[1], "neg": lambda: -a[0], "sq": lambda: a[0] * a[0],
                      "inv": lambda: 1 / a[0], "sqrt": lambda: ops["sqrt"](a[0]), "exp": lambda: ops["exp"](a[0]),
                      "tanh": lambda: ops["tanh"](a[0]), "erf": lambda: ops["erf"](a[0])}[op]())
    return slots


FLOAT = {"rat": float, "pi": math.pi, "sqrt": math.sqrt, "exp": math.exp, "tanh": math.tanh, "erf": math.erf}
MP = {"rat": lambda q: mpmath.mpf(q.numerator) / q.denominator, "pi": mpmath.pi, "sqrt": mpmath.sqrt,
      "exp": mpmath.exp, "tanh": mpmath.tanh, "erf": mpmath.erf}


def _program(fn):
    b = Program()
    return b, ACTIVATIONS[fn].program(b, b.var())


@pytest.mark.parametrize("fn", [*PROGRAMS, "leaky_relu@0.2"])
def test_programs_compute_the_executed_activations(fn):
    """Each activation's program is the executed numpy function at 401 points of [-10, 10] (to float rounding)."""
    b, out = _program(fn)
    xs = np.linspace(-10, 10, 401)
    executed = np.asarray(ACTIVATIONS[fn].numpy(xs), dtype=float)
    computed = np.array([_run(b.instructions, float(x), FLOAT)[out] for x in xs])
    np.testing.assert_allclose(computed, executed, rtol=1e-12, atol=1e-12)


def _reference(fn, p, r):
    """E fn(rZ)^p to 30 digits by mpmath quadrature of the program's real semantics, split at the kinks."""
    b, out = _program(fn)
    with mpmath.workdps(30):
        r = mpmath.mpf(Fraction(r).numerator) / Fraction(r).denominator

        def density(z):
            return _run(b.instructions, r * z, MP)[out] ** p * mpmath.exp(-z * z / 2)
        kinks = sorted({0, *(k / r for k in ACTIVATIONS[fn].breakpoints)})
        edges = sorted({-14, *[k for k in kinks if -14 < k < 14], 14})
        return mpmath.quad(density, edges) / mpmath.sqrt(2 * mpmath.pi)


@pytest.mark.parametrize("fn", SMOOTH)
@pytest.mark.parametrize("p", [1, 2, 4])
@pytest.mark.parametrize("r", [0.25, 1.0, 3.0])
def test_enclosures_contain_the_reference_and_are_tight(fn, p, r):
    """The certified enclosure of E fn(rZ)^p contains a 30-digit reference and reaches `gauss_quad.TOLERANCE`."""
    lo, hi = act_moment_bound(fn, p, r)
    reference = _reference(fn, p, r)
    assert mpmath.mpf(lo.numerator) / lo.denominator <= reference <= mpmath.mpf(hi.numerator) / hi.denominator
    assert hi - lo <= gauss_quad.TOLERANCE * max(abs(lo), abs(hi)) + Fraction(1, 10 ** 15), float(hi - lo)


@pytest.mark.parametrize("fn", ["relu", "abs", "gelu", "relu6", "hardswish", "identity", "exp"])
def test_kinked_and_other_programs_enclose_their_reference(fn):
    """Programs through |x| = sqrt(x^2) (a kink: the flat rule on its cell) and erf / exp enclose the reference."""
    for p in (2, 4) if ACTIVATIONS[fn].second_moment_claim is None else (4,):
        lo, hi = act_moment_bound(fn, p, 1.0)
        reference = _reference(fn, p, 1.0)
        assert mpmath.mpf(lo.numerator) / lo.denominator <= reference <= mpmath.mpf(hi.numerator) / hi.denominator
        assert float(hi - lo) <= 1e-6 * float(hi), (fn, p, float(hi - lo))


@pytest.mark.parametrize("fn", SMOOTH)
def test_the_engines_quadrature_lies_in_the_enclosure(fn):
    """`constants.act_moment` (composite Gauss-Legendre, no bound of its own) lies in the certified enclosure."""
    for r in (0.1, 1.0, 10.0):
        for p in (2, 4):
            lo, hi = act_moment_bound(fn, p, r)
            assert lo <= Fraction(constants.act_moment(fn, p, r)) <= hi, (fn, r, p)


def test_a_claimed_second_moment_is_exact():
    assert act_moment_bound("relu", 2, 3.0) == (Fraction(9, 2), Fraction(9, 2))


@pytest.mark.parametrize("fn", SMOOTH)
def test_mehler_encloses_the_correlation_map(fn):
    """Mehler's series with its Parseval tail encloses `act_corr` (2-D quadrature), tightly where |rho| is small."""
    for rho in (-0.7, 0.0, 0.5, 0.95):
        lo, hi = act_corr_bound(fn, 1.0, rho)
        assert lo <= Fraction(constants.act_corr(fn, 1.0, rho)) <= hi, (fn, rho, float(lo), float(hi))
        if abs(rho) <= 0.5:
            assert float(hi - lo) < 1e-6, (fn, rho, float(hi - lo))


def test_refusals():
    with pytest.raises(DerivationError, match="no program"):
        act_moment_bound("softplus", 2, 1.0)
    with pytest.raises(ValueError, match="rho"):
        act_corr_bound("tanh", 1.0, 1.5)
    with pytest.raises(DerivationError, match="not certified positive"):
        act_corr_bound("identity", 0, 0.5)


def test_the_core_refuses_a_malformed_program():
    b = Program()
    b._push("tanh", 5)
    with pytest.raises(gauss_quad.core.CoreError):
        expectation(b, 0)
