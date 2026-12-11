"""The verified core's certified Gaussian expectations (`gauss_quad`): the activation programs compute the executed
functions (up to their stated excess), the enclosures contain independent 30-digit references and the engine's own
quadrature, and Mehler's series encloses the correlation map."""
from __future__ import annotations

import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch

from tensor_engine import constants, gauss_quad, torch_ops
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.gauss_quad import Program, act_corr_bound, act_moment_bound

PROGRAMS = sorted(name for name, entry in ACTIVATIONS.items() if entry.program is not None)
# exp grows like e^x: E exp(rZ)^p = e^((pr)^2/2) has its mass at z = pr, off the grid's centre (tight to pr = 1)
SMOOTH = [name for name in PROGRAMS if not ACTIVATIONS[name].breakpoints and name != "exp"]
KINKED = [*(name for name in PROGRAMS if ACTIVATIONS[name].breakpoints), "leaky_relu@0.2"]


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
                      "tanh": lambda: ops["tanh"](a[0]), "erf": lambda: ops["erf"](a[0]),
                      "sin": lambda: ops["sin"](a[0]), "softplus": lambda: ops["softplus"](a[0])}[op]())
    return slots


FLOAT = {"rat": float, "pi": math.pi, "sqrt": math.sqrt, "exp": math.exp, "tanh": math.tanh, "erf": math.erf,
         "sin": math.sin, "softplus": lambda v: math.log1p(math.exp(v))}
MP = {"rat": lambda q: mpmath.mpf(q.numerator) / q.denominator, "pi": mpmath.pi, "sqrt": mpmath.sqrt,
      "exp": mpmath.exp, "tanh": mpmath.tanh, "erf": mpmath.erf, "sin": mpmath.sin,
      "softplus": lambda v: mpmath.log(1 + mpmath.exp(v))}


def _program(fn):
    b = Program()
    return b, ACTIVATIONS[fn].program(b, b.var())


@pytest.mark.parametrize("fn", [*PROGRAMS, "leaky_relu@0.2"])
def test_programs_exceed_the_executed_activations_by_at_most_their_stated_excess(fn):
    """At 1001 points of [-25, 25] (past softplus's threshold 20 and the decay cap below -18), each activation's
    program minus the executed torch function (float64) lies in [0, `Activation.program_excess`] up to float rounding."""
    b, out = _program(fn)
    xs = np.linspace(-25, 25, 1001)
    executed = torch_ops.act(torch.tensor(xs, dtype=torch.float64), fn).numpy()
    computed = np.array([_run(b.instructions, float(x), FLOAT)[out] for x in xs])
    rounding = 1e-12 * np.maximum(1.0, np.abs(executed))
    excess = computed - executed
    assert np.all(excess >= -rounding), float(np.min(excess + rounding))
    assert np.all(excess <= ACTIVATIONS[fn].program_excess + rounding), float(np.max(excess - rounding))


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


@pytest.mark.parametrize(("fn", "p", "r"), [*((fn, p, r) for fn in SMOOTH for p, r in ((2, 0.25), (1, 1.0), (4, 3.0))),
                                            ("exp", 2, 0.25), ("exp", 1, 1.0), ("exp", 4, 0.25)])
def test_enclosures_contain_the_reference_and_are_tight(fn, p, r):
    """The certified enclosure of E fn(rZ)^p contains a 30-digit reference and the engine's own quadrature
    (`constants.act_moment`, composite Gauss-Legendre, no bound of its own), and reaches `gauss_quad.TOLERANCE` (of
    1 where E tanh(Z) = 0 leaves no relative scale)."""
    lo, hi = act_moment_bound(fn, p, r)
    reference = _reference(fn, p, r)
    assert mpmath.mpf(lo.numerator) / lo.denominator <= reference <= mpmath.mpf(hi.numerator) / hi.denominator
    assert lo <= Fraction(constants.act_moment(fn, p, r)) <= hi
    assert hi - lo <= gauss_quad.TOLERANCE * max(abs(lo), abs(hi), Fraction(1)), float(hi - lo)


@pytest.mark.parametrize(("p", "r"), [(2, 1.0), (4, 3.0)])
def test_exp_enclosures_off_the_grid_centre_contain_the_reference(p, r):
    """E exp(rZ)^p at pr = 2 and 12: sound, not tight (the mass at z = pr is off the grid's centre)."""
    lo, hi = act_moment_bound("exp", p, r)
    reference = _reference("exp", p, r)
    assert mpmath.mpf(lo.numerator) / lo.denominator <= reference <= mpmath.mpf(hi.numerator) / hi.denominator


@pytest.mark.parametrize("fn", KINKED)
def test_kinked_and_other_programs_enclose_their_reference(fn):
    """Programs with a kink (|x| = sqrt(x^2)) enclose the reference within 1e-6 relative, not `TOLERANCE`: the cell
    holding a kink takes the flat rule (sqrt has no jet at 0), and kinks away from 0 (relu6, hardswish) sit where f is
    not small."""
    for p in (2, 4) if ACTIVATIONS[fn].second_moment_claim is None else (4,):
        lo, hi = act_moment_bound(fn, p, 1.0)
        reference = _reference(fn, p, 1.0)
        assert mpmath.mpf(lo.numerator) / lo.denominator <= reference <= mpmath.mpf(hi.numerator) / hi.denominator
        assert hi - lo <= Fraction(1, 10 ** 6) * hi, (fn, p, float(hi - lo))


def test_a_claimed_second_moment_is_exact():
    """relu's 1/2 and a leaky member's (1 + s^2)/2 at its slope s, from their claims."""
    assert act_moment_bound("relu", 2, 3.0) == (Fraction(9, 2), Fraction(9, 2))
    leaky = 4 * (1 + Fraction(0.2) ** 2) / 2
    assert act_moment_bound("leaky_relu@0.2", 2, 2.0) == (leaky, leaky)


@pytest.mark.parametrize("fn", ["tanh", "silu"])
def test_mehler_encloses_the_correlation_map(fn):
    """Mehler's series with its Parseval tail encloses `act_corr` (2-D quadrature), tightly where |rho| is small."""
    for rho in (-0.7, 0.0, 0.5, 0.95):
        lo, hi = act_corr_bound(fn, 1.0, rho)
        assert lo <= Fraction(constants.act_corr(fn, 1.0, rho)) <= hi, (fn, rho, float(lo), float(hi))
        if abs(rho) <= 0.5:
            assert float(hi - lo) < 1e-6, (fn, rho, float(hi - lo))
