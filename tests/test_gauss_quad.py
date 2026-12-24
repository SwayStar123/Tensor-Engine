"""The verified core's certified Gaussian expectations (`gauss_quad`): the activation programs compute the executed
functions (up to their stated excess), the enclosures contain independent 30-digit references and the engine's own
quadrature, the several-slot request answers as one request per slot, the parity verdicts tie the registry's odd flag, and
Mehler's series encloses the correlation map."""
from __future__ import annotations

import contextlib
import json
import math
from fractions import Fraction
from unittest import mock

import mpmath
import numpy as np
import pytest
import torch

from tensor_engine import constants, core, gauss_quad, mehler_tail, quad_table, torch_ops
from tensor_engine.activations import ACTIVATIONS
from tools import build_core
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
                      "abs": lambda: abs(a[0]), "sign": lambda: ops["sign"](a[0]),
                      "inv": lambda: 1 / a[0], "sqrt": lambda: ops["sqrt"](a[0]), "exp": lambda: ops["exp"](a[0]),
                      "log1p": lambda: ops["log1p"](a[0]),
                      "tanh": lambda: ops["tanh"](a[0]), "erf": lambda: ops["erf"](a[0]),
                      "sin": lambda: ops["sin"](a[0]), "softplus": lambda: ops["softplus"](a[0])}[op]())
    return slots


FLOAT = {"rat": float, "pi": math.pi, "sqrt": math.sqrt, "exp": math.exp, "tanh": math.tanh, "erf": math.erf,
         "sign": np.sign, "sin": math.sin, "softplus": lambda v: math.log1p(math.exp(v))}
MP = {"rat": lambda q: mpmath.mpf(q.numerator) / q.denominator, "pi": mpmath.pi, "sqrt": mpmath.sqrt,
      "exp": mpmath.exp, "tanh": mpmath.tanh, "erf": mpmath.erf, "sin": mpmath.sin,
      "log1p": mpmath.log1p,
      "sign": mpmath.sign, "softplus": lambda v: mpmath.log(1 + mpmath.exp(v))}


def _program(fn):
    b = Program()
    return b, ACTIVATIONS[fn].program(b, b.var())


@pytest.mark.parametrize("shift", [False, True])
def test_nested_laplace_integral_over_a_box(shift):
    """Substitute t=exp(v): ∫ exp(v+b) E exp(-exp(Z+v+a)) dv = exp(b-a+1/2)."""
    g, f = Program(), Program()
    y = g.add(g.add(g.var(), g.param(0)), g.param(1))
    inner = g.exp(g.neg(g.exp(y)))
    outer = f.mul(f.exp(f.add(f.var(), f.param(2))), f.param(0))
    a = Fraction(1, 4), Fraction(17, 64)
    b = Fraction(-1, 2), Fraction(-31, 64)
    zs = range(-48, 49, 2)
    lo, hi = gauss_quad.nested([(g, inner, 0, 0, 2, 1)], f, outer, left=0, right=0, grid=3, z_grid=3, start=-48,
                              blocks=[(zs, (i + 1, i + 2)) for i in range(-48, 56, 2)], box=(a, b), shift=shift)
    with mpmath.workdps(30):
        assert _mp(lo) <= mpmath.exp(_mp(b[0] - a[1]) + 0.5)
        assert _mp(hi) >= mpmath.exp(_mp(b[1] - a[0]) + 0.5)
        assert hi - lo < Fraction(1, 4)


def test_log1p_and_expm1_expectations():
    """Compare log1p and the expm1 expansion with independent Gaussian references."""
    b = Program()
    z = b.var()
    slots = [b.log1p(b.sq(z)), b.expm1(b.scaled(Fraction(1, 4), z))]
    bounds = gauss_quad.expectations(b, slots, tolerance=1e-4)
    with mpmath.workdps(30):
        log = mpmath.quad(lambda x: mpmath.log1p(x * x) * mpmath.exp(-x * x / 2), [0, mpmath.inf])
        refs = log * mpmath.sqrt(2 / mpmath.pi), mpmath.expm1(mpmath.mpf(1) / 32)
        for (lo, hi), ref in zip(bounds, refs, strict=True):
            assert _mp(lo) <= ref <= _mp(hi)
            assert _mp(hi - lo) < ref * 1e-4


@pytest.mark.parametrize("op", ["log1p", "inv"])
def test_nested_refuses_undefined_gaussian_tails(op):
    """A bounded final tanh cannot justify a partial operation outside the supplied grid."""
    f = Program()
    v = f.var()
    out = f.mul(f.param(0), f.exp(f.sub(v, f.exp(v))))
    g = Program()
    z = g.var()
    bad = g.log1p(z) if op == "log1p" else g.inv(g.sub(g.abs(z), z))
    with pytest.raises(gauss_quad.DerivationError, match="inner program lacks a certified domain"):
        gauss_quad.nested([(g, g.tanh(bad), 0, 0, 0, 1)], f, out, left=0, right=2, grid=1, z_grid=1,
                          start=-1, blocks=[([-1, 12], [1])])


def test_the_quad_table_was_generated_from_the_quad_ops_sources():
    assert json.loads(quad_table.TABLE.read_text())["core"] == build_core.sources_digest()


def test_a_request_in_the_quad_table_is_read_without_the_core():
    """The built library's stamp names it and the table's sources, so a table cell's Hermite requests make no core
    `quad` request (its parity request is not tabled)."""
    assert quad_table.entries(), "the built library's stamp does not name it and the table's sources"
    _, fn, r, degree, derivative = next(c for c in json.loads(quad_table.TABLE.read_text())["cells"] if c[0] == "hermite")
    gauss_quad._request.cache_clear()
    gauss_quad._hermite.cache_clear()
    gauss_quad.parities.__wrapped__.cache_clear()
    real = core.request

    def request(text):
        assert not text.startswith("quad "), "asked the core"
        return real(text)
    with mock.patch.object(core, "request", request):
        totals, coefficients = gauss_quad.hermite_coefficients(fn, Fraction(r), degree, derivative)
    assert totals[0] is not None and len(coefficients) == degree + 1


@pytest.mark.parametrize("stamp, read", [("{library} d", True), ("{library} e", False), ("0 d", False), (None, False)])
def test_the_quad_table_is_read_only_under_a_stamp_naming_the_library_and_its_sources(tmp_path, stamp, read):
    table, mark = tmp_path / "table.json", tmp_path / "stamp"
    table.write_text(json.dumps({"core": "d", "cells": [], "replies": {"k": "ok 1 1"}}))
    if stamp is not None:
        mark.write_text(stamp.format(library=quad_table._file_digest(core.LIBRARY)) + "\n")
    with mock.patch.multiple(quad_table, TABLE=table, STAMP=mark):
        assert quad_table.entries.__wrapped__() == ({"k": "ok 1 1"} if read else {})


def test_the_core_reproduces_the_quad_tables_replies_at_every_hundredth_cell():
    """A spot check of the generated replies (the whole table: `python -m tensor_engine.quad_table --write` and git)."""
    table = json.loads(quad_table.TABLE.read_text())
    replies = quad_table.generate(table["cells"][::100], 1)
    assert replies and all(table["replies"][key] == reply for key, reply in replies.items())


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


# each program once (its instructions as the core reads them), the paths of `act_moment_bound` in turn
CASES = ((2, 0.25), (1, 1.0), (4, 3.0))


@pytest.mark.parametrize(("fn", "p", "r"), [*((fn, *CASES[k % 3]) for k, fn in enumerate(SMOOTH)), ("exp", 2, 0.25)])
def test_enclosures_contain_the_reference_and_are_tight(fn, p, r):
    """The certified enclosure of E fn(rZ)^p contains a 30-digit reference and reaches `gauss_quad.TOLERANCE` (of 1
    where a zero moment leaves no relative scale)."""
    lo, hi = act_moment_bound(fn, p, r)
    reference = _reference(fn, p, r)
    assert mpmath.mpf(lo.numerator) / lo.denominator <= reference <= mpmath.mpf(hi.numerator) / hi.denominator
    assert hi - lo <= gauss_quad.TOLERANCE * max(abs(lo), abs(hi), Fraction(1)), float(hi - lo)


@pytest.mark.parametrize("fn", KINKED)
def test_kinked_and_other_programs_enclose_their_reference(fn):
    """Programs with a kink enclose the reference within 1e-6 relative, not `TOLERANCE`: the cell
    holding a kink takes the flat rule (abs has no jet at 0), and kinks away from 0 (relu6, hardswish) sit where f is
    not small."""
    for p in (2, 4) if constants.exact_second_moment(fn) is None else (4,):
        lo, hi = act_moment_bound(fn, p, 1.0)
        reference = _reference(fn, p, 1.0)
        assert mpmath.mpf(lo.numerator) / lo.denominator <= reference <= mpmath.mpf(hi.numerator) / hi.denominator
        assert hi - lo <= Fraction(1, 10 ** 6) * hi, (fn, p, float(hi - lo))


def test_a_claimed_second_moment_is_exact():
    """relu's 1/2 and a leaky member's (1 + s^2)/2 at its slope s, as the core decides them."""
    assert act_moment_bound("relu", 2, 3.0) == (Fraction(9, 2), Fraction(9, 2))
    leaky = 4 * (1 + Fraction(0.2) ** 2) / 2
    assert act_moment_bound("leaky_relu@0.2", 2, 2.0) == (leaky, leaky)


def test_several_slots_answer_as_one_request_per_slot():
    """The core's several-slot `quad` (`expectMany`, sound slot by slot) gives each slot's one-slot answer, on a coarse
    grid."""
    b = Program()
    z = b.var()
    f = b.tanh(z)
    slots = (b.sq(f), f, b.mul(f, z), b.mul(b.exp(b.scaled(Fraction(1, 4), z)), f))
    instructions = tuple(b.instructions)
    together = gauss_quad._request(instructions, slots, 4, 0, 12.0)
    assert together == tuple(gauss_quad._request(instructions, (slot,), 4, 0, 12.0)[0] for slot in slots)


@pytest.mark.parametrize("text", ["quad 0 1 x 0 4 2 -1 1", "parity 0 1 x 0", "quad 0 1 x 1 1 4 2 -1 1",
                                     "parity 0 1 x 1 1", "vanish 1 x 1 4 2 -1 1"])
def test_the_core_refuses_a_missing_output_slot(text):
    """`quad` and `parity` read at least one slot, and every op only slots of the program (`GaussApi.slot`)."""
    assert gauss_quad.core.request(text) in ("error no output slot", "error no such output slot")


@pytest.mark.parametrize("fn", PROGRAMS)
def test_parity_verdicts_tie_the_registry_odd_flag_and_hold_at_floats(fn):
    """The core certifies odd exactly the activations the registry declares odd (`Activation.odd`, which the Hermite
    enclosures do not read); each certified parity holds for the program's float values at 201 points of [-10, 10]."""
    b, out = _program(fn)
    verdict, = gauss_quad.parities(tuple(b.instructions), (out,))
    assert (verdict == gauss_quad.ODD) == ACTIVATIONS[fn].odd, verdict
    sign = {gauss_quad.ODD: -1, gauss_quad.EVEN: 1}.get(verdict)
    for x in np.linspace(-10, 10, 201) if sign else ():
        assert _run(b.instructions, -x, FLOAT)[out] == pytest.approx(sign * _run(b.instructions, x, FLOAT)[out],
                                                                      rel=1e-12, abs=1e-12), x


def test_hermite_coefficients_of_an_activation_nonzero_at_zero_are_read_unscaled():
    """sigmoid(0) = 1/2: fn(rZ) is O(1) at any input RMS (`moment_unit` 1), so r = 2^-40 is certified, not refused:
    E sigmoid(rZ)^2 = 1/4 + r^2/16 + O(r^4) and c_0 = 1/2."""
    (energy, *_), (c0, c1) = gauss_quad.hermite_coefficients("sigmoid", Fraction(1, 2 ** 40), 1)
    assert energy[0] <= Fraction(1, 4) + Fraction(1, 2 ** 84) <= energy[1] and energy[1] - energy[0] < 1e-6
    assert c0[0] <= Fraction(1, 2) <= c0[1]


def test_a_small_rms_sigmoid_correlation_is_certified_tight():
    """Hermite reads are centred on fn(0) (`_centre`), so sigmoid's 1/2 offset no longer sets the refinement tolerance:
    at the V4.1 gate's input RMS the correlation enclosure is certified within the core's tolerance (it was refused)."""
    lo, hi = act_corr_bound("sigmoid", 0.0057442, 0.0039)
    assert 0 < lo <= hi <= 1 and hi - lo < 1e-9, (float(lo), float(hi))


def _hermite_reference(fn, r, k):
    """E fn(rZ) He_k(Z) to 30 digits (mpmath, the program's real semantics)."""
    b, out = _program(fn)
    with mpmath.workdps(30):
        r = mpmath.mpf(Fraction(r).numerator) / Fraction(r).denominator
        density = lambda z: _run(b.instructions, r * z, MP)[out] * mpmath.hermite(k, z / mpmath.sqrt(2)) \
            * mpmath.exp(-z * z / 2)    # noqa: E731
        return mpmath.quad(density, [-14, -4, 0, 4, 14]) / mpmath.sqrt(2 * mpmath.pi) / mpmath.sqrt(2) ** k


def _mp(q):
    return mpmath.mpf(q.numerator) / q.denominator


@pytest.mark.parametrize(("fn", "r"), [("tanh", 1.0), ("silu", 0.25)])
def test_hermite_coefficients_contain_their_references(fn, r):
    """Every certified c_k (k <= `DEGREE`) and E fn(rZ)^2 contain 30-digit references; an odd activation's even c_k are
    exactly 0."""
    (energy, *_), coefficients = gauss_quad.hermite_coefficients(fn, Fraction(r))
    with mpmath.workdps(30):
        assert _mp(energy[0]) <= _reference(fn, 2, r) <= _mp(energy[1])
        for k, (lo, hi) in enumerate(coefficients):
            if ACTIVATIONS[fn].odd and k % 2 == 0:      # the reference is 0 up to its 30 digits
                assert lo == hi == 0 and abs(_hermite_reference(fn, r, k)) < mpmath.mpf(10) ** -28
            else:
                assert _mp(lo) <= _hermite_reference(fn, r, k) <= _mp(hi), (fn, k, float(lo), float(hi))


def test_uncorrelated_entries_keep_exactly_zero_covariance_through_an_activation():
    """`act._forward_along` reads the squared mean as h(0) from the same certified map (Mehler): an uncorrelated pair's
    output covariance is exactly 0 and every entry keeps unit mean square."""
    from tensor_engine.along import Along
    from tensor_engine.primitives.act import _forward_along
    h = constants.act_corr_map("silu", 0.25)
    correlation = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
    out = _forward_along(Along(0.0, correlation), correlation, h, 1.0)
    assert out.cov[0, 2] == out.cov[1, 2] == 0.0 and out.cov[0, 1] == h(0.5) - h(0.0) != 0.0
    np.testing.assert_allclose(np.diag(out.second(3)), 1.0, rtol=1e-15)


def _corr_reference(f, r, rho):
    """E f(rX) f(rY) / E f(rX)^2 at correlation rho to 30 digits (nested mpmath quadrature), f on mpmath numbers."""
    with mpmath.workdps(30):
        scale, rho = mpmath.mpf(r), mpmath.mpf(rho)
        c = mpmath.sqrt(1 - rho ** 2)
        edges = [-14, -3, 0, 3, 14]
        inner = lambda x: mpmath.quad(lambda w: f(scale * (rho * x + c * w)) * mpmath.exp(-w * w / 2), edges)    # noqa: E731
        cross = mpmath.quad(lambda x: f(scale * x) * mpmath.exp(-x * x / 2) * inner(x), edges) / (2 * mpmath.pi)
        second = mpmath.quad(lambda x: f(scale * x) ** 2 * mpmath.exp(-x * x / 2), edges) / mpmath.sqrt(2 * mpmath.pi)
        return cross / second


def _program_function(fn):
    b, out = _program(fn)
    return lambda x: _run(b.instructions, x, MP)[out]


def _sigmoid(x):
    return 1 / (1 + mpmath.exp(-x))


# fn' by hand (mpmath), independent of `Program.derivative`
DERIVATIVES = {"tanh": lambda x: 1 - mpmath.tanh(x) ** 2,
               "silu": lambda x: _sigmoid(x) * (1 + x * (1 - _sigmoid(x)))}


@pytest.mark.parametrize(("fn", "rho", "width"), [("tanh", 0.9, 2e-6), ("silu", -0.7, 1e-7)])
def test_mehler_enclosure_contains_the_reference(fn, rho, width):
    """`act_corr_bound` contains a 30-digit reference, within its stated width at r = 1, and `constants.act_corr` reads
    its midpoint."""
    lo, hi = act_corr_bound(fn, 1.0, rho)
    reference = _corr_reference(_program_function(fn), 1.0, rho)
    with mpmath.workdps(30):
        assert _mp(lo) <= reference <= _mp(hi), (fn, rho, float(lo), float(hi))
    assert hi - lo < width, float(hi - lo)
    assert constants.act_corr(fn, 1.0, rho) == float((lo + hi) / 2)


@pytest.mark.parametrize(("fn", "rho", "width"), [("tanh", 0.5, 1e-7), ("silu", -0.7, 1e-6)])
def test_derivative_mehler_enclosure_contains_the_reference(fn, rho, width):
    """The derivative's `act_corr_bound` (`derivative=True`) contains a 30-digit reference computed from fn' written
    by hand, within its stated width at r = 1, and `constants.act_corr_map` reads its midpoint."""
    lo, hi = act_corr_bound(fn, 1.0, rho, derivative=True)
    reference = _corr_reference(DERIVATIVES[fn], 1.0, rho)
    with mpmath.workdps(30):
        assert _mp(lo) <= reference <= _mp(hi), (fn, rho, float(lo), float(hi))
    assert hi - lo < width, float(hi - lo)
    assert constants.act_corr_map(fn, 1.0, derivative=True)(rho) == float((lo + hi) / 2)


def test_a_kinked_activation_keeps_its_correlation_on_the_totals_before_the_jump():
    """bounded_decay's min has a kink: its slope has a jump, so the totals stop at M_1 (`NoWeakDerivative`) and the
    value map stands on them (0.71169 before the slope slot existed)."""
    fn, master = "bounded_decay", 0.71169
    (energy, slope, *higher), coefficients = gauss_quad.hermite_coefficients(fn, Fraction(1))
    assert energy is not None and slope is not None and higher == [None] * (gauss_quad.ORDERS - 2)
    lo, hi = act_corr_bound(fn, 1.0, 0.5)
    assert lo <= Fraction(master) + Fraction(5, 10 ** 6) and Fraction(master) - Fraction(5, 10 ** 6) <= hi
    assert constants.act_corr(fn, 1.0, 0.5) == pytest.approx(master, abs=5e-6)


# the derivative maps O17(h) refused near rho = 1 on the slope tail alone (width past `MOMENT_TOLERANCE`)
NEAR_ONE = [("tanh", 1.0, 0.9), ("tanh", 1.0, 0.99), ("silu", 2.0, 0.9), ("gelu_tanh", 2.0, 0.99),
            ("sigmoid", 2.0, 0.99)]


@pytest.mark.parametrize(("fn", "r", "rho"), NEAR_ONE)
def test_the_higher_totals_certify_derivative_maps_near_one(fn, r, rho):
    """Near rho = 1 the interpolant tails from M_2 and M_3 narrow the derivative map's enclosure over 10-fold past the
    slope tail alone, enough for `constants.act_corr_map` to read it, and it holds a 30-digit reference."""
    lo, hi = act_corr_bound(fn, r, rho, derivative=True)
    totals, coefficients = gauss_quad.hermite_coefficients(fn, r, derivative=True)
    assert None not in totals
    sloped = (*totals[:2], None, None)
    with mock.patch.object(gauss_quad, "hermite_coefficients", lambda *a: (sloped, coefficients)):
        sloped_lo, sloped_hi = act_corr_bound(fn, r, rho, derivative=True)
    assert lo >= sloped_lo and hi <= sloped_hi and hi - lo < (sloped_hi - sloped_lo) / 10
    assert constants.act_corr_map(fn, r, derivative=True)(rho) == float((lo + hi) / 2)
    if fn in DERIVATIVES:
        reference = _corr_reference(DERIVATIVES[fn], r, rho)
        with mpmath.workdps(30):
            assert _mp(lo) <= reference <= _mp(hi), (fn, rho, float(lo), float(hi))


def _poisson(lam: Fraction, terms: int = 21):
    """a_k = e^-lam lam^k / k! in 1e-9 relative intervals (h(rho) = e^(lam (rho - 1)), sum_k k^(j) a_k = lam^j)."""
    with mpmath.workdps(40):
        weights = [mpmath.exp(-_mp(lam)) * _mp(lam) ** k / mpmath.factorial(k) for k in range(terms)]
        return [(Fraction(str(w * (1 - mpmath.mpf(10) ** -9))), Fraction(str(w * (1 + mpmath.mpf(10) ** -9))))
                for w in weights]


def test_the_mehler_enclosure_narrows_with_the_totals_past_the_slope():
    """Through the core, the enclosure of a Poisson series holds h(rho) at rho = -1, -1/2, 0, 0.99 and 1 - 2^-52
    (where no interpolant's cutoff fits the core's limit, so the constants answer), and at rho = 0.99 the totals past
    the slope narrow it over 10-fold (the search offers interpolants the core accepts; that every enclosure it
    returns holds is `Mehler.sound`)."""
    lam = Fraction(30)
    coefficients = _poisson(lam)
    for rho in (Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(99, 100), Fraction(1 - 2.0 ** -52)):
        widths = []
        for count in (2, 4):
            lo, hi = mehler_tail.mehler_enclose(coefficients, [(lam ** j, lam ** j) for j in range(count)], rho)
            with mpmath.workdps(40):
                assert _mp(lo) <= mpmath.exp(_mp(lam) * (_mp(rho) - 1)) <= _mp(hi), (rho, count)
            widths.append(hi - lo)
        if rho == Fraction(99, 100):
            assert widths[1] < widths[0] / 10


def test_the_core_drops_failing_mehler_certificates_and_refuses_what_it_cannot_enclose():
    """rho = 1/2, a_0 = M_0 = 1: of six certificates phi = 0 above fails at k = 1, a cutoff and a tail order past the
    core's limits are rejected, so the enclosure is the exact [1, 1] of the other three. A side with no accepted
    certificate, |rho| > 1 and an interval with its ends reversed are refused."""
    def request(certificates, rho="1 2", interval="1 1 1 1"):
        return f"mehler {rho} 1 {interval} 1 {interval} {len(certificates)} {' '.join(certificates)}"
    kept = ["1 1 1 1 1 1", "0 1 0 1 -1 1", "0 1 0 1 0 1"]
    dropped = ["1 1 1 1 0 1", f"1 {1 << 17} 1 1 1 1", "1 1 257 1 1 1"]
    assert core.ask(request([kept[0], kept[1], dropped[0], dropped[1], kept[2], dropped[2]])).split() == ["0x1"] * 4
    for refused, match in ((request([kept[0]]), "no accepted lower certificate"),
                           (request(kept, rho="3 2"), "exceeds 1"),
                           (request(kept, interval="2 1 1 1"), "lower end above its upper")):
        with pytest.raises(core.CoreError, match=match):
            core.ask(refused)


def test_float_noise_in_the_input_rms_shares_one_request():
    """r = 1 and its float-noise variants read one range (`rms_range`, holding each), so one certified enclosure,
    which holds the 30-digit references at both ends of the range."""
    variants = (1.0, 1.0000000000000002, 0.9999999999999999, 0.9999999999995, 1.0000000000004)
    ranges = {gauss_quad.rms_range(r) for r in variants}
    assert len(ranges) == 1
    (low, high), = ranges
    assert all(low <= Fraction(r) <= high for r in variants) and high - low <= Fraction(1, 2 ** 34)
    enclosures = {act_moment_bound("tanh", 4, r) for r in variants}
    assert len(enclosures) == 1
    (lo, hi), = enclosures
    for end in (low, high):
        assert _mp(lo) <= _reference("tanh", 4, end) <= _mp(hi)


def test_an_rms_range_holds_its_input():
    """Every input RMS lies in its range, 2^(1 - `RMS_BITS`) wide relative at most, across 2^-40 .. 2^12."""
    rng = np.random.default_rng(0)
    for r in np.exp2(rng.uniform(-40, 12, 2000)):
        low, high = gauss_quad.rms_range(float(r))
        assert 0 < low <= Fraction(float(r)) <= high
        assert high - low <= Fraction(2) ** (1 - gauss_quad.RMS_BITS) * Fraction(float(r)) * (1 + Fraction(1, 2 ** 30))


@pytest.mark.parametrize("fn", [*PROGRAMS, "leaky_relu@0.2"])
def test_derivative_programs_match_the_declared_derivatives(fn):
    """`Program.derivative` of each activation's program, at 241 points of [-6, 6] off every kink, equals the
    activation's declared numpy derivative (`Activation.derivative`) to float rounding."""
    b, out = _program(fn)
    slope = b.derivative(out, 0)
    declared = constants.REGISTRY[fn].derivative
    xs = np.linspace(-6.0137, 5.9871, 241)
    computed = np.array([_run(b.instructions, float(x), FLOAT)[slope] for x in xs])
    np.testing.assert_allclose(computed, declared(xs), rtol=1e-9, atol=1e-9)


def test_derivative_rules_of_every_instruction_kind_match_a_numerical_derivative():
    """Compare program tangents, including log1p and the expm1 expansion, with mpmath differentiation."""
    b = Program()
    x = b.var()
    t = b.add(x, b.rat(2))
    smooth = b.sub(b.mul(b.neg(b.inv(t)), b.sq(x)), b.sqrt(t))
    out = b.add(smooth, b.abs(x))
    slope = b.derivative(out, x)
    y = b.scaled(3, x)
    inner = b.derivative(b.sin(y), y)
    fixed = b.derivative(b.mul(x, y), y)
    shifted = b.add(b.expm1(x), b.log1p(t))
    tangent = b.derivative(shifted, x)
    with mpmath.workdps(30):
        for point in (mpmath.mpf("0.7"), mpmath.mpf("-1.3")):
            slots = _run(b.instructions, point, MP)
            numerical = mpmath.diff(lambda v: _run(b.instructions, v, MP)[out], point)
            assert float(slots[slope]) == pytest.approx(float(numerical), rel=1e-15)
            assert float(slots[inner]) == pytest.approx(float(mpmath.cos(3 * point)), rel=1e-15)
            assert float(slots[fixed]) == pytest.approx(float(point), rel=1e-15)
            numerical = mpmath.diff(lambda v: _run(b.instructions, v, MP)[shifted], point)
            assert float(slots[tangent]) == pytest.approx(float(numerical), rel=1e-15)


def test_shift_batch_records_the_individual_replies():
    """The table generator's shared expansions give exactly the two standalone core replies under their own keys."""
    grid = dict(left=0, grid=3, z_grid=3, start=-2, shift=True,
                blocks=[(range(-24, 25, 4), (i,)) for i in range(-1, 3)])
    rows = [[3, 0, None, [2], 0], [4, 0, None, [2], 0]]
    with mock.patch.object(gauss_quad, "translated_grid", return_value=grid):
        batch = quad_table._run(["softmax", 1., 0, rows])
        separate = [quad_table._run(["softmax", 1., 0, [r]]) for r in rows]
    assert batch == separate[0] | separate[1]
    assert set(separate[0]) != set(separate[1])


def test_a_prefetched_batch_gives_each_request_its_own_reply():
    """`quad_table.prefetch` asks equal-grid nest-shift requests in one batch: each `ask` then reads the core's
    standalone reply; a batch the core refuses leaves its requests to `ask`."""
    from tensor_engine import softmax_moments
    grid = dict(left=0, grid=3, z_grid=3, start=-2, shift=True, blocks=[(range(-24, 25, 4), (i,)) for i in range(-1, 3)])
    texts = [gauss_quad._nest_request(**softmax_moments._program(g, 0, 1., None, (2,), 0), **grid) for g in (3, 4)]
    groups = {}
    for text in texts:
        quad_table.group(groups, text)
    with mock.patch.object(quad_table, "_replies", {}):
        quad_table.prefetch(groups)
        batched = dict(quad_table._replies)
    assert batched == {quad_table._digest(text): core.request(text) for text in texts}
    with mock.patch.object(quad_table, "_replies", {}), \
            mock.patch.object(core, "ask", side_effect=core.CoreError("nest-shift: refused")):
        quad_table.prefetch(groups)
        assert quad_table._replies == {}


@pytest.mark.parametrize("reply, kept", [("ok 1 1", True), ("error planted", False)])
def test_the_process_keeps_only_a_decoded_core_reply(reply, kept):
    """`quad_table.ask` keeps a reply beyond the table only once it decodes: a refusal is asked again, never read."""
    with mock.patch.object(quad_table, "_replies", {}), mock.patch.object(core, "request", lambda text: reply):
        for _ in range(2):
            with contextlib.nullcontext() if kept else pytest.raises(core.CoreError):
                assert quad_table.ask("quad planted") == "1 1"
        assert quad_table._replies == ({quad_table._digest("quad planted"): reply} if kept else {})
