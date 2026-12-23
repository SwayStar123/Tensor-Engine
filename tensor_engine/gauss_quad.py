"""Certified Gaussian expectations: E g(Z), Z ~ N(0, 1), enclosed by the verified core's quadrature checker
(`Core/Gauss.lean`, soundness `expectMany_sound`) for g a straight-line `Program`, and slots certified odd in var
(`Core/Parity.lean`, `parity_sound`, `parity_odd_expectation`: E g(Z) = 0). Python only chooses the cells; the
core computes every enclosure (midpoint and flat rules per cell, the Gaussian tails from a growth bound). An
activation's program equals the executed function by test, up to `Activation.program_excess` (softplus: torch's
threshold), which the enclosures of its moments do not include; its derivative program (`Program.derivative`) is the
program's weak derivative, which differs from the executed backward where the program differs from the executed
function (softplus above its threshold: torch's backward is exactly 1 there)."""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache, wraps
from types import MappingProxyType

import numpy as np

from . import core, quad_table
from .activations import ACTIVATIONS
from .constants import exact_second_moment
from .errors import DerivationError
from .mehler_tail import correlation, square

GRID = 11               # finest cells 2^-GRID wide (in z) at unit scale
REFINEMENTS = 2         # each halves the cells and widens the range
MAX_SHIFT = 12          # features at most 2^-MAX_SHIFT wide (the core's exact exp grows with its argument)
TOLERANCE = 1e-7        # relative width an expectation is refined to reach (past it the wider enclosure stands)
MIN_RMS = Fraction(1, 2 ** 32)  # below it the core's 2^-64 absolute precision leaves the moments no relative accuracy
DEGREE = 20             # Hermite coefficients in Mehler's series (`act_corr_bound`); past ~24 the core's widths win
ORDERS = 4              # Parseval totals M_0..M_3 bounding its tail (`mehler_tail`)


class NoWeakDerivative(DerivationError):
    """`Program.derivative` through a jump."""


class Program:
    """Core straight-line program. For torch agreement keep sqrt inputs nonnegative: Lean extends sqrt by zero."""

    def __init__(self):
        self.instructions: list[str] = []

    def _push(self, *tokens) -> int:
        self.instructions.append(" ".join(map(str, tokens)))
        return len(self.instructions) - 1

    def rat(self, q) -> int:
        q = Fraction(q)
        return self._push("r", q.numerator, q.denominator)

    def var(self) -> int:
        return self._push("x")

    def pi(self) -> int:
        return self._push("pi")

    def param(self, i: int) -> int:
        """Parameter i: a request gives its range (`expectations`' ``box``)."""
        return self._push("p", i)

    def add(self, i: int, j: int) -> int:
        return self._push("+", i, j)

    def sub(self, i: int, j: int) -> int:
        return self._push("-", i, j)

    def mul(self, i: int, j: int) -> int:
        return self._push("*", i, j)

    def neg(self, i: int) -> int:
        return self._push("neg", i)

    def sq(self, i: int) -> int:
        return self._push("sq", i)

    def inv(self, i: int) -> int:
        return self._push("inv", i)

    def sqrt(self, i: int) -> int:
        """Real.sqrt: a negative argument reads as 0 in the tails (refused on the cells), so feed it non-negative."""
        return self._push("sqrt", i)

    def exp(self, i: int) -> int:
        return self._push("exp", i)

    def expm1(self, i: int) -> int:
        """Emit exp(i) minus one, retaining the absolute width of the exponential enclosure."""
        return self.sub(self.exp(i), self.rat(1))

    def log1p(self, i: int) -> int:
        return self._push("log1p", i)

    def tanh(self, i: int) -> int:
        return self._push("tanh", i)

    def erf(self, i: int) -> int:
        return self._push("erf", i)

    def sin(self, i: int) -> int:
        return self._push("sin", i)

    def softplus(self, i: int) -> int:
        return self._push("softplus", i)

    def abs(self, i: int) -> int:
        return self._push("abs", i)

    def sign(self, i: int) -> int:
        return self._push("sign", i)

    def scaled(self, q, i: int) -> int:
        return self.mul(self.rat(q), i)

    def derivative(self, slot: int, wrt: int) -> int:
        """The slot of d(``slot``)/d(slot ``wrt``) by forward-mode differentiation, every other slot (``x`` too) held
        fixed: one rule per instruction kind, the weak derivative (d|a| = sign(a) da). Refused (`NoWeakDerivative`)
        through a sign of a varying slot: its jump has no weak derivative."""
        tangents: dict[int, int | None] = {}

        def tangent(k: int) -> int | None:
            if k not in tangents:
                tangents[k] = self.rat(1) if k == wrt else self._tangent(k, tangent)
            return tangents[k]

        out = tangent(slot)
        return self.rat(0) if out is None else out

    def _tangent(self, k: int, tangent) -> int | None:
        """The slot of d(slot k)/d(wrt), given the memoised ``tangent`` of earlier slots; None where it is 0."""
        op, *args = self.instructions[k].split()
        if op in ("r", "pi", "p", "x"):
            return None
        i, *rest = map(int, args)
        ti = tangent(i)
        if op == "sign" and ti is not None:
            raise NoWeakDerivative(f"slot {k}: a sign of a varying slot has no weak derivative")
        if op in ("+", "-", "*"):
            j, = rest
            tj = tangent(j)
            if op == "*":
                terms = [self.mul(a, b) for a, b in ((ti, j), (i, tj)) if a is not None and b is not None]
                return self.add(*terms) if len(terms) == 2 else terms[0] if terms else None
            if tj is None or ti is None:
                return ti if tj is None else tj if op == "+" else self.neg(tj)
            return self._push(op, ti, tj)
        if ti is None:
            return None
        half = Fraction(1, 2)
        slope = {"neg": lambda: self.rat(-1),
                 "abs": lambda: self.sign(i),
                 "sq": lambda: self.scaled(2, i),
                 "inv": lambda: self.neg(self.sq(k)),
                 "sqrt": lambda: self.inv(self.scaled(2, k)),
                 "exp": lambda: k,
                 "log1p": lambda: self.inv(self.add(self.rat(1), i)),
                 "tanh": lambda: self.sub(self.rat(1), self.sq(k)),
                 "erf": lambda: self.mul(self.scaled(2, self.inv(self.sqrt(self.pi()))), self.exp(self.neg(self.sq(i)))),
                 "sin": lambda: self.sin(self.add(i, self.scaled(half, self.pi()))),
                 "softplus": lambda: self.scaled(half, self.add(self.rat(1), self.tanh(self.scaled(half, i))))}
        return self.mul(slope[op](), ti)

    def power(self, i: int, p: int) -> int:
        """Slot i to the p-th power (p >= 1), by squaring."""
        result = None
        while True:
            if p & 1:
                result = i if result is None else self.mul(result, i)
            p >>= 1
            if not p:
                return result
            i = self.sq(i)


def _points(width: float, level: int, shift: int) -> tuple[int, ...]:
    """Grid indices (cells n 2^-(level + shift)) covering [-width, width], cells h(z) = 2^-level max(1, e^(z^2/6) / 4)
    min(1, max(2^-shift, |z|)) wide (at most 1/16): a cell's midpoint error ~ h^3 |(g phi)''| balances along the
    density (h ~ phi^(-1/3)) and, for features 2^-shift wide at 0 that flatten like a power of |z| beyond them
    (|g''/g| ~ 1/z^2), along z."""
    unit = 1 << level + shift
    right, n, edge = [0], 0, math.ceil(width * unit)
    while n < edge:
        z = n / unit
        h = max(1.0, math.exp(z * z / 6) / 4) * min(1.0, max(2.0 ** -shift, z)) * (1 << shift)
        n = min(n + min(unit >> 4, max(1, int(h))), edge)
        right.append(n)
    return tuple(-m for m in reversed(right[1:])) + tuple(right)


Range = tuple[Fraction, Fraction]
RMS_BITS = 36           # an input RMS is read as a range 2^(1 - RMS_BITS) wide relative (`rms_range`)


def rms_range(input_rms) -> Range:
    """A rational range holding |input_rms| that its float-noise variants share: r0 -+ 2^(e0 - RMS_BITS), r0 the input
    RMS rounded to a multiple of 2^(e - 1 - RMS_BITS), 2^e <= r < 2^(e+1), 2^e0 <= r0 < 2^(e0+1) (so 1 - ulp and
    1 + ulp share 1 -+ 2^-RMS_BITS); 0 at 0."""
    r = Fraction(abs(input_rms))
    if r == 0:
        return r, r
    unit = Fraction(2) ** (math.frexp(float(r))[1] - 2 - RMS_BITS)
    r0 = round(r / unit) * unit
    half = Fraction(2) ** (math.frexp(float(r0))[1] - 1 - RMS_BITS)
    return r0 - half, r0 + half


def _box(box: tuple[Range, ...]) -> list[str]:
    return [str(len(box)), *(f"{lo.numerator} {lo.denominator} {hi.numerator} {hi.denominator}" for lo, hi in box)]


@lru_cache(maxsize=4096)
def _request(instructions: tuple[str, ...], slots: tuple[int, ...], level: int, shift: int,
             width: float, box: tuple[Range, ...] = ()) -> tuple[tuple[Fraction, Fraction], ...]:
    points = _points(width, level, shift)
    text = " ".join(["quad", *_box(box), str(len(instructions)), *instructions, str(len(slots)), *map(str, slots),
                     str(level + shift), str(len(points)), *map(str, points)])
    numbers = quad_table.ask(text).split()
    if len(numbers) != 4 * len(slots):
        raise core.CoreError(f"quad: {len(numbers)} numbers for {len(slots)} slots")
    ends = [Fraction(int(num), int(den)) for num, den in zip(*[iter(numbers)] * 2)]
    return tuple(zip(ends[::2], ends[1::2]))


ODD, EVEN, UNKNOWN = "odd", "even", "unknown"


@core.verified(lambda instructions, slots: (UNKNOWN,) * len(slots))
@lru_cache(maxsize=256)
def parities(instructions: tuple[str, ...], slots: tuple[int, ...]) -> tuple[str, ...]:
    """Each slot's certified parity in var for every parameter value (`Core/Parity.lean`): `ODD`, `EVEN` or
    `UNKNOWN`."""
    params = 1 + max((int(op.split()[1]) for op in instructions if op.startswith("p ")), default=-1)
    text = " ".join(["parity", str(params), str(len(instructions)), *instructions, str(len(slots)), *map(str, slots)])
    answer = core.ask(text)
    verdicts = tuple(answer.split())
    if len(verdicts) != len(slots) or not set(verdicts) <= {ODD, EVEN, UNKNOWN}:
        raise core.CoreError(f"parity: {answer!r} for {len(slots)} slots")
    return verdicts


_collected: dict | None = None      # in `prefetched`'s first pass: the nest-shift requests to ask first (`quad_table.group`)


_deferring: set = set()     # in that pass: the `deferrable` reads that deferred


class _Deferred(Exception):
    """A nested request `prefetched` collects instead of asking."""


def deferrable(read):
    """``read`` (under a cache, making nested requests) deferring at once in `prefetched`'s first pass where it already
    deferred for the same arguments."""
    @wraps(read)
    def remembered(*args):
        if _collected is None:
            return read(*args)
        if (read, args) in _deferring:
            raise _Deferred
        try:
            return read(*args)
        except _Deferred:
            _deferring.add((read, args))
            raise
    return remembered


def prefetched(reads) -> None:
    """Prepare ``reads`` (callables): run them once collecting the nest-shift requests they would ask the core first,
    and ask those together (`quad_table.prefetch`), so the reads that follow find the replies. Inside another's first pass
    it collects for that one (raising `_Deferred` if a read deferred). A cached read's cache keeps no deferred value
    (`lru_cache` stores no exception); a pass stops at the first other exception, which the reads raise themselves."""
    global _collected
    outer = _collected is not None
    if not outer:
        _collected = {}
    deferred = False
    try:
        for read in reads:
            try:
                read()
            except _Deferred:
                deferred = True
            except Exception:
                break
    finally:
        if not outer:
            collected, _collected = _collected, None
            _deferring.clear()
    if outer and deferred:
        raise _Deferred
    if not outer:
        quad_table.prefetch(collected)


def nested(inner, outer: Program, slot: int, *, left, right, grid: int, z_grid: int, start: int,
           blocks, box: tuple[Range, ...] = (), shift: bool = False) -> Range:
    """Enclose ∫ over v ∈ ℝ for every θ in box (`Nest.integrate_sound`, or `Nest.translated_sound` with shift).

    Outer reads v and (inner means..., θ...). Lean extends sqrt by zero on negative arguments.
    The grid must straddle zero and total at most 2^24 stops × z-points × inner programs.
    """
    if not core.available():
        raise DerivationError(f"no certified integral: {core.UNAVAILABLE.name}")
    text = _nest_request(inner, outer, slot, left=left, right=right, grid=grid, z_grid=z_grid, start=start,
                         blocks=blocks, box=box, shift=shift)
    if _collected is not None and shift and not quad_table.answered(text):
        quad_table.group(_collected, text)
        raise _Deferred
    try:
        answer = quad_table.ask(text)
    except core.CoreError as error:
        raise DerivationError(f"no certified integral: {error}") from error
    try:
        a, b, c, d = map(int, answer.split())
        return Fraction(a, b), Fraction(c, d)
    except (ValueError, ZeroDivisionError) as error:
        raise core.CoreError(f"nest: expected two rationals, got {answer!r}") from error


def _nest_request(inner, outer, slot, *, left, right, grid, z_grid, start, blocks, box=(), shift=False):
    # Inner tuples: (program, slot, uniform, left, right, ratio), reading x=Z and parameters (ratio·v, θ...).
    # Positive slope hints select affine minorants of exp; nonpositive selects zero.
    # A block (z_points, v_stops) shares the Z grid, coordinates in units of 2^-{z_grid,grid}.

    def code(program, k, *slopes):
        return [str(len(program.instructions)), *program.instructions, str(k),
                *(f"{q.numerator} {q.denominator}" for q in map(Fraction, slopes))]

    header = [*_box(box), str(len(inner))]
    for spec in inner:
        header.extend(code(*spec))
    header.extend(code(outer, slot, left, right))
    header.extend(map(str, (grid, z_grid, start)))
    lines = _block_lines(tuple((tuple(z), tuple(v)) for z, v in blocks))
    return "\n".join(["nest-shift" if shift else "nest", " ".join(header), *([lines] if blocks else [])])


@lru_cache(maxsize=64)
def _block_lines(blocks):
    """A grid's block lines: (points, stops) each as "<nz> <z points> <nv> <v stops>"."""
    return "\n".join(" ".join([str(len(zs)), *map(str, zs), str(len(stops)), *map(str, stops)]) for zs, stops in blocks)


def expectations(program: Program, slots, scale: float = 1.0, sizes=None, tolerance: float = TOLERANCE,
                 box: tuple[Range, ...] = ()) -> tuple[tuple[Fraction, Fraction], ...]:
    """Certified enclosures of E g_k(Z), g_k = slot k of ``program`` at var = Z, for each of ``slots``, valid for every
    parameter i in its range ``box[i]`` (`expectRat_sound`), in one core request per refinement (the program runs once
    per cell), its features ~1/``scale`` wide in z: refined until each width is at most ``tolerance`` times the larger
    of its endpoints' magnitudes and its size (``sizes`` of the enclosures, one per slot; 0 without), or the finest grid,
    `GRID` + `REFINEMENTS` - 1, is reached (the last enclosures, still certified). A looser tolerance starts on a
    coarser grid (the width falls 4-fold per level). Refused without the compiled core (its conservative path has no
    enclosure to give), beyond `MAX_SHIFT`, and where the core refuses the program (no growth bound, a cell without an
    enclosure)."""
    if not core.available():
        raise DerivationError(f"no certified Gaussian expectation: {core.UNAVAILABLE.name}")
    shift = max(0, math.ceil(math.log2(max(scale, 1.0))))
    if shift > MAX_SHIFT:
        raise DerivationError(f"no certified Gaussian expectation at feature scale {scale:g}: beyond 2^{MAX_SHIFT} the "
                              "core's exact elementary functions are too costly")
    instructions, slots = tuple(program.instructions), tuple(slots)
    for level in range(max(0, GRID - max(0, int(math.log(tolerance / TOLERANCE, 4)))), GRID + REFINEMENTS):
        try:
            bounds = _request(instructions, slots, level, shift, 12.0 + 4 * max(0, level - GRID), tuple(box))
        except core.CoreError as error:
            raise DerivationError(f"no certified Gaussian expectation: {error}") from error
        floors = [0] * len(slots) if sizes is None else sizes(bounds)
        if all(hi - lo <= tolerance * max(abs(lo), abs(hi), s) for (lo, hi), s in zip(bounds, floors)):
            break
    return bounds


def _activation(fn: str, b: Program, x: int) -> int:
    """The slot of registry activation ``fn`` (a family member's key too) applied to slot x (`Activation.program`)."""
    program = ACTIVATIONS[fn].program
    if program is None:
        raise DerivationError(f"{fn}: floored (`Activation.floored`), it is NaN on a Gaussian input's negative half: "
                              "its Gaussian expectations do not exist")
    return program(b, x)


def _mid(rms: Range) -> Fraction:
    return (rms[0] + rms[1]) / 2


def moment_unit(fn: str, input_rms) -> Fraction:
    """The scale `act_moment_bound` normalises fn(x) by: the midpoint of the input RMS's range (`rms_range`) below 1
    where fn(0) = 0, else 1."""
    return _unit(fn, rms_range(input_rms))


def _unit(fn: str, rms: Range) -> Fraction:
    return _mid(rms) if 0 < _mid(rms) < 1 and ACTIVATIONS[fn].zero_at_zero else Fraction(1)


def _scaled(fn: str, b: Program, unit: Fraction) -> int:
    """The slot of fn(r Z) / ``unit``, r parameter 0 (the input RMS, read over its range)."""
    return b.scaled(1 / unit, _activation(fn, b, b.mul(b.param(0), b.var())))


def _function(fn: str, b: Program, rms: Range, derivative: bool) -> tuple[int, Fraction]:
    """(slot, unit): fn(r Z) / `_unit`, or fn'(r Z) unscaled (`Program.derivative`), r parameter 0."""
    if derivative:
        x = b.mul(b.param(0), b.var())
        return b.derivative(_activation(fn, b, x), x), Fraction(1)
    unit = _unit(fn, rms)
    if unit < MIN_RMS:
        raise DerivationError(f"{fn}: no certified expectation at input RMS {float(_mid(rms)):g} < 2^-32: the core's "
                              "precision is absolute (2^-64)")
    return _scaled(fn, b, unit), unit


def act_moment_bound(fn: str, p: int, input_rms, tolerance: float = TOLERANCE, size: float = 0.0,
                     derivative: bool = False) -> tuple[Fraction, Fraction]:
    """A certified enclosure of E g(x)^p, x ~ N(0, r^2), g = fn (``derivative``: fn', the program's weak derivative),
    for every r in the range of ``input_rms`` (`rms_range`), refined to ``tolerance`` (`expectations`; ``size`` in
    units of `moment_unit`^p): exact where p = 2 and the core decides the activation's second moment
    (`constants.exact_second_moment`). Below input RMS 1 the program of an fn with fn(0) = 0 is (fn(rZ) / u)^p,
    u = `moment_unit`, and the enclosure is scaled by u^p, so the core's absolute precision stays relative."""
    r = Fraction(abs(input_rms))
    if p == 2 and not derivative and (c := exact_second_moment(fn)) is not None:
        second = r * r * c
        return second, second
    rms = rms_range(r)
    b = Program()
    slot, unit = _function(fn, b, rms, derivative)
    (low, high), = expectations(b, [b.power(slot, p)], float(_mid(rms)), lambda bounds: [size], tolerance, (rms,))
    return low * unit ** p, high * unit ** p


def act_abs_bound(fn: str, input_rms, tolerance: float = TOLERANCE,
                  derivative: bool = False) -> tuple[Fraction, Fraction]:
    """A certified enclosure of E |g(x)|, x ~ N(0, r^2), g = fn (``derivative``: fn'), for every r in the range of
    ``input_rms`` (`rms_range`), of |g| = sqrt(g^2) refined to ``tolerance`` (`expectations`); scaled like
    `act_moment_bound` below input RMS 1."""
    return _abs_bound(fn, rms_range(input_rms), tolerance, derivative)


@lru_cache(maxsize=None)
def _abs_bound(fn: str, rms: Range, tolerance: float, derivative: bool) -> tuple[Fraction, Fraction]:
    b = Program()
    slot, unit = _function(fn, b, rms, derivative)
    (low, high), = expectations(b, [b.sqrt(b.sq(slot))], float(_mid(rms)), lambda bounds: [0.0], tolerance, (rms,))
    return low * unit, high * unit


def hermite_coefficients(fn: str, input_rms, degree: int = DEGREE, derivative: bool = False) -> tuple:
    """Certified enclosures (totals, coefficients), for every r in the range of ``input_rms`` (`rms_range`), of
    M_j = E (r^j g^(j)(rZ))^2, j < `ORDERS` (the Parseval totals `mehler_tail` reads; from the first the core refuses
    (inv of a vanishing sqrt) or whose g^(j) has a jump (`NoWeakDerivative`), None: the rest stands) and of
    c_k = E g(rZ) He_k(Z), k = 0..degree (probabilists' Hermite polynomials), g = fn (``derivative``: fn',
    `Program.derivative`), one core request per refinement. The core reads g - a, a = g(0) (`_centre`), added back
    exactly, so each c_k is refined to `TOLERANCE` of sqrt(k! E (g - a)^2), not of the offset; c_k = 0 exactly where the
    core certifies (g - a)(rZ) He_k(Z) odd (`parities`). fn(rZ) is read as fn(rZ) / `moment_unit`, scaled back exactly
    (fn' is not scaled)."""
    return _hermite(fn, rms_range(input_rms), degree, derivative)


@lru_cache(maxsize=256)
def _hermite(fn: str, rms: Range, degree: int, derivative: bool) -> tuple:
    unit = Fraction(1) if derivative else _unit(fn, rms)
    if unit < MIN_RMS:
        raise DerivationError(f"{fn}: no certified Hermite coefficients at input RMS {float(_mid(rms)):g} < 2^-32: the "
                              "core's precision is absolute (2^-64)")
    b = Program()
    z = b.var()
    r = b.param(0)
    x = b.mul(r, z)
    g = b.derivative(_activation(fn, b, x), x) if derivative else b.scaled(1 / unit, _activation(fn, b, x))
    a = _centre(fn, derivative) / unit
    if a:
        g = b.sub(g, b.rat(a))
    products, previous, current = [g], b.rat(1), z
    for k in range(1, degree + 1):
        if k > 1:       # He_k = z He_(k-1) - (k - 1) He_(k-2)
            previous, current = current, b.sub(b.mul(z, current), b.scaled(k - 1, previous))
        products.append(b.mul(g, current))
    orders = [k for k, parity in enumerate(parities(tuple(b.instructions), tuple(products))) if parity != ODD]
    wanted = [products[k] for k in orders]
    totals, lengths, slope, power = [b.sq(g)], [len(b.instructions)], g, b.rat(1)
    for _ in range(1, ORDERS):
        try:
            slope = b.derivative(slope, x)
        except NoWeakDerivative:     # g^(j) has a jump: the totals stop at M_(j-1)
            break
        power = b.mul(power, r)
        totals.append(b.sq(b.mul(power, slope)))
        lengths.append(len(b.instructions))
    # the request less the instructions of the totals the core refuses, which it would run too
    for count in range(len(totals), 0, -1):
        program = Program()
        program.instructions = b.instructions[:lengths[count - 1]]
        try:
            found = expectations(program, [*totals[:count], *wanted], float(max(_mid(rms), 1)), lambda bounds: [
                *[0] * count, *(math.sqrt(math.factorial(k) * bounds[0][1]) for k in orders)], box=(rms,))
            break
        except DerivationError:
            if count == 1:      # a refusal not due to the derivatives' instructions
                raise
    coefficients = dict(zip(orders, found[count:]))
    c0 = coefficients.get(0, (0, 0))
    coefficients[0] = (a + c0[0], a + c0[1])
    # E g^2 = a^2 + 2 a E(g - a) + E (g - a)^2; the derivatives' totals do not see a
    cross = sorted((2 * a * c0[0], 2 * a * c0[1]))
    totals = [(max(0, a * a + cross[0] + found[0][0]), a * a + cross[1] + found[0][1]), *found[1:count]]
    return (tuple((lo * unit ** 2, hi * unit ** 2) for lo, hi in totals) + (None,) * (ORDERS - count),
            tuple((lo * unit, hi * unit) for lo, hi in (coefficients.get(k, (0, 0)) for k in range(degree + 1))))


def _centre(fn: str, derivative: bool) -> Fraction:
    """fn(0) (``derivative``: fn'(0)); any rational is exact (added back), this one keeps g - a small."""
    act = ACTIVATIONS[fn]
    return Fraction(act.derivative_at_zero if derivative else float(act.numpy(np.float64(0.0))))


def act_corr_bound(fn: str, input_rms, rho, degree: int = DEGREE,
                   derivative: bool = False) -> tuple[Fraction, Fraction]:
    """A certified enclosure of E g(x) g(y) / E g(x)^2, g = fn (``derivative``: fn'), for x, y ~ N(0, input_rms^2)
    with correlation ``rho``: Mehler's formula E g(x) g(y) = sum_k c_k^2 rho^k / k! over `hermite_coefficients`, its tail
    bounded by Parseval (`mehler_tail`; sum_k k^(j) a_k = E (r^j g^(j)(x))^2, the Hermite coefficients of g^(j) being
    c_(k+j) / r^j by Stein, absent where the core refuses their programs). Mehler's formula, Parseval and Stein are
    proved (`HermiteGauss.correlation_mem_enclosure`): Mehler and Parseval need only g in L2; M_j (j >= 1) needs g
    C^j with derivatives to order j polynomially bounded. Premises not proved: (1) the M_j programs (Python forward-mode
    `Program.derivative`) denote E (r^j g^(j)(rZ))^2; (2) the He_k programs (Python recursion) denote He_k; (3) each
    shipped activation's program meets the derivative hypothesis. Uncovered: a total through a derivative kink
    (bounded_decay's M_1). Exactly 1 at rho = 1, within [-1, 1]."""
    rho = Fraction(rho)
    if not -1 <= rho <= 1:
        raise ValueError(f"{fn}: rho must be in [-1, 1], got {rho}")
    totals, coefficients = hermite_coefficients(fn, input_rms, degree, derivative)
    if totals[0][0] <= 0:
        name = fn + "'" * derivative
        raise DerivationError(f"{name}: E g(x)^2 is not certified positive at input RMS {input_rms}")
    weights = [square(c) for c in coefficients]
    return correlation([(lo / math.factorial(k), hi / math.factorial(k)) for k, (lo, hi) in enumerate(weights)],
                       totals, rho)


# Mesh sizes and slope hints affect cost, width and refusals only. Nest checks both tails and every cell.
def exp_slopes(rate, scale):
    """Minorants for exp(rate*y - exp(y)): constant cap and opposite slopes tilted by ≤7 Gaussian widths."""
    delta = min(rate, Fraction(1, math.ceil(scale / 7)) if scale > 7 else int(7 / scale))
    return rate, rate - delta, rate + delta


@lru_cache(maxsize=256)
def translated_grid(scale, level, peak=None, kernels=None):
    """Blocks in v for kernels of scale*(Z+v). Integrate a series on each block, or for steep products use
    the line rule with subdivisions near the predicted peak (centre, spread). ``kernels``: the (scale, ratio) of each
    inner kernel, a function of scale (z + ratio v) (default: one at ``scale``, ratio 1); the Gaussian points resolve each."""
    if not 1 / 32 <= scale <= 128:
        raise DerivationError(f"translated grid needs scale in [1/32, 128], got {scale}; smaller scales use a series")
    kernels = kernels or ((scale, 1),)
    unit = 1 << 24
    if peak:
        centre, spread = peak
        left = math.ceil(12 + (34 + 4 * level) / scale)
        right = math.ceil(12 + (17 + 4 * level) / scale)
        radius, step = 13, 0.15 / 1.5 ** level
    else:
        left = math.ceil(8 + (19 + 6 * level) / scale)
        right = math.ceil(7 + (7 + 14 * level) / scale)
        radius, step = (10 if level == 0 else 16), (0.25, 0.13, 0.065)[level]
    blocks = []
    a = -left * unit
    while a < right * unit:
        v = a / unit
        if peak:
            dist = abs(v - centre) / spread
            h = min(5.8 / radius, step * max(1, dist / 3))
            far = v < centre - 13 * spread or v > centre + 10 * spread
        else:
            far = v < -6 - 10 / scale or v > 5 + 3 / scale
            h = 5 / radius if far else min(5 / radius, step * max(1, (abs(v) - 2 / scale) / 4))
        b = min(right * unit, a + round(unit * h))
        stops = (b,)
        if peak:
            if right * unit - b == 1:
                b += 1
            stride = max(1, round(unit * 0.001 * spread * max(1, (dist / 4) ** 2) / 2 ** level))
            stops = (*range(a + min(stride, (b - a) // 2), b, stride), b)
        # Resolve the normal density and the exponentials. Grade out into their flat tails.
        points = [-radius * unit]
        z = -radius
        while z < radius:
            if peak:
                base = 0.5 if abs(z) > 8 else min(0.45, 0.8 / (abs(z) + 0.5))
            else:
                base = 0.8 if abs(z) >= 7 + level else min(2 * step, 3.5 * step / (abs(z) + 0.5))
            dz = min(_spacing(base, z, v, k, ratio, level, step, peak, far) for k, ratio in kernels)
            z = min(radius, z + dz)
            points.append(round(z * unit))
        blocks.append((tuple(dict.fromkeys(points)), stops))
        a = b
    return MappingProxyType(dict(left=0, grid=24, z_grid=24, start=-left << 24, blocks=tuple(blocks), shift=True))


def _spacing(dz, z, v, scale, ratio, level, step, peak, far):
    """The Gaussian-point spacing at z for the kernel of ``scale`` * (z + ``ratio`` v), at most ``dz``."""
    x = scale * (z + ratio * v)
    edge = -27 if peak else -16 - 4 * level
    if not peak and level and abs(z) >= 9:
        dz = 1.
    elif x < edge:
        dz = min(1. if peak else 2., (edge + 1 - x) / scale)
    elif x < (4.5 if peak else 4.3):
        dz = min(dz, (2 if peak else 1.65) * step / (scale * max(1., math.exp(x) / 5)))
    elif peak and x < 9:
        dz = min(dz, 0.7 / scale)
    if far:
        dz = max(dz, min(0.3, 0.5 / scale) if peak else min(0.5, 0.6 / scale))
    return dz


def integral(b: Program, slot: int, centre, spread, right, level: int, slope=0) -> Range:
    """A log-coordinate integral with unit-scale shoulders around [centre, centre + spread]."""
    unit = 1 << 20
    a = min(0, math.floor(centre) - 24 - 5 * level)
    stop = max(0, math.ceil(right) + 5 * level)
    points = []
    for i in range(a, stop):
        distance = max(0, centre - i - 1, i - centre - spread)
        shift = min(6, int(distance / 3))
        step = unit >> (9 + level - shift)
        points.extend(range(i * unit + step, (i + 1) * unit + 1, step))
    return nested([], b, slot, left=0, right=slope, grid=20, z_grid=0, start=a * unit, blocks=[([], points)])


def linear_range(terms) -> Range:
    """Rational linear combination of interval entries; coefficients may have either sign."""
    low = high = Fraction(0)
    for coefficient, (a, b) in terms:
        x, y = Fraction(coefficient) * a, Fraction(coefficient) * b
        low += min(x, y)
        high += max(x, y)
    return low, high


def refined(what, enclosure, *, levels=range(3), read=None):
    """Retry the final read with finer enclosures. A failed integral is not a request for a midpoint."""
    from .constants import checked, midpoint

    def scalar(label, bounds):
        return midpoint(checked(label, *bounds, 0))

    reader = read or scalar
    for level in levels[:-1]:
        bounds = enclosure(level)
        try:
            return reader(what, bounds)
        except DerivationError:
            pass
    return reader(what, enclosure(levels[-1]))
