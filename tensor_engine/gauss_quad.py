"""Certified Gaussian expectations: E g(Z), Z ~ N(0, 1), enclosed by the verified core's quadrature checker
(`Core/Gauss.lean`, soundness `expectMany_sound`) for g a straight-line `Program`, and slots certified odd in var
(`Core/Parity.lean`, `parity_sound`, `parity_odd_expectation`: E g(Z) = 0). Python only chooses the cells; the
core computes every enclosure (midpoint and flat rules per cell, the Gaussian tails from a growth bound). An
activation's program equals the executed function by test, up to `Activation.program_excess` (softplus: torch's
threshold), which the enclosures of its moments do not include; its derivative program (`Program.derivative`) is the
program's exact derivative, which differs from the executed backward where the program differs from the executed
function (softplus above its threshold: torch's backward is exactly 1 there)."""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

from . import core
from .activations import ACTIVATIONS
from .constants import claimed_second_moment
from .errors import DerivationError

GRID = 11               # finest cells 2^-GRID wide (in z) at unit scale
REFINEMENTS = 2         # each halves the cells and widens the range
MAX_SHIFT = 12          # features at most 2^-MAX_SHIFT wide (the core's exact exp grows with its argument)
TOLERANCE = 1e-7        # relative width an expectation is refined to reach (past it the wider enclosure stands)
MIN_RMS = Fraction(1, 2 ** 32)  # below it the core's 2^-64 absolute precision leaves the moments no relative accuracy
DEGREE = 20             # Hermite coefficients in Mehler's series (`act_corr_bound`); past ~24 the core's widths win


class Program:
    """A straight-line program in the core's instruction syntax (`Core/GaussApi.lean`): each method appends one
    instruction and returns its slot."""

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

    def tanh(self, i: int) -> int:
        return self._push("tanh", i)

    def erf(self, i: int) -> int:
        return self._push("erf", i)

    def sin(self, i: int) -> int:
        return self._push("sin", i)

    def softplus(self, i: int) -> int:
        return self._push("softplus", i)

    def scaled(self, q, i: int) -> int:
        return self.mul(self.rat(q), i)

    def derivative(self, slot: int, wrt: int) -> int:
        """The slot of d(``slot``)/d(slot ``wrt``) by forward-mode differentiation, every other slot (``x`` too) held
        fixed: one rule per instruction kind. `inv` of a vanishing `sqrt` (a kink) makes the core refuse the cell."""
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
        if op in ("r", "pi", "x"):
            return None
        i, *rest = map(int, args)
        ti = tangent(i)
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
                 "sq": lambda: self.scaled(2, i),
                 "inv": lambda: self.neg(self.sq(k)),
                 "sqrt": lambda: self.inv(self.scaled(2, k)),
                 "exp": lambda: k,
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


@lru_cache(maxsize=4096)
def _request(instructions: tuple[str, ...], slots: tuple[int, ...], level: int, shift: int,
             width: float) -> tuple[tuple[Fraction, Fraction], ...]:
    points = _points(width, level, shift)
    text = " ".join(["quad", str(len(instructions)), *instructions, str(len(slots)), *map(str, slots),
                     str(level + shift), str(len(points)), *map(str, points)])
    numbers = core.ask(text).split()
    if len(numbers) != 4 * len(slots):
        raise core.CoreError(f"quad: {len(numbers)} numbers for {len(slots)} slots")
    ends = [Fraction(int(num), int(den)) for num, den in zip(*[iter(numbers)] * 2)]
    return tuple(zip(ends[::2], ends[1::2]))


ODD, EVEN, UNKNOWN = "odd", "even", "unknown"


@core.verified(lambda instructions, slots: (UNKNOWN,) * len(slots))
@lru_cache(maxsize=256)
def parities(instructions: tuple[str, ...], slots: tuple[int, ...]) -> tuple[str, ...]:
    """Each slot's certified parity in var (`Core/Parity.lean`): `ODD`, `EVEN` or `UNKNOWN`."""
    text = " ".join(["parity", str(len(instructions)), *instructions, str(len(slots)), *map(str, slots)])
    answer = core.ask(text)
    verdicts = tuple(answer.split())
    if len(verdicts) != len(slots) or not set(verdicts) <= {ODD, EVEN, UNKNOWN}:
        raise core.CoreError(f"parity: {answer!r} for {len(slots)} slots")
    return verdicts


def expectations(program: Program, slots, scale: float = 1.0, sizes=None,
                 tolerance: float = TOLERANCE) -> tuple[tuple[Fraction, Fraction], ...]:
    """Certified enclosures of E g_k(Z), g_k = slot k of ``program`` at var = Z, for each of ``slots``, in one core
    request per refinement (the program runs once per cell), its features ~1/``scale`` wide in z: refined until each
    width is at most ``tolerance`` times the larger of its endpoints' magnitudes and its size (``sizes`` of the
    enclosures, one per slot; 0 without), or the finest grid, `GRID` + `REFINEMENTS` - 1, is reached (the last
    enclosures, still certified). A looser tolerance starts on a coarser grid (the width falls 4-fold per level).
    Refused without the compiled core (its conservative path has no enclosure to give), beyond `MAX_SHIFT`, and where
    the core refuses the program (no growth bound, a cell without an enclosure)."""
    if not core.available():
        raise DerivationError(f"no certified Gaussian expectation: {core.UNAVAILABLE.name}")
    shift = max(0, math.ceil(math.log2(max(scale, 1.0))))
    if shift > MAX_SHIFT:
        raise DerivationError(f"no certified Gaussian expectation at feature scale {scale:g}: beyond 2^{MAX_SHIFT} the "
                              "core's exact elementary functions are too costly")
    instructions, slots = tuple(program.instructions), tuple(slots)
    for level in range(max(0, GRID - max(0, int(math.log(tolerance / TOLERANCE, 4)))), GRID + REFINEMENTS):
        try:
            bounds = _request(instructions, slots, level, shift, 12.0 + 4 * max(0, level - GRID))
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


def moment_unit(fn: str, input_rms) -> Fraction:
    """The scale `act_moment_bound` normalises fn(x) by: the input RMS r below 1 where fn(0) = 0, else 1."""
    r = Fraction(abs(input_rms))
    return r if 0 < r < 1 and ACTIVATIONS[fn].zero_at_zero else Fraction(1)


def act_moment_bound(fn: str, p: int, input_rms, tolerance: float = TOLERANCE,
                     size: float = 0.0) -> tuple[Fraction, Fraction]:
    """A certified enclosure of E fn(x)^p, x ~ N(0, input_rms^2) (``input_rms`` taken exactly as a rational), refined to
    ``tolerance`` (`expectations`; ``size`` in units of `moment_unit`^p): exact where p = 2 and the activation's second
    moment is a claim (`Activation.second_moment_claim`). Below input RMS 1 the program of an fn with fn(0) = 0 is
    (fn(rZ) / r)^p and the enclosure is scaled by r^p, so the core's absolute precision stays relative."""
    r = Fraction(abs(input_rms))
    if p == 2 and ACTIVATIONS[fn].second_moment_claim is not None:
        second = r * r * claimed_second_moment(fn)
        return second, second
    unit = moment_unit(fn, r)
    if unit < MIN_RMS:
        raise DerivationError(f"{fn}: no certified moment at input RMS {float(r):g} < 2^-32: the core's precision is "
                              "absolute (2^-64)")
    b = Program()
    out = b.power(b.scaled(1 / unit, _activation(fn, b, b.scaled(r, b.var()))), p)
    (low, high), = expectations(b, [out], float(r), lambda bounds: [size], tolerance)
    return low * unit ** p, high * unit ** p


@lru_cache(maxsize=256)
def hermite_coefficients(fn: str, input_rms: Fraction, degree: int = DEGREE, derivative: bool = False) -> tuple:
    """Certified enclosures of E g(rZ)^2, of E (r g'(rZ))^2 (None where the core refuses it, a kink: the rest stands) and
    of c_k = E g(rZ) He_k(Z), k = 0..degree (probabilists' Hermite polynomials), g = fn (``derivative``: fn', the
    program's forward-mode derivative, `Program.derivative`), from one program in one core request per refinement, each
    c_k refined to `TOLERANCE` of its Cauchy-Schwarz size sqrt(k! E g(rZ)^2) (a zero c_k too); c_k = 0 exactly where the
    core certifies g(rZ) He_k(Z) odd (`parities`; the true coefficient, g(rZ) being in L2 by the energy slot's certified
    integrability, `expectMany_sound`). fn(rZ) is read as fn(rZ) / `moment_unit`, scaled back exactly, as
    `act_moment_bound`; fn' is not scaled. Returns (energy, slope, coefficients)."""
    r = Fraction(abs(input_rms))
    unit = Fraction(1) if derivative else moment_unit(fn, r)
    if unit < MIN_RMS:
        raise DerivationError(f"{fn}: no certified Hermite coefficients at input RMS {float(r):g} < 2^-32: the core's "
                              "precision is absolute (2^-64)")
    b = Program()
    z = b.var()
    x = b.scaled(r, z)
    g = b.derivative(_activation(fn, b, x), x) if derivative else b.scaled(1 / unit, _activation(fn, b, x))
    products, previous, current = [g], b.rat(1), z
    for k in range(1, degree + 1):
        if k > 1:       # He_k = z He_(k-1) - (k - 1) He_(k-2)
            previous, current = current, b.sub(b.mul(z, current), b.scaled(k - 1, previous))
        products.append(b.mul(g, current))
    energy_slot = b.sq(g)
    slope_slot = b.scaled(r * r, b.sq(b.derivative(g, x)))
    orders = [k for k, parity in enumerate(parities(tuple(b.instructions), tuple(products))) if parity != ODD]
    wanted = [products[k] for k in orders]
    try:
        energy, slope, found = _energies(b, energy_slot, slope_slot, wanted, orders, r)
    except DerivationError:
        energy, slope, found = _energies(b, energy_slot, None, wanted, orders, r)
    coefficients = dict(zip(orders, found))
    return ((energy[0] * unit ** 2, energy[1] * unit ** 2),
            None if slope is None else (slope[0] * unit ** 2, slope[1] * unit ** 2),
            tuple((lo * unit, hi * unit) for lo, hi in (coefficients.get(k, (0, 0)) for k in range(degree + 1))))


def _energies(b: Program, energy_slot: int, slope_slot: int | None, products, orders, r: Fraction):
    """`expectations` of the energy, the slope (None without its slot) and the Hermite ``products`` of ``orders``."""
    lead = [energy_slot] if slope_slot is None else [energy_slot, slope_slot]
    energy, *rest = expectations(b, [*lead, *products], float(max(r, 1)), lambda bounds: [
        *[0] * len(lead), *(math.sqrt(math.factorial(k) * bounds[0][1]) for k in orders)])
    slope = None if slope_slot is None else rest.pop(0)
    return energy, slope, rest


def _square(c: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    lo, hi = c
    return (min(lo * lo, hi * hi) if lo * hi > 0 else Fraction(0)), max(lo * lo, hi * hi)


def act_corr_bound(fn: str, input_rms, rho, degree: int = DEGREE,
                   derivative: bool = False) -> tuple[Fraction, Fraction]:
    """A certified enclosure of E g(x) g(y) / E g(x)^2, g = fn (``derivative``: fn'), for x, y ~ N(0, input_rms^2)
    with correlation ``rho``, by Mehler's formula E g(x) g(y) = sum_k c_k^2 rho^k / k! (`hermite_coefficients`): truncated after each
    d <= ``degree``, its tail lies between 0 and rho^(d+1) (E g(x)^2 - sum_(k <= d) c_k^2 / k!) (Parseval:
    sum_k c_k^2 / k! = E g(x)^2), within that magnitude of 0 for rho < 0; for rho in [0, 1] it is also at least
    R0 - (1 - rho) R1 (rho^k >= 1 - k (1 - rho)), R0 the Parseval remainder and R1 = sum_(k > d) k c_k^2 / k! =
    E (x g'(x))^2 - sum_(k <= d) k c_k^2 / k! (derivative Parseval: the Hermite coefficients of g' are c_(k+1) / r by
    Stein; absent where the core refuses g'' at a kink); the tightest of these enclosures. All are classical facts of
    the Hermite basis of L2(N(0, 1)), cited, not formalised: certified only given them.
    Exactly 1 at rho = 1, and within [-1, 1] (Cauchy-Schwarz)."""
    rho = Fraction(rho)
    if not -1 <= rho <= 1:
        raise ValueError(f"{fn}: rho must be in [-1, 1], got {rho}")
    (floor, energy), slope, coefficients = hermite_coefficients(fn, Fraction(abs(input_rms)), degree, derivative)
    if floor <= 0:
        raise DerivationError(f"{fn + "'" * derivative}: E g(x)^2 is not certified positive at input RMS {input_rms}")
    if rho == 1:
        return Fraction(1), Fraction(1)
    low = high = captured = captured_hi = captured_slope = Fraction(0)
    lowest, highest = -energy, energy
    for k, c in enumerate(coefficients):
        square = _square(c)
        weight = rho ** k / math.factorial(k)
        low += min(square[0] * weight, square[1] * weight)
        high += max(square[0] * weight, square[1] * weight)
        captured += square[0] / math.factorial(k)
        captured_hi += square[1] / math.factorial(k)
        captured_slope += k * square[0] / math.factorial(k)
        tail = abs(rho) ** (k + 1) * max(energy - captured, Fraction(0))
        tail_low = Fraction(0)
        if rho >= 0 and slope is not None:
            tail_low = max(floor - captured_hi - (1 - rho) * (slope[1] - captured_slope), Fraction(0))
        lowest, highest = max(lowest, low - (tail if rho < 0 else 0) + tail_low), min(highest, high + tail)
    return (max(min(lowest / floor, lowest / energy), Fraction(-1)),
            min(max(highest / floor, highest / energy), Fraction(1)))
