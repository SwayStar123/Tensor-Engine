"""Certified Gaussian expectations: E g(Z), Z ~ N(0, 1), enclosed by the verified core's quadrature checker
(`Core/Gauss.lean`, soundness `expectMany_sound`) for g a straight-line `Program`, and slots certified odd in var
(`Core/Parity.lean`, `parity_sound`, `parity_odd_expectation`: E g(Z) = 0). Python only chooses the cells; the
core computes every enclosure (midpoint and flat rules per cell, the Gaussian tails from a growth bound).
Enclosures are memoised by request (`quad_cache`). Around 1, use one interval parameter across the whole program:
`expectMany_sound` holds for every parameter in the box. Else use the exact rational RMS. The E|act| and
correlation midpoints can differ between cell and point. Each request tries the cell first when eligible,
then the point if its budget or sign is unresolved, independently of previous readings or cache hits.
An activation's program equals the executed function by test, up to `Activation.program_excess` (softplus: torch's
threshold), which the enclosures of its moments do not include; its derivative program (`Program.derivative`) is the
program's exact derivative, which differs from the executed backward where the program differs from the executed
function (softplus above its threshold: torch's backward is exactly 1 there)."""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

from . import core, quad_cache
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


# Natural interval evaluation costs first-order width in r, versus second-order in the z mesh.
# Share a box around the unit scale (including both sides of the normalisation/grid switch there).
UNIT_RADIUS = Fraction(1, 2 ** 34)
UNIT_CELL = (1 - UNIT_RADIUS, 1 + UNIT_RADIUS)


def unit_cell(r) -> bool:
    """Membership is exact, not a closeness test on the float of a rational."""
    return UNIT_CELL[0] <= r <= UNIT_CELL[1]


class Program:
    """A straight-line program in the core's instruction syntax (`Core/GaussApi.lean`): each method appends one
    instruction and returns its slot."""

    def __init__(self):
        self.box: list[tuple[Fraction, Fraction]] = []
        self.instructions: list[str] = []

    def _push(self, *tokens) -> int:
        self.instructions.append(" ".join(map(str, tokens)))
        return len(self.instructions) - 1

    def rat(self, q) -> int:
        q = Fraction(q)
        return self._push("r", q.numerator, q.denominator)

    def param(self, lo, hi) -> int:
        """One constant shared by all cells; an enclosure must hold for every value in this interval."""
        self.box.append((Fraction(lo), Fraction(hi)))
        return self._push("param", len(self.box) - 1)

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

    def abs(self, i: int) -> int:
        return self._push("abs", i)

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
        fixed: one rule per instruction kind. `inv` of a vanishing `sqrt` or `abs` (a kink) makes the core refuse the cell."""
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
        if op in ("r", "pi", "x", "param"):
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
                 "abs": lambda: self.mul(i, self.inv(k)),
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
    """Grid indices (n 2^-(level + shift + 2)) covering [-width, width], cells h(z) = 2^-level max(1, e^(z^2/6) / 4)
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
    # A kink at zero costs O(h²) on each adjacent flat cell. Quarter just those widths on every grid.
    return tuple(-4 * m for m in reversed(right[1:])) + (-1, 0, 1) + tuple(4 * m for m in right[1:])


@lru_cache(maxsize=4096)
def _request(instructions: tuple[str, ...], slots: tuple[int, ...], level: int, shift: int,
             width: float, box: tuple = ()) -> tuple[tuple[Fraction, Fraction], ...]:
    params = ["box", str(len(box)), *(f"{q.numerator} {q.denominator}" for pair in box for q in pair)] if box else []
    points = _points(width, level, shift)
    text = " ".join(["quad", str(len(instructions)), *instructions, str(len(slots)), *map(str, slots),
                     *params, str(level + shift + 2), str(len(points)), *map(str, points)])
    path, key, cached = quad_cache.lookup(text)
    answer = core.ask(text) if cached is None else cached
    numbers = answer.split()
    if len(numbers) != 4 * len(slots):
        raise core.CoreError(f"quad: {len(numbers)} numbers for {len(slots)} slots")
    ends = [Fraction(int(num), int(den)) for num, den in zip(*[iter(numbers)] * 2)]
    if path is not None and cached is None:
        quad_cache.store(path, key, answer)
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
    """Certified enclosures of E g_k(Z), g_k = slot k of ``program`` at var = Z, for every parameter
    in its box and each of ``slots``. One core request per refinement (the program runs once per cell), its features
    ~1/``scale`` wide in z: refined until each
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
    # Even on the coarsest grid, the 1/16 maximum step must span at least one grid unit.
    start = max(0, 4 - shift, GRID - max(0, int(math.log(tolerance / TOLERANCE, 4))))
    for level in range(start, GRID + REFINEMENTS):
        try:
            bounds = _request(instructions, slots, level, shift, 12.0 + 4 * max(0, level - GRID), tuple(program.box))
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
    ``tolerance`` (`expectations`; ``size`` in units of `moment_unit`^p): exact where p = 2 and the core decides the
    activation's second moment (`constants.exact_second_moment`). Below the unit cell an fn with fn(0) = 0 is read as
    (fn(rZ) / r)^p and the enclosure is scaled by r^p, so the core's absolute precision stays relative."""
    r = Fraction(abs(input_rms))
    if p == 2 and (c := exact_second_moment(fn)) is not None:
        second = r * r * c
        return second, second
    unit = moment_unit(fn, r)
    if unit < MIN_RMS:
        raise DerivationError(f"{fn}: no certified moment at input RMS {float(r):g} < 2^-32: the core's precision is "
                              "absolute (2^-64)")
    return _power_bound(fn, r, unit, p, size, tolerance)


def act_abs_bound(fn: str, input_rms, tolerance: float = TOLERANCE) -> tuple[Fraction, Fraction]:
    """A certified enclosure of E |fn(x)|, x ~ N(0, input_rms^2) (``input_rms`` taken exactly as a rational), refined
    to ``tolerance`` (`expectations`); scaled like `act_moment_bound` below input RMS 1."""
    r = Fraction(abs(input_rms))
    unit = moment_unit(fn, r)
    if unit < MIN_RMS:
        raise DerivationError(f"{fn}: no certified mean absolute value at input RMS {float(r):g} < 2^-32: the core's "
                              "precision is absolute (2^-64)")
    return _power_bound(fn, r, unit, None, 0.0, tolerance)


def _power_bound(fn: str, r: Fraction, unit: Fraction, power: int | None, size: float,
                 tolerance: float) -> tuple[Fraction, Fraction]:
    """power=None for the absolute moment. Retry the original point request if the box did not meet its budget."""
    floor = size * unit ** power if power is not None else 0

    def bound(cell):
        b = Program()
        factor = b.param(*UNIT_CELL) if cell else b.rat(r)
        scale = Fraction(1) if cell else unit
        g = b.scaled(1 / scale, _activation(fn, b, b.mul(factor, b.var())))
        out = b.abs(g) if power is None else b.power(g, power)
        restore = scale if power is None else scale ** power
        (low, high), = expectations(b, [out], 1.0 if cell else float(r), lambda bounds: [floor if cell else size],
                                    tolerance)
        return low * restore, high * restore

    if unit_cell(r):
        try:
            lo, hi = bound(True)
            budget = lo if power is None else max(abs(lo), abs(hi), floor)
            if hi - lo <= tolerance * budget:
                return lo, hi
        except DerivationError:
            pass  # The wider parameter interval alone can make a cell fail.
    return bound(False)


def hermite_coefficients(fn: str, input_rms: Fraction, degree: int = DEGREE, derivative: bool = False,
                         point: bool = False) -> tuple:
    """Certified enclosures (energy, slope, coefficients) of E g(rZ)^2, of E (r g'(rZ))^2 (None where the core refuses
    the slope's program, e.g. inv of a vanishing sqrt: the rest stands, the lower tail is then unused) and of
    c_k = E g(rZ) He_k(Z), k = 0..degree (probabilists' Hermite polynomials), g = fn (``derivative``: fn', `Program.derivative`), one core request per
    refinement, each c_k refined to `TOLERANCE` of sqrt(k! E g(rZ)^2); c_k = 0 exactly where the core certifies
    g(rZ) He_k(Z) odd (`parities`). Scale back exactly as in `act_moment_bound` (fn' is not scaled).
    `point` requests the exact rational input even inside the unit cell."""
    r = Fraction(abs(input_rms))
    cell = not point and unit_cell(r)
    unit = Fraction(1) if derivative or cell else moment_unit(fn, r)
    if unit < MIN_RMS:
        raise DerivationError(f"{fn}: no certified Hermite coefficients at input RMS {float(r):g} < 2^-32: the core's "
                              "precision is absolute (2^-64)")
    b = Program()
    z = b.var()
    factor = b.param(*UNIT_CELL) if cell else b.rat(r)
    x = b.mul(factor, z)
    g = b.derivative(_activation(fn, b, x), x) if derivative else b.scaled(1 / unit, _activation(fn, b, x))
    products, previous, current = [g], b.rat(1), z
    for k in range(1, degree + 1):
        if k > 1:       # He_k = z He_(k-1) - (k - 1) He_(k-2)
            previous, current = current, b.sub(b.mul(z, current), b.scaled(k - 1, previous))
        products.append(b.mul(g, current))
    energy_slot = b.sq(g)
    orders = [k for k, parity in enumerate(parities(tuple(b.instructions), tuple(products))) if parity != ODD]
    wanted = [products[k] for k in orders]
    plain = Program()                       # the request without the slope's instructions, which the core would run too
    plain.instructions = list(b.instructions)
    plain.box = b.box.copy()
    # Stein's slope is r² E g′(rZ)². The same parameter occurs in both r² and rZ.
    r2 = b.sq(factor) if cell else b.rat(r * r)
    slope_slot = b.mul(r2, b.sq(b.derivative(g, x)))
    scale = Fraction(1) if cell else r
    try:
        energy, slope, found = _energies(b, energy_slot, slope_slot, wanted, orders, scale)
    except DerivationError:                 # any refusal not due to the slope's instructions recurs here
        energy, slope, found = _energies(plain, energy_slot, None, wanted, orders, scale)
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


def act_corr_bound(fn: str, input_rms, rho, degree: int = DEGREE,
                   derivative: bool = False, *, point: bool = False) -> tuple[Fraction, Fraction]:
    """A certified enclosure of E g(x) g(y) / E g(x)^2, g = fn (``derivative``: fn'), for x, y ~ N(0, input_rms^2)
    with correlation ``rho``: Mehler's formula E g(x) g(y) = sum_k c_k^2 rho^k / k! over `hermite_coefficients`, its tail
    bounded by Parseval (`mehler_tail`; R1 = E (r g'(x))^2 - sum_(k <= d) k c_k^2 / k!, from the Hermite coefficients
    of g' being c_(k+1) / r by Stein, absent where the core refuses the slope's program). Those classical facts are cited,
    not formalised: certified only given them. Exactly 1 at rho = 1, within [-1, 1]."""
    rho = Fraction(rho)
    if not -1 <= rho <= 1:
        raise ValueError(f"{fn}: rho must be in [-1, 1], got {rho}")
    unit, slope, coefficients = hermite_coefficients(fn, Fraction(abs(input_rms)), degree, derivative, point)
    if unit[0] <= 0:
        name = fn + "'" * derivative
        raise DerivationError(f"{name}: E g(x)^2 is not certified positive at input RMS {input_rms}")
    weights = [square(c) for c in coefficients]
    return correlation([(lo / math.factorial(k), hi / math.factorial(k)) for k, (lo, hi) in enumerate(weights)],
                       unit, slope, rho)
