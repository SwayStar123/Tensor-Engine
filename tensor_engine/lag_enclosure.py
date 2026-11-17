"""Certified enclosures of polynomial spectral lag counts and their possible meetings."""
from __future__ import annotations

import functools
import math
from decimal import Decimal
from fractions import Fraction

from .intervals import DOWN, INF, ONE, UP, ZERO, I, exp, ln_bounds


def float_bound(value: Decimal, upper: bool) -> float:
    out = float(value)
    if math.isinf(out):
        return math.nextafter(out, 0.0) if value.is_finite() and (out < 0) == upper else out
    exact = Decimal.from_float(out)
    if exact < value and upper or exact > value and not upper:
        return math.nextafter(out, math.inf if upper else -math.inf)
    return out


def divide(a: I, b: I) -> I:
    if b.lo <= 0 <= b.hi:
        raise ValueError("interval denominator contains zero")
    return a * I(DOWN.divide(ONE, b.hi), UP.divide(ONE, b.lo))


def square(a: I) -> I:
    return I(DOWN.multiply(a.distance(), a.distance()), UP.multiply(a.magnitude(), a.magnitude()))


def sqrt(a: I) -> I:
    lo, hi = DOWN.sqrt(a.lo), UP.sqrt(a.hi)
    lower = lo if Fraction(lo) ** 2 == Fraction(a.lo) else max(ZERO, DOWN.next_minus(lo))
    upper = hi if Fraction(hi) ** 2 == Fraction(a.hi) else UP.next_plus(hi)
    return I(lower, upper)


@functools.lru_cache(maxsize=32)
def _spectral_data(coefficients):
    a, b, c = map(I.of, coefficients)
    critical = sqrt(I.of(9) * square(b) - I.of(20) * a * c)
    roots = [divide(-I.of(3) * b + sign * critical, I.of(10) * c) for sign in (I.of(-1), I.of(1))]
    vertex = divide(-b, I.of(2) * c)
    return a, b, c, roots, vertex


def spectral_energy(q: I, coefficients, steps: int) -> tuple[I, I]:
    """A(q) = p(sqrt(q))^2/q and its derivative, by composition without expanding p."""
    a, b, c, roots, vertex = _spectral_data(coefficients)

    def factor(z):
        return a + z * (b + c * z)

    energy, derivative, z = I.of(1), I.of(0), q
    for step in range(steps):
        candidates = [factor(I(z.lo, z.lo)), factor(I(z.hi, z.hi))]
        if z.lo <= vertex.hi and vertex.lo <= z.hi:
            candidates.append(a - divide(square(b), I.of(4) * c))
        f = I(min(v.lo for v in candidates), max(v.hi for v in candidates))
        dz = energy + q * derivative
        df = (b + I.of(2) * c * z) * dz
        derivative = derivative * square(f) + I.of(2) * energy * f * df
        energy = energy * square(f)
        values = [I(t, t) * square(factor(I(t, t))) for t in z]
        for root in roots:
            if z.lo <= root.hi and root.lo <= z.hi:
                values.append(root * square(factor(root)))
        z = I(max(ZERO, min(v.lo for v in values)), max(v.hi for v in values))
        if q.lo == 0 and q.hi > 0:
            # Markov's polynomial inequality bounds A' on [0, q.hi] without expanding its degree-(5^K - 1) form.
            bound = UP.divide(UP.multiply(Decimal(2 * (5 ** (step + 1) - 1) ** 2), energy.hi), q.hi)
            derivative = I(max(derivative.lo, bound.copy_negate()), min(derivative.hi, bound))
    return energy, derivative


def power(a: I, exponent: Fraction) -> I:
    """A nonnegative interval to a rational power, including zero endpoints."""
    if exponent == 0 or a == I.of(1):
        return I.of(1)
    if exponent < 0:
        return divide(I.of(1), power(a, -exponent))
    if exponent.denominator == 1:
        out, remaining = I.of(1), exponent.numerator
        while remaining:
            if remaining % 2:
                out = out * a
            a = square(a)
            remaining //= 2
        return out
    if exponent.denominator & (exponent.denominator - 1) == 0:
        degree = exponent.denominator
        while degree > 1:
            a = sqrt(a)
            degree //= 2
        return power(a, Fraction(exponent.numerator))
    lo = ZERO if a.lo == 0 else exp(ln_bounds(a.lo) * I.of(exponent)).lo
    hi = ZERO if a.hi == 0 else exp(ln_bounds(a.hi) * I.of(exponent)).hi
    return I(lo, hi)


@functools.lru_cache(maxsize=32)
def _filter_data(filt, count):
    taps = tuple(map(Fraction, filt.taps))
    tails = tuple((Fraction(c), Fraction(r)) for c, r in filt.tails)

    def h(k):
        return (taps[k] if k < len(taps) else 0) + (sum(c * r ** k for c, r in tails) if k else 0)

    head = tuple(h(k) for k in range(count))
    start = len(taps)
    norm = sum(h(k) ** 2 for k in range(start)) + sum(
        c * d * (r * s) ** start / (1 - r * s) for c, r in tails for d, s in tails)
    weights = tuple(x * x / norm for x in head)
    return weights, 1 - sum(weights)


def polynomial_lag_bounds(filt, energy, q: I, accuracy: Decimal) -> tuple[I, I]:
    """Enclose both extrema over every partial history; q is reciprocal directions per lag."""
    if filt.taps[0] == 0:
        raise ValueError("lag counts need a nonzero first step")
    if not filt.tails and len(filt.taps) == 1:
        return I.of(1), I.of(1)
    denominator, _ = energy(q)
    whole, derivative = energy(I(ZERO, q.hi))
    if derivative == I.of(0):
        return I.of(1), I.of(1)
    maximum, lipschitz = whole.hi, derivative.magnitude()
    if denominator.lo <= 0:
        return I(ZERO, INF), I(ONE, INF)
    count = max(16, len(filt.taps))
    while True:
        weights, residual = _filter_data(filt, count)
        error = I.of(residual) * (I.of(2) * whole + I.of(q.hi) * I.of(lipschitz))
        error = divide(error, denominator).hi
        if error <= accuracy:
            break
        count *= 2
    stationary = I.of(0)
    for weight in weights:
        value, _ = energy(q * I.of(weight))
        stationary = stationary + I.of(weight) * value
    stationary = divide(stationary + I(ZERO, UP.multiply(I.of(residual).hi, maximum)), denominator)
    # A Lipschitz spectral energy controls both renormalising the head and deleting the tail by its exact mass.
    tail = I(max(ZERO, DOWN.subtract(stationary.lo, error)), UP.add(stationary.hi, error))
    monotone_filter = (len(filt.taps) == 1 and len(filt.tails) == 1
                       and 0 <= Fraction(filt.tails[0][1]) < 1
                       and 0 <= Fraction(filt.tails[0][0]) * Fraction(filt.tails[0][1]) <= Fraction(filt.taps[0]))
    if derivative.hi <= 0 and monotone_filter:
        return I.of(1), stationary
    lows, highs = [ONE, stationary.lo], [ONE, stationary.hi]
    norm = Fraction(0)
    for end, weight in enumerate(weights, 1):
        norm += weight
        if end == 1:
            continue
        numerator = I.of(0)
        for w in weights[:end]:
            value, _ = energy(q * I.of(w / norm))
            numerator = numerator + I.of(w / norm) * value
        partial = divide(numerator, denominator)
        lows.append(partial.lo)
        highs.append(partial.hi)
        if end >= 16 and end & (end - 1) == 0:
            remainder = 1 - norm
            head_slope = I.of(0)
            for w in weights[:end]:
                z = q * I(I.of(w).lo, I.of(w / norm).hi)
                value, slope = energy(z)
                head_slope = head_slope + I.of(w) * (value + z * slope)
            small = I(ZERO, UP.multiply(q.hi, I.of(remainder / norm).hi))
            small_value, small_slope = energy(small)
            bound = UP.add(small_value.hi, UP.multiply(small.hi, small_slope.magnitude()))
            missing = UP.multiply(I.of(remainder).hi, bound)
            head_slope = divide(head_slope + I(missing.copy_negate(), missing), I(I.of(norm).lo, ONE))
            tail_value, _ = energy(I(ZERO, UP.multiply(q.hi, I.of(remainder).hi)))
            direction = head_slope - tail_value
            radius = divide(I.of(remainder) * I.of(direction.magnitude()), denominator).hi
            # The divided difference of w A(qw) fixes the entire remaining history on one side of its limit.
            if (direction.hi <= 0 and DOWN.subtract(stationary.lo, radius) >= min(highs)
                    or direction.lo >= 0 and UP.add(stationary.hi, radius) <= max(lows)):
                return I(min(lows), min(highs)), I(max(lows), max(highs))
    lows.append(tail.lo)
    highs.append(tail.hi)
    return I(min(lows), min(highs)), I(max(lows), max(highs))


def meeting_boxes(enclose, exponent: Fraction, base: int, other_exponent: Fraction, other_base: int,
                  lower: Decimal = ZERO) -> tuple[I, ...]:
    """Cover every possible change of order on reciprocal ratios [lower, 1]."""
    pending, boxes = [I(lower, ONE)], []
    slope = other_exponent - exponent
    while pending:
        x = pending.pop()
        q = power(x, exponent) * I.of(Fraction(1, base)) if exponent >= 0 else divide(
            I.of(Fraction(1, base)), power(x, -exponent))
        accuracy = max(Decimal("1e-40"), UP.multiply(UP.subtract(x.hi, x.lo), Decimal("0.01")))
        lift = enclose(q, accuracy)
        if lift.lo == lift.hi:
            if slope != 0 and lift.lo != 0:
                root = power(I.of(Fraction(other_base) / (Fraction(lift.lo) * base)), 1 / slope)
                if root.hi >= x.lo and root.lo <= x.hi and root.lo < 1 and root.hi > lower:
                    boxes.append(I(max(x.lo, root.lo), min(x.hi, root.hi)))
            continue
        a = lift * I.of(base) * power(x, max(Fraction(0), slope))
        b = I.of(other_base) * power(x, max(Fraction(0), -slope))
        gap = a - b
        if gap.lo > 0 or gap.hi < 0 or gap == I.of(0):
            continue
        # Undecided boxes are retained, never discarded: even multiple roots inside one box remain covered.
        if x.lo > 0 and UP.subtract(x.hi, x.lo) <= DOWN.multiply(x.lo, Decimal("1e-16")):
            boxes.append(x)
            continue
        mid = DOWN.divide(DOWN.add(x.lo, x.hi), Decimal(2))
        if mid == x.lo or mid == x.hi:
            raise ArithmeticError("working precision cannot separate the meeting enclosure")
        pending.extend((I(mid, x.hi), I(x.lo, mid)))
    merged = []
    for box in sorted(boxes):
        if merged and merged[-1].hi == box.lo:
            merged[-1] = I(merged[-1].lo, box.hi)
        else:
            merged.append(box)
    return tuple(merged)
