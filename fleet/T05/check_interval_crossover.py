"""F200-T05 check: a floored divisor's crossover location through a chain whose upstream constants are intervals.

Model (REPORT.md): divisor i of a chain reads the moment mu_i(r) = K_i r^b_i T_(i-1)(r) against eps_i, with
T_i = mu_i / (mu_i + eps_i) the mean square its normalised output keeps (T_0 = 1); K_i in [K_i^lo, K_i^hi].
The engine's piecewise reading takes T^ = min(1, mu / eps). Run: python fleet/T05/check_interval_crossover.py
"""
import math
from fractions import Fraction

import numpy as np

from tensor_engine.solve import _inside, _meets      # the shipped location and upstream clip the rule replaces

RNG = np.random.default_rng(20261225)
ORDERS = np.array([-2, -1, -0.5, 0, 0.5, 1, 2])
LOG2 = math.log(2)


def lines(k, b, e):
    """(A_j, B_j) of the suffix lines: log mu^_n(rho) = min_j A_j + B_j rho."""
    n = len(k)
    return (np.array([k[j:].sum() - e[j:n - 1].sum() for j in range(n)]), np.array([b[j:].sum() for j in range(n)]))


def recursion(k, b, e, rho):
    """log mu^_n(rho) by the chain's own recursion (the piecewise reading)."""
    out = k[0] + b[0] * rho
    for i in range(1, len(k)):
        out = k[i] + b[i] * rho + min(0.0, out - e[i - 1])
    return out


def executed(k, b, e, rho, width=64):
    """log mu_n(rho) executed: numpy RMS norms with their eps on a vector of the stated mean square."""
    x = RNG.standard_normal(width)
    unit = x / math.sqrt(np.mean(x ** 2))
    y = unit
    for i in range(len(k)):
        z = math.exp(0.5 * (k[i] + b[i] * rho)) * y
        moment = np.mean(z ** 2)
        y = z / math.sqrt(moment + math.exp(e[i]))
    return math.log(moment)


def region(k, b, e):
    """(onset, end, active suffix at the end) of {log mu^_n > e_n}: an interval, the lines being a concave min.
    None: empty."""
    A, B = lines(k, b, e)
    own = e[-1]
    if np.any((B == 0) & (A <= own)):
        return None
    low = max(((own - a) / s for a, s in zip(A, B) if s > 0), default=-math.inf)
    ends = [((own - a) / s, j) for j, (a, s) in enumerate(zip(A, B)) if s < 0]
    high, active = min(ends, default=(math.inf, None))
    return (low, high, active) if low < high else None


def draw(n):
    b = RNG.choice(ORDERS, n)
    lo = RNG.normal(0, 3, n)
    return lo, lo + RNG.exponential(1.0, n) * (RNG.random(n) < 0.8), b, RNG.normal(-4, 3, n)


def check_chain(trials=4000):
    counts = dict(decided=0, bracket=0, undetermined_existence=0, midpoint_wrong=0, own_line_wrong=0,
                  no_widening_wrong=0, verdict_on=0, verdict_off=0, verdict_bracket=0)
    for _ in range(trials):
        n = int(RNG.integers(1, 5))
        lo, hi, b, e = draw(n)
        rho = RNG.normal(0, 6)
        k = lo + RNG.random(n) * (hi - lo)
        # 1. the suffix identity
        A, B = lines(k, b, e)
        assert math.isclose(recursion(k, b, e, rho), (A + B * rho).min(), rel_tol=1e-9, abs_tol=1e-9)
        # 2. enclosure: the region grows with every K, so the corners bracket both of its ends
        inner, outer, true = region(lo, b, e), region(hi, b, e), region(k, b, e)
        if inner is not None:
            assert true is not None and outer is not None
        if true is not None:
            assert outer is not None
            assert outer[0] <= true[0] + 1e-9 and true[1] <= outer[1] + 1e-9
            if inner is not None:
                assert true[0] <= inner[0] + 1e-9 and inner[1] <= true[1] + 1e-9
        counts["undetermined_existence"] += inner is None and outer is not None
        # 3. the width law of a branch end and when the upstream intervals do not enter
        if inner is not None and math.isfinite(inner[1]) and inner[2] == outer[2]:
            j = inner[2]
            width = (hi - lo)[j:].sum() / abs(b[j:].sum())
            assert math.isclose(outer[1] - inner[1], width, rel_tol=1e-9, abs_tol=1e-9)
            upstream_enters = j < n - 1 and (hi - lo)[j:n - 1].sum() > 0
            counts["bracket" if upstream_enters else "decided"] += 1
            if not upstream_enters:      # the location reads the own constant alone
                assert math.isclose(outer[1] - inner[1], (hi - lo)[n - 1] / abs(b[j:].sum()), abs_tol=1e-9)
        # 4. a build's verdict against the executed chain (exact T, not the piecewise reading)
        A_lo, B_lo = lines(lo, b, e)
        A_hi, _ = lines(hi, b, e)
        low_reading, high_reading = (A_lo + B_lo * rho).min(), (A_hi + B_lo * rho).min()
        truth = executed(k, b, e, rho) > e[-1]
        if low_reading - (n - 1) * LOG2 > e[-1]:
            counts["verdict_on"] += 1
            assert truth
        elif high_reading < e[-1]:
            counts["verdict_off"] += 1
            assert not truth
        else:
            counts["verdict_bracket"] += 1
        # negative controls: each must give a wrong verdict somewhere
        mid = (A_lo + A_hi) / 2 + B_lo * rho
        counts["midpoint_wrong"] += ((mid.min() - (n - 1) * LOG2 > e[-1]) and not truth) or (mid.min() < e[-1] and truth)
        own = lo[-1] + b[-1] * rho      # the own line alone at its lower end: the upstream kinks ignored
        counts["own_line_wrong"] += own - (n - 1) * LOG2 > e[-1] and not truth
        counts["no_widening_wrong"] += low_reading > e[-1] and not truth
    assert counts["decided"] and counts["bracket"] and counts["undetermined_existence"]
    assert counts["verdict_on"] and counts["verdict_off"] and counts["verdict_bracket"]
    for control in ("midpoint_wrong", "own_line_wrong", "no_widening_wrong"):
        assert counts[control] > 0, f"negative control {control} did not fail"
    return counts


def check_shipped_clip(trials=4000):
    """The shipped two-divisor reading (`_meets`, then `_inside` over the upstream region) against the derived
    region at point constants: sound where it places an end, and how often it stops short or gives none."""
    counts = dict(located=0, exact=0, short=0, none_but_derived=0, unsound=0)
    for _ in range(trials):
        k, _, b, e = draw(2)
        if 0 in b:
            continue
        ends = []
        for i in range(2):      # eps-free reading: the branch holds below for a falling moment, above for a growing
            holds = "below" if b[i] < 0 else "above"
            ends.append((_meets(math.exp(e[i] - k[i]), Fraction(float(b[i])), holds == "above"), holds))
        (first, first_holds), (own, holds) = ends
        upstream = (0.0, first) if first_holds == "below" else (first, math.inf)
        shipped = _inside(own, upstream, holds)
        true = region(k, b, e)
        if true is None:
            continue
        # the region the shipped reading is asked about: the downstream's, inside the upstream's eps-free region
        derived = math.exp(true[1]) if holds == "below" else math.exp(true[0])
        if shipped is None:
            counts["none_but_derived"] += 1
            continue
        counts["located"] += 1
        if math.isclose(shipped, derived, rel_tol=1e-6):
            counts["exact"] += 1
        elif (shipped < derived) == (holds == "below"):
            counts["short"] += 1        # conservative: inside the true region
        else:
            counts["unsound"] += 1
    return counts


def check_stack(trials=4000):
    """Which layer of a stack crosses first: the least moment's, read with the shared factor cancelled."""
    counts = dict(collected_decides=0, naive_decides=0, midpoint_wrong=0, monotone=0, upper_end_wrong=0)
    for _ in range(trials):
        layers = int(RNG.integers(2, 9))
        order = -float(RNG.choice([0.5, 1, 2]))
        shared = np.sort(RNG.normal(0, 3, 2))                   # log c in [lo, hi]: one constant for every layer
        h_lo = RNG.normal(0, 1, layers)
        h_hi = h_lo + RNG.exponential(0.3, layers)
        e = RNG.normal(-4, 3)
        c = RNG.uniform(*shared)
        h = RNG.uniform(h_lo, h_hi)
        end = (c + h - e) / abs(order)                          # log r where layer l's moment c h_l r^order meets eps
        end_lo, end_hi = (shared[0] + h_lo - e) / abs(order), (shared[1] + h_hi - e) / abs(order)
        first = int(end.argmin())
        assert end_lo.min() - 1e-12 <= end.min() <= end_hi.min() + 1e-12      # the stack's end: [min lo, min hi]
        candidates = np.flatnonzero(h_lo <= h_hi.min())
        assert first in candidates
        if len(candidates) == 1:
            counts["collected_decides"] += 1
        naive = np.flatnonzero(end_lo <= end_hi.min())
        assert first in naive and set(candidates) <= set(naive)
        counts["naive_decides"] += len(naive) == 1
        counts["midpoint_wrong"] += int((h_lo + h_hi).argmin()) != first
        counts["upper_end_wrong"] += int(h_hi.argmin()) != first
        # a stream that only adds nonnegative writes: the earliest layer has the least moment at every ratio
        writes = RNG.exponential(1.0, layers - 1) * RNG.random(layers - 1)
        stream = np.log(np.concatenate([[1.0], 1.0 + np.cumsum(writes)]))
        assert int(((c + stream - e) / abs(order)).argmin()) == 0
        counts["monotone"] += 1
    assert counts["collected_decides"] > counts["naive_decides"] > 0
    assert counts["midpoint_wrong"] > 0 and counts["upper_end_wrong"] > 0, "negative control did not fail"
    return counts


if __name__ == "__main__":
    for name, check in (("chain", check_chain), ("shipped clip", check_shipped_clip), ("stack", check_stack)):
        print(name, {key: int(value) for key, value in check().items()})
    print("OK")
