"""`RunCoherence.at` and `depth_factors`' bounds and ratios against an independent reference: mpmath at REF_DIGITS
digits, rounded to a float through its exact binary value, or exact rational arithmetic at a constructed tie. Draws
inside `certified`'s domain (random, exact ties and their neighbours, near-unit ratios) must be decided: the correctly
rounded float (the reference's at a tie), the refusal of rho_T > 1, or the float-range error, each only where the
reference allows it anywhere in v (1 +- DELTA). Draws outside it (depths up to 2^3000, steep drifts) may also be
refused as undecided. Never another exception. The law runs on fabricated exponents (`_solution` replays a real
derivation with them), so its arithmetic is drawn widely; the exponents' extraction from the ends is
`tests/test_depth_law.py`'s."""
import dataclasses
import math
import random
import sys
from fractions import Fraction

import mpmath
import pytest

from tensor_engine import ADAM, Coherence, depth_factors, derive_for
from tensor_engine.depth_law import RunCoherence
from tensor_engine import depth_law
from tensor_engine.certified import OPERAND_BITS, SPAN_BITS
from tensor_engine.model_zoo.models import deep_transformer

REF_DIGITS, DELTA_DIGITS = 2600, 2000
DEPTH_BITS, EXPONENT = 64, 4        # the depth law's domain: depths, and exponents' |e| and denominators
OVER, REFUSED, UNDECIDED = "float range", "> 1", "undecided"
EXPONENTS = tuple(sorted({Fraction(n, d) for d in range(1, EXPONENT + 1)
                          for n in range(-EXPONENT * d, EXPONENT * d + 1)}))
DRAWS = 150


def _float(v):
    """The float the exact binary value of mpf v > 0 rounds to, or OVER."""
    if v > mpmath.mpf(2) ** 1100:
        return OVER
    if v < mpmath.mpf(2) ** -1100:
        return 0.0
    man, exp = v.man_exp
    try:
        return float(Fraction(man) * Fraction(2) ** exp)
    except OverflowError:
        return OVER


def allowed(v) -> set:
    """The outcomes of a value anywhere in v (1 +- DELTA)."""
    delta = mpmath.mpf(10) ** -DELTA_DIGITS
    return {_float(v * (1 - delta)), _float(v * (1 + delta))}


def refusals(rho_t) -> set:
    """REFUSED where rho_T may exceed 1, and None (admitted) where it may not."""
    delta = mpmath.mpf(10) ** -DELTA_DIGITS
    return {REFUSED if rho_t * s > 1 else None for s in (1 - delta, 1 + delta)}


def mp(x: Fraction):
    return mpmath.mpf(x.numerator) / x.denominator


def reference_rho(rho, drift, depth, base):
    return mp(rho) * mp(Fraction(depth, base)) ** -mp(drift)


def outcome(call):
    """The call's float(s), or the kind of ValueError it raised; any other exception propagates."""
    try:
        return call()
    except ValueError as error:
        kinds = [k for k in (OVER, REFUSED, UNDECIDED) if k in str(error)]
        if len(kinds) != 1:
            raise
        return kinds[0]


def in_domain(rho, drift, depth, base, pairs=()) -> bool:
    """Membership in `certified`'s domain; the span |g log2(L / L0)| from the exact ratio at REF_DIGITS, asserted
    not within 10^-100 of SPAN_BITS."""
    def bits(x):
        return max(abs(x.numerator).bit_length(), x.denominator.bit_length())
    with mpmath.workdps(REF_DIGITS):
        span = abs(mp(drift)) * abs(mpmath.log(mp(Fraction(depth, base)), 2))
        assert abs(span - SPAN_BITS) > mpmath.mpf(10) ** -100
    return (max(depth, base) <= 2 ** DEPTH_BITS and max(bits(rho), bits(drift)) <= OPERAND_BITS and span < SPAN_BITS
            and all(abs(e) <= EXPONENT and e.denominator <= EXPONENT for pair in pairs for e in pair))


def judged(got, allowed_values, refuse, domain, exact=None) -> bool:
    """Whether an outcome is allowed: at a constructed tie, exactly ``exact``'s half-even float; else a float in the
    band, REFUSED where rho_T may exceed 1, OVER where admitted and the band overflows, UNDECIDED outside the domain
    only."""
    if exact is not None:
        return got == float(exact)
    if isinstance(got, float):
        return None in refuse and got in allowed_values
    return (got == REFUSED and REFUSED in refuse or got == OVER and None in refuse and OVER in allowed_values
            or got == UNDECIDED and not domain)


def unit(rho, drift, depth, base) -> bool:
    """rho_T = 1 exactly, by exact rational arithmetic where the drift is an integer and the power is small (constructed
    endpoints with a fractional drift carry it as ``exact``)."""
    ratio = Fraction(depth, base)
    small = drift.denominator == 1 and abs(drift) * max(ratio.numerator.bit_length(), ratio.denominator.bit_length())
    return rho == 1 and (drift == 0 or ratio == 1) or bool(small) and small <= 2 ** 20 and rho * ratio ** -drift == 1


def check_at(rho, drift, depth, base, exact=None) -> str | None:
    """None if `RunCoherence.at` is allowed by the reference, else the discrepancy."""
    exact = 1 if exact is None and unit(rho, drift, depth, base) else exact
    with mpmath.workdps(REF_DIGITS):
        rho_t = reference_rho(rho, drift, depth, base)
        refuse, values = refusals(rho_t), allowed(rho_t)
    got = outcome(lambda: RunCoherence(rho, drift).at(depth, base))
    ok = judged(got, values, refuse, in_domain(rho, drift, depth, base), exact)
    return None if ok else f"at({rho}, {drift}, {depth}, {base}): {got!r}, allowed {values | refuse}"


@pytest.fixture(scope="module")
def derivation():
    return derive_for(deep_transformer(), ADAM)


def law(derivation, monkeypatch, pairs, base, target, coherence):
    """`depth_factors` with the exponent pairs (e_ind, e_coh) as its coefficients, keyed "w<i>"."""
    def weight(how):        # the independent end's weight in the end's exponent
        if how in (Coherence.ALIGNED, Coherence.INDEPENDENT):
            return Fraction(how == Coherence.INDEPENDENT)
        return how.fraction

    def solution(d, optimizer, gauge, how):
        return derivation, {(f"w{i}", "lr"): weight(how) * ind + (1 - weight(how)) * coh
                            for i, (ind, coh) in enumerate(pairs)}
    monkeypatch.setattr(depth_law, "_solution", solution)
    return depth_factors(derivation, ADAM, base, target, coherence)


def check_law(derivation, monkeypatch, pairs, base, target, rho, drift, exact=None) -> str | None:
    """None if every bound and ratio of the law is allowed by the reference, else the discrepancy; ``exact``: the first
    pair's (lower bound, upper bound, ratio) at a constructed tie, None where not one."""
    with mpmath.workdps(REF_DIGITS):
        r = mp(Fraction(target, base))
        rho_t = reference_rho(rho, drift, target, base)
        refuse = {None} if unit(rho, drift, target, base) else refusals(rho_t)       # rho_T = 1 is admitted

        def factor(e_ind, e_coh, depth, rho_d):
            return mpmath.mpf(depth) ** mp(e_ind) * (1 + (depth - 1) * rho_d) ** mp(e_coh - e_ind)
        want = {}
        for i, (ind, coh) in enumerate(pairs):
            low, high = sorted((r ** mp(ind), r ** mp(coh)))
            ratio = factor(ind, coh, target, rho_t) / factor(ind, coh, base, mp(rho))
            want[f"w{i}"] = allowed(low), allowed(high), allowed(ratio)
    domain = in_domain(rho, drift, target, base, pairs)
    got = outcome(lambda: law(derivation, monkeypatch, pairs, base, target, RunCoherence(rho, drift)).factors)
    case = f"law({pairs}, {base}, {target}, {rho}, {drift})"
    if not isinstance(got, dict):
        every = set().union(*(s for sets in want.values() for s in sets))
        return None if judged(got, every, refuse, domain) else f"{case}: {got!r}, allowed {every | refuse}"
    if set(got) != {(name, "lr") for name in want}:
        return f"{case}: coefficients {sorted(got)}"
    ties = {"w0": exact or (None,) * 3}
    bad = [(name, f.bounds, f.ratio) for (name, _), f in got.items()
           if not all(judged(v, s, refuse, domain, ties.get(name, (None,) * 3)[k])
                      for k, (v, s) in enumerate(zip((*f.bounds, f.ratio), want[name])))]
    return f"{case}: {bad}, allowed {want}, rho_T admitted: {None in refuse}" if bad else None


def midpoint(rng, top) -> Fraction:
    """A float midpoint in [1/2, 1) scaled by 2^top."""
    return Fraction(2 ** 53 + 2 * rng.randrange(2 ** 52) + 1, 2 ** 54) * Fraction(2) ** top


def span_drift(rng, depth, base) -> Fraction:
    """A drift of either sign within the domain's span at this ratio, drawn over many scales."""
    span = SPAN_BITS / max(abs(math.log2(Fraction(depth, base))), 2.0 ** -70)
    limit = Fraction(span * rng.choice((1e-30, 1e-6, 1e-3, 0.1, 0.5, 0.99)))
    return rng.choice((-1, 1)) * rng.choice((Fraction(0), limit, Fraction(rng.randint(1, 40), rng.randint(1, 7)),
                                             Fraction(rng.getrandbits(4000) + 1, rng.getrandbits(4000) + 1)))


def depths(rng) -> tuple[int, int]:
    """(depth, base) within 2^64: far apart, or the base and a near neighbour."""
    base = rng.randint(1, 2 ** rng.choice((1, 4, 12, 30, 64)))
    near = min(max(base + rng.randint(-3, 3), 1), 2 ** DEPTH_BITS)
    return rng.choice((rng.randint(1, 2 ** rng.choice((1, 4, 12, 30, 64))), near)), base


def rhos(rng, base) -> Fraction:
    return rng.choice((Fraction(0), Fraction(1), Fraction(1, 2 ** rng.randint(1, OPERAND_BITS - 1)),
                       1 - Fraction(1, 2 ** rng.randint(1, OPERAND_BITS - 1)), Fraction(rng.randint(1, 999), 1000),
                       Fraction(1, base)))


def law_draws(seed):
    """(pairs, base, target, rho_0, g[, exact]): random in the domain, random outside it, exact ties of a ratio and of a
    bound with their neighbours."""
    rng = random.Random(seed)
    for _ in range(DRAWS):
        target, base = depths(rng)
        pairs = [(Fraction(-1, 2), Fraction(-1))] + [tuple(rng.choice(EXPONENTS) for _ in range(2)) for _ in range(2)]
        yield pairs, base, target, rhos(rng, base), span_drift(rng, target, base)
    for _ in range(DRAWS // 3):         # outside: depths to 2^3000, steep drifts
        base, far = (rng.randint(1, 2 ** rng.choice((60, 400, 1100, 2100, 3000))) for _ in range(2))
        target = rng.choice((far, base + rng.randint(1 - base, base)))
        drift = rng.choice((Fraction(rng.randint(1, 40), rng.randint(1, 7)), Fraction(150))) * rng.choice((-1, 1))
        pairs = [(Fraction(-1, 2), Fraction(-1))] + [tuple(rng.choice(EXPONENTS) for _ in range(2)) for _ in range(2)]
        yield pairs, base, target, rhos(rng, base), drift
    for _ in range(DRAWS // 3):         # ties: (L / L0)^-1/2 (1 + (L - 1) rho_T)^-1/2 = m at L0 = 1, L = 4 j^2
        j, g = rng.randint(1, 2 ** 20), rng.choice((0, -1, -2))
        depth = 4 * j * j
        m = midpoint(rng, -2 - 2 * j.bit_length()) * rng.choice((1, 2, 4))
        rho_t = (1 / (4 * j * j * m * m) - 1) / (depth - 1)
        if 0 < rho_t <= 1:
            for move in (0, Fraction(1, 10 ** 40), -Fraction(1, 10 ** 40)):
                yield ([(Fraction(-1, 2), Fraction(-1))], 1, depth, rho_t * Fraction(depth) ** g * (1 + move),
                       Fraction(g), (None, None, m) if move == 0 else None)
        m, g = midpoint(rng, 1), rng.choice((Fraction(1, 3), -Fraction(1, 3), -Fraction(2, 3)))
        s_l = (2 / m) ** 12             # 8^(1/3) S_L^(-1/12) = m at L0 = 1, L = 8: a fractional drift, 8^-g rational
        if 1 < s_l <= 8 and (rho := (s_l - 1) / 7 * Fraction(2) ** int(3 * g)) <= 1:
            for move in (0, Fraction(1, 10 ** 40), -Fraction(1, 10 ** 40)):
                yield ([(Fraction(1, 3), Fraction(1, 4))], 1, 8, rho * (1 + move), g,
                       (None, None, m) if move == 0 else None)
        m = midpoint(rng, 0)            # 1 / (1 + rho_0) = m at L0 = 2, L = 1: S_L = 1 whatever the drift
        yield [(Fraction(0), Fraction(1))], 2, 1, 1 / m - 1, -Fraction(1, 2), (None, None, m)
        m, scale = midpoint(rng, 0), rng.randint(1, 2 ** 9)     # a bound r^-1 = m: L0, L its numerator, denominator
        for side in (0, 1, -1):
            yield ([(Fraction(-1), Fraction(-1))], m.numerator * scale + side, m.denominator * scale, Fraction(1, 2),
                   Fraction(0), (m,) * 3 if side == 0 else None)


def at_draws(seed):
    """(rho_0, g, L, L0[, exact]): random in and outside the domain, exact endpoints rho_T = 1 and midpoints with
    their neighbours, near-unit ratios under steep drifts."""
    rng = random.Random(seed)
    for _ in range(DRAWS):
        depth, base = depths(rng)
        yield rhos(rng, base) or Fraction(1, 2), span_drift(rng, depth, base), depth, base
    for _ in range(DRAWS // 3):         # outside
        base, depth = (rng.randint(1, 2 ** rng.choice((60, 1100, 3000))) for _ in range(2))
        yield rhos(rng, base) or Fraction(1, 2), rng.choice((-1, 1)) * Fraction(rng.randint(0, 3000), 7), depth, base
    for _ in range(DRAWS // 3):
        b = Fraction(rng.randint(2, 60), rng.randint(1, 30))
        p, q = rng.randint(1, 9), rng.randint(1, 9)
        b = max(b, 1 / b)
        r = b ** q
        if r.numerator <= 2 ** DEPTH_BITS:
            for move in (0, Fraction(1, 10 ** 50), -Fraction(1, 10 ** 50)):     # rho_T = b^-p r^(p/q) = 1
                yield b ** -p, Fraction(-p, q) + move, r.numerator, r.denominator, 1 if move == 0 else None
        g = Fraction(rng.randint(-5, 5))
        r = Fraction(rng.randint(1, 10 ** 6), rng.randint(1, 10 ** 6))
        m = midpoint(rng, rng.randint(-1060, -1))
        side = rng.choice((-1, 0, 1))
        rho = m * r ** g * (1 + side * Fraction(1, 10 ** 40))
        if rho <= 1:
            yield rho, g, r.numerator, r.denominator, m if side == 0 else None
        base = 2 ** rng.randint(10, DEPTH_BITS - 1)         # (1 + 1/B)^(-c B): a near-unit ratio, a steep drift
        yield Fraction(1), Fraction(rng.randint(1, 30) * base, rng.randint(1, 30)), base + 1, base


REVIEW_CASES = [      # review 6, must-fix 1: an overflowing correction; a constant rho = 1 at L = 2 L0 for large L0
    ([(Fraction(-1, 2), Fraction(-1))], 2 ** 2056, 2 ** 2072, Fraction(1), Fraction(150)),
    ([(Fraction(-1, 2), Fraction(-1))], 2 ** 1100, 2 ** 1101, Fraction(1), Fraction(0)),
    ([(Fraction(-1, 2), Fraction(-1))], 2 ** 3000, 2 ** 3001, Fraction(1), Fraction(0))]


@pytest.mark.parametrize("draw", range(len(REVIEW_CASES)))
def test_the_review_cases_are_correctly_rounded(derivation, monkeypatch, draw):
    assert check_law(derivation, monkeypatch, *REVIEW_CASES[draw]) is None


@pytest.mark.parametrize("seed", (0, 1))
def test_law_draws_are_correctly_rounded_or_refused(derivation, monkeypatch, seed):
    failures = [f for draw in law_draws(seed) if (f := check_law(derivation, monkeypatch, *draw))]
    assert not failures, f"{len(failures)} draws: {failures[:3]}"


@pytest.mark.parametrize("seed", (0, 1))
def test_rho_t_draws_are_correctly_rounded_or_refused(seed):
    failures = [f for draw in at_draws(seed) if (f := check_at(*draw))]
    assert not failures, f"{len(failures)} draws: {failures[:3]}"


def planted(monkeypatch, at=None, factors=None):
    """Replace the answers `check_at` and `check_law` read: ``at`` raises or returns in place of `RunCoherence.at`,
    ``factors`` rewrites the law's factor map."""
    if at is not None:
        monkeypatch.setattr(sys.modules[__name__], "RunCoherence", type("Planted", (RunCoherence,), {"at": at}))
    if factors is not None:
        def rewritten(*args):
            found = real(*args)
            return dataclasses.replace(found, factors=factors(found.factors))
        real = law
        monkeypatch.setattr(sys.modules[__name__], "law", rewritten)


def refuse_at(self, depth, base):
    raise ValueError("rho_T > 1 (planted)")


def refuse_law(factors):
    raise ValueError("rho_T > 1 (planted)")


def undecided_at(self, depth, base):
    raise ValueError("undecided at precision 5120 digits (planted)")


def other_float(m: Fraction) -> float:
    """The float beside the midpoint m that half-even does not choose."""
    return math.nextafter(float(m), -math.inf if float(m) > m else math.inf)


def other_ratio(factors):
    """Every ratio replaced by TRANSFER_TIE's other float; the bounds kept."""
    return {key: dataclasses.replace(f, ratio=other_float(TRANSFER_M)) for key, f in factors.items()}


def other_neighbour(factors):
    """Both bounds replaced by TIE's other neighbouring float (inside the reference band, not half-even's choice);
    the ratio kept."""
    return {key: dataclasses.replace(f, bounds=(other_float(TIE),) * 2) for key, f in factors.items()}


TIE = midpoint(random.Random(7), 0)
BOUND_TIE = ([(Fraction(-1), Fraction(-1))], TIE.numerator, TIE.denominator, Fraction(1, 2), Fraction(0), (TIE,) * 3)
TRANSFER_M = Fraction(1, 2) - Fraction(1, 2 ** 55)      # (-1/2, -1) at L0 = 1, L = 4, g = 0 is exactly m
TRANSFER_TIE = ([(Fraction(-1, 2), Fraction(-1))], 1, 4, (1 / (4 * TRANSFER_M ** 2) - 1) / 3, Fraction(0),
                (None, None, TRANSFER_M))
UNIT_LAW = ([(Fraction(-1, 2), Fraction(-1))], 2, 8, Fraction(1, 4), Fraction(-1))      # rho_T = 1/4 * 4 = 1
SPAN_CASE = (Fraction(1), Fraction(2 ** 64), 2 ** 63 + 1025, 2 ** 63)     # span 2957.5, binary64 log2 gave 5909


@pytest.mark.parametrize("plant", ("renamed keys", "a bound tie's other float", "a transfer tie's other float",
                                   "a refusal at rho_T = 1", "a refusal at a drawn rho_T = 1",
                                   "a law refused at rho_T = 1", "an undecided in the domain"))
def test_the_oracle_rejects_a_planted_wrong_answer(derivation, monkeypatch, plant):
    """Each tightened check fires: keys other than the requested (wN, "lr"); the float beside a bound tie's or a
    transfer tie's half-even one; a refusal at an exact rho_T = 1; an undecided at an in-domain span that binary64 log2
    put outside. The unplanted answers pass."""
    assert check_law(derivation, monkeypatch, *BOUND_TIE) is None and check_at(*SPAN_CASE) is None
    assert check_law(derivation, monkeypatch, *TRANSFER_TIE) is None and check_law(derivation, monkeypatch,
                                                                                    *UNIT_LAW) is None
    assert check_at(Fraction(1, 2), Fraction(1), 1, 2) is None
    assert check_at(Fraction(1, 4), Fraction(-2), 4, 2, 1) is None
    if plant == "renamed keys":
        renamed = {(name, "eps"): f for (name, _), f in law(derivation, monkeypatch, *BOUND_TIE[:3],
                                                              RunCoherence(*BOUND_TIE[3:5])).factors.items()}
        planted(monkeypatch, factors=lambda _: renamed)
    elif plant == "a bound tie's other float":
        planted(monkeypatch, factors=other_neighbour)
    elif plant == "a transfer tie's other float":
        planted(monkeypatch, factors=other_ratio)
    elif plant == "a law refused at rho_T = 1":
        planted(monkeypatch, factors=refuse_law)
    else:
        planted(monkeypatch, at=undecided_at if plant == "an undecided in the domain" else refuse_at)
    if plant == "a refusal at rho_T = 1":
        assert check_at(Fraction(1, 4), Fraction(-2), 4, 2, 1)
    elif plant == "a refusal at a drawn rho_T = 1":      # no ``exact``: `unit` finds rho_T = 1/2 * 2 = 1
        assert check_at(Fraction(1, 2), Fraction(1), 1, 2)
    elif plant == "a law refused at rho_T = 1":
        assert check_law(derivation, monkeypatch, *UNIT_LAW)
    elif plant == "an undecided in the domain":
        assert check_at(*SPAN_CASE)
    elif plant == "a transfer tie's other float":
        assert check_law(derivation, monkeypatch, *TRANSFER_TIE)
    else:
        assert check_law(derivation, monkeypatch, *BOUND_TIE)
