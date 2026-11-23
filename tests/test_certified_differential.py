"""`RunCoherence.at` and `depth_factors`' bounds and ratios against an independent reference: mpmath at REF_DIGITS
digits, rounded to a float through its exact binary value. Draws are extreme: depths up to 2^3000, both drift signs,
rho_0 near 0 and 1, rho_T straddling 1, results past the float range, subnormal, and near rounding midpoints. Every
outcome must be one the reference allows anywhere in v (1 +- DELTA): the correctly rounded float, the refusal of
rho_T > 1, the float-range error; the undecided error only where that band holds more than one. Never another
exception. The law runs on fabricated exponents (`_solution` replays a real derivation with them), so its arithmetic
is drawn widely; the exponents' extraction from the ends is `tests/test_depth_law.py`'s."""
import random
from fractions import Fraction

import mpmath
import pytest

from tensor_engine import ADAM, Coherence, RunCoherence, depth_factors, derive_for
from tensor_engine import depth_law
from tensor_engine.model_zoo.models import deep_transformer

REF_DIGITS, DELTA_DIGITS = 2600, 2000
OVER, REFUSED, UNDECIDED = "float range", "> 1", "undecided"
EXPONENTS = tuple(Fraction(n, 2) for n in range(-4, 5))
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


def check_at(rho, drift, depth, base) -> str | None:
    """None if `RunCoherence.at` is allowed by the reference, else the discrepancy."""
    with mpmath.workdps(REF_DIGITS):
        rho_t = reference_rho(rho, drift, depth, base)
        refuse = refusals(rho_t)
        values = allowed(rho_t) if None in refuse else set()
    got = outcome(lambda: RunCoherence(rho, drift).at(depth, base))
    ok = (got in values or (got == REFUSED and REFUSED in refuse)
          or (got == UNDECIDED and len(values | refuse - {None}) > 1))
    return None if ok else f"at({rho}, {drift}, {depth}, {base}): {got!r}, allowed {values | refuse - {None}}"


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


def check_law(derivation, monkeypatch, pairs, base, target, rho, drift) -> str | None:
    """None if every bound and ratio of the law is allowed by the reference, else the discrepancy."""
    with mpmath.workdps(REF_DIGITS):
        r = mp(Fraction(target, base))
        refuse = refusals(reference_rho(rho, drift, target, base))

        def factor(e_ind, e_coh, depth, rho_d):
            return mpmath.mpf(depth) ** mp(e_ind) * (1 + (depth - 1) * rho_d) ** mp(e_coh - e_ind)
        rho_t = reference_rho(rho, drift, target, base)
        want = {}
        for i, (ind, coh) in enumerate(pairs):
            low, high = sorted((r ** mp(ind), r ** mp(coh)))
            ratio = factor(ind, coh, target, rho_t) / factor(ind, coh, base, mp(rho))
            want[f"w{i}"] = allowed(low), allowed(high), allowed(ratio)
    got = outcome(lambda: law(derivation, monkeypatch, pairs, base, target, RunCoherence(rho, drift)).factors)
    every = set().union(*(s for sets in want.values() for s in sets)) | (refuse - {None})
    case = f"law({pairs}, {base}, {target}, {rho}, {drift})"
    if isinstance(got, dict):
        bad = [(name, f.bounds, f.ratio) for (name, _), f in got.items()
               if not (f.bounds[0] in want[name][0] and f.bounds[1] in want[name][1] and f.ratio in want[name][2])]
        return None if None in refuse and not bad else f"{case}: {bad or 'admitted'}, allowed {every}"
    if got == UNDECIDED and len(pairs) > 1:     # attributed: some pair alone is undecided, where its band is ambiguous
        undecided = [pair for pair in pairs if outcome(
            lambda: law(derivation, monkeypatch, [pair], base, target, RunCoherence(rho, drift)).factors) == UNDECIDED]
        if not undecided:
            return f"{case}: undecided, but every pair alone is decided"
        return next(filter(None, (check_law(derivation, monkeypatch, [pair], base, target, rho, drift)
                                  for pair in undecided)), None)
    ambiguous = any(len(s) > 1 for sets in want.values() for s in sets) or len(refuse) > 1
    ok = got == REFUSED and REFUSED in refuse or got == OVER and OVER in every or got == UNDECIDED and ambiguous
    return None if ok else f"{case}: {got!r}, allowed {every}"


def midpoint(rng, top) -> Fraction:
    """A float midpoint in [1/2, 1) scaled by 2^top."""
    return Fraction(2 ** 53 + 2 * rng.randrange(2 ** 52) + 1, 2 ** 54) * Fraction(2) ** top


def law_draws(seed):
    """(pairs, base, target, rho_0, g): random extremes, then midpoint neighbourhoods of a bound and of a ratio."""
    rng = random.Random(seed)
    for _ in range(DRAWS):
        base, far = (rng.randint(1, 2 ** rng.choice((1, 4, 12, 60, 400, 1100, 2100, 3000))) for _ in range(2))
        target = rng.choice((far, base + rng.randint(1 - base, base)))        # half within a factor 2 of the base
        rho = rng.choice((Fraction(0), Fraction(1), Fraction(1, 2 ** rng.randint(1, 3000)),
                          1 - Fraction(1, 2 ** rng.randint(1, 200)), Fraction(rng.randint(1, 999), 1000),
                          Fraction(1, base)))
        drift = rng.choice((Fraction(0), Fraction(rng.randint(1, 40), rng.randint(1, 7)), Fraction(150),
                            Fraction(1, 10 ** 30))) * rng.choice((-1, 1))
        pairs = [(Fraction(-1, 2), Fraction(-1))] + [tuple(rng.choice(EXPONENTS) for _ in range(2)) for _ in range(2)]
        yield pairs, base, target, rho, drift
    for _ in range(DRAWS // 3):
        m, scale = midpoint(rng, 0), 10 ** 30
        side = rng.choice((-1, 0, 1))
        yield ([(Fraction(-1), Fraction(-1))], m.numerator * scale + side, m.denominator * scale, Fraction(1, 2),
               Fraction(0))
        k = Fraction(2 * rng.randrange(2 ** 52) + 1, 2 ** 53)       # 1 + k: a midpoint in [1, 2)
        yield [(Fraction(0), Fraction(1))], 1, 2, k * (1 + side * Fraction(1, 10 ** 40)), Fraction(0)


def at_draws(seed):
    """(rho_0, g, L, L0): random extremes, exact endpoints rho_T = 1 and their 1e-50 neighbours, midpoints."""
    rng = random.Random(seed)
    for _ in range(DRAWS):
        base, depth = (rng.randint(1, 2 ** rng.choice((1, 4, 60, 1100, 3000))) for _ in range(2))
        rho = rng.choice((Fraction(1), Fraction(1, 2 ** rng.randint(1, 3000)),
                          1 - Fraction(1, 2 ** rng.randint(1, 200)), Fraction(rng.randint(1, 999), 1000)))
        yield rho, rng.choice((-1, 1)) * Fraction(rng.randint(0, 3000), rng.randint(1, 9)), depth, base
    for _ in range(DRAWS // 3):
        b = Fraction(rng.randint(2, 60), rng.randint(1, 30))
        p, q = rng.randint(1, 9), rng.randint(1, 9)
        b = max(b, 1 / b)
        r = b ** q
        for move in (0, Fraction(1, 10 ** 50), -Fraction(1, 10 ** 50)):
            yield b ** -p, Fraction(-p, q) + move, r.numerator, r.denominator       # rho_T = b^-p r^(p/q) = 1
        g = Fraction(rng.randint(-5, 5))
        r = Fraction(rng.randint(1, 10 ** 6), rng.randint(1, 10 ** 6))
        m = midpoint(rng, rng.randint(-1060, -1))
        rho = m * r ** g * (1 + rng.choice((-1, 0, 1)) * Fraction(1, 10 ** 40))
        if rho <= 1:
            yield rho, g, r.numerator, r.denominator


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
