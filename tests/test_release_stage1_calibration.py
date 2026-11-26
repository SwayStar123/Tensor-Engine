from collections import Counter
from fractions import Fraction
from itertools import product
import math

from mpmath import iv
import numpy as np
import pytest

from experiments.release import coord
from tensor_engine import crossover
from tests.release_coord import (
    EACH_MODEL,
    FAMILIES,
    MIXES,
    MIX_CROSSOVER,
    NOISE,
    REGISTERED_LEVEL,
    _boundary,
    _cov,
    _drops,
    _family,
    _fit_on,
    _gram_mix,
    _in_cones,
    _mix_coordinates,
    _mix_reaches,
    _paths,
    _ratios,
    _slope_holds,
)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_coord_mixed_lack_of_fit_holds_its_level_at_random_points_of_its_null_family",
    "test_coord_mixed_lack_of_fit_holds_its_level_whatever_the_seeds_common_scale",
    "test_coord_decay_exclusion_holds_its_level_and_rejects_the_undecayed_tie",
    "test_coord_mixed_low_side_fails_an_update_vanishing_with_width",
    "test_coord_mixed_low_side_holds_its_level_on_the_null_cones_edge",
})


def _mixed_fit(arch, rms, paths=2, lead=0):
    """The low-side fit of ``rms`` (per seed, the RMS at ``arch``'s widths) on a mix of ``paths`` paths
    (`_mix_reaches`), against its null family (`coord.low_side`), at the exponent ``lead`` (−DECAY: the decay
    exclusion's fit)."""
    return _fit_on(arch, rms, _mix_reaches(paths), lead)


def _mixed_rates(arch, rms, seeds, draws, rng, level=None, correlated=False):
    """The rate at which ``rms`` (of the width ratio), measured at ``arch``'s registered widths with multiplicative
    Gaussian noise (`_cov`), fails the law of a tie of power 2 and gap 1/2 (`coord.fit_passes`: its t-test or lack of
    fit) at ``level`` (default: the first look's fail level of one fit)."""
    mean = np.array([rms(r) for r in _ratios(arch)])
    cov = _cov(arch, correlated)
    level = coord.test_level(1, 0) if level is None else level
    failed = 0
    for _ in range(draws):
        fit = _mixed_fit(arch, mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=seeds)), 2)
        failed += not coord.fit_passes(fit, level, level)
    return failed / draws


OUTSIDE = {    # outside it: a larger beta, or paths cancelling in part
    "wide tie": (_paths([1, 1]), 10.0),                   # -0.23
    "cancelling tie": ([[1, -0.8], [-0.8, 1]], 3.0),        # correlation -0.8 (-0.3 and -0.5 stay within the bound)
}


def _in_null(arch, mix):
    """Whether a row of true RMS² the Gram ``mix`` at ``arch``'s widths lies in the null set of a mix of its paths
    (`_in_cones`)."""
    gram, beta = mix
    mean_square = np.array([_gram_mix(gram, beta)(r) ** 2 for r in _ratios(arch)])
    generators, mu, mapping = _mix_coordinates(arch, mean_square, len(gram))
    return _in_cones(generators, mu, mapping)


@EACH_MODEL
@pytest.mark.parametrize("mix", MIXES)
def test_coord_mixed_null_set_contains_its_stated_family(arch, mix):
    """`crossover.PATH_MIX`'s family lies in `coord.mix_atoms`' cone: every mix's mean is in the null set, so the test
    holds its level on it at every seed count and covariance (`coord.lack_of_fit`)."""
    assert _in_null(arch, MIXES[mix])


@EACH_MODEL
@pytest.mark.parametrize("mix", OUTSIDE)
def test_coord_mixed_null_set_excludes_mixes_outside_its_stated_family(arch, mix):
    """The family's boundary is real: a tie past its beta bound (10 > 4) or with paths cancelling in part lies outside
    the null set, so enough seeds fail it."""
    assert not _in_null(arch, OUTSIDE[mix])


@EACH_MODEL
@pytest.mark.parametrize("end", [0, 1], ids=["low edge", "high edge"])
@pytest.mark.parametrize("correlated", [False, True], ids=["independent", "correlated"])
def test_coord_mixed_low_side_holds_its_level_on_the_null_cones_edge(arch, end, correlated):
    """At level 0.05 and 10 seeds, a row on an edge of its null cone fails the lack of fit (or the t-test) at most at
    the level (four binomial standard errors; p37 (27)), at independent and strongly correlated widths. The level
    binds near the edge: at least half of it is an empirical detector check (one side of the t across the edge), not a
    consequence of the upper bound."""
    draws, level = 4000, 0.05
    rate = _mixed_rates(arch, _boundary(arch, _mix_reaches(2), end), 10, draws, np.random.default_rng(5), level,
                        correlated)
    se = math.sqrt(level * (1 - level) / draws)
    assert level / 2 - 4 * se <= rate <= level + 4 * se


def _null_point(arch, rng, paths):
    """A random mean of RMS² in a mix's null family (`coord.mix_atoms` of ``paths`` paths) at ``arch``'s widths: each
    atom's weight 0 with probability 1/2, else exponential, at each factor's beta uniform over its bound (one atom at
    least)."""
    u, family = coord._family(_family(arch, _mix_reaches(paths)))
    weights = rng.exponential(size=len(family)) * (rng.random(len(family)) < 0.5)
    weights[rng.integers(len(weights))] += rng.exponential()
    return sum(g * np.prod([np.ones_like(u), *((1 + rng.uniform(0, bound) * u) ** a for a, bound in atom)], axis=0)
               for g, atom in zip(weights, family))


@EACH_MODEL
@pytest.mark.parametrize("paths", [2, 5], ids=["tie", "cycle"])
def test_coord_mixed_lack_of_fit_holds_its_level_at_random_points_of_its_null_family(arch, paths):
    """p37 Theorem 9 through the shipped path (`coord.low_side`, `coord.lack_of_fit`): rows whose mean is a random point
    of the null family (random beta and Gram weights, singletons and mixtures, `_null_point`), 10 seeds of strongly
    correlated multiplicative noise, fail the lack of fit at most at the level within
    four binomial standard errors, at 0.05, 0.01 and about the registered per-test level, 4000 draws each (certified
    rejections and undetermined certificates, both failing the gate: `coord.lack_of_fit_fails`).
    The detector fires: the tie times n^-DECAY at 16 seeds fails the same
    family's lack of fit at 0.05 in at least 90 % of 500 draws."""
    rng = np.random.default_rng(21)
    ratios, cov = _ratios(arch), _cov(arch, True)

    def fitted(mean, seeds):
        return _mixed_fit(arch, np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=seeds))),
                          paths)

    draws, levels = 4000, (0.05, 0.01, REGISTERED_LEVEL)
    rejected = _lack_of_fit_failures([fitted(_null_point(arch, rng, paths), 10) for _ in range(draws)], levels)
    for level, hits in rejected.items():
        assert hits / draws <= level + 4 * math.sqrt(level * (1 - level) / draws), (level, hits)
    tie = _gram_mix(*MIXES["tie"])
    decayed = np.array([tie(r) ** 2 * r ** (-2 * coord.DECAY) for r in ratios])
    fired = sum(coord.lack_of_fit(fitted(decayed, 16), 0.05)["D2_rejects"] for _ in range(500))
    assert fired / 500 >= 0.9


def _lack_of_fit_failures(fits, levels):
    """Per level, how many of ``fits`` the shipped gate fails on its lack of fit (`coord.fit_passes`: a certified
    rejection or an undetermined certificate, `coord.lack_of_fit_fails`)."""
    failed = dict.fromkeys(levels, 0)
    for fit in fits:
        for level in levels:
            coord.fit_passes(fit, level, level)
            failed[level] += coord.lack_of_fit_fails(fit)
    return failed


def test_coord_mixed_lack_of_fit_is_undetermined_where_its_support_search_runs_out(monkeypatch):
    """A tie times n^-0.3 at Llama's widths (10 seeds) is rejected on a certified bound; with no support splits
    (SUPPORT_SPLITS 0) the certificate from the numerical direction is undecided, so the row is undetermined and fails,
    never passed as a non-rejection; an in-family row stays a decided non-rejection (the numerical T± within the
    threshold) and passes."""
    rng = np.random.default_rng(23)
    tie = _gram_mix(*MIXES["tie"])
    ratios = np.asarray(_ratios("llama"))
    law = np.array([tie(r) ** 2 for r in ratios])
    noise = 1 + NOISE * rng.standard_normal((10, len(ratios)))
    decayed = _fit_on("llama", np.sqrt(law * ratios ** (-2 * 0.3) * noise), FAMILIES["tie"])
    held = _fit_on("llama", np.sqrt(law * noise), FAMILIES["tie"])
    assert coord.lack_of_fit(decayed, 0.05)["D2_reading"] == "certified lower bound"
    _starve_certificates(monkeypatch, decayed)
    assert coord.fit_passes(decayed, 0.05, 0.05) is False
    assert decayed["D2_undetermined"] is True and decayed["D2_rejects"] is False
    assert decayed["D2_reading"].startswith("undetermined")
    assert coord.fit_passes(held, 0.05, 0.05) is True and held["D2_undetermined"] is False


def _starve_certificates(monkeypatch, fit):
    """No support splits for the certificates (SUPPORT_SPLITS 0), the screen's outer wedge kept at the shipped budget
    (`coord.outer_section` of ``fit``'s design; at 0 splits it widens and the screen passes more)."""
    shipped = coord.outer_section(fit)
    monkeypatch.setattr(coord, "outer_section", lambda found: shipped)
    monkeypatch.setattr(coord, "SUPPORT_SPLITS", 0)


def test_null_calibration_counts_an_exhausted_certificate_as_a_failure(monkeypatch):
    """A level calibration counts what the gate fails (`_lack_of_fit_failures`): with no support splits, null rows of a
    tie past the outer wedge's threshold (`coord.outer_section`) leave their certificate undecided, which certifies no
    rejection but fails the gate (`coord.fit_passes`); the count equals the gate's failures, more than its certified
    rejections."""
    rng = np.random.default_rng(21)
    cov = _cov("llama", True)
    fits = [_mixed_fit("llama", np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=10))))
            for mean in (_null_point("llama", rng, 2) for _ in range(400))]
    _starve_certificates(monkeypatch, fits[0])
    (counted,) = _lack_of_fit_failures(fits, (0.05,)).values()
    assert all(fit["t"] >= fit["threshold"] for fit in fits)
    assert counted == sum(not fit["passed"] for fit in fits) > sum(fit["D2_rejects"] for fit in fits)


@EACH_MODEL
def test_coord_mixed_lack_of_fit_holds_its_level_whatever_the_seeds_common_scale(arch):
    """p37 Lemma 7's counterexample shape: a row on an edge of its null cone (`_boundary`), seeds y = X m* + ε
    (X ~ N(1, 0.01²) common to the widths, ε 0.1 % independent), 100 seeds, which inflated #148's plug-in null under a
    pilot normaliser. The normaliser is fixed by design (`coord.low_side`: the law's leading power), and K is a cone,
    so D² is unchanged by a common scale c of the seeds (c drawn N(1, 0.01² / 9) below 1), and the rejection rate is
    at most the level within four binomial standard errors (4000 draws, 0.05)."""
    edge = _boundary(arch, _mix_reaches(2), 1)
    ratios = _ratios(arch)
    mean = np.array([edge(r) ** 2 for r in ratios])
    draws, level, rejected = 4000, 0.05, 0
    rng = np.random.default_rng(29)
    for k in range(draws):
        ys = mean * (1 + 0.01 * rng.standard_normal((100, 1))) * (1 + 1e-3 * rng.standard_normal((100, len(mean))))
        found = coord.lack_of_fit(_mixed_fit(arch, np.sqrt(ys)), level)
        rejected += coord.lack_of_fit_fails(found)
        if k < 20:
            c = 1 - abs(0.01 / 3 * rng.standard_normal())
            other = coord.lack_of_fit(_mixed_fit(arch, np.sqrt(c * ys)), level)
            assert other["D2"] == pytest.approx(found["D2"], rel=1e-8, abs=1e-12)
    assert rejected / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)


@EACH_MODEL
def test_coord_decay_exclusion_holds_its_level_and_rejects_the_undecayed_tie(arch):
    """`coord.decay_exclusion` is the shipped lack-of-fit test on the law lowered by DECAY: rows whose mean is a random
    point of the decayed family d⊙K (`_null_point` times d), 10 seeds of correlated noise, are rejected at most at
    0.05 within four binomial standard errors (1000 draws); the undecayed tie (in K, outside d⊙K) is rejected at 16
    seeds in at least 90 % of 200 draws."""
    rng = np.random.default_rng(6)
    ratios, cov = np.asarray(_ratios(arch)), _cov(arch, True)
    d = ratios ** (-2 * float(coord.DECAY))

    def excluded(mean, seeds, level):
        rms = np.sqrt(mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), cov, size=seeds)))
        return coord.decay_exclusion({"decayed": _mixed_fit(arch, rms, lead=-coord.DECAY)}, level)["D2_rejects"]

    draws, level = 1000, 0.05
    rate = sum(excluded(d * _null_point(arch, rng, 2), 10, level) for _ in range(draws)) / draws
    assert rate <= level + 4 * math.sqrt(level * (1 - level) / draws)
    tie = _gram_mix(*MIXES["tie"])
    law = np.array([tie(r) ** 2 for r in ratios])
    assert sum(excluded(law, 16, level) for _ in range(200)) / 200 >= 0.9


@pytest.mark.parametrize("rms, seeds", [(lambda r: r ** -0.3, 20), (lambda r: r ** -0.5, 3), (lambda r: r ** -0.5, 10),
                                        (lambda r: 0.4 / r, 3), (lambda r: 0.4 / r, 10)],
                         ids=["n^-0.3-20", "n^-0.5-3", "n^-0.5-10", "fast-3", "fast-10"])
@EACH_MODEL
def test_coord_mixed_low_side_fails_an_update_vanishing_with_width(arch, rms, seeds):
    """A change vanishing with width fails the mixed row's law at each model's registered widths (fourth order at
    Llama's six, third at DeepSeek's five): RMS ~ n^-0.3 (RMS^2 ~ n^-0.6, which the law cannot carry: the lack of fit)
    at 20 seeds (at the first look's level, 16 suffice at five widths, not at six); RMS ~
    n^-0.5 and RMS^2 ~ n^-2 are the law's own terms with a = 0, so the t-test fails them at 1 - level at 3 and 10
    seeds: within four binomial standard errors of it, or above."""
    draws = 2000
    level = coord.test_level(1, 0)
    rate = _mixed_rates(arch, rms, seeds, draws, np.random.default_rng(3))
    assert rate >= 1 - level - 4 * math.sqrt(level * (1 - level) / draws)


def _excluded(rms, mix=None):
    """`coord.decay_exclusion` at the first look's pass level of RMS^2 = a + b n^-1 at Llama's widths, per seed
    ``rms``, read exactly (``mix`` None) or as a tie's mix (`TIE_MIX`, to fourth order); (its record, the fits)."""
    drops = [0.5] if mix is None else [float(x) for x in _drops("llama")]
    fit, decayed = (coord.low_side(e, 2, drops, _ratios("llama"), rms, mix) for e in (0, -coord.DECAY))
    return coord.decay_exclusion({**fit, "decayed": decayed}, coord.pass_level(0)), fit, decayed


TIE_MIX = coord.mix_atoms(_mix_reaches(2))


@pytest.mark.parametrize("mix", [None, TIE_MIX], ids=["exact law", "tie"])
def test_decay_exclusion_rejects_an_undecayed_law_and_not_one_inside_the_decayed_family(mix):
    """At 10 seeds (0.5 % noise, a fixed seed): the law 0.05 + 0.15 / r is rejected far past the threshold (its
    distance to d⊙K is large; a mix's on a certified bound), and the same law times n^-DECAY (in d⊙K) is not. The
    decayed fit is the law's at exponent power·(e − DECAY), exactly, and its coordinates are the law's of y / d
    (M' = diag(1/(v·d))[e_W, Q])."""
    rng = np.random.default_rng(4)
    ratios = np.asarray(_ratios("llama"))
    law = np.sqrt(0.05 + 0.15 / ratios)
    noise = 1 + NOISE * rng.standard_normal((10, len(ratios)))
    rejected, fit, decayed = _excluded(law * noise, mix)
    assert rejected["D2_rejects"] and rejected["D2"] > 5 * rejected["D2_threshold"]
    assert rejected["D2_reading"] == ("Hotelling's T², exact" if mix is None else "certified lower bound")
    assert decayed["exponents"][0] == "-3/5" and (mix is None or decayed["mix"]["lead"] == "-3/5")
    d = ratios ** (-2 * float(coord.DECAY))
    z = np.asarray(fit["samples"]) / d @ np.asarray(fit["map"])
    assert np.asarray(decayed["centre"]) == pytest.approx(z.mean(axis=0), rel=1e-9)
    held, _, _ = _excluded(law * ratios ** -float(coord.DECAY) * noise, mix)
    assert not held["D2_rejects"] and not held["D2_undetermined"]


@pytest.mark.parametrize("side", coord.SIDES)
@pytest.mark.parametrize("direction, power", [(None, None), (crossover.LOWERS, 2), (crossover.RAISES, -2),
                                              (crossover.RAISES, 2)])
def test_the_decay_bound_holds_its_level_at_the_registered_decay_and_rejects_the_undecayed_row(direction, power, side):
    """`coord.decay_contrast` on each side, on a pure power law RMS ~ n^(e + shift) at Llama's widths (0.5 % noise, 8
    seeds, the first look's pass level), for a row no crossover reaches (RMS itself: vanishing on the open side,
    growing on the closed), a lowered row (RMS^2), a raised one (RMS^-2) and a raised mix (RMS^2, the contrast negated,
    `coord.contrast_constant`; K the power law itself): moved at the registered rate to the side's null boundary it
    rejects at its level within
    four binomial standard errors; twice as far it rejects no more; unmoved it rejects every time."""
    rng = np.random.default_rng(5)
    ratios = np.asarray(_ratios("llama"))
    e, level, draws = Fraction(1, 2), coord.pass_level(0), 4000
    away = float(coord.DECAY) * (1 if direction == crossover.RAISES else -1) * (1 if side == "open" else -1)

    end = None if direction is None else coord.family_end_ratio(power, e, (), None, ratios.tolist(),
                                                                 coord.closed_starts_least(direction, power))

    def rate(shift, draws):
        rms = ratios ** (float(e) + shift) * (1 + NOISE * rng.standard_normal((draws, 8, len(ratios))))
        return np.mean([coord.decay_bound_rejects(
            coord.decay_contrast(direction, power, e, ratios.tolist(), seeds, side, end), level) for seeds in rms])

    assert abs(rate(away, draws) - level) <= 4 * math.sqrt(level * (1 - level) / draws)
    assert rate(2 * away, 400) <= level + 4 * math.sqrt(level * (1 - level) / 400)
    assert rate(0.0, 400) == 1.0


def _unmixed_reach(ratio, direction, leading, dropped):
    """An unmixed reach of crossover ``ratio``: its law term β r^-rate, rate = 2 (leading − dropped), 0 ≤ β ≤
    ratio^rate (`coord.family_end_ratio`)."""
    return crossover.Reach(crossover.Crossover("x", "delta", "width", "claim", "identity", leading, dropped, (), ratio,
                                               2, None, (), True), direction, Fraction(1))


@pytest.mark.parametrize("direction, power", [(None, None), (crossover.LOWERS, 2), (crossover.RAISES, -2)])
def test_the_contrast_constant_meets_the_null_lemmas_hypotheses(direction, power):
    """`coord.contrast_constant` against `claims.DECAY_CONTRAST_NULL` in exact arithmetic (60-digit intervals) at
    Llama's widths, e = 1/2, one unmixed reach (leading 1 > dropped 1/2, ratio 4: K's end ratios lie between r^(qe)
    times 9/40, at beta = 4, and r^(qe), at 0). The lemma's hypotheses, not the code's choice: a side whose deviation
    lowers y's end ratio needs ρ ≥ every law's end ratio of K, else ρ ≤ every one. The open side's deviation is RMS
    times n^-DECAY where the crossovers lower the row, n^+DECAY where they raise it, y = RMS^q; the closed side's the
    other. Then a law at K's box corner on the side the null needs, moved by exactly κ the closed way, has E x ≤ 0."""
    ratios = [2.0 ** k for k in range(6)]
    e = Fraction(1, 2)
    q = Fraction(1) if direction is None else Fraction(power)
    lead = None if direction is None else Fraction(32) ** (q * e)     # q e = ±1: exact
    reach = () if direction is None else (_unmixed_reach(4.0, direction, 1, Fraction(1, 2)),)
    open_lowers = direction is None or (q > 0) == (direction == crossover.LOWERS)
    if direction is not None:
        assert coord.closed_starts_least(direction, power) == open_lowers
    end = None if direction is None else coord.family_end_ratio(power, e, reach, None, ratios, open_lowers)
    if direction is not None and open_lowers:
        assert end <= lead * Fraction(9, 40)        # K's least end ratio, at β = 4
    elif direction is not None:
        assert end >= lead                           # K's greatest, at β = 0
    precision, iv.dps = iv.dps, 60
    log_r = iv.log(32)
    for side in coord.SIDES:
        got, c, lowers = coord.contrast_constant(direction, power, e, ratios, side, end)
        shift = (-coord.DECAY if direction is None else coord.decay_shift(direction)) * (1 if side == "open" else -1)
        assert got == q and lowers == (q * shift < 0)      # y's end ratio times r^(q shift)
        assert lowers == (open_lowers == (side == "open"))
        rho = (iv.exp(coord._interval(q * e) * log_r) if side == "open" or direction is None
               else coord._interval(end))
        kappa = iv.exp(coord._interval(q * shift) * log_r)
        bound = rho * kappa
        if lowers:
            assert Fraction(c) >= coord._fraction(bound._mpi_[1]), side
        else:
            assert Fraction(c) <= coord._fraction(bound._mpi_[0]), side
        if side == "closed" and direction is not None:
            # a law at K's corner (f_1, f_W) = a (1 + β, r^(qe) (1 + β / 32)), a = 1, moved by κ at the last width
            f1, fw = (Fraction(1), lead) if lowers else (Fraction(5), lead * Fraction(9, 8))
            moved = fw * coord._fraction(kappa._mpi_[1 if lowers else 0])      # outward: the larger κ if lowering
            assert (moved / Fraction(c) - f1) * (1 if lowers else -1) <= 0
    iv.dps = precision


def test_a_lowered_row_at_its_familys_corner_moved_up_by_the_decay_passes_only_at_the_closed_bounds_level():
    """The closed side's null starts from K's least end ratio, not the derived law's. A row its crossovers lower,
    RMS^2 = (1 + 16 / r) r^0.6: the law of K at its box corner (one reach of ratio 16, rate 1; end ratio 0.088 of the
    derived law's 1), moved up by n^0.3 (lognormal 30 % noise, 8 seeds at Llama's widths), the closed bound's null
    boundary, its low side not read. Its slope (≈ −0.05) holds its one-sided check, powered, with the open bound
    rejecting in more than half the draws (0.76); `coord.judge` passes it at most at the first look's pass level within
    four binomial standard errors (0.0085). With the derived law's end ratio as the closed side's ρ the same rows
    pass in more than half the draws (0.73): the family's corner is what bounds the wrong pass."""
    rng = np.random.default_rng(13)
    ratios = np.asarray(_ratios("llama"))
    reach = (_unmixed_reach(16.0, crossover.LOWERS, 1, Fraction(1, 2)),)
    corner = coord.family_end_ratio(2, Fraction(0), reach, None, ratios.tolist(), True)
    level, draws, held, passed, derived = coord.pass_level(0), 2000, 0, 0, 0
    for _ in range(draws):
        rms = np.sqrt((1 + 16 / ratios) * ratios ** (2 * float(coord.DECAY))) * np.exp(
            0.3 * rng.standard_normal((8, len(ratios))))
        slopes = np.polyfit(np.log(ratios), np.log(rms).T, 1)[0]

        def judged(end):
            (row,) = coord.judge([{
                "quantity": "delta", "tensor": "x", "direction": crossover.LOWERS, "predicted": 0.0,
                "measured": float(slopes.mean()), "low_side": [],
                "decay_bounds": {side: coord.decay_contrast(crossover.LOWERS, 2, Fraction(0), ratios.tolist(), rms,
                                                            side, end) for side in coord.SIDES},
                "slope": {"se": float(slopes.std(ddof=1) / math.sqrt(len(slopes))), "seeds": len(slopes)}}], 0, 0)
            return row

        row = judged(corner)
        held += _slope_holds(row) and row["slope_powered"] and row["decay_bounds"]["open"]["rejects"]
        passed += row["passed"]
        derived += judged(1)["passed"]
    assert held / draws > 0.5
    assert passed / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)
    assert derived / draws > 0.5


SEQUENTIAL_LOOKS = coord.look_schedule(8, 32)    # 8, 12, 16, 23, 32 seeds: the synthetic sequential controls' looks


def _sequential(mean_square, mix, rng):
    """One run of the sequential rule on a low-side row RMS^2 = ``mean_square`` at Llama's widths (0.5 % noise, the
    seeds nested across SEQUENTIAL_LOOKS, each look's levels for one fit beside its slope check): "FAIL" at the first
    certified lack-of-fit rejection, "PASS" at the first look whose fit passes (`coord.fit_passes`) with both its decay
    bounds rejecting (`coord.decay_bound_rejects`) and its decay excluded (`coord.decay_exclusion`), else "continue"
    (underpowered at the cap). The row's one-sided slope check is not read: it is open on the side these laws
    fall. K: the tie's mix, or the exact law's one term of crossover ratio MIX_CROSSOVER."""
    ratios = _ratios("llama")
    drops = [0.5] if mix is None else [float(x) for x in _drops("llama")]
    reach = () if mix else (_unmixed_reach(MIX_CROSSOVER, crossover.LOWERS, 1, Fraction(1, 2)),)
    end = coord.family_end_ratio(2, Fraction(0), reach, mix, ratios, True)
    scale = np.sqrt(mean_square(np.asarray(ratios)))
    rms = scale * (1 + NOISE * rng.standard_normal((SEQUENTIAL_LOOKS[-1], len(ratios))))
    for look, n in enumerate(SEQUENTIAL_LOOKS):
        fit, decayed = (coord.low_side(e, 2, drops, ratios, rms[:n], mix) for e in (0, -coord.DECAY))
        if "unidentifiable" in fit or "unidentifiable" in decayed:      # seed-limited: no decision at this look
            continue
        passed = coord.fit_passes(fit, coord.test_level(2, look), coord.pass_level(look))
        if fit["D2_rejects"]:
            return "FAIL"
        if (passed and all(coord.decay_bound_rejects(coord.decay_contrast(crossover.LOWERS, 2, Fraction(0), ratios,
                                                                          rms[:n], side, end), coord.pass_level(look))
                               for side in coord.SIDES)
                and coord.decay_exclusion({**fit, "decayed": decayed}, coord.pass_level(look))["D2_rejects"]):
            return "PASS"
    return "continue"


@pytest.mark.slow
@pytest.mark.parametrize("mix", [None, TIE_MIX], ids=["exact law", "tie"])
def test_the_looks_pass_a_law_that_holds_and_none_vanishing_at_least_like_the_decay(mix):
    """The sequential rule's controls on synthetic rows through the shipped tests (`_sequential`), rates within four
    binomial standard errors. Positive (100 runs): the law 0.05 + 0.15 / r is failed by a certified lack-of-fit
    rejection at most at the looks' summed fail levels, and every other run passes by the cap. Negative (50 runs
    each): a lowering law times n^-δ, δ ≥ DECAY, lies in the decay bound's null H_slow whatever its constants
    (`claims.DECAY_CONTRAST_NULL`), so it passes at most at the looks' summed pass levels: laws in K at a large and a
    small crossover weight (0.05 + 0.15 / r, 1 + 0.1 / r) and laws outside K's box (1 + 64 / r and its root), at δ =
    DECAY, between DECAY and the law's gap ½ (0.4, 0.45: nearly inside K, where the fitted a is positive and the
    decay exclusion alone passed them), 0.6, 0.9 and 1.05."""
    draws = 100
    rng = np.random.default_rng(11)
    fail = sum(coord.test_level(2, look) for look in range(len(SEQUENTIAL_LOOKS)))
    passing = sum(coord.pass_level(look) for look in range(len(SEQUENTIAL_LOOKS)))

    def allowed(level):
        return level + 4 * math.sqrt(level * (1 - level) / draws)

    held = Counter(_sequential(lambda r: 0.05 + 0.15 / r, mix, rng) for _ in range(draws))
    assert held["FAIL"] / draws <= allowed(fail) and held["continue"] == 0, held
    draws = 50
    laws = (lambda r: 0.05 + 0.15 / r, lambda r: 1 + 0.1 / r, lambda r: 1 + 64 / r, lambda r: np.sqrt(1 + 64 / r))
    for law, decay in product(laws, (float(coord.DECAY), 0.4, 0.45, 0.6, 0.9, 1.05)):
        found = Counter(_sequential(lambda r: law(r) * r ** (-2 * decay), mix, rng) for _ in range(draws))
        assert found["PASS"] / draws <= allowed(passing), (law(1.0), decay, found)
