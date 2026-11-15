from fractions import Fraction
import itertools
import json
import math

from mpmath import mp
import numpy as np
import pytest
from scipy import stats
from scipy.optimize import brentq

from experiments.release import coord, seed_options, seeds
from tensor_engine.bounds import UPPER, Bound
from tensor_engine.validate import Check, n_tests

RATIOS = (1.0, 1.1, 1.2, 1.3)    # close widths, small noise: the per-seed a is near normal, `seeds.power`'s premise
LAW_A, LAW_B = 1.0, 2.0
NOISE = 0.06


def _rms(rng, count, noise=NOISE):
    """Per-seed RMS at each ratio of RMS^2 = a + b / r with multiplicative seed noise."""
    mean = np.sqrt(LAW_A + LAW_B / np.asarray(RATIOS))
    return (mean * np.exp(noise * rng.standard_normal((count, len(RATIOS))))).tolist()


WIDTHS = [round(100 * r) for r in RATIOS]


def _row(quantity, seeds):
    """A gate row of the RMS ``seeds`` (per seed, at each of WIDTHS) with the gate's own low-side fit."""
    return {"arm": "engine", "quantity": "forward", "tensor": quantity, "undetermined": None, "reported": False,
            "direction": None, "measured": 0.0, "predicted": 0.0, "slope": {"se": 0.0, "seeds": len(seeds)},
            "rms": {str(w): [s[i] for s in seeds] for i, w in enumerate(WIDTHS)},
            "low_side": [coord.low_side(0.0, 2, [0.5], RATIOS, seeds)]}


def _rows(rng, count, quantities=("x", "y"), noise=NOISE):
    """A judged gate run at ``count`` seeds: one row per quantity."""
    return coord.judge([_row(q, _rms(rng, count, noise)) for q in quantities], 0)


QUIET = NOISE / 30    # a pilot that resolves the close ratios' decay: its confidence bound is finite


def _count(rows, confidence=None):
    """(the count or None, the effects or reasons) of `seeds.seed_count` on a pilot's ``rows`` at the level
    `coord.test_level` gives its slope checks and fits (no conformance); by default its estimates plugged in."""
    found, effects = seeds.seed_count(rows, coord.test_level(coord.n_row_tests(rows)), confidence=confidence)
    return None if found is None else found["n"], effects


def _bound(p, trials):
    return 4 * math.sqrt(p * (1 - p) / trials)


@pytest.mark.parametrize("effect, n, level", [(1.2, 5, 0.05), (0.9, 8, 0.0125), (2.0, 3, 0.025)])
def test_power_matches_monte_carlo_of_the_t_test(effect, n, level):
    rng = np.random.default_rng(0)
    trials = 40000
    a = effect + rng.standard_normal((trials, n))
    t = a.mean(axis=1) / (a.std(axis=1, ddof=1) / math.sqrt(n))
    empirical = float((t >= stats.t.isf(level, n - 1)).mean())
    p = seeds.power(effect, 1.0, n, level)
    assert 0.1 < p < 0.9
    assert abs(empirical - p) <= _bound(p, trials)


def _t_count(a, spread, level):
    """The smallest count >= 2 at which the t-test alone reaches POWER."""
    return next(n for n in range(2, 10000) if seeds.power(a, spread, n, level) >= coord.POWER)


def test_seed_count_predicts_the_gates_pass_rate():
    """At noise NOISE / 3 the t-test alone needs 5 to 10 seeds: the gate's pass rate there and one seed short is
    `seeds.power`'s at the true a and spread, within four binomial standard errors."""
    rng = np.random.default_rng(1)
    noise = NOISE / 3
    pilot = _rows(rng, 2000, noise=noise)
    n, effects = _count(pilot)
    true = coord.low_side(0.0, 2, [0.5], RATIOS, _rms(rng, 20000, noise))
    level = coord.test_level(coord.n_row_tests(pilot))
    spread = true["se"] * math.sqrt(true["df"] + 1)
    t_count = _t_count(true["a"], spread, level)
    assert 5 <= t_count <= 10 and n >= t_count
    for count in (t_count, t_count - 1):
        runs = 1500
        passes = [fit["t"] >= fit["threshold"] for _ in range(runs) for row in _rows(rng, count, noise=noise)
                  for fit in row["low_side"]]
        p = seeds.power(true["a"], spread, count, level)
        assert abs(np.mean(passes) - p) <= _bound(p, len(passes))


DECAY_RATIOS = (1.0, 2.0, 4.0, 8.0)    # wide ratios, so the decay shows; drop 1/2: RMS^2 = a + b / r, p = 2
CORRELATION = 0.5 * np.eye(len(DECAY_RATIOS)) + 0.5    # widths sharing a seed's data stream


def _decay_runs(rng, n, decay, noise=0.05):
    """``n`` seeds of RMS on RMS^2 = a + b / r times r^-decay, multiplicative Gaussian noise on RMS^2 correlated
    across widths (CORRELATION)."""
    law = (LAW_A + LAW_B / np.asarray(DECAY_RATIOS)) * np.asarray(DECAY_RATIOS) ** (-2 * decay)
    noise = rng.multivariate_normal(np.zeros(len(law)), noise ** 2 * CORRELATION, size=n)
    return np.sqrt(law * (1 + noise))


@pytest.mark.parametrize("count", [3, 4, 6])
def test_decay_power_matches_the_noncentral_hotelling_law_and_the_gates_rate(count):
    """At an exact law (null set {0}) `seeds.decay_power` is Hotelling's noncentral law, (n − p) T² / (p (n − 1)) ~
    F(p, n − p, n μᵀΣ_z⁻¹μ) (`seeds.decayed`), past `seeds.critical` (at least the shipped critical value, within
    2·10⁻⁶ of the float threshold), and the gate's own rate (`coord.low_side` on RMS drawn around the decayed curve at the record's correlated
    covariance) within four binomial standard errors; the fit's curve and covariance set to the truth's. p = 2: 3 seeds
    are the fewest the test runs at, with little power; 4 and 6 sit mid-curve."""
    rng = np.random.default_rng(4)
    law = LAW_A + LAW_B / np.asarray(DECAY_RATIOS)
    fit = coord.low_side(0.0, 2, [0.5], DECAY_RATIOS, _decay_runs(rng, 20, 0.0))
    fit |= {"curve": law.tolist(), "sigma": (0.05 ** 2 * CORRELATION * np.outer(law, law)).tolist()}     # v = r^0
    level = 0.01
    p = seeds.decay_power(seeds.decayed(fit), count, level)
    assert (0.1 < p < 0.95) if count > 3 else (level < p < 0.1)
    _, mu, cov, _ = seeds.decayed(fit)
    df = (fit["p"], count - fit["p"])
    threshold = coord.lack_of_fit_threshold(level, fit["p"], count) * df[1] / (fit["p"] * (count - 1))
    critical = seeds.critical(level, fit["p"], count)
    seeds.check_critical(level, fit["p"], count)        # at least the shipped critical value
    assert threshold < critical < threshold * (1 + 2e-6)
    assert p == pytest.approx(float(stats.ncf.sf(critical, *df, count * mu @ np.linalg.solve(cov, mu))), rel=1e-12)
    trials = 4000
    fails = sum(coord.lack_of_fit_fails(coord.lack_of_fit(
        coord.low_side(0.0, 2, [0.5], DECAY_RATIOS, _decay_runs(rng, count, coord.DECAY)), level)) for _ in range(trials))
    assert abs(fails / trials - p) <= _bound(p, trials)


def test_seed_count_is_minimal_in_both_powers_and_uses_the_gates_level():
    """The plug-in count is the smallest at which every effect's t-test (`seeds.power` at a / spread) and decay test
    (`seeds.hotelling_power` at the λ̂ of the pilot's decayed lack-of-fit coordinates Mᵀ(d ⊙ y)) reach POWER."""
    rng = np.random.default_rng(2)
    rows = _rows(rng, 30)
    rows[1] = _row("y", _rms(rng, 30, 0.08))
    coord.judge(rows, 0)
    level = coord.test_level(coord.n_row_tests(rows))
    found, effects = seeds.seed_count(rows, level, confidence=None)
    n = found["n"]

    def both(row, count):
        f = row["low_side"][0]
        x = np.asarray(f["samples"]) * seeds.decay_factor(f) @ np.asarray(f["map"])
        lam = x.mean(axis=0) @ np.linalg.solve(np.cov(x, rowvar=False), x.mean(axis=0))
        return [seeds.power(f["a"], f["se"] * math.sqrt(f["df"] + 1), count, level),
                seeds.hotelling_power(lam, f["p"], count, level)]

    assert n > 2 and min(min(both(row, n)) for row in rows) >= coord.POWER > min(min(both(row, n - 1)) for row in rows)
    assert [x for e in effects for x in (e["power"], e["decay_power"])] == pytest.approx(
        [x for row in rows for x in both(row, n)], rel=1e-9)
    assert [e["power_below"] for e in effects] == pytest.approx([min(both(row, n - 1)) for row in rows], rel=1e-9)


def test_refuses_a_pilot_whose_decayed_coordinates_do_not_vary():
    """Seeds alike on the decayed lack-of-fit coordinates (here: every seed at the mean) cannot bound the decay: no
    count, naming the row."""
    rows = _rows(np.random.default_rng(5), 30)
    fit = rows[0]["low_side"][0]
    fit["samples"] = [np.mean(fit["samples"], axis=0).tolist()] * 30
    n, reasons = _count(rows)
    assert n is None and reasons == ["engine forward x: the decayed row's lack-of-fit coordinates do not vary over the "
                                     "seeds: no pilot size resolves it"]


def _mix(bound):
    """A tie's null family in `coord.mix_atoms`' format (rate 1: u = 1 / r; atoms (1 + beta u)^(1/2) and 1 + beta u,
    beta ≤ ``bound``, beside the constant)."""
    return {"rate": "1", "atoms": [[], [["1/2", bound]], [["1", bound]]]}


def _with_bound(fit, bound):
    """``fit`` with its family's beta bound set to ``bound`` (`_mix`)."""
    return {**fit, "mix": {**_mix(bound), "lead": fit["mix"]["lead"]}}


def _boundary(fit):
    """The bound at which `_mix`'s cone starts to hold ``fit``'s decayed mean (`seeds.in_null`; the cone grows with
    the bound), by bisection between 0, outside, and 1024, inside."""
    low, high = 0.0, 1024.0
    assert not seeds.in_null(seeds.decayed(_with_bound(fit, low))) and seeds.in_null(seeds.decayed(_with_bound(fit, high)))
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (low, mid) if seeds.in_null(seeds.decayed(_with_bound(fit, mid))) else (mid, high)
    return high


def _mixed_row(quantity, rms, bound):
    """A gate row of ``rms`` (per seed, at DECAY_RATIOS) with a mixed low-side fit (RMS^2 = a + b1 / r + b2 / r^2,
    p = 1) on `_mix` (``bound``)."""
    return {**_row(quantity, rms), "low_side": [coord.low_side(0, 2, [0.5, 1.0], DECAY_RATIOS, rms, _mix(bound))]}


def test_a_row_whose_null_set_holds_the_decay_sets_no_decay_power():
    """A mixed row whose decayed seeds' mean lies in its null set K (inside `seeds.candidates`' inner wedge; the
    family bound twice `_boundary`'s at the pilot's curve) cannot be shown free of a slow decay: it sets no decay
    power (``decay_unpowered``, its reason the inner normals' bounds), while its t-test still sets the count with the other row's tests. A quarter of the
    bound leaves the mean outside K: a decay power at the count, and a decayed distance below the exact law's on the
    same seeds (K holds the amplitude axis, the exact law's null line). 0.5 % noise: the seeds' mean sits on its curve's
    side of K's boundary."""
    rng = np.random.default_rng(3)
    rms = _decay_runs(rng, 30, 0.0, 0.005)
    rows = coord.judge([_mixed_row("x", rms, 1.0), _row("y", _rms(rng, 30, QUIET))], 0)
    boundary = _boundary(rows[0]["low_side"][0])
    rows[0] = _mixed_row("x", rms, 2 * boundary)
    coord.judge(rows, 0)
    n, effects = _count(rows)
    flagged, other = effects
    assert flagged["decay_unpowered"] is True and flagged["decay_distance"] is None and flagged["decay_power"] is None
    assert "(inner normals' gaps " in flagged["decay_unpowered_reason"]
    assert other["decay_unpowered"] is False and other["decay_power"] >= coord.POWER
    assert other["decay_unpowered_reason"] is None
    level = coord.test_level(coord.n_row_tests(rows))

    def met(k):
        return min(seeds.power(flagged["a"], flagged["spread"], k, level),
                   seeds.power(other["a"], other["spread"], k, level),
                   seeds.hotelling_power(other["decay_distance"], 2, k, level)) >= coord.POWER

    assert met(n) and not met(n - 1)
    rows[0] = _mixed_row("x", rms, boundary / 4)
    coord.judge(rows, 0)
    outside, (mixed, _) = _count(rows)
    _, (exact,) = _count(coord.judge([{**rows[0], "low_side": [coord.low_side(0, 2, [0.5, 1.0], DECAY_RATIOS, rms)]}],
                                     0))
    assert mixed["decay_unpowered"] is False and mixed["decay_power"] >= coord.POWER and outside >= n
    assert 0 < mixed["decay_distance"] < exact["decay_distance"]


GEOMETRIC = tuple(2.0 ** k for k in range(6))    # six widths: a tie's fourth order leaves one lack-of-fit df
FOURTH = [0.5, 1.0, 1.5, 2.0]    # RMS^2 = a + b1 / r + ... + b4 / r^4


def _fourth_pilot(t, noise=2e-12, seeds=7):
    """A pilot row on RMS^2 = 1 + t / r (relative noise ``noise``) with `_mix` (bound 4)'s fourth-order law at
    GEOMETRIC."""
    law = 1 + t / np.asarray(GEOMETRIC)
    rms = np.sqrt(law * (1 + noise * np.random.default_rng(1).standard_normal((seeds, len(law)))))
    row = {"arm": "engine", "quantity": "forward", "tensor": "x", "undetermined": None, "reported": False,
           "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None,
           "rms": {str(round(100 * r)): rms[:, i].tolist() for i, r in enumerate(GEOMETRIC)},
           "low_side": [coord.low_side(0, 2, FOURTH, GEOMETRIC, rms, _mix(4.0))]}
    return coord.judge([row], 0)


def _fourth_boundary():
    """The t at which `_fourth_pilot`'s decayed mean enters K (`seeds.in_null`), by bisection from outside."""
    low, high = 14.0, 14.16
    inside = [seeds.in_null(seeds.decayed(_fourth_pilot(t)[0]["low_side"][0])) for t in (low, high)]
    assert inside == [False, True]
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (low, mid) if seeds.in_null(seeds.decayed(_fourth_pilot(mid)[0]["low_side"][0])) else (mid, high)
    return low


@pytest.mark.parametrize("outside", [1e-7, 1e-1])
def test_the_count_powers_the_shipped_certified_lack_of_fit_test(outside):
    """The review's counterexample: a mixed row at 2e-12 noise whose decayed mean lies ``outside`` (in t) of K. Just
    outside, the numerical two-cone distance rejects at once, but the shipped gate (`coord.lack_of_fit`) rejects only on
    a certificate, which cannot resolve that gap: the count claims no decay power there (refused or
    ``decay_unpowered``). Farther out it claims one, and the shipped gate with the count's recorded functionals rejects
    at least at POWER at the count (30 draws, four binomial standard errors)."""
    t = _fourth_boundary() - outside
    pilot = _fourth_pilot(t)
    level = coord.test_level(coord.n_row_tests(pilot))
    found, effects = seeds.seed_count(pilot, level, confidence=None)
    claimed = found is not None and effects[0]["decay_power"] is not None
    assert claimed == (outside > 1e-3), (found, effects)
    if claimed:
        law = (1 + t / np.asarray(GEOMETRIC)) * np.asarray(GEOMETRIC) ** (-2 * coord.DECAY)
        rate = _shipped_rate(effects[0], law, pilot[0]["low_side"][0], found["n"], level, 30, 2e-12,
                             np.random.default_rng(2))
        assert rate >= coord.POWER - _bound(coord.POWER, 30), (found, rate)


def test_refuses_a_nonpositive_effect_naming_the_row():
    rng = np.random.default_rng(3)
    rows = _rows(rng, 30)
    rows[1]["low_side"][0]["a"] = -0.5
    n, reasons = _count(rows)
    assert n is None
    assert len(reasons) == 1 and "engine forward y" in reasons[0] and "a = -0.5" in reasons[0]


def test_refuses_a_nonfinite_effect_naming_the_row():
    rows = _rows(np.random.default_rng(3), 30)
    rows[0]["low_side"][0]["a"] = math.inf
    n, reasons = _count(rows)
    assert n is None
    assert len(reasons) == 1 and "engine forward x" in reasons[0] and "a = inf" in reasons[0]


def test_smallest_is_the_first_n_of_a_monotone_step_and_none_past_its_cap():
    for step in (2, 3, 17, 64, 1000):
        assert seeds.smallest(lambda n: n >= step, 2) == step
    assert seeds.smallest(lambda n: n >= 17, 20) == 20
    assert seeds.smallest(lambda n: n >= 17, 2, cap=16) is None
    assert seeds.smallest(lambda n: n >= 17, 2, cap=17) == 17


def _monotone_power(n):
    return 1 - math.exp(-n / 10)    # reaches 0.95 first at n = 30


def test_estimate_bands_a_monotone_crossing_and_passes_its_neighbourhood():
    """Exactly monotone: the count is the crossing, the band the crossings of POWER ∓ 2 se, the neighbourhood consistent."""
    reps = 2000
    se = math.sqrt(coord.POWER * (1 - coord.POWER) / reps)
    found = seeds.estimate(_monotone_power, coord.POWER, reps, 2)
    crossing = [math.ceil(-10 * math.log(1 - p)) for p in (coord.POWER, coord.POWER - 2 * se, coord.POWER + 2 * se)]
    assert [found["n"], *found["band"]] == crossing and found["monotone"] is True and found["se"] == se
    assert found["band"][0] < found["n"] < found["band"][1]
    assert seeds.estimate(_monotone_power, coord.POWER, reps, 2, cap=29) is None
    assert seeds.estimate(_monotone_power, coord.POWER, reps, 2, cap=31)["band"][1] is None    # beyond the cap
    with pytest.raises(ValueError, match="too few"):
        seeds.estimate(_monotone_power, coord.POWER, 50, 2)


def test_estimate_reports_a_planted_non_monotone_neighbourhood():
    """A dip below POWER at n + 1, which the bisection never evaluates: the count stays 30, flagged non-monotone."""
    found = seeds.estimate(lambda n: 0.5 if n == 31 else _monotone_power(n), coord.POWER, 2000, 2)
    assert found["n"] == 30 and found["monotone"] is False


def _quiet(rows, factor):
    """``rows`` with each fit's seeds pulled toward their mean, variance times ``factor`` (`seed_options.option`'s)."""
    for row in rows:
        for fit in row["low_side"]:
            fit["samples"] = seed_options._spread(fit["samples"], factor)
    return rows


def test_a_tiny_effect_gets_a_large_minimal_count_quickly_and_none_past_the_cap():
    """a / spread = 0.01 needs about 1.5·10⁵ seeds; 0.0003, about 1.7·10⁸, past `seeds.CAP`: no count, said so."""
    rows = _quiet(_rows(np.random.default_rng(3), 30), 1e-4)    # the decay's own count would exceed the t's
    fit = rows[0]["low_side"][0]
    spread = fit["se"] * math.sqrt(fit["df"] + 1)
    fit["a"] = 3e-4 * spread
    assert _count(rows) == (None, [f"the powers do not reach {coord.POWER} by {seeds.CAP} seeds"])
    fit["a"] = 1e-2 * spread
    level = coord.test_level(coord.n_row_tests(rows))
    n, effects = _count(rows)
    assert 1e5 < n < seeds.CAP

    def lowest(count):
        return min(seeds.power(e["a"], e["spread"], count, level) for e in effects)

    assert lowest(n) >= coord.POWER > lowest(n - 1)


def test_refuses_an_undetermined_row_but_ignores_a_reported_one():
    rng = np.random.default_rng(4)
    rows = _rows(rng, 30)
    unidentifiable = coord.low_side(0.0, 2, [0.5], RATIOS[:2], _rms(rng, 30))["unidentifiable"]
    bad = {"arm": "engine", "quantity": "delta", "tensor": "z", "undetermined": unidentifiable, "reported": False,
           "slope": None, "low_side": []}
    n, reasons = _count(rows + [bad])
    assert n is None
    assert len(reasons) == 1 and "engine delta z" in reasons[0] and unidentifiable in reasons[0]
    reported = dict(bad, reported=True)
    assert _count(rows + [reported])[0] == _count(rows)[0] is not None


def _slope_count(rows, level):
    """The smallest count >= 2 at which every slope margin of ``rows`` (`coord.slope_check`) is within SLOPE_TOLERANCE
    with power POWER (`seeds.margin_power`)."""
    checks = [coord.slope_check(row) for row in rows if row["slope"] is not None]
    return next(n for n in range(2, 10000) if all(
        seeds.margin_power(c.se * math.sqrt(c.seeds), n, level, c.side is not None, coord.SLOPE_TOLERANCE)
        >= coord.POWER for c in checks))


def test_seed_count_powers_every_slope_margin_within_the_allowance():
    """A slope whose seeds spread so that its margin exceeds SLOPE_TOLERANCE at the pilot's count is underpowered
    (`coord.judge`): the count grows until the margin is within SLOPE_TOLERANCE with power POWER, at least the count
    the slopes alone need."""
    rows = _rows(np.random.default_rng(7), 30)
    rows[0]["slope"]["se"] = 0.4 / math.sqrt(30)      # per-seed spread 0.4
    coord.judge(rows, 0)
    assert not rows[0]["slope_powered"] and rows[0]["slope_seeds_needed"] is not None
    level = coord.test_level(coord.n_row_tests(rows))
    n, _ = _count(rows)
    assert n >= _slope_count(rows, level)
    assert seeds.margin_power(0.4, n, level, False, coord.SLOPE_TOLERANCE) >= coord.POWER


def test_fails_in_pilot_marks_a_slope_failure_and_a_lack_of_fit():
    rows = _rows(np.random.default_rng(7), 30)
    assert not any(e["fails_in_pilot"] for e in _count(rows)[1])
    rows[0]["slope_holds"] = False
    rows[1]["low_side"][0]["D2_rejects"] = True
    marked = {e["tensor"]: e["fails_in_pilot"] for e in _count(rows)[1]}
    assert marked == {"x": True, "y": True}
    rows[0]["slope_holds"] = True
    assert {e["tensor"]: e["fails_in_pilot"] for e in _count(rows)[1]} == {"x": False, "y": True}


def _pilot(path, rows, **changes):
    pilot = {"arch": "llama", "kind": "pilot", "seeds": list(coord.pilot_seeds(4)), "widths": [128, 256, 512, 1024],
             "steps": coord.STEPS, "device": "cuda", "gated": {"engine": ["x", "y"]}, "missing": [], "criteria": rows,
             "conformance": None, **changes}
    path.write_text(json.dumps(pilot))
    return path


def _main(monkeypatch, path):
    """seeds.main on ``path``; (exit code, the count JSON it wrote)."""
    out = path.with_name("count.json")
    monkeypatch.setattr("sys.argv", ["seeds", str(path), "--out", str(out)])
    return seeds.main(), json.loads(out.read_text())


def test_main_writes_the_seed_count(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    found, effects = seeds.seed_count(rows, coord.test_level(coord.n_row_tests(rows)))
    path = _pilot(tmp_path / "p.json", rows)
    code, count = _main(monkeypatch, path)
    assert code == 0
    n, plugged = found["n"], _count(rows)[0]
    assert plugged < n
    assert count == {"arch": "llama", "widths": [128, 256, 512, 1024], "steps": coord.STEPS, "pilot": str(path),
                     "device": "cuda", "seeds": n, "conformance_seeds": None, "confidence": seeds.CONFIDENCE,
                     "plug_in_seeds": plugged, "plug_in_conformance_seeds": None, "search": found, "effects": effects,
                     "conformance": []}
    out = capsys.readouterr().out
    assert (f"llama: seed count {n} at widths [128, 256, 512, 1024], {coord.STEPS} steps (an upper 0.95 confidence "
            f"bound; the pilot's estimates plugged in: {plugged} seeds, conformance None)\n") in out
    assert "FAILS in the pilot" not in out


def test_main_labels_a_cpu_pilots_count(tmp_path, capsys, monkeypatch):
    """A CPU pilot's count is written with its device, for a CPU check, and says it is refused for the gate."""
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, device="cpu"))
    assert code == 0 and count["device"] == "cpu" and count["seeds"] == _count(rows, seeds.CONFIDENCE)[0]
    assert "(pilot on cpu: a CPU check count, refused for the gate)" in capsys.readouterr().out


def test_main_prints_the_fails_note_for_an_effect_failing_in_the_pilot(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    rows[1]["slope_holds"] = False
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows))
    assert code == 0 and count["seeds"] is not None
    lines = [line for line in capsys.readouterr().out.splitlines() if "FAILS in the pilot" in line]
    assert len(lines) == 1 and " y " in lines[0]


def test_main_exits_one_and_writes_the_reasons(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(6), 30, noise=QUIET)
    rows[0]["low_side"][0]["a"] = 0.0
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows))
    assert code == 1
    assert count["seeds"] is None and "effects" not in count
    assert len(count["reasons"]) == 1 and "engine forward x" in count["reasons"][0]
    assert (count["arch"], count["widths"], count["steps"]) == ("llama", [128, 256, 512, 1024], coord.STEPS)
    out = capsys.readouterr().out
    assert "pilot cannot support the power rule" in out and "engine forward x" in out


@pytest.mark.parametrize("changes", [{"kind": "gate", "seeds": [1, 2, 3]}, {"kind": "diagnostic"},
                                     {"kind": "CPU check", "seeds": [1, 2, 3]}, {"seeds": [1, 2, 3]}])
def test_main_refuses_a_run_that_is_not_the_pilot(tmp_path, capsys, monkeypatch, changes):
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, **changes))
    assert code == 1
    assert count["seeds"] is None and len(count["reasons"]) == 1 and "not a pilot run" in count["reasons"][0]
    assert "effects" not in count
    out = capsys.readouterr().out
    assert "not a pilot run" in out and "seed count" not in out


def test_main_refuses_a_pilot_without_a_kind(tmp_path, capsys, monkeypatch):
    path = _pilot(tmp_path / "p.json", _rows(np.random.default_rng(5), 30, noise=QUIET))
    pilot = json.loads(path.read_text())
    del pilot["kind"]
    path.write_text(json.dumps(pilot))
    code, count = _main(monkeypatch, path)
    assert code == 1
    assert count["seeds"] is None and "effects" not in count and "not a pilot run" in count["reasons"][0]
    assert "seed count" not in capsys.readouterr().out


@pytest.mark.parametrize("changes", [{"missing": [["engine", "delta", "y"]]}, {"gated": {"engine": []}}])
def test_main_refuses_a_pilot_missing_gated_rows(tmp_path, capsys, monkeypatch, changes):
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, **changes))
    assert code == 1
    assert count["seeds"] is None and len(count["reasons"]) == 1
    assert "gated rows missing from the pilot" in count["reasons"][0] and "effects" not in count
    out = capsys.readouterr().out
    assert "gated rows missing from the pilot" in out and "seed count" not in out


def test_slope_checks_alone_set_the_count():
    """A pilot with slope checks but no low-side fit still gets a count: the smallest at which every margin is within
    SLOPE_TOLERANCE with power POWER."""
    rows = _rows(np.random.default_rng(8), 30, noise=QUIET)
    for row in rows:
        row["low_side"] = []
    rows[0]["slope"]["se"] = 0.4 / math.sqrt(30)
    coord.judge(rows, 0)
    level = coord.test_level(coord.n_row_tests(rows))
    n, effects = _count(rows)
    assert effects == [] and n == _slope_count(rows, level) > 2

    def power(count):
        return seeds.margin_power(0.4, count, level, False, coord.SLOPE_TOLERANCE)

    assert power(n) >= coord.POWER > power(n - 1)


def test_refuses_a_pilot_with_neither_fits_nor_slopes():
    rows = _rows(np.random.default_rng(8), 30, noise=QUIET)
    for row in rows:
        row["low_side"], row["slope"] = [], None
    assert _count(rows) == (None, ["the pilot has neither a low-side fit nor a slope check"])


PILOT = len(coord.pilot_seeds(len(coord.WIDTHS["llama"])))    # a Llama pilot's seeds


def _record(checks, error=None, fits=0):
    """A pilot's conformance record with ``fits`` row tests beside it, JSON-roundtripped as the pilot writes it."""
    level = coord.test_level(fits + n_tests(checks))
    return json.loads(json.dumps(coord.conformance_record(checks, error, level), allow_nan=True))


def _pilot_check(name, spread, **options):
    """A pilot check at slope 0 whose per-seed slope has standard deviation ``spread``."""
    return Check("forward", name, 0.0, 0.0, spread / math.sqrt(PILOT), PILOT, **options)


def _powered_rate(rng, spread, seeds, level, trials, **options):
    """The rate at which a run at ``seeds`` seeds (per-seed slopes normal, sd ``spread``; the standard error measured
    there) finds the check powered: not reported underpowered by `validate.gate` (`Check.seeds_needed`)."""
    slopes = rng.normal(0.0, spread, (trials, seeds))
    ses = slopes.std(axis=1, ddof=1) / math.sqrt(seeds)
    checks = [Check("forward", "x", 0.0, m, se, seeds, **options) for m, se in zip(slopes.mean(axis=1), ses)]
    return float(np.mean([c.seeds_needed(coord.TOLERANCE, level) is None for c in checks]))


@pytest.mark.parametrize("spread, n, one_sided", [(0.5, 12, False), (0.4, 8, True), (1.0, 40, False)])
def test_margin_power_matches_monte_carlo_of_the_checks_margin(spread, n, one_sided):
    rng = np.random.default_rng(0)
    level, trials = 0.0125, 20000
    options = {"bound": Bound(UPPER, "a derived upper bound")} if one_sided else {}
    p = seeds.margin_power(spread, n, level, one_sided, coord.TOLERANCE)
    assert 0.1 < p < 0.9
    assert abs(_powered_rate(rng, spread, n, level, trials, **options) - p) <= _bound(p, trials)


def test_conformance_count_is_the_smallest_count_at_which_every_check_is_powered():
    checks = [_pilot_check("easy", 0.003), _pilot_check("hard", 0.3), _pilot_check("mid", 0.05)]
    level = coord.test_level(len(checks))
    count, rows = seeds.conformance_count(_record(checks), level)
    assert count > PILOT and not any(row["fails_in_pilot"] for row in rows)

    def lowest(n):
        return min(seeds.margin_power(row["spread"], n, level, row["one_sided"], coord.TOLERANCE) for row in rows)

    assert lowest(count) >= coord.POWER > lowest(count - 1)
    assert [row["power"] for row in rows] == [seeds.margin_power(row["spread"], count, level, False, coord.TOLERANCE)
                                              for row in rows]
    assert max(rows, key=lambda row: row["spread"])["name"] == "hard"


def test_conformance_count_powers_the_simulated_gate_where_the_point_rule_does_not():
    """Simulating the gate (normal per-seed slopes, the pilot's spread): at the plug-in count the binding check is found
    powered at least POWER minus four binomial standard errors of the time; at the seeds `Check.seeds_needed` asks of
    the pilot's standard error taken as exact (the old count) it is not."""
    spread, trials = 0.5, 4000
    binding, easy = _pilot_check("binding", spread), _pilot_check("easy", 0.003)
    level = coord.test_level(2)
    count, _ = seeds.conformance_count(_record([binding, easy]), level, None)
    point = binding.seeds_needed(coord.TOLERANCE, level)
    assert point < count
    floor = coord.POWER - _bound(coord.POWER, trials)
    rng = np.random.default_rng(1)
    assert _powered_rate(rng, spread, count, level, trials) >= floor
    assert _powered_rate(rng, spread, point, level, trials) < floor


def test_conformance_count_for_one_sided_checks_uses_the_one_sided_quantile():
    bounded = _pilot_check("bounded", 0.4, bound=Bound(UPPER, "a derived upper bound"))
    two_sided = _pilot_check("two", 0.4)
    level = coord.test_level(1)
    count, _ = seeds.conformance_count(_record([bounded]), level)
    assert count < seeds.conformance_count(_record([two_sided]), level)[0]


def test_conformance_count_asks_a_powered_check_for_the_pilots_seeds():
    count, _ = seeds.conformance_count(_record([_pilot_check("easy", 1e-4)]), coord.test_level(1))
    assert count == PILOT


def test_conformance_count_records_a_check_failing_in_the_pilot_and_still_powers_it():
    off = Check("grad", "off", 0.0, 3.0, 0.1, PILOT)    # beyond the band and its margin
    easy = _pilot_check("easy", 0.003)
    level = coord.test_level(2)
    assert off.failure(coord.TOLERANCE, level) is not None
    count, rows = seeds.conformance_count(_record([off, easy]), level)
    assert {row["name"]: row["fails_in_pilot"] for row in rows} == {"off": True, "easy": False}
    assert count >= seeds.conformance_count(_record([easy, easy]), level)[0]
    assert all(row["power"] >= coord.POWER for row in rows)


def test_conformance_count_refuses_an_empty_record_a_measurement_error_and_a_nonfinite_standard_error():
    level = coord.test_level(1)
    count, reasons = seeds.conformance_count(_record([]), level)
    assert count is None and len(reasons) == 1 and "ran no checks" in reasons[0]
    count, reasons = seeds.conformance_count(_record([], "RuntimeError: held top-k selection was not recorded"), level)
    assert count is None and len(reasons) == 1 and "held top-k selection was not recorded" in reasons[0]
    count, reasons = seeds.conformance_count(
        _record([Check("grad", "nan", 0.0, 0.0, math.nan, PILOT), _pilot_check("ok", 0.01)]), level)
    assert count is None and len(reasons) == 1 and "grad" in reasons[0] and "nan" in reasons[0]


def test_conformance_count_powers_a_check_without_seed_variation_at_the_pilots_seeds():
    """se 0 (a check the seed cannot move): margin 0 at every count, so the count is the other checks'."""
    level = coord.test_level(2)
    count, checks = seeds.conformance_count(_record([_pilot_check("flat", 0.0), _pilot_check("ok", 0.01)]), level)
    assert count == seeds.conformance_count(_record([_pilot_check("ok", 0.01)]), level)[0]
    assert checks[0]["power"] == 1.0


def test_the_conformance_record_counts_a_floored_check_as_two_tests():
    floored = _pilot_check("floored", 0.01, bound=Bound(UPPER, "a derived upper bound"), floor=-0.5)
    record = _record([floored, _pilot_check("plain", 0.01)])
    assert record["tests"] == 3 and len(record["checks"]) == 2


def test_main_writes_the_conformance_count_and_prints_the_worst_checks(tmp_path, capsys, monkeypatch):
    checks = [_pilot_check("easy", 0.003), _pilot_check("hard", 0.3)]
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    record = _record(checks, fits=coord.n_row_tests(rows))
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, conformance=record))
    level = coord.test_level(coord.n_row_tests(rows) + n_tests(checks))    # one family: rows' tests and checks together
    expected = seeds.conformance_count(record, level, seeds.region_gamma(rows, seeds.CONFIDENCE, True))[0]
    assert code == 0 and count["conformance_seeds"] == expected
    assert count["seeds"] == seeds.seed_count(rows, level, conformance=True)[0]["n"]
    assert [c["name"] for c in count["conformance"]] == ["easy", "hard"]
    out = capsys.readouterr().out
    assert f"module_conformance seed count {expected}" in out
    assert "hard" in out.split("module_conformance seed count")[1]


def test_main_refuses_a_pilot_whose_conformance_measurement_failed(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    record = _record([], "ValueError: delta keymask: non-finite or negative RMS")
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, conformance=record))
    assert code == 1 and count["seeds"] is None and count["conformance_seeds"] is None
    assert len(count["reasons"]) == 1 and "delta keymask" in count["reasons"][0]
    assert "pilot cannot support the power rule" in capsys.readouterr().out


def test_main_refuses_a_pilot_whose_conformance_ran_no_checks(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, conformance=_record([])))
    assert code == 1 and count["seeds"] is None and "ran no checks" in count["reasons"][0]


def test_main_has_no_conformance_count_for_a_pilot_that_skipped_it(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows))
    assert code == 0 and count["seeds"] is not None and count["conformance_seeds"] is None
    assert "the pilot skipped module_conformance" in capsys.readouterr().out


OPTION_SEEDS = 120    # `_option_rows`' pilot: its decay resolved at NOISE / 15, its counts large enough to scale


def _option_rows():
    """Two rows whose counts sit well within `seeds.CAP`."""
    return _rows(np.random.default_rng(2), OPTION_SEEDS, noise=NOISE / 15)


def test_seed_options_registered_split_is_seed_count_and_its_levels_split_the_family():
    rows = _option_rows()
    checks = [_pilot_check("c", 0.2), _pilot_check("d", 0.1)]
    row_tests = coord.n_row_tests(rows)
    assert row_tests == 4      # two slope checks, two low-side fits
    conformance = _record(checks, fits=row_tests)
    found = seed_options.option(rows, conformance, 1.0, 1.0)
    level = coord.test_level(row_tests + conformance["tests"])
    assert found["level"] == level
    assert found["count"] == seeds.seed_count(rows, level, conformance=True)[0]
    gamma = seeds.region_gamma(rows, seeds.CONFIDENCE, True)     # the rows' regions and conformance's share 1 − 0.95
    assert found["conformance"] == seeds.conformance_count(conformance, level, gamma)[0]
    whole = coord.ERROR_RATE / len(coord.ARCHS)
    split = seed_options.option(rows, conformance, 0.9, 1.0)
    assert split["level"] == pytest.approx(0.9 * whole / row_tests)
    assert split["count"]["n"] < found["count"]["n"]    # a larger low-side level: fewer seeds
    assert split["conformance"] == seeds.conformance_count(conformance, 0.1 * whole / conformance["tests"], gamma)[0]


def test_seed_options_noise_factor_scales_the_count_like_the_information():
    """Variance x1/4: every effect's information x4, so the plug-in count about a quarter (the quantile changes a
    little). The bound falls by more: the pilot's own law curve is then as much better determined. Each bound is at
    least its plug-in count."""
    rows = _option_rows()
    full = seed_options.option(rows, None, 1.0, 1.0)
    quarter = seed_options.option(rows, None, 1.0, 0.25)
    assert quarter["conformance"] is None and 0.2 * full["plug_in"] < quarter["plug_in"] < 0.3 * full["plug_in"]
    assert quarter["count"]["n"] < 0.25 * full["count"]["n"]
    assert all(found["count"]["n"] >= found["plug_in"] for found in (full, quarter))


def test_seed_options_names_a_binding_slope_and_scales_its_noise():
    """A slope spread so wide that its margin needs more seeds than any fit: it binds at its spread's upper bound
    (`seeds.upper_spread`, the pilot's df), and variance x1/4 cuts the count about four-fold (the slope's standard
    error scaled with the noise)."""
    rows = _option_rows()
    rows[0]["slope"]["se"] = 40.0 / math.sqrt(OPTION_SEEDS)
    full = seed_options.option(rows, None, 1.0, 1.0)
    n = full["count"]["n"]
    assert full["binding"] == "engine forward x slope"
    spread = seeds.upper_spread(40.0, OPTION_SEEDS - 1, 1 - seeds.CONFIDENCE)

    def power(count):
        return seeds.margin_power(spread, count, full["level"], False, coord.SLOPE_TOLERANCE)

    assert power(n) >= coord.POWER > power(n - 1)
    quarter = seed_options.option(rows, None, 1.0, 0.25)["count"]["n"]
    assert 0.2 * n < quarter < 0.3 * n


def test_upper_spread_covers_the_true_spread_at_its_confidence():
    """χ²: a normal sample's standard deviation at df 5 bounds the true one from above in 1 − gamma of samples."""
    rng = np.random.default_rng(0)
    trials, gamma = 20000, 1 - seeds.CONFIDENCE
    spreads = rng.standard_normal((trials, 6)).std(axis=1, ddof=1)
    covered = np.mean([seeds.upper_spread(s, 5, gamma) >= 1 for s in spreads])
    assert abs(covered - seeds.CONFIDENCE) <= _bound(seeds.CONFIDENCE, trials)


def test_the_bound_powers_each_test_at_its_exact_confidence_bounds():
    """The bound's count is above the plug-in's; each effect is powered at θ's and λ's exact (1 − γ) lower bounds (γ =
    1 − CONFIDENCE: no mix): P(t_{n−1}(√n θ_L) ≥ √n θ̂) = γ, P(F(p, n − p, n λ_L) ≥ the pilot's Hotelling F) = γ; each
    slope at its spread's upper bound; the plug-in at the estimates."""
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    level = coord.test_level(coord.n_row_tests(rows))
    found, effects = seeds.seed_count(rows, level)
    plugged, plain = seeds.seed_count(rows, level, confidence=None)
    gamma, n = 1 - seeds.CONFIDENCE, 30
    assert found["n"] > plugged["n"] and found["gamma"] == pytest.approx(gamma)
    for e, p, row in zip(effects, plain, rows, strict=True):
        dims = row["low_side"][0]["p"]
        theta = e["a"] / e["spread"]
        assert stats.nct.sf(math.sqrt(n) * theta, n - 1, math.sqrt(n) * e["bound"]["theta"]) == pytest.approx(gamma)
        observed = (n - dims) / (dims * (n - 1)) * n * e["decay_distance"]
        assert stats.ncf.sf(observed, dims, n - dims, n * e["bound"]["lambda"]) == pytest.approx(gamma)
        assert p["bound"] == {"theta": theta, "lambda": p["decay_distance"]}
    spread = coord.slope_check(rows[0]).se * math.sqrt(n)
    assert found["slope_spreads"][0] == pytest.approx(seeds.upper_spread(spread, n - 1, gamma))


def test_a_mix_bounds_each_candidates_gap_below_and_records_each_sides_best():
    """A mix's decay region (`seeds.decay_bound`): each `seeds.candidates` functional c (K's two, −K's their negatives
    and the amplitude e₀, the two inner normals; fixed by the family and the map: another pilot's are the same; the
    recorded ones certified polar, `coord.recorded_polar`) has its decayed gap δ = E x / sd x, x = (c ⊙ d)·y, bounded
    below exactly at γ / 7 (γ = `seeds.region_gamma`: the mix takes a share of 1 − CONFIDENCE; seven one-sided bounds,
    Bonferroni); K's and −K's sides record the candidate of the largest lower bound, and the gaps are those bounds.
    The amplitude is −K's best here (its gap tens of times the extreme rays')."""
    rng = np.random.default_rng(17)
    (row,) = coord.judge([_mixed_row("x", _decay_runs(rng, 200, 0.0, 0.001), 0.5)], 0)
    fit = row["low_side"][0]
    gamma = seeds.region_gamma([row], seeds.CONFIDENCE)
    assert gamma == pytest.approx((1 - seeds.CONFIDENCE) / 2)
    found, why, _ = seeds.decay_bound(fit, gamma)
    assert why is None and found["unpowered"] is False
    sides = seeds.candidates(fit)
    assert [len(side) for side in sides] == [2, 3, 2]
    assert [tuple(-x for x in w) for w in sides[0]] == list(sides[1][:2]) and sides[1][2] == (1, 0)
    other = _mixed_row("x", _decay_runs(rng, 50, 0.1, 0.001), 0.5)["low_side"][0]
    assert seeds.candidates(other) == sides and coord.recorded_polar(fit | seeds.record(fit, found["functionals"]))
    n, share = 200, gamma / 7
    lowers = []
    for side in sides:
        lowers.append([])
        for w in side:
            x = np.asarray(fit["samples"]) @ (np.asarray(fit["map"]) @ np.array([float(v) for v in w]) *
                                              seeds.decay_factor(fit))
            t = math.sqrt(n) * x.mean() / x.std(ddof=1)     # `seeds.nct_cdf` checked on its own beyond scipy's range
            width = 10 * (1 + abs(t) / math.sqrt(n - 1))      # past the bound: t's spread at its noncentrality
            lowers[-1].append(brentq(lambda nc: 1 - seeds.nct_cdf(t, n - 1, nc) - share, t - width, t + width)
                              / math.sqrt(n))
    best = [int(np.argmax(lower)) for lower in lowers[:2]]
    assert best[1] == 2 and lowers[1][2] > 10 * max(lowers[1][:2])
    assert found["gaps"] == pytest.approx([lower[j] for lower, j in zip(lowers, best)], rel=1e-8)
    assert found["functionals"] == [list(side[j]) for side, j in zip(sides, best)]


def test_a_pilot_too_small_to_resolve_the_decay_gives_no_bound_and_the_pilot_that_would():
    """At the close ratios' full noise the decayed row's noncentrality's exact lower bound is 0 (its pilot's Hotelling
    F below the central F's (1 − γ) quantile): no count bounds it, each such row named with the pilot size at which
    its estimates would (the F read at k seeds past that quantile); the plug-in count exists."""
    rows = _rows(np.random.default_rng(5), 30)
    assert _count(rows)[0] is not None
    n, reasons = _count(rows, seeds.CONFIDENCE)
    assert n is None and [r.split(":")[0] for r in reasons] == ["engine forward x", "engine forward y"]
    gamma = 1 - seeds.CONFIDENCE
    for row, reason in zip(rows, reasons):
        _, (effect,) = _count([{**row, "slope": None}])
        lam, p = effect["decay_distance"], row["low_side"][0]["p"]

        def bounds(k):
            return (k - p) / (p * (k - 1)) * k * lam > stats.f.isf(gamma, p, k - p)

        needed = int(reason.rsplit("a pilot of ", 1)[1].split()[0])
        assert "noncentrality's lower bound is 0" in reason
        assert needed > 30 and bounds(needed) and not bounds(needed - 1)


def _unresolved():
    """A one-row pilot at `coord.pilot_seeds`' size, a resolved but its decayed row's noncentrality bound 0."""
    return [{**row, "slope": None} for row in _rows(np.random.default_rng(5), len(coord.pilot_seeds(len(RATIOS))),
                                                     quantities=("x",), noise=NOISE / 10)]


def test_a_row_unresolved_at_the_small_pilot_is_resolved_by_the_pilot_size_it_names():
    """`coord.PILOT_SIZES`' rule: a decayed row unresolved at `coord.pilot_seeds`' size names a pilot size; its
    estimates read at that size (`seeds.at_pilot`: the standardized statistics kept) bound it, one seed short they do
    not. At the named size the bound is near 0, so its count is far above one from a pilot four times larger, which is
    finite and above the plug-in. Read at the seeds' own means (``planned`` False), as the gate's count reads them."""
    rows = _unresolved()
    small = len(rows[0]["rms"]["100"])
    n, (reason,) = _count(rows, seeds.CONFIDENCE)
    assert n is None and "lower bound is 0" in reason
    needed = int(reason.rsplit("a pilot of ", 1)[1].split()[0])
    assert needed > small
    _, short = _count(seeds.at_pilot(rows, needed - 1, False), seeds.CONFIDENCE)
    assert ["lower bound is 0" in r for r in short] == [True]
    at_needed, found = _count(seeds.at_pilot(rows, needed, False), seeds.CONFIDENCE)
    assert at_needed is not None or not any("lower bound is 0" in r for r in found)
    larger = _count(seeds.at_pilot(rows, 4 * needed, False), seeds.CONFIDENCE)[0]
    assert _count(rows)[0] < larger < (seeds.CAP if at_needed is None else at_needed)


def test_the_expected_count_at_the_pilots_own_size_is_its_count():
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    level = coord.test_level(coord.n_row_tests(rows))
    found = seeds.seed_count(rows, level)
    assert found[0] is not None and seeds.expected_count(rows, level, 30, planned=False) == found


def test_the_pilot_size_minimises_pilot_plus_count():
    """Slope checks alone (cheap counts, spreads 0.5 and 0.25 from 4 seeds): `seeds.pilot_size` from 4 seeds finds the
    smallest of the least totals n + `seeds.expected_count`, every size from 4 to where n alone reaches it evaluated."""
    rows = [{**_row(q, _rms(np.random.default_rng(1), 4)), "low_side": [], "slope": {"se": spread / 2, "seeds": 4}}
            for q, spread in (("x", 0.5), ("y", 0.25))]
    level = coord.test_level(coord.n_row_tests(rows))
    coord.judge_at(rows, level)
    found = seeds.pilot_size(rows, level, 4)
    totals = {}
    for n in itertools.takewhile(lambda n: n < min(totals.values(), default=math.inf), itertools.count(4)):
        totals[n] = n + seeds.expected_count(rows, level, n)[0]["n"]
    best = min(totals, key=lambda n: (totals[n], n))
    assert best > found["grid"][1] and found["n"] == best and found["first"] == 4
    assert found["count"]["n"] == totals[best] - best and found["totals"][best] == totals[best]
    assert not set(found["totals"]) <= set(found["grid"])     # the integer search refined the grid


def test_the_pilot_size_starts_where_the_confidence_pilot_resolves_every_region_with_probability_power():
    """`seeds.pilot_size` scans from the smallest size whose confidence pilot resolves every region with probability
    at least POWER under the plan (`seeds.resolution`); one seed short it does not. That size is past the one the
    plan's own estimates name, no smaller size is evaluated, and the minimiser has a count. The probability is a lower
    bound: 200 simulated confidence pilots of that size, Gaussian at the plan (the law curve, the selector's
    covariance), resolve at least that often less two binomial standard errors."""
    rows = _unresolved()
    small = len(rows[0]["rms"]["100"])
    (reason,) = _count(seeds.at_pilot(rows, small), seeds.CONFIDENCE)[1]
    named = int(reason.rsplit("a pilot of ", 1)[1].split()[0])
    level = coord.test_level(coord.n_row_tests(rows))
    found = seeds.pilot_size(rows, level, small)
    first = found["first"]
    assert found["resolution"] == seeds.resolution(rows, first) >= coord.POWER > seeds.resolution(rows, first - 1)
    assert first > named and first == found["grid"][0] == min(found["totals"])
    assert found["totals"][found["n"]] == found["n"] + found["count"]["n"] == min(
        t for t in found["totals"].values() if t is not None)
    fit = rows[0]["low_side"][0]
    curve = np.asarray(fit["curve"])
    cov = np.cov(np.asarray(fit["samples"]), rowvar=False)
    rng = np.random.default_rng(3)
    trials = 200
    resolved = sum(not seeds.bounded_effects(coord.judge(
        [_row("x", np.sqrt(rng.multivariate_normal(curve, cov, first)).tolist()) | {"slope": None}], 0))[2]
        for _ in range(trials))
    p = found["resolution"]
    assert resolved / trials >= p - 2 * math.sqrt(p * (1 - p) / trials), (resolved, p)


def test_an_effect_whose_lower_bound_is_not_positive_gives_no_bound():
    """a / spread below t_{n − 1}(1 − γ) / √n: θ's exact lower bound is not positive, so no count, naming the pilot
    size at which the same a / spread would bound it."""
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    fit = rows[0]["low_side"][0]
    spread = fit["se"] * math.sqrt(fit["df"] + 1)
    gamma = 1 - seeds.CONFIDENCE
    fit["a"] = 0.5 * stats.t.isf(gamma, 29) * spread / math.sqrt(30)
    assert _count(rows)[0] is not None
    n, (reason,) = _count(rows, seeds.CONFIDENCE)
    theta = fit["a"] / spread
    needed = next(k for k in itertools.count(2) if math.sqrt(k) * theta > stats.t.isf(gamma, k - 1))
    assert n is None and reason.startswith("engine forward x: a's standardized lower confidence bound")
    assert reason.endswith(f"a pilot of {needed} seeds resolves it") and needed > 30


def test_coverage_simulates_a_mixed_row_from_where_its_covariance_is_invertible(monkeypatch):
    """`seed_options.coverage` on a mixed row (`_mixed_row`, Z of dimension p + 1 = 2, 0.2 % noise): the truth's count
    exists, and its search starts at three seeds, where S_z is invertible (at two the fit is unidentifiable), with
    three the first count simulated; each of five simulated four-seed pilots gives a bound or a reason naming the
    row."""
    rms = _decay_runs(np.random.default_rng(15), 64, 0.0, 0.002)
    row = _mixed_row("x", rms, 4.0)
    row["rms"] = {str(round(100 * r)): rms[:, i].tolist() for i, r in enumerate(DECAY_RATIOS)}
    simulated = []
    rates = seed_options.gate_rates

    def recording(gated, draw, pilot, level, n, reps, decay_tested, memo, gamma):
        simulated.append(n)
        return rates(gated, draw, pilot, level, n, reps, decay_tested, memo, gamma)

    monkeypatch.setattr(seed_options, "gate_rates", recording)
    found = seed_options.coverage(coord.judge([row], 0), 0, 4, 5, np.random.default_rng(16), 100, cap=64)
    assert found["truth"] is not None and found["truth"]["n"] >= 3 and min(simulated) == simulated[0] == 3
    assert len(found["bound"]) == 5 and len(found["reasons"]) == found["bound"].count(None)
    assert all(reason.startswith("engine forward x") for reason in found["reasons"])
    assert coord.low_side(0, 2, [0.5, 1.0], DECAY_RATIOS, rms[:2], _mix(4.0))["unidentifiable"].endswith(
        "2 seeds leave the covariance of the 2 lack-of-fit coordinates singular")


def test_the_bound_covers_the_true_count_and_the_plug_in_does_not():
    """`seed_options.coverage` on a synthetic truth (two rows of the close ratios' law, 64 seeds of noise NOISE / 100,
    put on the law): the truth's count is the shipped gate's (`seed_options.gate_rates`, every rate at least POWER),
    every rate there at least POWER; over 200 simulated 32-seed pilots, each
    bound finite (so coverage is not carried by undetermined bounds), the bound reaches the truth's count at least
    CONFIDENCE less four binomial standard errors of the time; the plug-in count, below that (the check can fire)."""
    truth = _rows(np.random.default_rng(11), 64, noise=NOISE / 100)
    pilots, reps = 200, 400
    found = seed_options.coverage(truth, 0, 32, pilots, np.random.default_rng(12), reps)
    true = found["truth"]["n"]
    assert min(found["rates"].values()) >= coord.POWER and found["unpowered"]["truth"] == []
    floor = seeds.CONFIDENCE - _bound(seeds.CONFIDENCE, pilots)
    assert None not in found["bound"] + found["plug_in"]
    assert np.mean([n >= true for n in found["bound"]]) >= floor
    assert np.mean([n >= true for n in found["plug_in"]]) < floor
    assert all(b >= p for b, p in zip(found["bound"], found["plug_in"], strict=True))


def test_a_pilot_classing_the_decay_inside_k_still_bounds_it():
    """The review's counterexample to a classification shortcut: a mixed row at 2 % noise whose family bound (0.998
    of `_boundary` at the true law) leaves the true decayed mean just outside K: the K side's best candidate gap is
    positive but too small for any count within `seeds.CAP` (`seeds.directional_power`). A six-seed pilot's plug-in
    reads it inside K (sets no decay power) exactly where both candidates' decayed seed means are ≤ 0: its rate is the
    bivariate normal probability of that at the truth (the seeds Gaussian: x̄ ~ N(Cᵀμ, CᵀΣC / 6)), which the
    simulated rate matches within four binomial standard errors. A shortcut exempting the decay there would give a
    finite count at that rate, above what the bound allows (1 − CONFIDENCE plus four binomial standard errors); the
    bound exempts a decay only where both candidates' upper bounds are ≤ 0, so its finite rate stays within it."""
    rng = np.random.default_rng(14)
    law = LAW_A + LAW_B / np.asarray(DECAY_RATIOS)
    truth = _mixed_row("x", _decay_runs(rng, 20000, 0.0, 0.02), 1.0)["low_side"][0]
    truth["curve"] = law.tolist()
    bound = 0.998 * _boundary(truth)
    truth = _with_bound(truth, bound)
    _, mu, cov, _ = seeds.decayed(truth)
    sides = [[np.array([float(v) for v in w]) for w in side] for side in seeds.candidates(truth)]
    gaps = [[float(w @ mu / math.sqrt(w @ cov @ w)) for w in side] for side in sides]
    weights = sides[0]
    level = coord.test_level(2)
    assert not seeds.in_null(seeds.decayed(truth)) and 0 < max(gaps[0])
    assert seeds.directional_power([max(gaps[0]), max(gaps[1])], seeds.CAP, level) < coord.POWER
    c = np.asarray(truth["map"]) @ np.array(weights).T            # widths x candidates, in y
    decayed = law * seeds.decay_factor(truth)
    sigma = 0.02 ** 2 * CORRELATION * np.outer(decayed, decayed)    # `_decay_runs`' covariance of RMS², decayed
    expected = stats.multivariate_normal(c.T @ decayed, c.T @ sigma @ c / 6).cdf(np.zeros(2))
    pilots = 100
    inside, finite = 0, 0
    for _ in range(pilots):
        sample = coord.judge([_mixed_row("x", _decay_runs(rng, 6, 0.0, 0.02), bound)], 0)
        plugged = seeds.decay_bound(sample[0]["low_side"][0], None)[0]
        inside += plugged is not None and plugged["unpowered"]
        finite += _count(sample, seeds.CONFIDENCE)[0] is not None
    allowed = 1 - seeds.CONFIDENCE + _bound(1 - seeds.CONFIDENCE, pilots)
    assert abs(inside / pilots - expected) <= _bound(expected, pilots), (expected, inside)
    assert expected > allowed and finite / pilots <= allowed


def test_a_mean_between_k_and_the_shifted_polar_rays_is_never_exempt():
    """The strip K′ \\ K between K and the region below both shifted polar candidates (`seeds.candidates` moves them
    outward by their certificate's slack Δ): a tie at Llama's ratios whose decayed mean has amplitude 1 and slope
    h + Δ / 100 (h K's supremum slope, bisected on `coord.polar_support`), certified outside K, its
    normal coordinate's spread Δ / 10 per seed. A 4000-seed pilot sees both shifted candidates confidently negative
    (where they decided "unpowered", the mean was exempt), yet it is not declared unpowered: the inner wedge's normal
    sees it outside."""
    r = np.asarray(WIDE_RATIOS)
    drops = [0.5, 1.0, 1.5, 2.0]
    design = coord.low_side(0, 2, drops, list(WIDE_RATIOS), np.sqrt((2 + 1 / r) * (1 + 0.01 * np.random.default_rng(
        0).standard_normal((20, 6)))), TIE)
    mapping = np.asarray(design["map"])
    (k_high, _), _, _ = seeds.candidates(design)
    generators = coord.cone_generators(design, design["map"])
    atoms = coord.family_atoms(design)
    shifted = -float(k_high[0])          # the shifted K ray's slope

    def outside(slope):
        normal = [Fraction(x) for x in mapping @ np.array([-slope, 1.0])]
        return coord.polar_support(normal, design, 0, 0)[0] < 0         # every atom's slope below it, certified

    low, h = generators[1].max(), shifted        # K's supremum slope, by bisection on the certificate
    for _ in range(14):      # to Δ / 10⁴
        low, h = (low, (low + h) / 2) if outside((low + h) / 2) else ((low + h) / 2, h)
    delta = shifted - h
    target = h + delta / 100
    assert delta > 0 and outside(target)
    edge = atoms[:, int(generators[1].argmax())]
    lift = mapping @ np.linalg.solve(mapping.T @ mapping, np.array([0.0, 1.0]))      # Z moves by (0, 1)
    decayed_mean = edge / (mapping.T @ edge)[0] + (target - generators[1].max()) * lift
    rng = np.random.default_rng(1)
    n = 4000
    noise = np.outer(rng.standard_normal(n), lift) * delta / 10 + 1e-9 * rng.standard_normal((n, 6))
    pilot = (decayed_mean + noise) / seeds.decay_factor(design)
    fit = coord.low_side(0, 2, drops, list(WIDE_RATIOS), np.sqrt(pilot), TIE)
    gamma = (1 - seeds.CONFIDENCE) / 2
    sides, gaps = seeds.decay_statistics(fit)
    edge_t = stats.t.isf(seeds.mix_share(sides, gamma), n - 1) / math.sqrt(n)
    assert max(gaps[0]) < -edge_t       # both shifted K candidates confidently below 0
    found, why, _ = seeds.decay_bound(fit, gamma)
    assert found is None or found["unpowered"] is False, (found, why)


WIDE_RATIOS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)    # Llama's registered width ratios
TIE = {"rate": "1", "atoms": [[], [["1/2", 4.0]], [["1", 4.0]]]}    # a tie's family: 1, √(1 + β / r), 1 + β / r


def _shipped_rate(effect, mean, fit, seeds_, level, draws, noise, rng):
    """The rate at which the shipped lack-of-fit test (`coord.low_side` with ``effect``'s recorded functionals,
    `coord.lack_of_fit`) rejects ``seeds_`` seeds of RMS² ``mean`` with independent relative noise ``noise``: certified
    rejections only (an undetermined fit also fails the gate, so this is a lower bound on its power)."""
    e, drops = coord.law_arguments(fit)
    hits = 0
    for _ in range(draws):
        ys = mean * (1 + noise * rng.standard_normal((seeds_, len(mean))))
        gate = coord.low_side(e, 2, drops, fit["ratios"], np.sqrt(ys), fit["mix"], effect["recorded"])
        hits += coord.lack_of_fit(gate, level)["D2_rejects"]
    return hits / draws


def test_the_plug_in_count_powers_the_shipped_certified_gate():
    """The review's reproduction: Llama's six ratios, a tie's family (β ≤ 4), pilot law RMS² = a + 1/r (a =
    0.0701...), relative noise 10⁻¹⁰, where the numerical cone's power was 1 and the plug-in count 3 while the shipped
    test never rejected. The decayed mean lies within the cone's certification margin: below both shifted polar
    candidates, but not inside the inner wedge (`seeds.candidates`), so the plug-in neither powers nor exempts its
    decay and gives no count, naming it undetectable. The decayed mean lies outside K (`seeds.in_null`), and the
    shipped test, with the functionals the plug-in would record, resolves the departure on some of 20 draws at 3 seeds
    (`coord.certified_distance`): the count's undetectable reading is conservative."""
    a, r = 0.07012535728523084, np.asarray(WIDE_RATIOS)
    law, noise = a + 1 / r, 1e-10
    rng = np.random.default_rng(0)
    pilot = law * (1 + noise * rng.standard_normal((len(coord.pilot_seeds(6)), 6)))
    fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), np.sqrt(pilot), TIE)
    rows = coord.judge([{"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None, "reported": False,
                         "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None, "low_side": [fit]}], 0)
    level = coord.test_level(coord.n_row_tests(rows))
    count, (reason,) = seeds.seed_count(rows, level, confidence=None)
    assert count is None and "undetectable along the candidates" in reason
    sides, gaps = seeds.decay_statistics(fit)
    assert max(gaps[0]) <= 0 and min(gaps[2]) < 0
    effect = {"recorded": seeds.record(fit, seeds.chosen(sides[:2], gaps[:2])[1])}
    assert not seeds.in_null(seeds.decayed(fit))
    assert _shipped_rate(effect, law * r ** (-2 * coord.DECAY), fit, 3, level, 20, noise, rng) > 0


def test_the_bound_count_powers_the_shipped_gate_on_a_mixed_decayed_row():
    """A tie in its family (RMS² = 1 + 2 √(1 + 1/r) + 1 + 1/r, β = 1) at Llama's ratios, 0.5 % relative noise, a
    2000-seed pilot: the 95 % bound's decay power at its count is a lower bound on the shipped gate's rejection rate
    on the true law times n^-DECAY there (normalised by the count's recorded scale; 300 draws, four binomial standard
    errors)."""
    r = np.asarray(WIDE_RATIOS)
    law, noise = 2 + 1 / r + 2 * np.sqrt(1 + 1 / r), 0.005
    rng = np.random.default_rng(1)
    pilot = law * (1 + noise * rng.standard_normal((2000, 6)))
    fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), np.sqrt(pilot), TIE)
    rows = coord.judge([{"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None, "reported": False,
                         "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None, "low_side": [fit]}], 0)
    level = coord.test_level(coord.n_row_tests(rows))
    count, (effect,) = seeds.seed_count(rows, level)
    assert count is not None and effect["decay_power"] >= coord.POWER
    draws = 300
    rate = _shipped_rate(effect, law * r ** (-2 * coord.DECAY), fit, count["n"], level, draws, noise, rng)
    predicted = effect["decay_power"]
    assert predicted <= rate + 4 * math.sqrt(max(predicted * (1 - predicted), 1 / draws) / draws), (count, predicted, rate)


def test_directional_power_bounds_the_two_cone_test_where_distance_does_not():
    """The review's counterexample: K = {x ≥ |y|}, Σ = I, 20 seeds, level 0.05; the means (100, 100 + √2·0.9) and
    (0.001, 0.001 + √2·0.9) both lie 0.9 from K ∪ −K, yet the two-cone test (numerical) rejects them at different rates
    (about 0.967 and 0.936), so no power is a function of the distance. `seeds.directional_power` at each mean's two
    nearest-point functionals (polar to K, −K) is at most that mean's simulated rate (20000 draws, four standard
    errors)."""
    generators = np.array([[1.0, 1.0], [1.0, -1.0]])
    seeds_, level, draws = 20, 0.05, 20000
    threshold = coord.lack_of_fit_threshold(level, 1, seeds_)
    rng = np.random.default_rng(3)
    rates, bounds = [], []
    for mu in (np.array([100, 100 + math.sqrt(2) * 0.9]), np.array([0.001, 0.001 + math.sqrt(2) * 0.9])):
        assert float(coord.two_cone_distance(mu, np.eye(2), generators)) == pytest.approx(0.81)
        gaps = []
        for sign in (1, -1):
            w = coord.cone_distance(sign * mu, np.eye(2), generators)[1]
            gaps.append(float(sign * w @ mu / np.linalg.norm(w)))
        bounds.append(seeds.directional_power(gaps, seeds_, level))
        z = mu + rng.standard_normal((draws, seeds_, 2))
        centre = z.mean(axis=1)
        cov = np.einsum("dsi,dsj->dij", z - centre[:, None], z - centre[:, None]) / (seeds_ - 1)
        rate = float(np.mean(seeds_ * coord.two_cone_distance(centre, cov, generators) > threshold))
        rates.append(rate)
        assert bounds[-1] <= rate + 4 * math.sqrt(rate * (1 - rate) / draws)
    assert abs(rates[0] - rates[1]) > 8 * math.sqrt(0.05 * 0.95 / draws) and bounds[0] != bounds[1]


def test_recorded_functionals_that_are_not_polar_never_reject_a_null_row():
    """A count file's functionals are re-certified at the gate (`coord.lack_of_fit`): a row in the tie's family (the
    null) with recorded functionals edited to e₀ and e₀ (not polar to K) is never rejected through them, and its
    rejection rate stays within the level (200 draws, four binomial standard errors); with the count's own recorded
    functionals, both pass the re-certification."""
    r = np.asarray(WIDE_RATIOS)
    law = 2 + 1 / r + 2 * np.sqrt(1 + 1 / r)
    rng = np.random.default_rng(1)
    pilot = law * (1 + 0.005 * rng.standard_normal((200, 6)))
    fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), np.sqrt(pilot), TIE)
    recorded = seeds.record(fit, seeds.decay_bound(fit, None)[0]["functionals"])
    edited = {**recorded, "functionals": [["1", "0"], ["1", "0"]]}
    e, drops = coord.law_arguments(fit)
    level, draws, hits = coord.test_level(1), 200, 0
    for _ in range(draws):
        ys = law * (1 + 0.005 * rng.standard_normal((20, 6)))
        found = coord.lack_of_fit(coord.low_side(e, 2, drops, fit["ratios"], np.sqrt(ys), fit["mix"], edited), level)
        assert found["D2_reading"] != "certified lower bound, the count's functionals"
        hits += coord.lack_of_fit_fails(found)
    assert hits / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)
    assert coord.recorded_polar({**fit, "functionals": recorded["functionals"]})
    assert not coord.recorded_polar({**fit, "functionals": edited["functionals"]})


def _true_gaps(recorded, mean, cov):
    """Each recorded functional's gap E c·y / sd c·y at RMS² mean ``mean`` and covariance ``cov`` (c = M w)."""
    mapping = np.asarray(recorded["map"], dtype=float)
    found = []
    for w in recorded["functionals"]:
        c = mapping @ np.array([float(Fraction(x)) for x in w])
        found.append(float(c @ mean / math.sqrt(c @ cov @ c)))
    return found


def test_the_shipped_gate_rejects_a_mixed_truth_at_least_at_the_counts_closed_form():
    """The closed form the count rests on is a lower bound on the shipped test: at each of 8 simulated 100-seed pilots'
    bound counts, with their own recorded functionals (`seeds.decay_bound`), the shipped gate rejects the decayed truth
    (the tie in its family at Llama's ratios, 0.5 % relative noise) at least at `seeds.directional_power` of those
    functionals' true gaps less three binomial standard errors (300 draws), and that power reaches POWER in each."""
    r = np.asarray(WIDE_RATIOS)
    law, noise = 2 + 1 / r + 2 * np.sqrt(1 + 1 / r), 0.005
    decayed = law * r ** (-2 * coord.DECAY)
    rng = np.random.default_rng(4)
    draws = 300
    for _ in range(8):
        pilot = law * (1 + noise * rng.standard_normal((100, 6)))
        fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), np.sqrt(pilot), TIE)
        rows = coord.judge([{"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None,
                             "reported": False, "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None,
                             "low_side": [fit]}], 0)
        level = coord.test_level(coord.n_row_tests(rows))
        count, (effect,) = seeds.seed_count(rows, level)
        gaps = _true_gaps(effect["recorded"], decayed, np.diag((noise * decayed) ** 2))
        closed = seeds.directional_power(gaps, count["n"], level)
        rate = _shipped_rate(effect, decayed, fit, count["n"], level, draws, noise, rng)
        assert closed >= coord.POWER and rate >= closed - 3 * math.sqrt(closed * (1 - closed) / draws), (closed, rate)


def test_the_operating_points_mixed_power_is_a_lower_bound_on_its_shipped_rate():
    """`coupled_widths.operating_point` on a mixed row (the tie at Llama's ratios, a 200-seed record): every gate runs
    with the functionals the truth's gaps choose at DECAY (`coupled_widths.mutant_power`), so each mutant's shipped
    rejection rate at 8 seeds is at least its directional power bound there (four binomial standard errors, 60
    draws)."""
    from experiments import coupled_widths

    r = np.asarray(WIDE_RATIOS)
    law, noise = 2 + 1 / r + 2 * np.sqrt(1 + 1 / r), 0.005
    rms = np.sqrt(law * (1 + noise * np.random.default_rng(6).standard_normal((200, 6))))
    fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), rms, TIE)
    row = {"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None, "reported": False,
           "slope": None, "low_side": [fit]}
    record = {"designs": {"registered": {"criteria": [row]}}}
    reps = 60
    (found,) = coupled_widths.operating_point(record, "registered", [], [8], 0, reps)["fits"]
    for d, mutant in found["mutants"].items():
        exact, (rate, _) = mutant["exact"][8], mutant["rate"][8]
        assert exact <= rate + 4 * math.sqrt(max(exact * (1 - exact), 1 / reps) / reps), (d, exact, rate)


def test_the_noncentral_t_and_f_inversions_are_exact():
    """`seeds.nct_cdf` beyond scipy's range is an independent 40-digit quadrature's (Z + nc ≤ t S over Z); its
    inversion `seeds.nct_lower` puts P(T ≥ t) at γ, also at noncentralities scipy loses (√n θ ~ 10⁴), and
    `seeds.ncf_lower` puts P(F ≥ f) at γ, 0 where the central F already reaches γ."""
    def reference(t, df, nc):
        with mp.workdps(40):
            t, df, nc = mp.mpf(t), mp.mpf(df), mp.mpf(nc)
            tail = mp.quad(lambda z: mp.npdf(z) * mp.gammainc(df / 2, df * ((z + nc) / t) ** 2 / 2, mp.inf,
                                                                regularized=True), [-60, -10, 0, 10, 60])
            return float(mp.ncdf(-nc) + tail)

    for t, df, nc in ((4000.0, 1, 5000.0), (5000.0, 6, 5000.0), (9800.0, 30, 10 ** 4), (2.1e4, 1000, 2 * 10 ** 4)):
        assert seeds.nct_cdf(t, df, nc) == pytest.approx(reference(t, df, nc), rel=1e-9, abs=1e-12)
    gamma = 0.0125
    for t, df in ((3.0, 5), (-2.0, 29), (1.5e4, 99)):
        bound = seeds.nct_lower(t, df, gamma)
        assert 1 - seeds.nct_cdf(t, df, bound) == pytest.approx(gamma, rel=1e-8)
    assert seeds.ncf_lower(stats.f.isf(0.5, 2, 10), 2, 10, gamma) == 0.0
    bound = seeds.ncf_lower(40.0, 2, 10, gamma)
    assert stats.ncf.sf(40.0, 2, 10, bound) == pytest.approx(gamma, rel=1e-8) and bound > 0


def _exact_law_pilots(rng, pilots, size, mean, cov):
    """``pilots`` judged one-row pilots of ``size`` seeds of RMS² ~ N(``mean``, ``cov``) at DECAY_RATIOS, each with its
    exact law RMS² = a + b / r (p = 2)."""
    for _ in range(pilots):
        ys = rng.multivariate_normal(mean, cov, size)
        yield coord.judge([_row_at(np.sqrt(ys), coord.low_side(0.0, 2, [0.5], DECAY_RATIOS, np.sqrt(ys)))], 0)


def _row_at(rms, fit):
    """A gate row of ``rms`` (seeds x DECAY_RATIOS) with ``fit``, no slope check."""
    return {"arm": "engine", "quantity": "forward", "tensor": "x", "undetermined": None, "reported": False,
            "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None, "low_side": [fit],
            "rms": {str(round(100 * r)): rms[:, i].tolist() for i, r in enumerate(DECAY_RATIOS)}}


def _coverage_floor(pilots):
    """CONFIDENCE less two binomial standard errors over ``pilots``."""
    return seeds.CONFIDENCE - 2 * math.sqrt(seeds.CONFIDENCE * (1 - seeds.CONFIDENCE) / pilots)


@pytest.mark.parametrize("off", [0.0, 0.7], ids=["on its law", "off its law"])
def test_the_count_bound_covers_an_exact_law_truth(off):
    """Coverage of the count, the gate's power at it computed from the truth (independently of `seeds`: the t-test's
    noncentral t, the lack of fit's noncentral F at the certified threshold): RMS² ~ N(m, Σ) at DECAY_RATIOS, 2 %
    correlated noise, m on the law a + b / r or (``off``) off it along the decayed annihilator, so the decay model's
    λ (of Bᵀ diag(d) y) is (1 − off)² that of its law curve. Over 400 pilots of 20 seeds the count reaches the count
    the truth needs in at least CONFIDENCE less two binomial standard errors of them (no count counts as covered: it
    claims nothing). A bound reading λ off the pilot's law curve (the decay model at the curve, not at the mean: the
    planning reading, `seeds.at_pilot`) covers the truth off its law in none."""
    r = np.asarray(DECAY_RATIOS)
    terms = np.stack([r ** 0, 1 / r], axis=1)
    basis = np.linalg.qr(terms, mode="complete")[0][:, 2:]
    d = r ** (-2 * coord.DECAY)
    law = 1 + 0.5 / r
    mean = law - off * (basis @ (basis.T @ (d * law))) / d
    cov = 0.02 ** 2 * CORRELATION * np.outer(mean, mean)
    level = coord.test_level(1)
    alpha = np.linalg.pinv(terms)[0]
    theta = alpha @ mean / math.sqrt(alpha @ cov @ alpha)
    centre, spread = basis.T @ (d * mean), basis.T @ np.diag(d) @ cov @ np.diag(d) @ basis
    lam = centre @ np.linalg.solve(spread, centre)

    def powered(n):
        crit = float(coord.certified_threshold(level, 2, n) * Fraction(n - 2, 2 * (n - 1))) * (1 + 1e-9)
        return min(stats.nct.sf(stats.t.isf(level, n - 1), n - 1, math.sqrt(n) * theta),
                   stats.ncf.sf(crit, 2, n - 2, n * lam)) >= coord.POWER

    needed = next(n for n in itertools.count(3) if powered(n))
    pilots, covered, counted, curve = 400, 0, 0, 0
    for rows in _exact_law_pilots(np.random.default_rng(1), pilots, 20, mean, cov):
        found = seeds.seed_count(rows, level)[0]
        counted += found is not None
        covered += found is None or found["n"] >= needed
        if off:
            planned = seeds.seed_count(seeds.at_pilot(rows, 20), level)[0]
            curve += planned is None or planned["n"] >= needed
    assert counted >= pilots / 3 and covered / pilots >= _coverage_floor(pilots), (needed, counted, covered)
    assert curve == 0 or not off, curve


def test_the_count_bound_covers_a_mixed_truth():
    """Coverage of a mix's count: RMS² ~ N(1 + 1/r + 1/r², Σ) at DECAY_RATIOS (`_mixed_row`'s law and a tie's family,
    β ≤ 4), 1 % correlated noise; over 400 pilots of 12 seeds, the gate's power at each pilot's count, computed from
    the truth (the t-test's noncentral t, and `seeds.directional_power` at the true gaps of the functionals the pilot
    recorded, `_true_gaps`), reaches POWER in at least CONFIDENCE less two binomial standard errors of them (no count
    counts as covered; a decay left unpowered only where the truth's decayed mean lies in K, `seeds.in_null`); most
    pilots give one."""
    r = np.asarray(DECAY_RATIOS)
    mean = 1 + 1 / r + 1 / r ** 2
    cov = 0.01 ** 2 * CORRELATION * np.outer(mean, mean)
    d = r ** (-2 * coord.DECAY)
    alpha = np.linalg.pinv(np.stack([r ** 0, 1 / r, 1 / r ** 2], axis=1))[0]
    theta = alpha @ mean / math.sqrt(alpha @ cov @ alpha)
    level = coord.test_level(1)
    rng = np.random.default_rng(2)
    truth = coord.low_side(0, 2, [0.5, 1.0], DECAY_RATIOS, np.sqrt(rng.multivariate_normal(mean, cov, 50)), _mix(4.0))
    inside = seeds.in_null(seeds.decayed(truth | {"curve": mean.tolist(), "sigma": cov.tolist()}))     # v = r^0
    pilots, covered, counted = 400, 0, 0
    for _ in range(pilots):
        ys = rng.multivariate_normal(mean, cov, 12)
        rows = coord.judge([_row_at(np.sqrt(ys), coord.low_side(0, 2, [0.5, 1.0], DECAY_RATIOS, np.sqrt(ys),
                                                                _mix(4.0)))], 0)
        found, effects = seeds.seed_count(rows, level)
        if found is None:
            covered += 1
            continue
        counted += 1
        n, (effect,) = found["n"], effects
        power = stats.nct.sf(stats.t.isf(level, n - 1), n - 1, math.sqrt(n) * theta)
        if effect["decay_unpowered"] and not inside:
            continue
        if not effect["decay_unpowered"]:
            gaps = _true_gaps(effect["recorded"], d * mean, np.diag(d) @ cov @ np.diag(d))
            power = min(power, seeds.directional_power(gaps, n, level))
        covered += power >= coord.POWER
    assert counted >= 0.9 * pilots and covered / pilots >= _coverage_floor(pilots), (counted, covered)


@pytest.mark.parametrize("factor, branch", [(2.0, "unpowered"), (0.25, "powered")])
def test_resolution_of_a_mix_is_at_most_its_simulated_rate(factor, branch):
    """`seeds.resolution`'s mix branch is a lower bound: a seven-seed selector of a mixed row at 2 % noise, its family
    bound ``factor`` times `_boundary` (2: the plan's decayed mean inside K's inner wedge, both inner gaps positive,
    resolved as unpowered, a union over the inner normals; 0.25: outside, one K gap positive, resolved as powered,
    Fréchet over the two sides). 300 confidence pilots of 150 seeds, Gaussian at the plan (its law curve, the selector's
    covariance), resolve at least as often as the bound less three binomial standard errors."""
    selector = _decay_runs(np.random.default_rng(0), 7, 0.0, 0.02)
    bound = factor * _boundary(coord.judge([_mixed_row("x", selector, 1.0) | {"slope": None}], 0)[0]["low_side"][0])
    rows = coord.judge([_mixed_row("x", selector, bound) | {"slope": None}], 0)
    fit = rows[0]["low_side"][0]
    _, (k_gaps, _, inner) = seeds.decay_statistics(seeds.at_pilot(rows, 150)[0]["low_side"][0])
    assert bool(min(inner) > 0) == (branch == "unpowered") == bool(max(k_gaps) < 0)
    n, trials = 150, 300
    p = seeds.resolution(rows, n)
    curve, cov = np.asarray(fit["curve"]), np.cov(np.asarray(fit["samples"]), rowvar=False)
    rng = np.random.default_rng(7)
    resolved = 0
    for _ in range(trials):
        pilot = coord.judge([_mixed_row("x", np.sqrt(rng.multivariate_normal(curve, cov, n)), bound) | {"slope": None}],
                            0)
        resolved += not seeds.bounded_effects(pilot)[2]
    assert 0.5 < p <= resolved / trials + 3 * math.sqrt(p * (1 - p) / trials), (p, resolved)


def test_pilot_size_refuses_a_run_that_is_not_a_selector(tmp_path, monkeypatch):
    """`seed_options.py --pilot-size` reads only a selector run (kind "selector" at `coord.selector_seeds`): a
    confidence pilot, or a selector at other seeds, is refused before anything is derived."""
    seeds_ = list(coord.selector_seeds(6))
    assert seed_options.selector_run({"kind": "selector", "seeds": seeds_, "widths": list(range(6))})
    for kind, run in (("pilot", seeds_), ("selector", list(coord.pilot_seeds(6)))):
        path = tmp_path / f"{kind}.json"
        path.write_text(json.dumps({"kind": kind, "seeds": run, "widths": list(range(6))}), encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["seed_options", str(path), "--pilot-size", "--out", str(tmp_path / "x")])
        monkeypatch.setattr(seed_options, "rejudge", lambda *args: pytest.fail("derived a non-selector run"))
        with pytest.raises(SystemExit) as exit_info:
            seed_options.main()
        assert exit_info.value.code == 2


def test_a_near_singular_but_well_posed_row_is_decided_at_the_count():
    """A reviewer's case through fit → count → gate: an exact law a + b / r at Llama's ratios (p = 4) whose lack-of-fit
    noise has covariance s² diag(100 ε, 1, 1, 1) in the residual coordinates (through the map's right inverse; the
    law's own terms carry a's spread). A 400-seed pilot powers it at the fewest seeds, 5. There the residual scatter
    is near singular in floats half the time, which a float rank test refused (the row undetermined); `coord.low_side`
    refuses only what `coord.exact_hotelling` cannot certify, so every one of 300 gates at the count is decided, and
    the correct row passes at least at POWER less three binomial standard errors."""
    r = np.asarray(WIDE_RATIOS)
    law = 1 + 2 / r
    design = coord.low_side(0.0, 2, [0.5], list(WIDE_RATIOS), np.sqrt(law * (1 + 0.01 * np.random.default_rng(
        0).standard_normal((20, 6)))))
    mapping = np.asarray(design["map"])
    right = mapping @ np.linalg.inv(mapping.T @ mapping)       # Mᵀ right = I
    terms = np.stack([r ** 0, 1 / r], axis=1)                  # Mᵀ terms = 0
    scale = np.sqrt([100 * np.finfo(float).eps, 1, 1, 1]) * 1e-3

    def draw(rng, n):
        residual = (rng.standard_normal((n, 4)) * scale) @ right.T
        return np.sqrt(law + residual + 0.01 * rng.standard_normal((n, 2)) @ terms.T)

    def row(rms):
        return {"arm": "engine", "quantity": "forward", "tensor": "x", "undetermined": None, "reported": False,
                "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None,
                "low_side": [coord.low_side(0.0, 2, [0.5], list(WIDE_RATIOS), rms)]}

    rng = np.random.default_rng(3)
    level = coord.test_level(1)
    pilot = coord.judge([row(draw(rng, 400))], 0)
    count = seeds.seed_count(pilot, level)[0]["n"]
    assert count == 5
    gates, passed = 300, 0
    for _ in range(gates):
        (fit,) = row(draw(rng, count))["low_side"]
        assert "unidentifiable" not in fit, fit["unidentifiable"]
        passed += coord.fit_passes(fit, level)
    assert passed / gates >= coord.POWER - 3 * math.sqrt(coord.POWER * (1 - coord.POWER) / gates)


def test_the_operating_points_predictions_use_the_gates_recorded_functionals():
    """`coupled_widths.operating_point` runs every simulated gate with the record the truth gives at DECAY; where the
    best K candidate differs at another mutant (a law curve whose decayed mean crosses the wedge's axis between
    decays), each prediction (``exact``) is `coupled_widths.mutant_power` with that record, not with the mutant's own
    choice, which would predict a different power."""
    from experiments import coupled_widths

    r = np.asarray(WIDE_RATIOS)
    law = 2 + 1 / r + 2 * np.sqrt(1 + 1 / r)
    rms = np.sqrt(law * (1 + 0.005 * np.random.default_rng(6).standard_normal((200, 6))))
    fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), rms, TIE)
    curve = np.stack([r ** -k for k in range(5)], axis=1) @ np.random.default_rng(0).normal(0, 1, 5)
    fit["curve"] = (curve - curve.min() + 1).tolist()
    row = {"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None, "reported": False,
           "slope": None, "low_side": [fit]}
    (found,) = coupled_widths.operating_point({"designs": {"registered": {"criteria": [row]}}}, "registered", [], [8],
                                              0, 10)["fits"]
    level = coord.test_level(1)
    recorded = coupled_widths.mutant_power(fit, coord.DECAY, len(fit["centre"]) + 1, level)[1]
    own = {d: coupled_widths.mutant_power(fit, d, 8, level)[1] for d in coupled_widths.MUTANTS}
    changed = [d for d in coupled_widths.MUTANTS if own[d]["functionals"] != recorded["functionals"]]
    assert changed
    for d in changed:
        assert found["mutants"][d]["exact"][8] == coupled_widths.mutant_power(fit, d, 8, level, recorded)[0]
        assert found["mutants"][d]["exact"][8] != coupled_widths.mutant_power(fit, d, 8, level)[0]
