import itertools
import json
import math

import numpy as np
import pytest
from scipy import stats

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
            "low_side": [coord.low_side(0.0, 2, [1.0], RATIOS, seeds)]}


def _rows(rng, count, quantities=("x", "y"), noise=NOISE):
    """A judged gate run at ``count`` seeds: one row per quantity."""
    return coord.judge([_row(q, _rms(rng, count, noise)) for q in quantities], 0)


QUIET = NOISE / 10    # a pilot that resolves the close ratios' decay: its confidence bound is finite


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
    rng = np.random.default_rng(1)
    pilot = _rows(rng, 2000)
    n, effects = _count(pilot)
    true = coord.low_side(0.0, 2, [1.0], RATIOS, _rms(rng, 20000))
    level = coord.test_level(coord.n_row_tests(pilot))
    spread = true["se"] * math.sqrt(true["df"] + 1)
    t_count = _t_count(true["a"], spread, level)
    assert 5 <= t_count <= 10 and n >= t_count
    for count in (t_count, t_count - 1):
        runs = 1500
        passes = [fit["t"] >= fit["threshold"] for _ in range(runs) for row in _rows(rng, count)
                  for fit in row["low_side"]]
        p = seeds.power(true["a"], spread, count, level)
        assert abs(np.mean(passes) - p) <= _bound(p, len(passes))


DECAY_RATIOS = (1.0, 2.0, 4.0, 8.0)    # wide ratios, so the decay shows; drop 1/2: RMS^2 = a + b / r, p = 2
CORRELATION = 0.5 * np.eye(len(DECAY_RATIOS)) + 0.5    # widths sharing a seed's data stream


def _scale(rms):
    """The `coord.low_side` scale of a pilot's per-seed RMS (seeds x widths), RMS^2 laws."""
    return {"mean": (np.asarray(rms) ** 2).mean(axis=0).tolist()}


def _decay_runs(rng, n, decay, noise=0.05):
    """``n`` seeds of RMS on RMS^2 = a + b / r times r^-decay, multiplicative Gaussian noise on RMS^2 correlated
    across widths (CORRELATION)."""
    law = (LAW_A + LAW_B / np.asarray(DECAY_RATIOS)) * np.asarray(DECAY_RATIOS) ** (-2 * decay)
    noise = rng.multivariate_normal(np.zeros(len(law)), noise ** 2 * CORRELATION, size=n)
    return np.sqrt(law * (1 + noise))


@pytest.mark.parametrize("count", [3, 4, 6])
def test_decay_power_matches_the_noncentral_hotelling_law_and_the_gates_rate(count):
    """At an exact law (null set {0}) `seeds.decay_power`'s draws of (z̄, S) reproduce Hotelling's noncentral law,
    (n − p) T² / (p (n − 1)) ~ F(p, n − p, n μᵀΣ_z⁻¹μ) (`seeds.decayed`), and the gate's own rate (`coord.low_side` on
    RMS drawn around the decayed curve at the pilot's correlated covariance, normalised by a pilot of
    `coord.pilot_seeds` seeds drawn there too), each within four Monte Carlo standard errors. A 2000-seed pilot: this tests the formula, not the 3-seed plug-in. p = 2: 3 seeds (the pilot's count, one
    denominator df) are the fewest the test runs at, with little power; 4 and 6 sit mid-curve."""
    rng = np.random.default_rng(4)
    fit = coord.low_side(0.0, 2, [0.5], DECAY_RATIOS, _decay_runs(rng, 2000, 0.0))
    level = 0.01
    p = seeds.decay_power(seeds.decayed(fit), count, level)
    assert (0.1 < p < 0.95) if count > 3 else (level < p < 0.1)
    _, mu, cov, _ = seeds.decayed(fit)
    df = (fit["p"], count - fit["p"])
    threshold = coord.lack_of_fit_threshold(level, fit["p"], count) * df[1] / (fit["p"] * (count - 1))
    exact = float(stats.ncf.sf(threshold, *df, count * mu @ np.linalg.solve(cov, mu)))
    assert abs(p - exact) <= _bound(exact, seeds.DRAWS)
    trials = 4000
    fails = 0
    for _ in range(trials):
        pilot = _decay_runs(rng, len(coord.pilot_seeds(len(DECAY_RATIOS))), coord.DECAY)
        f = coord.low_side(0.0, 2, [0.5], DECAY_RATIOS, _decay_runs(rng, count, coord.DECAY), None, _scale(pilot))
        fails += coord.lack_of_fit(f, level)["D2_rejects"]
    assert abs(fails / trials - p) <= 4 * math.sqrt(p * (1 - p) * (1 / trials + 1 / seeds.DRAWS))


def test_seed_count_is_minimal_in_both_powers_and_uses_the_gates_level():
    rng = np.random.default_rng(2)
    rows = _rows(rng, 30)
    rows[1] = _row("y", _rms(rng, 30, 0.08))
    coord.judge(rows, 0)
    level = coord.test_level(coord.n_row_tests(rows))
    found, effects = seeds.seed_count(rows, level, confidence=None)
    n = found["n"]
    assert n > 2

    def both(row, count):
        f = row["low_side"][0]
        return (seeds.power(f["a"], f["se"] * math.sqrt(f["df"] + 1), count, level),
                seeds.decay_power(seeds.decayed(f), count, level))

    def lowest(count):
        return min(min(both(row, count)) for row in rows)

    for end, target in zip(found["band"], (coord.POWER - 2 * found["se"], coord.POWER + 2 * found["se"])):
        assert lowest(end) >= target > lowest(end - 1)    # the band: the smallest power's crossings of POWER -+ 2 se

    assert min(min(both(row, n)) for row in rows) >= coord.POWER > min(min(both(row, n - 1)) for row in rows)
    assert [(e["power"], e["decay_power"]) for e in effects] == [both(row, n) for row in rows]
    assert [e["power_below"] for e in effects] == [min(both(row, n - 1)) for row in rows]


def test_refuses_a_law_curve_not_positive_and_leaves_a_law_carrying_the_decay_unpowered():
    """A row whose pilot law curve is not positive at every width gives no count, naming the row. A law carrying the
    n^-DECAY decay itself (a term r^(power (e - DECAY)): μ = 0, in every null set) is the unpowered case
    (`seeds.in_null`): the row keeps its t-test and sets no decay power."""
    rng = np.random.default_rng(5)
    rows = _rows(rng, 30)
    rows[0]["low_side"][0]["curve"] = [1.0, 0.5, -0.1, 0.2]
    n, reasons = _count(rows)
    assert n is None and reasons == [f"engine forward x: its law curve times n^-{coord.DECAY} is not positive and finite"]
    fit = rows[1]["low_side"][0]
    fit["exponents"] = [0.0, -2 * coord.DECAY]
    fit["curve"] = [1.0] * len(RATIOS)
    assert np.abs(seeds.decayed(fit)[1]).max() < 1e-12
    rows[0] = _rows(rng, 30)[0]
    n, effects = _count(rows)
    assert n is not None and effects[1]["decay_unpowered"] is True and effects[1]["decay_power"] is None


def test_refuses_a_pilot_covariance_singular_on_the_lack_of_fit_residuals():
    """A pilot covariance with no variance along Q (here: zero) cannot power the decay: no count, naming the row."""
    rows = _rows(np.random.default_rng(5), 30)
    rows[0]["low_side"][0]["sigma"] = np.zeros((len(RATIOS), len(RATIOS))).tolist()
    n, reasons = _count(rows)
    assert n is None and reasons == ["engine forward x: the pilot's covariance is singular on the lack-of-fit coordinates"]


def _mix(bound):
    """A tie's null family in `coord.mix_atoms`' format (rate 1: u = 1 / r; atoms (1 + beta u)^(1/2) and 1 + beta u,
    beta ≤ ``bound``, beside the constant)."""
    return {"rate": "1", "atoms": [["0", None], ["1/2", bound], ["1", bound]]}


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
    """A mixed row whose null set K (`coord.mix_atoms`, `seeds.decayed`) holds its decayed mean μ cannot be shown free
    of a slow decay (the test holds its level there at every count): it is flagged (`seeds.in_null`) and sets no decay
    power, while its t-test still sets the count; the count is the other row's and its own t-test's (the bound twice
    the one where K starts to hold μ, `_boundary`). A quarter of it leaves μ outside K: a decay power at the count, and a distance below the exact law's (K = {0}: the
    constant atom is the law's leading term, so K holds the amplitude axis). Its covariance is cut 100-fold (counts
    within `seeds.CAP`)."""
    rng = np.random.default_rng(3)
    rows = coord.judge([_mixed_row("x", _decay_runs(rng, 30, 0.0), 1.0), _row("y", _rms(rng, 30))], 0)
    for row in rows:
        row["low_side"][0]["sigma"] = (0.01 * np.asarray(row["low_side"][0]["sigma"])).tolist()
    boundary = _boundary(rows[0]["low_side"][0])
    rows[0]["low_side"][0] = fit = _with_bound(rows[0]["low_side"][0], 2 * boundary)
    n, effects = _count(rows)
    flagged, other = effects
    assert flagged["decay_unpowered"] is True and flagged["decay_distance"] == 0 and flagged["decay_power"] is None
    assert other["decay_unpowered"] is False and other["decay_power"] >= coord.POWER
    level = coord.test_level(coord.n_row_tests(rows))

    def met(k):
        return min(seeds.power(flagged["a"], flagged["spread"], k, level), seeds.power(other["a"], other["spread"], k,
                   level), seeds.decay_power(seeds.decayed(rows[1]["low_side"][0]), k, level)) >= coord.POWER

    assert met(n) and not met(n - 1)
    rows[0]["low_side"][0] = fit = _with_bound(fit, boundary / 4)
    outside, (mixed, _) = _count(rows)
    assert mixed["decay_unpowered"] is False and mixed["decay_power"] >= coord.POWER and outside >= n
    exact = {key: value for key, value in fit.items() if key not in ("mix", "map", "samples")}
    _, mu, cov, _ = seeds.decayed(exact)
    assert 0 < mixed["decay_distance"] < mu @ np.linalg.solve(cov, mu)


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


def test_a_tiny_effect_gets_a_large_minimal_count_quickly_and_none_past_the_cap():
    """a / spread = 0.01 needs about 1.5·10⁵ seeds; 0.0003, about 1.7·10⁸, past `seeds.CAP`: no count, said so."""
    rows = _rows(np.random.default_rng(3), 30)
    for row in rows:    # the decay's own count, at these close ratios, would exceed the t's
        row["low_side"][0]["sigma"] = (1e-4 * np.asarray(row["low_side"][0]["sigma"])).tolist()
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
    unidentifiable = coord.low_side(0.0, 2, [1.0], RATIOS[:2], _rms(rng, 30))["unidentifiable"]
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
    expected = seeds.conformance_count(record, level)[0]
    assert code == 0 and count["conformance_seeds"] == expected and count["seeds"] == seeds.seed_count(rows, level)[0]["n"]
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


def _option_rows():
    """Two rows whose counts sit well within `seeds.CAP`."""
    return _rows(np.random.default_rng(2), 30, noise=QUIET)


def test_seed_options_registered_split_is_seed_count_and_its_levels_split_the_family():
    rows = _option_rows()
    checks = [_pilot_check("c", 0.2), _pilot_check("d", 0.1)]
    row_tests = coord.n_row_tests(rows)
    assert row_tests == 4      # two slope checks, two low-side fits
    conformance = _record(checks, fits=row_tests)
    found = seed_options.option(rows, conformance, 1.0, 1.0)
    level = coord.test_level(row_tests + conformance["tests"])
    assert found["level"] == level
    assert found["count"] == seeds.seed_count(rows, level)[0]
    assert found["conformance"] == seeds.conformance_count(conformance, level)[0]
    whole = coord.ERROR_RATE / len(coord.ARCHS)
    split = seed_options.option(rows, conformance, 0.9, 1.0)
    assert split["level"] == pytest.approx(0.9 * whole / row_tests)
    assert split["count"]["n"] < found["count"]["n"]    # a larger low-side level: fewer seeds
    assert split["conformance"] == seeds.conformance_count(conformance, 0.1 * whole / conformance["tests"])[0]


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


def test_seed_options_plug_in_takes_sigma_and_spread_with_their_df_and_keeps_the_law_and_effect():
    rows = _option_rows()
    other = _rows(np.random.default_rng(9), 60)
    found = seed_options.plug_in(rows, {"designs": {"registered": {"criteria": other}}}, "registered")
    for row, source, new in zip(rows, other, found):
        fit, theirs, mine = row["low_side"][0], source["low_side"][0], new["low_side"][0]
        assert mine["sigma"] == theirs["sigma"] and (mine["a"], mine["curve"]) == (fit["a"], fit["curve"])
        assert (mine["sigma_df"], mine["df"]) == (59, 29)
        assert mine["se"] * math.sqrt(fit["df"] + 1) == pytest.approx(theirs["se"] * math.sqrt(theirs["df"] + 1))


def test_seed_options_names_a_binding_slope_and_scales_its_noise():
    """A slope spread so wide that its margin needs more seeds than any fit: it binds at its spread's upper bound
    (`seeds.upper_spread`, the pilot's 29 df), and variance x1/4 cuts the count about four-fold (the slope's standard
    error scaled with the noise)."""
    rows = _option_rows()
    rows[0]["slope"]["se"] = 40.0 / math.sqrt(30)
    full = seed_options.option(rows, None, 1.0, 1.0)
    n = full["count"]["n"]
    assert full["binding"] == "engine forward x slope"
    spread = seeds.upper_spread(40.0, 29, 1 - seeds.CONFIDENCE)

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


def test_the_bound_powers_each_test_at_its_least_favourable_plug_ins():
    """The bound's count is at least the plug-in count; each effect is powered at a's lower bound over its spread's
    upper bound (γ/2 each) and at the decayed row's distance bound (q / m)(d − t sd / √n)², t at γ/4 (K = {0}: one
    gap, the distance, two-sided at γ/2), sd `seeds.curve_spread` of it and q the χ²_{m − p + 1} quantile at γ/2; each
    slope at its spread's upper bound."""
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    level = coord.test_level(coord.n_row_tests(rows))
    found, effects = seeds.seed_count(rows, level)
    plugged, plain = seeds.seed_count(rows, level, confidence=None)
    assert found["n"] > plugged["n"]
    gamma, n = 1 - seeds.CONFIDENCE, 30
    for e, row in zip(effects, rows, strict=True):
        fit = row["low_side"][0]
        t = stats.t.isf(gamma / 2, n - 1)
        assert e["bound"]["a"] == pytest.approx(e["a"] - t * e["spread"] / math.sqrt(n))
        upper = e["spread"] * math.sqrt((n - 1) / stats.chi2.ppf(gamma / 2, n - 1))
        assert e["bound"]["spread"] == pytest.approx(upper)
        (c,) = seeds.directions(fit)[2]
        sd = seeds.curve_spread(lambda relative: seeds.gap(c, fit, relative), fit)
        distance = math.sqrt(e["decay_distance"]) - stats.t.isf(gamma / 4, n - 1) * sd / math.sqrt(n)
        q = stats.chi2.ppf(gamma / 2, n - 1 - fit["p"] + 1)
        assert e["bound"]["decay_distance"] == pytest.approx(q / (n - 1) * distance ** 2, rel=1e-6)
    spread = coord.slope_check(rows[0]).se * math.sqrt(n)
    assert found["slope_spreads"][0] == pytest.approx(seeds.upper_spread(spread, n - 1, gamma))
    assert all(p["bound"]["decay_distance"] == p["decay_distance"] for p in plain)


def test_the_bound_scales_sigma_by_the_chi_square_of_its_directions_dependence_on_s():
    """`seeds.bounded`'s Σ scale: a mix's two recorded functionals come from the seed means alone (`seeds.directions`,
    k = 1), each gap's lower end (ĝ − t_m(1 − γ/(4G)) sd / √n, G = 4: two facets, two sides) scaled by
    √(χ²_m(γ/4) / m), the two χ² events Bonferroni'd within γ/2; the exact law's one Σ_z⁻¹μ from the pilot's S (k =
    Z's dimension, here p = 2), Σ_z scaled by m / χ²_{m − k + 1}(γ/2)."""
    rng = np.random.default_rng(17)
    gamma = 1 - seeds.CONFIDENCE
    for row, k in ((_mixed_row("x", _decay_runs(rng, 200, 0.0, 0.002), 0.5), 1),
                   (_row("y", _decay_runs(rng, 200, 0.0, 0.002)) | {"low_side": [coord.low_side(
                       0.0, 2, [0.5], DECAY_RATIOS, _decay_runs(rng, 200, 0.0, 0.002))]}, 2)):
        fit = row["low_side"][0]
        found_directions = seeds.directions(fit)
        assert found_directions[3] == k
        effect = {"arm": "engine", "quantity": "forward", "tensor": row["tensor"], "a": fit["a"],
                  "spread": fit["se"] * math.sqrt(fit["df"] + 1), "fit": fit, "directions": found_directions}
        found, why = seeds.bounded(effect, gamma)
        assert why is None
        m, n = fit["sigma_df"], fit["df"] + 1
        if k == 1:
            t = stats.t.isf(gamma / 16, m)
            expected = [(seeds.gap(c, fit) - t * seeds.curve_spread(lambda rel, c=c: seeds.gap(c, fit, rel), fit)
                         / math.sqrt(n)) * math.sqrt(stats.chi2.ppf(gamma / 4, m) / m) for c in found_directions[2]]
            assert found["gaps"] == pytest.approx(expected, rel=1e-9) and found["decay"] is None
        else:
            expected = np.asarray(seeds.decayed(fit)[2]) * m / stats.chi2.ppf(gamma / 2, m - k + 1)
            assert np.asarray(found["decay"][2]) == pytest.approx(expected, rel=1e-12) and "gaps" not in found


def test_a_pilot_too_small_to_resolve_the_decay_gives_no_bound_and_the_pilot_that_would():
    """At the close ratios' full noise the decayed row's distance to K is within t sd / √n of 0 (t at γ/4): no count
    bounds it, each such row named with the pilot size at which its estimates would (`seeds.pilot_needed`); the
    plug-in count exists."""
    rows = _rows(np.random.default_rng(5), 30)
    assert _count(rows)[0] is not None
    n, reasons = _count(rows, seeds.CONFIDENCE)
    assert n is None and [r.split(":")[0] for r in reasons] == ["engine forward x", "engine forward y"]
    for row, reason in zip(rows, reasons):
        fit = row["low_side"][0]
        _, (effect,) = _count([{**row, "slope": None}])
        centre = math.sqrt(effect["decay_distance"])
        (c,) = seeds.directions(fit)[2]
        sd = seeds.curve_spread(lambda relative: seeds.gap(c, fit, relative), fit)
        needed = seeds.pilot_needed(centre, sd, (1 - seeds.CONFIDENCE) / 4)
        assert needed > 30 and reason.endswith(f"a pilot of {needed} seeds resolves it")

        def bounds(k):
            return stats.t.isf((1 - seeds.CONFIDENCE) / 4, k - 1) * sd / math.sqrt(k) < centre

        assert bounds(needed) and not bounds(needed - 1)


def _straddling():
    """A one-row pilot at `coord.pilot_seeds`' size whose decayed row's region straddles K."""
    return [{**row, "slope": None} for row in _rows(np.random.default_rng(5), len(coord.pilot_seeds(len(RATIOS))),
                                                     quantities=("x",))]


def test_a_row_straddling_at_the_small_pilot_is_resolved_by_the_pilot_size_it_names():
    """`coord.PILOT_SIZES`' rule: a decayed row straddling K at `coord.pilot_seeds`' size names the pilot of
    `seeds.pilot_needed` seeds; its estimates from a pilot of that size bound it, one seed short they still straddle
    (K = {0}: its gap does not move with the pilot). At the named size the gap's lower end is about 0, so its count
    is far above one from a pilot four times larger, which is finite and above the plug-in."""
    rows = _straddling()
    small = len(rows[0]["rms"]["100"])
    n, (reason,) = _count(rows, seeds.CONFIDENCE)
    assert n is None and "straddles its null set's boundary" in reason
    needed = int(reason.rsplit("a pilot of ", 1)[1].split()[0])
    assert needed > small
    _, short = _count(seeds.at_pilot(rows, needed - 1), seeds.CONFIDENCE)
    assert ["straddles" in r for r in short] == [True]
    at_needed, found = _count(seeds.at_pilot(rows, needed), seeds.CONFIDENCE)
    assert at_needed is not None or not any("straddles" in r for r in found)
    larger = _count(seeds.at_pilot(rows, 4 * needed), seeds.CONFIDENCE)[0]
    assert _count(rows)[0] < larger < (seeds.CAP if at_needed is None else at_needed)


def test_the_expected_count_at_the_pilots_own_size_is_its_count():
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    level = coord.test_level(coord.n_row_tests(rows))
    found = seeds.seed_count(rows, level)
    assert found[0] is not None and seeds.expected_count(rows, level, 30) == found


def test_the_pilot_size_minimises_pilot_plus_count():
    """Slope checks alone (cheap counts, spreads 0.5 and 0.25 from 4 seeds): `seeds.pilot_size` from 4 seeds finds the
    smallest of the least totals n + `seeds.expected_count`, every size from 4 to where n alone reaches it evaluated."""
    rows = [{**_row(q, _rms(np.random.default_rng(1), 4)), "low_side": [], "slope": {"se": spread / 2, "seeds": 4}}
            for q, spread in (("x", 0.5), ("y", 0.25))]
    level = coord.test_level(coord.n_row_tests(rows))
    coord.judge_at(rows, level)
    found = seeds.pilot_size(rows, level, 4, draws=400)
    totals = {}
    for n in itertools.takewhile(lambda n: n < min(totals.values(), default=math.inf), itertools.count(4)):
        totals[n] = n + seeds.expected_count(rows, level, n, 400)[0]["n"]
    best = min(totals, key=lambda n: (totals[n], n))
    assert best > found["grid"][1] and found["n"] == best and found["first"] == 4
    assert found["count"]["n"] == totals[best] - best and found["totals"][best] == totals[best]
    assert not set(found["totals"]) <= set(found["grid"])     # the integer search refined the grid


def test_the_pilot_size_skips_the_sizes_leaving_a_region_straddling():
    """`seeds.pilot_size` scans from the size the straddling row names (`seeds.pilot_needed`; one seed short it still
    straddles, `test_a_row_straddling_at_the_small_pilot_is_resolved_by_the_pilot_size_it_names`): no smaller size is
    evaluated; that size's count is beyond CAP, and the minimiser has one."""
    rows = _straddling()
    (reason,) = _count(rows, seeds.CONFIDENCE)[1]
    needed = int(reason.rsplit("a pilot of ", 1)[1].split()[0])
    level = coord.test_level(coord.n_row_tests(rows))
    found = seeds.pilot_size(rows, level, len(rows[0]["rms"]["100"]), draws=400)
    assert found["first"] == needed == found["grid"][0] == min(found["totals"]) and found["totals"][needed] is None
    assert found["totals"][found["n"]] == found["n"] + found["count"]["n"] == min(
        t for t in found["totals"].values() if t is not None)


def test_an_effect_whose_lower_bound_is_not_positive_gives_no_bound():
    rows = _rows(np.random.default_rng(5), 30, noise=QUIET)
    fit = rows[0]["low_side"][0]
    spread = fit["se"] * math.sqrt(fit["df"] + 1)
    fit["a"] = 0.5 * stats.t.isf((1 - seeds.CONFIDENCE) / 2, 29) * spread / math.sqrt(30)
    assert _count(rows)[0] is not None
    n, (reason,) = _count(rows, seeds.CONFIDENCE)
    needed = seeds.pilot_needed(fit["a"], spread, (1 - seeds.CONFIDENCE) / 2)
    assert n is None and reason.startswith("engine forward x: a's lower confidence bound")
    assert reason.endswith(f"a pilot of {needed} seeds bounds it") and needed > 30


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

    def recording(gated, draw, pilot, level, n, reps, decay_tested, memo):
        simulated.append(n)
        return rates(gated, draw, pilot, level, n, reps, decay_tested, memo)

    monkeypatch.setattr(seed_options, "gate_rates", recording)
    found = seed_options.coverage(coord.judge([row], 0), 0, 4, 5, np.random.default_rng(16), 100, draws=200, cap=64)
    assert found["truth"] is not None and found["truth"]["n"] >= 3 and min(simulated) == simulated[0] == 3
    assert len(found["bound"]) == 5 and len(found["reasons"]) == found["bound"].count(None)
    assert all(reason.startswith("engine forward x") for reason in found["reasons"])
    assert coord.low_side(0, 2, [0.5, 1.0], DECAY_RATIOS, rms[:2], _mix(4.0))["unidentifiable"].endswith(
        "2 seeds leave the covariance of the 2 lack-of-fit coordinates singular")


def test_the_bound_covers_the_true_count_and_the_plug_in_does_not():
    """`seed_options.coverage` on a synthetic truth (two rows of the close ratios' law, 64 seeds of noise QUIET / 10,
    put on the law): the truth's count is the shipped gate's (`seed_options.gate_rates`, every rate at least POWER),
    every rate there at least POWER; over 200 simulated 32-seed pilots, each
    bound finite (so coverage is not carried by undetermined bounds), the bound reaches the truth's count at least
    CONFIDENCE less four binomial standard errors of the time; the plug-in count, below that (the check can fire)."""
    truth = _rows(np.random.default_rng(11), 64, noise=QUIET / 10)
    pilots, reps = 200, 400
    found = seed_options.coverage(truth, 0, 32, pilots, np.random.default_rng(12), reps, draws=1000)
    true = found["truth"]["n"]
    assert min(found["rates"].values()) >= coord.POWER and found["unpowered"]["truth"] == []
    floor = seeds.CONFIDENCE - _bound(seeds.CONFIDENCE, pilots)
    assert None not in found["bound"] + found["plug_in"]
    assert np.mean([n >= true for n in found["bound"]]) >= floor
    assert np.mean([n >= true for n in found["plug_in"]]) < floor
    assert all(b >= p for b, p in zip(found["bound"], found["plug_in"], strict=True))


def test_a_covariance_from_another_record_keeps_its_own_df_in_the_pilot_size():
    """Σ and the spreads at 40 df from another record (``sigma_external``, as `seed_options.plug_in` marks them): the
    bound and the pilot size it names use t_40, not the pilot's own n − 1, since a larger pilot leaves the other
    record's df where they are."""
    rows = _rows(np.random.default_rng(5), 30)
    for row in rows:
        row["low_side"][0] |= {"sigma_df": 40, "sigma_external": True}
    n, reasons = _count(rows, seeds.CONFIDENCE)
    assert n is None and len(reasons) == 2
    for row, reason in zip(rows, reasons):
        fit = row["low_side"][0]
        _, (effect,) = _count([{**row, "slope": None}])
        centre = math.sqrt(effect["decay_distance"])
        (c,) = seeds.directions(fit)[2]
        sd = seeds.curve_spread(lambda relative: seeds.gap(c, fit, relative), fit)
        needed = seeds.pilot_needed(centre, sd, (1 - seeds.CONFIDENCE) / 4, 40)
        assert needed != seeds.pilot_needed(centre, sd, (1 - seeds.CONFIDENCE) / 4)
        assert reason.endswith(f"a pilot of {needed} seeds resolves it")


def test_a_pilot_classing_the_decay_inside_k_still_bounds_it():
    """The review's counterexample to a classification shortcut: a mixed row at 2 % noise whose family bound (0.998
    of `_boundary` at the true law) leaves the true decayed mean just outside K, so no count within `seeds.CAP` powers
    its decay (a 20000-seed pilot's covariance on the true law). Six-seed pilots often see it inside K (`seeds.in_null`
    of their decayed mean, which the plug-in reads as unpowered); the bound exempts a decay only where its whole
    confidence region lies in K, so it gives a finite count in at most 1 − CONFIDENCE of pilots (four binomial
    standard errors)."""
    rng = np.random.default_rng(14)
    truth = coord.judge([_mixed_row("x", _decay_runs(rng, 20000, 0.0, 0.02), 1.0)], 0)
    truth[0]["low_side"][0]["curve"] = (LAW_A + LAW_B / np.asarray(DECAY_RATIOS)).tolist()
    bound = 0.998 * _boundary(truth[0]["low_side"][0])
    truth[0]["low_side"][0] = _with_bound(truth[0]["low_side"][0], bound)
    assert not seeds.in_null(seeds.decayed(truth[0]["low_side"][0])) and _count(truth)[0] is None
    pilots = 100
    inside, finite = 0, 0
    for _ in range(pilots):
        sample = coord.judge([_mixed_row("x", _decay_runs(rng, 6, 0.0, 0.02), bound)], 0)
        inside += seeds.in_null(seeds.decayed(sample[0]["low_side"][0]))
        finite += _count(sample, seeds.CONFIDENCE)[0] is not None
    assert inside / pilots > 0.2
    assert finite / pilots <= 1 - seeds.CONFIDENCE + _bound(1 - seeds.CONFIDENCE, pilots)


def test_resizing_a_pilot_never_changes_an_external_covariances_df():
    """A Σ and a spread of a from another record (`seed_options.plug_in`) keep that record's df through
    `seeds.at_pilot` at any size, even where it equals the pilot's own (two six-seed records: the review's case);
    the pilot's own Σ takes the new size's."""
    rows = _rows(np.random.default_rng(5), 6)
    other = _rows(np.random.default_rng(9), 6)
    found = seed_options.plug_in(rows, {"designs": {"registered": {"criteria": other}}}, "registered")
    for n in (24, 2313):
        assert [fit["sigma_df"] for row in seeds.at_pilot(found, n) for fit in row["low_side"]] == [5, 5]
        assert [fit["sigma_df"] for row in seeds.at_pilot(rows, n) for fit in row["low_side"]] == [n - 1, n - 1]


WIDE_RATIOS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)    # Llama's registered width ratios
TIE = {"rate": "1", "atoms": [["0", None], ["1/2", 4.0], ["1", 4.0]]}    # a tie's family: 1, √(1 + β / r), 1 + β / r


def _shipped_rate(effect, mean, fit, seeds_, level, draws, noise, rng):
    """The rate at which the shipped lack-of-fit test (`coord.low_side` normalised by ``effect``'s recorded scale,
    `coord.lack_of_fit`) rejects ``seeds_`` seeds of RMS² ``mean`` with independent relative noise ``noise``."""
    e, drops = coord.law_arguments(fit)
    hits = 0
    for _ in range(draws):
        ys = mean * (1 + noise * rng.standard_normal((seeds_, len(mean))))
        gate = coord.low_side(e, 2, drops, fit["ratios"], np.sqrt(ys), fit["mix"], effect["scale"])
        hits += coord.lack_of_fit(gate, level)["D2_rejects"]
    return hits / draws


def test_the_plug_in_count_powers_the_shipped_certified_gate():
    """The review's reproduction: Llama's six ratios, a tie's family (β ≤ 4), pilot law RMS² = a + 1/r (a =
    0.0701...), relative noise 10⁻¹⁰, where the numerical cone's power was 1 and the plug-in count 3 while the shipped
    test never rejected. Now the plug-in gives no count, naming the row undetectable along its recorded functionals:
    the K side's gap is negative (the decayed mean lies within the cone's certification margin), and the shipped test,
    with those functionals, rejects none of 20 draws at 3 seeds."""
    a, r = 0.07012535728523084, np.asarray(WIDE_RATIOS)
    law, noise = a + 1 / r, 1e-10
    rng = np.random.default_rng(0)
    pilot = law * (1 + noise * rng.standard_normal((len(coord.pilot_seeds(6)), 6)))
    fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), np.sqrt(pilot), TIE)
    rows = coord.judge([{"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None, "reported": False,
                         "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None, "low_side": [fit]}], 0)
    level = coord.test_level(coord.n_row_tests(rows))
    count, (reason,) = seeds.seed_count(rows, level, confidence=None)
    assert count is None and reason.startswith("engine delta x: its decayed row is undetectable along the recorded")
    (effect,), _, _ = seeds.bounded_effects(rows, None)
    assert min(effect["bound"]["gaps"]) < 0
    assert _shipped_rate(effect, law * r ** (-2 * coord.DECAY), fit, 3, level, 20, noise, rng) == 0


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
    weights = seeds.directions(fit)[4]
    scale = seeds.count_scale(fit, weights)
    edited = {**scale, "functionals": [["1", "0"], ["1", "0"]]}
    e, drops = coord.law_arguments(fit)
    level, draws, hits = coord.test_level(1), 200, 0
    for _ in range(draws):
        ys = law * (1 + 0.005 * rng.standard_normal((20, 6)))
        found = coord.lack_of_fit(coord.low_side(e, 2, drops, fit["ratios"], np.sqrt(ys), fit["mix"], edited), level)
        assert found["D2_reading"] != "certified lower bound, the count's functionals"
        hits += found["D2_rejects"]
    assert hits / draws <= level + 4 * math.sqrt(level * (1 - level) / draws)
    assert coord.recorded_polar({**fit, "functionals": scale["functionals"]})
    assert not coord.recorded_polar({**fit, "functionals": edited["functionals"]})


def test_the_bound_count_covers_the_shipped_gates_power_on_a_mixed_truth():
    """95 % coverage on a mixed truth (the tie in its family at Llama's ratios, 0.5 % relative noise): each of 20
    simulated 100-seed pilots gives its bound count with its own recorded functionals (`seeds.count_scale`), and the
    shipped gate, with those functionals, rejects the truth times n^-DECAY at that count at least at POWER less two
    binomial standard errors (60 draws) in all but two of the pilots giving a count (95 % of 20, less one for the
    simulation's error); at least 15 give one."""
    r = np.asarray(WIDE_RATIOS)
    law, noise = 2 + 1 / r + 2 * np.sqrt(1 + 1 / r), 0.005
    rng = np.random.default_rng(4)
    draws, covered, finite = 60, 0, 0
    floor = coord.POWER - 2 * math.sqrt(coord.POWER * (1 - coord.POWER) / draws)
    for _ in range(20):
        pilot = law * (1 + noise * rng.standard_normal((100, 6)))
        fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), np.sqrt(pilot), TIE)
        rows = coord.judge([{"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None,
                             "reported": False, "direction": None, "measured": 0.0, "predicted": 0.0, "slope": None,
                             "low_side": [fit]}], 0)
        level = coord.test_level(coord.n_row_tests(rows))
        count, effects = seeds.seed_count(rows, level)
        if count is None:
            continue
        finite += 1
        covered += _shipped_rate(effects[0], law * r ** (-2 * coord.DECAY), fit, count["n"], level, draws, noise,
                                 rng) >= floor
    assert finite >= 15 and covered >= finite - 2, (finite, covered)


def test_the_operating_points_mixed_power_is_a_lower_bound_on_its_shipped_rate():
    """`coupled_widths.operating_point` on a mixed row (the tie at Llama's ratios, a 200-seed record): every gate runs
    with the fit's recorded functionals (`seeds.count_scale` at DECAY), so each mutant's shipped rejection rate at 8
    seeds is at least its directional power bound there (four binomial standard errors, 60 draws)."""
    from experiments import coupled_widths

    r = np.asarray(WIDE_RATIOS)
    law, noise = 2 + 1 / r + 2 * np.sqrt(1 + 1 / r), 0.005
    rms = np.sqrt(law * (1 + noise * np.random.default_rng(6).standard_normal((200, 6))))
    fit = coord.low_side(0, 2, [0.5, 1.0, 1.5, 2.0], list(WIDE_RATIOS), rms, TIE)
    row = {"arm": "engine", "quantity": "delta", "tensor": "x", "undetermined": None, "reported": False,
           "slope": None, "low_side": [fit]}
    record = {"designs": {"registered": {"criteria": [row]}}}
    reps = 60
    (found,) = coupled_widths.operating_point(record, "registered", [], [8], 0, reps, 400)["fits"]
    for d, mutant in found["mutants"].items():
        exact, (rate, _) = mutant["exact"][8], mutant["rate"][8]
        assert exact <= rate + 4 * math.sqrt(max(exact * (1 - exact), 1 / reps) / reps), (d, exact, rate)
