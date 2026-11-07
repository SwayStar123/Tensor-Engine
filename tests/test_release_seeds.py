import json
import math

import numpy as np
import pytest
from scipy import stats

from experiments.release import coord, seeds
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


def _rows(rng, count, quantities=("x", "y")):
    """A judged gate run at ``count`` seeds: one row per quantity."""
    return coord.judge([_row(q, _rms(rng, count)) for q in quantities], 0)


def _count(rows):
    """`seeds.seed_count` of a pilot's ``rows`` at the level `coord.test_level` gives its fits (no conformance)."""
    return seeds.seed_count(rows, coord.test_level(coord.n_row_tests(rows)))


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


@pytest.mark.parametrize("count", [3, 6])
def test_decay_power_matches_monte_carlo_of_the_lack_of_fit_f(count):
    """`seeds.decay_power` predicts how often the gate's lack-of-fit F fails a row on its law times n^-DECAY, at the
    pilot's noise (wide ratios, so the decay shows; drop 1/2: RMS^2 = a + b / r, the data's law). A 2000-seed pilot:
    this tests the formula, not the 3-seed plug-in."""
    rng = np.random.default_rng(4)
    ratios = (1.0, 2.0, 4.0, 8.0)
    law = np.sqrt(LAW_A + LAW_B / np.asarray(ratios))

    def runs(n, decay):
        return (law * np.asarray(ratios) ** -decay * np.exp(0.03 * rng.standard_normal((n, len(ratios))))).tolist()

    pilot = runs(2000, 0.0)
    fit = coord.low_side(0.0, 2, [0.5], ratios, pilot)
    level = 0.01
    p = seeds.decay_power(fit, count, level)
    assert 0.1 < p < 0.95
    trials = 4000
    fails = 0
    for _ in range(trials):
        f = coord.low_side(0.0, 2, [0.5], ratios, runs(count, coord.DECAY))
        fails += f["F"] > stats.f.isf(level, *f["F_df"])
    assert abs(fails / trials - p) <= _bound(p, trials)


def test_seed_count_is_minimal_in_both_powers_and_uses_the_gates_level():
    rng = np.random.default_rng(2)
    rows = _rows(rng, 30)
    rows[1] = _row("y", _rms(rng, 30, 0.08))
    coord.judge(rows, 0)
    level = coord.test_level(coord.n_row_tests(rows))
    n, effects = seeds.seed_count(rows, level)
    assert n > 2

    def both(row, count):
        f = row["low_side"][0]
        return seeds.power(f["a"], f["se"] * math.sqrt(f["df"] + 1), count, level), seeds.decay_power(f, count, level)

    assert min(min(both(row, n)) for row in rows) >= coord.POWER > min(min(both(row, n - 1)) for row in rows)
    assert [(e["power"], e["decay_power"]) for e in effects] == [both(row, n) for row in rows]
    assert [e["power_below"] for e in effects] == [min(both(row, n - 1)) for row in rows]


def test_refuses_a_law_curve_not_positive_or_one_the_decay_lies_in():
    """A row whose pilot law curve is not positive at every width, or whose law carries the n^-DECAY decay itself (a
    term r^(power (e - DECAY))), gives the lack-of-fit F nothing to see: no count, naming the row."""
    rng = np.random.default_rng(5)
    rows = _rows(rng, 30)
    rows[0]["low_side"][0]["curve"] = [1.0, 0.5, -0.1, 0.2]
    n, reasons = _count(rows)
    assert n is None and len(reasons) == 1 and "engine forward x" in reasons[0] and "cannot see the decay" in reasons[0]
    fit = rows[1]["low_side"][0]
    fit["exponents"] = [0.0, -2 * coord.DECAY]
    fit["curve"] = [1.0] * len(RATIOS)
    assert seeds.decay_shift(fit) == 0.0
    rows[0] = _rows(rng, 30)[0]
    n, reasons = _count(rows)
    assert n is None and len(reasons) == 1 and "engine forward y" in reasons[0] and "(0.0)" in reasons[0]


def test_a_row_whose_remainder_bound_hides_the_decay_sets_no_decay_power():
    """A row whose stated remainder bound |b|^2 (`coord.mix_remainder`) reaches the decay's |e|^2 cannot be shown free
    of a slow decay (both noncentralities grow with the seeds): it is flagged with both numbers and sets no decay power,
    while its t-test still sets the count; the count is the other rows' and its own t-test's. Below the bound, a count
    larger than without it."""
    rows = _rows(np.random.default_rng(3), 30)
    fit = rows[0]["low_side"][0]
    seen = seeds.decay_shift(fit) * fit["noise"]
    free, _ = _count(rows)
    fit["remainder"] = seen
    n, effects = _count(rows)
    flagged, other = effects
    assert flagged["decay_unpowered"] == {"residual": seen, "bound": seen} and flagged["decay_power"] is None
    assert other["decay_unpowered"] is None and other["decay_power"] >= coord.POWER
    level = coord.test_level(coord.n_row_tests(rows))

    def met(k):
        return min(seeds.power(flagged["a"], flagged["spread"], k, level), seeds.power(other["a"], other["spread"], k,
                   level), seeds.decay_power(rows[1]["low_side"][0], k, level)) >= coord.POWER

    assert met(n) and not met(n - 1)
    fit["remainder"] = seen / 2
    bounded, _ = _count(rows)
    assert bounded > free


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


def test_a_tiny_effect_gets_a_large_minimal_count_quickly():
    rows = _rows(np.random.default_rng(3), 30)
    fit = rows[0]["low_side"][0]
    fit["a"] = 1e-3 * fit["se"] * math.sqrt(fit["df"] + 1)
    level = coord.test_level(coord.n_row_tests(rows))
    n, effects = seeds.seed_count(rows, level)
    assert n > 1e6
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
    fit = rows[1]["low_side"][0]
    fit["F"] = fit["F_threshold"] + 1
    marked = {e["tensor"]: e["fails_in_pilot"] for e in _count(rows)[1]}
    assert marked == {"x": True, "y": True}
    rows[0]["slope_holds"] = True
    assert {e["tensor"]: e["fails_in_pilot"] for e in _count(rows)[1]} == {"x": False, "y": True}


def _pilot(path, rows, **changes):
    pilot = {"arch": "llama", "kind": "pilot", "seeds": list(coord.PILOT_SEEDS), "widths": [128, 256, 512, 1024],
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
    rows = _rows(np.random.default_rng(5), 30)
    n, effects = _count(rows)
    path = _pilot(tmp_path / "p.json", rows)
    code, count = _main(monkeypatch, path)
    assert code == 0
    assert count == {"arch": "llama", "widths": [128, 256, 512, 1024], "steps": coord.STEPS, "pilot": str(path),
                     "device": "cuda", "seeds": n, "conformance_seeds": None, "effects": effects,
                     "conformance": []}
    out = capsys.readouterr().out
    assert f"llama: seed count {n} at widths [128, 256, 512, 1024], {coord.STEPS} steps\n" in out
    assert "FAILS in the pilot" not in out


def test_main_labels_a_cpu_pilots_count(tmp_path, capsys, monkeypatch):
    """A CPU pilot's count is written with its device, for a CPU check, and says it is refused for the gate."""
    rows = _rows(np.random.default_rng(5), 30)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, device="cpu"))
    assert code == 0 and count["device"] == "cpu" and count["seeds"] == _count(rows)[0]
    assert "(pilot on cpu: a CPU check count, refused for the gate)" in capsys.readouterr().out


def test_main_prints_the_fails_note_for_an_effect_failing_in_the_pilot(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30)
    rows[1]["slope_holds"] = False
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows))
    assert code == 0 and count["seeds"] is not None
    lines = [line for line in capsys.readouterr().out.splitlines() if "FAILS in the pilot" in line]
    assert len(lines) == 1 and " y " in lines[0]


def test_main_exits_one_and_writes_the_reasons(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(6), 30)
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
    rows = _rows(np.random.default_rng(5), 30)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, **changes))
    assert code == 1
    assert count["seeds"] is None and len(count["reasons"]) == 1 and "not a pilot run" in count["reasons"][0]
    assert "effects" not in count
    out = capsys.readouterr().out
    assert "not a pilot run" in out and "seed count" not in out


def test_main_refuses_a_pilot_without_a_kind(tmp_path, capsys, monkeypatch):
    path = _pilot(tmp_path / "p.json", _rows(np.random.default_rng(5), 30))
    pilot = json.loads(path.read_text())
    del pilot["kind"]
    path.write_text(json.dumps(pilot))
    code, count = _main(monkeypatch, path)
    assert code == 1
    assert count["seeds"] is None and "effects" not in count and "not a pilot run" in count["reasons"][0]
    assert "seed count" not in capsys.readouterr().out


@pytest.mark.parametrize("changes", [{"missing": [["engine", "delta", "y"]]}, {"gated": {"engine": []}}])
def test_main_refuses_a_pilot_missing_gated_rows(tmp_path, capsys, monkeypatch, changes):
    rows = _rows(np.random.default_rng(5), 30)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, **changes))
    assert code == 1
    assert count["seeds"] is None and len(count["reasons"]) == 1
    assert "gated rows missing from the pilot" in count["reasons"][0] and "effects" not in count
    out = capsys.readouterr().out
    assert "gated rows missing from the pilot" in out and "seed count" not in out


def test_slope_checks_alone_set_the_count():
    """A pilot with slope checks but no low-side fit still gets a count: the smallest at which every margin is within
    SLOPE_TOLERANCE with power POWER."""
    rows = _rows(np.random.default_rng(8), 30)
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
    rows = _rows(np.random.default_rng(8), 30)
    for row in rows:
        row["low_side"], row["slope"] = [], None
    assert _count(rows) == (None, ["the pilot has neither a low-side fit nor a slope check"])


PILOT = len(coord.PILOT_SEEDS)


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
    checks = [_pilot_check("easy", 0.003), _pilot_check("hard", 0.12), _pilot_check("mid", 0.05)]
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
    """Simulating the gate (normal per-seed slopes, the pilot's spread): at the derived count the binding check is found
    powered at least POWER minus four binomial standard errors of the time; at the seeds `Check.seeds_needed` asks of
    the pilot's standard error taken as exact (the old count) it is not."""
    spread, trials = 0.5, 4000
    binding, easy = _pilot_check("binding", spread), _pilot_check("easy", 0.003)
    level = coord.test_level(2)
    count, _ = seeds.conformance_count(_record([binding, easy]), level)
    point = binding.seeds_needed(coord.TOLERANCE, level)
    assert point < count
    floor = coord.POWER - _bound(coord.POWER, trials)
    rng = np.random.default_rng(1)
    assert _powered_rate(rng, spread, count, level, trials) >= floor
    assert _powered_rate(rng, spread, point, level, trials) < floor


def test_conformance_count_for_one_sided_checks_uses_the_one_sided_quantile():
    bounded = _pilot_check("bounded", 0.2, bound=Bound(UPPER, "a derived upper bound"))
    two_sided = _pilot_check("two", 0.2)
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


def test_conformance_count_refuses_a_check_without_seed_variation():
    level = coord.test_level(2)
    count, reasons = seeds.conformance_count(_record([_pilot_check("flat", 0.0), _pilot_check("ok", 0.01)]), level)
    assert count is None and len(reasons) == 1 and "flat" in reasons[0] and "no seed variation" in reasons[0]


def test_the_conformance_record_counts_a_floored_check_as_two_tests():
    floored = _pilot_check("floored", 0.01, bound=Bound(UPPER, "a derived upper bound"), floor=-0.5)
    record = _record([floored, _pilot_check("plain", 0.01)])
    assert record["tests"] == 3 and len(record["checks"]) == 2


def test_main_writes_the_conformance_count_and_prints_the_worst_checks(tmp_path, capsys, monkeypatch):
    checks = [_pilot_check("easy", 0.003), _pilot_check("hard", 0.12)]
    rows = _rows(np.random.default_rng(5), 30)
    record = _record(checks, fits=coord.n_row_tests(rows))
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, conformance=record))
    level = coord.test_level(coord.n_row_tests(rows) + n_tests(checks))    # one family: rows' tests and checks together
    expected = seeds.conformance_count(record, level)[0]
    assert code == 0 and count["conformance_seeds"] == expected and count["seeds"] == seeds.seed_count(rows, level)[0]
    assert [c["name"] for c in count["conformance"]] == ["easy", "hard"]
    out = capsys.readouterr().out
    assert f"module_conformance seed count {expected}" in out
    assert "hard" in out.split("module_conformance seed count")[1]


def test_main_refuses_a_pilot_whose_conformance_measurement_failed(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30)
    record = _record([], "ValueError: delta keymask: non-finite or negative RMS")
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, conformance=record))
    assert code == 1 and count["seeds"] is None and count["conformance_seeds"] is None
    assert len(count["reasons"]) == 1 and "delta keymask" in count["reasons"][0]
    assert "pilot cannot support the power rule" in capsys.readouterr().out


def test_main_refuses_a_pilot_whose_conformance_ran_no_checks(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, conformance=_record([])))
    assert code == 1 and count["seeds"] is None and "ran no checks" in count["reasons"][0]


def test_main_has_no_conformance_count_for_a_pilot_that_skipped_it(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows))
    assert code == 0 and count["seeds"] is not None and count["conformance_seeds"] is None
    assert "the pilot skipped module_conformance" in capsys.readouterr().out
