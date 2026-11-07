import json
import math

import numpy as np
import pytest
from scipy import stats

from experiments.release import coord, seeds

RATIOS = (1.0, 1.1, 1.2, 1.3)    # close widths, small noise: the per-seed a is near normal, `seeds.power`'s premise
LAW_A, LAW_B = 1.0, 2.0
NOISE = 0.06


def _rms(rng, count, noise=NOISE):
    """Per-seed RMS at each ratio of RMS^2 = a + b / r with multiplicative seed noise."""
    mean = np.sqrt(LAW_A + LAW_B / np.asarray(RATIOS))
    return (mean * np.exp(noise * rng.standard_normal((count, len(RATIOS))))).tolist()


def _rows(rng, count, quantities=("x", "y")):
    """A judged gate run at ``count`` seeds: one row per quantity, each with the gate's own low-side fit."""
    rows = [{"arm": "engine", "quantity": "forward", "tensor": q, "undetermined": None, "reported": False,
             "direction": None, "measured": 0.0, "predicted": 0.0, "slope": {"se": 0.0, "seeds": count},
             "low_side": [coord.low_side(0.0, 2, [1.0], RATIOS, _rms(rng, count))]}
            for q in quantities]
    return coord.judge(rows)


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


def test_seed_count_predicts_the_gates_pass_rate():
    rng = np.random.default_rng(1)
    pilot = _rows(rng, 2000)
    n, effects = seeds.seed_count(pilot)
    assert 5 <= n <= 10
    true = coord.low_side(0.0, 2, [1.0], RATIOS, _rms(rng, 20000))
    level = coord.level(len(effects))
    for count in (n, n - 1):
        runs = 1500
        passes = [fit["t"] >= fit["threshold"] for _ in range(runs) for row in _rows(rng, count)
                  for fit in row["low_side"]]
        p = seeds.power(true["a"], true["se"] * math.sqrt(true["df"] + 1), count, level)
        assert abs(np.mean(passes) - p) <= _bound(p, len(passes))
    assert seeds.power(true["a"], true["se"] * math.sqrt(true["df"] + 1), n, level) >= coord.POWER


def test_seed_count_is_minimal_and_uses_the_gates_level():
    rng = np.random.default_rng(2)
    rows = _rows(rng, 30)
    hard = coord.low_side(0.0, 2, [1.0], RATIOS, _rms(rng, 30, 0.08))
    rows[1]["low_side"] = [hard]
    coord.judge(rows)
    n, effects = seeds.seed_count(rows)
    level = coord.level(2)
    assert n > 2
    def lowest(count):
        return min(seeds.power(f["a"], f["se"] * math.sqrt(f["df"] + 1), count, level)
                   for row in rows for f in row["low_side"])
    assert lowest(n) >= coord.POWER > lowest(n - 1)
    assert [e["power"] for e in effects] == [seeds.power(e["a"], e["spread"], n, level) for e in effects]
    assert [e["power_below"] for e in effects] == [seeds.power(e["a"], e["spread"], n - 1, level) for e in effects]
    assert max(effects, key=lambda e: e["spread"] / e["a"])["tensor"] == "y"


def test_refuses_a_nonpositive_effect_naming_the_row():
    rng = np.random.default_rng(3)
    rows = _rows(rng, 30)
    rows[1]["low_side"][0]["a"] = -0.5
    n, reasons = seeds.seed_count(rows)
    assert n is None
    assert len(reasons) == 1 and "engine forward y" in reasons[0] and "a = -0.5" in reasons[0]


def test_refuses_a_nonfinite_effect_naming_the_row():
    rows = _rows(np.random.default_rng(3), 30)
    rows[0]["low_side"][0]["a"] = math.inf
    n, reasons = seeds.seed_count(rows)
    assert n is None
    assert len(reasons) == 1 and "engine forward x" in reasons[0] and "a = inf" in reasons[0]


def test_a_tiny_effect_gets_a_large_minimal_count_quickly():
    rows = _rows(np.random.default_rng(3), 30)
    fit = rows[0]["low_side"][0]
    fit["a"] = 1e-3 * fit["se"] * math.sqrt(fit["df"] + 1)
    n, effects = seeds.seed_count(rows)
    level = coord.level(2)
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
    n, reasons = seeds.seed_count(rows + [bad])
    assert n is None
    assert len(reasons) == 1 and "engine delta z" in reasons[0] and unidentifiable in reasons[0]
    reported = dict(bad, reported=True)
    assert seeds.seed_count(rows + [reported])[0] == seeds.seed_count(rows)[0] is not None


def test_seed_count_brings_every_slope_margin_within_the_allowance():
    """A slope whose seeds spread so that its margin exceeds SLOPE_TOLERANCE at the pilot's count is underpowered
    (`coord.judge`): the count grows until the margin, scaled to it, is within SLOPE_TOLERANCE."""
    rows = _rows(np.random.default_rng(7), 30)
    rows[0]["slope"]["se"] = 0.4 / math.sqrt(30)      # per-seed spread 0.4
    coord.judge(rows)
    n, _ = seeds.seed_count(rows)
    level = coord.level(2)
    check = coord.slope_check(rows[0])
    assert not rows[0]["slope_powered"] and rows[0]["slope_seeds_needed"] is not None
    assert check.margin(level, n) <= coord.SLOPE_TOLERANCE < check.margin(level, n - 1)


def test_fails_regardless_marks_a_slope_failure_and_a_lack_of_fit():
    rows = _rows(np.random.default_rng(7), 30)
    assert not any(e["fails_regardless"] for e in seeds.seed_count(rows)[1])
    rows[0]["slope_holds"] = False
    fit = rows[1]["low_side"][0]
    fit["F"] = fit["F_threshold"] + 1
    marked = {e["tensor"]: e["fails_regardless"] for e in seeds.seed_count(rows)[1]}
    assert marked == {"x": True, "y": True}
    rows[0]["slope_holds"] = True
    assert {e["tensor"]: e["fails_regardless"] for e in seeds.seed_count(rows)[1]} == {"x": False, "y": True}


def _pilot(path, rows, **changes):
    pilot = {"arch": "llama", "kind": "pilot", "seeds": list(coord.PILOT_SEEDS), "widths": [128, 256, 512, 1024],
             "steps": coord.STEPS, "device": "cuda", "gated": {"engine": ["x", "y"]}, "missing": [], "criteria": rows,
             **changes}
    path.write_text(json.dumps(pilot))
    return path


def _main(monkeypatch, path):
    """seeds.main on ``path``; (exit code, the count JSON it wrote)."""
    out = path.with_name("count.json")
    monkeypatch.setattr("sys.argv", ["seeds", str(path), "--out", str(out)])
    return seeds.main(), json.loads(out.read_text())


def test_main_writes_the_seed_count(tmp_path, capsys, monkeypatch):
    rows = _rows(np.random.default_rng(5), 30)
    n, effects = seeds.seed_count(rows)
    path = _pilot(tmp_path / "p.json", rows)
    code, count = _main(monkeypatch, path)
    assert code == 0
    assert count == {"arch": "llama", "widths": [128, 256, 512, 1024], "steps": coord.STEPS, "pilot": str(path),
                     "device": "cuda", "seeds": n, "effects": effects}
    out = capsys.readouterr().out
    assert f"llama: seed count {n} at widths [128, 256, 512, 1024], {coord.STEPS} steps\n" in out
    assert "FAILS in the pilot" not in out


def test_main_labels_a_cpu_pilots_count(tmp_path, capsys, monkeypatch):
    """A CPU pilot's count is written with its device, for a CPU check, and says it is refused for the gate."""
    rows = _rows(np.random.default_rng(5), 30)
    code, count = _main(monkeypatch, _pilot(tmp_path / "p.json", rows, device="cpu"))
    assert code == 0 and count["device"] == "cpu" and count["seeds"] == seeds.seed_count(rows)[0]
    assert "(pilot on cpu: a CPU check count, refused for the gate)" in capsys.readouterr().out


def test_main_prints_the_fails_note_for_a_fails_regardless_effect(tmp_path, capsys, monkeypatch):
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
    SLOPE_TOLERANCE."""
    rows = _rows(np.random.default_rng(8), 30)
    for row in rows:
        row["low_side"] = []
    rows[0]["slope"]["se"] = 0.4 / math.sqrt(30)
    coord.judge(rows)
    n, effects = seeds.seed_count(rows)
    level = coord.level(2)
    check = coord.slope_check(rows[0])
    assert effects == []
    assert check.margin(level, n) <= coord.SLOPE_TOLERANCE < check.margin(level, n - 1)


def test_refuses_a_pilot_with_neither_fits_nor_slopes():
    rows = _rows(np.random.default_rng(8), 30)
    for row in rows:
        row["low_side"], row["slope"] = [], None
    assert seeds.seed_count(rows) == (None, ["the pilot has neither a low-side fit nor a slope check"])
