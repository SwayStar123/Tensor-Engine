"""The suite budget's ratchet and refusals (`tests/suite_budget.py`): the post-merge run lowers the budget and never
raises it, tables over the budget beyond the noise band fail, a branch adding test cost beyond its band or raising
the budget is refused (each planted beside its clean case), paired differences move the rows of changed units, and
the noise is the measured spread of runs of one tree."""
import json

import pytest
from scipy import stats

from tests import suite_budget

NOISE = {"unit": 0.1, "total": 0.01, "runs": 11, "units": 2, "tree": "t", "workers": 14, "cores": 16}
BUDGET = {"worker_seconds": 1000.0, "wall": 100.0, "noise": NOISE}
T = stats.t.ppf(1 - 1e-3, 10)       # 4.14: the band's quantile at 10 degrees of freedom


@pytest.mark.parametrize("now,expected", [
    ({"worker_seconds": 900.0, "wall": 95.0}, {"worker_seconds": 900.0, "wall": 95.0}),      # lowered
    ({"worker_seconds": 1100.0, "wall": 120.0}, {"worker_seconds": 1000.0, "wall": 100.0}),  # never raised
], ids=["lower", "higher"])
def test_the_ratchet_lowers_the_budget_and_never_raises_it(now, expected):
    assert suite_budget.ratchet(BUDGET, now) == {**expected, "noise": NOISE}


@pytest.mark.parametrize("seconds,refused", [(1041.0, False), (1042.0, True)], ids=["within-band", "over"])
def test_tables_over_the_budget_beyond_the_noise_band_fail(seconds, refused):
    # band: T x 1% of 1000 s = 41.4 s
    assert bool(suite_budget.over(BUDGET, {"worker_seconds": seconds, "wall": 100.0})) == refused


def test_a_branch_adding_test_cost_beyond_its_band_is_refused_and_an_offset_one_is_not():
    master = dict.fromkeys(("adds", "offsets", "touches"), {"tests/test_a.py": 10.0, "tests/test_slow.py": 50.0})
    alone = {"adds": {"tests/test_new.py": 20.0},
             "offsets": {"tests/test_new.py": 20.0, "tests/test_slow.py": 30.0},
             "touches": {"tests/test_a.py": 10.0}}
    files = {"adds": ["tests/test_new.py"], "offsets": ["tests/test_new.py", "tests/test_slow.py"],
             "touches": ["tests/test_a.py"]}
    found = suite_budget.costs(BUDGET, alone, master, files)
    assert {branch: cost["delta"] for branch, cost in found.items()} == {"adds": 20.0, "offsets": 0.0, "touches": 0.0}
    assert found["adds"]["band"] == pytest.approx(T * 0.1 * 20.0, abs=0.1)
    assert found["offsets"]["band"] == pytest.approx(T * 0.1 * (20.0 ** 2 + 30.0 ** 2 + 50.0 ** 2) ** 0.5, abs=0.1)
    assert list(suite_budget.refused(found)) == ["adds"]
    assert "adds 20.0 worker-s" in suite_budget.refused(found)["adds"]


@pytest.mark.parametrize("change,raises", [
    ({"worker_seconds": 900.0}, []),
    ({"wall": 101.0}, ["wall 100.0 -> 101.0"]),
    ({"noise": {**NOISE, "unit": 0.05}}, []),
    ({"noise": {**NOISE, "total": 0.02}}, ["noise total 0.01 -> 0.02"]),
    ({"noise": {**NOISE, "runs": 5}}, [f"band quantile {round(T, 3)} -> {round(stats.t.ppf(1 - 1e-3, 4), 3)}"]),
], ids=["lower", "wall", "narrower", "wider", "fewer-runs"])
def test_a_budget_only_lowers(change, raises):
    assert suite_budget.raised(BUDGET, {**BUDGET, **change}) == raises


def test_a_paired_difference_moves_a_changed_units_row_and_leaves_the_rest():
    times = {"seconds": {"tests/test_a.py": [10.0, 3], "tests/test_b.py": [5.0, 1]}, "wall": None}
    moved = suite_budget.adjusted(times, {"tests/test_a.py": 4.0, "tests/test_new.py": 2.0}, {"tests/test_a.py": 7.0})
    assert moved["seconds"] == {"tests/test_a.py": [7.0, 3], "tests/test_b.py": [5.0, 1]}


def write_runs(tmp_path, headers, scales):
    paths = []
    for k, (header, scale) in enumerate(zip(headers, scales)):
        path = tmp_path / f"v{k}.jsonl"
        path.write_text("\n".join(json.dumps(line) for line in [
            header, {"unit": "tests/test_a.py", "seconds": 1.0 * scale, "settled": True},
            {"unit": "tests/test_b.py", "seconds": 2.0 * scale, "settled": True},
            {"unit": "tests/test_c.py", "seconds": 9.0, "settled": False}]) + "\n")
        paths.append(path)
    return paths


def test_the_noise_is_the_spread_of_runs_of_one_tree(tmp_path):
    header = {"tree": "t", "workers": 14, "cores": 16}
    paths = write_runs(tmp_path, [header] * 3, (1.0, 1.1, 0.9))
    assert suite_budget.calibrate(paths) == {"unit": 0.1, "total": 0.1, "runs": 3, "units": 2, **header}
    with pytest.raises(ValueError, match="at least 3"):
        suite_budget.calibrate(paths[:2])
    other = write_runs(tmp_path, [header, header, {**header, "tree": "u"}], (1.0, 1.1, 0.9))
    with pytest.raises(ValueError, match="one clean tree"):
        suite_budget.calibrate(other)
