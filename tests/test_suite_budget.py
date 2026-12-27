"""The suite budget's ratchet and refusals (`tests/suite_budget.py`): the post-merge run lowers the budget and never
raises it, tables over the budget beyond the noise band fail and a branch adding test cost beyond its band is refused
(each planted beside its clean case); the noise is the runs' measured spread."""
import json

import pytest

from tests import suite_budget

NOISE = {"unit": 0.1, "total": 0.01, "runs": 3, "units": 2}
BUDGET = {"worker_seconds": 1000.0, "wall": 100.0, "noise": NOISE}


@pytest.mark.parametrize("now,expected", [
    ({"worker_seconds": 900.0, "wall": 95.0}, {"worker_seconds": 900.0, "wall": 95.0}),      # lowered
    ({"worker_seconds": 1100.0, "wall": 120.0}, {"worker_seconds": 1000.0, "wall": 100.0}),  # never raised
], ids=["lower", "higher"])
def test_the_ratchet_lowers_the_budget_and_never_raises_it(now, expected):
    assert suite_budget.ratchet(BUDGET, now) == {**expected, "noise": NOISE}


@pytest.mark.parametrize("seconds,refused", [(1030.0, False), (1031.0, True)], ids=["within-band", "over"])
def test_tables_over_the_budget_beyond_the_noise_band_fail(seconds, refused):
    # band: Z x 1% of 1000 s = 30.9 s
    assert bool(suite_budget.over(BUDGET, {"worker_seconds": seconds, "wall": 100.0})) == refused


def test_a_branch_adding_test_cost_beyond_its_band_is_refused_and_an_offset_one_is_not():
    master = {"tests/test_a.py": 10.0, "tests/test_slow.py": 50.0}
    train = {"tests/test_a.py": 10.0, "tests/test_new.py": 20.0, "tests/test_slow.py": 30.0}
    files = {"adds": ["tests/test_new.py"], "offsets": ["tests/test_new.py", "tests/test_slow.py"],
             "touches": ["tests/test_a.py"]}
    found = suite_budget.costs(BUDGET, train, master, files)
    assert {branch: cost["delta"] for branch, cost in found.items()} == {"adds": 20.0, "offsets": 0.0, "touches": 0.0}
    assert found["adds"]["band"] == pytest.approx(suite_budget.Z * 0.1 * (2 * 20.0 ** 2) ** 0.5, abs=0.1)
    assert list(suite_budget.refused(found)) == ["adds"]
    assert "adds 20.0 worker-s" in suite_budget.refused(found)["adds"]


def test_the_noise_is_the_runs_relative_spread(tmp_path):
    runs = []
    for k, scale in enumerate((1.0, 1.1, 0.9)):
        path = tmp_path / f"v{k}.jsonl"
        path.write_text("\n".join(json.dumps(line) for line in [
            {"tree": "t"}, {"unit": "tests/test_a.py", "seconds": 1.0 * scale, "settled": True},
            {"unit": "tests/test_b.py", "seconds": 2.0 * scale, "settled": True},
            {"unit": "tests/test_c.py", "seconds": 9.0, "settled": False}]) + "\n")
        runs.append(suite_budget.unit_seconds(path))
    assert suite_budget.calibrate(runs) == {"unit": 0.1, "total": 0.1, "runs": 3, "units": 2}
    with pytest.raises(ValueError):
        suite_budget.calibrate(runs[:2])
