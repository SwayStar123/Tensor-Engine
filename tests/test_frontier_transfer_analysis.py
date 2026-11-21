import json

import pytest

from experiments.frontier_transfer import EPS, done_cells, module_change_intervals, transfer_report
from experiments.frontier_transfer_report import cell_key, report_group, unique


def test_module_change_intervals_applies_zero_slope_null():
    rows = []
    for seed, exponent in enumerate((-0.1, 0.0, 0.1)):
        for width in (16, 32):
            rows.append({"model": "replica", "arm": "engine", "axis": "width", "log2_lr": -8,
                         "seed": seed, "value": width, "width": width,
                         "module_changes": {"projection": width ** exponent},
                         "module_expected": {"projection": 0.0}})

    (report,) = module_change_intervals(rows)

    assert report["slope"] == pytest.approx(0.0, abs=1e-12)
    assert report["ci95"] == pytest.approx([-0.248433, 0.248433], abs=1e-6)
    assert report["zero_in_interval"] is True

    for row in rows:
        row["module_changes"]["projection"] = row["width"] ** -0.5
    assert module_change_intervals(rows)[0]["zero_in_interval"] is False


def sweep_rows():
    rows = []
    losses = {16: {-9: 1.0, -8: 2.0, -7: 3.0}, 32: {-9: 3.0, -8: 2.0, -7: 1.0}}
    for width in (16, 32):
        for lr in (-9, -8, -7):
            for seed in range(3):
                rows.append({"model": "replica", "arm": "engine", "axis": "width", "value": width,
                             "width": width, "depth": 2, "experts": 1, "log2_lr": lr, "seed": seed,
                             "steps": 10, "exposure_eps_policy": "fixed across exposure", "exposure_base_eps": EPS,
                             "status": "complete", "val": losses[width][lr], "test": 1.0, "train": 1.0,
                             "parameter_update": 0.1,
                             "module_changes": {"projection": width ** (0.1 * (seed - 1))},
                             "module_expected": {"projection": 0.0}})
    return rows


def test_transfer_report_selects_per_size_lr_and_measures_grid_movement():
    report = transfer_report(sweep_rows(), "replica", "engine", "width", [16, 32], [-9, -8, -7], 3)

    assert report["selected_log2_lr"] == {"16": -9, "32": -7}
    assert report["module_log2_lr"] == -9
    assert report["exposure_eps_policy"] == "fixed across exposure"
    assert report["exposure_base_eps"] == EPS
    assert report["movement_grid_intervals"] == 2
    assert report["movement_accepts"] is False
    assert report["modules"][0]["zero_in_interval"] is True


def test_transfer_report_measures_modules_at_transferred_base_lr():
    rows = sweep_rows()
    for row in rows:
        row["module_changes"]["projection"] = 2.0 ** row["log2_lr"]

    report = transfer_report(rows, "replica", "engine", "width", [16, 32], [-9, -8, -7], 3)

    assert report["selected_log2_lr"] == {"16": -9, "32": -7}
    assert report["module_log2_lr"] == -9
    assert report["modules"][0]["slope"] == pytest.approx(0.0, abs=1e-12)
    assert report["modules"][0]["zero_in_interval"] is True


@pytest.mark.parametrize("damage", ["missing", "divergent", "module"])
def test_transfer_report_rejects_incomplete_or_unusable_sweeps(damage):
    rows = sweep_rows()
    if damage == "missing":
        rows.pop()
    elif damage == "divergent":
        rows[0]["val"] = float("inf")
    else:
        rows[3]["module_changes"] = {}

    message = {"missing": "incomplete sweep", "divergent": "val is missing or non-finite",
               "module": "unusable module change"}[damage]
    with pytest.raises(ValueError, match=message):
        transfer_report(rows, "replica", "engine", "width", [16, 32], [-9, -8, -7], 3)


def test_transfer_report_tie_uses_lower_lr_exponent():
    rows = sweep_rows()
    for row in rows:
        if row["value"] == 16 and row["log2_lr"] == -8:
            row["val"] = 1.0

    report = transfer_report(rows, "replica", "engine", "width", [16, 32], [-9, -8, -7], 3)

    assert report["selected_log2_lr"]["16"] == -9


@pytest.mark.parametrize("override", [{"exposure_eps_policy": "different policy"}, {"exposure_base_eps": 2 * EPS}])
def test_exposure_eps_distinguishes_resume_cells_and_mixed_reports_are_refused(tmp_path, override):
    rows = sweep_rows()
    original = rows[0]
    changed = {**original, **override}
    path = tmp_path / "sweep.jsonl"
    path.write_text(json.dumps(original) + "\n", encoding="utf-8")

    done = done_cells(path)
    assert cell_key(original) in done
    assert cell_key(changed) not in done
    message = "requires one exposure eps policy and value"
    with pytest.raises(ValueError, match=message):
        transfer_report([changed, *rows[1:]], "replica", "engine", "width", [16, 32], [-9, -8, -7], 3)
    merged = unique([*rows, changed])
    assert original in merged and changed in merged
    with pytest.raises(ValueError, match=message):
        report_group(("replica", "engine", "width", 10, (("depth", 2), ("experts", 1)), None), merged)
