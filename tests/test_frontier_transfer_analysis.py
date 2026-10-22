import pytest

from experiments.frontier_transfer import module_change_intervals


def test_module_change_intervals_applies_zero_slope_null():
    rows = []
    for seed, exponent in enumerate((-0.1, 0.0, 0.1)):
        for width in (16, 32):
            rows.append({"model": "replica", "arm": "engine", "axis": "width", "log2_lr": -8,
                         "seed": seed, "width": width, "module_changes": {"projection": width ** exponent},
                         "module_expected": {"projection": 0.0}})

    (report,) = module_change_intervals(rows)

    assert report["slope"] == pytest.approx(0.0, abs=1e-12)
    assert report["ci95"] == pytest.approx([-0.248433, 0.248433], abs=1e-6)
    assert report["zero_in_interval"] is True

    for row in rows:
        row["module_changes"]["projection"] = row["width"] ** -0.5
    assert module_change_intervals(rows)[0]["zero_in_interval"] is False
