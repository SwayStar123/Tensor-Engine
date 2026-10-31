import math

import pytest

from experiments.prop_prefix import CONTROLS, STATS, report, run_case, width


def test_width_rays():
    assert [width(ray, 8) for ray in ("n=L", "n=4L", "n=512")] == [8, 32, 512]


@pytest.mark.parametrize("opt", ["sgd", "adam"])
def test_statistics_are_finite_and_the_positive_control_fires(opt, capsys):
    L = 16
    rows = run_case("half", opt, "n=L", L, 0, 4, 0.1, (1, 2), ctrl=True)
    control, *runs = rows
    assert control["P1"] > 3 * max(control["N1"], control["N2"])         # aligned inputs: kappa ~ L; nulls stay O(1)
    assert [r["T"] for r in runs] == [1, 2]
    for r in runs:
        assert all(math.isfinite(r[k]) and r[k] > 0 for k in STATS)
        assert r["kQ"] <= L + 1e-9                                        # Cauchy-Schwarz
    report(rows)
    out = capsys.readouterr().out
    assert all(k in out for k in (*STATS, *CONTROLS))


def test_frozen_embedding_and_derived_alpha_one_run():
    (row,) = run_case("one", "adam", "n=L", 8, 0, 1, 0.1, (1,), frozen=True)
    assert row["frozen"] and math.isfinite(row["kQ"])
