"""Duration-gamma sweep (experiments/duration_gamma.py): the shipped cell path and the calibration of its statistics."""
from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest

from experiments import duration_gamma as dg
from experiments.duration_stats import (gamma_constant, gamma_linear, model_comparison, q_of_gamma, schedule,
                                        slope_report)

TS = 1000 * 2 ** np.arange(6)


def synthetic(rng, truth, sd, seeds=3):
    """Per-T seed optima of log2 eta* = truth(log2 T) with independent seed noise."""
    return {int(T): list(truth(np.log2(T)) + rng.normal(0, sd, seeds)) for T in TS}


def test_cell_runs_through_shipped_path_and_resumes(tmp_path):
    out = tmp_path / "sweep.jsonl"
    args = dg.parser().parse_args(["--steps", "20,40", "--points", "3", "--seeds", "0,1", "--widths", "0.5", "--schedules", "cosine",
                                   "--workers", "1", "--max-extend", "0", "--eval-batches", "2", "--sweep-out", str(out)])
    dg.sweep(args)
    rows = dg.load(str(out))
    assert len(rows) == 2 * 3 * 2 and all(np.isfinite(r["val"]) and np.isfinite(r["test"]) for r in rows)
    assert len({tuple(r[k] for k in dg.KEY) for r in rows}) == len(rows)
    dg.sweep(args)
    assert dg.load(str(out)) == rows
    first = rows[0]
    assert dg.train({k: first[k] for k in dg.KEY}, 2, args.eval_windows)["val"] == first["val"]
    assert set(json.loads(out.read_text().splitlines()[0])) >= {*dg.KEY, "val", "test", "train", "seconds"}


def test_grid_placement_and_extension():
    assert sorted(dg.initial_grid(1000, -7, 0.36, 7)) == [-8.5, -8, -7.5, -7, -6.5, -6, -5.5]
    assert min(dg.initial_grid(8000, -7, 0.36, 3)) == -8.5     # centre -7 - 3 * 0.36 = -8.08 -> -8
    interior = {k: abs(k) for k in (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2)}
    assert dg.extension(interior) == []
    assert dg.extension({k: (k + 1) ** 2 for k in (-3, -2.5, -2, -1.5, -1)}) == [-0.5, 0.0]      # best at the high edge
    assert dg.extension({-1: 3.0, -0.5: 2.0, 0: float("inf")}) == [-1.5, 0.5]                    # one point each side
    assert dg.extension({k: float("inf") for k in (0, 0.5, 1)}) == [-0.5, -1.0]                  # all diverged: go lower


@pytest.mark.parametrize("name, p", [("cosine", 2), ("linear", 1), ("constant", 0)])
def test_schedule_endpoint_order(name, p):
    v = np.array([1e-3, 1e-2])
    slope = np.diff(np.log(schedule(name, 1 - v)))[0] / np.diff(np.log(v))[0]
    assert slope == pytest.approx(p, abs=1e-2)
    assert float(schedule(name, 0.0)) == 1.0


def test_spectrum_endpoint_maps_reproduce_p23():
    g = Fraction(9, 25)
    q = q_of_gamma(g)
    assert (q, gamma_linear(q), gamma_constant(q)) == (Fraction(59, 48), Fraction(35, 83), Fraction(59, 107))
    assert (3 * q - 2) / (3 * q + 1) == g


def test_gamma_ci_covers_truth_and_null_band_contains_zero_slopes():
    rng = np.random.default_rng(0)
    reps = 200
    covered = [(f := next(s for s in slope_report(synthetic(rng, lambda x: -0.36 * x, 0.3), draws=20) if s["label"] == "full"))["ci_t"][0] <= 0.36 <= f["ci_t"][1]
               for _ in range(reps)]
    assert 0.90 <= np.mean(covered) <= 0.99
    outside = [[s["outside_null"] for s in slope_report(synthetic(rng, lambda x: -3 + 0 * x, 0.3), draws=100)] for _ in range(reps)]
    rate = np.mean(outside, axis=0)
    assert rate[:-1].max() <= 0.07                 # every window slope and the full slope, wider of the two null bands
    assert rate.mean() <= 0.07                     # including the trend statistic


def rejection(truth, sd, reps, key):
    rng = np.random.default_rng(1)
    return np.mean([model_comparison(synthetic(rng, truth, sd), 200, seed=i)[key] < 0.05 for i in range(reps)])


def test_bend_detectors_fire_on_cap_data_and_not_on_power_law():
    cap = lambda x: np.minimum(-4.0, -4 - 0.5 * (x - 12.5))      # plateau to T = 2^12.5, then slope 1/2
    power = lambda x: -4 - 0.3 * (x - 10)
    for key in ("p_delta_ss_under_power", "p_trend_under_power"):
        assert rejection(cap, 0.15, 30, key) >= 0.95
        assert rejection(cap, 0.3, 40, key) >= 0.7
        assert rejection(power, 0.3, 60, key) <= 0.15      # nominal 0.05
    rng = np.random.default_rng(2)
    m = model_comparison(synthetic(rng, cap, 0.15), 200)
    assert m["power_of_delta_ss"] > 0.9 and m["power_of_trend"] > 0.9
    assert m["break_T"] == pytest.approx(2 ** 12.5, rel=0.3)
