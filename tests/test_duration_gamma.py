"""Duration-gamma sweep (experiments/duration_gamma.py): the shipped cell path, the bracketing and extension logic, and the
calibration and power of its paired-seed statistics (experiments/duration_stats.py)."""
from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binom, nct, t as student

from experiments import duration_gamma as dg
from experiments.duration_stats import (LEVEL, bend_rejects, bend_report, contrasts, fits, gamma_constant, gamma_linear,
                                        mapped_interval, q_of_gamma, schedule, slope_report)

X = np.log2(1000 * 2 ** np.arange(6))
SD_T = np.linspace(0.1, 0.4, 6)       # heteroscedastic across T
SD_SEED, SD_TILT = 0.5, 0.05          # per-seed offset and per-seed tilt, shared across T
SEEDS = 8


def paired(rng, truth, n=SEEDS):
    """Seeds x T trajectories: truth + a per-seed offset and tilt shared across T + noise with sd growing in T."""
    xc = X - X.mean()
    return truth(X) + rng.normal(0, SD_SEED, (n, 1)) + rng.normal(0, SD_TILT, (n, 1)) * xc + rng.normal(size=(n, len(X))) * SD_T


def covariance():
    xc = X - X.mean()
    return np.diag(SD_T ** 2) + SD_TILT ** 2 * np.outer(xc, xc)       # the offset cancels in every contrast


def null_interval(reps, level=LEVEL):
    """99% binomial interval of the false-alarm rate of a test of nominal level."""
    return binom.ppf(0.005, reps, level) / reps, binom.ppf(0.995, reps, level) / reps


def expected_power(mean, sd, n=SEEDS, two_sided=True):
    """Power of the paired t test of per-seed values with the given mean and sd (noncentral t)."""
    ncp, level = mean / (sd / np.sqrt(n)), LEVEL / 2 if two_sided else LEVEL
    crit = student.ppf(1 - level, n - 1)
    return nct.sf(crit, n - 1, ncp) + (nct.cdf(-crit, n - 1, ncp) if two_sided else 0)


def assert_rate_at_least(rate, expected, reps):
    """Observed power is no more than 3 binomial standard errors below its computed expectation."""
    assert rate >= expected - 3 * np.sqrt(expected * (1 - expected) / reps), (rate, expected)


def stub_work(optimum):
    """A _work that returns a quadratic loss around optimum(seed, steps) without training."""
    def work(job):
        val = (job["log2_peak"] - optimum(job["seed"], job["steps"])) ** 2
        return {**job, "val": val, "test": val, "train": val, "seconds": 0.0}
    return work


def sweep_args(out, extra=()):
    return dg.parser().parse_args(["--steps", "1000,2000", "--points", "3", "--seeds", "0,1,2", "--widths", "0.5", "--schedules", "cosine",
                                   "--workers", "1", "--sweep-out", str(out), *extra])


def test_cell_runs_through_shipped_path_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(dg, "EVAL_BATCHES", 2)
    out = tmp_path / "sweep.jsonl"
    args = dg.parser().parse_args(["--steps", "20,40", "--points", "3", "--seeds", "0,1", "--widths", "0.5", "--schedules", "cosine",
                                   "--workers", "1", "--max-extend", "0", "--sweep-out", str(out)])
    dg.sweep(args)
    rows = dg.load(str(out))
    assert len(rows) == 2 * 3 * 2 and all(np.isfinite(r["val"]) and np.isfinite(r["test"]) for r in rows)
    assert len({tuple(r[k] for k in dg.KEY) for r in rows}) == len(rows)
    dg.sweep(args)
    assert dg.load(str(out)) == rows
    first = rows[0]
    assert dg.train({k: first[k] for k in dg.KEY})["val"] == first["val"]
    assert set(json.loads(out.read_text().splitlines()[0])) >= {*dg.KEY, "val", "test", "train", "seconds"}


def test_grid_placement_and_extension():
    assert sorted(dg.initial_grid(1000, -7, 0.36, 7)) == [-8.5, -8, -7.5, -7, -6.5, -6, -5.5]
    assert min(dg.initial_grid(8000, -7, 0.36, 3)) == -8.5     # centre -7 - 3 * 0.36 = -8.08 -> -8
    assert dg.extension({k: abs(k) for k in (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2)}) == []
    assert dg.extension({k: (k + 1) ** 2 for k in (-3, -2.5, -2, -1.5, -1)}) == [-0.5, 0.0]      # best at the high edge
    assert dg.extension({-1: 3.0, -0.5: 2.0, 0: float("inf")}) == [-1.5, 0.5]                    # one point each side
    assert dg.extension({k: float("inf") for k in (0, 0.5, 1)}) == [-0.5, -1.0]                  # all diverged: go lower


def test_extension_loop_brackets_every_seed(tmp_path, monkeypatch):
    optimum = lambda seed, T: -6 - 2.0 * (T == 2000) - 0.75 * seed       # seed 2 at T 2000 is 5 points below the grid
    monkeypatch.setattr(dg, "_work", stub_work(optimum))
    out = tmp_path / "sweep.jsonl"
    dg.sweep(sweep_args(out, ["--center", "-6", "--slope", "0", "--max-extend", "8"]))
    optima, _ = dg.seed_optima(dg.load(str(out)))
    fits_, excluded = optima[("mup", 0.5, "cosine")]
    assert excluded == {} and set(fits_) == {1000, 2000}
    for T, per_seed in fits_.items():
        assert per_seed == {s: pytest.approx(optimum(s, T)) for s in range(3)}


def test_max_extend_counts_from_the_initial_grid_and_unbracketed_is_loud(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dg, "_work", stub_work(lambda seed, T: -6 - 6.0 * (seed == 2)))         # seed 2: optimum 6 octaves below
    out = tmp_path / "sweep.jsonl"
    args = sweep_args(out, ["--center", "-6", "--slope", "0", "--max-extend", "2"])
    dg.sweep(args)
    rows = dg.load(str(out))
    assert min(r["log2_peak"] for r in rows) == -6.5 - 2 * 0.5                # initial grid -6.5..-5.5, two points below
    assert "UNBRACKETED" in capsys.readouterr().out
    dg.sweep(args)                                                           # a resume does not extend further
    assert dg.load(str(out)) == rows
    _, excluded = dg.seed_optima(rows)[0][("mup", 0.5, "cosine")]
    assert set(excluded) == {1000, 2000} and all("seed 2 unbracketed" in why for why in excluded.values())


def seed_rows(grids, T=1000, peaks=(-3, -2.5, -2, -1.5, -1, -0.5, 0)):
    """Rows of one cell: grids[seed] = optimum (a quadratic) or a callable peak -> val."""
    return [{"preset": "mup", "width": 0.5, "schedule": "cosine", "steps": T, "seed": s, "log2_peak": k,
             "val": g(k) if callable(g) else (k - g) ** 2} for s, g in grids.items() for k in peaks]


def test_seed_optima_bracketing_and_exclusions():
    ok = {0: -1.7, 1: -1.6, 2: -1.4}
    out = dg.seed_optima(seed_rows(ok))[0][("mup", 0.5, "cosine")]
    assert out[1] == {} and out[0][1000] == {s: pytest.approx(v) for s, v in ok.items()}
    edge = dg.seed_optima(seed_rows({**ok, 2: -0.2}))[0][("mup", 0.5, "cosine")][1]
    assert "seed 2 unbracketed" in edge[1000]                                   # best at index 5 of 7: one point above
    diverged = lambda k: float("inf") if k >= -1.5 else (k + 1.7) ** 2          # best -2, the points above it diverged: bracketed, but the fit is flagged
    assert "seed 2 fit extrapolated" in dg.seed_optima(seed_rows({**ok, 2: diverged}))[0][("mup", 0.5, "cosine")][1][1000]
    short = dg.seed_optima(seed_rows({0: -1.7, 1: -1.6}))[0][("mup", 0.5, "cosine")][1]
    assert "2 seeds < 3" in short[1000]
    rows = seed_rows(ok) + seed_rows({0: -1.7, 1: -1.6, 3: -1.5}, T=2000)       # T 2000 lacks seed 2 and has seed 3, T 1000 the reverse
    fits_, excluded = dg.seed_optima(rows)[0][("mup", 0.5, "cosine")]
    assert fits_ == {} and "seeds [3] absent" in excluded[1000] and "seeds [2] absent" in excluded[2000]


def test_load_skips_truncated_last_line_and_treats_nan_as_diverged(tmp_path, capsys):
    path = tmp_path / "sweep.jsonl"
    path.write_text('{"val": NaN, "seed": 0}\n{"val": 1.5, "seed": 1}\n{"val": 2.0, "se')
    rows = dg.load(str(path))
    assert [r["val"] for r in rows] == [float("inf"), 1.5] and "truncated" in capsys.readouterr().out
    assert dg.load(str(path), repair=True) == rows
    assert path.read_text().endswith('"seed": 1}\n')
    path.write_text('{"val": 1.0\n{"val": 2.0, "seed": 1}\n')
    with pytest.raises(json.JSONDecodeError):
        dg.load(str(path))


@pytest.mark.parametrize("name, p", [("cosine", 2), ("linear", 1), ("constant", 0)])
def test_schedule_endpoint_order(name, p):
    v = np.array([1e-3, 1e-2])
    slope = np.diff(np.log(schedule(name, 1 - v)))[0] / np.diff(np.log(v))[0]
    assert slope == pytest.approx(p, abs=1e-2)
    assert float(schedule(name, 0.0)) == 1.0


def test_conditional_maps_arithmetic():
    """Only the arithmetic of p23's conditional maps (cosine gamma -> q -> linear / constant gamma), not their truth."""
    g = Fraction(9, 25)
    q = q_of_gamma(g)
    assert (q, gamma_linear(q), gamma_constant(q)) == (Fraction(59, 48), Fraction(35, 83), Fraction(59, 107))
    assert (3 * q - 2) / (3 * q + 1) == g
    assert mapped_interval([0.3, 0.3, 0.3], 0.3, q_of_gamma)[0] == q_of_gamma(0.3)


def test_contrasts_are_the_documented_statistics():
    labels, L = contrasts(X)
    y = 2.0 - 0.4 * X
    assert dict(zip(labels, L @ y))["full"] == pytest.approx(0.4)
    assert dict(zip(labels, L @ (y + 0.1 * X ** 2)))["trend"] == pytest.approx(-0.2)     # local slope of 0.1 x^2 is 0.2 x + ..
    assert labels[:5] == [f"{1000 * 2 ** i}->{1000 * 2 ** (i + 1)}" for i in range(5)]


def test_fits_recover_power_law_and_cap():
    cap = np.minimum(-4.0, -4 - 0.5 * (X - 12.5))
    gamma, ss_power, ss_cap, brk = fits(np.stack([cap, -4 - 0.3 * (X - 10)]), X)
    assert gamma[1] == pytest.approx(0.3) and ss_power[1] == pytest.approx(0, abs=1e-12)
    assert ss_cap[0] < 1e-3 and brk[0] == pytest.approx(12.5, abs=0.05) and ss_power[0] > 0.1      # the break grid is 0.05 octave


def test_slope_bands_are_calibrated_separately_and_fire_on_a_real_slope():
    reps = 1000
    lo, hi = null_interval(reps)
    rng = np.random.default_rng(0)
    out = np.array([[(s["outside_t"], s["outside_flip"]) for s in slope_report(paired(rng, lambda x: -3 + 0 * x), X, 200, seed=i)] for i in range(reps)])
    rate = out.mean(0)                                             # statistics x (t band, seed-null band)
    assert (rate >= lo).all() and (rate <= hi).all(), rate
    L = contrasts(X)[1]
    full = len(L) - 2
    gamma = 0.1
    sd = np.sqrt(L[full] @ covariance() @ L[full])
    expected = expected_power(gamma, sd)
    assert 0.6 < expected < 0.99, expected                          # a power the test can distinguish from 1
    fired = np.array([[s["outside_t"], s["outside_flip"]] for s in
                      (next(s for s in slope_report(paired(rng, lambda x: -gamma * (x - X.mean())), X, 200, seed=i) if s["label"] == "full")
                       for i in range(reps))]).mean(0)
    assert_rate_at_least(fired[0], expected, reps)
    assert_rate_at_least(fired[1], expected, reps)


CAP = lambda x: np.minimum(-4.0, -4 - 0.5 * (x - 12.5))      # plateau to T = 2^12.5, then the engine's slope 1/2
POWER = lambda x: -4 - 0.3 * (x - 10)
P_KEYS = ("p_t_trend", "p_boot_delta_ss", "p_boot_trend")


def test_bend_tests_calibrated_under_power_law_and_fire_on_cap_data():
    reps = 500
    lo, hi = null_interval(reps)
    rng = np.random.default_rng(1)
    null = [bend_report(paired(rng, POWER), X, 200, seed=i) for i in range(reps)]
    for key in P_KEYS:                       # delta SS has a nonzero mean under the power law: only its bootstrap is calibrated
        assert lo <= np.mean([b[key] < LEVEL for b in null]) <= hi, key
    assert np.mean([bend_rejects(b) for b in null]) <= hi
    cap = [bend_report(paired(rng, CAP), X, 200, seed=i) for i in range(reps)]
    for key in ("p_t_delta_ss", *P_KEYS):
        assert np.mean([b[key] < LEVEL for b in cap]) > hi, key           # fires: well above the false-alarm interval
    # expected power of the paired t tests: trend exactly (linear), delta SS from a large simulation of per-seed values
    trend_row = contrasts(X)[1][-1]
    expected_trend = expected_power(CAP(X) @ trend_row, np.sqrt(trend_row @ covariance() @ trend_row), two_sided=False)
    big = paired(np.random.default_rng(5), CAP, 20000)
    _, ss_p, ss_c, _ = fits(big, X)
    expected_dss = expected_power((ss_p - ss_c).mean(), (ss_p - ss_c).std(), two_sided=False)
    assert_rate_at_least(np.mean([b["p_t_trend"] < LEVEL for b in cap]), expected_trend, reps)
    assert_rate_at_least(np.mean([b["p_t_delta_ss"] < LEVEL for b in cap]), expected_dss, reps)
