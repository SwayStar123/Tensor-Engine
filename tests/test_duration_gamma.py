"""Duration-gamma sweep (experiments/duration_gamma.py): the engine's gamma, the shipped cell path, the bracketing and
extension logic, and the calibration and power of its median- and mean-curve statistics (experiments/duration_stats.py)."""

from __future__ import annotations

import dataclasses
import json
import re
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binom, t as student

from experiments import duration_gamma as dg
from experiments.duration_stats import (
    DEFAULT_INTERVAL,
    LEVEL,
    MODE_MARGIN,
    ENDPOINT,
    contrasts,
    curve_report,
    fits,
    gamma_of_q,
    interval_summary,
    mapped_percentiles,
    mode_counts,
    operating_point,
    parabola_optima,
    percentile_ci,
    power_study,
    q_of_gamma,
    schedule,
    simulate_sweep,
    trajectories,
)
from experiments.reporting import quadratic_optimum
from tensor_engine.exponents import Mono

MATCHED_SCALE = dg.TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon

SLOPE = dg.engine_gamma("mup")
X = np.log2(1000 * 2 ** np.arange(6))


def null_interval(reps, level=LEVEL):
    """99% binomial interval of the false-alarm rate of a test of nominal level."""
    return binom.ppf(0.005, reps, level) / reps, binom.ppf(0.995, reps, level) / reps


def stub_work(optimum):
    """A _work that returns a quadratic loss around optimum(seed, steps) without training."""

    def work(job):
        val = (job["log2_peak"] - optimum(job["seed"], job["steps"])) ** 2
        return {**job, "val": val, "test": val, "train": val, "seconds": 0.0}

    return work


def sweep_args(out, extra=()):
    return dg.parser().parse_args(
        [
            "--steps",
            "1000,2000",
            "--points",
            "3",
            "--seeds",
            "0,1,2",
            "--widths",
            "0.5",
            "--schedules",
            "cosine",
            "--workers",
            "1",
            "--sweep-out",
            str(out),
            *extra,
        ]
    )


@pytest.fixture
def byte_shard(tmp_path, monkeypatch):
    """A synthetic byte corpus in place of the TinyStories shard, so the test needs no download."""
    from experiments import tinystories

    shard = tmp_path / "shard.txt"
    shard.write_bytes(np.random.default_rng(0).integers(32, 127, 200_000, dtype=np.uint8).tobytes())
    monkeypatch.setattr(tinystories, "path", lambda: str(shard))
    dg._data.cache_clear()
    yield
    dg._data.cache_clear()


def test_cell_runs_through_shipped_path_and_resumes(tmp_path, monkeypatch, byte_shard):
    monkeypatch.setattr(dg, "EVAL_BATCHES", 2)
    out = tmp_path / "sweep.jsonl"
    args = dg.parser().parse_args(
        [
            "--steps",
            "20,40",
            "--points",
            "3",
            "--seeds",
            "0,1",
            "--widths",
            "0.5",
            "--schedules",
            "cosine",
            "--workers",
            "1",
            "--max-extend",
            "0",
            "--sweep-out",
            str(out),
        ]
    )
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
    assert min(dg.initial_grid(8000, -7, 0.36, 3)) == -8.5  # centre -7 - 3 * 0.36 = -8.08 -> -8
    assert dg.extension({k: abs(k) for k in (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2)}) == []
    assert dg.extension({k: (k + 1) ** 2 for k in (-3, -2.5, -2, -1.5, -1)}) == [-0.5, 0.0]  # best at the high edge
    assert dg.extension({-1: 3.0, -0.5: 2.0, 0: float("inf")}) == [-1.5, 0.5]  # one point each side
    assert dg.extension({k: float("inf") for k in (0, 0.5, 1)}) == [-0.5, -1.0]  # all diverged: go lower


def test_extension_loop_brackets_every_seed(tmp_path, monkeypatch):
    optimum = lambda seed, T: -6 - 2.0 * (T == 2000) - 0.75 * seed  # seed 2 at T 2000 is 5 points below the grid
    monkeypatch.setattr(dg, "_work", stub_work(optimum))
    out = tmp_path / "sweep.jsonl"
    dg.sweep(sweep_args(out, ["--center", "-6", "--slope", "0", "--max-extend", "8"]))
    rows = dg.load(str(out))
    for T in (1000, 2000):
        for seed in range(3):
            grid = {r["log2_peak"]: r["val"] for r in rows if r["steps"] == T and r["seed"] == seed}
            assert dg.extension(grid) == []
            assert quadratic_optimum(list(grid), list(grid.values())).fit == pytest.approx(optimum(seed, T))


def test_max_extend_counts_from_the_initial_grid_and_unbracketed_is_loud(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        dg, "_work", stub_work(lambda seed, T: -6 - 6.0 * (seed == 2))
    )  # seed 2: optimum 6 octaves below
    out = tmp_path / "sweep.jsonl"
    args = sweep_args(out, ["--center", "-6", "--slope", "0", "--max-extend", "2"])
    dg.sweep(args)
    rows = dg.load(str(out))
    assert min(r["log2_peak"] for r in rows) == -6.5 - 2 * 0.5  # initial grid -6.5..-5.5, two points below
    assert "UNBRACKETED" in capsys.readouterr().out
    dg.sweep(args)  # a resume does not extend further
    assert dg.load(str(out)) == rows
    for T in (1000, 2000):
        assert dg.extension({r["log2_peak"]: r["val"] for r in rows if r["steps"] == T and r["seed"] == 2})


def seed_rows(grids, T=1000, peaks=(-3, -2.5, -2, -1.5, -1, -0.5, 0)):
    """Rows of one cell: grids[seed] = optimum (a quadratic) or a callable peak -> val."""
    return [
        {
            "preset": "mup",
            "width": 0.5,
            "schedule": "cosine",
            "steps": T,
            "seed": s,
            "log2_peak": k,
            "val": g(k) if callable(g) else (k - g) ** 2,
        }
        for s, g in grids.items()
        for k in peaks
    ]


def test_median_curves_use_the_grid_common_to_all_seeds():
    ok = {0: -1.7, 1: -1.6, 2: -1.4}
    extended = seed_rows(ok) + [r for r in seed_rows({2: -1.4}, peaks=(0.5, 1.0))]
    curves, excluded = dg.median_curves(extended)[("mup", 0.5, "cosine")]
    grid, vals = curves[1000]
    assert excluded == {} and list(grid) == [-3, -2.5, -2, -1.5, -1, -0.5, 0] and vals.shape == (3, 7)
    sparse = seed_rows(ok, peaks=(-3, -2.5)) + seed_rows({3: -1.5}, peaks=(-2, -1.5, -1))
    assert "grid points common to all seeds" in dg.median_curves(sparse)[("mup", 0.5, "cosine")][1][1000]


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


@pytest.mark.parametrize("name, p", ENDPOINT.items())
def test_schedule_endpoint_order(name, p):
    v = np.array([1e-3, 1e-2])
    slope = np.diff(np.log(schedule(name, 1 - v)))[0] / np.diff(np.log(v))[0]
    assert slope == pytest.approx(p, abs=1e-2)
    assert float(schedule(name, 0.0)) == 1.0


def test_conditional_maps_arithmetic():
    """Only the arithmetic of p23's conditional maps (cosine gamma -> q -> linear / constant gamma), not their truth."""
    g = Fraction(9, 25)
    q = q_of_gamma(g)
    assert gamma_of_q(q, ENDPOINT["cosine"]) == g
    assert (q, gamma_of_q(q, ENDPOINT["linear"]), gamma_of_q(q, ENDPOINT["constant"])) == (
        Fraction(59, 48),
        Fraction(35, 83),
        Fraction(59, 107),
    )


def test_contrasts_are_the_documented_statistics():
    labels, L = contrasts(X)
    y = 2.0 - 0.4 * X
    assert dict(zip(labels, L @ y))["full"] == pytest.approx(0.4)
    assert dict(zip(labels, L @ (y + 0.1 * X**2)))["trend"] == pytest.approx(
        -0.2
    )  # local slope of 0.1 x^2 is 0.2 x + ..
    assert labels[:5] == [f"{1000 * 2**i}->{1000 * 2 ** (i + 1)}" for i in range(5)]


def test_fits_recover_power_law_and_cap():
    cap = np.minimum(-4.0, -4 - SLOPE * (X - 12.5))
    gamma, ss_power, ss_cap, brk = fits(np.stack([cap, -4 - 0.3 * (X - 10)]), X, SLOPE)
    assert gamma[1] == pytest.approx(0.3) and ss_power[1] == pytest.approx(0, abs=1e-12)
    assert (
        ss_cap[0] < 1e-3 and brk[0] == pytest.approx(12.5, abs=0.05) and ss_power[0] > 0.1
    )  # the break grid is 0.05 octave


# Median-curve statistics on synthetic sweeps: 5 seeds x 5 Ts, quadratic-in-log-lr losses around a power-law optimum, run noise,
# and a slow mode (+0.1) that hits a (seed, T) with a probability growing in T, as a block of the low-lr end of the grid.
GRID_X = np.log2(1000 * 2 ** np.arange(5))
SLOW_P = np.linspace(0, 0.2, 5)
INTERVALS = ("percentile", "basic", "jackknife_t")
BOOT_DRAWS, REPS = (
    300,
    400,
)  # fewer bootstrap draws than the report's 2000 and 400 sweeps per rate keep the file under 60 s


def slow_sweep(rng, optimum, slow=True, n=5):
    """simulate_sweep at curvature 0.02, noise sd 0.003 and slow rate SLOW_P over the 7/9 of the grid a block covers."""
    op = [
        {"curvature": 0.02, "level_sd": 0.0, "sd": 0.003, "slow_rate": slow * p * 7 / 9, "slow_size": 0.1}
        for p in SLOW_P
    ]
    return simulate_sweep(rng, [optimum(x) for x in GRID_X], op, n, 9, 0.0)


def test_parabola_optima_is_quadratic_optimum_vectorised_and_flags_unusable_rows():
    rng = np.random.default_rng(0)
    grid = np.arange(-4, 5) * 0.5
    M = 0.3 * (grid - rng.uniform(-2.5, 2.5, (200, 1))) ** 2 + rng.normal(0, 0.02, (200, 9))
    opt, ok = parabola_optima(grid, M)
    for row, o, k in zip(M, opt, ok):
        ref = quadratic_optimum(list(grid), list(row))
        assert k == (ref.flag == "" and ref.fit is not None) and o == pytest.approx(ref.fit if k else ref.grid)
    assert (~ok).any() and ok.any()
    opt, ok = parabola_optima(grid, grid[None] ** 2 + grid[None])  # interior vertex
    assert ok[0] and opt[0] == pytest.approx(-0.5)
    opt, ok = parabola_optima(grid, grid[None] + 0.0)  # monotone: best at the left edge
    assert not ok[0] and opt[0] == grid[0]
    assert not parabola_optima(grid, np.where(np.arange(9) == 4, np.inf, grid**2)[None])[1][
        0
    ]  # non-finite neighbour: unusable


@pytest.mark.parametrize("boundary", [-2.0, 2.0])
def test_parabola_optima_returns_boundary_grid_best_as_unusable(boundary):
    grid = np.arange(-4, 5) * 0.5
    optima, ok = parabola_optima(grid, ((grid - boundary) ** 2 + 1)[None])
    assert optima.tolist() == [boundary]
    assert ok.tolist() == [False]


def test_mode_counts_count_runs_above_the_seed_median_margin():
    V = 1 + np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 1.2 * MODE_MARGIN, 1.2 * MODE_MARGIN],
            [0, 0.8 * MODE_MARGIN, 2 * MODE_MARGIN],
        ]
    )
    assert mode_counts(V).tolist() == [0, 1, 2]


def test_slow_sweep_hits_about_a_tenth_of_the_runs():
    rng = np.random.default_rng(0)
    hit = np.mean([slow_sweep(rng, lambda x: -4 - 0.3 * (x - 10))[1] for _ in range(300)])
    assert hit == pytest.approx(0.08, abs=0.01)


def test_median_gamma_intervals_cover_and_the_verdict_rule_does_not_over_alarm(capsys):
    gamma = 0.3
    optimum = lambda x: -4 - gamma * (x - 10)
    rng = np.random.default_rng(0)
    lo, hi = null_interval(REPS)
    cover, alarm = {}, {}
    for slow in (False, True):
        covered, excluded = {k: [] for k in INTERVALS}, []
        for i in range(REPS):
            curves, _ = slow_sweep(rng, optimum, slow)
            full = next(
                s for s in curve_report(curves, GRID_X, SLOPE, BOOT_DRAWS, seed=i)["slopes"] if s["label"] == "full"
            )
            for k in INTERVALS:
                covered[k].append(full[k][0] <= gamma <= full[k][1])
            excluded.append(all(not full[k][0] <= gamma <= full[k][1] for k in DEFAULT_INTERVAL))
        cover[slow], alarm[slow] = {k: float(np.mean(v)) for k, v in covered.items()}, float(np.mean(excluded))
    with capsys.disabled():
        print(
            f"\ncoverage of gamma = {gamma} at 5 seeds, nominal 95% (99% band {1 - hi:.3f}..{1 - lo:.3f}): {cover}; "
            f"verdict-rule false alarms {alarm} (bound {hi:.3f})"
        )
    for k in ("percentile", "jackknife_t"):
        assert all(1 - hi <= cover[slow][k] <= 1 - lo for slow in cover), (k, cover)
    assert all(a <= hi for a in alarm.values()), alarm  # every interval must exclude: only more conservative than each


def test_interval_summary_matches_hand_values_and_flags_a_shifted_bootstrap():
    draws = np.linspace(0, 1, 1001)
    d = interval_summary(0.9, draws, [0.8, 1.0, 0.9, 0.7, 1.1])
    q = percentile_ci(draws)
    assert d["basic"] == pytest.approx([1.8 - q[1], 1.8 - q[0]]) and d["bias"] == pytest.approx(-0.4) and d["bias_flag"]
    assert d["jack_range"] == [0.7, 1.1] and d["jack_se"] == pytest.approx(np.sqrt(0.8 * 0.1))
    assert d["jackknife_t"][1] - 0.9 == pytest.approx(student.ppf(0.975, 4) * d["jack_se"])
    assert not interval_summary(0.5, draws, [0.4, 0.6, 0.5, 0.45, 0.55])["bias_flag"]


def test_median_bend_test_is_not_anticonservative_under_power_law_and_fires_on_cap():
    hi = null_interval(REPS)[1]
    rng = np.random.default_rng(3)
    cases = {"power": lambda x: -4 - 0.3 * (x - 10), "cap": lambda x: min(-4.0, -4 - SLOPE * (x - 12.5))}
    rate = {}
    for name, optimum in cases.items():
        b = [curve_report(slow_sweep(rng, optimum)[0], GRID_X, SLOPE, BOOT_DRAWS, seed=i)["bend"] for i in range(REPS)]
        rate[name] = np.array([[v["p_delta_ss"] < LEVEL, v["p_trend"] < LEVEL, v["rejects"]] for v in b]).mean(0)
    assert (rate["power"] <= hi).all(), rate
    assert rate["power"][2] <= hi  # conservative, never anti-conservative, under the slow mode
    assert (rate["cap"][:2] > hi).all(), rate


def test_mapped_percentiles_handle_undefined_draws():
    value, lo, hi, undefined = mapped_percentiles(
        0.5, [0.2, 0.4, 0.6, 1.2], lambda g: q_of_gamma(g) if g < 1 else float("nan")
    )
    assert value == q_of_gamma(0.5) and lo == pytest.approx(q_of_gamma(0.2), rel=0.2) and undefined == 0.25


def test_report_prints_median_and_mean_reports_and_warns_on_fallback(tmp_path, capsys):
    rng = np.random.default_rng(0)
    rows = []
    for T, x in zip((1000, 2000, 4000, 8000), GRID_X):
        for s in range(3):
            for g in -3 + 0.5 * np.arange(7):  # optimum -6 is below the grid: every median curve is monotone
                rows.append(
                    {
                        "preset": "mup",
                        "width": 0.5,
                        "depth": 0.5,
                        "seq": 32,
                        "batch": 16,
                        "schedule": "cosine",
                        "steps": T,
                        "seed": s,
                        "log2_peak": float(g),
                        "val": float(0.1 * (g + 6) ** 2 + rng.normal(0, 0.001)),
                    }
                )
    path = tmp_path / "sweep.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    dg.report(
        dg.parser().parse_args(
            ["--report", "--sweep-out", str(path), "--draws", "200", "--summary-out", str(tmp_path / "s.json")]
        )
    )
    out = capsys.readouterr().out
    assert (
        "Estimand" in out
        and f"engine gamma (weak-force fixed-horizon rule, {SLOPE:g})" in out
        and "mean-curve NO optimum" in out
    )
    assert out.count("WARNING T") == 4 and "POINT ESTIMATE FELL BACK" in out
    summary = json.loads((tmp_path / "s.json").read_text())["mup|0.5|cosine"]
    assert summary["median"]["fallback"] == [1.0] * 4 and summary["engine_gamma"] == SLOPE


def test_operating_point_recovers_the_simulated_curvature_noise_level_and_slow_mode():
    rng = np.random.default_rng(0)
    truth = {"curvature": 0.01, "level_sd": 0.004, "sd": 0.005, "slow_rate": 0.1, "slow_size": 0.08}
    n, reps = 20, 25
    est = np.array(
        [
            [p[k] for k in truth]
            for _ in range(reps)
            for p in operating_point(simulate_sweep(rng, [-4.2] * 5, [truth] * 5, n, 9, 0.0)[0])[0]
        ]
    )  # 125 (sweep, T) estimates
    mean, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))
    # each estimate is unbiased for its parameter up to the stated approximations (median variance, MAD, quadratic window): 5 se + 3%
    assert (np.abs(mean - list(truth.values())) < 5 * se + 0.03 * np.array(list(truth.values()))).all(), (mean, se)
    no_slow = operating_point(simulate_sweep(rng, [-4.2] * 2, [{**truth, "slow_rate": 0}] * 2, n, 9, 0.0)[0])[0]
    assert no_slow[0]["slow_size"] == 0


def test_simulated_seeds_share_their_optimum_shift_across_T_and_the_shift_sd_is_recovered():
    rng = np.random.default_rng(0)
    quiet = {"curvature": 0.05, "level_sd": 0.0, "sd": 0.0, "slow_rate": 0.0, "slow_size": 0.0}
    curves, _ = simulate_sweep(rng, [-4.2, -4.7, -5.2], [quiet] * 3, 6, 9, 0.2)
    per_seed = np.array([parabola_optima(g, V)[0] - o for (g, V), o in zip(curves, [-4.2, -4.7, -5.2])])
    assert per_seed == pytest.approx(
        np.broadcast_to(per_seed[0], per_seed.shape)
    )  # the same offset per seed at every T
    assert per_seed[0].std() > 0.05
    noisy = {**quiet, "sd": 0.0005, "level_sd": 0.003}
    est = [operating_point(simulate_sweep(rng, [-4.2] * 5, [noisy] * 5, 20, 9, 0.2)[0])[1] for _ in range(40)]
    assert np.mean(est) == pytest.approx(0.2, rel=0.15)  # robust sd of 20 seeds, small optimum noise


def test_mean_curve_has_no_optimum_where_a_run_diverged():
    grid = np.arange(-4, 5) * 0.5
    V = 0.3 * (grid - 0.2) ** 2 + np.array([0.0, 0.01, 0.02, -0.01])[:, None]
    curves = [(grid, V)] * 4
    assert not any(curve_report(curves, GRID_X[:4], SLOPE, 20, reduce=np.mean, bend=False)["point_fallback"])
    V = V.copy()
    V[0, 4] = np.inf  # a diverged run at the best point
    assert (
        curve_report([(grid, V)] * 4, GRID_X[:4], SLOPE, 20, reduce=np.mean, bend=False)["point_fallback"] == [True] * 4
    )
    assert not any(curve_report([(grid, V)] * 4, GRID_X[:4], SLOPE, 20)["point_fallback"])  # the median ignores it


def test_engine_gamma_reads_the_duration_exponent_of_every_lr_and_refuses_undetermined_or_mixed(monkeypatch):
    geometry, _, d, _ = dg._derived("mup")
    lrs = [s.lr for s in dg.parameter_schedules(d, geometry.optimizer, MATCHED_SCALE).values()]
    assert SLOPE == dg.engine_gamma("mup") == -float(lrs[0].get("tokens")) and len({str(lr) for lr in lrs}) == 1
    geometry, _, d, _ = dg._derived("hyperp")       # its sphere-wrapped Adam reads a second moment of its own
    schedules = dg.parameter_schedules(d, geometry.optimizer, MATCHED_SCALE)
    undetermined = [name for name, s in schedules.items() if isinstance(s.lr, dg.Undetermined)]
    assert undetermined and len(undetermined) < len(schedules)
    with pytest.raises(ValueError, match=re.escape(f"lr undetermined for {undetermined}")):
        dg.engine_gamma("hyperp")
    real = dg.parameter_schedules

    def mixed(*args):                     # one parameter's lr with a different duration exponent
        schedules = real(*args)
        name, first = next(iter(schedules.items()))
        return {**schedules, name: dataclasses.replace(first, lr=first.lr + Mono.of(tokens=-1))}

    monkeypatch.setattr(dg, "parameter_schedules", mixed)
    with pytest.raises(ValueError, match="differ across parameters"):
        dg.engine_gamma("mup")


def test_trajectories_recover_a_power_law_and_a_cap():
    x = np.log2(1000 * 2 ** np.arange(6))
    capped = np.minimum(-4.0, -4 - SLOPE * (x - 12))
    power, _ = trajectories(-4 - 0.3 * (x - 10), x, SLOPE)
    cap, fit = trajectories(capped, x, SLOPE)
    assert power["power"] == pytest.approx(-4 - 0.3 * (x - 10))
    assert cap["cap"] == pytest.approx(capped, abs=0.01) and fit["C"] == pytest.approx(-4, abs=0.01)
    assert fit["T_c"] == pytest.approx(2**12, rel=0.05)


def test_verdict_discrimination_rises_with_seeds():
    x = GRID_X
    truths = {"flat": -4 + 0 * x, "steep": -4 - SLOPE * (x - x[0])}  # gamma 0 against the engine's
    op = [{"curvature": 0.02, "level_sd": 0.0, "sd": 0.04, "slow_rate": 0.0, "slow_size": 0.0}] * len(x)
    rate = {n: power_study(op, 0.0, x, truths, SLOPE, n, 9, 40, 150, seed=n)["flat"] for n in (5, 40)}
    full = rate[5]["labels"].index("full")
    assert (
        rate[40]["discrimination"][full] > 0.5
        and rate[40]["discrimination"][full] > rate[5]["discrimination"][full] + 0.2
    ), rate
