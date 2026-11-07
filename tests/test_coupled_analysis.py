import json
import math

import numpy as np
import pytest

from experiments import coupled_optimum, coupled_widths, verdicts
from experiments import coupling_stats as cs
from experiments.release import coord

WIDTHS = [128, 160, 192, 224, 256]
RATIOS = [w / WIDTHS[0] for w in WIDTHS]
LAW = 1 + 2 / np.square(RATIOS)    # RMS^2 = a + b r^-2: e 0, power 2, one drop of 1
SD = 0.03
RHO = {"independent": 0.0, "registered": 0.5, "coupled": 0.9}
SEEDS = 400
REPS = 200
OPTIMUM_SEEDS = 96
V0 = -3.75    # a grid point: the seed-mean vertices' offsets are then tiny and the weights equal
GRID = coupled_optimum.GRID
AXIS = [math.log2(w) for w in coupled_optimum.WIDTHS]


def equicorrelated(rho, size):
    return SD**2 * ((1 - rho) * np.eye(size) + rho)


def sampling_bound(seeds, ratio=1.0):
    """Four se of a ratio of two variance estimates (each se sqrt(2 / (n - 1)) of the estimate), relative."""
    return ratio * 4 * math.sqrt(4 / (seeds - 1))


def variance_bound(count):
    """Four se of one variance estimate from ``count`` Gaussian draws, relative."""
    return 4 * math.sqrt(2 / (count - 1))


def rate_bound(level, reps):
    """Four Monte Carlo se of a rejection rate at ``level``."""
    return 4 * math.sqrt(level * (1 - level) / reps)


def _rows(noise):
    rms = (LAW * (1 + noise)) ** 0.5    # seeds x widths
    fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, rms)
    row = {"arm": "engine", "quantity": "forward", "tensor": "x", "undetermined": None, "low_side": [fit],
           "rms": {str(w): rms[:, i].tolist() for i, w in enumerate(WIDTHS)}}
    return [row, {**row, "tensor": "skipped", "undetermined": "no single exponent", "low_side": []}]


def widths_record(seed=0):
    rng = np.random.default_rng(seed)
    designs = {design: {"criteria": _rows(rng.multivariate_normal(np.zeros(5), equicorrelated(rho, 5), size=SEEDS))}
               for design, rho in RHO.items()}
    return {"widths": WIDTHS, "designs": designs}


@pytest.fixture(scope="module")
def widths_result():
    return coupled_widths.analyse(widths_record(), reps=REPS)


def test_widths_reductions_match_equicorrelation(widths_result):
    """Equicorrelation leaves every contrast (Σc = 0) and the lack-of-fit trace at (1 − ρ) of the independent design's,
    so the factor against the coupled design is (1 − ρ_other) / (1 − ρ_coupled)."""
    (row,) = widths_result["rows"].values()
    for other in ("independent", "registered"):
        factor = (1 - RHO[other]) / (1 - RHO["coupled"])
        bound = sampling_bound(SEEDS, factor)
        key = f"{other}/coupled"
        assert row["slope_reduction"][key] == pytest.approx(factor, abs=bound)
        assert row["difference_reduction"][key] == pytest.approx([factor] * 4, abs=bound)
        assert row["fits"][0]["trace_reduction"][key] == pytest.approx(factor, abs=bound)


def test_widths_correlation_and_t_counts(widths_result):
    """The t count is `cs.t_count` at the known a = 1 and the known per-seed sd of a: the law's first coefficient is
    c·(1 + ε) with c the first row of the pseudo-inverse of the terms relative to the law's mean."""
    (row,) = widths_result["rows"].values()
    (fit,) = row["fits"]
    terms = np.stack([np.array(RATIOS) ** x for x in (0.0, -2.0)], axis=1) / LAW[:, None]
    c = np.linalg.pinv(terms)[0]
    tolerance = variance_bound(SEEDS) / 2    # the sd's relative error is half the variance's
    for design, rho in RHO.items():
        assert row["designs"][design]["mean_correlation"] == pytest.approx(rho, abs=0.1)
        level = widths_result["levels"][design]
        sd = math.sqrt(c @ equicorrelated(rho, 5) @ c)
        assert cs.t_count(1.0, sd / (1 + tolerance), level) <= fit["designs"][design]["t_count"]["n"] \
            <= cs.t_count(1.0, sd * (1 + tolerance), level)
    assert widths_result["levels"] == {design: coord.test_level(1) for design in RHO}


def test_widths_calibration(widths_result):
    """Equicorrelation puts the shared noise in the law's span (a relative 1 is in it), so Hotelling's F is at its level
    on the law and the naive F, whose pure error carries the shared noise, is at or below it."""
    (fit,) = next(iter(widths_result["rows"].values()))["fits"]
    bound = rate_bound(coupled_widths.CALIBRATION_LEVEL, REPS)
    for design in ("coupled", "registered"):
        rates, reason = fit["calibration"][design]
        assert reason is None
        assert rates["hotelling"][0] == pytest.approx(coupled_widths.CALIBRATION_LEVEL, abs=bound)
        assert rates["naive"][0] <= coupled_widths.CALIBRATION_LEVEL + bound


def test_widths_calibrate_reports_too_few_seeds():
    rates, reason = coupled_widths.calibrate(_rows(np.random.default_rng(0).normal(0, SD, (5, 5)))[0]["low_side"][0],
                                             equicorrelated(0.5, 5), 3, 5, np.random.default_rng(0))
    assert rates is None and "3 seeds, 3 df" in reason


def test_widths_skipped_rows_are_listed_with_reasons(widths_result):
    text = coupled_widths.render(widths_result)
    assert "| engine | forward | x |" in text
    assert "skipped" not in text.split("\n\n")[1]
    assert "- skipped engine forward skipped: undetermined in independent: no single exponent; registered: no single " \
           "exponent; coupled: no single exponent" in text
    assert "conformance tests not counted" in text


def test_widths_rows_must_match_across_designs():
    record = widths_record()
    record["designs"]["coupled"]["criteria"] = record["designs"]["coupled"]["criteria"][:1]
    with pytest.raises(ValueError, match="different rows"):
        coupled_widths.analyse(record, reps=1)


def test_widths_independent_seeds_must_stay_below_1000():
    with pytest.raises(ValueError, match="collides"):
        coupled_widths.measure_designs(None, WIDTHS, range(1, 1001), ["independent"], None, {})


def test_widths_records_merge_only_when_they_agree():
    base = {"arch": "llama", "widths": WIDTHS, "steps": 10, "seeds": [1, 2], "device": "cpu"}
    a, b = {**base, "designs": {"independent": 1}}, {**base, "designs": {"coupled": 2}}
    assert coupled_widths.merge_records([a, b])["designs"] == {"independent": 1, "coupled": 2}
    for key, value in (("steps", 11), ("seeds", [1]), ("widths", [1]), ("arch", "gpt")):
        with pytest.raises(ValueError, match=key):
            coupled_widths.merge_records([a, {**b, key: value}])
    with pytest.raises(ValueError, match="more than one"):
        coupled_widths.merge_records([a, a])


def optimum_record(shifts, seeds=OPTIMUM_SEEDS):
    """Losses 1 + 2 (x − v)² (a parabola per curve: its fitted vertex is exact) with vertex V0 + shift, per design
    ``shifts`` (seeds x widths)."""
    designs = {design: {"losses": {str(w): {str(x): (1 + 2 * (x - V0 - s[:, i]) ** 2).tolist() for x in GRID}
                                  for i, w in enumerate(coupled_optimum.WIDTHS)}} for design, s in shifts.items()}
    return {"widths": list(coupled_optimum.WIDTHS), "grid": list(GRID), "seeds": seeds, "designs": designs}


def draw_shifts(rng, rho, seeds=OPTIMUM_SEEDS):
    return rng.multivariate_normal(np.zeros(3), equicorrelated(rho, 3), size=seeds)


@pytest.fixture(scope="module")
def optimum_case():
    rng = np.random.default_rng(0)
    shifts = {design: draw_shifts(rng, rho) for design, rho in RHO.items()}
    return shifts, coupled_optimum.analyse(optimum_record(shifts), reps=REPS)


def test_optimum_jackknife_is_exact_for_a_linear_statistic(optimum_case):
    """The seed-mean curve's vertex is the mean of the per-seed vertices (one curvature), a linear statistic: its
    delete-one-seed jackknife variance is the sample variance over n, exactly."""
    shifts, result = optimum_case
    for design, s in shifts.items():
        mean_curve = result["designs"][design]["mean_curve"]
        np.testing.assert_allclose(mean_curve["vertex_variance"], s.var(axis=0, ddof=1) / len(s), rtol=1e-6)
        np.testing.assert_allclose(mean_curve["vertices"], V0 + s.mean(axis=0), atol=1e-9)


def test_optimum_jackknife_slope_variance_matches_replicates():
    """Over independent replicate records the mean jackknife variance of the drift slope is the variance of the slope
    across replicates, to four se of the latter's estimate (the slope is linear up to the vertex weights)."""
    rng, count, seeds = np.random.default_rng(1), 400, 24
    slopes, jackknife = [], []
    for _ in range(count):
        mean_curve = coupled_optimum.mean_curve_statistics(optimum_record({"coupled": draw_shifts(rng, 0.5, seeds)}, seeds),
                                                           "coupled")
        slopes.append(mean_curve["slope"])
        jackknife.append(mean_curve["slope_variance"])
    assert np.mean(jackknife) == pytest.approx(np.var(slopes, ddof=1), rel=variance_bound(count))


def test_optimum_reduction_and_count(optimum_case):
    """With equal weights the slope contrast has Σc = 0: its variance is (1 − ρ) of the independent design's, and the
    mean's SD²(1 − ρ) / 2 / n for the known per-seed covariance."""
    _, result = optimum_case
    for other in ("independent", "registered"):
        factor = (1 - RHO[other]) / (1 - RHO["coupled"])
        assert result["reduction"][f"{other}/coupled"] == pytest.approx(factor, abs=sampling_bound(OPTIMUM_SEEDS, factor))
    for design, rho in RHO.items():
        mean_curve = result["designs"][design]["mean_curve"]
        assert mean_curve["slope_variance"] == pytest.approx(SD**2 * (1 - rho) / 2 / OPTIMUM_SEEDS,
                                                             rel=variance_bound(OPTIMUM_SEEDS))
        spread = math.sqrt(OPTIMUM_SEEDS * mean_curve["slope_variance"])
        assert mean_curve["count"]["n"] == cs.drift_count(coupled_optimum.TAU, spread, verdicts.LEVEL)


def test_optimum_calibration_is_at_level(optimum_case):
    """The per-seed TOST's t is exact at the tolerance, so its rate there is the level."""
    _, result = optimum_case
    assert set(result["calibration"]) == {0.125, -0.125}
    bound = rate_bound(coupled_optimum.CALIBRATION_LEVEL, REPS)
    for rates in result["calibration"].values():
        assert rates["per_seed"][0] == pytest.approx(coupled_optimum.CALIBRATION_LEVEL, abs=bound)


def test_optimum_divergence_and_edge_minima_are_reported_apart():
    rng = np.random.default_rng(2)
    shifts = {"coupled": draw_shifts(rng, 0.5)}
    record = optimum_record(shifts)
    losses = record["designs"]["coupled"]["losses"]
    losses["32"][str(GRID[0])][0] = float("nan")    # seed 0 diverged at the lowest lr
    losses["64"][str(GRID[-1])][1] = float("inf")
    for x in GRID:    # seed 2's curve at width 128 falls with lr: its minimum is the grid edge, nothing diverged
        losses["128"][str(x)][2] = 5 - x
    result = coupled_optimum.analyse(record, reps=1)["designs"]["coupled"]
    assert [(f["width"], f["diverged"], f["edge"]) for f in result["failures"]] == [(32, 1, 0), (64, 1, 0), (128, 0, 1)]
    assert result["per_seed"]["excluded"] == 1 and result["mean_curve"]["seeds"] == OPTIMUM_SEEDS
    text = coupled_optimum.render(coupled_optimum.analyse(record, reps=1))
    assert "| coupled | 32 | 1 | 0 |" in text and "same fixed val split" in text


def test_optimum_too_few_interior_seeds_is_reported():
    rng = np.random.default_rng(3)
    record = optimum_record({"independent": draw_shifts(rng, 0.0, 4)}, 4)
    losses = record["designs"]["independent"]["losses"]
    for x in GRID:
        for seed in (0, 1):
            losses["32"][str(x)][seed] = 5 - x
    per_seed = coupled_optimum.analyse(record, reps=1)["designs"]["independent"]["per_seed"]
    assert per_seed["seeds"] == 2 and per_seed["excluded"] == 2 and "reason" in per_seed


def test_optimum_tolerance():
    assert coupled_optimum.TAU == verdicts.drift_tolerance(2) == 0.125


def test_optimum_seed_scheme_bounds():
    coupled_optimum.check_scheme(999, [0] * 100, [0] * 100)
    for args in ((1000, [0], [0]), (1, [0] * 101, [0]), (1, [0], [0] * 101)):
        with pytest.raises(ValueError, match="collide"):
            coupled_optimum.check_scheme(*args)


def test_optimum_stale_runs_are_refused(tmp_path):
    config = {"seed": 1, "log2_lr": -3.0, "data_dir": "/elsewhere"}
    assert coupled_optimum.reusable(tmp_path, config) is None
    (tmp_path / "config.json").write_text(json.dumps({**config, "extra": 1, "data_dir": "/here"}))
    (tmp_path / "final.json").write_text(json.dumps({"val_loss": 3.5}))
    assert coupled_optimum.reusable(tmp_path, config) == 3.5
    with pytest.raises(ValueError, match="another config"):
        coupled_optimum.reusable(tmp_path, {**config, "log2_lr": -2.0})


def test_optimum_identity_is_checked(tmp_path):
    current = {"commit": "a", "edits": "b", "steps": 1}
    coupled_optimum.check_identity(tmp_path / "root", current)
    coupled_optimum.check_identity(tmp_path / "root", current)
    with pytest.raises(ValueError, match="not this run's"):
        coupled_optimum.check_identity(tmp_path / "root", {**current, "commit": "c"})
    (tmp_path / "old" / "runs").mkdir(parents=True)
    with pytest.raises(ValueError, match="unknown"):
        coupled_optimum.check_identity(tmp_path / "old", current)
    with pytest.raises(ValueError, match="git cannot"):
        coupled_optimum.check_identity(tmp_path / "new", {**current, "edits": None})
