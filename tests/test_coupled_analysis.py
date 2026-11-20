import json
import math
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy import stats

from experiments import coupled_optimum, coupled_widths, verdicts
from experiments import coupling_stats as cs
from experiments.release import analyze, arms, collect, coord, sweep
from experiments.release import seeds as release_seeds
from tensor_engine import crossover

WIDTHS = [128, 160, 192, 224, 256]
RATIOS = [w / WIDTHS[0] for w in WIDTHS]
LAW = 1 + 2 / np.square(RATIOS)    # RMS^2 = a + b r^-2: e 0, power 2, one drop of 1
SD = 0.03
RHO = {"independent": 0.0, "registered": 0.5, "coupled": 0.9}
SEEDS = 400
REPS = 200
OPTIMUM_SEEDS = 96
PIPELINE_REPS = 100    # draws per seed count of the simulated gate counts in the tests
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
    row = {"arm": "engine", "quantity": "forward", "tensor": "x", "undetermined": None, "reported": False,
           "direction": crossover.LOWERS,
           "slope": None, "low_side": [fit], "rms": {str(w): rms[:, i].tolist() for i, w in enumerate(WIDTHS)}}
    return [row, {**row, "tensor": "skipped", "undetermined": "no single exponent", "low_side": []}]


def widths_record(seed=0):
    rng = np.random.default_rng(seed)
    designs = {design: {"criteria": _rows(rng.multivariate_normal(np.zeros(5), equicorrelated(rho, 5), size=SEEDS))}
               for design, rho in RHO.items()}
    return {"arch": "llama", "widths": WIDTHS, "steps": 10, "seeds": list(range(1, SEEDS + 1)), "designs": designs}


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
    c·(LAW (1 + ε)) with c the first row of the pseudo-inverse of the terms relative to the law's leading power r^0 = 1
    (`coord.low_side`'s fixed normaliser)."""
    (row,) = widths_result["rows"].values()
    (fit,) = row["fits"]
    terms = np.stack([np.array(RATIOS) ** x for x in (0.0, -2.0)], axis=1)
    c = np.linalg.pinv(terms)[0] * LAW
    tolerance = variance_bound(SEEDS) / 2    # the sd's relative error is half the variance's
    for design, rho in RHO.items():
        assert row["designs"][design]["mean_correlation"] == pytest.approx(rho, abs=0.1)
        level = widths_result["level"]
        sd = math.sqrt(c @ equicorrelated(rho, 5) @ c)
        assert cs.t_count(1.0, sd / (1 + tolerance), level) <= fit["designs"][design]["t_count"]["n"] \
            <= cs.t_count(1.0, sd * (1 + tolerance), level)
    assert widths_result["level"] == coord.pass_level(0)


def exclusion_power(row, n, level):
    """The decay exclusion's exact power (`coord.decay_exclusion`, Hotelling's T² of the decayed coordinates, a
    noncentral F) at ``n`` seeds and ``level`` on an exact-law ``row``'s fitted curve with its seeds' covariance, as
    `coupled_widths.rejections` draws it."""
    fit = row["low_side"][0]
    rms = np.array([row["rms"][str(w)] for w in WIDTHS]).T
    mapping = np.asarray(coupled_widths.with_decayed(fit, rms, -coord.DECAY)["decayed"]["map"])
    lead = np.asarray(RATIOS) ** float(fit["exponents"][0])
    mean, cov = mapping.T @ fit["curve"], mapping.T @ (np.asarray(fit["sigma"]) * np.outer(lead, lead)) @ mapping
    p = len(mean)
    return release_seeds.ncf_sf(stats.f.isf(level, p, n - p), p, n - p, n * mean @ np.linalg.solve(cov, mean))


def test_widths_calibration(widths_result):
    """An exact law (null set {0}): on the law the shipped lack-of-fit test rejects at its level (Hotelling's T² is
    exact there); the decay exclusion rejects the law at its exact power (`exclusion_power`) and the law times d, in
    d⊙K, at its level."""
    (row,) = widths_result["rows"].values()
    (fit,) = row["fits"]
    level = coupled_widths.CALIBRATION_LEVEL
    bound = rate_bound(level, REPS)
    for design in ("coupled", "registered"):
        found = fit["calibration"][design]
        assert found["reason"] is None
        assert set(found["value"]) == {"law", "exclusion at the law", "exclusion at its decay"}
        rates = found["value"]
        assert rates["law"][0] == pytest.approx(level, abs=bound)
        assert rates["exclusion at its decay"][0] == pytest.approx(level, abs=bound)
        recorded = next(r for r in widths_record()["designs"][design]["criteria"] if r["low_side"])
        power = exclusion_power(recorded, SEEDS, level)
        assert rates["exclusion at the law"][0] == pytest.approx(power, abs=rate_bound(power, REPS) + 1 / REPS)
        assert rates["exclusion at the law"][0] > level + bound


TIE = {"rate": "1", "atoms": [[], [["1/2", 4.0]], [["1", 4.0]]]}     # `coord.mix_atoms` of a tie, beta ≤ 4


def mixed_fit(seeds=40, seed=1, mix=TIE):
    """A low-side fit of LAW at equicorrelated noise read as a mix (``mix``) to the order leaving p = 1 at five widths
    (drops 1/2, 1, 3/2)."""
    rms = (LAW * (1 + np.random.default_rng(seed).multivariate_normal(np.zeros(5), equicorrelated(0.5, 5),
                                                                      size=seeds))) ** 0.5
    return coord.low_side(0, 2.0, [0.5, 1.0, 1.5], RATIOS, rms, mix)


def test_null_means_are_the_law_and_the_edges_of_the_null_cone():
    """A mix: the law and the two atoms whose cross-section slopes are the numerical cone's ends at the law's curve
    (`coord.cone_generators`), each scaled to the curve at the last width; an exact law: the law alone."""
    fit = mixed_fit()
    curve = np.asarray(fit["curve"])
    means = coupled_widths.null_means(fit)
    assert list(means) == ["law", "edge low", "edge high"] and means["law"].tolist() == fit["curve"]
    mapping = np.column_stack([np.eye(5)[-1], coord.lack_of_fit_basis(fit["exponents"], RATIOS, curve)]) / curve[:, None]
    low, high = coord.cross_section(coord.cone_generators(fit, mapping))
    for name, slope in (("edge low", low), ("edge high", high)):
        z = mapping.T @ means[name]
        assert z[1] / z[0] == pytest.approx(slope, abs=1e-12) and means[name][-1] == pytest.approx(curve[-1])
    exact = {key: value for key, value in fit.items() if key not in ("mix", "map", "samples")}
    assert list(coupled_widths.null_means(exact)) == ["law"]


def test_calibrate_holds_the_level_at_the_null_cones_edges():
    """A mix at p = 1 (`mixed_fit`), 40 seeds: on the law and on either edge of its null cone the shipped test rejects
    at most at the level (two-cone T±, certified), and the larger edge rate is at least half of it (an empirical check
    that the level binds there)."""
    fit = mixed_fit()
    level, reps = coupled_widths.CALIBRATION_LEVEL, 2000
    rates = coupled_widths.calibrate(fit, 40, level, reps, -coord.DECAY)
    edges = [rate for name, (rate, _, _) in rates.items() if name.startswith("edge")]
    assert len(edges) == 2 and all(rate <= level + rate_bound(level, reps) for rate in edges + [rates["law"][0]])
    assert max(edges) >= level / 2 - rate_bound(level, reps)


def test_the_decay_exclusion_counts_only_certified_rejections_and_the_lack_of_fit_fails_on_undetermined(monkeypatch):
    """Every certificate undetermined (`coord.lack_of_fit` patched): the fail-class lack of fit fails on each draw
    (`coord.lack_of_fit_fails`), the decay exclusion rejects on none (only a certified rejection excludes the decay), and
    both report the undetermined rate."""
    fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, LAW ** 0.5 * (1 + 0.01 * np.random.default_rng(2).standard_normal(
        (40, len(RATIOS)))))
    undecided = {"D2": math.nan, "D2_threshold": 1.0, "D2_reading": "undetermined", "D2_rejects": False,
                 "D2_undetermined": True}
    monkeypatch.setattr(coord, "lack_of_fit", lambda found, level: undecided)
    rates = coupled_widths.calibrate(fit, 10, 0.05, 4, -coord.DECAY)
    assert rates["law"] == (1.0, 0.0, 1.0)
    assert rates["exclusion at the law"] == rates["exclusion at its decay"] == (0.0, 0.0, 1.0)
    assert "(undetermined 1.000)" in coupled_widths.rate_text(rates["law"])


def test_widths_calibrate_reports_too_few_seeds():
    """p = 3 lack-of-fit df (the exact law of two terms at 5 widths) need more than 3 seeds."""
    rms = (LAW * (1 + np.random.default_rng(1).multivariate_normal(np.zeros(5), equicorrelated(0.5, 5),
                                                                   size=40))) ** 0.5
    found = coupled_widths.valued(coupled_widths.calibrate, "", coord.low_side(0.0, 2.0, [1.0], RATIOS, rms), 3, 0.05, 5,
                                   -coord.DECAY)
    assert found["value"] is None and "3 seeds leave the covariance of the 3 lack-of-fit coordinates singular" in (
        found["reason"])


def test_widths_skipped_rows_are_listed_with_reasons(widths_result):
    text = coupled_widths.render(widths_result)
    assert "| engine | forward | x |" in text
    assert "skipped" not in text.split("\n\n")[1]
    assert "- skipped engine forward skipped: undetermined in independent: no single exponent; registered: no single " \
           "exponent; coupled: no single exponent" in text
    assert "the gate's first look's pass-class level" in text
    assert text.count(coupled_widths.CONDITIONAL) == 3    # the counts', the calibration's and the gate's captions
    assert coupled_widths.ESTIMATE not in text and "≈" not in text    # every count of the power rule is exact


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


def _analyse_optimum(record, reps, controls=None):
    """Run the real analysis and record its zero-drift fixed gate counts."""
    calls = []
    gate_counted = coupled_optimum.gate_counted

    def counted(cube, grid, widths, reps, seed=0, slope=0.0, test="fixed"):
        if slope != 0.0 or test != "fixed":
            return gate_counted(cube, grid, widths, reps, seed, slope, test)
        losses = cube.copy()
        settings = (tuple(grid), tuple(widths), reps, seed)
        found = gate_counted(cube, grid, widths, reps, seed, slope, test)
        calls.append((losses, settings, deepcopy(found)))
        return found

    with patch.object(coupled_optimum, "gate_counted", counted):
        result = coupled_optimum.analyse(record, reps=reps, controls=controls, pipeline_reps=PIPELINE_REPS)
    return result, calls


def _recorded_gate_count(calls, record, design, skip=0):
    """Check the count's inputs; `test_gate_pipeline_fixes_a_nearly_noiseless_zero_drift_at_two_compared_seeds` checks its value."""
    losses = record["designs"][design]["losses"]
    expected = np.array([[losses[str(w)][str(x)][skip:] for x in GRID] for w in coupled_optimum.WIDTHS])
    (call,) = [call for call in calls if np.array_equal(call[0], expected)]
    _, settings, found = call
    assert settings == (tuple(GRID), tuple(coupled_optimum.WIDTHS), PIPELINE_REPS, 0)
    return found


@pytest.fixture(scope="module")
def optimum_case():
    rng = np.random.default_rng(0)
    shifts = {design: draw_shifts(rng, rho) for design, rho in RHO.items()}
    result, calls = _analyse_optimum(optimum_record(shifts), REPS)
    return shifts, result, calls


def test_optimum_jackknife_is_exact_for_a_linear_statistic(optimum_case):
    """The seed-mean curve's vertex is the mean of the per-seed vertices (one curvature), a linear statistic: its
    delete-one-seed jackknife variance is the sample variance over n, exactly."""
    shifts, result, _ = optimum_case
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
        record = optimum_record({"coupled": draw_shifts(rng, 0.5, seeds)}, seeds)
        mean_curve = coupled_optimum.mean_curve_statistics(coupled_optimum.losses_cube(record, "coupled"), GRID,
                                                           coupled_optimum.WIDTHS)
        slopes.append(mean_curve["slope"])
        jackknife.append(mean_curve["slope_variance"])
    assert np.mean(jackknife) == pytest.approx(np.var(slopes, ddof=1), rel=variance_bound(count))


def test_optimum_reduction_and_count(optimum_case):
    """With equal weights the slope contrast has Σc = 0: its variance is (1 − ρ) of the independent design's, and the
    mean's SD²(1 − ρ) / 2 / n for the known per-seed covariance."""
    shifts, result, calls = optimum_case
    record = optimum_record(shifts)
    for other in ("independent", "registered"):
        factor = (1 - RHO[other]) / (1 - RHO["coupled"])
        assert result["reduction"][f"{other}/coupled"] == pytest.approx(factor, abs=sampling_bound(OPTIMUM_SEEDS, factor))
    for design, rho in RHO.items():
        mean_curve = result["designs"][design]["mean_curve"]
        assert mean_curve["slope_variance"] == pytest.approx(SD**2 * (1 - rho) / 2 / OPTIMUM_SEEDS,
                                                             rel=variance_bound(OPTIMUM_SEEDS))
        assert result["designs"][design]["gate"] == _recorded_gate_count(calls, record, design)


def test_optimum_calibration_is_at_level(optimum_case):
    """The per-seed TOST's t is exact at the tolerance, so its rate there is the level; the gate's pipeline holds its
    level at ±τ (fixed) and 0 (falls) at every count it is run at, and fires at drift 0 at its count."""
    _, result, _ = optimum_case
    assert set(result["calibration"]) == {"registered", "coupled"}
    bound = rate_bound(coupled_optimum.CALIBRATION_LEVEL, REPS)
    for design, found in result["calibration"].items():
        assert set(found["rates"]) == {0.125, -0.125}
        for rates in found["rates"].values():
            assert set(rates) == {"per_seed"}
            assert rates["per_seed"][0] == pytest.approx(coupled_optimum.CALIBRATION_LEVEL, abs=bound)
        count = result["designs"][design]["gate"]["n"]
        gate = found["gate"]["value"]["rates"]
        assert sorted((r["slope"], r["test"], r["n"]) for r in gate) == sorted(
            (s, t, n) for s, t in ((0.125, "fixed"), (-0.125, "fixed"), (0.0, "fixed"), (0.0, "falls"))
            for n in {2, 3, count})
        for r in gate:
            if r["slope"] or r["test"] == "falls":
                assert r["null pass"] is None or r["null pass"] <= coupled_optimum.CALIBRATION_LEVEL + bound
        power = next(r["pass"] for r in gate if r["slope"] == 0.0 and r["test"] == "fixed" and r["n"] == count)
        assert power >= verdicts.POWER - bound


def test_optimum_divergence_and_edge_minima_are_reported_apart():
    rng = np.random.default_rng(2)
    shifts = {"coupled": draw_shifts(rng, 0.5)}
    record = optimum_record(shifts)
    losses = record["designs"]["coupled"]["losses"]
    losses["32"][str(GRID[0])][0] = float("nan")    # seed 0 diverged at the lowest lr
    losses["64"][str(GRID[-1])][1] = float("inf")
    for x in GRID:    # seed 2's curve at width 128 falls with lr: its minimum is the grid edge, nothing diverged
        losses["128"][str(x)][2] = 5 - x
    analysis = coupled_optimum.analyse(record, reps=1, pipeline_reps=PIPELINE_REPS)
    result = analysis["designs"]["coupled"]
    assert [(f["width"], f["diverged"], f["edge"]) for f in result["failures"]] == [(32, 1, 0), (64, 1, 0), (128, 0, 1)]
    assert result["per_seed"]["excluded"] == 1 and result["mean_curve"]["seeds"] == OPTIMUM_SEEDS
    text = coupled_optimum.render(analysis)
    assert "| coupled | 32 | 1 | 0 |" in text and "same fixed val split" in text


def test_optimum_too_few_interior_seeds_is_reported():
    rng = np.random.default_rng(3)
    record = optimum_record({"independent": draw_shifts(rng, 0.0, 4)}, 4)
    losses = record["designs"]["independent"]["losses"]
    for x in GRID:
        for seed in (0, 1):
            losses["32"][str(x)][seed] = 5 - x
    per_seed = coupled_optimum.analyse(record, reps=1, pipeline_reps=PIPELINE_REPS)["designs"]["independent"]["per_seed"]
    assert per_seed["seeds"] == 2 and per_seed["excluded"] == 2 and "reason" in per_seed


def parabolas(shifts):
    """Mean losses 1 + 2 (x − V0 − s)² over GRID, one row per width's shift s."""
    return np.array([1 + 2 * (np.asarray(GRID) - V0 - s) ** 2 for s in shifts])


def cubics(asymmetry, shifts=(0.2, -0.1, 0.15)):
    """Mean losses 1 + 2u² + c u³, u = x − V0 − s, over GRID: one row per width's asymmetry c and shift s."""
    u = np.asarray(GRID)[None] - V0 - np.asarray(shifts)[:, None]
    return 1 + 2 * u**2 + np.asarray(asymmetry)[:, None] * u**3


@pytest.mark.parametrize("slope", [0.0, 0.125, -0.3])
@pytest.mark.parametrize("asymmetry", [(0.0, 0.0, 0.0), (0.0, 0.8, -0.8)])
def test_drifting_curves_put_the_interpolant_optima_on_the_drift_line_through_their_mean(slope, asymmetry):
    curves = coupled_optimum.drifting_curves(GRID, AXIS, cubics(asymmetry), slope)
    optima = [verdicts.interpolant_optimum(GRID, curve) for curve in curves]
    assert np.diff(optima) == pytest.approx([slope, slope], abs=1e-9)    # AXIS steps by one doubling
    assert np.mean(optima) == pytest.approx(V0 + 0.25 / 3, abs=1e-9)    # the cubics' own minima, exact for the spline


def test_gate_pipeline_fixes_a_nearly_noiseless_zero_drift_at_two_compared_seeds():
    """Loss noise sd 1e-6: every compared seed's slopes and gaps match, so the reaches close on the optima."""
    mean = coupled_optimum.drifting_curves(GRID, AXIS, parabolas([0.2, 0.0, -0.3]), 0.0)
    cube = mean[:, :, None] + 1e-6 * np.random.default_rng(5).standard_normal((3, len(GRID), 24))
    assert coupled_optimum.gate_count(cube, GRID, coupled_optimum.WIDTHS, 200) == {
        "n": 2, "band": [2, 2], "monotone": True, "se": math.sqrt(verdicts.POWER * (1 - verdicts.POWER) / 200)}


def iid(widths, sd):
    """Independent loss noise of sd ``sd`` on every run of a `coupled_optimum.GateLaw`."""
    return sd**2 * np.eye(len(widths) * len(coupled_optimum.law_offsets()))


def cubic_shape(asymmetry):
    return lambda k, x: 1 + 2 * x**2 + asymmetry[k] * x**3


TAU = analyze.drift_tolerance("llama")


@pytest.mark.parametrize("slope", [TAU, -TAU])
def test_gate_pipeline_holds_its_level_at_the_tolerance(slope):
    """Through the collector at looks of 2 and 8 compared seeds: a drift of ±τ is declared fixed at some look at most
    at the level. The extended grid's spline keeps every draw's truth in the null."""
    shape, widths, reps = cubic_shape((0.0, 0.0, 0.0)), coupled_optimum.WIDTHS, 1000
    rates = coupled_optimum.gate_rates(coupled_optimum.curve_law(widths, shape, slope, iid(widths, 0.05)), reps,
                                       looks=(2, 8))
    assert rates["null"] == 1 and rates["null pass"] <= verdicts.LEVEL + rate_bound(verdicts.LEVEL, reps)


def test_gate_pipeline_holds_its_level_at_zero_drift_for_falls():
    """At looks of 2 and 8 compared seeds a flat optimum is shown falling at most at the level."""
    shape, widths, reps = cubic_shape((0.0, 0.0, 0.0)), coupled_optimum.WIDTHS, 1000
    rates = coupled_optimum.gate_rates(coupled_optimum.curve_law(widths, shape, 0.0, iid(widths, 0.05)), reps,
                                       test="falls", looks=(2, 8))
    assert rates["null"] == 1 and rates["null pass"] <= verdicts.LEVEL + rate_bound(verdicts.LEVEL, reps)


def test_gate_pipeline_fires_at_drift_0_before_a_drift_of_half_tau():
    """Loss noise sd 0.05 (r = σ/(κh²) = 0.1: parabola curvature κ = 2, grid step h = 0.5), one look at the count: a
    drift of τ/2 is shown fixed only at a larger count than no drift; SP's test shows a fall of τ at its own count.
    The counts' Monte Carlo bands (100 reps, se 0.022 on the power) do not overlap: they sit 2-3 counts apart."""
    rng = np.random.default_rng(6)
    mean = coupled_optimum.drifting_curves(GRID, AXIS, parabolas([0.1, 0.0, -0.1]), 0.0)
    cube = mean[:, :, None] + 0.05 * rng.standard_normal((3, len(GRID), 400))
    base = coupled_optimum.gate_count(cube, GRID, coupled_optimum.WIDTHS, 100)
    half = coupled_optimum.gate_count(cube, GRID, coupled_optimum.WIDTHS, 100, slope=TAU / 2)
    falls = coupled_optimum.gate_count(cube, GRID, coupled_optimum.WIDTHS, 100, slope=-TAU, test="falls")
    assert base["band"][1] < half["band"][0] and falls["n"] >= 2


@pytest.mark.slow    # the registered looks through the collector at the null, ≈ 25 min per curve
@pytest.mark.parametrize("asymmetry", [(0.0, 0.0, 0.0, 0.0), (0.0, 0.8, -0.8, 0.4)])
def test_gate_pipeline_holds_its_level_at_few_seeds_and_at_the_registered_looks_on_asymmetric_curves(asymmetry):
    """Loss noise sd 0.3 at the protocol's four widths: a drift of ±τ is declared fixed at most at the level with one
    look at 2 compared seeds and over the registered looks (`verdicts.DRIFT_LOOKS`, up to its cap), on parabolas and on
    cubic terms differing across widths."""
    widths, reps = tuple(sweep.PROTOCOL["widths"]), 1000
    for slope in (TAU, -TAU):
        law = coupled_optimum.curve_law(widths, cubic_shape(asymmetry), slope, iid(widths, 0.3))
        for looks in ((2,), verdicts.DRIFT_LOOKS):
            rates = coupled_optimum.gate_rates(law, reps, looks=looks)
            assert rates["null"] == 1 and rates["null pass"] <= verdicts.LEVEL + rate_bound(verdicts.LEVEL, reps)


def test_gate_pipeline_reads_seed_1s_extension_and_cuts_at_divergence():
    """Noise sd 1e-3, no drift. Optima 1.75 octaves right of the centre: seed 1's best is the grid edge, its extension
    runs and the gate passes on the extended grid. The top grid point diverging for every seed cuts the block and
    still passes; divergence from the optimum up leaves no interior minimum: never passes."""
    widths, offsets = coupled_optimum.WIDTHS, coupled_optimum.law_offsets()
    shape = cubic_shape((0.0, 0.0, 0.0))
    past = coupled_optimum.GateLaw(widths, offsets, np.array([1 + 2 * (offsets - 1.75) ** 2] * 3), iid(widths, 1e-3),
                                   np.zeros((3, len(offsets))), np.full((3, len(offsets)), np.inf))
    assert coupled_optimum.gate_rates(past, 20, looks=(4,)) == {
        "pass": 1.0, "seeds": 4.0, "looks": [1.0], "diverged": 0.0, "diverged seeds": 0.0, "null": 0.0,
        "null pass": None}
    cut = coupled_optimum.curve_law(widths, shape, 0.0, iid(widths, 1e-3), np.where(offsets >= 1.5, 1.0, 0.0))
    assert coupled_optimum.gate_rates(cut, 20, looks=(4,))["pass"] == 1.0
    beside = coupled_optimum.curve_law(widths, shape, 0.0, iid(widths, 1e-3), np.where(offsets >= 0.0, 1.0, 0.0))
    assert coupled_optimum.gate_rates(beside, 20, looks=(4,))["pass"] == 0.0


def test_gate_pipeline_reads_a_compared_divergence_inside_seed_1s_block_as_missing(monkeypatch):
    """Seed 1 finite everywhere, compared seed 2 diverging at the top grid point of every width, one look at 16 compared
    seeds whose curves differ by a constant: the collector passes the inf through; the tests reading the top point
    stand their t's down (the t's alone keep the top pieces, so do not show the drift fixed) and their sign tests, the
    slope cutting with 15 certified seeds of 16 at every width, do."""
    monkeypatch.setattr(verdicts, "DRIFT_LOOKS", (16,))
    grid = sweep.half_grid(sweep.PROTOCOL["centres"]["llama"]["engine"], sweep.PROTOCOL["grid_points"]["W"])
    runs = [{"stage": "W", "arch": "llama", "arm": "engine", "width": width, "log2_lr": x, "seed": seed,
             "val_loss": None if (seed, x) == (2, grid[-1]) else 1 + 2 * (x - grid[3]) ** 2 + 1e-3 * seed,
             "name": f"d{width} lr{x:g} s{seed}"} for width in sweep.PROTOCOL["widths"] for x in grid
            for seed in range(1, 18)]
    status, _, walk = collect._arm21(runs, "llama", "engine")
    assert status == "PASS"
    curves = walk.curves
    t_only = verdicts.optimum_drift(curves, np.log2(sweep.PROTOCOL["widths"]), TAU,
                                    {**verdicts.drift_levels(0), "sign": 0})
    assert not t_only["fixed"] and all(math.isinf(table[0][-1]) for _, table in curves)


def test_gate_pipeline_holds_its_level_when_divergence_depends_on_the_loss():
    """Missing not at random: from the top grid point on, a run diverges iff its loss exceeds its mean by z = 2.054 sd
    (p = 2 %), noise sd 1e-3, one look at 16 compared seeds, three widths. At either null edge ±τ the collector
    declares fixed at most at the level. At drift 0 it provably can pass: a width with at most one diverged compared
    seed (probability q = P(Bin(16, p) ≤ 1) or more, seed 1's own divergence cutting the point) is shown by its t's
    where no test reads the top point and by the sign slope test's 15 certified seeds of 16 where one does, so the pass
    rate is at least q³ (0.885). Two diverged seeds at a width leave its top pieces uncut (the method's limit at 16
    seeds)."""
    widths, offsets, reps, sd, z = coupled_optimum.WIDTHS, coupled_optimum.law_offsets(), 300, 1e-3, 2.054

    def law(slope):
        found = coupled_optimum.curve_law(widths, cubic_shape((0.0, 0.4, -0.4)), slope, iid(widths, sd))
        return found._replace(ceiling=np.where(offsets >= 1.5, found.mean + z * sd, np.inf))

    for slope in (TAU, -TAU):
        rates = coupled_optimum.gate_rates(law(slope), reps, looks=(16,))
        assert rates["null"] == 1 and rates["null pass"] <= verdicts.LEVEL + rate_bound(verdicts.LEVEL, reps)
    floor = stats.binom.cdf(1, 16, stats.norm.sf(z)) ** len(widths)
    rates = coupled_optimum.gate_rates(law(0.0), reps, looks=(16,))
    assert rates["pass"] >= floor - 4 * math.sqrt(floor * (1 - floor) / reps) and rates["diverged"] > 0


def test_gate_pipeline_holds_its_level_at_tiny_noise():
    """The review's repro through the collector (240 / 500 passes at the null edge before the certified reaches):
    quadratics with minima on a line of slope τ, noise sd 1e-9, one look at 8 compared seeds; at drift 0 it always
    passes."""
    widths, offsets = coupled_optimum.WIDTHS, coupled_optimum.law_offsets()

    def law(slope):
        minima = 0.173 + slope * (np.log2(widths) - np.mean(np.log2(widths)))
        return coupled_optimum.GateLaw(widths, offsets, np.array([1 + (offsets - m) ** 2 for m in minima]),
                                       iid(widths, 1e-9), np.zeros((3, len(offsets))), np.full((3, len(offsets)), np.inf))

    rates = coupled_optimum.gate_rates(law(TAU), 500, looks=(8,))
    assert rates["null"] == 1 and rates["null pass"] <= verdicts.LEVEL + rate_bound(verdicts.LEVEL, 500)
    assert coupled_optimum.gate_rates(law(0.0), 50, looks=(8,))["pass"] == 1    # not by never passing


@pytest.mark.parametrize("seeds", [2, 16, 256])
def test_gate_pipeline_fails_the_reviews_well_jumping_drift(seeds):
    """The review's counterexample through the collector: f(−x), 1 + x², f(x), f a double well (minima 0 and 1),
    noise sd 1e-6, the interpolant optima drifting 0.903 per doubling: the truth is in the null and never passes."""
    widths, offsets = coupled_optimum.WIDTHS, coupled_optimum.law_offsets()
    well = lambda x: 1 + x**4 / 4 - 1.4 * x**3 / 3 + 0.2 * x**2
    law = coupled_optimum.GateLaw(widths, offsets, np.array([well(-offsets), 1 + offsets**2, well(offsets)]),
                                  iid(widths, 1e-6), np.zeros((3, len(offsets))), np.full((3, len(offsets)), np.inf))
    assert coupled_optimum.gate_rates(law, 20, looks=(seeds,)) == {
        "pass": 0.0, "seeds": float(seeds), "looks": [0.0], "diverged": 0.0, "diverged seeds": 0.0, "null": 1.0,
        "null pass": 0.0}


def test_valued_records_why_there_is_no_value():
    assert coupled_widths.valued(lambda: None, "no curve") == {"value": None, "reason": "no curve"}
    assert coupled_widths.valued(np.linalg.inv, "", np.zeros((2, 2)))["reason"] == "Singular matrix"
    assert coupled_widths.valued(math.sqrt, "", 4.0) == {"value": 2.0, "reason": None}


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


# ---- control features

ARGS = SimpleNamespace(arch="llama", steps=10, log2_lr=-8)
FEATURE_WIDTHS = [128, 256]


def feature_config(arm, design, seed, k=0):
    ARGS.log2_lr = coupled_widths.LOG2_LR[arm]
    return coupled_widths.sample_config(ARGS, design, arm, FEATURE_WIDTHS, k, seed)


def built(cfg):
    model = arms.construct(cfg, fast=False)
    arms.initialize(cfg, model)
    return {name: p.detach().clone() for name, p in model.named_parameters()}


@pytest.mark.parametrize("arm", coord.ARMS)
@pytest.mark.parametrize("design", ["registered", "coupled"])
def test_rebuilding_a_config_reproduces_its_init_and_features_bit_exactly(arm, design):
    cfg = feature_config(arm, design, 5)
    first, second = built(cfg), built(cfg)
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert coupled_widths.init_draws(cfg) == coupled_widths.init_draws(cfg)
    assert any(not torch.equal(first[name], built(feature_config(arm, design, 6))[name]) for name in first)


# the nested draw is the design's, the std the arm's (engine plan or ordinary): coupled-mup would repeat both
@pytest.mark.parametrize("arm, design", [*((arm, "registered") for arm in coord.ARMS), ("engine", "coupled"),
                                         ("sp", "coupled")])
def test_init_features_are_centred_at_their_derived_variance(arm, design):
    """c = ||W||² / (numel std²) − 1 of Gaussian entries has mean 0 and variance 2 Σ numel std⁴ / (Σ numel std²)² per role
    group: the mean over seeds is within four standard errors of 0 and the sample variance within four of the derived."""
    count = 64
    draws = [coupled_widths.init_draws(feature_config(arm, design, seed)) for seed in range(1, count + 1)]
    features = [coupled_widths.init_features(d) for d in draws]
    roles = sorted(features[0])
    assert len(roles) >= 3
    for role in roles:
        chosen = [d for d in draws[0] if d["role"] == role]
        variance = 2 * sum(d["numel"] * d["std"] ** 4 for d in chosen) / sum(d["numel"] * d["std"] ** 2 for d in chosen) ** 2
        values = np.array([f[role] for f in features])
        assert abs(values.mean()) < 4 * math.sqrt(variance / count), role
        assert values.var(ddof=1) == pytest.approx(variance, rel=variance_bound(count)), role


def test_the_engine_arm_features_use_the_plan_stds_and_a_tensor_without_a_known_std_raises(monkeypatch):
    cfg = feature_config("engine", "coupled", 2)
    draws = coupled_widths.init_draws(cfg)
    model = arms.construct(cfg, fast=False)
    info = arms.initialize(cfg, model)
    plan = {name: (kind, value) for name, kind, value in info["traced"].init_plan(model, info["rules"],
                                                                                    arms.target_scale(cfg))}
    assert {d["name"]: d["std"] for d in draws} == {name: value for name, (kind, value) in plan.items()
                                                    if kind in ("normal", "uniform")}
    sp = feature_config("sp", "coupled", 2)
    monkeypatch.setattr(arms, "ordinary_init_std", lambda *args: None)
    with pytest.raises(ValueError, match="cannot be read"):
        coupled_widths.init_draws(sp)    # the SP model's weights are random, so a missing std is no constant


def test_token_feature_is_centred_unit_variance_and_is_the_runs_batch(monkeypatch):
    count = 2000
    values = np.array([coupled_widths.token_feature(feature_config("sp", "registered", seed), "cpu")
                       for seed in range(1, count + 1)])
    assert abs(values.mean()) < 4 / math.sqrt(count)
    assert values.var(ddof=1) == pytest.approx(1.0, rel=variance_bound(count))
    cfg = feature_config("sp", "registered", 7)
    seen = []
    monkeypatch.setattr(coord, "measure", lambda model, groups, tokens, *rest: seen.append(tokens) or {})
    coord.run_sample(SimpleNamespace(device="cpu", steps=1), cfg, SimpleNamespace(stacks=None), None)
    assert torch.equal(seen[0], coord.draw_tokens(cfg, "cpu"))
    v, n = cfg.vocab, seen[0].numel()
    counts = torch.bincount(seen[0].flatten(), minlength=v).double()
    chi2 = float(((counts - n / v) ** 2 / (n / v)).sum())
    assert coupled_widths.token_feature(cfg, "cpu") == pytest.approx((chi2 - (v - 1)) / math.sqrt(2 * (v - 1) * (1 - 1 / n)))


def test_widths_control_file_has_every_sample_and_seeds_follow_the_design():
    record = {"arch": "llama", "widths": FEATURE_WIDTHS, "steps": 10, "seeds": [1, 2], "device": "cpu",
              "designs": {"independent": None, "coupled": None}}
    controls = json.loads(json.dumps(coupled_widths.control_features(record)))
    for key in ("arch", "widths", "steps", "seeds", "device"):
        assert controls[key] == record[key]
    for design in record["designs"]:
        assert set(controls["designs"][design]) == set(coord.ARMS)
        for arm in coord.ARMS:
            for k, width in enumerate(FEATURE_WIDTHS):
                column = controls["designs"][design][arm][str(width)]
                assert len(column) == 2
                for seed, sample in zip(record["seeds"], column):
                    cfg = feature_config(arm, design, seed, k)
                    assert sample == {"init": coupled_widths.init_features(coupled_widths.init_draws(cfg)),
                                      "data": coupled_widths.token_feature(cfg, "cpu")}
    independent = controls["designs"]["independent"]["engine"]
    assert independent["256"][0]["data"] == coupled_widths.token_feature(feature_config("engine", "independent", 1001), "cpu")


def test_optimum_control_file_shares_the_init_across_lrs_only_where_the_seed_does():
    grid = [-3.75, -3.25]
    record = {"widths": [32, 64], "grid": grid, "seeds": 2, "designs": {"registered": None, "independent": None}}
    controls = json.loads(json.dumps(coupled_optimum.control_features(record)))
    for width in ("32", "64"):
        registered = controls["designs"]["registered"][width]
        independent = controls["designs"]["independent"][width]
        assert registered[str(grid[0])] == registered[str(grid[1])]
        assert independent[str(grid[0])] != independent[str(grid[1])]
        assert len(registered[str(grid[0])]) == 2 and set(registered[str(grid[0])][0]) == {"init"}
    cfg = coupled_optimum.config("registered", 64, grid[0], 2, 1, 0, coupled_optimum.ROOT / "data")
    from experiments.release.config import RunConfig
    assert controls["designs"]["registered"]["64"][str(grid[0])][1]["init"] == coupled_widths.init_features(
        coupled_widths.init_draws(RunConfig(**json.loads(json.dumps(cfg)))))


# ---- the combination analysis

PILOT = coupled_widths.CONTROL_PILOT
NOISE = 0.05    # sd of the log-normal noise of the synthetic controlled records (positive RMS at any control)
LAW_C = 0.1 + 2 / np.square(RATIOS)    # a small leading coefficient, so the low-side t needs more than 2 seeds


def feature_record(rho, dependence, seed):
    """A widths record (one row, engine/forward/x) whose RMS² = LAW_C exp(ε + dependence · NOISE c₀) with ε equicorrelated
    (rho) and c the controls of every width (iid N(0, 1): a role and the data feature, whose mean is exactly 0), per
    design; and the matching controls file."""
    rng = np.random.default_rng(seed)
    record = {"arch": "llama", "widths": WIDTHS, "steps": 10, "seeds": list(range(1, SEEDS + 1)), "designs": {}}
    controls = {key: record[key] for key in ("arch", "widths", "steps", "seeds")}
    controls |= {"device": "cpu", "designs": {}}
    for design, r in RHO.items():
        c = rng.standard_normal((SEEDS, 5, 2))
        noise = rng.multivariate_normal(np.zeros(5), equicorrelated(r, 5) * (NOISE / SD) ** 2, size=SEEDS)
        y = LAW_C * np.exp(noise + dependence * NOISE * c[:, :, 0])
        rms = y ** 0.5
        fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, rms)
        record["designs"][design] = {"criteria": [{"arm": "engine", "quantity": "forward", "tensor": "x",
                                                   "undetermined": None, "reported": False,
                                                   "direction": crossover.LOWERS, "slope": None, "low_side": [fit],
                                                   "rms": {str(w): rms[:, i].tolist() for i, w in enumerate(WIDTHS)}}]}
        controls["designs"][design] = {"engine": {str(w): [{"init": {"hidden": float(c[s, i, 0])},
                                                            "data": float(c[s, i, 1])} for s in range(SEEDS)]
                                                  for i, w in enumerate(WIDTHS)}}
    return record, controls


KEY = ("engine", "forward", "x")


@pytest.fixture(scope="module")
def dependent_case():
    record, controls = feature_record(0.5, 2.0, 11)
    return record, controls, coupled_widths.analyse(record, reps=1, controls=controls)


def expected_count(rms, level, features=None):
    """The planner's count (`coupled_widths.plan_count`) of a law refitted on the evaluation seeds."""
    y = rms**2
    y = y[PILOT:] if features is None else cs.control_adjust(y, features, PILOT)[0]
    fit = coord.low_side(0.0, 2.0, [1.0], RATIOS, y**0.5)
    count = coupled_widths.plan_count(coupled_widths.with_decayed(fit, y**0.5, -coord.DECAY), level)
    assert count is not None    # every case here has a count
    return count


def test_widths_combination_counts_are_the_planners_counts_on_the_evaluation_seeds(dependent_case):
    record, controls, result = dependent_case
    (fit_result,) = result["rows"][KEY]["fits"]
    for design in RHO:
        rms = np.array([record["designs"][design]["criteria"][0]["rms"][str(w)] for w in WIDTHS]).T
        features = coupled_widths.feature_matrix([controls["designs"][design]["engine"][str(w)] for w in WIDTHS])
        assert features.shape == (SEEDS, 5, 2)
        level = result["level"]
        for control, used in (("none", None), ("init+data", features)):
            n = fit_result["combinations"][design, control]["count"]["n"]
            assert n == expected_count(rms, level, used)
            assert (result["gate"][design, control]["n"], result["gate"][design, control]["missing"]) == (n, 0)


def test_widths_controls_cut_the_count_where_the_rms_depends_on_them_and_not_otherwise(dependent_case):
    _, _, dependent = dependent_case
    record, controls = feature_record(0.5, 0.0, 12)
    independent = coupled_widths.analyse(record, reps=1, controls=controls)
    for design in RHO:
        assert dependent["gate"][design, "init+data"]["n"] < dependent["gate"][design, "none"]["n"] / 2
        assert independent["gate"][design, "init+data"]["n"] >= 0.8 * independent["gate"][design, "none"]["n"]


def test_widths_without_controls_the_counts_are_on_all_seeds(widths_result):
    result = widths_result
    assert result["pilot"] is None and {c for _, c in result["gate"]} == {"none"}
    (fit,) = result["rows"][KEY]["fits"]
    for design in RHO:
        stats = fit["designs"][design]
        assert stats["decay_info"] is not None and stats["count"]["n"] >= stats["t_count"]["n"]
        assert fit["combinations"][design, "none"]["count"] == stats["count"]



def cell_of(table, column, *combo):
    """The ``column`` cell (text) of the ``combo`` row of a `gate_table` text."""
    (header,) = [line for line in table.split("\n") if line.startswith("| design | control |") and "| cut |" in line]
    header = [cell.strip() for cell in header.strip("| ").split("|")]
    (row,) = [line for line in table.split("\n") if line.startswith("| " + " | ".join(combo) + " |")]
    return row.strip("| ").split("|")[header.index(column)].strip()


def cut_of(table, *combo):
    """The cut (a float) of the ``combo`` row of a `gate_table` text."""
    return float(cell_of(table, "cut", *combo).replace("<- largest cut", ""))


def test_gate_table_cut_is_the_variance_ratio_and_the_largest_is_marked():
    tau2 = 0.5
    gate = {c: {"n": n, "band": None, "missing": 0, "v": v, "info": tau2 / v if v else None}
            for c, n, v in (((("independent", "none", "shipped")), 40, 8.0), (("coupled", "none", "shipped"), 3, 4.0),
                            (("coupled", "init", "shipped"), 2, 1.0), (("coupled", "init", "derivative"), None, None))}
    table = coupled_widths.gate_table(gate, ("independent", "none", "shipped"))
    assert cut_of(table, "independent", "none", "shipped") == 1.0
    assert cut_of(table, "coupled", "none", "shipped") == 2.0 and cut_of(table, "coupled", "init", "shipped") == 8.0
    assert [line.endswith("<- largest cut | 20.00 |") for line in table.split("\n")[2:]] == [False, False, True, False]
    assert table.split("\n")[5].endswith("| - | - | - | - |")    # no v, information, cut or count ratio: no statistic


def test_gate_table_count_ratio():
    """The count ratio is N_baseline / N, beside the cut; the header has a column per combination entry."""
    gate = {("independent", "none"): {"n": 60, "band": None, "missing": 0, "info": 0.1},
            ("coupled", "none"): {"n": 40, "band": [36, 45], "monotone": False, "missing": 0, "info": 0.4},
            ("coupled", "init+data"): {"n": 15, "band": [14, None], "monotone": True, "missing": 1, "info": 0.3},
            ("registered", "none"): {"n": None, "missing": 1, "info": None}}
    table = coupled_widths.gate_table(gate, ("independent", "none"))
    assert table.startswith("| design | control | implied seeds |")
    for combo, ratio in ((("independent", "none"), "1.00"), (("coupled", "none"), "1.50"),
                         (("coupled", "init+data"), "4.00"), (("registered", "none"), "-")):
        assert cell_of(table, "count ratio", *combo) == ratio
    assert cell_of(table, "cut", "coupled", "none") == "4.00 <- largest cut"
    assert cell_of(table, "implied seeds", "independent", "none") == "60"    # exact: unlabelled
    assert cell_of(table, "implied seeds", "coupled", "none") == "≈40 [36, 45] non-monotone near 40"
    assert cell_of(table, "implied seeds", "coupled", "init+data") == "≈15 [14, >cap]"
    assert cell_of(table, "cut", "coupled", "init+data") == "3.00"


def test_gate_counts_combine_competing_fits_bands():
    counts = {("coupled", "none", "shipped"): [_count(21, [19, 21], True), _count(20, [17, 25], True), None]}
    gate = coupled_widths.gate_counts(counts, {("coupled", "none", "shipped"): [1.0, 0.5, None]})
    assert gate["coupled", "none", "shipped"] == {**_count(21, [19, 25], True), "missing": 1, "info": 0.5}


def test_combination_entry_information_is_the_smaller_of_the_t_s_and_the_decay_exclusions():
    stats = {"t_info": 2.0, "decay_info": 0.5, "count": {**_count(10, [9, 11], True), "reason": None}}
    assert coupled_widths.combination_entry(stats) == {"count": stats["count"], "info": 0.5, "reason": None}
    assert coupled_widths.combination_entry({**stats, "decay_info": 3.0})["info"] == 2.0
    missing = {**stats, "count": {**_count(None), "reason": "why"}}
    assert coupled_widths.combination_entry(missing) == {"count": missing["count"], "info": None, "reason": "why"}


def _count(n, band=None, monotone=None):
    return {"n": n, "band": band, "monotone": monotone}


def test_count_max_keeps_the_larger_band_ends():
    """Competing bands: the larger point, each band end the larger of the members'."""
    assert coupled_widths.count_max([_count(20, [19, 21], True), _count(18, [17, 25], True)]) == _count(
        20, [19, 25], True)
    assert coupled_widths.count_max([_count(20, [19, 21], True), _count(18, [17, None], True)]) == _count(
        20, [19, None], True)


def test_count_max_of_an_exact_and_a_simulated_count_is_an_estimate():
    """An exact 30 beside ≈29 [25, 36]: ≈30 [30, 36], the exact count's band [30, 30]."""
    found = coupled_widths.count_max([_count(30), _count(29, [25, 36], True)])
    assert found == _count(30, [30, 36], True)
    assert coupled_widths.count_text(found) == "≈30 [30, 36]"
    assert coupled_widths.count_max([_count(30), _count(12)]) == _count(30)


def test_count_max_flags_a_non_monotone_member_only_where_its_band_overlaps():
    overlapping = coupled_widths.count_max([_count(30, [28, 33], True), _count(26, [22, 29], False)])
    assert overlapping == _count(30, [28, 33], False)
    assert coupled_widths.count_text(overlapping) == "≈30 [28, 33] non-monotone near 30"
    assert coupled_widths.count_max([_count(30, [28, 33], True), _count(20, [18, 23], False)]) == _count(
        30, [28, 33], True)
    assert coupled_widths.count_max([_count(30), _count(29, [27, 31], False)])["monotone"] is False


def test_widths_information_is_the_effect_squared_over_the_per_seed_variance(widths_result):
    record = widths_record()
    (fit,) = widths_result["rows"][KEY]["fits"]
    for design in RHO:
        low_side = record["designs"][design]["criteria"][0]["low_side"][0]
        stats = fit["designs"][design]
        spread = low_side["se"] * math.sqrt(SEEDS)
        assert stats["spread_variance"] == pytest.approx(spread**2)
        assert stats["t_info"] == pytest.approx(low_side["a"] ** 2 / spread**2)
        # H_dec's coordinates are the law's of y / d (`coord.decay_exclusion`): the seeds' λ̂ there
        x = np.asarray(low_side["samples"]) / coupled_widths.decay_factor(low_side, -coord.DECAY) @ np.asarray(low_side["map"])
        lam = x.mean(axis=0) @ np.linalg.solve(np.cov(x, rowvar=False), x.mean(axis=0))
        assert stats["decay_info"] == pytest.approx(lam)
        assert widths_result["gate"][design, "none"]["info"] == pytest.approx(min(stats["t_info"], stats["decay_info"]))
    table = coupled_widths.gate_table(widths_result["gate"], ("independent", "none"))
    gate = widths_result["gate"]
    assert cut_of(table, "coupled", "none") == pytest.approx(
        gate["coupled", "none"]["info"] / gate["independent", "none"]["info"], abs=0.005)


def test_widths_pilot_and_evaluation_seeds_are_disjoint(dependent_case, monkeypatch):
    record, controls, _ = dependent_case
    design = "coupled"
    criteria = record["designs"][design]["criteria"][0]
    fit = criteria["low_side"][0]
    rms = np.array([criteria["rms"][str(w)] for w in WIDTHS]).T
    features = coupled_widths.feature_matrix([controls["designs"][design]["engine"][str(w)] for w in WIDTHS])
    seen = []
    original = cs.control_adjust
    monkeypatch.setattr(cs, "control_adjust", lambda y, c, pilot: seen.append((y.copy(), pilot)) or original(y, c, pilot))
    coupled_widths.combination_counts(criteria, fit, rms, 0.01, features, PILOT)
    assert seen[0][1] == PILOT and seen[0][0].shape[0] == SEEDS
    spoiled = rms.copy()
    spoiled[:PILOT] = 1e6 * rms[:PILOT]    # the pilot seeds cannot enter a plain evaluation
    spoiled_found = coupled_widths.combination_counts(criteria, fit, spoiled, 0.01, None, PILOT)
    plain = coupled_widths.combination_counts(criteria, fit, rms, 0.01, None, PILOT)
    assert (spoiled_found["count"], spoiled_found["reason"]) == (plain["count"], plain["reason"])
    assert spoiled_found["info"] == pytest.approx(plain["info"])


def test_widths_nested_prediction_is_set_beside_the_coupled_contrasts(dependent_case):
    _, _, result = dependent_case
    row = result["rows"][KEY]
    widths = np.array(WIDTHS, dtype=float)
    variance = row["designs"]["independent"]["variance"]
    sigma = np.sqrt(np.outer(variance, variance) * np.minimum.outer(widths, widths) / np.maximum.outer(widths, widths))
    differences = [sigma[i, i] + sigma[i + 1, i + 1] - 2 * sigma[i, i + 1] for i in range(4)]
    np.testing.assert_allclose(row["nested"]["differences"], differences)
    x = np.log(widths / widths[0])
    weights = (x - x.mean()) / ((x - x.mean()) @ (x - x.mean()))
    assert row["nested"]["slope"] == pytest.approx(weights @ sigma @ weights)
    text = coupled_widths.render(result)
    assert "Nested model" in text and "init+data" in text and "<- largest cut" in text


def test_widths_controls_for_another_record_are_refused(dependent_case):
    record, controls, _ = dependent_case
    for key, value in (("seeds", [1, 2]), ("widths", [1, 2]), ("arch", "deepseek"), ("steps", 3)):
        with pytest.raises(ValueError, match=key):
            coupled_widths.analyse(record, reps=1, controls={**controls, key: value})


def test_feature_matrix_requires_the_same_features_everywhere():
    sample = {"init": {"a": 1.0, "b": 2.0}, "data": 3.0}
    assert coupled_widths.feature_matrix([[sample, sample], [sample, sample]]).shape == (2, 2, 3)
    for other in ({"init": {"a": 1.0}, "data": 3.0}, {"init": {"a": 1.0, "b": 2.0}}):
        with pytest.raises(ValueError, match="differ"):
            coupled_widths.feature_matrix([[sample, other]])


# ---- gate 2.1's combination analysis

CURVE_SD = 0.075    # sd of the synthetic per-seed vertices of the controlled optimum records


def optimum_feature_record(dependence, seed, rho=0.5):
    """Losses 1 + k (x − v)² per design, seed and width, k = 2 (1 + 0.1 ε), v = V0 + η + dependence · CURVE_SD · c with η
    equicorrelated (rho) and c iid N(0, 1) per width and seed, the same at every lr (a registered init), the control of
    its vertex; and the controls file."""
    rng = np.random.default_rng(seed)
    n = OPTIMUM_SEEDS
    record = {"widths": list(coupled_optimum.WIDTHS), "grid": list(GRID), "seeds": n, "designs": {}}
    controls = {key: record[key] for key in ("widths", "grid", "seeds")} | {"designs": {}}
    for design in ("independent", "coupled"):
        c = rng.standard_normal((n, 3))
        eta = rng.multivariate_normal(np.zeros(3), equicorrelated(0.0 if design == "independent" else rho, 3)
                                      * (CURVE_SD / SD) ** 2, size=n)
        k = 2 * (1 + 0.1 * rng.standard_normal((n, 3)))
        v = V0 + eta + dependence * CURVE_SD * c
        record["designs"][design] = {"losses": {str(w): {str(x): (1 + k[:, i] * (x - v[:, i]) ** 2).tolist() for x in GRID}
                                               for i, w in enumerate(coupled_optimum.WIDTHS)}}
        controls["designs"][design] = {str(w): {str(x): [{"init": {"hidden": float(c[s, i])}} for s in range(n)]
                                               for x in GRID} for i, w in enumerate(coupled_optimum.WIDTHS)}
    return record, controls


@pytest.fixture(scope="module")
def optimum_dependent():
    record, controls = optimum_feature_record(2.0, 21)
    result, calls = _analyse_optimum(record, 1, controls)
    return record, controls, result, calls


def quotients(record, design, steps, skip=0):
    """D, K from the record's losses by the formula, on the seeds after the first ``skip``."""
    losses = record["designs"][design]["losses"]
    centre, h = len(GRID) // 2, steps * 0.5
    at = lambda i, w: np.array(losses[str(w)][str(GRID[centre + i * steps])])[skip:]
    cols = [(at(1, w), at(0, w), at(-1, w)) for w in coupled_optimum.WIDTHS]
    return (np.array([(hi - lo) / (2 * h) for hi, _, lo in cols]).T,
            np.array([(hi - 2 * mid + lo) / h**2 for hi, mid, lo in cols]).T)


def test_optimum_difference_counts_are_the_coupling_stats_counts_on_the_evaluation_seeds(optimum_dependent):
    record, _, result, _ = optimum_dependent
    z = AXIS
    for steps in (1, 2):
        D, K = quotients(record, "coupled", steps, PILOT)
        found = result["combinations"]["coupled", "none"][f"derivative {steps}h"]
        variance = cs.derivative_drift(D, K, z, coupled_optimum.TAU)["variance"]
        assert found["n"] == cs.drift_count(coupled_optimum.TAU, math.sqrt(variance), verdicts.LEVEL)
        assert found["v"] == pytest.approx(variance)


def test_optimum_gate_and_per_seed_counts_are_the_existing_statistics_on_the_evaluation_seeds(optimum_dependent):
    record, _, result, calls = optimum_dependent
    for design in ("independent", "coupled"):
        view = coupled_optimum.losses_cube(record, design)[:, :, PILOT:]
        found = result["combinations"][design, "none"]
        per_seed = coupled_optimum.per_seed_statistics(view, GRID, coupled_optimum.WIDTHS)
        assert {k: v for k, v in found["gate"].items() if k != "v"} == _recorded_gate_count(calls, record, design, PILOT)
        assert {k: v for k, v in found["per-seed"].items() if k != "v"} == per_seed["count"]
        assert found["gate"]["v"] is None
        assert found["per-seed"]["v"] == per_seed["slope_variance"]
        for combo in coupled_optimum.TESTS:
            assert result["gate"][design, "none", combo]["n"] == found[combo]["n"]


def capped(found):
    """A count, or inf where the search passed its cap (`coupled_optimum.COUNT_CAP`)."""
    if found["n"] is None:
        assert found["reason"].endswith(f"by {coupled_optimum.COUNT_CAP} seeds"), found["reason"]
        return math.inf
    return found["n"]


def test_optimum_controls_cut_the_counts_where_the_vertex_depends_on_them_and_not_otherwise(optimum_dependent):
    """A count past the cap is read as the cap."""
    _, _, dependent, _ = optimum_dependent
    record, controls = optimum_feature_record(0.0, 22)
    independent = coupled_optimum.combinations(record, {}, controls, 0, PIPELINE_REPS)
    for design in ("independent", "coupled"):
        for test in ("gate", "per-seed", "derivative 1h", "derivative 2h"):
            assert (capped(dependent["combinations"][design, "init"][test])
                    < capped(dependent["combinations"][design, "none"][test]) / 2)
            assert independent[design, "init"][test]["n"] >= 0.8 * independent[design, "none"][test]["n"]


def test_optimum_pilot_and_evaluation_seeds_are_disjoint(optimum_dependent, monkeypatch):
    record, controls, _, _ = optimum_dependent
    cube = coupled_optimum.losses_cube(record, "coupled")
    features = coupled_widths.feature_matrix([controls["designs"]["coupled"][str(w)][str(x)]
                                              for w in coupled_optimum.WIDTHS for x in GRID])
    seen = []
    original = cs.control_adjust
    monkeypatch.setattr(cs, "control_adjust", lambda y, c, pilot: seen.append(pilot) or original(y, c, pilot))
    adjusted = coupled_optimum.controlled_cube(cube, features)
    assert seen == [PILOT] and adjusted.shape == (3, len(GRID), OPTIMUM_SEEDS - PILOT)
    views = []
    monkeypatch.setattr(coupled_optimum, "view_counts", lambda view, *rest: views.append(view) or {})
    coupled_optimum.combinations({**record, "designs": {"coupled": record["designs"]["coupled"]}}, {}, controls, 0,
                                 PIPELINE_REPS)
    assert len(views) == 2    # "none" on the evaluation seeds, "init" on their adjusted losses
    np.testing.assert_array_equal(views[0], cube[:, :, PILOT:])
    np.testing.assert_array_equal(views[1], adjusted)


def test_optimum_control_features_are_refused_for_another_record_and_diverged_runs(optimum_dependent):
    record, controls, _, _ = optimum_dependent
    with pytest.raises(ValueError, match="grid"):
        coupled_optimum.analyse(record, reps=1, controls={**controls, "grid": [0.0]})
    cube = coupled_optimum.losses_cube(record, "coupled")
    cube[0, 0, 0] = np.inf
    features = coupled_widths.feature_matrix([controls["designs"]["coupled"][str(w)][str(x)]
                                              for w in coupled_optimum.WIDTHS for x in GRID])
    with pytest.raises(ValueError, match="diverged"):
        coupled_optimum.controlled_cube(cube, features)


def test_optimum_nested_prediction_and_tables(optimum_dependent):
    record, _, result, _ = optimum_dependent
    nested = result["nested"]
    independent = result["designs"]["independent"]["per_seed"]
    widths = np.array(coupled_optimum.WIDTHS, dtype=float)
    sigma = np.sqrt(np.outer(independent["variance"], independent["variance"]) * np.minimum.outer(widths, widths)
                    / np.maximum.outer(widths, widths))
    differences = [sigma[i, i] + sigma[i + 1, i + 1] - 2 * sigma[i, i + 1] for i in range(2)]
    np.testing.assert_allclose(nested["differences"][1], differences)
    text = coupled_optimum.render(result)
    assert "Nested model" in text and "<- largest cut" in text and "derivative 2h" in text
    assert text.count(coupled_widths.CONDITIONAL) == 3 and "Ranked against the gate's count" in text
    assert text.count(coupled_widths.ESTIMATE) == 3    # the primary table's, the mutant counts' and the gate's captions
    gate = result["combinations"]["coupled", "none"]["gate"]
    assert f"gate {coupled_widths.count_text(gate)} (1.00)" in text and gate["band"] is not None


def test_optimum_cut_is_the_variance_ratio_to_the_baseline(optimum_case):
    """A combination's cut is v_baseline / v against the independent design's per-seed TOST (the gate's bounds have no
    per-seed variance: no v, no information), and the information is tau^2 / v."""
    _, result, _ = optimum_case
    table = coupled_optimum.render_combinations(result)
    base = result["gate"]["independent", "none", "per-seed"]["v"]
    for design in ("registered", "coupled"):
        gate = result["gate"][design, "none", "gate"]
        assert gate["v"] is None and gate["info"] is None
        per_seed = result["gate"][design, "none", "per-seed"]
        assert per_seed["info"] == pytest.approx(coupled_optimum.TAU**2 / per_seed["v"])
        assert cut_of(table, design, "none", "per-seed") == pytest.approx(base / per_seed["v"], abs=0.005)


def test_operating_point_holds_the_level_and_the_decay_exclusion_has_its_exact_power():
    """An exact law (K = {0}) at registered-like correlation: the lack-of-fit level on the law within Monte Carlo
    error; per count the decay exclusion's rate on the law within Monte Carlo error of its exact power
    (`exclusion_power`), growing with the count, and on the law times d (in d⊙K) at most its level."""
    reps = 400
    rng = np.random.default_rng(21)
    record = {"arch": "llama", "widths": WIDTHS, "steps": 10, "seeds": list(range(1, 33)), "device": "cpu",
              "designs": {"registered": {"criteria": _rows(rng.multivariate_normal(
                  np.zeros(5), equicorrelated(0.5, 5), size=32))}}}
    result = coupled_widths.operating_point(record, "registered", [10], [6, 12], reps)
    (found,) = result["fits"]
    assert result["level"] == coord.pass_level(0) and found["p"] == 3
    assert found["level"][10]["law"][0] == pytest.approx(coupled_widths.CALIBRATION_LEVEL,
                                                         abs=rate_bound(coupled_widths.CALIBRATION_LEVEL, reps))
    row = record["designs"]["registered"]["criteria"][0]
    for n, rates in found["exclusion"].items():
        exact = exclusion_power(row, n, result["level"])
        assert abs(rates["law"][0] - exact) <= 4 * math.sqrt(max(exact * (1 - exact), 1 / reps) / reps)
        assert rates["decay"][0] <= result["level"] + rate_bound(result["level"], reps)
        assert 0 <= rates["planned"] <= 1
    assert found["exclusion"][6]["law"][0] < found["exclusion"][12]["law"][0]


@pytest.mark.parametrize("name", coupled_optimum.CALIBRATION_LAWS)
def test_calibration_laws_build_at_the_registered_widths_and_a_cell_runs(name):
    law = coupled_optimum.calibration_law(name, 0.0)
    assert law.widths == tuple(sweep.PROTOCOL["widths"]) and law.mean.shape == (4, len(coupled_optimum.law_offsets()))
    rows = coupled_optimum.calibration_rows([name], 3, 2)
    assert len(rows) == 1 and rows[0].startswith(f"| {name} | ")
    assert rows[0].count("|") == coupled_optimum.CALIBRATION_HEADER.count("|")
    assert rows[0].split(" | ")[5].count("/") == len(verdicts.DRIFT_LOOKS) - 1    # a pass share per registered look


def test_calibration_rows_print_a_dash_where_no_draw_is_in_the_null(monkeypatch):
    """A size cell with no null draw has no rate: it prints –, not 0.000."""
    rates = {"pass": 0.0, "seeds": 24.0, "looks": [0.0], "diverged": 0.0, "diverged seeds": 0.0, "null": 0.0,
             "null pass": None}
    monkeypatch.setattr(coupled_optimum, "gate_rates", lambda *args, **kwargs: rates)
    assert coupled_optimum.calibration_rows(["cubic"], 4, 4)[0].startswith("| cubic | – / – | – | ")


def test_gate_rates_read_the_registered_looks_until_a_pass():
    """A nearly noiseless drift-0 law passes at the first registered look; a drift of 2τ never passes and reads every
    look up to the cap (its seed count is the cap's)."""
    widths, shape = coupled_optimum.WIDTHS, cubic_shape((0.0, 0.0, 0.0))
    quiet = coupled_optimum.gate_rates(coupled_optimum.curve_law(widths, shape, 0.0, iid(widths, 1e-6)), 2)
    assert quiet["pass"] == 1 and quiet["seeds"] == verdicts.DRIFT_LOOKS[0]
    assert quiet["looks"] == [1.0] + [0.0] * (len(verdicts.DRIFT_LOOKS) - 1)
    far = coupled_optimum.gate_rates(coupled_optimum.curve_law(widths, shape, 2 * TAU, iid(widths, 1e-3)), 2,
                                     looks=(2, 3))
    assert far["pass"] == 0 and far["seeds"] == 3 and far["null pass"] == 0
