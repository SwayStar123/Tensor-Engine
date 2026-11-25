"""The coupled optimum's gate pipeline (`experiments.coupled_optimum`): drift curves, the gate's counts and its level
through the collector."""
import math

import numpy as np
import pytest
from scipy import stats

from experiments import coupled_optimum, verdicts
from experiments.release import analyze, collect, sweep
from tests.test_coupled_analysis import AXIS, GRID, V0, rate_bound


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
PARABOLA_TERMS = (0.0, 0.0, 0.0, 0.0)
CUBIC_TERMS = (0.0, 0.8, -0.8, 0.4)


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


def assert_level_at_few_seeds_and_the_registered_looks(asymmetry, slope):
    """At this null edge, check both the two-seed look and the registered walk on the same four-width law."""
    widths, reps = tuple(sweep.PROTOCOL["widths"]), 1000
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
    templates = {c["width"]: c for c in sweep.phase_configs("small", "W", "grid", [])
                 if (c["arch"], c["arm"], c["log2_lr"]) == ("llama", "engine", grid[0])}

    def run(width, x, seed):    # W's registered recipe at this lr and seed
        config = {**templates[width], "log2_lr": x, "seed": seed, "name": f"d{width} lr{x:g} s{seed}"}
        diverged = (seed, x) == (2, grid[-1])
        return {**config, "config": config, "val_loss": None if diverged else 1 + 2 * (x - grid[3]) ** 2 + 1e-3 * seed,
                "finished": not diverged, "diverged": 1 if diverged else None}

    runs = [run(width, x, seed) for width in sweep.PROTOCOL["widths"] for x in grid for seed in range(1, 18)]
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
