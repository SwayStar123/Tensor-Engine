"""Gate 2.1's registered looks (`plan.LOOKS`, `plan.SPENDING`, `analyze.look_levels`) and the evaluated seed designs
(`seed_design`: blinded re-estimation's `pilot_ratio` / `seed_count`, the estimators, the sequential designs): each
detector fires where it should and stays silent where it should not."""
from fractions import Fraction
import json
import math

import numpy as np
import pytest

from experiments import verdicts
from experiments.demos import analyze, plan, power, predictions, seed_design
from experiments.release import sweep

COUNTS = {"cubic": [[0.01, 8], [0.1, 16], [1.0, None]],    # a synthetic frozen table: r̂ > 0.1 gets the cap
          "diverge": [[0.01, 30], [1.0, 30]]}    # read only where the pilot saw a divergence
REAL_COUNTS = seed_design.SEED_COUNTS    # the committed frozen table (the fixture below replaces seed_design's)
LRS = sweep.half_grid(-8.0, plan.POINTS["proxy"])    # -10 .. -6
U, V = [1, 0, -1], [1, -1] + [0] * (len(LRS) - 2)    # zero-sum seed and lr patterns: a pure two-way residual


@pytest.fixture(autouse=True)
def frozen_counts(tmp_path, monkeypatch):
    path = tmp_path / "seed_counts.json"
    path.write_text(json.dumps({"counts": COUNTS}), encoding="utf-8")
    monkeypatch.setattr(seed_design, "SEED_COUNTS", path)


def _pilot_table(a=2.0, eps=0.01):
    """Seeds × LRS: a·(x + 7)² + 3, a shift per seed, and eps·U_s·V_j (σ̂ = eps |U||V| / √(2·8) = eps / 2)."""
    return [[a * (x + 7) ** 2 + 3 + 0.1 * s + eps * U[s] * V[j] for j, x in enumerate(LRS)] for s in range(3)]


def test_pilot_ratio_is_the_two_way_residual_over_the_windowed_curvature():
    """σ̂ = eps/2, κ̂ = 2a = 4 (the residual cancels in the seed means): r̂ = (eps/2) / (4 h²) = eps/2. A column far
    from the best (outside its ± PILOT_WINDOW) moves neither; a diverged column is dropped (df 2·7)."""
    assert seed_design.pilot_ratio(LRS, _pilot_table()) == pytest.approx(0.005, rel=1e-9)
    assert seed_design.pilot_ratio(LRS, _pilot_table(eps=0.04)) == pytest.approx(0.02, rel=1e-9)
    far = [[value + 5 * (j == 0) for j, value in enumerate(row)] for row in _pilot_table()]
    assert seed_design.pilot_ratio(LRS, far) == pytest.approx(0.005, rel=1e-9)
    diverged = _pilot_table()
    diverged[1][-1] = math.inf
    assert seed_design.pilot_ratio(LRS, diverged) == pytest.approx(2 * 0.01 / math.sqrt(14), rel=1e-9)


def test_pilot_ratio_is_inf_without_three_points_or_a_positive_curvature():
    table = _pilot_table()
    assert math.isfinite(seed_design.pilot_ratio(LRS, table))
    two = [[value if j in (5, 6) else math.inf for j, value in enumerate(row)] for row in table]
    assert seed_design.pilot_ratio(LRS, two) == math.inf
    spread = [[value if j in (0, 4, 8) else math.inf for j, value in enumerate(row)] for row in table]
    assert seed_design.pilot_ratio(LRS, spread) == math.inf    # 3 finite lrs, but one within the best's window
    assert seed_design.pilot_ratio(LRS, _pilot_table(a=-2.0)) == math.inf


def test_seed_count_reads_the_least_tabled_r_above_the_pilots_within_floor_and_cap():
    counts = {"a": [[0.1, 9], [0.2, 12], [0.4, 20], [0.8, None]], "b": [[0.15, 10], [1.0, 14]]}
    found = [seed_design.seed_count(r, counts) for r in (0.0, 0.1, 0.12, 0.2, 0.3, 0.8, 0.9)]
    assert found == [10, 10, 12, 14, 20, plan.COMPARED_SEEDS, plan.COMPARED_SEEDS]    # max over laws; None: the cap
    assert found == sorted(found)
    assert seed_design.seed_count(0.5, {"a": [[1.0, 2]]}) == seed_design.MIN_SEEDS
    assert seed_design.seed_count(0.5, {"a": [[1.0, 100]]}) == plan.COMPARED_SEEDS
    assert seed_design.seed_count(2.0, {"a": [[1.0, 9]]}) == plan.COMPARED_SEEDS    # beyond the table
    assert seed_design.seed_count(math.inf, {"a": [[1.0, 9]]}) == plan.COMPARED_SEEDS
    assert seed_design.seed_count(0.005) == seed_design.MIN_SEEDS and seed_design.seed_count(0.05) == 16    # the frozen file (fixture)


def test_seed_count_is_a_running_maximum_over_a_non_monotone_table():
    """The Monte Carlo table [0.1 → 20, 0.2 → 12, 0.3 → 30]: r̂ 0.15 reads its least r ≥ r̂ = 0.2 but never below the 20 at
    0.1; 0.25 reads 30; r̂ ≤ 0.1 reads 20; a None in the span (here at 0.4) is the cap, and so is r̂ beyond the table."""
    counts = {"law": [[0.1, 20], [0.2, 12], [0.3, 30], [0.4, None]]}
    found = [seed_design.seed_count(r, counts) for r in (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)]
    assert found == [20, 20, 20, 20, 30, 30, plan.COMPARED_SEEDS, plan.COMPARED_SEEDS, plan.COMPARED_SEEDS]
    assert seed_design.seed_count(0.15, {"law": [[0.1, 20], [0.2, 12], [0.3, 30]]}) == 20
    two = {"a": [[0.1, 20], [0.2, 12]], "b": [[0.1, 9], [0.2, 14]]}    # at r̂ 0.15 the laws' running maxima: 20 and 14
    assert seed_design.seed_count(0.15, two) == 20 and seed_design.seed_count(0.15, {"b": two["b"]}) == 14
    assert seed_design.seed_count(0.0, {"b": two["b"]}) == 9


def test_seed_count_refuses_an_empty_table_and_a_missing_frozen_file(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="empty"):
        seed_design.seed_count(0.1, {})
    monkeypatch.setattr(seed_design, "SEED_COUNTS", tmp_path / "absent.json")
    with pytest.raises(FileNotFoundError, match="seed_design counts"):
        seed_design.seed_count(0.1)
    assert seed_design.seed_count(0.1, {"a": [[0.2, 12]]}) == 12    # a given table needs no file


def test_compared_seeds_are_mups_three_and_a_gated_arms_first_look_before_any_run():
    """The compared seeds follow seed 1 (the grids' seed); with no run in, a gated arm is at its first look (Pending)
    and μP at its MUP_SEEDS."""
    assert plan.COMPARED[0] == 2 and len(plan.COMPARED) == plan.LOOKS[-1] == plan.COMPARED_SEEDS
    assert plan.compared([], "gdn", "mup") == plan.COMPARED[:plan.MUP_SEEDS]
    for arm in plan.GATED:
        assert plan.look([], "gdn", arm) == plan.LOOKS[0]
        assert plan.compared([], "gdn", arm) == plan.COMPARED[:plan.LOOKS[0]]


def _curves(optimum, sd=1e-3, seeds=8):
    """Gate 2.1's input on a 7-point block at every width: 1 + 2(x − optimum(k))² plus noise of sd ``sd``."""
    rng = np.random.default_rng(0)
    grid = sweep.half_grid(0.0, 7)
    return [(grid, (1 + 2 * (np.asarray(grid) - optimum(k)) ** 2 + rng.normal(0, sd, (seeds, len(grid)))).tolist())
            for k in range(len(plan.WIDTHS))]


AXIS = np.log2(plan.WIDTHS)


@pytest.mark.parametrize("estimator", [seed_design.per_seed, seed_design.joint])
def test_estimators_pass_a_fixed_optimum_and_fail_a_drift_of_three_tau(estimator):
    assert estimator(_curves(lambda k: 0.0), AXIS, plan.TAU, "fixed")
    assert not estimator(_curves(lambda k: 3 * plan.TAU * k), AXIS, plan.TAU, "fixed")
    assert not estimator(_curves(lambda k: -3 * plan.TAU * k), AXIS, plan.TAU, "fixed")
    assert estimator(_curves(lambda k: -3 * plan.TAU * k), AXIS, plan.TAU, "falls")


def test_joints_parabola_vertex_is_biased_by_an_asymmetry_varying_over_widths():
    """The cubic law's shapes 1 + 2x² + c_k x³ (c = 0.8, 0, -0.8, 0.4) all have their optimum at 0: per-seed reads it
    (the interpolant's argmin is exact on a cubic), but the joint parabola's vertices (-0.4375 c_k on the 7-point block)
    drift 0.0875 > τ per doubling, so joint fails a fixed optimum."""
    rng = np.random.default_rng(1)
    grid = np.asarray(sweep.half_grid(0.0, 7))
    curves = [(grid.tolist(), (1 + 2 * grid**2 + c * grid**3 + rng.normal(0, 1e-3, (8, 7))).tolist())
              for c in (0.8, 0.0, -0.8, 0.4)]
    assert seed_design.per_seed(curves, AXIS, plan.TAU, "fixed")
    assert not seed_design.joint(curves, AXIS, plan.TAU, "fixed")


@pytest.mark.parametrize("share", [Fraction(1), Fraction(1, 4), Fraction(1, 10)])
def test_share_levels_scale_every_share_exactly(share):
    found = analyze.share_levels(share)
    assert found.keys() == verdicts.DRIFT_LEVELS.keys()
    for key, level in found.items():
        assert isinstance(level, Fraction) and level == verdicts.DRIFT_LEVELS[key] * share
    assert sum(found.values()) == share * sum(verdicts.DRIFT_LEVELS.values())


@pytest.mark.parametrize("kind", seed_design.SPENDING)
def test_spending_is_an_exact_split_of_the_level_over_the_looks(kind):
    shares = seed_design.SPENDING[kind]
    assert len(shares) == len(plan.LOOKS) and all(isinstance(share, Fraction) for share in shares)
    assert sum(shares) == 1


def test_look_levels_are_each_looks_registered_share_and_sum_to_the_whole_level():
    """Look k's levels are DRIFT_LEVELS × SPENDING[k] exactly (the registered spending is obf's); the looks' levels
    sum to the whole level per test; a seed count that is no look has none."""
    assert seed_design.SPENDING["obf"] == plan.SPENDING and len(plan.SPENDING) == len(plan.LOOKS)
    assert list(plan.LOOKS) == sorted(set(plan.LOOKS)) and list(plan.SPENDING) == sorted(plan.SPENDING)
    found = [analyze.look_levels(n) for n in plan.LOOKS]
    for levels, share in zip(found, plan.SPENDING):
        assert levels == {key: level * share for key, level in verdicts.DRIFT_LEVELS.items()}
        assert all(isinstance(level, Fraction) for level in levels.values())
    assert {key: sum(levels[key] for levels in found) for key in verdicts.DRIFT_LEVELS} == verdicts.DRIFT_LEVELS
    with pytest.raises(ValueError):
        analyze.look_levels(plan.LOOKS[0] + 1)


def test_render_counts_writes_the_frozen_table_between_its_markers():
    data = {"reps": 10, "seed": 3, "noise": [0.5, 1.0],
            "counts": {"a": [[0.1234, 8], [0.5, None]], "b": [[0.2, 12], [1.0, 40]]}}
    found = seed_design.render_counts(data).split("\n")
    assert found[0] == seed_design.COUNTS_BLOCK[0] and found[-1] == seed_design.COUNTS_BLOCK[1]
    assert found[2].startswith("Blinded re-estimation's count table (evaluated, not registered; `seed_counts.json`, 10 draws, seed 3)")
    assert found[4:] == ["| law | f = 0.5 | f = 1.0 |", "|---|---|---|", "| a | 0.123 → 8 | 0.500 → — |",
                         "| b | 0.200 → 12 | 1.000 → 40 |", "", seed_design.COUNTS_BLOCK[1]]


def test_protocol_holds_the_committed_frozen_table():
    data = json.loads(REAL_COUNTS.read_text(encoding="utf-8"))
    text = predictions.PROTOCOL.read_text(encoding="utf-8")
    assert text.count(seed_design.COUNTS_BLOCK[0]) == 1
    assert seed_design.render_counts(data) in text


@pytest.mark.parametrize("slope", [0.0, 3 * plan.TAU])
@pytest.mark.parametrize("kind", seed_design.SEQUENTIAL)
def test_sequential_designs_return_a_decision_and_the_seeds_spent_per_draw(kind, slope):
    """Each draw recomputed from the same losses: ssr spends `seed_design.seed_count` of its pilot's r̂ (the fixture's
    table) and decides once at that n; pocock / obf spend the first look whose gate (at its share of the level,
    `analyze.share_levels`) passes, else the last look."""
    job = ("cubic", 0.5, slope, kind, 3, 7)
    found, out = seed_design._sequential(job)
    assert found == job and len(out) == 3
    law = seed_design.law("cubic", slope, 0.5)
    for rep, (passed, seeds) in enumerate(out):
        losses = seed_design._draw(law, seed_design.PILOT_ROWS + plan.COMPARED_SEEDS, 7, rep)
        if kind == "ssr":
            ratio, diverged = seed_design.pilot(law, losses, "engine")
            n = seed_design.seed_count(ratio, diverged=diverged)
            assert (passed, seeds) == (seed_design._decide(law, losses, n, power.gate(), "engine"), n)
            continue
        decisions = [seed_design._decide(law, losses, n, power.gate(analyze.share_levels(share)), "engine")
                     for n, share in zip(plan.LOOKS, seed_design.SPENDING[kind])]
        first = decisions.index(True) if True in decisions else len(decisions) - 1
        assert (passed, seeds) == (decisions[first], plan.LOOKS[first])
        assert isinstance(passed, bool)


def test_law_ratio_is_the_pilots_expected_noise_over_its_curvature_reading():
    """σ̂² of N pilots (`seed_design._draw`: PILOT_ROWS seeds on the proxy's grid, no divergence in this law) averages the
    law's analytic noise² = (law_ratio · κ̂h²)² within 4 Monte Carlo standard errors; κ̂h² is read off the noise-free mean
    by `seed_design.pilot_ratio` itself (a zero-sum seed × lr residual of known σ̂ = eps/2 cancels in the seed means)."""
    found = seed_design.law("cubic", 0.0, 0.5)
    index = [int(np.argmin(np.abs(found.offsets - x))) for x in seed_design.DESIGN.grid]
    draws = 4000
    losses = seed_design._draw(found, seed_design.PILOT_ROWS * draws, 5, 0)[:, 0, index]
    pilots = losses.reshape(draws, seed_design.PILOT_ROWS, len(index))
    assert np.isfinite(pilots).all()
    variance = np.array([verdicts.run_noise(pilot.tolist()) ** 2 for pilot in pilots])
    eps = 0.1
    mean = found.mean[0][index]
    table = [(mean + eps * U[s] * np.array([1, -1] + [0] * (len(index) - 2))).tolist() for s in range(3)]
    curvature = (eps / 2) / seed_design.pilot_ratio(seed_design.DESIGN.grid, table)    # κ̂h² of the noise-free mean
    analytic = (seed_design.law_ratio(found) * curvature) ** 2
    standard_error = variance.std(ddof=1) / math.sqrt(draws)
    assert abs(variance.mean() - analytic) < 4 * standard_error
    assert standard_error < 0.01 * analytic    # the tolerance is tight enough to see a wrong trace or df


def test_a_pilot_divergence_brings_in_the_divergence_laws():
    """The same r̂ gets the clean laws' count without a pilot divergence and the divergence laws' with one;
    `seed_design.pilot` reports a diverged pilot run of a draw."""
    assert seed_design.seed_count(0.005) == seed_design.MIN_SEEDS
    assert seed_design.seed_count(0.005, diverged=True) == 30
    found = seed_design.law("cubic", 0.0, 0.5)
    losses = seed_design._draw(found, seed_design.PILOT_ROWS + plan.COMPARED_SEEDS, 7, 0)
    assert np.isfinite(losses).all() and seed_design.pilot(found, losses, "engine")[1] is False
    top = int(np.argmin(np.abs(found.offsets - seed_design.DESIGN.grid[-1])))
    losses[1, 0, top] = np.inf
    assert seed_design.pilot(found, losses, "engine")[1] is True
