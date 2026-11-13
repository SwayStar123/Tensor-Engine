"""Gate 2.1's seed rule (`plan.pilot_ratio`, `plan.seed_count`, `plan.compared`) and the alternative seed designs
(`seed_design`): each detector fires where it should and stays silent where it should not."""
from fractions import Fraction
import json
import math
import random

import numpy as np
import pytest

from experiments import verdicts
from experiments.demos import plan, seed_design
from experiments.release import sweep

COUNTS = {"law": [[0.01, 8], [0.1, 16], [1.0, None]]}    # a synthetic frozen table: r̂ > 0.1 gets the cap
LRS = sweep.half_grid(-8.0, plan.POINTS["proxy"])    # -10 .. -6
U, V = [1, 0, -1], [1, -1] + [0] * (len(LRS) - 2)    # zero-sum seed and lr patterns: a pure two-way residual


@pytest.fixture(autouse=True)
def frozen_counts(tmp_path, monkeypatch):
    path = tmp_path / "seed_counts.json"
    path.write_text(json.dumps({"counts": COUNTS}), encoding="utf-8")
    monkeypatch.setattr(plan, "SEED_COUNTS", path)


def _pilot_table(a=2.0, eps=0.01):
    """Seeds × LRS: a·(x + 7)² + 3, a shift per seed, and eps·U_s·V_j (σ̂ = eps |U||V| / √(2·8) = eps / 2)."""
    return [[a * (x + 7) ** 2 + 3 + 0.1 * s + eps * U[s] * V[j] for j, x in enumerate(LRS)] for s in range(3)]


def test_pilot_ratio_is_the_two_way_residual_over_the_windowed_curvature():
    """σ̂ = eps/2, κ̂ = 2a = 4 (the residual cancels in the seed means): r̂ = (eps/2) / (4 h²) = eps/2. A column far
    from the best (outside its ± PILOT_WINDOW) moves neither; a diverged column is dropped (df 2·7)."""
    assert plan.pilot_ratio(LRS, _pilot_table()) == pytest.approx(0.005, rel=1e-9)
    assert plan.pilot_ratio(LRS, _pilot_table(eps=0.04)) == pytest.approx(0.02, rel=1e-9)
    far = [[value + 5 * (j == 0) for j, value in enumerate(row)] for row in _pilot_table()]
    assert plan.pilot_ratio(LRS, far) == pytest.approx(0.005, rel=1e-9)
    diverged = _pilot_table()
    diverged[1][-1] = math.inf
    assert plan.pilot_ratio(LRS, diverged) == pytest.approx(2 * 0.01 / math.sqrt(14), rel=1e-9)


def test_pilot_ratio_is_inf_without_three_points_or_a_positive_curvature():
    table = _pilot_table()
    assert math.isfinite(plan.pilot_ratio(LRS, table))
    two = [[value if j in (5, 6) else math.inf for j, value in enumerate(row)] for row in table]
    assert plan.pilot_ratio(LRS, two) == math.inf
    spread = [[value if j in (0, 4, 8) else math.inf for j, value in enumerate(row)] for row in table]
    assert plan.pilot_ratio(LRS, spread) == math.inf    # 3 finite lrs, but one within the best's window
    assert plan.pilot_ratio(LRS, _pilot_table(a=-2.0)) == math.inf


def test_seed_count_reads_the_least_tabled_r_above_the_pilots_within_floor_and_cap():
    counts = {"a": [[0.1, 9], [0.2, 12], [0.4, 20], [0.8, None]], "b": [[0.15, 10], [1.0, 14]]}
    found = [plan.seed_count(r, counts) for r in (0.0, 0.1, 0.12, 0.2, 0.3, 0.8, 0.9)]
    assert found == [10, 10, 12, 14, 20, plan.COMPARED_SEEDS, plan.COMPARED_SEEDS]    # max over laws; None: the cap
    assert found == sorted(found)
    assert plan.seed_count(0.5, {"a": [[1.0, 2]]}) == plan.MIN_SEEDS
    assert plan.seed_count(0.5, {"a": [[1.0, 100]]}) == plan.COMPARED_SEEDS
    assert plan.seed_count(2.0, {"a": [[1.0, 9]]}) == plan.COMPARED_SEEDS    # beyond the table
    assert plan.seed_count(math.inf, {"a": [[1.0, 9]]}) == plan.COMPARED_SEEDS
    assert plan.seed_count(0.005) == plan.MIN_SEEDS and plan.seed_count(0.05) == 16    # the frozen file (fixture)


def _pilot_rows(variant, arm, sd, drop=()):
    """P's runs of the cell (seeds 1-3 on the proxy's registered grid), loss (lr + 9)² plus noise of sd ``sd``."""
    return [{**plan.config(variant, arm, plan.PROXY, lr, seed),
             plan.LOSS: (lr + 9) ** 2 + random.Random(f"{variant} {arm} {lr} {seed}").gauss(0, sd)}
            for lr in plan.registered([], variant, plan.run_arm(arm, plan.PROXY), plan.PROXY)
            for seed in plan.PROXY_SEEDS if (lr, seed) not in drop]


def test_compared_seeds_grow_with_the_pilots_noise_and_never_reuse_the_pilots():
    """A quiet pilot (r̂ 0) gets MIN_SEEDS; sd 0.02 (r̂ ≈ 0.04) the table's 16; sd 1 (r̂ > 1) the cap; μP its 3,
    pilot or not; a missing pilot run is Pending. The compared seeds start after the pilot's."""
    found = {}
    for sd in (0.0, 0.02, 1.0):
        for arm in plan.GATED:
            rows = _pilot_rows("gdn", arm, sd)
            found[sd, arm] = plan.compared(rows, "gdn", arm)
            assert found[sd, arm] == plan.COMPARED[:plan.seed_count(plan.pilot(rows, "gdn", arm))]
    assert 0.01 < plan.pilot(_pilot_rows("gdn", "engine", 0.02), "gdn", "engine") <= 0.1
    for arm in plan.GATED:
        assert [len(found[sd, arm]) for sd in (0.0, 0.02, 1.0)] == [plan.MIN_SEEDS, 16, plan.COMPARED_SEEDS]
    assert plan.compared([], "gdn", "mup") == plan.compared(_pilot_rows("gdn", "sp", 1.0), "gdn", "mup") == (4, 5, 6)
    with pytest.raises(verdicts.Pending) as wait:
        plan.compared(_pilot_rows("gdn", "engine", 0.0, drop={(-9.0, 3)}), "gdn", "engine")
    assert wait.value.missing == [(-9.0, 3)]
    assert plan.COMPARED == tuple(range(4, 4 + plan.COMPARED_SEEDS))
    assert not set(plan.COMPARED) & set(plan.PROXY_SEEDS)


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


@pytest.mark.parametrize("share", [Fraction(1), Fraction(1, 4), Fraction(1, 10), 0.25])
def test_levels_scale_every_share_exactly(share):
    found = seed_design.levels(share)
    assert found.keys() == verdicts.DRIFT_LEVELS.keys()
    for key, level in found.items():
        assert isinstance(level, Fraction) and level == verdicts.DRIFT_LEVELS[key] * Fraction(share)
    assert sum(found.values()) == Fraction(share) * Fraction(1, 20)


@pytest.mark.parametrize("kind", seed_design.SEQUENTIAL)
def test_sequential_designs_return_a_decision_and_the_seeds_spent_per_draw(kind):
    job = ("cubic", 0.5, 0.0, kind, 2, 7)
    found, out = seed_design._sequential(job)
    assert found == job and len(out) == 2
    allowed = range(plan.MIN_SEEDS, plan.COMPARED_SEEDS + 1) if kind == "ssr" else seed_design.LOOKS
    for passed, seeds in out:
        assert isinstance(passed, bool) and seeds in allowed
