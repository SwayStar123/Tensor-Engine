"""Gate 2.1's seed designs at the demos' width design (PROTOCOL.md, "Seeds"): the registered calibration laws (`power`),
their noise scaled by f, through `plan`'s runs; per design the compared seeds it needs or spends, its pass rate at drift
0 and its size at drift ±τ.

- **fixed**: the registered gate at n compared seeds (`power.gate`).
- **per-seed** / **joint**: two estimators that read a shape: per-seed interpolant optima and their slopes' t, or one
  parabola per width through every seed's curve with the delta method's t on the slope of its vertices.
- **ssr**: blinded sample-size re-estimation, the shipped rule: the pilot (P's seeds 1-3 at the proxy) gives r̂
  (`plan.pilot_ratio`), the frozen table its seeds (`plan.seed_count`), the gate runs on compared seeds disjoint from
  the pilot.
- **gs**: group-sequential looks at LOOKS, the gate at each look at its share of the level (Bonferroni spending).

    python -m experiments.demos.seed_design counts [--reps 200]     # write the frozen table, plan.SEED_COUNTS
    python -m experiments.demos.seed_design table [--designs ...] [--reps 200]    # PROTOCOL "Seeds"' tables
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import coupled_optimum, verdicts
from experiments.demos import plan, power
from experiments.release import seeds as release_seeds

NOISE = (0.35, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2)    # the table's noise multipliers f of each law's sd and tilt
COUNT_CAP = 64    # the table's search cap; past it the count is None (the cap)
LOOKS = (8, 16, 24, 40)
SPENDING = {"pocock": (1, 1, 1, 1), "obf": (1, 3, 6, 10)}    # each look's share of the level, normalised
PILOT_ROWS = len(plan.PROXY_SEEDS)    # a draw's rows: seed 1, the other pilot seeds, then the compared seeds
DESIGN = power.DESIGNS["width"]


def law(name, slope, noise):
    return coupled_optimum.calibration_law(name, slope, design=DESIGN, noise=noise)


def law_ratio(found):
    """The r a pilot reads on ``found``'s mean: √E σ̂² of `verdicts.run_noise` on the proxy's registered grid (the law's
    covariance there), over the κ̂h² `plan.pilot_ratio` fits to its mean."""
    index = [int(np.argmin(np.abs(found.offsets - x))) for x in DESIGN.grid]
    cells = len(found.offsets)
    sigma = np.asarray(found.sigma)[:cells, :cells][np.ix_(index, index)]    # width 0 (the proxy), the grid's lrs
    m = len(index)
    centring = np.eye(m) - 1 / m
    noise = math.sqrt(np.trace(centring @ sigma @ centring) / (m - 1))
    mean = found.mean[0][index]
    near = np.abs(DESIGN.grid - DESIGN.grid[np.argmin(mean)]) <= plan.PILOT_WINDOW * verdicts.STEP
    kappa = 2 * np.polyfit(DESIGN.grid[near], mean[near], 2)[0]
    return noise / (kappa * verdicts.STEP**2)


def _count(job):
    """(job, [r, the least compared-seed count in [2, COUNT_CAP] whose pass rate at drift 0 reaches verdicts.POWER
    (`seeds.smallest`, power taken monotone in n; None past the cap)])."""
    name, noise, reps, seed = job
    found = law(name, 0.0, noise)
    count = release_seeds.smallest(
        lambda n: coupled_optimum.gate_rates(found, n, reps, seed, "fixed", DESIGN)["pass"] >= verdicts.POWER,
        2, COUNT_CAP)
    print(f"{name} f={noise}: {count}", flush=True)
    return job, [law_ratio(found), count]


def counts(reps, seed, workers):
    """{law: [[r, seeds for verdicts.POWER or None], ...]} over NOISE: the frozen table `plan.seed_count` reads."""
    jobs = [(name, noise, reps, seed) for noise in reversed(NOISE) for name in power.LAWS]
    with Pool(workers) as pool:
        found = dict(pool.imap_unordered(_count, jobs))
    return {name: [found[name, noise, reps, seed] for noise in NOISE] for name in power.LAWS}


# ----- alternative estimators (a): `power.decider` tests ---------------------------------------------------------


def _complete(curves):
    """The seeds with every block loss finite, per width: (grids, seeds × widths × points-per-width tables)."""
    tables = [np.asarray(table, dtype=float) for _, table in curves]
    keep = np.all([np.isfinite(table).all(axis=1) for table in tables], axis=0)
    return [grid for grid, _ in curves], [table[keep] for table in tables]


def _tost(values, tau, expected):
    """TOST (fixed) or the one-sided test (falls) of the mean of ``values`` at verdicts.LEVEL."""
    if len(values) < 2 or not np.all(np.isfinite(values)):
        return False
    low, high = verdicts.interval(list(values))
    return -tau < low and high < tau if expected == "fixed" else high < 0


def per_seed(curves, axis, tau, expected):
    """Each complete seed's `verdicts.interpolant_optimum` per width, its OLS slope over ``axis``, their t (a seed
    without an interior optimum at some width counts as a failed test)."""
    grids, tables = _complete(curves)
    a = np.asarray(axis) - np.mean(axis)
    a /= a @ a
    slopes = []
    for s in range(len(tables[0])):
        try:
            slopes.append(sum(a_k * verdicts.interpolant_optimum(grid, table[s])
                              for a_k, grid, table in zip(a, grids, tables)))
        except ValueError:
            return False
    return _tost(slopes, tau, expected)


def joint(curves, axis, tau, expected):
    """One parabola per width through every complete seed's curve on its block; θ̂ the OLS slope over ``axis`` of their
    vertices, its t from each seed's linearised contribution (the delta method)."""
    grids, tables = _complete(curves)
    a = np.asarray(axis) - np.mean(axis)
    a /= a @ a
    if len(tables[0]) < 2:
        return False
    influence = np.zeros(len(tables[0]))
    theta = 0.0
    for a_k, grid, table in zip(a, grids, tables):
        c2, c1, _ = np.polyfit(grid, table.T, 2)    # per seed
        m2, m1 = c2.mean(), c1.mean()
        if m2 <= 0:
            return False
        theta += a_k * -m1 / (2 * m2)
        influence += a_k * (-(c1 - m1) / (2 * m2) + m1 * (c2 - m2) / (2 * m2**2))
    return _tost(theta + influence, tau, expected)


ESTIMATORS = {"per-seed": per_seed, "joint": joint}


def estimator_design(name):
    return power.design(plan.WIDTHS, power.CELLS, plan.TAU, power.REACH, True, ESTIMATORS[name])


# ----- sequential designs: one draw, several decisions ------------------------------------------------------------


def _draw(found, rows, seed, rep):
    """``rows`` loss vectors of ``found`` (as `coupled_optimum.gate_rates`), divergences inf."""
    u, s, _ = np.linalg.svd(np.asarray(found.sigma, dtype=float))
    shape = np.shape(found.mean)
    losses = np.ravel(found.mean) + np.random.default_rng([seed, rep]).standard_normal((rows, len(s))) @ (u * np.sqrt(s)).T
    losses = losses.reshape(rows, *shape)
    at_random = np.random.default_rng([seed, rep, 1]).random((rows, *shape)) < found.diverge
    losses[at_random | (losses > found.ceiling)] = np.inf
    return losses


def _decide(found, losses, n, test, arm):
    """`decider`'s decision at n compared seeds: seed 1 row 0, compared seed s ≥ 2 row PILOT_ROWS + s − 2."""
    index = {DESIGN.centre(arm) + x: j for j, x in enumerate(found.offsets)}
    row = lambda seed: 0 if seed == 1 else PILOT_ROWS + seed - 2
    decide = power.decider(power.CELLS, plan.TAU, True, test)
    return decide(found, n, arm, lambda k, lr, seed: losses[row(seed), k, index[lr]])[0]


def pilot(found, losses, arm):
    """The pilot's r̂ (`plan.pilot_ratio`) on the draw's seeds 1..PILOT_ROWS at the proxy's registered grid."""
    index = [int(np.argmin(np.abs(found.offsets - x))) for x in DESIGN.grid]
    return plan.pilot_ratio(DESIGN.centre(arm) + DESIGN.grid, losses[:PILOT_ROWS, 0, index])


def levels(share):
    """Gate 2.1's level split (verdicts.DRIFT_LEVELS) at ``share`` of it."""
    return {key: value * Fraction(share) for key, value in verdicts.DRIFT_LEVELS.items()}


def _sequential(job):
    """(passed, seeds spent) per draw of one design on one law."""
    name, noise, slope, kind, reps, seed = job
    found = law(name, slope, noise)
    arm = "engine"
    out = []
    for rep in range(reps):
        losses = _draw(found, PILOT_ROWS + plan.COMPARED_SEEDS, seed, rep)
        if kind == "ssr":
            n = plan.seed_count(pilot(found, losses, arm))
            out.append((_decide(found, losses, n, power.gate(), arm), n))
            continue
        shares = np.asarray(SPENDING[kind], dtype=float)
        shares = [Fraction(x).limit_denominator(1000) for x in shares / shares.sum()]
        for n, share in zip(LOOKS, shares):
            if passed := _decide(found, losses, n, power.gate(levels(share)), arm):
                break
        out.append((passed, n))
    return job, out


def _estimator(job):
    """(job, {"count": seeds for verdicts.POWER at drift 0 or None, "size": the largest pass rate at drift ±τ over
    SIZE_COUNTS}) of an estimator on one law."""
    name, law_name, reps, seed = job
    design = estimator_design(name)
    found = release_seeds.estimate(lambda n: coupled_optimum.gate_rates(law(law_name, 0.0, 1.0), n, reps, seed, "fixed",
                                                                        design)["pass"],
                                   verdicts.POWER, reps, 2, COUNT_CAP)
    size = max(coupled_optimum.gate_rates(law(law_name, slope, 1.0), n, reps, seed, "fixed", design)["pass"]
               for slope in (plan.TAU, -plan.TAU) for n in SIZE_COUNTS)
    return job, {"count": None if found is None else found["n"], "size": size}


SIZE_COUNTS = (8, 16, 40, 128)    # beyond the cap too: a shape bias seeds do not shrink grows the size
TABLE_NOISE = (0.5, 0.7, 1.0)
SEQUENTIAL = ("ssr", "pocock", "obf")


def table(designs, reps, seed, workers):
    """PROTOCOL "Seeds"' tables for ``designs``: the estimators at the registered laws (f = 1), then the sequential
    designs per law at TABLE_NOISE."""
    estimators = [name for name in ESTIMATORS if name in designs]
    sequential = [kind for kind in SEQUENTIAL if kind in designs]
    with Pool(workers) as pool:
        found = dict(pool.map(_estimator, [(name, law_name, reps, seed) for name in estimators
                                           for law_name in power.LAWS]))
        runs = dict(pool.map(_sequential, [(law_name, noise, slope, kind, reps, seed) for kind in sequential
                                           for noise in TABLE_NOISE for law_name in power.LAWS
                                           for slope in (0.0, plan.TAU, -plan.TAU)]))
    lines = [f"{reps} draws, seed {seed}."]
    if estimators:
        lines += ["", f"Estimators at the registered laws (f = 1): seeds for {verdicts.POWER} power (> {COUNT_CAP}: none "
                  f"found), and the size, the largest pass rate at drift ±τ over {SIZE_COUNTS} compared seeds.", "",
                  "| estimator | " + " | ".join(power.LAWS) + " | size |", "|---" * (len(power.LAWS) + 2) + "|"]
        for name in estimators:
            rows = [found[name, law_name, reps, seed] for law_name in power.LAWS]
            lines.append(f"| {name} | " + " | ".join(f"> {COUNT_CAP}" if row["count"] is None else str(row["count"])
                                                    for row in rows) + f" | {max(row['size'] for row in rows):.3f} |")
    if sequential:
        lines += ["", "Sequential designs, per law and noise f: power at drift 0 / mean compared seeds there / the size "
                  "(the larger pass rate at drift ±τ) / mean seeds at ±τ.", "",
                  "| design | f | " + " | ".join(power.LAWS) + " |", "|---" * (len(power.LAWS) + 2) + "|"]
        for kind in sequential:
            for noise in TABLE_NOISE:
                cells = []
                for law_name in power.LAWS:
                    at = [runs[law_name, noise, slope, kind, reps, seed] for slope in (0.0, plan.TAU, -plan.TAU)]
                    cells.append(f"{np.mean([p for p, _ in at[0]]):.2f} / {np.mean([n for _, n in at[0]]):.1f} / "
                                 f"{max(np.mean([p for p, _ in rate]) for rate in at[1:]):.3f} / "
                                 f"{np.mean([n for rate in at[1:] for _, n in rate]):.1f}")
                lines.append(f"| {kind} | {noise} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("counts", "table"))
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--designs", nargs="+", choices=(*ESTIMATORS, *SEQUENTIAL), default=(*ESTIMATORS, *SEQUENTIAL))
    args = parser.parse_args(argv)
    if args.command == "counts":
        found = counts(args.reps, args.seed, args.workers)
        plan.SEED_COUNTS.write_text(json.dumps({"reps": args.reps, "seed": args.seed, "noise": NOISE,
                                                "counts": found}, indent=1) + "\n", encoding="utf-8")
        return 0
    print(table(args.designs, args.reps, args.seed, args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
