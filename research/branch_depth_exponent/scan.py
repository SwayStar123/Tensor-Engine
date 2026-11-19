"""The pre-registered runs (PREREGISTRATION.md) on 4 single-threaded workers; resumable (skips rows already in OUT).

    python research/branch_depth_exponent/scan.py OUT STUDY

Each arm's cell (model, delta, depth) scans the branch factor k on an octave grid: 5 points centred on its STUDIES centre at
L = 4, elsewhere on the arm's L = 4 seed-mean optimum (rounded), grown by 2 points past an edge while the seed-mean
minimum sits on it.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analyze import DEPTHS, L0, cell_rows, curve, fit_optimum, load

HERE = Path(__file__).resolve().parent
STEPS = 400                             # the pilot (PREREGISTRATION.md)
LR = {"attnres": -8.0, "prenorm": -5.5}  # the engine's tuned L = 4 base lr (attnres_depth's pre-registered sweep)
# per pre-registration: (model, delta, seeds) per arm, and each model's L = 4 grid centre
STUDIES = {
    "branch_depth_exponent": ((("attnres", 0.0, (10, 11, 12)), ("prenorm", 0.0, (10, 11, 12)),
                               ("prenorm", -1.0, (20, 21, 22))), {"attnres": 2, "prenorm": -1}),
    "attnres_depth_rule": ((("attnres", 0.0, (30, 31, 32)), ("prenorm", 0.0, (30, 31, 32)),
                            ("prenorm", -1.0, (40, 41, 42))), {"attnres": 4, "prenorm": -1}),
}
K_BOUND, WORKERS = 9, 4


def jobs_for(rows, arm, depth, ks):
    model, delta, seeds = arm
    have = {(r["k"], r["seed"]) for r in cell_rows(rows, model, delta, depth)}
    return [(model, depth, k, s, delta) for k in ks for s in seeds if (float(k), s) not in have]


def execute(out, jobs):
    jobs = sorted(jobs, key=lambda j: (-j[1], j[0] == "prenorm"))      # long jobs first
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda j: subprocess.run(
            [sys.executable, str(HERE / "train.py"), out, j[0], str(j[1]), str(LR[j[0]]), str(j[2]), str(j[3]),
             "--steps", str(STEPS), "--delta", str(j[4])], check=True, stdout=subprocess.DEVNULL), jobs))


def grow(rows, arm, depth, ks):
    """The grid with 2 points added past an edge holding the seed-mean minimum, or None when it needs none."""
    c = curve(cell_rows(rows, arm[0], arm[1], depth))
    best = min(c, key=c.get)
    if best == min(ks) and best - 2 >= -K_BOUND:
        return [best - 2, best - 1] + ks
    if best == max(ks) and best + 2 <= K_BOUND:
        return ks + [best + 1, best + 2]
    return None


def stage(out, cells):
    """Runs every cell's grid, growing grids until none has an edge minimum; returns {cell: grid}."""
    while True:
        execute(out, [j for (arm, depth), ks in cells.items() for j in jobs_for(load(out), arm, depth, ks)])
        rows = load(out)
        grown = {cell: grow(rows, *cell, ks) for cell, ks in cells.items()}
        if not any(grown.values()):
            return cells
        cells = {cell: grown[cell] or ks for cell, ks in cells.items()}


if __name__ == "__main__":
    out, (arms, l0_centre) = sys.argv[1], STUDIES[sys.argv[2]]
    start = [-2, -1, 0, 1, 2]
    stage(out, {(arm, L0): [l0_centre[arm[0]] + i for i in start] for arm in arms})
    rows = load(out)
    centre = {arm: round(fit_optimum(curve(cell_rows(rows, arm[0], arm[1], L0)))[0]) for arm in arms}
    stage(out, {(arm, d): [centre[arm] + i for i in start] for arm in arms for d in DEPTHS if d != L0})
    print(json.dumps({"rows": len(load(out))}))
