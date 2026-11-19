"""The pre-registered runs (PREREGISTRATION.md) on 4 single-threaded workers; resumable (skips rows already in OUT).

    python research/mhc_transfer/scan.py OUT

Stage A: the L = 4 base-lr scan. Stage B: every other lr cell (centred on A's optimum), and the L = 4 branch, gate
and control factor scans at the base lr. Stage C: the factor scans at the other depths, centred on their L = 4
optimum. Every grid grows by 2 points past an edge holding the seed-mean minimum.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analyze import (CONTROL_SEEDS, COORD, L0, SEEDS, W0, base_lr, cell_rows, curve, fit_optimum, load)

HERE = Path(__file__).resolve().parent
STEPS, WORKERS = 200, 4
L4_LR = [-8, -7, -6, -5, -4]                      # the pilot's optimum (2^-6) +- 2 octaves
BOUNDS = {"lr": (-14, 0), "branch": (-6, 6), "gate": (-6, 6), "control": (-6, 6)}


def job(study, arm, width, depth, x, seed, lr):
    args = [arm, str(width), str(depth), str(x if study == "lr" else lr), str(seed), "--steps", str(STEPS)]
    if study in ("branch", "control"):
        args += ["--branch", str(x)] + (["--branch-delta", "-1"] if study == "control" else [])
    if study == "gate":
        args += ["--gate", str(x)]
    return tuple(args)


def jobs_for(rows, cell, xs, lr):
    study, arm, width, depth = cell
    have = {(r[COORD[study]], r["seed"]) for r in cell_rows(rows, study, arm, width, depth, lr)}
    seeds = CONTROL_SEEDS if study == "control" else SEEDS
    return [job(study, arm, width, depth, x, s, lr) for x in xs for s in seeds if (float(x), s) not in have]


def execute(out, jobs):
    jobs = sorted(set(jobs), key=lambda j: -int(j[2]) * int(j[1]) ** 2)        # long jobs first
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda j: subprocess.run([sys.executable, str(HERE / "train.py"), out, *j], check=True,
                                               stdout=subprocess.DEVNULL), jobs))


def grow(rows, cell, xs, lr):
    """The grid with 2 points added past an edge holding the seed-mean minimum, or None when it needs none."""
    c = curve(cell_rows(rows, *cell, lr), "val", cell[0])
    best = min(c, key=c.get)
    lo, hi = BOUNDS[cell[0]]
    if best == min(xs) and best - 2 >= lo:
        return [best - 2, best - 1] + xs
    if best == max(xs) and best + 2 <= hi:
        return xs + [best + 1, best + 2]
    return None


def stage(out, cells, lr=None):
    """Runs every cell's grid, growing grids until none has an edge minimum."""
    while True:
        execute(out, [j for cell, xs in cells.items() for j in jobs_for(load(out), cell, xs, lr)])
        rows = load(out)
        grown = {cell: grow(rows, cell, xs, lr) for cell, xs in cells.items()}
        if not any(grown.values()):
            return
        cells = {cell: grown[cell] or xs for cell, xs in cells.items()}


def centred(c, half=1):
    return [c + i for i in range(-half, half + 1)]


if __name__ == "__main__":
    out = sys.argv[1]
    stage(out, {("lr", "engine", W0, L0): L4_LR})
    rows = load(out)
    lr = base_lr(rows)
    lr_cells = {("lr", arm, W0, d): centred(lr) for arm in ("engine", "mup") for d in (8, 16, 32)}
    lr_cells |= {("lr", "analogy", W0, 32): centred(lr)}
    lr_cells |= {("lr", "engine", w, L0): centred(lr) for w in (128, 256)}
    factor_l4 = {(study, "engine", W0, L0): centred(0, 2) for study in ("branch", "gate", "control")}
    execute(out, [j for cell, xs in lr_cells.items() for j in jobs_for(rows, cell, xs, None)]
            + [j for cell, xs in factor_l4.items() for j in jobs_for(rows, cell, xs, lr)])
    stage(out, lr_cells)
    stage(out, factor_l4, lr)
    rows = load(out)
    k4 = {s: round(fit_optimum(curve(cell_rows(rows, s, "engine", W0, L0, lr), "val", s))[0])
          for s in ("branch", "gate", "control")}
    factor = {("branch", "engine", W0, d): centred(k4["branch"]) for d in (8, 16, 32)}
    factor |= {("gate", "engine", W0, 32): centred(k4["gate"]), ("control", "engine", W0, 16): centred(k4["control"])}
    stage(out, factor, lr)
    print(json.dumps({"rows": len(load(out)), "base_lr": lr, "k4": k4}))
