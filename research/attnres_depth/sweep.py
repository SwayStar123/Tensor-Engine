"""Run the pre-registered cells (PREREGISTRATION.md) on 4 single-threaded workers; resumable (skips rows already in OUT).

    python research/attnres_depth/sweep.py OUT

A cell's grid starts as 5 half-octave points centred on its model's L0 optimum and grows by 2 points past an edge while
the seed-mean val minimum sits on that edge.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analyze import fit_optimum, load, mean_curve

HERE = Path(__file__).resolve().parent
SEEDS, STEP, WORKERS, LO, HI = (0, 1, 2), 0.5, 4, -13.0, -2.0
L0_CENTRE = -7.5         # the L0 pilot's optimum (one seed, octave grid), only where the L0 grid starts
CELLS = [("attnres", "engine", 4), ("prenorm", "engine", 4),
         ("attnres", "engine", 16), ("attnres", "completep", 16), ("prenorm", "mup", 16), ("prenorm", "engine", 16),
         ("attnres", "engine", 8), ("attnres", "completep", 8), ("prenorm", "mup", 8), ("prenorm", "engine", 8)]
# ("attnres", "mup", 16) was dropped for budget: on attnres mup differs from engine in eps only (REPORT.md)


def run(out, model, arm, depth, lrs):
    done = {(r["log2_lr"], r["seed"]) for r in load(out) if (r["model"], r["arm"], r["depth"]) == (model, arm, depth)}
    jobs = [(lr, s) for lr in lrs for s in SEEDS if (lr, s) not in done]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda job: subprocess.run(
            [sys.executable, str(HERE / "run.py"), out, model, arm, str(depth), str(job[0]), str(job[1])],
            check=True, stdout=subprocess.DEVNULL), jobs))


def cell(out, model, arm, depth):
    """L0 is shared by every arm (they coincide there); grids centre on the model's L0 optimum."""
    if depth == 4:
        arm = "engine"
        centre = L0_CENTRE
    else:
        centre = round(fit_optimum(mean_curve(load(out), model, "engine", 4))[0] / STEP) * STEP
    lrs = [centre + STEP * k for k in range(-2, 3)]
    while True:
        run(out, model, arm, depth, lrs)
        curve = mean_curve(load(out), model, arm, depth)
        best = min(curve, key=curve.get)
        if best == min(lrs) and best - 2 * STEP >= LO:
            lrs = [best - STEP * k for k in (2, 1)] + lrs
        elif best == max(lrs) and best + 2 * STEP <= HI:
            lrs = lrs + [best + STEP * k for k in (1, 2)]
        else:
            return


if __name__ == "__main__":
    out = sys.argv[1]
    for model, arm, depth in CELLS:
        cell(out, model, arm, depth)
        print(json.dumps({"cell": [model, arm, depth], "rows": len(load(out))}), flush=True)
