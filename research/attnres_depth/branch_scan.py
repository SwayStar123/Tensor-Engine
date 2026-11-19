"""Post-hoc (not pre-registered): at each model's L0-optimal base lr, scan the branch-output (wo, w2) init and lr
factor 2^k on top of the engine arm at L = 4 and 16; the optimal k's shift is the depth exponent the data prefer.

    python research/attnres_depth/branch_scan.py OUT
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analyze import load

HERE = Path(__file__).resolve().parent
LR = {"attnres": -8.0, "prenorm": -5.5}         # the L0 grid optimum of each model (seed-mean val)
KS = {("attnres", 4): (-2, -1, 0, 1, 2, 3), ("attnres", 16): (-3, -2, -1, 0, 1, 2),     # each first 5 points, then
      ("prenorm", 4): (-3, -2, -1, 0, 1, 2), ("prenorm", 16): (-3, -2, -1, 0, 1, 2, 3)}  # extended past an edge minimum


def done(rows, model, depth, k, seed):
    """k = 0 at the scan's lr is the sweep's own engine run."""
    return any((r["model"], r["arm"], r["depth"], r["log2_lr"], r["seed"], r.get("branch", 0)) ==
               (model, "engine", depth, LR[model], seed, k) for r in rows)


if __name__ == "__main__":
    out, rows = sys.argv[1], load(sys.argv[1])
    jobs = [(m, d, k, s) for (m, d), ks in KS.items() for k in ks for s in (0, 1, 2) if not done(rows, m, d, k, s)]
    jobs.sort(key=lambda j: -j[1])           # long jobs first
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: subprocess.run(
            [sys.executable, str(HERE / "run.py"), out, j[0], "engine", str(j[1]), str(LR[j[0]]), str(j[3]),
             "--branch", str(j[2])], check=True, stdout=subprocess.DEVNULL), jobs))
