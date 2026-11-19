"""The pre-registered runs (PREREGISTRATION.md) on 4 single-threaded workers; resumable (skips rows already in OUT).

    python research/depth_coherence/scan.py OUT

Probe cells: each model at each depth at its probe factor K (`PROBE_K`). Optimum cells: pre-norm's branch factor at
L = 32 and 64 on a 5-point grid, grown by 2 points past an edge holding the seed-mean minimum.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analyze import SEEDS, curve, load

HERE = Path(__file__).resolve().parent
# the branch factor nearest each depth's measured optimum in the earlier studies (PREREGISTRATION.md)
PROBE_K = {"prenorm": {4: -1, 8: -1, 16: -1, 32: 0, 64: 0},
           "attnres": {4: 4, 8: 5, 16: 4, 32: 5},
           "mhc": {4: -1, 8: -1, 16: 0, 32: 1, 64: 1}}
OPTIMUM = {32: [-2, -1, 0, 1, 2], 64: [-2, -1, 0, 1, 2]}       # pre-norm's grids
WIDTHS = (32, 128)          # PREREGISTRATION_WIDTH.md: pre-norm probes at L = 4...32, width 64's probe factors
K_BOUND, WORKERS = 9, 3
HEAVY = ("mhc", 64)     # ~4.3 GB a run: run two at a time, after the rest (more ran out of memory)


def execute(out, jobs):
    have = {(r["model"], r["depth"], r["k"], r["seed"], r.get("width", 64)) for r in load(out)}
    jobs = sorted({j for j in jobs if (j[0], j[1], float(j[2]), j[3], j[4] if len(j) > 4 else 64) not in have},
                  key=lambda j: -j[1] * (4 if j[0] == "attnres" else 2 if j[0] == "mhc" else 1))   # long jobs first
    for batch, workers in (([j for j in jobs if j[:2] != HEAVY], WORKERS), ([j for j in jobs if j[:2] == HEAVY], 2)):
        run(out, batch, workers)


def run(out, jobs, workers):
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda j: subprocess.run([sys.executable, str(HERE / "train.py"), out, *map(str, j[:4]),
                                                *(["--width", str(j[4])] if len(j) > 4 else [])], check=True,
                                               stdout=subprocess.DEVNULL), jobs))


def grow(rows, depth, ks):
    c = curve(rows, "prenorm", depth)
    best = min(c, key=c.get)
    if best == min(ks) and best - 2 >= -K_BOUND:
        return [best - 2, best - 1] + ks
    if best == max(ks) and best + 2 <= K_BOUND:
        return ks + [best + 1, best + 2]
    return None


if __name__ == "__main__":
    out = sys.argv[1]
    grids = dict(OPTIMUM)
    jobs = [(m, d, k, s) for m, ks in PROBE_K.items() for d, k in ks.items() for s in SEEDS]
    jobs += [("prenorm", d, k, s, w) for w in WIDTHS for d, k in PROBE_K["prenorm"].items() if d <= 32 for s in SEEDS]
    while True:
        execute(out, jobs + [("prenorm", d, k, s) for d, ks in grids.items() for k in ks for s in SEEDS])
        grown = {d: grow(load(out), d, ks) for d, ks in grids.items()}
        if not any(grown.values()):
            break
        grids = {d: grown[d] or ks for d, ks in grids.items()}
    print(json.dumps({"rows": len(load(out))}))
