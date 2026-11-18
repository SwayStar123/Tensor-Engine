"""Adaptive half-octave sweeps of every (arm, arch, width) cell on a pool of single-thread workers, resumable from
logs/runs.jsonl. Phase 1: each arm's proxy (dense, width 64). Phase 2: every target cell, its grid centred on the arm's
transferred lr (the proxy's best grid point) and extended until the seed-mean best has a finite neighbour on each side."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

LOG = Path(__file__).parent / "logs" / "runs.jsonl"
SEEDS = (0, 1, 2)
STEP = 0.5          # half-octave lattice in log2 lr
ARMS = ("sp", "mup", "engine")


def load():
    runs = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            runs[(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
    return runs


def seed_means(runs, cell):
    """{log2 lr: seed-mean excess} over grid points with every seed run (inf if any seed diverged)."""
    pts = {}
    for k in sorted({key[3] for key in runs if key[:3] == cell}):
        vals = [runs.get((*cell, k, s)) for s in SEEDS]
        if None not in vals:
            pts[k] = float(np.mean(vals))
    return pts


def missing(runs, cell, center):
    """Grid points to run next, or [] when the cell is done: start at center ± 2 steps, extend past an edge best."""
    pts = seed_means(runs, cell)
    if not pts:
        return [center + STEP * i for i in range(-2, 3)]
    best = min(pts, key=pts.get)
    ks = sorted(pts)
    out = []
    if best == ks[0]:
        out.append(best - STEP)
    if best == ks[-1]:
        out.append(best + STEP)
    if center not in pts:
        out.append(center)
    return out


def run_one(task):
    import time

    import torch
    from sweep import train
    torch.set_num_threads(1)
    arm, arch, width, k, seed = task
    t0 = time.time()
    r = train(arm, arch, width, 2.0 ** k, seed)
    r.update(arm=arm, arch=arch, width=width, log2_lr=k, seed=seed, seconds=round(time.time() - t0, 1))
    return r


def best_grid(runs, cell):
    pts = seed_means(runs, cell)
    return min(pts, key=pts.get)


def drive(cells, centers, workers):
    """Run every cell to completion, refilling a cell as soon as its pending runs finish; centers: cell -> grid centre."""
    runs = load()
    pending = {}            # future -> cell
    with ProcessPoolExecutor(workers) as pool:
        def refill(cell):
            for k in missing(runs, cell, centers[cell]):
                for s in SEEDS:
                    if (*cell, k, s) not in runs:
                        pending[pool.submit(run_one, (*cell, k, s))] = cell
        for cell in sorted(cells, key=lambda c: -c[2]):         # widest first
            refill(cell)
        while pending:
            f = next(as_completed(pending))
            cell = pending.pop(f)
            r = f.result()
            runs[(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
            with LOG.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(*cell, r["log2_lr"], r["seed"], round(r["excess"], 4), flush=True)
            if cell not in pending.values():
                refill(cell)
    return runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,256")
    ap.add_argument("--archs", default="dense,gdn,kda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    proxies = [(arm, "dense", 64) for arm in ARMS]
    runs = drive(proxies, {c: -9.0 for c in proxies}, a.workers)
    transfer = {arm: best_grid(runs, (arm, "dense", 64)) for arm in ARMS}
    print("transferred log2 lr", transfer, flush=True)
    cells = [(arm, arch, int(w)) for w in a.widths.split(",") for arch in a.archs.split(",")
             for arm in a.arms.split(",")]
    drive(cells, {c: transfer[c[0]] for c in cells}, a.workers)
