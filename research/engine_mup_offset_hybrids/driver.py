"""Adaptive half-octave sweeps of each variant on the hybrids, resumable from logs/runs.jsonl.

Phase 1, proxy (arch, 64): grid starts at PROXY_CENTRE ± 1 octave. Phase 2, targets (arch, 128 / 256): grid starts at
the variant's proxy grid best ± 1 step. Both extend past an edge best until the seed-mean best is interior
(transfer_compare's `missing`). `--paired`: the eps variant only at the engine arm's best grid point of each cell.
`--seeds` adds seeds to cells already swept (the resolution check)."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))

from driver import STEP, best_grid, seed_means  # noqa: E402

LOG = Path(__file__).parent / "logs" / "runs.jsonl"
BASE = Path(__file__).resolve().parents[1] / "transfer_compare" / "logs" / "runs.jsonl"
ENDPOINTS = {"engine": "engine", "mup": "all"}      # transfer_compare arm -> bitwise-equal variant
PROXY_CENTRE = -9.0                                 # between the engine (-8.3..-7.6) and μP (-9.8..-9.5) hybrid proxies
SEEDS = (0, 1, 2)


def load():
    """{(variant, arch, width, log2 lr, seed): excess}: transfer_compare's engine / μP hybrid runs as variants
    engine / all, then this study's runs."""
    runs = {}
    for line in BASE.read_text().splitlines():
        r = json.loads(line)
        if r["arm"] in ENDPOINTS and r["arch"] in ("gdn", "kda") and r["width"] <= 256:
            runs[(ENDPOINTS[r["arm"]], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            runs[(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
    return runs


def missing(runs, cell, centre, half):
    """Grid points to run next ([] when done): centre ± `half` steps, then past an edge best."""
    pts = seed_means(runs, cell)
    if not pts:
        return [centre + STEP * i for i in range(-half, half + 1)]
    best, ks = min(pts, key=pts.get), sorted(pts)
    return [k for k, edge in ((best - STEP, best == ks[0]), (best + STEP, best == ks[-1])) if edge]


def run_one(task):
    import torch
    from sweep import train
    from variants import build
    torch.set_num_threads(1)
    variant, arch, width, k, seed = task
    t0 = time.time()
    r = train(variant, arch, width, 2.0 ** k, seed, builder=build)
    r.update(arm=variant, arch=arch, width=width, log2_lr=k, seed=seed, seconds=round(time.time() - t0, 1))
    return r


def record(runs, r):
    runs[(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
    with LOG.open("a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"], round(r["excess"], 5), r["seconds"], flush=True)


def run_tasks(pool, runs, tasks):
    for f in as_completed([pool.submit(run_one, t) for t in tasks if t not in runs]):
        record(runs, f.result())


def drive(pool, runs, cells, centres, half):
    """Run each cell to completion, refilling a cell as soon as its pending runs finish."""
    pending = {}

    def refill(cell):
        for k in missing(runs, cell, centres[cell], half):
            for s in SEEDS:
                if (*cell, k, s) not in runs:
                    pending[pool.submit(run_one, (*cell, k, s))] = cell
    for cell in sorted(cells, key=lambda c: -c[2]):
        refill(cell)
    while pending:
        f = next(as_completed(pending))
        cell = pending.pop(f)
        record(runs, f.result())
        if cell not in pending.values():
            refill(cell)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="")
    ap.add_argument("--archs", default="gdn,kda")
    ap.add_argument("--paired", action="store_true", help="eps at the engine's best grid point of each cell")
    ap.add_argument("--seeds", default="", help="extra seeds for --variants' existing grids at --widths")
    ap.add_argument("--widths", default="64")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    runs = load()
    archs = a.archs.split(",")
    with ProcessPoolExecutor(a.workers) as pool:
        if a.paired:
            cells = [(arch, w) for w in (256, 128, 64) for arch in archs]
            run_tasks(pool, runs, [("eps", arch, w, best_grid(runs, ("engine", arch, w)), s)
                                   for arch, w in cells for s in SEEDS])
        elif a.seeds:
            run_tasks(pool, runs, [(v, arch, int(w), k, int(s)) for v in a.variants.split(",") for arch in archs
                                   for w in a.widths.split(",") for k in seed_means(runs, (v, arch, int(w)))
                                   for s in a.seeds.split(",")])
        else:
            variants = a.variants.split(",")
            proxies = [(v, arch, 64) for v in variants for arch in archs]
            drive(pool, runs, proxies, {c: PROXY_CENTRE for c in proxies}, 2)
            cells = [(v, arch, w) for v in variants for arch in archs for w in (128, 256)]
            drive(pool, runs, cells, {c: best_grid(runs, (c[0], c[1], 64)) for c in cells}, 1)
