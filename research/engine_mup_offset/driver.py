"""Adaptive half-octave sweeps of each variant on dense at widths 64 / 128 / 256 (transfer_compare's protocol: tune at
64, centre each target on the proxy's grid best, extend until the best seed mean is interior); resumable from
logs/runs.jsonl."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))

from driver import SEEDS, best_grid, missing  # noqa: E402

LOG = Path(__file__).parent / "logs" / "runs.jsonl"
PROXY_CENTRE = -8.0     # the engine arm's transferred lr


def load():
    runs = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            runs[(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
    return runs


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


def drive(pool, runs, cells, centres):
    """Run each cell to completion; a cell is refilled as soon as its pending runs finish."""
    pending = {}

    def refill(cell):
        for k in missing(runs, cell, centres[cell]):
            for s in SEEDS:
                if (*cell, k, s) not in runs:
                    pending[pool.submit(run_one, (*cell, k, s))] = cell
    for cell in sorted(cells, key=lambda c: -c[2]):
        refill(cell)
    while pending:
        f = next(as_completed(pending))
        cell = pending.pop(f)
        r = f.result()
        runs[(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
        with LOG.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(*cell, r["log2_lr"], r["seed"], round(r["excess"], 4), r["seconds"], flush=True)
        if cell not in pending.values():
            refill(cell)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--widths", default="64,128,256")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    variants = a.variants.split(",")
    runs = load()
    with ProcessPoolExecutor(a.workers) as pool:
        proxies = [(v, "dense", 64) for v in variants]
        drive(pool, runs, proxies, {c: PROXY_CENTRE for c in proxies})
        cells = [(v, "dense", int(w)) for v in variants for w in a.widths.split(",") if int(w) != 64]
        drive(pool, runs, cells, {c: best_grid(runs, (c[0], "dense", 64)) for c in cells})
