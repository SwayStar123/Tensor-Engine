"""The runs of PREREG.md on 4 single-threaded workers; resumable (skips rows already in the stage's file).

    python research/stream_share_depth/scan.py OUT_DIR pilot|e2|e1

pilot: fixed (L, k) points, the forecasts' statistics only. e2 / e1: each (depth) cell scans k on an octave grid, grown
by 2 points past an edge while the seed-mean val minimum sits on it (as `branch_depth_exponent/scan.py`).
"""
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LR = {"attnres": -8.0, "prenorm": -5.5}  # the engine's tuned L = 4 base lr (as branch_depth_exponent)
K_BOUND, WORKERS = 6, 4
PILOT_SEEDS = (40, 41)
# stage: model, steps, seeds, {depth: starting grid}
PILOT = [("attnres", steps, {4: [1, 2, 3], 32: [-2, 0, 2]}) for steps in (100, 400)] + \
        [("prenorm", 400, {4: [-2, -1, 0], 32: [-2, -1, 0, 1]})]
STAGES = {"e2": ("attnres", 100, tuple(range(10, 16)), {4: [0, 1, 2, 3, 4], 32: [-2, -1, 0, 1, 2]}),
          "e1": ("prenorm", 400, tuple(range(30, 36)), {d: [-3, -2, -1, 0, 1] for d in (4, 8, 16, 32)})}


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def execute(out, jobs):
    have = {(r["model"], r["steps"], r["depth"], r["k"], r["seed"]) for r in load(out)}
    todo = sorted({j for j in jobs if (j[0], j[1], j[2], float(j[3]), j[4]) not in have}, key=lambda j: -j[1] * j[2])
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda j: subprocess.run(
            [sys.executable, str(HERE / "train.py"), out, j[0], str(j[2]), str(LR[j[0]]), str(j[3]), str(j[4]),
             "--steps", str(j[1])], check=True, stdout=subprocess.DEVNULL), todo))


def grow(rows, ks):
    """The grid with 2 points added past an edge holding the seed-mean minimum, or None when it needs none."""
    by_k = {}
    for r in rows:
        by_k.setdefault(r["k"], []).append(r["val"])
    best = min(by_k, key=lambda k: statistics.mean(by_k[k]))
    if best == min(ks) and best - 2 >= -K_BOUND:
        return [best - 2, best - 1] + ks
    if best == max(ks) and best + 2 <= K_BOUND:
        return ks + [best + 1, best + 2]
    return None


def stage(out, model, steps, seeds, grids):
    while True:
        execute(out, [(model, steps, d, k, s) for d, ks in grids.items() for k in ks for s in seeds])
        rows = load(out)
        grown = {d: grow([r for r in rows if r["depth"] == d], ks) for d, ks in grids.items()}
        if not any(grown.values()):
            return
        grids = {d: grown[d] or ks for d, ks in grids.items()}


if __name__ == "__main__":
    out_dir, name = Path(sys.argv[1]), sys.argv[2]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = str(out_dir / f"{name}.jsonl")
    if name == "pilot":
        execute(out, [(m, steps, d, k, s) for m, steps, grid in PILOT for d, ks in grid.items() for k in ks
                      for s in PILOT_SEEDS])
    else:
        stage(out, *STAGES[name])
    print(json.dumps({"rows": len(load(out))}))
