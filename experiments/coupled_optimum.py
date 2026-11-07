"""Variance of gate 2.1's per-width lr vertices and cross-width slope under three seed designs, CPU Llama, engine arm.

Designs: independent (every run its own randomness), registered (seed s at every width and lr: CRN across lr, common
data across widths, init not nested), coupled (registered plus `RunConfig.nested_init`).  Runs go through
`release.train.main`; the data is a fixed random sparse Markov chain written in `Shards`' format.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from experiments import verdicts
from experiments.release import analyze, sweep

ROOT = Path(__file__).parents[1] / "results" / "coupled_optimum"
DESIGNS = ("independent", "registered", "coupled")
WIDTHS = (32, 64, 128)
# PROTOCOL's half-octave step; pilot (1 seed, 1-octave grid) vertices at widths 32/64/128 were -3.4/-3.8/-4.2, so
# -5.25..-2.25 keeps every width's seeds off the edge by at least two points
GRID = tuple(-3.75 + 0.5 * i for i in range(-3, 4))
DEPTH, VOCAB, SEQ, BATCH, STEPS = 2, 256, 32, 16, 200
HEAD_DIM = 8    # width 32 then has the 4 heads GQA kv_heads = heads // 4 needs to scale
SUCCESSORS = 16    # a state non-zero transitions: the source entropy is below log 16 nats
SPLITS = {"train": 1 << 19, "val": 1 << 15, "test": 1 << 15}


def write_data(directory=ROOT / "data"):
    """The fixed source (law drawn from seed 0) as manifest.json plus one uint16 shard per split."""
    directory = Path(directory)
    if (directory / "manifest.json").exists():
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nxt = np.stack([rng.choice(VOCAB, SUCCESSORS, replace=False) for _ in range(VOCAB)])
    cum = rng.dirichlet(np.ones(SUCCESSORS), VOCAB).cumsum(1)
    splits = {}
    for name, count in SPLITS.items():
        draws, tokens = rng.random(count), np.empty(count, dtype="<u2")
        tokens[0] = rng.integers(VOCAB)
        for t in range(1, count):
            state = tokens[t - 1]
            tokens[t] = nxt[state, min(int(np.searchsorted(cum[state], draws[t])), SUCCESSORS - 1)]
        tokens.tofile(directory / f"{name}.bin")
        splits[name] = [{"file": f"{name}.bin"}]
    (directory / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": splits}))
    return directory


def run_seed(design, k, j, seed):
    """The training seed of seed ``seed`` at width index ``k`` and lr index ``j``."""
    return seed + 1000 * k + 100000 * j if design == "independent" else seed


def config(design, width, lr, seed, k, j, data):
    tokens = STEPS * BATCH * SEQ
    # base_config sizes a 64-head_dim Llama for its resource plan, which these widths overrule below
    c = sweep.base_config("small", "W", "llama", "engine", 64, DEPTH, lr, run_seed(design, k, j, seed), tokens=tokens)
    c.update(
        width=width, name=f"{design}-d{width}-lr{lr:g}-s{seed}", vocab=VOCAB, seq=SEQ, head_dim=HEAD_DIM,
        trace_axes={"width": [min(WIDTHS), 2 * min(WIDTHS)], "depth": [1, 2]}, batch_seqs=BATCH, micro_seqs=BATCH,
        reference={"batch_seqs": BATCH, "tokens": tokens}, mup_base_width=min(WIDTHS), eval_every=0,
        eval_tokens=SPLITS["val"], final_eval_tokens=SPLITS["val"], data_dir=str(data), compile=False,
        act_ckpt=False, parallel="ddp", ckpt_minutes=0, nodes=1, nested_init=design == "coupled",
    )
    return c


def run_one(job):
    """Train one config through `release.train.main`; returns (key, final val loss, wall seconds)."""
    import time
    import torch
    from experiments.release import train
    torch.set_num_threads(1)
    key, path = job
    start = time.monotonic()
    train.main(path)
    final = json.loads((train._root() / "runs" / Path(path).stem / "final.json").read_text())
    return key, final["val_loss"], time.monotonic() - start


def measure(designs, seeds, grid, widths, workers, out):
    data = write_data()
    os.environ["RELEASE_ROOT"] = str(ROOT / "root")
    configs = ROOT / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    jobs, losses, done = [], {}, 0
    for design, (k, width), (j, lr), seed in product(designs, enumerate(widths), enumerate(grid), range(1, seeds + 1)):
        c = config(design, width, lr, seed, k, j, data)
        path = configs / f"{c['name']}.json"
        path.write_text(json.dumps(c))
        final = Path(os.environ["RELEASE_ROOT"]) / "runs" / c["name"] / "final.json"
        key = (design, width, lr, seed)
        if final.exists():
            losses[key] = json.loads(final.read_text())["val_loss"]
        else:
            jobs.append((key, str(path)))
    with mp.get_context("spawn").Pool(workers) as pool:
        for key, loss, seconds in pool.imap_unordered(run_one, jobs):
            losses[key] = loss
            done += 1
            print(f"{key} val {loss} ({seconds:.1f}s, {done}/{len(jobs)})", flush=True)
    record = {"widths": list(widths), "grid": list(grid), "seeds": seeds, "designs": {}}
    for design in designs:
        record["designs"][design] = {
            "losses": {str(w): {str(lr): [losses[design, w, lr, s] for s in range(1, seeds + 1)] for lr in grid}
                       for w in widths}}
        record["designs"][design].update(estimates(record, design))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(record, indent=1))
    return record


def vertex(grid, ys):
    """(vertex, offset, False), or (None, None, True) where the curve's minimum is on the grid edge."""
    try:
        return (*analyze.parabola_fit(grid, ys), False)
    except ValueError:
        return None, None, True


def bounds(axis, fits):
    """`drift_bounds` of (vertex, offset) fits."""
    return verdicts.drift_bounds(axis, [v for v, _ in fits], [d for _, d in fits])


def estimates(record, design):
    """Per-seed vertices (+ edge flags) and slopes, the seed-mean-curve vertex per width and its drift bounds."""
    grid, widths = record["grid"], record["widths"]
    axis = [math.log2(w) for w in widths]
    cube = np.array([[record["designs"][design]["losses"][str(w)][str(lr)] for lr in grid] for w in widths], dtype=float)
    cube = np.where(np.isnan(cube), np.inf, cube)    # width, lr, seed; a diverged run is the worst loss
    vertices = [[vertex(grid, cube[i, :, s]) for s in range(cube.shape[2])] for i in range(len(widths))]
    slopes = []
    for s in range(cube.shape[2]):
        fits = [vertices[i][s] for i in range(len(widths))]
        slopes.append(None if any(edge for *_, edge in fits) else
                      verdicts.weighted_line(axis, [v for v, _, _ in fits], [d for _, d, _ in fits]).slope)
    mean_fits = [vertex(grid, cube[i].mean(axis=1)) for i in range(len(widths))]
    return {
        "vertices": [[{"vertex": v, "offset": d, "edge": e} for v, d, e in row] for row in vertices],
        "slopes": slopes,
        "mean_curve_vertex": [{"vertex": v, "offset": d, "edge": e} for v, d, e in mean_fits],
        "drift_bounds": None if any(e for *_, e in mean_fits) else bounds(axis, [(v, d) for v, d, _ in mean_fits]),
    }


def analyse(record):
    """Print per design the per-width vertex variance, cross-width vertex correlation, slope variance and reductions."""
    widths, slope_var = record["widths"], {}
    for design, data in record["designs"].items():
        both = [[x["vertex"] for x in row] for row in data["vertices"]]
        complete = [s for s in range(record["seeds"]) if all(row[s] is not None for row in both)]
        if len(complete) < 2:
            print(f"[{design}] fewer than 2 seeds with all vertices interior; nothing to compare")
            continue
        v = np.array([[row[s] for s in complete] for row in both])
        edges = [sum(x["edge"] for x in row) for row in data["vertices"]]
        slopes = [x for x in data["slopes"] if x is not None]
        slope_var[design] = np.var(slopes, ddof=1) if len(slopes) > 1 else math.nan
        print(f"[{design}] seeds with all vertices interior: {len(complete)}/{record['seeds']}; edge seeds per width {edges}")
        print("  vertex variance per width", dict(zip(widths, np.round(np.var(v, axis=1, ddof=1), 5))))
        print("  vertex correlation across widths\n", np.round(np.corrcoef(v), 3))
        print(f"  slope variance {slope_var[design]:.3e} over {len(slopes)} seeds; mean-curve drift bounds {data['drift_bounds']}")
    for numerator, denominator in (("independent", "coupled"), ("registered", "coupled")):
        if numerator in slope_var and denominator in slope_var:
            print(f"slope variance {numerator}/{denominator} = {slope_var[numerator] / slope_var[denominator]:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--out", default=str(ROOT / "llama.json"))
    p.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grid", type=float, nargs="+", default=list(GRID))
    p.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    args = p.parse_args()
    analyse(measure(args.designs, args.seeds, args.grid, args.widths, args.workers, args.out))


if __name__ == "__main__":
    main()
