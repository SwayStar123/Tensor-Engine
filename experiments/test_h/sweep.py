"""Per-class loss-optimal lr multipliers of one optimizer at each horizon, by coordinate descent on 1.5x grids.

    python -m experiments.test_h.sweep --out DIR [--models lm,mlp] [--optimizers adam,lion,muon,sgd] [--workers 15]

One cell = (model, optimizer, horizon T): runs of exactly T steps at constant lr, three seeds per point. A global scan
(all classes at one multiplier, 2x grid; or, from ``--warm-from`` on, the previous horizon's optimum) seeds the descent; each round sweeps every class in turn over 1.5^j,
j = -4..4, around the current point (extended while the minimum sits on an edge) and moves it to the vertex of the
parabola through the grid minimum and its neighbours; rounds stop when no class moves a grid step, or after three.
Every run is cached in ``DIR/runs.jsonl``; cells are written to ``DIR/cells.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from experiments.test_h import common

SEEDS = (0, 1, 2)
STEP = math.log(1.5)
LOCK = threading.Lock()


def _run(task):
    model, optimizer, mult, seed, steps = task
    return common.run(model, optimizer, dict(zip(common.CLASSES, mult)), seed, steps)


class Runner:
    """Cached, pooled runs: ``losses(model, optimizer, points, seeds, steps)`` -> per point the list of seed losses."""

    def __init__(self, out: Path, workers: int):
        self.path, self.cache = out / "runs.jsonl", {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                rec = json.loads(line)
                self.cache[tuple(rec["key"])] = rec["loss"]
        self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"))

    @staticmethod
    def key(model, optimizer, mult, seed, steps):
        return (model, optimizer, *(round(math.log(m), 6) for m in mult), seed, steps)

    def losses(self, model, optimizer, points, seeds, steps):
        tasks = [(model, optimizer, tuple(p[c] for c in common.CLASSES), s, steps) for p in points for s in seeds]
        futures = {}
        for task in tasks:
            k = self.key(*task)
            if k not in self.cache and k not in futures:
                futures[k] = self.pool.submit(_run, task)
        for k, f in futures.items():
            loss = f.result()
            with LOCK:
                self.cache[k] = loss
                with self.path.open("a") as fh:
                    fh.write(json.dumps({"key": list(k), "loss": loss if math.isfinite(loss) else "inf"}) + "\n")
        got = [float(self.cache[self.key(*task)]) for task in tasks]
        return [got[i * len(seeds):(i + 1) * len(seeds)] for i in range(len(points))]


def mean(xs):
    return sum(xs) / len(xs) if all(math.isfinite(x) for x in xs) else math.inf


def vertex(js, ys):
    """Grid offset of the minimum: the parabola's vertex through the grid minimum and its neighbours, clipped to them."""
    i = min(range(len(ys)), key=ys.__getitem__)
    if 0 < i < len(ys) - 1 and all(math.isfinite(y) for y in ys[i - 1:i + 2]):
        a, b, c = ys[i - 1], ys[i], ys[i + 1]
        curve = a - 2 * b + c
        if curve > 0:
            return js[i] + max(-1.0, min(1.0, 0.5 * (a - c) / curve))
    return float(js[i])


def scan(runner, model, optimizer, steps, centre, cls, js, factor):
    """Mean loss at ``centre`` with class ``cls`` (None: every class) scaled by factor^j, the grid extended (four points
    at a time, up to four times) while its minimum sits on an edge."""
    js, ys, per_seed = list(js), [], []

    def points(batch):
        return [{c: m * (factor ** j if cls in (None, c) else 1.0) for c, m in centre.items()} for j in batch]
    got = runner.losses(model, optimizer, points(js), SEEDS, steps)
    per_seed, ys = list(got), [mean(g) for g in got]
    for _ in range(4):
        i = min(range(len(ys)), key=ys.__getitem__)
        if not math.isfinite(ys[i]) or 0 < i < len(ys) - 1:
            break
        extra = [js[0] - k for k in (4, 3, 2, 1)] if i == 0 else [js[-1] + k for k in (1, 2, 3, 4)]
        got = runner.losses(model, optimizer, points(extra), SEEDS, steps)
        if i == 0:
            js, per_seed = extra + js, list(got) + per_seed
        else:
            js, per_seed = js + extra, per_seed + list(got)
        ys = [mean(g) for g in per_seed]
    return js, ys, per_seed


def cell(runner, model, optimizer, steps, start=None, max_rounds=3):
    """``start``: the multipliers the descent starts from (a previous horizon's optimum) in place of the global scan."""
    record = {"rounds": [], "start": start}
    if start is None:
        js, ys, _ = scan(runner, model, optimizer, steps, {c: 1.0 for c in common.CLASSES}, None, range(-16, 5), 2.0)
        j0 = js[min(range(len(ys)), key=ys.__getitem__)]
        start = {c: 2.0 ** j0 for c in common.CLASSES}
        record["global"] = {"log2": js, "loss": ys}
    current = dict(start)
    for _ in range(max_rounds):
        moved, sweeps = 0.0, {}
        for cls in common.CLASSES:
            js, ys, per_seed = scan(runner, model, optimizer, steps, current, cls, range(-4, 5), 1.5)
            shift = vertex(js, ys)
            sweeps[cls] = {"centre": current[cls], "j": js, "loss": ys, "per_seed": per_seed, "vertex": shift}
            current = dict(current, **{cls: current[cls] * 1.5 ** shift})
            moved = max(moved, abs(shift))
        record["rounds"].append(sweeps)
        if moved < 1.0:
            break
    record["optimum"] = current
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="lm,mlp")
    ap.add_argument("--optimizers", default="adam,lion,muon,sgd")
    ap.add_argument("--horizons", default=",".join(map(str, common.HORIZONS)))
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--warm-from", type=int, default=0, help="horizons from this one on start at the previous optimum")
    ap.add_argument("--warm-rounds", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    horizons = sorted(int(t) for t in args.horizons.split(","))
    chains = [(m, o) for m in args.models.split(",") for o in args.optimizers.split(",")]
    for m, o in chains:
        common.setup(m, o)          # derived once here; the forked workers inherit them
        common.eval_batch(m)
    runner = Runner(out, args.workers)
    path = out / "cells.json"
    done = json.loads(path.read_text()) if path.exists() else {}

    def work(chain):
        """One (model, optimizer): its horizons in order, those from ``--warm-from`` on started at the previous optimum."""
        model, optimizer = chain
        for i, t in enumerate(horizons):
            name = f"{model}/{optimizer}/{t}"
            if name in done:
                continue
            warm = args.warm_from and t >= args.warm_from and i > 0
            start = done[f"{model}/{optimizer}/{horizons[i - 1]}"]["optimum"] if warm else None
            rec = cell(runner, model, optimizer, t, start, args.warm_rounds if warm else 3)
            with LOCK:
                done[name] = rec
                path.write_text(json.dumps(done))
            print(name, {k: round(math.log2(v), 2) for k, v in rec["optimum"].items()}, "rounds", len(rec["rounds"]),
                  flush=True)
    with ThreadPoolExecutor(len(chains)) as threads:
        list(threads.map(work, chains))


if __name__ == "__main__":
    main()
