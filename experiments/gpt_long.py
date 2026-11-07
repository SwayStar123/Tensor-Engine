"""A larger and longer GPT-style run (todo P2.17b): width transfer of the engine's rules over longer runs, on a pre-norm
transformer and byte-level TinyStories.

``--sweep``: cosine-to-0 (5% warmup) over a log2 peak grid, per (width, depth, seed, T); one json line per run
(resumable). ``--report``: per width and T the best peak on validation, the fitted optimum (quadratic in log2 peak
through the best point and its neighbours), the drift of the optimum per doubling of width and the regret of
transferring the smallest width's peak.

    python -m experiments.gpt_long --sweep --widths 4,16 --depth 4 --steps 4000 --peaks -8,-7.5,-7,-6.5,-6 --seeds 0
    python -m experiments.gpt_long --report --sweep-out ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from experiments.reporting import bootstrap_optimum, drift, mean_spread, quadratic_optimum, regret


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def setup(width, depth, seed):
    from experiments.geometry_presets import BASE, BASE_DEPTH
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    return model, param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))


def evaluate(model, split, which):
    from experiments.geometry_presets import batch
    rng = np.random.default_rng({"val": 456, "test": 123}[which])
    with torch.no_grad():
        return float(np.mean([loss_fn(model(x)[0], y).item() for x, y in (batch(split, rng, True) for _ in range(8))]))


def cosine(width, depth, seed, steps, log2_peak, split):
    from experiments.geometry_presets import batch
    model, groups = setup(width, depth, seed)
    ratio = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    peak, warm = 2 ** log2_peak, max(1, steps // 20)
    rng = np.random.default_rng(seed)
    for t in range(steps):
        decay = 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm)))
        eta = peak * min(1.0, (t + 1) / warm) * decay
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = eta * r
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        if not torch.isfinite(loss):
            return {"val": float("inf"), "test": float("inf")}
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {w: evaluate(model, split, w) for w in ("val", "test")}


def sweep(args):
    from experiments.geometry_presets import data
    split = data()
    done = {(r["width"], r["depth"], r["seed"], r["steps"], r["log2_peak"]) for r in load(args.sweep_out)}
    for T in (int(x) for x in args.steps.split(",")):
        for seed in (int(s) for s in args.seeds.split(",")):
            for w in (float(x) for x in args.widths.split(",")):
                for k in (float(x) for x in args.peaks.split(",")):
                    if (w, args.depth, seed, T, k) in done:
                        continue
                    start = time.time()
                    res = cosine(w, args.depth, seed, T, k, split)
                    rec = {"width": w, "depth": args.depth, "seed": seed, "steps": T, "log2_peak": k,
                           **res, "seconds": round(time.time() - start, 1)}
                    with open(args.sweep_out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)


def report(args):
    rows = load(args.sweep_out)
    cells = defaultdict(lambda: defaultdict(list))            # (width, depth, T) -> peak -> [(seed, val, test)]
    for r in rows:
        cells[(r["width"], r["depth"], r["steps"])][r["log2_peak"]].append((r["seed"], r["val"], r["test"]))
    print("Tuned cosine-to-0 (seed-mean val per log2 peak; best on val, its test mean ± sd):")
    by_T = defaultdict(dict)
    for (w, d, T), grid in sorted(cells.items(), key=lambda kv: (kv[0][2], kv[0][0])):
        means = {k: np.mean([v for _, v, _ in g]) for k, g in grid.items()}
        optimum = quadratic_optimum(means, [means[k] for k in means])
        best, fit, flag = optimum.grid, optimum.fit, optimum.flag
        tests = [t for _, _, t in grid[best]]
        by_T[(d, T)][w] = (means, best, optimum)
        print(f"  d_model {int(64 * w):5d} depth x{d:g} T {T:6d}: " + "  ".join(f"{k:g}: {v:.4f}" for k, v in sorted(means.items()))
              + f"  | best 2^{best:g} test {mean_spread(tests)}"
              + (f" fit 2^{fit:.2f}" if fit is not None else "") + (f" {flag}" if flag else "") + f" ({len(tests)} seeds)")
    print("\nWidth transfer (fitted optima; drift in octaves per doubling of width; regret of the smallest width's peak):")
    for (d, T), per in sorted(by_T.items()):
        ws = sorted(per)
        width_drift = drift(ws, [per[w][2] for w in ws])
        seed_grids = {w: {seed: {k: val for k, runs in cells[(w, d, T)].items() for s, val, _ in runs if s == seed}
                          for seed in {s for runs in cells[(w, d, T)].values() for s, _, _ in runs}} for w in ws}
        fit_ci, drift_ci = bootstrap_optimum(seed_grids)
        uncertainty = "" if drift_ci is None else f" [68% {drift_ci[0]:+.2f}, {drift_ci[1]:+.2f}]"
        k0 = per[ws[0]][1]
        regrets = [f"{int(64 * w)}: {regret({k: runs for k, runs in cells[(w, d, T)].items()}, k0, lambda row: row[1]):+.4f}" if k0 in cells[(w, d, T)] else f"{int(64 * w)}: +nan" for w in ws]
        fits_text = ", ".join(f"{int(64 * w)} [{fit_ci[w][0]:+.2f}, {fit_ci[w][1]:+.2f}]" for w in ws if fit_ci[w])
        print(f"  depth x{d:g} T {T}: fitted optimum 68% {fits_text or 'n/a'}; drift {width_drift if width_drift is not None else float("nan"):+.2f}{uncertainty}  regret " + ", ".join(regrets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--widths", default="4,16")
    ap.add_argument("--depth", type=float, default=4.0)
    ap.add_argument("--steps", default="4000")
    ap.add_argument("--peaks", default="-8,-7.5,-7,-6.5,-6")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--sweep-out", default="results/gpt_long_sweep.jsonl")
    args = ap.parse_args()
    if args.sweep:
        sweep(args)
    if args.report:
        report(args)


if __name__ == "__main__":
    main()
