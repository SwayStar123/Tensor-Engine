"""Fixed-horizon tuned-peak-lr sweep for the duration exponent gamma (todo P1.7), on CPU, over schedules and horizons.

``--sweep``: per (preset, width, schedule, T) a half-octave grid of log2 peak lrs, per seed; the grid is placed at
``center - slope * log2(T / 1000)`` and extended until the best point has two points on each side. One json line per run
(resumable, appended by the parent). ``--report``: per-seed parabola optima, local and full slopes with t / bootstrap
CIs against seed-null bands, the trend of the slope, power law against the cap model, and the p23 predictions.

    python -m experiments.duration_gamma --steps 1000,2000,4000 --schedules cosine,linear,constant
    python -m experiments.duration_gamma --report --summary-out results/duration_gamma_summary.json
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import multiprocessing
import os
import time
from collections import defaultdict

import numpy as np
import torch

from experiments.duration_stats import (gamma_constant, gamma_linear, model_comparison, q_of_gamma, schedule,
                                        slope_report)
from experiments.reporting import quadratic_optimum
from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

KEY = ("preset", "width", "depth", "seq", "batch", "schedule", "steps", "seed", "log2_peak")
HALF = 0.5


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@functools.lru_cache(maxsize=None)
def _derived(preset):
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream, modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    return geometry, graph, d, parameterize(d, geometry.optimizer, geometry.gauge)


@functools.lru_cache(maxsize=None)
def _data(seq, eval_batches, eval_windows):
    """Train bytes and fixed val / test windows (seeded as gpt_long, the same split as geometry_presets.data)."""
    from experiments.tinystories import splits, windows
    split = splits(((False, 0.9), (True, 1.0)))
    rng = {name: np.random.default_rng(seed) for name, seed in (("val", 456), ("test", 123))}
    ev = {name: [windows(split[True], eval_windows, seq, rng[name], device="cpu") for _ in range(eval_batches)] for name in rng}
    return split[False], ev


def train(key, eval_batches, eval_windows):
    """One run through GraphModel + param_groups + EngineOptimizer; val / test are inf if the loss diverged."""
    from experiments.geometry_presets import BASE, BASE_DEPTH
    from experiments.tinystories import windows
    geometry, graph, d, rules = _derived(key["preset"])
    train_bytes, ev = _data(key["seq"], eval_batches, eval_windows)
    torch.manual_seed(key["seed"])
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": key["width"], "depth": key["depth"]}, BASE_DEPTH))
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))
    ratio = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    T = key["steps"]
    peak, warm = 2 ** key["log2_peak"], max(1, T // 20)
    rng = np.random.default_rng(key["seed"])
    tail = []
    for t in range(T):
        eta = peak * min(1.0, (t + 1) / warm) * float(schedule(key["schedule"], max(0, t - warm) / (T - warm)))
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = eta * r
        s = windows(train_bytes, key["batch"], key["seq"], rng, device="cpu")
        loss = loss_fn(model(s[:, :-1])[0], s[:, 1:])
        if not torch.isfinite(loss):
            return {"val": float("inf"), "test": float("inf"), "train": float("inf")}
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t >= T - warm:
            tail.append(loss.item())
    with torch.no_grad():
        scores = {w: float(np.mean([loss_fn(model(s[:, :-1])[0], s[:, 1:]).item() for s in ev[w]])) for w in ("val", "test")}
    return {**scores, "train": float(np.mean(tail))}


def _work(job):
    key, ev = job
    start = time.time()
    return {**key, **train(key, *ev), "seconds": round(time.time() - start, 1)}


def initial_grid(T, center, slope, points):
    c = round((center - slope * np.log2(T / 1000)) / HALF) * HALF
    return {c + HALF * k for k in range(-(points // 2), points - points // 2)}


def extension(means, need=2):
    """Grid points to add below / above so the best seed-mean val has ``need`` points on each side (inf counts as worst)."""
    pts = sorted(means)
    i = int(np.argmin([means[p] for p in pts]))
    return ([pts[0] - HALF * k for k in range(1, need - i + 1)] + [pts[-1] + HALF * k for k in range(1, need - (len(pts) - 1 - i) + 1)])


def sweep(args):
    torch.set_num_threads(1)
    ev = (args.eval_batches, args.eval_windows)
    csv = lambda s, f: [f(x) for x in s.split(",")]
    rows = load(args.sweep_out)
    results = {tuple(r[k] for k in KEY): r for r in rows}
    cells = {(p, w, args.depth, args.seq, args.batch, sch, T): initial_grid(T, args.center, args.slope, args.points)
             for p, w, sch, T in itertools.product(csv(args.presets, str), csv(args.widths, float), csv(args.schedules, str), csv(args.steps, int))}
    for cell in cells:
        cells[cell] |= {r["log2_peak"] for r in rows if tuple(r[k] for k in KEY[:7]) == cell}
    limit = {cell: (min(g) - args.max_extend * HALF, max(g) + args.max_extend * HALF) for cell, g in cells.items()}
    seeds = csv(args.seeds, int)
    pool = multiprocessing.get_context("spawn").Pool(args.workers, torch.set_num_threads, (1,)) if args.workers > 1 else None
    while True:
        jobs = [({**dict(zip(KEY[:7], cell)), "seed": s, "log2_peak": k}, ev) for cell, grid in cells.items() for k in sorted(grid) for s in seeds
                if tuple({**dict(zip(KEY[:7], cell)), "seed": s, "log2_peak": k}[f] for f in KEY) not in results]
        jobs.sort(key=lambda j: -j[0]["steps"] * j[0]["width"])     # longest first
        for rec in (pool.imap_unordered(_work, jobs) if pool else map(_work, jobs)):
            results[tuple(rec[k] for k in KEY)] = rec
            with open(args.sweep_out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        added = 0
        for cell, grid in cells.items():
            means = {k: np.mean([results[(*cell, s, k)]["val"] for s in seeds]) for k in grid}
            new = [k for k in extension(means) if limit[cell][0] <= k <= limit[cell][1]]
            grid.update(new)
            added += len(new)
        if not added:
            break
    if pool:
        pool.close()


def seed_optima(rows):
    """{(preset, width, schedule): {T: seed optima}}, the seed-mean grid and flag counts; only unflagged parabola fits count."""
    runs = defaultdict(lambda: defaultdict(dict))        # cell -> seed -> {peak: val}
    for r in rows:
        runs[(r["preset"], r["width"], r["schedule"], r["steps"])][r["seed"]][r["log2_peak"]] = r["val"]
    out = defaultdict(dict)
    info = {}
    for (p, w, sch, T), per_seed in runs.items():
        fits, flags = [], []
        for s, grid in per_seed.items():
            opt = quadratic_optimum(list(grid), list(grid.values())) if np.isfinite(list(grid.values())).any() else None
            if opt is not None and opt.fit is not None and not opt.flag:
                fits.append(opt.fit)
            else:
                flags.append(f"seed {s}: {opt.flag if opt else 'diverged'}")
        peaks = sorted({k for g in per_seed.values() for k in g})
        mean = {k: float(np.mean([g[k] for g in per_seed.values() if k in g])) for k in peaks}
        info[(p, w, sch, T)] = {"grid": mean, "dropped": flags}
        if len(fits) >= 2:
            out[(p, w, sch)][T] = fits
    return out, info


def report(args):
    optima, info = seed_optima(load(args.sweep_out))
    summary, gammas = {}, {}
    for (p, w, sch), per_T in sorted(optima.items()):
        Ts = sorted(per_T)
        print(f"\n{p} width {w:g} {sch}:")
        for T in Ts:
            i = info[(p, w, sch, T)]
            print(f"  T {T:6d}: log2 eta* {np.mean(per_T[T]):+.2f} +- {np.std(per_T[T], ddof=1) / np.sqrt(len(per_T[T])):.2f} ({len(per_T[T])} seeds)"
                  + (f"  dropped {i['dropped']}" if i["dropped"] else "") + f"  grid {min(i['grid']):g}..{max(i['grid']):g}")
        if len(Ts) < 2:
            continue
        slopes = slope_report(per_T, args.draws)
        entry = {"optima": {T: per_T[T] for T in Ts}, "dropped": {T: info[(p, w, sch, T)]["dropped"] for T in Ts}, "slopes": slopes}
        for s in slopes:
            print(f"  gamma {s['label']:>11s}: {s['value']:+.3f} t[{s['ci_t'][0]:+.3f},{s['ci_t'][1]:+.3f}] boot[{s['ci_boot'][0]:+.3f},{s['ci_boot'][1]:+.3f}]"
                  f" null resample[{s['null_resample'][0]:+.3f},{s['null_resample'][1]:+.3f}] param +-{s['null_param'][1]:.3f}"
                  f"  {'OUTSIDE null (wider band)' if s['outside_null'] else 'inside null'}")
        if len(Ts) >= 3:
            print("  cap hypothesis: local gamma rises to 1/2 after the break (trend > 0); spectrum: constant (trend 0)")
            entry["models"] = m = model_comparison(per_T, args.draws // 4)
            print(f"  power law gamma {m['gamma_power']:.3f} SS {m['ss_power']:.2f} | cap SS {m['ss_cap']:.2f} break T {m['break_T']:.0f} | dSS {m['delta_ss']:+.2f}"
                  f" p(power) {m['p_delta_ss_under_power']:.2f}, detector power {m['power_of_delta_ss']:.2f}; trend {m['trend']:+.3f} p(power) {m['p_trend_under_power']:.2f},"
                  f" power {m['power_of_trend']:.2f}; model preferred right: cap {m['cap_preferred_under_cap']:.2f}, power {m['power_preferred_under_power']:.2f}")
        gammas[(p, w, sch)] = next(s for s in slopes if s["label"] == "full")
        summary[f"{p}|{w:g}|{sch}"] = entry
    for (p, w) in sorted({(p, w) for p, w, _ in gammas}):
        if (p, w, "cosine") not in gammas:
            continue
        g = gammas[(p, w, "cosine")]
        lo, v, hi = (q_of_gamma(x) if x < 1 else float("nan") for x in (g["ci_t"][0], g["value"], g["ci_t"][1]))
        pred = {"q": [lo, v, hi], "linear": [gamma_linear(x) for x in (lo, v, hi)], "constant": [gamma_constant(x) for x in (lo, v, hi)]}
        print(f"\n{p} width {w:g} spectrum endpoint from cosine gamma {g['value']:.3f}: q {v:.3f} [{lo:.3f},{hi:.3f}]")
        for sch in ("linear", "constant"):
            m = gammas.get((p, w, sch))
            print(f"  gamma_{sch}: predicted {pred[sch][1]:.3f} [{pred[sch][0]:.3f},{pred[sch][2]:.3f}]  measured "
                  + (f"{m['value']:.3f} [{m['ci_t'][0]:.3f},{m['ci_t'][1]:.3f}]" if m else "n/a") + "")
        summary[f"{p}|{w:g}|prediction"] = pred
    if args.summary_out:
        with open(args.summary_out, "w") as f:
            json.dump(summary, f, indent=1)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--presets", default="mup")
    ap.add_argument("--widths", default="0.5,1")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", default="1000,2000,4000")
    ap.add_argument("--schedules", default="cosine,linear,constant")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--center", type=float, default=-7.0, help="log2 peak at T = 1000")
    ap.add_argument("--slope", type=float, default=0.36, help="grid centre moves by -slope per octave of T")
    ap.add_argument("--points", type=int, default=7)
    ap.add_argument("--max-extend", type=int, default=8, help="most points added on a side")
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--sweep-out", default="results/duration_gamma_sweep.jsonl")
    ap.add_argument("--summary-out", default=None)
    return ap


def main():
    args = parser().parse_args()
    if args.report:
        report(args)
    else:
        sweep(args)


if __name__ == "__main__":
    main()
