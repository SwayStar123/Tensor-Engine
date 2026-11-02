"""The anytime confinement detector's null on the shipped path (validation; findings 2026-10-02).

Pure-noise gradients through `EngineOptimizer(lr_free=True, anytime=True)` (HyperP, the experiments'
model with no forward pass needed): the statistic must average 1, its spread must match the derived
null sd, and the detector must fire at its nominal rate (Phi(-3) = 0.135% per check). A firing is
logged and the detector re-armed (t0 reset before the next step), so one run yields every check.
Also logs, per sphere matrix, moved / exact null and moved / the old arccos(exp(-Theta^2 / 2)) reference.

    python -m experiments.confinement_null --width 1 --steps 3000 --seeds 0,1,2
    python -m experiments.confinement_null --pool results/confinement_null_derived   # summarise stored runs
    python -m experiments.confinement_null --matrices adam,lion,muon,sgd --shape 48,48 --steps 400 --seeds 0,1,2,3

The window and the check cadence default to the derived schedule (`walk.confinement_schedule`: the first window
starts after one filter memory); ``summarise`` also reports the statistics of the first checks alone (run many
short seeds for those).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.models import deep_transformer

BASE = {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 172}   # experiments.geometry_presets
BASE_DEPTH = {"stream": 2}


def build(width: float, depth: float, seed: int, preset: str = "hyperp", **kwargs
          ) -> tuple[GraphModel, EngineOptimizer]:
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream, modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH))
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))
    return model, EngineOptimizer(groups, lr_free=True, anytime=True, **kwargs)


def build_matrices(kinds: list[str], shape: tuple[int, int], seed: int, **kwargs) -> EngineOptimizer:
    """Sphere matrices running the named transforms (no model: pure-noise gradients need no forward pass)."""
    from tensor_engine.calculus import transform_named
    gen = torch.Generator().manual_seed(seed)
    groups = []
    for i, kind in enumerate(kinds):
        p = torch.nn.Parameter(torch.randn(*shape, generator=gen) / math.sqrt(shape[1]))
        groups.append({"betas": (0.9, 0.99), "params": [p], "lr": 1.0, "transform": transform_named(kind),
                       "sphere": True,
                       "name": f"{kind}__{i}"})
    return EngineOptimizer(groups, lr_free=True, anytime=True, **kwargs)


def run(width: float, depth: float, seed: int, steps: int, kinds: list[str] | None = None,
        shape: tuple[int, int] = (48, 48), **kwargs) -> dict:
    if kinds:
        opt = build_matrices(kinds, shape, seed, **kwargs)
    else:
        model, opt = build(width, depth, seed, **kwargs)
    names = [g.get("name", str(i)) for i, g in enumerate(opt.param_groups) if g["sphere"] for _ in g["params"]]
    per_matrix = []                                   # (t, name, moved / exact null, moved / old reference)
    original = opt.confinement_statistic

    def logged(moved):
        null = opt.confinement_null()
        eta_rms = math.sqrt(sum(e * e for e in opt.etas[-opt.window:]) / opt.window)
        for name, m, (mean, _), ratio, w in zip(names, moved, null, opt.sphere_ratio, opt.walk_window):
            old = math.acos(math.exp(-(eta_rms * ratio * w) ** 2 / 2)) ** 2
            per_matrix.append((opt.t, name, m / mean, m / old))
        return original(moved)

    opt.confinement_statistic = logged
    gen = torch.Generator().manual_seed(1000 + seed)
    firings = []
    for _ in range(steps):
        for p in opt.params:
            p.grad = torch.randn(p.shape, generator=gen)
        opt.step()
        if opt.t0 is not None:                        # a firing on pure noise is false: log it, re-arm
            firings.append(opt.t0)
            opt.t0, opt.eta0 = None, None
    dim = sum(p.numel() for p, _ in opt.anchors)
    return {"width": width, "depth": depth, "seed": seed, "steps": steps, "D": dim, "first_start": opt.first_start,
            "floor": opt.confinement_floor(), "checks": opt.checks, "firings": firings, "per_matrix": per_matrix}


def summarise(results: list[dict]) -> None:
    stats = np.array([s for r in results for _, s, _ in r["checks"]])
    sds = np.array([sd for r in results for _, _, sd in r["checks"]])
    fired = sum(len(r["firings"]) for r in results)
    print(f"checks {len(stats)}: statistic mean {stats.mean():.5f} +- {stats.std() / math.sqrt(len(stats)):.5f}, "
          f"sd {stats.std():.5f} (derived {np.sqrt(np.mean(sds ** 2)):.5f}; iid sqrt(2/D) "
          f"{math.sqrt(2 / results[0]['D']):.5f}), z = (s - 1) / sd: min {((stats - 1) / sds).min():.2f}")
    print(f"firings {fired} / {len(stats)} = {fired / len(stats):.4%} per check (nominal 0.135%); the first window starts at "
          f"step {results[0].get('first_start', 'one memory')}, the null's accuracy floor is {results[0].get('floor', 0):.5f} "
          f"(the threshold is 3 sqrt(sd^2 + floor^2))")
    first = np.array([[s, sd] for r in results for t, s, sd in r["checks"][:1]])
    print(f"first check (t = {results[0]['checks'][0][0]}): {len(first)} runs, mean {first[:, 0].mean():.5f} "
          f"+- {first[:, 0].std() / math.sqrt(len(first)):.5f}, sd {first[:, 0].std():.5f} "
          f"(derived {first[:, 1].mean():.5f})")
    for r in results[:12]:
        s = np.array([x for _, x, _ in r["checks"]])
        print(f"  seed {r['seed']}: mean {s.mean():.5f} sd {s.std():.5f}, firings at {r['firings']}")
    by_name = defaultdict(lambda: ([], []))
    for r in results:
        for _, name, exact, old in r["per_matrix"]:
            by_name[name.rsplit("__", 1)[0]][0].append(exact)
            by_name[name.rsplit("__", 1)[0]][1].append(old)
    print("per matrix kind: moved / exact null, moved / old reference")
    for name, (exact, old) in by_name.items():
        print(f"  {name:12s} {np.mean(exact):.5f} +- {np.std(exact) / math.sqrt(len(exact)):.5f}   {np.mean(old):.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--window", type=int, default=None, help="default: derived")
    ap.add_argument("--check-every", type=int, default=None, help="default: derived")
    ap.add_argument("--matrices", default=None, help="comma-separated transforms (adam,lion,muon,sgd): sphere matrices "
                    "instead of the HyperP transformer, e.g. to check Lion's sign steps on the shipped path")
    ap.add_argument("--shape", default="48,48")
    ap.add_argument("--out", default="results/confinement_null")
    ap.add_argument("--pool", default=None, help="summarise the runs stored in this directory and exit")
    args = ap.parse_args()
    if args.pool:
        summarise([json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.pool, "*.json")))])
        return
    torch.set_num_threads(1)                  # small matrices: faster single-threaded (run seeds in parallel)
    os.makedirs(args.out, exist_ok=True)
    results = []
    for seed in (int(s) for s in args.seeds.split(",")):
        start = time.time()
        kinds = args.matrices.split(",") if args.matrices else None
        shape = tuple(int(x) for x in args.shape.split(","))
        r = run(args.width, args.depth, seed, args.steps, kinds, shape, window=args.window, check_every=args.check_every)
        print(f"seed {seed}: {time.time() - start:.0f}s", flush=True)
        results.append(r)
        tag = f"{'m' + args.shape.replace(',', 'x') if kinds else 'w' + format(args.width, 'g')}_d{args.depth:g}_s{seed}_T{args.steps}"
        with open(os.path.join(args.out, tag + ".json"), "w") as fh:
            json.dump(r, fh)
    summarise(results)


if __name__ == "__main__":
    main()
