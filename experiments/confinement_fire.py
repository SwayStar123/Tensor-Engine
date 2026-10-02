"""Does the recalibrated confinement detector still fire, and when? (validation; findings 2026-10-02)

The shipped `EngineOptimizer(lr_free=True, anytime=True)` (HyperP, the experiments' byte-level
TinyStories model, CPU) on
* ``fixed``: one fixed batch (a basin the weights must become confined in), and
* ``stream``: fresh batches every step (the real task, a small CPU version of `experiments.anytime`).
Reports the step the detector fired (t0) and, at each earlier check, the new statistic (1 on pure noise,
fires below 1 - 3 sd) and where the old criterion (sum moved < sum arccos(exp(-Theta^2/2))^2 (1 - 3
sqrt(2/D))) stood, so the firing times of the two can be compared on the same trajectory.

    python -m experiments.confinement_fire --mode fixed --widths 1,2 --batches 4,16 --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

from experiments.confinement_null import BASE, BASE_DEPTH
from experiments.position_correlation import DATA
from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.models import deep_transformer

SEQ = 128


def windows(data: np.ndarray, n: int, rng) -> torch.Tensor:
    starts = rng.integers(0, len(data) - SEQ - 1, n)
    s = torch.tensor(np.stack([data[i:i + SEQ + 1] for i in starts]), dtype=torch.long)
    return s


def run(mode: str, width: float, depth: float, batch: int, seed: int, steps: int, data: np.ndarray,
        window: int = 100, check_every: int = 25) -> dict:
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH))
    opt = EngineOptimizer(param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer), lr_free=True,
                          anytime=True, window=window, check_every=check_every)
    dim = sum(p.numel() for p, _ in opt.anchors)
    old_threshold = 1 - 3 * math.sqrt(2 / dim)
    old_log = []
    original = opt.confinement_statistic

    def logged(moved):
        eta_rms = math.sqrt(sum(e * e for e in opt.etas[-opt.window:]) / opt.window)
        old = sum(math.acos(math.exp(-(eta_rms * r * w) ** 2 / 2)) ** 2
                  for r, w in zip(opt.sphere_ratio, opt.walk_window))
        old_log.append((opt.t, sum(moved) / old))
        return original(moved)

    opt.confinement_statistic = logged
    rng = np.random.default_rng(seed)
    fixed = windows(data, batch, rng)
    losses = []
    for _ in range(steps):
        s = fixed if mode == "fixed" else windows(data, batch, rng)
        loss = loss_fn(model(s[:, :-1])[0], s[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if opt.t0 is not None:
            break
    old_t0 = next((t for t, ratio in old_log if ratio < old_threshold), None)
    return {"mode": mode, "width": width, "depth": depth, "batch": batch, "seed": seed, "t0": opt.t0,
            "eta0": opt.eta0, "old_t0": old_t0, "checks": opt.checks, "old": old_log, "loss": losses[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fixed", choices=("fixed", "stream"))
    ap.add_argument("--widths", default="1")
    ap.add_argument("--depths", default="1")
    ap.add_argument("--batches", default="16")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--check-every", type=int, default=25)
    ap.add_argument("--out", default="results/confinement_fire")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)
    raw = np.frombuffer(open(DATA, "rb").read(), dtype=np.uint8)
    data = raw[:int(len(raw) * 0.9)]
    for w in (float(x) for x in args.widths.split(",")):
        for dep in (float(x) for x in args.depths.split(",")):
            for b in (int(x) for x in args.batches.split(",")):
                for seed in (int(x) for x in args.seeds.split(",")):
                    r = run(args.mode, w, dep, b, seed, args.steps, data, args.window, args.check_every)
                    tag = f"{args.mode}_w{w:g}_d{dep:g}_b{b}_W{args.window}_s{seed}"
                    with open(os.path.join(args.out, tag + ".json"), "w") as fh:
                        json.dump(r, fh)
                    trail = "  ".join(f"{t}:{s:.4f}/{sd:.4f}" for t, s, sd in r["checks"][-4:])
                    olds = "  ".join(f"{t}:{x:.4f}" for t, x in r["old"][-4:])
                    print(f"{tag}: t0 {r['t0']} (eta0 {r['eta0']}), old criterion first at {r['old_t0']}, "
                          f"loss {r['loss']:.3f}\n    new stat/sd {trail}\n    old ratio {olds}", flush=True)


if __name__ == "__main__":
    main()
