"""The anytime schedule's level and decay exponent on the transformer: cloud task T6's predictions P1-P4.

`EngineOptimizer(lr_free=True, anytime=True)` switches from DoG to eta = eta0 (t / t0)^-alpha at the first
confinement (step t0, DoG's angle eta0). T6 (findings 2026-10-03) attributes the long-horizon gap to per-length
tuned cosine to the level eta0, not to alpha, the averaging or the switch transient. This runs the shipped optimizer
with two overrides, both applied after the switch only:

* the decay exponent: ``duration_rules.lr = tokens^-alpha``;
* the level: eta0 is multiplied by ``level`` at the step the detector fires (the DoG phase is untouched).

Each arm (seed, alpha, level) is one run evaluated at every checkpoint: validation and test loss of the last
iterate and of the polynomial averages r in POWERS. One json line per arm in ``--out`` (resumable: finished arms
are skipped). ``--baselines`` instead fills the tuned-cosine cache of `experiments.anytime_eval` (peak tuned on
validation per length; floors 0.1 and 0 up to ``--long`` steps, cosine-to-0 only beyond).

    python -m experiments.anytime_level --seeds 0,1,2 --checkpoints 1000,2000,4000,8000,16000
    python -m experiments.anytime_level --baselines --seeds 0,1,2 --checkpoints 1000,2000,4000,8000,16000

Analysis: `experiments.anytime_level_report`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from experiments.anytime_eval import evaluate, scale_level, set_alpha, setup, tuned_cosine
from tensor_engine.torch_model import loss_fn
from tensor_engine.torch_optim import EngineOptimizer

POWERS = (2.0, 4.0, 8.0, 16.0, 32.0)
ARMS = ",".join(f"{alpha}:{level}" for alpha, level in ((1 / 3, 0.5), (1 / 3, 0.7), (1 / 3, 1), (1 / 3, 1.4), (0.5, 0.5), (0.5, 0.7), (0.5, 1), (0.5, 1.4), (2 / 3, 1)))


def run_arm(width, depth, seed, alpha, level, checkpoints, split):
    from experiments.geometry_presets import batch
    model, groups = setup(width, depth, seed)
    opt = EngineOptimizer(groups, lr_free=True, anytime=True, average_power=POWERS)
    set_alpha(opt, alpha)
    rng = np.random.default_rng(seed)
    eta_dog, rows = None, {}
    for t in range(max(checkpoints)):
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
        eta_dog = scale_level(opt, level) or eta_dog
        if t + 1 in checkpoints:
            row = {"angle": opt.angle, "last": {w: evaluate(model, split, w) for w in ("val", "test")}}
            for r in POWERS:
                with opt.use_average(r):
                    row[f"r{r:g}"] = {w: evaluate(model, split, w) for w in ("val", "test")}
            rows[str(t + 1)] = row
    return {"t0": opt.t0, "eta0_dog": eta_dog, "checkpoints": rows}



def check_default_path():
    """A few CPU steps: alpha=1/2, level=1 must be the shipped path bit-for-bit."""
    initial = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    parameters = [torch.nn.Parameter(initial.clone()) for _ in range(2)]
    group = {"lr": 1.0, "sphere": True, "per": "matrix", "side": "out", "direction": "adam"}
    shipped = EngineOptimizer([{**group, "params": [parameters[0]]}], lr_free=True, anytime=True)
    experiment = EngineOptimizer([{**group, "params": [parameters[1]]}], lr_free=True, anytime=True)
    set_alpha(experiment, 0.5)
    for step in range(3):
        gradient = torch.tensor([[0.2 + step, -0.3], [0.4, 0.1 - step]])
        for parameter in parameters:
            parameter.grad = gradient.clone()
        shipped.step()
        experiment.step()
        scale_level(experiment, 1.0)
        assert torch.equal(*parameters), f"default override diverged at step {step + 1}"
    print("check passed: alpha 1/2, level 1 is bit-for-bit identical for 3 CPU steps")

def done(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(d["seed"], d["alpha"], d["level"], d["steps"]) for d in map(json.loads, f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default=ARMS, help="alpha:level pairs")
    ap.add_argument("--checkpoints", default="1000,2000,4000,8000,16000")
    ap.add_argument("--out", default="results/anytime_level.jsonl")
    ap.add_argument("--cache", default="results/anytime_eval_cache.json", help="tuned cosine baseline cache")
    ap.add_argument("--baselines", action="store_true", help="tune the cosine baselines instead (cached)")
    ap.add_argument("--long", type=int, default=8000, help="above this length only cosine-to-0 is tuned")
    ap.add_argument("--check", action="store_true", help="check the default overrides against the shipped CPU path")
    args = ap.parse_args()
    if args.check:
        check_default_path()
        return
    from experiments.geometry_presets import data
    split = data()
    checkpoints = [int(x) for x in args.checkpoints.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.baselines:
        for seed in seeds:
            for T in checkpoints:
                for floor in ((0.1, 0.0) if T <= args.long else (0.0,)):
                    start = time.time()
                    peak, val, test = tuned_cosine(args.width, args.depth, seed, T, floor, split, cache=args.cache)
                    print(f"seed {seed} T {T} floor {floor}: peak 2^{peak:g} val {val:.4f} test {test:.4f} "
                          f"({time.time() - start:.0f}s)", flush=True)
        return
    finished = done(args.out)
    for seed in seeds:
        for arm in args.arms.split(","):
            alpha, level = (float(x) for x in arm.split(":"))
            if (seed, alpha, level, max(checkpoints)) in finished:
                continue
            start = time.time()
            out = run_arm(args.width, args.depth, seed, alpha, level, checkpoints, split)
            line = {"seed": seed, "alpha": alpha, "level": level, "steps": max(checkpoints), "width": args.width,
                    "depth": args.depth, **out}
            with open(args.out, "a") as f:
                f.write(json.dumps(line) + "\n")
            last = out["checkpoints"][str(max(checkpoints))]
            eta = "pending" if out["eta0_dog"] is None else f"2^{math.log2(out['eta0_dog']):.2f}"
            print(f"seed {seed} alpha {alpha:g} level {level:g}: t0 {out['t0']} eta0 {eta}; "
                  f"T {max(checkpoints)} test r8 {last['r8']['test']:.4f} last {last['last']['test']:.4f} "
                  f"({time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
