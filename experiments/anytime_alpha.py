"""Diagnostic: the anytime decay exponent and averaging power (the long-horizon gap; findings 2026-10-02).

`EngineOptimizer(lr_free=True, anytime=True)` decays the angle as (t/t0)^-1/2 after confinement, the
engine's duration rule read anytime (an adiabatic assumption, per the audit). This runs the same
optimizer with the decay exponent overridden to -alpha and several averaging powers r, and prints the
validation and test loss of every (alpha, r) at each checkpoint, so the theory's prediction for alpha and
r can be checked. Diagnostic only: nothing here is selected for the engine.

    python -m experiments.anytime_alpha --width 2 --alphas 0.5,0.667,0.75,1
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from experiments.anytime_eval import evaluate, setup
from experiments.geometry_presets import BASE, batch, data
from tensor_engine import Mono
from tensor_engine.torch_model import loss_fn
from tensor_engine.torch_optim import EngineOptimizer

POWERS = (4.0, 8.0, 16.0, 32.0)


def run(width, depth, seed, alpha, checkpoints, split):
    model, groups = setup(width, depth, seed)
    opt = EngineOptimizer(groups, lr_free=True, anytime=True, average_power=POWERS)
    opt.duration_rules = replace(opt.duration_rules, lr=Mono.of(tokens=-alpha))
    rng = np.random.default_rng(seed)
    rows = {}
    for t in range(max(checkpoints)):
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
        if t + 1 in checkpoints:
            row = {("last", w): evaluate(model, split, w) for w in ("val", "test")}
            for r in POWERS:
                with opt.use_average(r):
                    row.update({(r, w): evaluate(model, split, w) for w in ("val", "test")})
            rows[t + 1] = row
    return rows, opt.t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alphas", default="0.5,0.667,0.75,1")
    ap.add_argument("--checkpoints", default="1000,2000,4000,8000")
    args = ap.parse_args()
    split = data()
    checkpoints = [int(x) for x in args.checkpoints.split(",")]
    print(f"d_model {int(BASE['d_model'] * args.width)} seed {args.seed}: test loss (val loss) per decay exponent alpha and r")
    for alpha in (float(a) for a in args.alphas.split(",")):
        rows, t0 = run(args.width, args.depth, args.seed, alpha, checkpoints, split)
        print(f"\nalpha {alpha:g} (confined at step {t0})")
        print("    T    last          " + "  ".join(f"r={r:<4g}          " for r in POWERS))
        for T in checkpoints:
            cells = [f"{rows[T][(k, 'test')]:.4f} ({rows[T][(k, 'val')]:.4f})" for k in ("last",) + POWERS]
            print(f"{T:5d}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
