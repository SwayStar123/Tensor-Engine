"""Hardened evaluation of duration-free lr-free training (the audit's protocol; CLAUDE.md).

* Anytime arm: the shipped optimizer only, `EngineOptimizer(lr_free=True, anytime=True)` (DoG until
  the weights are confined, then t^-1/2, polynomial weight averages for several r).
* Baselines tuned per length: cosine (5% warmup) decaying to 10% and to 0, peak swept per T around the
  engine's T^-1/2 extrapolation in half-octave steps, extended while the best is at an edge.
* Selection on held-out data: every constant (cosine peak, the averaging power r) is chosen on
  validation batches; losses are reported on separate test batches.
* Seeds: each seed is a separate run of everything (data order and init).

Prints, per seed and checkpoint T: test loss of the anytime arm (r chosen on validation, pooled over
that seed's checkpoints) and of each tuned cosine.

    python -m experiments.anytime_eval --width 2 --seeds 0,1,2 --checkpoints 1000,2000,8000

``--arms detector,175``: besides the shipped detector's switch (derived window and check cadence, `walk.confinement_schedule`),
force the switch (t0) at given steps on the same code and seeds, to see how much the switch time matters (175:
where the previous fixed 100 / 25 window with its settling delay fired on this task). The tuned cosine baselines do
not depend on the arm and are cached in ``results/anytime_eval_cache.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import replace

import numpy as np
import torch

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

POWERS = (2.0, 4.0, 8.0, 16.0)
CENTRE = {2.0: -6.0, 8.0: -7.0}           # log2 cosine peak at 2000 steps to centre the sweep (old tuning)


def set_alpha(opt, alpha):
    """Override only the post-switch anytime decay exponent."""
    opt.duration_rules = replace(opt.duration_rules, lr=Mono.of(tokens=-alpha))


def force_switch(opt, t0):
    """Disable detector switching and force the shipped optimizer to switch at ``t0``."""
    if t0 is None:
        return False
    opt.window = 10 ** 9
    if opt.t == t0 and opt.t0 is None:
        opt.t0, opt.eta0 = opt.t, opt.etas[-1]
        return True
    return False


def scale_level(opt, level):
    """Scale eta0 once, immediately after the detector or forced switch."""
    if opt.t0 is None or hasattr(opt, "_experiment_eta0_dog"):
        return None
    opt._experiment_eta0_dog = opt.eta0
    opt.eta0 *= level
    return opt._experiment_eta0_dog

def setup(width, depth, seed):
    from experiments.geometry_presets import BASE, BASE_DEPTH
    geometry = PRESETS["hyperp"]
    graph = deep_transformer_modern()
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    return model, param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))


def deep_transformer_modern():
    from tensor_engine.model_zoo.models import deep_transformer
    return deep_transformer(modern=True)


def evaluate(model, split, which):
    from experiments.geometry_presets import batch
    rng = np.random.default_rng({"val": 456, "test": 123}[which])
    with torch.no_grad():
        return float(np.mean([loss_fn(model(x)[0], y).item() for x, y in (batch(split, rng, True) for _ in range(8))]))


def anytime_arm(width, depth, seed, checkpoints, split, force_t0=None):
    from experiments.geometry_presets import batch
    model, groups = setup(width, depth, seed)
    opt = EngineOptimizer(groups, lr_free=True, anytime=True, average_power=POWERS)
    force_switch(opt, force_t0)
    rng = np.random.default_rng(seed)
    out = {}
    for t in range(max(checkpoints)):
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
        force_switch(opt, force_t0)
        if t + 1 in checkpoints:
            row = {("last", w): evaluate(model, split, w) for w in ("val", "test")}
            for r in POWERS:
                with opt.use_average(r):
                    row.update({(r, w): evaluate(model, split, w) for w in ("val", "test")})
            out[t + 1] = row
    return out, opt.t0, opt.eta0


def cosine(width, depth, seed, steps, log2_peak, floor, split):
    from experiments.geometry_presets import batch
    model, groups = setup(width, depth, seed)
    ratio = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    peak, warm = 2 ** log2_peak, max(1, steps // 20)
    rng = np.random.default_rng(seed)
    for t in range(steps):
        decay = floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm)))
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


def tuned_cosine(width, depth, seed, steps, floor, split, cache="results/anytime_eval_cache.json"):
    key = f"{width}_{depth}_{seed}_{steps}_{floor}"
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            stored = json.load(f)
    else:
        stored = {}
    if key not in stored:
        stored[key] = _tuned_cosine(width, depth, seed, steps, floor, split)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(stored, f)
    return tuple(stored[key])


def _tuned_cosine(width, depth, seed, steps, floor, split):
    """Sweep the peak in half-octave steps around the engine's T^-1/2 extrapolation, extending while the
    best (on validation) is at an edge; returns (log2 peak, val, test)."""
    centre = CENTRE[width] - 0.5 * math.log2(steps / 2000)
    results = {k: cosine(width, depth, seed, steps, k, floor, split) for k in (centre - 0.5, centre, centre + 0.5)}
    for _ in range(3):
        best = min(results, key=lambda k: results[k]["val"])
        edge = best - 0.5 if best == min(results) else best + 0.5 if best == max(results) else None
        if edge is None:
            break
        results[edge] = cosine(width, depth, seed, steps, edge, floor, split)
    best = min(results, key=lambda k: results[k]["val"])
    return best, results[best]["val"], results[best]["test"]


def main():
    from experiments.geometry_presets import BASE, data
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--checkpoints", default="1000,2000,8000")
    ap.add_argument("--arms", default="detector", help="detector and/or steps at which to force the switch")
    args = ap.parse_args()
    split = data()
    checkpoints = [int(x) for x in args.checkpoints.split(",")]
    for seed in (int(s) for s in args.seeds.split(",")):
        cosines = {T: (tuned_cosine(args.width, args.depth, seed, T, 0.1, split),
                       tuned_cosine(args.width, args.depth, seed, T, 0.0, split)) for T in checkpoints}
        for arm_name in args.arms.split(","):
            arm, t0, eta0 = anytime_arm(args.width, args.depth, seed, checkpoints, split,
                                        None if arm_name == "detector" else int(arm_name))
            # r chosen on validation, pooled over this seed's checkpoints
            r = min(POWERS, key=lambda p: np.mean([arm[T][(p, "val")] for T in checkpoints]))
            print(f"\nseed {seed} d_model {int(BASE['d_model'] * args.width)} depth x{args.depth:g} arm {arm_name}: "
                  f"confined at step {t0}, angle 2^{math.log2(eta0):.2f}; r chosen on validation: {r:g}", flush=True)
            print("    T   anytime test (r)   last-iterate   cosine->10% test (peak)   cosine->0 test (peak)   gap")
            for T in checkpoints:
                c10, c0 = cosines[T]
                gap = arm[T][(r, 'test')] - min(c10[2], c0[2])
                print(f"{T:5d}   {arm[T][(r, 'test')]:.4f}             {arm[T][('last', 'test')]:.4f}         "
                      f"{c10[2]:.4f} (2^{c10[0]:.1f})          {c0[2]:.4f} (2^{c0[0]:.1f})       {gap:+.4f}", flush=True)


if __name__ == "__main__":
    main()
