"""Why does schedule-free beat cosine in Euclidean geometry but not on the sphere? (diagnostic)

Hypothesis: the network is (nearly) scale-invariant in each normalised matrix, so only the direction of
the average x = mean(z_t) matters. In Euclidean training ||z_t|| grows, and a uniform mean of z_t weights
each direction by its norm: later iterates count more, like polynomial averaging with power q where
||z_t|| ~ t^q. On the sphere every z_t has the same norm, so early (worse) directions count fully.

This runs muP-Adam schedule-free (the Euclidean control of `angle_free.py`) and prints, for the hidden
matrices, the RMS of ||z_t|| / ||z_0|| at checkpoints and its log-log slope over the second half
(the effective averaging power q to compare with `--sf-r` on the sphere).

    python -m experiments.sf_norm_growth
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from experiments.geometry_presets import BASE, BASE_DEPTH, batch, data
from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.models import deep_transformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--log2-lr", type=float, default=-6.0)
    args = ap.parse_args()
    split = data()
    geometry = PRESETS["mup"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": args.width, "depth": 1.0}, BASE_DEPTH)).cuda()
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer)
    ratio = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups, schedule_free=True)
    hidden = [g["params"][0] for g in groups if g["params"][0].dim() > 1
              and graph.params[g["name"].rsplit("__", 1)[0]].fan_in.axes
              and graph.params[g["name"].rsplit("__", 1)[0]].fan_out.axes]
    norms0 = [p.norm().item() for p in hidden]
    rng = np.random.default_rng(0)
    eta = 2 ** args.log2_lr
    checkpoints = sorted({int(args.steps * f) - 1 for f in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)})
    history = []
    for t in range(args.steps):
        lr = eta * min(1.0, (t + 1) / max(1, args.steps // 20))
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = lr * r
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t in checkpoints:
            growth = [opt.state[p]["z"].norm().item() / n0 for p, n0 in zip(hidden, norms0)]
            history.append((t + 1, math.sqrt(np.mean(np.square(growth)))))
    print(f"muP Adam schedule-free, d_model {int(BASE['d_model'] * args.width)}, lr 2^{args.log2_lr:g}, "
          f"hidden matrices: RMS ||z_t|| / ||z_0||")
    print("  " + "  ".join(f"t={t}: {g:.3f}" for t, g in history))
    late = [(t, g) for t, g in history if t >= args.steps // 2]
    q = np.polyfit(np.log([t for t, _ in late]), np.log([g for _, g in late]), 1)[0]
    print(f"  effective averaging power over the second half: q = {q:.2f}")


if __name__ == "__main__":
    main()
