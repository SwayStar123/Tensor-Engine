"""When do the weights become confined? (diagnostic for the anytime switch; audit items 5-6)

The anytime recipe switched to t^-1/2 decay at the first confinement check (step 250 in every run:
the detector's first possible check). Here the angle-DoG phase runs without switching, and the
windowed coherence of the hidden sphere matrices is logged every 25 steps for several windows,
against the noise walk corrected for the sphere's own curvature: a free walk of angle Theta ends at
arccos(exp(-Theta^2 / 2)) (checked against simulation within ~2-3% up to eta = 2^-5). kappa_W > 1:
coherent drift; ~1: noise; < 1: confined.

    python -m experiments.confinement_onset --width 2
"""
from __future__ import annotations

import argparse
import math
from collections import deque

import numpy as np
import torch

from experiments.geometry_presets import BASE, BASE_DEPTH, batch, data
from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer, _angle
from tests.walk_simulation import noise_walk
from tensor_engine.model_zoo.models import deep_transformer

WINDOWS = (50, 100, 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    split = data()
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(args.seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": args.width, "depth": args.depth}, BASE_DEPTH)).cuda()
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))
    opt = EngineOptimizer(groups, lr_free=True, anytime=True)
    opt.window = 10 ** 9                      # DoG phase only: the confinement check never runs
    hidden = [g for g in opt.param_groups if g["sphere"] and g["direction"] == "muon"]
    flat = {}
    for g in hidden:
        p = g["params"][0]
        rows = p.shape[:g["out_ndim"]].numel()
        key = (rows, p.numel() // rows)
        if key not in flat:
            config = {k: v for k, v in g.items() if k in ("direction", "sphere", "per", "step", "side")}
            flat[key] = noise_walk(key, config, WINDOWS, device=p.device)
    refs = [flat[(g["params"][0].shape[:g["out_ndim"]].numel(), g["params"][0].numel() // g["params"][0].shape[:g["out_ndim"]].numel())]
            for g in hidden]
    params = [g["params"][0] for g in hidden]
    snaps: deque = deque(maxlen=max(WINDOWS) // 25 + 1)
    etas = []
    rng = np.random.default_rng(args.seed)
    print(f"d_model {int(BASE['d_model'] * args.width)} depth x{args.depth:g}: corrected kappa_W (1 = noise, <1 confined)")
    print("    t  log2 eta  " + "  ".join(f"kappa{w:<4d}" for w in WINDOWS))
    for t in range(args.steps):
        etas.append(opt.angle)
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
        if (t + 1) % 25 == 0:
            snaps.append((t + 1, [p.detach().clone() for p in params]))
            cells = []
            for w in WINDOWS:
                past = next((s for s_t, s in snaps if s_t == t + 1 - w), None)
                if past is None:
                    cells.append("     -   ")
                    continue
                eta = math.sqrt(np.mean(np.square(etas[-w:])))
                moved = sum(_angle(p, q) ** 2 for p, q in zip(params, past))
                noise = sum(math.acos(math.exp(-(eta * r[w]) ** 2 / 2)) ** 2 for r in refs)
                cells.append(f"   {math.sqrt(moved / noise):5.2f}  ")
            print(f"{t + 1:5d}  {math.log2(etas[-1]):7.2f}  " + "".join(cells), flush=True)


if __name__ == "__main__":
    main()
