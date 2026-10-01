"""Anytime (duration-free) lr-free training: one run vs cosine runs tuned for each length.

For scaling laws a schedule that never needs the training length would let one long run give the
whole loss-vs-compute curve. The recipe, every piece from the engine:
- relative scales per group: engine rules (HyperP geometry), as everywhere;
- before the noise regime (the hidden matrices' windowed coherence kappa_200 >= 1, `angular_rate`):
  angle-DoG with the calibrated Muon noise walk (`confinement_schedule`);
- from the first confinement t0: the duration rules rendered anytime (`sde.anytime`):
  eta = eta(t0) (t / t0)^-1/2;
- evaluation at a growing-window average of the weights: 1 - beta_t ~ 1/t, i.e. polynomial averaging
  x <- x + c (W - x), c = (r + 1) / (t + r + 1) (weights ~ t^r), renormalised to each sphere. The
  engine gives the 1/t form; the power r is the one O(1) constant left (several kept at once).

Baselines: cosine (5% warmup, decay to 10%) ending at each checkpoint T, peak from the engine's
duration rule, eta(T) = eta(2000) (T / 2000)^-1/2, with eta(2000) the tuned optimum (validated at 8000
steps, docs/findings.md). Same model, data order and eval batches.

    python -m experiments.anytime --widths 2 --checkpoints 500,1000,2000,4000,8000
"""
from __future__ import annotations

import argparse
import math
from collections import deque

import numpy as np
import torch

from experiments.angular_rate import angle, noise_walk
from experiments.geometry_presets import BASE, BASE_DEPTH, batch, data
from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.sde import anytime, schedule
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer, momentum_walk
from tests.models import deep_transformer

WINDOW, CHECK = 200, 50
TUNED_COSINE = {(2.0, 1.0): -6.0, (8.0, 1.0): -7.0, (2.0, 4.0): -7.0}   # (width, depth): log2 peak at 2000 steps
POWERS = (0.0, 0.5, 1.0, 2.0)


def setup(width: float, seed: int, depth: float = 1.0):
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer)
    ratio = [g["lr"] for g in groups]
    return model, EngineOptimizer(groups), ratio


def evaluate(model, split) -> float:
    rng = np.random.default_rng(123)
    with torch.no_grad():
        return float(np.mean([loss_fn(model(x)[0], y).item() for x, y in (batch(split, rng, True) for _ in range(8))]))


def cosine(width: float, steps: int, split, seed: int = 0, depth: float = 1.0) -> float:
    model, opt, ratio = setup(width, seed, depth)
    peak = 2 ** TUNED_COSINE[(width, depth)] * (steps / 2000) ** -0.5
    warm = max(1, steps // 20)
    rng = np.random.default_rng(seed)
    for t in range(steps):
        eta = peak * min(1.0, (t + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm))))
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = eta * r
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
    return evaluate(model, split)


def anytime_run(width: float, checkpoints, split, seed: int = 0, powers=POWERS, depth: float = 1.0):
    model, opt, ratio = setup(width, seed, depth)
    hidden = [g["params"][0] for g in opt.param_groups if g["sphere"] and g["direction"] == "muon"]
    sphere = {id(g["params"][0]) for g in opt.param_groups if g["sphere"]}
    params = [g["params"][0] for g in opt.param_groups]
    beta = opt.defaults["momentum"]
    walk = noise_walk(tuple(hidden[0].view(hidden[0].shape[0], -1).shape), "momentum", windows=(WINDOW,))[WINDOW]
    walk_scale = walk / momentum_walk(WINDOW, beta)
    exps = schedule(normalises_gradient=True)
    anchors = [p.detach().clone() for p in hidden]
    averages = {r: [p.detach().clone() for p in params] for r in powers}
    snaps: deque = deque(maxlen=WINDOW // 10 + 1)
    r_max, t0, peak, etas = 1e-2, None, None, []
    rng = np.random.default_rng(seed)
    out = []
    for t in range(max(checkpoints)):
        if t0 is None:
            eta = r_max / (walk_scale * momentum_walk(t + 1, beta))
        else:
            eta = peak * anytime(exps, t + 1, t0)["lr"]
        etas.append(eta)
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = eta * r
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
        with torch.no_grad():
            for r, avg in averages.items():
                c = (r + 1) / (t + 1 + r)
                for a, p in zip(avg, params):
                    a.mul_(1 - c).add_(p.detach(), alpha=c)
                    if id(p) in sphere:              # extrinsic mean: back to the sphere's radius
                        a.mul_(p.norm() / a.norm().clamp_min(1e-30))
        if t0 is None:
            r_max = max(r_max, math.sqrt(np.mean([angle(p.detach(), q) ** 2 for p, q in zip(hidden, anchors)])))
            if (t + 1) % 10 == 0:
                snaps.append((t + 1, [p.detach().clone() for p in hidden]))
            if (t + 1) % CHECK == 0 and t + 1 > WINDOW:
                past = next(s for s_t, s in snaps if s_t == t + 1 - WINDOW)
                moved = math.sqrt(np.mean([angle(p.detach(), q) ** 2 for p, q in zip(hidden, past)]))
                if moved / (math.sqrt(np.mean(np.square(etas[-WINDOW:]))) * walk) < 1:
                    t0, peak = t + 1, eta                # noise regime from here: the anytime rules apply
        if t + 1 in checkpoints:
            row = {"t": t + 1, "eta": eta, "last": evaluate(model, split)}
            saved = [p.detach().clone() for p in params]
            for r, avg in averages.items():
                with torch.no_grad():
                    for p, a in zip(params, avg):
                        p.copy_(a)
                row[f"avg r{r:g}"] = evaluate(model, split)
            with torch.no_grad():
                for p, s in zip(params, saved):
                    p.copy_(s)
            out.append(row)
    return out, t0, peak


def engine_run(width: float, checkpoints, split, seed: int = 0, depth: float = 1.0, power: float = 8.0):
    """The same recipe through the engine: `EngineOptimizer(lr_free=True, anytime=True)` only."""
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    opt = EngineOptimizer(param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer), lr_free=True,
                          anytime=True, average_power=power)
    rng = np.random.default_rng(seed)
    out = []
    for t in range(max(checkpoints)):
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
        if t + 1 in checkpoints:
            row = {"t": t + 1, "eta": opt.angle, "last": evaluate(model, split)}
            with opt.use_average():
                row[f"avg r{power:g}"] = evaluate(model, split)
            out.append(row)
    return out, opt.t0, opt.eta0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="2,8")
    ap.add_argument("--checkpoints", default="500,1000,2000,4000,8000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--powers", default=",".join(f"{r:g}" for r in POWERS), help="averaging powers r")
    ap.add_argument("--no-cosine", action="store_true")
    ap.add_argument("--depth", type=float, default=1.0)
    ap.add_argument("--engine", action="store_true", help="run EngineOptimizer(anytime=True) with r = first power")
    args = ap.parse_args()
    split = data()
    checkpoints = [int(x) for x in args.checkpoints.split(",")]
    for w in (float(x) for x in args.widths.split(",")):
        powers = tuple(float(x) for x in args.powers.split(","))
        if args.engine:
            powers = powers[:1]
            rows, t0, peak = engine_run(w, checkpoints, split, args.seed, args.depth, powers[0])
        else:
            rows, t0, peak = anytime_run(w, checkpoints, split, args.seed, powers, args.depth)
        print(f"\nseed {args.seed} depth x{args.depth:g} d_model {int(BASE['d_model'] * w)}: noise regime from step {t0}, angle there 2^{math.log2(peak):.2f}")
        cols = ["last"] + [f"avg r{r:g}" for r in powers]
        print("    T   cosine@T (peak 2^)    anytime: log2 eta  " + "  ".join(f"{c:>8s}" for c in cols))
        for row in rows:
            T = row["t"]
            base = float("nan") if args.no_cosine else cosine(w, T, split, args.seed, args.depth)
            k = TUNED_COSINE[(w, args.depth)] - 0.5 * math.log2(T / 2000)
            print(f"{T:5d}   {base:.4f} ({k:5.2f})          {math.log2(row['eta']):6.2f}     "
                  + "  ".join(f"{row[c]:8.4f}" for c in cols), flush=True)


if __name__ == "__main__":
    main()
