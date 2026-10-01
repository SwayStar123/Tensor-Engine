"""Can the rate of angular change inform the schedule? (diagnostic)

On the sphere the step is a fixed angle eta per step, so pure noise moves a matrix by eta * walk(W)
over W steps (`momentum_walk`, with the optimizer's momentum). The windowed coherence

    kappa_W = angle(W_t, W_{t-W}) / (eta_rms * walk(W))

is 1 for pure noise and W / walk(W) for fully coherent motion. Unlike the distance from init (which
saturates near pi/2 on the sphere), a short-window angle keeps measuring. The coherent drift per step
is d = sqrt(angle^2 - (eta_rms walk(W))^2) / W.

This logs kappa_W and d on the hidden sphere matrices (Muon direction), with held-out loss, for
HyperP runs: constant angles, cosine decay, and schedule-free (measured on z, whose steps are
memoryless). Question: does kappa fall towards 1 where cosine starts to beat a constant angle?

    python -m experiments.angular_rate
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
from tensor_engine.torch_optim import EngineOptimizer, momentum_walk

WINDOWS = (10, 50, 200)


def angle(a: torch.Tensor, b: torch.Tensor) -> float:
    """Angle between two matrices, from the chord (accurate for small angles, unlike arccos)."""
    a, b = a.double(), b.double()
    chord = (a / a.norm() - b / b.norm()).norm().item()
    return 2 * math.asin(min(chord / 2, 1.0))


def noise_walk(shape, beta_kind: str, windows=WINDOWS, eta: float = 1e-3, steps: int = 600, seed: int = 0) -> dict:
    """Angle moved over W steps, in units of eta, by the optimizer's own step on pure-noise gradients
    (iid Gaussian each step): the empirical noise reference (Muon's Nesterov momentum and
    orthogonalisation are not a plain EMA, so `momentum_walk` need not apply)."""
    torch.manual_seed(seed)
    w = torch.nn.Parameter(torch.randn(*shape, device="cuda") / math.sqrt(shape[1]))
    group = {"params": [w], "lr": eta, "direction": "muon", "sphere": True, "per": "matrix",
             "step": "normalized", "out_ndim": 1}
    opt = EngineOptimizer([group], schedule_free=beta_kind == "sf")
    snaps = []
    for t in range(steps):
        w.grad = torch.randn_like(w)
        opt.step()
        snaps.append((opt.state[w]["z"] if beta_kind == "sf" else w).detach().clone())
    burn = 200
    return {k: float(np.mean([angle(snaps[t], snaps[t - k]) for t in range(burn + k, steps, 7)])) / eta
            for k in windows}


def run(width: float, schedule: str, log2_eta: float, steps: int, split, seed: int = 0, every: int = 100):
    geometry = PRESETS["hyperp"]
    graph = deep_transformer_modern()
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": 1.0}, BASE_DEPTH)).cuda()
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer)
    ratio = [g["lr"] for g in groups]
    schedule_free = schedule == "sf"
    opt = EngineOptimizer(groups, schedule_free=schedule_free)
    hidden_groups = [(g["params"][0], r) for g, r in zip(groups, ratio) if g["sphere"] and g["direction"] == "muon"]
    hidden = [q for q, _ in hidden_groups]
    hidden_ratio = np.array([r for _, r in hidden_groups])     # each matrix's step angle is eta * ratio
    beta = 0.0 if schedule_free else opt.defaults["momentum"]
    eta0, warm = 2 ** log2_eta, max(1, steps // 20)
    history: deque = deque(maxlen=max(WINDOWS) // 10 + 1)     # (t, snapshots) every 10 steps
    etas: list[float] = []
    rng, eval_rng = np.random.default_rng(seed), np.random.default_rng(321)
    eval_batches = [batch(split, eval_rng, True) for _ in range(4)]
    reference = noise_walk(tuple(hidden[len(hidden) // 2].view(hidden[len(hidden) // 2].shape[0], -1).shape),
                           "sf" if schedule_free else "momentum")
    print("noise reference (angle / eta over W steps): " + ", ".join(
        f"W{w}: {reference[w]:.2f} (EMA formula {momentum_walk(w, beta):.2f}, coherent {w})" for w in WINDOWS))
    rows = []
    for t in range(steps):
        eta = eta0 * min(1.0, (t + 1) / warm)
        if schedule == "cosine":
            eta *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm)))
        etas.append(eta)
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = eta * r
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        opt.zero_grad()
        loss.backward()
        before = [(opt.state[p]["z"].view_as(p) if schedule_free and opt.state[p] else p).detach().clone()
                  for p in hidden] if (t + 1) % every == 0 else None
        opt.step()
        now = [(opt.state[p]["z"].view_as(p) if schedule_free else p).detach() for p in hidden]
        if (t + 1) % 10 == 0:
            history.append((t + 1, [q.clone() for q in now]))
        if (t + 1) % every == 0:
            row = {"t": t + 1, "eta": eta,
                   "step": math.sqrt(np.mean([angle(q, q0) ** 2 for q, q0 in zip(now, before)])) / eta}
            for w in WINDOWS:
                past = next((snap for s, snap in history if s == t + 1 - w), None)
                if past is None:
                    continue
                angles = np.array([angle(q, q0) for q, q0 in zip(now, past)])
                eta_rms = math.sqrt(np.mean(np.square(etas[-w:])))
                noises = eta_rms * hidden_ratio * reference[w]
                moved, noise = math.sqrt(np.mean(angles ** 2)), math.sqrt(np.mean(noises ** 2))
                row[f"k{w}"] = moved / noise
                row[f"d{w}"] = math.sqrt(max(moved ** 2 - noise ** 2, 0.0)) / w
            with torch.no_grad(), opt.use_average():
                row["loss"] = float(np.mean([loss_fn(model(x)[0], y).item() for x, y in eval_batches]))
            rows.append(row)
    print(f"hidden-matrix lr ratios: min {hidden_ratio.min():.3g} max {hidden_ratio.max():.3g}")
    return rows


def deep_transformer_modern():
    from tests.models import deep_transformer
    return deep_transformer(modern=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--runs", default="cosine:-6,constant:-8,constant:-6,sf:-3")
    args = ap.parse_args()
    split = data()
    for spec in args.runs.split(","):
        schedule, k = spec.split(":")
        rows = run(args.width, schedule, float(k), args.steps, split)
        coherent = {w: w / momentum_walk(w, 0.0 if schedule == "sf" else 0.95) for w in WINDOWS}
        print(f"\n{schedule} 2^{k}, d_model {int(BASE['d_model'] * args.width)} "
              f"(kappa: 1 = pure noise; fully coherent = " + ", ".join(f"W{w}: {c:.1f}" for w, c in coherent.items()) + ")")
        print("    t   log2 eta   loss   step/eta  " + "  ".join(f"k{w:<4d} log2 d{w:<4d}" for w in WINDOWS))
        for r in rows:
            cells = []
            for w in WINDOWS:
                if f"k{w}" in r:
                    dv = r[f"d{w}"]
                    cells.append(f"{r[f'k{w}']:5.2f} {math.log2(dv) if dv > 0 else float('-inf'):8.2f}  ")
                else:
                    cells.append(" " * 16)
            print(f"{r['t']:5d}   {math.log2(r['eta']):7.2f}  {r['loss']:.4f}  {r['step']:6.3f}   " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
