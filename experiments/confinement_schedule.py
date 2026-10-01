"""An lr schedule from the measured confinement of the weights on the sphere (exploration).

`angular_rate.py` found that after early training the hidden matrices' motion is noise around a
basin, and that one Ornstein-Uhlenbeck relaxation time tau_r = 1/(eta h) fits the windowed coherence:

    kappa_W^2 = (tau_r / W) (1 - exp(-W / tau_r)),   kappa_W = angle(W_t, W_{t-W}) / (eta_rms walk(W)).

Annealing helps only as fast as the iterate can re-equilibrate, which takes ~tau_r steps (the
adiabatic limit of the noisy quadratic). So: hold the angle while the motion drifts (kappa_W >= 1); once
confined, decay it at c e-folds per relaxation time, d ln eta / dt = -c / tau_r. The curvature adapts
to the step (tau_r grows only slowly as eta falls), so a fixed tau_r target (Robbins-Monro, tau_r = t)
would collapse eta; this rule follows the system's own timescale. One O(1) constant c, swept here and
checked for transfer across width, as `CurvatureFeedback`'s c was.

walk(W) is the optimizer's own pure-noise walk (`angular_rate.noise_walk`). HyperP (momentum Muon on
the hidden matrices), engine rules; every group's lr follows the same global angle.

Schedule "free" (lr-free): before the first confinement the angle is angle-DoG on the hidden
matrices, eta_t = max theta / walk(t), with walk the optimizer's calibrated noise walk (the EMA formula
`momentum_walk` times the measured Muon factor walk(200) / momentum_walk(200)); the angle reached at
the first kappa < 1 is the peak, and the confinement decay takes over.

    python -m experiments.confinement_schedule --cs 0.25,0.5,1,2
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
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer, momentum_walk
from tests.models import deep_transformer

WINDOW, CHECK = 200, 50


def relaxation_time(kappa: float, w: int) -> float:
    """tau with (tau / w)(1 - exp(-w / tau)) = kappa^2 (kappa < 1); bisection in log tau."""
    lo, hi = math.log(1e-3 * w), math.log(1e6 * w)
    for _ in range(100):
        mid = (lo + hi) / 2
        tau = math.exp(mid)
        if (tau / w) * (1 - math.exp(-w / tau)) < kappa ** 2:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2)


def run(width: float, schedule: str, log2_peak: float, steps: int, split, c: float = 1.0, seed: int = 0):
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": 1.0}, BASE_DEPTH)).cuda()
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer)
    ratio = [g["lr"] for g in groups]
    opt = EngineOptimizer(groups)
    hidden = [g["params"][0] for g in groups if g["sphere"] and g["direction"] == "muon"]
    walk = noise_walk(tuple(hidden[0].view(hidden[0].shape[0], -1).shape), "momentum", windows=(WINDOW,))[WINDOW]
    peak, warm = 2 ** log2_peak, max(1, steps // 20)
    decay, etas, trace = 1.0, [], []
    beta = opt.defaults["momentum"]
    walk_scale = walk / momentum_walk(WINDOW, beta)          # Muon's walk vs the EMA formula
    anchors = [p.detach().clone() for p in hidden]
    r_max, confined = 1e-2, False
    snaps: deque = deque(maxlen=WINDOW // 10 + 1)
    rng = np.random.default_rng(seed)
    for t in range(steps):
        eta = peak * min(1.0, (t + 1) / warm)
        if schedule == "cosine":
            eta *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, t - warm) / (steps - warm)))
        elif schedule == "confine":
            eta *= decay
        elif schedule == "free":
            eta = peak * decay if confined else r_max / (walk_scale * momentum_walk(t + 1, beta))
        etas.append(eta)
        for g, r in zip(opt.param_groups, ratio):
            g["lr"] = eta * r
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        if not torch.isfinite(loss):
            return float("nan"), trace
        opt.zero_grad()
        loss.backward()
        opt.step()
        if schedule == "free" and not confined:
            r_max = max(r_max, math.sqrt(np.mean([angle(p.detach(), q) ** 2 for p, q in zip(hidden, anchors)])))
        if (t + 1) % 10 == 0:
            snaps.append((t + 1, [p.detach().clone() for p in hidden]))
        if (t + 1) % CHECK == 0 and t + 1 > WINDOW:
            past = next(s for s_t, s in snaps if s_t == t + 1 - WINDOW)
            moved = math.sqrt(np.mean([angle(p.detach(), q) ** 2 for p, q in zip(hidden, past)]))
            kappa = moved / (math.sqrt(np.mean(np.square(etas[-WINDOW:]))) * walk)
            tau = relaxation_time(kappa, WINDOW) if kappa < 1 else float("inf")
            if schedule == "free" and kappa < 1 and not confined:
                confined, peak = True, eta              # the DoG angle at the first confinement is the peak
            elif schedule in ("confine", "free") and kappa < 1:
                decay *= math.exp(-c * CHECK / tau)
            if (t + 1) % 250 == 0:
                trace.append((t + 1, eta, kappa, tau))
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        ev = float(np.mean([loss_fn(model(x)[0], y).item() for x, y in (batch(split, eval_rng, True) for _ in range(8))]))
    return ev, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="2")
    ap.add_argument("--peak-log2", default="-6", help="per width, comma list matching --widths")
    ap.add_argument("--cs", default="0.25,0.5,1,2")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--no-cosine", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--free", action="store_true", help="lr-free: DoG rise, then confinement decay")
    args = ap.parse_args()
    split = data()
    for w, k in zip((float(x) for x in args.widths.split(",")), (float(x) for x in args.peak_log2.split(","))):
        mode = "free" if args.free else "confine"
        runs = ([] if args.no_cosine else [("cosine", None)]) + [(mode, float(c)) for c in args.cs.split(",")]
        for schedule, c in runs:
            loss, trace = run(w, schedule, k, args.steps, split, c=c or 1.0, seed=args.seed)
            label = schedule if c is None else f"{schedule} c {c:g}"
            cells = "  ".join(f"t={t}: 2^{math.log2(e):.1f} k {kp:.2f} tau {tau:.0f}" for t, e, kp, tau in trace)
            print(f"seed {args.seed} d_model {int(BASE['d_model'] * w)} peak 2^{k:g} {label:15s} loss {loss:.4f}   [{cells}]", flush=True)


if __name__ == "__main__":
    main()
