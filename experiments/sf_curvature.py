"""Does curvature along the step set schedule-free's best angle? (diagnostic)

Under schedule-free the best constant angle is 1-2 octaves above the angle-DoG estimate: averaging
removes the noise floor, so the step should be limited by stability (curvature), not noise. This
measures, during schedule-free runs at several constant angles, the quadratic-model step along the
optimizer's own update direction s (angle units: the step the optimizer takes per unit lr):

    t* = -g.s / (s' H s)          (greedy optimum of L(y + t s); the stability edge is ~2 t*)

at the gradient point y, on a held-out batch, every `every` steps, via one Hessian-vector product.
If the best angle ~ c t* with a c that is the same across widths, t* is a stability estimator.

    python -m experiments.sf_curvature
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.models import deep_transformer
from experiments.geometry_presets import BASE, BASE_DEPTH, batch, data


def step_direction(opt: EngineOptimizer) -> dict:
    """The update the optimizer would apply per unit of its global lr, per parameter (a dry run of
    `_step`'s direction logic for the schedule-free z step, sphere-normalised)."""
    out = {}
    for group, ratio in zip(opt.param_groups, opt.ratios):
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt.state[p]
            k = group["out_ndim"]
            rows = p.shape[:k].numel() if p.dim() > 1 else 1
            g = p.grad
            if group["direction"] == "muon":
                from tensor_engine.torch_optim import orthogonalise
                u = orthogonalise(g.reshape(rows, -1))
            else:
                b2 = group["betas"][1]
                v = state["v"].view_as(p) if "v" in state else torch.zeros_like(p)   # executor state: (rows, cols)
                t = state.get("t", 0) + 1
                v = v * b2 + (1 - b2) * g * g
                u = (g / ((v / (1 - b2 ** t)).sqrt() + group["eps"])).reshape(rows, -1)
            if group["sphere"] and group["step"] == "normalized":
                radius = state["radius"] if "radius" in state else opt._norms(p.detach().reshape(rows, -1), group["per"], group["side"])
                u = u * radius / opt._norms(u, group["per"], group["side"]).clamp_min(1e-12)
            out[p] = -(ratio * u).reshape(p.shape)
    return out


def curvature_step(model, opt, tokens, targets) -> float:
    params = [p for g in opt.param_groups for p in g["params"]]
    loss = loss_fn(model(tokens)[0], targets)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    for p, g in zip(params, grads):
        p.grad = g.detach()
    s = step_direction(opt)
    slope = sum((g * s[p]).sum() for p, g in zip(params, grads) if p in s)
    hs = torch.autograd.grad(slope, params, allow_unused=True)
    curv = sum((h * s[p]).sum() for p, h in zip(params, hs) if h is not None and p in s).item()
    for p in params:
        p.grad = None
    return -slope.item() / curv if curv > 0 else float("inf")


def run(width: float, eta: float, steps: int, every: int, split, seed: int = 0):
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": 1.0}, BASE_DEPTH)).cuda()
    groups = param_groups(model, 1.0, 1e-12, optimizer=geometry.optimizer)
    opt = EngineOptimizer(groups, schedule_free=True)
    opt.ratios = [g["lr"] for g in opt.param_groups]
    rng, probe_rng = np.random.default_rng(seed), np.random.default_rng(777)
    t_stars = []
    for t in range(steps):
        lr = eta * min(1.0, (t + 1) / max(1, steps // 20))
        for g, r in zip(opt.param_groups, opt.ratios):
            g["lr"] = lr * r
        if t % every == 0 and t > 0:
            t_stars.append((t, curvature_step(model, opt, *batch(split, probe_rng, True))))
        tokens, targets = batch(split, rng, False)
        loss = loss_fn(model(tokens)[0], targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    eval_rng = np.random.default_rng(123)
    with torch.no_grad(), opt.use_average():
        ev = float(np.mean([loss_fn(model(x)[0], y).item() for x, y in (batch(split, eval_rng, True) for _ in range(8))]))
    return ev, t_stars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="2,8")
    ap.add_argument("--log2-etas", default="-5,-3")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--every", type=int, default=200)
    args = ap.parse_args()
    split = data()
    for w in (float(x) for x in args.widths.split(",")):
        for k in (float(x) for x in args.log2_etas.split(",")):
            ev, ts = run(w, 2 ** k, args.steps, args.every, split)
            finite = [v for _, v in ts if math.isfinite(v) and v > 0]
            print(f"d_model {int(BASE['d_model'] * w)} angle 2^{k:g}: loss {ev:.4f}   t* (log2) " +
                  "  ".join(f"{t}:{math.log2(v):+.2f}" if math.isfinite(v) and v > 0 else f"{t}:inf" for t, v in ts) +
                  (f"   median 2^{math.log2(np.median(finite)):.2f}" if finite else ""), flush=True)


if __name__ == "__main__":
    main()
