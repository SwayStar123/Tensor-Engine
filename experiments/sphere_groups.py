"""Do hypersphere optimizers (AdamH / MuonH, HyperP) narrow the per-group lr constants? (validation)

Matrices (embeddings and head included) stay on a Frobenius sphere of their init radius: each
step moves them by lr * ||W||_F along the normalised update direction (Adam's m/sqrt(v), or
Muon's orthogonalised momentum), then retracts to the radius. The lr is then a relative step (an
angle) and the dynamics do not depend on how init scale is split from a multiplier, so unit
scaling's gauge is built in. Vectors (norm gains, biases) use Adam. Per-parameter lr exponents
come from the engine's `Sphere(...)` rules.

Same protocol as `group_lr.py`: find the best global lr, then multiply one group's lr by 2^k.
If the constants are mostly about groups' different natural scales, the optima cluster near x1.

"hyperp" follows HyperP's code (references/ArchScale, pretrain.py / lit_gpt/optim/muon.py): hidden
matrices MuonH, the 2-D output head AdamH (it sits in the AdamW group, which uses the hyperball for
2-D params), the token embedding excluded from the sphere (plain Adam), vectors Adam.

    python -m experiments.sphere_groups --direction adam
    python -m experiments.sphere_groups --direction muon
    python -m experiments.sphere_groups --direction hyperp
    python -m experiments.sphere_groups --direction hyperp --init archscale --widths 128,512 --groups head

``--init archscale`` uses HyperP's own init (lit_gpt/model.py, mup): token/position embeddings std
1e-4, head std 0.02 at every width (no width multiplier), hidden matrices PyTorch default (the same
as the engine's n^-1/2). On the sphere the init fixes each matrix's radius for the whole run.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from tensor_engine import Adam, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.parameterize import Muon, Sphere
from experiments.group_lr import group_of
from experiments.lr_transfer import fit_optimum, gpt_task


def orthogonalise(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration towards the nearest semi-orthogonal matrix (as in Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if transposed else x


class SphereOptimizer(torch.optim.Optimizer):
    """Groups with ``sphere``: normalised step of size lr * ||W|| along the direction (``muon`` or
    ``adam``), then retraction to the radius (as ArchScale's hyperball). Others: Adam."""

    def __init__(self, groups, betas=(0.9, 0.99), momentum=0.95, eps=1e-12):
        super().__init__(groups, dict(betas=betas, momentum=momentum, eps=eps, sphere=False, direction="adam"))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["radius"] = p.norm().item()
                state["t"] += 1
                g, t = p.grad, state["t"]
                if group["direction"] == "muon":
                    state["m"].mul_(group["momentum"]).add_(g)
                    u = orthogonalise(g + group["momentum"] * state["m"])       # Nesterov
                else:
                    b1, b2 = group["betas"]
                    state["m"].mul_(b1).add_(g, alpha=1 - b1)
                    state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                    u = (state["m"] / (1 - b1 ** t)) / ((state["v"] / (1 - b2 ** t)).sqrt() + group["eps"])
                if group["sphere"]:
                    p.sub_(u, alpha=group["lr"] * state["radius"] / (u.norm().item() + 1e-12))
                    p.mul_(state["radius"] / (p.norm().item() + 1e-12))
                else:
                    p.sub_(u, alpha=group["lr"])


def train(task, traced, rules, width, lr, seed, multipliers, direction, init="engine"):
    torch.manual_seed(seed)
    model = task.build(width).cuda()
    traced.init_(model, rules, width)
    if init != "engine":
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.startswith(("wte", "wpe")) and init in ("archscale", "small_embed"):
                    p.normal_(0.0, 1e-4)
                elif name.startswith(("wte", "wpe")) and init == "zero_embed":
                    p.zero_()
                elif name.startswith("lm_head") and init in ("archscale", "head_002"):
                    p.normal_(0.0, 0.02)
    groups = traced.param_groups(model, rules, width, lr)
    params = dict(model.named_parameters())
    for g in groups:
        kind = group_of(g["name"], params[g["name"]])
        g["lr"] *= multipliers.get(kind, 1.0)
        matrix = params[g["name"]].dim() >= 2
        if direction == "hyperp":
            g["sphere"] = kind in ("hidden", "head")
            g["direction"] = "muon" if kind == "hidden" else "adam"
        else:
            g["sphere"] = matrix
            g["direction"] = direction if matrix else "adam"
    opt = SphereOptimizer(groups)
    rng = np.random.default_rng(seed)
    warmup = max(1, task.steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(task.steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        inputs, target = task.batch(rng, False)
        loss = task.loss(model(*inputs), target)
        if not torch.isfinite(loss):
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        return float(np.mean([task.loss(model(*i), t).item() for i, t in (task.batch(eval_rng, True) for _ in range(8))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", default="adam", choices=("adam", "muon", "hyperp"))
    ap.add_argument("--widths", default="128")
    ap.add_argument("--init", default="engine", choices=("engine", "archscale", "small_embed", "head_002", "zero_embed"))
    ap.add_argument("--groups", default="embed,hidden,vector,head")
    ap.add_argument("--log2-lrs", default="-9,-8,-7,-6,-5,-4,-3")
    ap.add_argument("--log2-mults", default="-4,-2,0,2,4")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=488)
    args = ap.parse_args()
    task = gpt_task(args.steps)
    traced = trace(task.build, task.example, (64, 128), task.layouts)
    optimizer = Sphere(Adam() if args.direction == "adam" else Muon())   # hyperp: MuonH rules
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)

    lrs = [float(k) for k in args.log2_lrs.split(",")]
    ks = [float(k) for k in args.log2_mults.split(",")]
    for width in (int(w) for w in args.widths.split(",")):
        def run(lr, mult):
            return [train(task, traced, rules, width, lr, s, mult, args.direction, args.init) for s in range(args.seeds)]

        grid = np.array([run(2 ** k, {}) for k in lrs])
        best = lrs[int(np.nanargmin(np.median(grid, axis=1)))]
        print(f"{args.direction} ({args.init} init), width {width}: global lr grid " +
              "  ".join(f"2^{k:g}:{np.median(r):.4f}" for k, r in zip(lrs, grid)) + f"   best 2^{best:g}", flush=True)
        base = grid[lrs.index(best)]
        print("group    " + "  ".join(f"x2^{k:<4g}" for k in ks) + "   best multiplier (fit)")
        for group in [g for g in args.groups.split(",") if g in ("embed", "hidden", "vector", "head")]:
            losses = np.array([base if k == 0 else run(2 ** best, {group: 2 ** k}) for k in ks])
            fits = [fit_optimum(ks, losses[:, s]) for s in range(args.seeds)]
            fit = "edge" if any(f is None for f in fits) else f"2^{np.median(fits):+.2f}"
            print(f"{group:8s} " + "  ".join(f"{np.median(r):7.4f}" for r in losses) + f"   {fit}", flush=True)


if __name__ == "__main__":
    main()
