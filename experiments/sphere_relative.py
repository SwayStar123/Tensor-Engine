"""On the hypersphere, do per-group lr constants follow from each group's per-step relative change?

Theory: with every matrix's lr an angle, each group's relative output change per step is
(angle) x (a gain set by its update structure):
* Muon, normalised step (hidden): flat spectrum, relative change exactly lr (gain 1);
* Adam, normalised step (head): sign-like update, gain sqrt(1 + (2/pi) fan_in / P_eff) (Stein);
* Adam on unit-scale vectors / a free unit-scale embedding: relative change lr per step (gain 1).
If the best constants equalise relative change, group g wants lr x (gain_hidden / gain_g), i.e. the
head 2^(-log2 sqrt(1 + (2/pi) n / P_eff)) and everything else x1. Measured sweep (sphere_groups.py,
HyperP, engine init): head 2^-3.3 (width 128), 2^-3.95 (512); others ~x1.

This measures each group's relative change per step (own parameters' change, fixed inputs) and the
head's P_eff, at init and after some training at the global lr.

    python -m experiments.sphere_relative
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.parameterize import Muon, Sphere
from experiments.block_coherence import p_eff
from experiments.group_lr import group_of
from experiments.lr_transfer import gpt_task
from experiments.sphere_groups import SphereOptimizer

MODULES = (nn.Linear, nn.Embedding, nn.LayerNorm)


def own_output(m, x, params):
    if isinstance(m, nn.Embedding):
        return F.embedding(x, params["weight"])
    if isinstance(m, nn.Linear):
        return F.linear(x, params["weight"], params.get("bias"))
    return F.layer_norm(x, m.normalized_shape, params["weight"], params.get("bias"))


def probe(width: int, log2_lr: float = -6, train_steps=(0, 50, 200), seed: int = 0):
    task = gpt_task(488)
    traced = trace(task.build, task.example, (64, 128), task.layouts)
    optimizer = Sphere(Muon())
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)
    torch.manual_seed(seed)
    model = task.build(width).cuda()
    traced.init_(model, rules, width)
    groups = traced.param_groups(model, rules, width, 2 ** log2_lr)
    params = dict(model.named_parameters())
    for g in groups:
        kind = group_of(g["name"], params[g["name"]])
        g["sphere"] = kind in ("hidden", "head")
        g["direction"] = "muon" if kind == "hidden" else "adam"
    opt = SphereOptimizer(groups)
    mods = {n: m for n, m in model.named_modules() if isinstance(m, MODULES)}
    rng = np.random.default_rng(seed)
    done, out = 0, {}
    for target in train_steps:
        while done < target:
            inputs, y = task.batch(rng, False)
            loss = task.loss(model(*inputs), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            done += 1
        # one more step, measured: inputs/outputs before, own-parameter output change after
        io = {}
        hooks = [m.register_forward_hook(lambda m, i, o, n=n: io.__setitem__(n, (i[0].detach(), o)))
                 for n, m in mods.items()]
        inputs, y = task.batch(rng, False)
        logits = model(*inputs)
        for n, (_, o) in io.items():
            if n == "lm_head":
                o.retain_grad()
        loss = task.loss(logits, y)
        for h in hooks:
            h.remove()
        before = {n: {p: getattr(m, p).detach().clone() for p in ("weight", "bias") if getattr(m, p, None) is not None}
                  for n, m in mods.items()}
        opt.zero_grad()
        loss.backward()
        head_x, head_y = io["lm_head"]
        head_peff = p_eff(head_x.flatten(0, 1).double(), head_y.grad.flatten(0, 1).double())
        opt.step()
        done += 1
        rel = {}
        with torch.no_grad():
            for n, m in mods.items():
                x, y0 = io[n]
                after = {p: getattr(m, p).detach() for p in before[n]}
                y0, y1 = own_output(m, x, before[n]), own_output(m, x, after)
                r = ((y1 - y0).pow(2).mean().sqrt() / y0.pow(2).mean().sqrt()).item()
                rel.setdefault(group_of(n + ".weight", m.weight), []).append(r)
        out[target] = ({g: float(np.exp(np.mean(np.log(v)))) for g, v in rel.items()}, head_peff)
    return out


def main():
    for width in (128, 512):
        for steps, (rel, peff) in probe(width).items():
            n = width
            predicted_head = -0.5 * math.log2(1 + (2 / math.pi) * n / peff)
            print(f"width {width} after {steps:3d} steps: " + "  ".join(
                f"{g} {r:.4f} (x2^{math.log2(rel['hidden'] / r):+.2f})" for g, r in rel.items()) +
                f"   head P_eff {peff:.1f} -> Stein head constant 2^{predicted_head:+.2f}", flush=True)


if __name__ == "__main__":
    main()
