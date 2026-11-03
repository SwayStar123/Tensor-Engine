"""Coordinate check for HDiT with independent level widths (validation).

Varies ``width_outer`` (encoder/decoder levels) with ``width_mid`` fixed, then ``width_mid`` with
``width_outer`` fixed, training a few Adam steps under the engine's two-axis rules or standard
PyTorch parameterisation, and reports the slope of each module's RMS output change against the
varied width. Flat means the rules transfer along that axis.

    python -m experiments.coord_check_axes
"""
from __future__ import annotations

import math

import numpy as np
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.hdit import HDiT
from experiments.lr_transfer import hdit_task

BASE = {"width_outer": 32, "width_mid": 64}
VALUES = [32, 64, 128, 256]


def changes(task, traced, rules, widths, lr, steps, param, seed=0):
    torch.manual_seed(seed)
    model = HDiT(**widths).cuda()
    if param == "engine":
        traced.init_(model, rules, widths)
        opt = torch.optim.Adam(traced.param_groups(model, rules, widths, lr, base_eps=1e-12,
                                                   base_betas=(0.9, 0.99)), betas=(0.9, 0.99))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-12)
    outputs = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: outputs.__setitem__(name, out.detach()))
             for name, m in model.named_modules() if len(list(m.children())) == 0 and name]
    probe, _ = task.batch(np.random.default_rng(7), True)
    with torch.no_grad():
        model(*probe)
    before = dict(outputs)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        inputs, target = task.batch(rng, False)
        loss = task.loss(model(*inputs), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        model(*probe)
    for h in hooks:
        h.remove()
    return {k: (outputs[k] - before[k]).pow(2).mean().sqrt().item() for k in before}


def main():
    task = hdit_task(10)
    traced = trace(HDiT, task.example, None, task.layouts, axes={a: (v, 2 * v) for a, v in BASE.items()})
    derivation = derive(traced.graph)
    assert not derivation.issues, derivation.issues
    rules = parameterize(derivation, ADAM)
    for param in ("engine", "standard"):
        for axis in BASE:
            other = [a for a in BASE if a != axis][0]
            rows = {v: changes(task, traced, rules, {axis: v, other: BASE[other]}, 2 ** -8, 10, param) for v in VALUES}
            slopes = {k: math.log(rows[VALUES[-1]][k] / rows[VALUES[0]][k]) / math.log(VALUES[-1] / VALUES[0])
                      for k in rows[VALUES[0]] if rows[VALUES[0]][k] > 0 and rows[VALUES[-1]][k] > 0}
            worst = sorted(slopes.items(), key=lambda kv: -abs(kv[1]))[:4]
            print(f"{param:8s} vary {axis:11s} ({other}={BASE[other]}): median slope {np.median(list(slopes.values())):+.2f}  "
                  f"largest: " + ", ".join(f"{k} {s:+.2f}" for k, s in worst), flush=True)


if __name__ == "__main__":
    main()
