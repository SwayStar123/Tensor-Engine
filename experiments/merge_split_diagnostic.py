"""Merge / split diagnostic: HDiT with independent level widths under the engine's Adam rules (validation, CPU).

Per term of each cross-level layer's output change, Wt xt - W0 x0 = dW x0 + W0 dx + dW dx (on a fixed probe batch),
plus its init output W0 x0, the coherence of W0 dx (kappa = rms(W0 dx) / (rms(W0) sqrt(fan_in) rms(dx)): 1 for a dx
independent of W0, CLT; larger where dx was built through W0^T), the part of the outer stream's gradient that
reaches it through merge rather than the skip, and split's lerp output change. Synthetic diffusion task (smooth random
images, `hdit_task`'s noise law); widths vary one axis at a time, and both together on the diagonal width_mid =
2 width_outer under the two-axis rules and under the rules traced along the diagonal as one axis.

Prediction (written before any run, at a313b74, whose two-axis inits were the product of the per-axis ones; measured
outcome and the fix: docs/findings_log.md 2026-10-31):
- Along width_outer (width_mid fixed) merge is a readout of the outer level (init and lr ~ 1/width_outer) and split
  an input layer of it (width_outer-independent). Asymptotically flat: merge dW x0, the built part of merge W0 dx,
  split W0 dx and split dW dx. Finite-width pieces with slope -1/2: merge W0 x0 (exactly), the CLT part of merge
  W0 dx, and split dW x0 (split's input at init is merge's init output). So merge's total change has a slope in
  (-1/2, 0) that flattens with width (kappa growing ~ width_outer^1/2 once the built part dominates); a constant
  slope near -0.4 with a flat kappa ~ 1 would mean the built part never arrives (the readout init is not needed).
  The merge-path share of the outer stream's gradient is flat.
- Along width_mid (width_outer fixed) the mirror image: merge an input layer (all terms flat), split a readout
  (dW x0 flat; W0 x0 slope -1/2; W0 dx between -1/2 and 0); the merge-path gradient share falls as width_mid^-1/2.
- On the diagonal both rule sets have the same lrs (Adam's 1/fan_in); the two-axis inits are the product of the
  per-axis ones, ~1/width, below the one-axis derivation's width^-1/2 (the maximal stable init is a min over the two
  axes, which a product of monomials cannot express): merge's init output W0 x0 then falls as width^-1/2 under the
  two-axis rules and is flat under the one-axis ones; the changes are flat under both. (Since the fix the engine's
  two-axis inits are that min, so its two-axis rules on the diagonal are the one-axis ones.)

    python -m experiments.merge_split_diagnostic            # every sweep, 3 seeds
    python -m experiments.merge_split_diagnostic --quick    # smoke run
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, derive, parameterize, trace
from tensor_engine.model_zoo.hdit import HDiT

LAYOUTS = {"x": "BCHW", "c_noise": "BF"}
BASE = {"width_outer": 32, "width_mid": 64}
LR, BETAS, EPS = 2 ** -8, (0.9, 0.99), 1e-12
QUANTITIES = ("merge W0x0", "merge dW.x0", "merge W0.dx", "merge dW.dx", "merge total", "merge kappa",
              "split W0x0", "split dW.x0", "split W0.dx", "split dW.dx", "split total", "split kappa",
              "lerp total", "merge grad share")


def example(_):
    return torch.randn(2, 3, 32, 32), torch.randn(2, 1)


def batch(generator, size):
    """Smooth random images (8x8 Gaussian fields, bilinear upsampled), noised as in `lr_transfer.hdit_task`."""
    x0 = F.interpolate(torch.randn(size, 3, 8, 8, generator=generator), size=32, mode="bilinear", align_corners=False)
    x0 = x0 / x0.std()
    sigma = torch.exp(-1.2 + 1.2 * torch.randn(size, 1, generator=generator))
    eps = torch.randn(x0.shape, generator=generator)
    noisy = (x0 + sigma[:, :, None, None] * eps) / torch.sqrt(1 + sigma[:, :, None, None] ** 2)
    return (noisy, torch.log(sigma) / 4), eps


def rms(t):
    return t.pow(2).mean().sqrt().item()


class Probe:
    """Records merge's and split's projection inputs, split's lerp output, and the two paths of the outer gradient."""

    def __init__(self, model):
        self.inputs, self.grads = {}, {}
        self.handles = [
            model.merge.proj.register_forward_pre_hook(lambda m, a: self.inputs.__setitem__("merge", a[0].detach())),
            model.split.proj.register_forward_pre_hook(lambda m, a: self.inputs.__setitem__("split", a[0].detach())),
            model.split.register_forward_hook(lambda m, a, out: self.inputs.__setitem__("lerp", out.detach())),
            model.merge.register_forward_pre_hook(lambda m, a: (self.tap("merge", a[0]),)),
            model.split.register_forward_pre_hook(lambda m, a: (a[0], self.tap("skip", a[1]))),
        ]

    def tap(self, name, x):
        """A copy of the outer stream for one consumer, so each path's gradient is seen alone."""
        if not x.requires_grad:
            return x
        x = x.view_as(x)
        x.register_hook(lambda g: self.grads.__setitem__(name, g.detach()))
        return x


def run(builder, rules_of, scale, seed, steps, record):
    """Train ``steps`` Adam steps under the engine rules at ``scale``; the per-term changes at each step in ``record``."""
    traced, rules = rules_of
    torch.manual_seed(seed)
    model = builder(**scale)
    traced.init_(model, rules, scale)
    opt = torch.optim.Adam(traced.param_groups(model, rules, scale, LR, base_eps=EPS, base_betas=BETAS), betas=BETAS)
    probe_batch, _ = batch(torch.Generator().manual_seed(1000), 16)
    data = torch.Generator().manual_seed(seed)
    probe = Probe(model)
    layers = {"merge": model.merge.proj, "split": model.split.proj}
    with torch.no_grad():
        model(*probe_batch)
    x0 = {k: probe.inputs[k] for k in ("merge", "split", "lerp")}
    w0 = {k: m.weight.detach().clone() for k, m in layers.items()}
    shares, out = [], {}
    for step in range(1, steps + 1):
        inputs, target = batch(data, 16)
        loss = F.mse_loss(model(*inputs), target)
        opt.zero_grad()
        loss.backward()
        merge_path, total = probe.grads["merge"], probe.grads["merge"] + probe.grads["skip"]
        if total.any():              # the first step's is zero: only the zero-initialised patch_out has a gradient
            shares.append(rms(merge_path) / rms(total))
        opt.step()
        if step not in record:
            continue
        with torch.no_grad():
            model(*probe_batch)
        row = {"merge grad share": float(np.mean(shares)), "lerp total": rms(probe.inputs["lerp"] - x0["lerp"])}
        for k, layer in layers.items():
            w, x, dx = w0[k], x0[k], probe.inputs[k] - x0[k]
            dw = layer.weight.detach() - w
            row[f"{k} W0x0"] = rms(F.linear(x, w))
            row[f"{k} dW.x0"] = rms(F.linear(x, dw))
            row[f"{k} W0.dx"] = rms(F.linear(dx, w))
            row[f"{k} dW.dx"] = rms(F.linear(dx, dw))
            row[f"{k} total"] = rms(F.linear(x + dx, w + dw) - F.linear(x, w))
            row[f"{k} kappa"] = row[f"{k} W0.dx"] / (rms(w) * math.sqrt(w.shape[1]) * rms(dx))
        out[step] = row
    for h in probe.handles:
        h.remove()
    return out


def rules_for(builder, axes):
    traced = trace(builder, example, None, LAYOUTS, axes=axes, check=False)   # check=False: see tests/test_hdit.py
    derivation = derive(traced.graph)
    assert not derivation.issues, derivation.issues
    return traced, parameterize(derivation, ADAM)


def sweep(label, builder, rules, points, axis, seeds, steps, record):
    """Each quantity at each point (geometric mean over seeds) and its local slopes in log(axis)."""
    runs = {p: [run(builder, rules, scale, seed, steps, record) for seed in range(seeds)] for p, scale in points}
    widths = [p for p, _ in points]
    print(f"\n== {label}: vary {axis} {widths}, {seeds} seeds, steps {sorted(record)}")
    for step in sorted(record):
        print(f"-- step {step}")
        print(f"{'':18s}" + "".join(f"{w:>10d}" for w in widths) + "   local slopes (seed range of the last)")
        for q in QUANTITIES:
            logs = np.log([[r[step][q] for r in runs[w]] for w in widths])      # (width, seed)
            dlog = np.diff(logs, axis=0) / np.diff(np.log(widths))[:, None]
            values = "".join(f"{math.exp(v):10.4f}" for v in logs.mean(1))
            slopes = " ".join(f"{s:+.2f}" for s in dlog.mean(1))
            print(f"{q:18s}{values}   {slopes} [{dlog[-1].min():+.2f}, {dlog[-1].max():+.2f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    seeds, steps = (1, 4) if args.quick else (3, 30)
    record = {2, steps} if args.quick else {3, 10, 30}
    outer = [32, 64, 128] if args.quick else [32, 64, 128, 256, 512, 1024]
    mid = [64, 128] if args.quick else [64, 128, 256, 512, 1024, 2048]
    two_axis = rules_for(HDiT, {a: (v, 2 * v) for a, v in BASE.items()})
    sweep("two-axis rules", HDiT, two_axis, [(w, {"width_outer": w, "width_mid": BASE["width_mid"]}) for w in outer],
          "width_outer", seeds, steps, record)
    sweep("two-axis rules", HDiT, two_axis, [(w, {"width_outer": BASE["width_outer"], "width_mid": w}) for w in mid],
          "width_mid", seeds, steps, record)
    diagonal = [32, 64, 128] if args.quick else [32, 64, 128, 256, 512]
    sweep("two-axis rules on the diagonal", HDiT, two_axis,
          [(w, {"width_outer": w, "width_mid": 2 * w}) for w in diagonal], "width_outer", seeds, steps, record)

    def one(s):
        return HDiT(width_outer=s, width_mid=2 * s)
    sweep("one-axis rules on the diagonal", lambda s: one(s), rules_for(one, {"s": (32, 64)}),
          [(w, {"s": w}) for w in diagonal], "width_outer", seeds, steps, record)


if __name__ == "__main__":
    main()
