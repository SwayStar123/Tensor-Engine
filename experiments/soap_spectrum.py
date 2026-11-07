"""Does the spectrum of SOAP's statistics explain its spread exponent? (diagnostic)

`calculus.Rotated(spread=s)` models SOAP's drift: a step's rotated gradient spreads over fan^s
coordinates per side (s ~ 0.5-0.65 measured, docs/findings.md). If the gradient covariance has a
power-law spectrum, the number of eigen-directions carrying the gradient grows as a power of width.
This trains SOAP with Adam's rules (near-optimal at every width) and prints, for the hidden matrices,
the participation ratio PR = (tr S)^2 / tr(S^2) of the EMA statistics S = L (left) and R (right),
and of the current gradient's energy over the eigenbasis, PR_g = (sum e)^2 / sum e^2 with e the
squared rotated entries summed over the other side. Slope of log PR vs log width ~ s if the spectrum
is the mechanism.

    python -m experiments.soap_spectrum
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.geometry_presets import BASE, batch, data
from experiments.update_gain import TUNED_128, build
from tensor_engine.torch_model import loss_fn


def participation(x: torch.Tensor) -> float:
    return float(x.sum() ** 2 / (x ** 2).sum())


def run(width: float, steps: int, split, seed: int = 0):
    kind = "soap@adam"
    base_lr = 2 ** TUNED_128[kind]
    model, opt, hidden = build(kind, width, base_lr, seed)
    rng = np.random.default_rng(seed)
    warmup = max(1, steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        tokens, targets = batch(split, rng, False)
        opt.zero_grad()
        loss_fn(model(tokens)[0], targets).backward()
        opt.step()
    tokens, targets = batch(split, np.random.default_rng(999), True)
    opt.zero_grad()
    loss_fn(model(tokens)[0], targets).backward()
    out = {"L": [], "R": [], "g_left": [], "g_right": []}
    for group in opt.param_groups:
        if group["name"] not in hidden:
            continue
        p = group["params"][0]
        state = opt.state[p]
        g = p.grad.reshape(state["L"].shape[0], -1)
        out["L"].append(participation(torch.linalg.eigvalsh(state["L"]).clamp_min(0)))
        out["R"].append(participation(torch.linalg.eigvalsh(state["R"]).clamp_min(0)))
        rotated = state["QL"].T @ g @ state["QR"]
        out["g_left"].append(participation((rotated ** 2).sum(1)))
        out["g_right"].append(participation((rotated ** 2).sum(0)))
    return {k: float(np.exp(np.mean(np.log(v)))) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="2,4,8")
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    split = data()
    widths = [float(x) for x in args.widths.split(",")]
    results = [run(w, args.steps, split) for w in widths]
    print(f"SOAP (Adam's rules), hidden matrices, geometric-mean participation ratio after {args.steps} steps")
    print("quantity  " + "  ".join(f"PR @{int(BASE['d_model'] * w):<5d}" for w in widths) + "   slope (log PR / log width)")
    for k in results[0]:
        values = [r[k] for r in results]
        slope = np.polyfit(np.log(widths), np.log(values), 1)[0]
        print(f"{k:8s}  " + "  ".join(f"{v:9.1f}" for v in values) + f"   {slope:+.2f}", flush=True)


if __name__ == "__main__":
    main()
