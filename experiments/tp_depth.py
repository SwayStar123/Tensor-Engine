"""Depth exponents in the infinite-width limit: a coordinate check over depth with no width noise.

Trains `deep_transformer` in the Tensor Programs limit (width -> infinity at fixed depth) at L = 1, 2, 4,
8, 16 blocks under the engine's rules through four updates, and fits the log-log slope over L of every tensor's per-step change
(block tensors averaged over layers) and of every parameter's update size. Compares with the engine's
depth exponents. Also runs the engine with an imposed alpha = 1/2 branch multiplier (Depth-muP) for
contrast. Validation only.

    python -m experiments.tp_depth --opt adam
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from tensor_engine import ADAM, SGD, Mono, derive_for, parameterize
from tensor_engine.tp.compare import by_tensor, lead_over_layers
from tensor_engine.tp.program import LimitModel
from tests.models import deep_transformer

BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
OPTS = {"sgd": (SGD, 0.5), "adam": (ADAM, 0.02)}
SHOW = ["stream", "W_o", "W_down", "res_attn", "res_mlp", "ln_f", "unembed", "q_norm", "act"]


def depth_exp(m) -> float | None:
    if m is None:
        return None
    terms = getattr(m, "terms", None)
    if terms is not None:     # an envelope: its dominant term as L grows
        return float(min(t.get("depth") for t in terms))
    return float(m.get("depth"))


def run(opt_name: str, alpha: str | None, depths, steps: int, virtual: int, sample: int, seed: int):
    opt, lr = OPTS[opt_name]
    graph = deep_transformer(branch_scale=None if alpha is None else Mono.of(depth=f"-{alpha}"))
    d = derive_for(graph, opt, init_independent_of=("depth",))
    rules = parameterize(d, opt)
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 16, (2, 4), generator=gen)
    targets = torch.randint(0, 16, (2, 4), generator=gen)
    data = {}
    for L in depths:
        tr = LimitModel(graph, d, rules, opt, BASE, {"stream": 1}, {"depth": float(L)}, base_lr=lr, virtual=virtual,
                        sample=sample, seed=seed).train(tokens, targets, steps)
        row = {}
        cur = by_tensor(tr.values[steps])
        prev = by_tensor(tr.values[steps - 1])
        for name in cur:
            e, c = lead_over_layers([b - a for a, b in zip(prev[name], cur[name])])
            row[name] = (e, c)
        data[L] = row
    return d, data


def slopes(data: dict, depths) -> dict:
    out = {}
    x = np.log(np.array(depths, dtype=float))
    for name in data[depths[0]]:
        vals = [data[L].get(name, (None, 0.0)) for L in depths]
        if any(e is None or e != 0 or c <= 0 for e, c in vals):
            continue
        out[name] = float(np.polyfit(x, np.log([c for _, c in vals]), 1)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default="adam", choices=list(OPTS))
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--virtual", type=int, default=64)
    ap.add_argument("--sample", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for alpha in (None, "1/2"):
        d, data = run(args.opt, alpha, args.depths, args.steps, args.virtual, args.sample, args.seed)
        label = "engine-derived residual multiplier" if alpha is None else "imposed alpha = 1/2"
        print(f"\n{args.opt}, {label} ({d.factors.get('res_attn')}): per-step change at step {args.steps} "
              "in the infinite-width limit")
        print(f"{'tensor':10s} " + " ".join(f"L={L:<6d}" for L in args.depths) + "  slope  engine")
        sl = slopes(data, args.depths)
        for name in SHOW:
            if name not in sl:
                continue
            vals = " ".join(f"{data[L][name][1]:8.4f}" for L in args.depths)
            eng = depth_exp(d.delta.get(name))
            print(f"{name:10s} {vals}  {sl[name]:+.2f}  {eng if eng is not None else '-':+}")


if __name__ == "__main__":
    main()
