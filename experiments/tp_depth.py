"""Depth exponents in the infinite-width limit: a coordinate check over depth with no width noise.

Trains `deep_transformer` in the Tensor Programs limit (width -> infinity at fixed depth) at L = 1, 2, 4,
8 blocks under the engine's rules, and fits the log-log slope over L of every order-0 tensor's per-step change
(block tensors: RMS over layers, and at the last layer, a fixed relative depth) against the engine's depth exponent.
Also runs the engine with an imposed alpha = 1/2 branch multiplier (Depth-muP) for contrast. Validation only.

Read the slopes with `Trace.fill` (printed) small, and mind that the RMS over layers of a coherently accumulating
stream drifts with L at small depth (findings 2026-10-13 'Four-step TP depth slopes were a particle artifact and a
layer-average transient'). ``--seeds`` > 1 adds a p-value per slope against the engine's exponent (depth labels
permuted within each seed); ``--finite R`` runs the executed network (`tp.finite`) at width ratio R instead;
``--batch`` sets the sequences per step (each adds columns to the Gaussian bases, so fill).

    python -m experiments.tp_depth --opt adam
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, Mono, derive_for, parameterize
from tensor_engine.tp.compare import by_tensor, lead_over_layers, width_exp
from tensor_engine.tp.finite import finite_trace, rms
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.program import LimitModel
from tensor_engine.model_zoo.models import deep_transformer

BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
OPTS = {"sgd": (SGD, 0.5), "adam": (ADAM, 0.02)}
SHOW = ["stream", "W_o", "W_down", "res_attn", "res_mlp", "ln_f", "unembed", "q_norm", "act"]
READINGS = ("mean", "last")
PERMUTATIONS = 10000


def depth_exp(m) -> float | None:
    if m is None:
        return None
    terms = getattr(m, "terms", None)
    if terms is not None:     # an envelope: its dominant term as L grows
        return float(min(t.get("depth") for t in terms))
    return float(m.get("depth"))


class Reading(NamedTuple):
    mean: float       # RMS over layers
    last: float       # RMS at the last layer
    layers: int


def run(opt_name: str, alpha: str | None, depths, steps: int, virtual: int, sample: int, seed: int,
        finite: float | None = None, batch: int = 2):
    """Per depth: {tensor: Reading} of the order-0 change made by update ``steps``, and the run's `Trace.fill` (None at
    finite width, where the tensors read are those the engine puts at width order 0)."""
    opt, lr = OPTS[opt_name]
    opt = opt.with_base(eps=BASE_EPS)        # `limit_reference`'s eps, run by both paths
    graph = deep_transformer(branch_scale=None if alpha is None else Mono.of(depth=f"-{alpha}"))
    d = derive_for(graph, opt, init_independent_of=("depth",))
    rules = parameterize(d, opt)
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 16, (batch, 4), generator=gen)
    targets = torch.randint(0, 16, (batch, 4), generator=gen)
    data, fills = {}, {}
    for L in depths:
        if finite is None:
            tr = LimitModel(graph, d, rules, opt, BASE, {"stream": 1}, {"depth": float(L)}, base_lr=lr,
                            virtual=virtual, sample=sample, seed=seed).train(tokens, targets, steps)
            values, fills[L] = tr.values, tr.fill
        else:
            values = finite_trace(graph, d, rules, opt, BASE, {"width": finite, "depth": float(L)}, tokens, targets,
                                  steps, base_depth={"stream": 1}, base_lr=lr, seed=seed)["values"]
            fills[L] = None
        cur, prev = by_tensor(values[steps]), by_tensor(values[steps - 1])
        row = {}
        for name in cur:
            changes = [b - a for a, b in zip(prev[name], cur[name])]
            if finite is not None:
                if width_exp(d.delta.get(name)) == 0:
                    row[name] = Reading(float(np.sqrt(np.mean([rms(x) ** 2 for x in changes]))), rms(changes[-1]),
                                        len(changes))
                continue
            e, c = lead_over_layers(changes)
            if e == 0:
                last = changes[-1].coef(0)
                row[name] = Reading(c, 0.0 if last is None else last.double().pow(2).mean().sqrt().item(), len(changes))
        data[L] = row
    return d, data, fills


def slopes(runs: list, depths, expected: dict) -> dict:
    """{(tensor, reading): (pooled slope or None for one depth, p-value or None)} over ``runs`` (one data dict per
    seed) for the tensors with a positive reading at every depth and seed. The p-value tests the slope
    ``expected[tensor]``: the depth labels are permuted within each seed against the residuals about it (approximate:
    residuals are larger at small L)."""
    out = {}
    x = np.log(np.array(depths, dtype=float))
    rng = np.random.default_rng(0)
    for name, slope in expected.items():
        cells = [[data[L].get(name) for L in depths] for data in runs]
        if any(r is None or r.mean <= 0 or r.last <= 0 for rs in cells for r in rs):
            continue
        for reading in READINGS:
            y = np.log([[getattr(r, reading) for r in rs] for rs in cells])
            xs = np.tile(x, len(runs))
            pooled = float(np.polyfit(xs, y.ravel(), 1)[0]) if len(depths) > 1 else None
            p = None
            if pooled is not None and len(runs) > 1:
                resid = (y - slope * x).ravel()
                obs = abs(pooled - slope)
                null = [abs(np.polyfit(np.concatenate([rng.permutation(x) for _ in runs]), resid, 1)[0])
                        for _ in range(PERMUTATIONS)]
                p = (1 + sum(v >= obs for v in null)) / (1 + PERMUTATIONS)
            out[(name, reading)] = (pooled, p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default="adam", choices=list(OPTS))
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--virtual", type=int, default=64)
    ap.add_argument("--sample", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--finite", type=float, default=None)
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    where = "in the infinite-width limit" if args.finite is None else f"at width ratio {args.finite:g}"
    for alpha in (None, "1/2"):
        results = [run(args.opt, alpha, args.depths, args.steps, args.virtual, args.sample, args.seed + s, args.finite,
                       args.batch) for s in range(args.seeds)]
        d, _, fills = results[0]
        runs = [r[1] for r in results]
        label = "engine-derived residual multiplier" if alpha is None else "imposed alpha = 1/2"
        print(f"\n{args.opt}, {label} ({d.factors.get('res_attn')}): per-step change at step {args.steps} {where}, "
              f"mean over {args.seeds} seed(s) from {args.seed}")
        if args.finite is None:
            print("fill: " + " ".join(f"L={L} {fills[L]:.2f}" for L in args.depths))
        print(f"{'tensor':10s} {'read':4s} " + " ".join(f"L={L:<6d}" for L in args.depths) + "  slope  p      engine")
        expected = {name: depth_exp(d.delta.get(name)) for name in SHOW if d.delta.get(name) is not None}
        sl = slopes(runs, args.depths, expected)
        for name in SHOW:
            for reading in READINGS:
                if (name, reading) not in sl or reading == "last" and runs[0][args.depths[-1]][name].layers == 1:
                    continue
                pooled, p = sl[(name, reading)]
                vals = " ".join(f"{np.mean([getattr(r[L][name], reading) for r in runs]):8.4f}" for L in args.depths)
                print(f"{name:10s} {reading:4s} {vals}  {'-' if pooled is None else f'{pooled:+.2f}':5s}  "
                      f"{'-' if p is None else f'{p:.3f}':5s}  {expected[name]:+}")


if __name__ == "__main__":
    main()
