"""The `unit_scores` puzzle (docs/todo.md P0.5): independent Q/K, head_dim growing, scores required to be unit at init.

Question: the limit seemed to say the scores grow ~ r^(1/2) at step 2, while finite width showed no growth up to r = 64.
This script measures, at finite width (float64, `GraphModel` + `EngineOptimizer` with the engine's own rules) and in the
infinite-width limit (`tensor_engine.tp.LimitModel`), the RMS of the scores and of their change since init, at every step,
for a ladder of width ratios r and several seeds, and fits the slope of log RMS(change) against log r.

    python -m experiments.unit_scores_widths                    # SGD (lr 0.5), the engine's rules
    python -m experiments.unit_scores_widths --opt adam
    python -m experiments.unit_scores_widths --naive            # W_q, W_k keep the lr of the NON-unit graph (the muP lr)
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.tp.finite import finite_trace, rms
from tensor_engine.tp.program import LimitModel
from experiments._context import default_dtype
from experiments.damping_observation import DampingObserver, damping_history_json, validate_damping_history
from tests.tp_models import attention_graph, unit

OPTS = {"sgd": SGD, "adam": ADAM}
LR = {"sgd": 0.5, "adam": 0.02}
BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}


def data():
    gen = torch.Generator().manual_seed(0)
    return torch.randint(0, 16, (2, 4), generator=gen), torch.randint(0, 16, (2, 4), generator=gen)


def rules_for(opt, graph, naive: bool):
    o = OPTS[opt]
    d = derive_for(graph, o, init_independent_of=("depth",))
    rules = parameterize(d, o)
    if naive:
        # transport the NON-unit graph's lr for W_q, W_k (the muP lr) to the unit graph
        plain = attention_graph(scale_heads=False)
        dp = derive_for(plain, o, init_independent_of=("depth",))
        rp = parameterize(dp, o)
        rules = dict(rules)
        for k in ("W_q", "W_k"):
            rules[k] = rules[k].__class__(**{**rules[k].__dict__, "lr": rp[k].lr})
    return o, d, rules


def score_stats(values, steps):
    """RMS of the scores at steps 0..steps, of their change since init at steps 1..steps, and of the per-step increments
    (the quantity `tensor_engine.tp.compare` calls `delta`) at steps 1..steps."""
    s0 = values[0][("scores", 0)]
    return ([rms(values[t][("scores", 0)]) for t in range(steps + 1)] +
            [rms(values[t][("scores", 0)] - s0) for t in range(1, steps + 1)] +
            [rms(values[t][("scores", 0)] - values[t - 1][("scores", 0)]) for t in range(1, steps + 1)])


@default_dtype(torch.float64)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default="sgd", choices=list(OPTS))
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--eps", type=float, default=1.0, help="base epsilon of Adam (the engine's rules scale it per parameter)")
    ap.add_argument("--limit", action="store_true", help="also run the infinite-width limit (slow)")
    args = ap.parse_args()
    g = unit(lambda: attention_graph(scale_heads=False), "scores")()
    o, d, rules = rules_for(args.opt, g, args.naive)
    for k in ("W_q", "W_k"):
        print(f"{k}: lr {rules[k].lr}, init {rules[k].init_std}, multiplier {rules[k].multiplier}")
    tokens, targets = data()
    steps = args.steps
    table, damping_histories = {}, {}
    for r in args.ratios:
        runs = []
        histories = []
        for s in range(args.seeds):
            observer = DampingObserver() if args.opt == "adam" else None
            f = finite_trace(g, d, rules, o, BASE, {"width": float(r)}, tokens, targets, steps, base_lr=LR[args.opt],
                             base_eps=args.eps, seed=s, step_hook=None if observer is None else observer.sample)
            if observer is not None:
                validate_damping_history(f["step_observations"], f["group_names"], steps)
                histories.append(damping_history_json(f["step_observations"]))
            runs.append(score_stats(f["values"], steps))
        table[r] = np.array(runs)
        if histories:
            damping_histories[str(r)] = histories
    if damping_histories:
        os.makedirs("results", exist_ok=True)
        with open("results/unit_scores_widths_damping.json", "w") as f:
            json.dump({"ratios": args.ratios, "steps": steps, "damping_history": damping_histories}, f)
    print(f"\nscores: RMS at steps 0..{steps} | RMS of the change since init at steps 1..{steps} (mean over {args.seeds} seeds)")
    for r, a in table.items():
        m, sd = a.mean(0), a.std(0)
        print(f"  r={r:<5g} RMS " + " ".join(f"{x:7.3f}" for x in m[:steps + 1]) + "  |  change " +
              " ".join(f"{x:7.4f}+-{y:.4f}" for x, y in zip(m[steps + 1:2 * steps + 1], sd[steps + 1:2 * steps + 1]))
              + "  |  increment " + " ".join(f"{x:7.4f}" for x in m[2 * steps + 1:]))
    rs = np.array(list(table))
    print("\nslope d log(change) / d log r between the first and last width, per step:")
    for t in range(steps):
        ch = np.array([table[r].mean(0)[steps + 1 + t] for r in rs])
        print(f"  step {t + 1}: {np.log(ch[-1] / ch[0]) / np.log(rs[-1] / rs[0]):+.3f}   (values {np.round(ch, 4).tolist()})")
    if args.limit:
        lim = LimitModel(g, d, rules, o, BASE, {}, base_lr=LR[args.opt], virtual=128, sample=512, seed=0).train(
            tokens, targets, steps)
        r = rs[-1]
        s0 = lim.values[0][("scores", 0)]
        print(f"\nlimit (r = {r:g}): RMS of the change " + " ".join(
            f"{(lim.values[t][('scores', 0)] - s0).value_rms(r):.4f}" for t in range(1, steps + 1)))


if __name__ == "__main__":
    main()
