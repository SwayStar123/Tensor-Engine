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
from tensor_engine.tp.finite import _Ones, rms
from tensor_engine.tp.program import LimitModel
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from experiments._context import default_dtype
from experiments.damping_observation import DampingHistory
from experiments.preregistration import analysis_label
from tests.tp_models import attention_graph, unit

OPTS = {"sgd": SGD, "adam": ADAM}
LR = {"sgd": 0.5, "adam": 0.02}
BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
REGISTERED_CONFIGURATION = {
    "optimizer": "adam",
    "naive": False,
    "eps": 1.0,
    "steps": 4,
    "seeds": 10,
    "ratios": [1, 2, 4, 8, 16, 32, 64],
}
REGISTERED = {
    "statistic": "sqrt(mean(v_hat)) / eps",
    "boundary": 1.0,
    "below": "epsilon",
    "above": "gradient",
    "equal": "boundary",
}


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


def finite_run(graph, derivation, rules, optimizer, ratio, seed, steps, lr, eps, tokens, targets):
    observer = DampingHistory() if optimizer == ADAM else None
    torch.manual_seed(seed)
    model = GraphModel(graph, derivation, rules, Shape(BASE, _Ones({"width": float(ratio)}), {}))
    opt = EngineOptimizer(param_groups(model, lr, eps, optimizer=optimizer), betas=(0.9, 0.99), momentum=0.95)
    if observer is not None:
        opt.register_step_post_hook(observer)
    values = []
    for step in range(steps + 1):
        logits, record = model(tokens, record=True)
        values.append({(name, i): x.detach().clone() for name, tensors in record.items()
                       for i, x in enumerate(tensors)})
        if step == steps:
            break
        opt.zero_grad()
        loss_fn(logits, targets).backward()
        opt.step()
    return {"scores": score_stats(values, steps),
            "damping": {} if observer is None else observer.history}


@default_dtype(torch.float64)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--opt", default="sgd", choices=list(OPTS))
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--eps", type=float, default=1.0, help="base epsilon of Adam (the engine's rules scale it per parameter)")
    ap.add_argument("--limit", action="store_true", help="also run the infinite-width limit (slow)")
    args = ap.parse_args(argv)
    configuration = {"optimizer": args.opt, "naive": args.naive, "eps": args.eps,
                     "steps": args.steps, "seeds": args.seeds, "ratios": args.ratios}
    analysis = analysis_label(configuration, REGISTERED_CONFIGURATION)
    g = unit(lambda: attention_graph(scale_heads=False), "scores")()
    o, d, rules = rules_for(args.opt, g, args.naive)
    for k in ("W_q", "W_k"):
        print(f"{k}: lr {rules[k].lr}, init {rules[k].init_std}, multiplier {rules[k].multiplier}")
    tokens, targets = data()
    steps = args.steps
    table = {}
    for r in args.ratios:
        runs = []
        for s in range(args.seeds):
            runs.append(finite_run(g, d, rules, o, r, s, steps, LR[args.opt], args.eps, tokens, targets))
        table[r] = runs
    print(f"\nscores: RMS at steps 0..{steps} | RMS of the change since init at steps 1..{steps} (mean over {args.seeds} seeds)")
    for r, runs in table.items():
        a = np.array([run["scores"] for run in runs])
        m, sd = a.mean(0), a.std(0)
        print(f"  r={r:<5g} RMS " + " ".join(f"{x:7.3f}" for x in m[:steps + 1]) + "  |  change " +
              " ".join(f"{x:7.4f}+-{y:.4f}" for x, y in zip(m[steps + 1:2 * steps + 1], sd[steps + 1:2 * steps + 1]))
              + "  |  increment " + " ".join(f"{x:7.4f}" for x in m[2 * steps + 1:]))
    rs = np.array(list(table))
    print("\nslope d log(change) / d log r between the first and last width, per step:")
    for t in range(steps):
        ch = np.array([np.array([run["scores"] for run in table[r]]).mean(0)[steps + 1 + t] for r in rs])
        slope = np.log(ch[-1] / ch[0]) / np.log(rs[-1] / rs[0]) if len(rs) > 1 else float("nan")
        print(f"  step {t + 1}: {slope:+.3f}   (values {np.round(ch, 4).tolist()})")
    if args.opt == "adam":
        os.makedirs("results", exist_ok=True)
        tag = (f"r{args.ratios[0]:g}-{args.ratios[-1]:g}_k{steps}_s{args.seeds}_eps{args.eps:g}" +
               ("_naive" if args.naive else ""))
        with open(f"results/unit_scores_widths_adam_{tag}.json", "w") as f:
            json.dump({"analysis": analysis, "configuration": configuration,
                       "registered": REGISTERED if analysis == "confirmatory" else {},
                       "runs": {str(r): runs for r, runs in table.items()}}, f)
    if analysis == "exploratory":
        print("\n== exploratory configuration; registered classifications not evaluated")
    else:
        print("\n== confirmatory configuration; registered classifications saved")
    if args.limit:
        lim = LimitModel(g, d, rules, o, BASE, {}, base_lr=LR[args.opt], virtual=128, sample=512, seed=0).train(
            tokens, targets, steps)
        r = rs[-1]
        s0 = lim.values[0][("scores", 0)]
        print(f"\nlimit (r = {r:g}): RMS of the change " + " ".join(
            f"{(lim.values[t][('scores', 0)] - s0).value_rms(r):.4f}" for t in range(1, steps + 1)))


if __name__ == "__main__":
    main()
