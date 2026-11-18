"""Validate the Tensor Programs limit calculator: finite-width runs converge to the computed limit.

For a graph x optimizer, trains `LimitModel` (infinite width, a few Monte Carlo seeds) and
`GraphModel` at increasing width ratios r (a few init seeds) on the same fixed batch, and compares
for every tensor (block tensors per layer) the RMS of its value and of its change since init after
each step. The limit predicts RMS(r) ~ sum_e r^e Z_e; the relative error should shrink as r grows
(~ r^-1/2 from fluctuations). Validation of the calculator only; nothing here feeds the engine.

    python -m experiments.tp_convergence --graph mlp --opt adam
    python -m experiments.tp_convergence --graph transformer --opt adam --ratios 1 4 16
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.finite import finite_trace, rms
from tensor_engine.tp.program import LimitModel
from tensor_engine.model_zoo.models import deep_transformer, mlp

OPTS = {name: o.with_base(eps=BASE_EPS) for name, o in {"sgd": SGD, "adam": ADAM, "muon": MUON}.items()}
LR = {"sgd": 0.5, "adam": 0.02, "muon": 0.02}


def setup(name: str):
    if name == "mlp":
        g = mlp(depth=2)
        base = {"in": 8, "hidden": 16, "out": 8}
        tokens = torch.tensor([[0], [3], [5], [6]])
        targets = torch.tensor([[1], [2], [4], [7]])
        return g, base, {}, tokens, targets
    if name in ("transformer", "transformer_hd", "tied"):
        g = deep_transformer(scale_heads=name != "transformer_hd", tied=name == "tied")
        base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
        gen = torch.Generator().manual_seed(0)
        tokens = torch.randint(0, 16, (2, 4), generator=gen)
        targets = torch.randint(0, 16, (2, 4), generator=gen)
        return g, base, {"stream": 2}, tokens, targets
    raise ValueError(name)


def stats_limit(trace, steps: int, r: float) -> dict:
    out = {}
    for key in trace.values[0]:
        out[key] = [trace.values[t][key].value_rms(r) for t in range(steps + 1)] + \
                   [(trace.values[t][key] - trace.values[0][key]).value_rms(r) for t in range(1, steps + 1)]
    for key, (e, c) in trace.fluctuations.items():   # init value of moments with a zero LLN limit
        name, layer = key.rsplit("@", 1)
        k = (name, int(layer))
        if k in out and out[k][0] == 0:
            out[k][0] = c * r ** float(e)
    return out


def stats_finite(f: dict, steps: int) -> dict:
    out = {}
    for key in f["values"][0]:
        out[key] = [rms(f["values"][t][key]) for t in range(steps + 1)] + \
                   [rms(f["values"][t][key] - f["values"][0][key]) for t in range(1, steps + 1)]
    return out


def mean_rms(runs: list[dict]) -> dict:
    keys = runs[0].keys()
    return {k: [math.sqrt(sum(r[k][i] ** 2 for r in runs) / len(runs)) for i in range(len(runs[0][k]))] for k in keys}


def run(graph: str, opt: str, ratios, steps: int, lim_seeds: int, fin_seeds: int, virtual: int, sample: int):
    g, base, base_depth, tokens, targets = setup(graph)
    o = OPTS[opt]
    d = derive_for(g, o, init_independent_of=("depth",))
    rules = parameterize(d, o)
    lims = [LimitModel(g, d, rules, o, base, base_depth, base_lr=LR[opt], virtual=virtual, sample=sample,
                       base_eps=BASE_EPS, seed=s).train(tokens, targets, steps) for s in range(lim_seeds)]
    rows = {}
    for r in ratios:
        lim = mean_rms([stats_limit(t, steps, r) for t in lims])
        fin = mean_rms([stats_finite(finite_trace(g, d, rules, o, base, {"width": float(r)}, tokens, targets, steps,
                                                  base_depth=base_depth, base_lr=LR[opt], seed=s), steps)
                        for s in range(fin_seeds)])
        rows[r] = (lim, fin)
    return rows, {t.name for t in g.tensors.values() if t.producer is None}


def summarize(rows: dict, steps: int, inputs=()) -> list[str]:
    """Per ratio: median and max relative error over tensors of (value at the last step, change since init
    at the last step), skipping the graph's ``inputs`` and tiny quantities."""
    lines = []
    for r, (lim, fin) in rows.items():
        errs_v, errs_d = [], []
        for k in lim:
            if k[0] in inputs or k not in fin:
                continue
            for i, errs in ((steps, errs_v), (2 * steps, errs_d)):
                if lim[k][i] > 1e-6:
                    errs.append(abs(fin[k][i] / lim[k][i] - 1))
        errs_v.sort()
        errs_d.sort()
        lines.append(f"r={r:<5} value: median {errs_v[len(errs_v) // 2]:.3f} max {errs_v[-1]:.3f}   "
                     f"change: median {errs_d[len(errs_d) // 2]:.3f} max {errs_d[-1]:.3f}  ({len(errs_v)} tensors)")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="mlp")
    ap.add_argument("--opt", default="adam")
    ap.add_argument("--ratios", type=float, nargs="+", default=[4, 16, 64, 256])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lim-seeds", type=int, default=3)
    ap.add_argument("--fin-seeds", type=int, default=4)
    ap.add_argument("--virtual", type=int, default=512)
    ap.add_argument("--sample", type=int, default=2048)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    rows, inputs = run(args.graph, args.opt, args.ratios, args.steps, args.lim_seeds, args.fin_seeds, args.virtual,
                       args.sample)
    print(f"{args.graph} / {args.opt}: relative error |finite / limit - 1| at the last step")
    for line in summarize(rows, args.steps, inputs):
        print("  " + line)
    if args.verbose:
        for r, (lim, fin) in rows.items():
            print(f"r = {r}")
            for k in sorted(lim, key=lambda k: (k[1], k[0])):
                if k in fin:
                    print(f"  {str(k):20s} lim " + " ".join(f"{v:7.4f}" for v in lim[k]))
                    print(f"  {'':20s} fin " + " ".join(f"{v:7.4f}" for v in fin[k]))


if __name__ == "__main__":
    main()
