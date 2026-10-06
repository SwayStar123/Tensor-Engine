"""Finite-width slopes of a frontier replica's tensors on the engine's own executor (validation).

`tp_frontier_check` compares the limit with the engine; this measures the finite network the limit stands for, through the
shipped path (`tp.finite.finite_trace`: the traced graph run by `GraphModel` under the derived rules and `EngineOptimizer`).
For each requested tensor (or every tensor with ``--all``) it prints the log-log slope along the width ratio of its RMS
(``grad``: its loss gradient at the first step, ``value``: at init, ``delta``: the change of the first step), averaged over
seeds, next to the engine's exponent. Three seeds by default.

    python -m experiments.tp_finite_slopes --model kimi_k3_residual --tensors delta_rule_1,rms_norm_1
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace

import torch

from tensor_engine import derive_for, roles
from tensor_engine.parameterize import parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.compare import width_exp
from tensor_engine.tp.finite import finite_trace

from experiments.tp_frontier_check import OPTIMIZERS, traced


def slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    lx, ly = [math.log(x) for x in xs], [math.log(max(y, 1e-300)) for y in ys]
    return (n * sum(a * b for a, b in zip(lx, ly)) - sum(lx) * sum(ly)) / (n * sum(a * a for a in lx) - sum(lx) ** 2)


def measure(model: str, optimizer: str = "adam", ratios=(1, 2, 4, 8), seeds: int = 3, positions: int = 16, depth: float = 2.0,
            randomize: tuple = (), steps: int = 1, base_lr: float = 0.02) -> dict:
    """{(quantity, tensor): (slope, [rms per ratio])} for the first layer of every tensor; engine exponents in ``engine``."""
    t = traced(model)
    graph, opt = t.graph, OPTIMIZERS[optimizer]
    for name, p in graph.params.items():
        if p.zero_init and any(name.endswith(s) for s in randomize):
            p.zero_init = False
    d = derive_for(graph, opt)
    at_init = derive_for(graph, opt, replace(d.assumptions, gradient_scale="init"))
    rules = parameterize(d, opt, PRESETS["mup"].gauge)
    base = {name: t.base_sizes[name] for name in graph.dims}
    blocks = {s: 1 for s in roles.blocks(graph)}
    axes = {axis: depth for axis in set(t.stacks.values())}
    data = {}
    for r in ratios:
        runs = []
        for seed in range(seeds):
            gen = torch.Generator().manual_seed(seed)
            tokens = torch.randint(0, 256, (1, positions), generator=gen)
            targets = torch.randint(0, 256, (1, positions), generator=gen)
            runs.append(finite_trace(graph, d, rules, opt, base, {"width": float(r), **axes}, tokens, targets, steps,
                                     base_depth=blocks, base_lr=base_lr, seed=seed))
        data[r] = runs
    out = {}
    names = {key[0] for key in data[ratios[0]][0]["values"][0]}
    for name in sorted(names):
        for quantity, pick in (("value", lambda run, n: run["values"][0]), ("grad", lambda run, n: run["grads"][0]),
                               ("delta", lambda run, n: {k: run["values"][1][k] - v for k, v in run["values"][0].items()
                                                         if k in run["values"][1]})):
            rms = []
            for r in ratios:
                vals = []
                for run in data[r]:
                    x = pick(run, name).get((name, 0))
                    vals.append(0.0 if x is None else float(x.double().pow(2).mean().sqrt()))
                rms.append(sum(vals) / len(vals))
            if all(v > 0 for v in rms):
                out[(quantity, name)] = (slope([float(r) for r in ratios], rms), rms)
    engine = {("value", n): width_exp(m) for n, m in d.forward.items()}
    engine.update({("delta", n): width_exp(m) for n, m in d.delta.items() if m is not None})
    engine.update({("grad", n): width_exp(m) for n, m in at_init.grad.items() if m is not None})
    return {"slopes": out, "engine": engine}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--tensors", default="", help="comma-separated tensor names (default: all)")
    ap.add_argument("--ratios", default="1,2,4,8")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--randomize", default="")
    ap.add_argument("--lr", type=float, default=0.02)
    args = ap.parse_args()
    ratios = tuple(int(x) for x in args.ratios.split(","))
    res = measure(args.model, args.optimizer, ratios, args.seeds, args.positions,
                  randomize=tuple(x for x in args.randomize.split(",") if x), base_lr=args.lr)
    wanted = {x for x in args.tensors.split(",") if x}
    for (quantity, name), (s, rms) in res["slopes"].items():
        if wanted and name not in wanted:
            continue
        e = res["engine"].get((quantity, name))
        print(f"{quantity:5s} {name:40s} slope {s:6.2f}  engine {'-' if e is None else str(e):6s}  rms "
              + " ".join(f"{v:.3g}" for v in rms))


if __name__ == "__main__":
    main()
