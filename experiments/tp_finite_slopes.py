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
import copy
import math
import sys
from dataclasses import replace

import torch

from tensor_engine import Mono, derive_for, roles
from tensor_engine.parameterize import parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.exponents import Envelope
from tensor_engine.tp.finite import finite_trace

from experiments.tp_frontier_check import OPTIMIZERS, traced


def slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    lx, ly = [math.log(x) for x in xs], [math.log(max(y, 1e-300)) for y in ys]
    return (n * sum(a * b for a, b in zip(lx, ly)) - sum(lx) * sum(ly)) / (n * sum(a * a for a in lx) - sum(lx) ** 2)


def position_count(base: int, ratio: int, positions_axis: bool) -> int:
    return base * ratio if positions_axis else base


def positive_steps(steps: int) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    return steps


def scaled_base_sizes(traced, base_width: int | None) -> dict[str, int]:
    base = {name: traced.base_sizes[name] for name in traced.graph.dims}
    if base_width is None:
        return base
    if isinstance(base_width, bool) or not isinstance(base_width, int) or base_width <= 0:
        raise ValueError(f"base width must be a positive integer, got {base_width!r}")
    factor = base_width / traced.bases["width"]
    for name, dim in traced.graph.dims.items():
        if dim.size.get("width"):
            scaled = round(base[name] * factor)
            if scaled <= 0:
                raise ValueError(f"base width {base_width} scales dimension {name!r} to {scaled}; dimensions must be positive")
            base[name] = scaled
    return base


def with_default_positions_axis(graph):
    """Declare that every use which inherited the graph default has P_eff proportional to width."""
    graph = copy.deepcopy(graph)
    default = graph.positions
    overridden = [op.name for op in graph.ops if "positions" in op.attrs and op.attrs["positions"] != default]
    if overridden:
        raise ValueError(f"positions-axis experiment requires default P_eff on every use; overrides: {overridden}")
    graph.positions = default + Mono.of(positions=1)
    for op in graph.ops:
        if "positions" in op.attrs:
            op.attrs["positions"] = graph.positions
    return graph


def ray_exp(scale, axes=("width", "positions")) -> object:
    if scale is None:
        return None
    if isinstance(scale, Mono):
        return sum(scale.get(axis) for axis in axes)
    if isinstance(scale, Envelope):
        values = [ray_exp(term, axes) for term in scale.terms]
        return min(values) if scale.kind == "min" else max(values)
    raise TypeError(scale)


def measure(model: str, optimizer: str = "adam", ratios=(1, 2, 4, 8), seeds: int = 3, positions: int = 16, depth: float = 2.0,
            randomize: tuple = (), steps: int = 1, base_lr: float = 0.02, positions_axis: bool = False,
            base_width: int | None = None, progress: bool = False) -> dict:
    """{(quantity, tensor): (slope, [rms per ratio])} for the first layer of every tensor; engine exponents in ``engine``."""
    steps = positive_steps(steps)
    t = traced(model)
    graph, opt = copy.deepcopy(t.graph), OPTIMIZERS[optimizer]
    if positions_axis:
        graph = with_default_positions_axis(graph)
    for name, p in graph.params.items():
        if p.zero_init and any(name.endswith(s) for s in randomize):
            p.zero_init = False
    d = derive_for(graph, opt)
    at_init = derive_for(graph, opt, replace(d.assumptions, gradient_scale="init"))
    rules = parameterize(d, opt, PRESETS["mup"].gauge)
    base = scaled_base_sizes(t, base_width)
    blocks = {s: 1 for s in roles.blocks(graph)}
    axes = {axis: depth for axis in set(t.stacks.values())}
    data = {}
    for r in ratios:
        runs = []
        for seed in range(seeds):
            if progress:
                print(f"ratio={r} seed={seed} start", file=sys.stderr, flush=True)
            gen = torch.Generator().manual_seed(seed)
            count = position_count(positions, r, positions_axis)
            tokens = torch.randint(0, 256, (1, count), generator=gen)
            targets = torch.randint(0, 256, (1, count), generator=gen)
            scale = {"width": float(r), **axes}
            if positions_axis:
                scale["positions"] = float(r)
            runs.append(finite_trace(graph, d, rules, opt, base, scale, tokens, targets, steps,
                                     base_depth=blocks, base_lr=base_lr, seed=seed))
            if progress:
                print(f"ratio={r} seed={seed} done", file=sys.stderr, flush=True)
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
    exponent = ray_exp if positions_axis else lambda m: ray_exp(m, ("width",))
    engine = {("value", n): exponent(m) for n, m in d.forward.items()}
    engine.update({("delta", n): exponent(m) for n, m in d.delta.items() if m is not None})
    engine.update({("grad", n): exponent(m) for n, m in at_init.grad.items() if m is not None})
    return {"slopes": out, "engine": engine}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--tensors", default="", help="comma-separated tensor names (default: all)")
    ap.add_argument("--ratios", default="1,2,4,8")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--depth", type=float, default=2.0)
    ap.add_argument("--positions-axis", action="store_true", help="scale the position count with the width ratio")
    ap.add_argument("--steps", type=positive_steps, default=1)
    ap.add_argument("--base-width", type=int, help="override the base width while preserving fixed dimensions")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--randomize", default="")
    ap.add_argument("--lr", type=float, default=0.02)
    args = ap.parse_args()
    ratios = tuple(int(x) for x in args.ratios.split(","))
    res = measure(args.model, args.optimizer, ratios, args.seeds, args.positions, args.depth,
                  randomize=tuple(x for x in args.randomize.split(",") if x), steps=args.steps, base_lr=args.lr,
                  positions_axis=args.positions_axis, base_width=args.base_width, progress=args.progress)
    wanted = {x for x in args.tensors.split(",") if x}
    for (quantity, name), (s, rms) in res["slopes"].items():
        if wanted and name not in wanted:
            continue
        e = res["engine"].get((quantity, name))
        print(f"{quantity:5s} {name:40s} slope {s:6.2f}  engine {'-' if e is None else str(e):6s}  rms "
              + " ".join(f"{v:.3g}" for v in rms))


if __name__ == "__main__":
    main()
