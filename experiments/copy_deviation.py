"""Finite-width coordinate check of the multi-stream (mHC) gates of the DeepSeek replicas (validation).

The replicas start with identical stream copies, a symmetric point where the gate pre-activations' gradients can fall below
their generic scale. Per variant (``symmetric``: zero static biases as built; ``random``: base_pre / base_post / base_res
drawn at random) the loss-gradient RMS of every gate tensor (names with ".hc." or "collapse", and the outputs of sinkhorn /
mix ops) is measured through `tp.finite.finite_trace` at several width ratios and seeds, per step. Reported: the log-log
slope per seed (mean +- sd), and for symmetric rows the null calibration against the random variant, the generic control:
diff = slope_sym - slope_rand, sd = sqrt(sd_s^2/n + sd_r^2/n), z = diff / sd. Engine columns: width exponent of the
init-scale gradient and of the training-scale gradient. Nothing here feeds a derivation.

    python -m experiments.copy_deviation --model deepseek_v4 [--from-json results/copy_deviation_deepseek_v4_adam.json]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics
from dataclasses import replace

import torch

from tensor_engine import derive_for, roles
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterize import parameterize
from tensor_engine.tp.compare import width_exp
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.finite import finite_trace

from experiments.tp_finite_slopes import slope
from experiments.tp_frontier_check import OPTIMIZERS, traced

BIASES = ("base_pre", "base_post", "base_res")


@contextlib.contextmanager
def variant(graph, randomize: bool):
    """The graph with the static gate biases drawn at random (``randomize``) for the duration of the block."""
    flipped = [p for n, p in graph.params.items() if randomize and p.zero_init and n.endswith(BIASES)]
    for p in flipped:
        p.zero_init = False
    try:
        yield
    finally:
        for p in flipped:
            p.zero_init = True


def gate_names(graph) -> set[str]:
    return {n for n, x in graph.tensors.items() if ".hc." in n or "collapse" in n
            or (x.producer is not None and x.producer.kind in ("sinkhorn", "mix"))}


def derivations(t, opt):
    d = derive_for(t.graph, opt)
    return d, derive_for(t.graph, opt, replace(d.assumptions, gradient_scale="init"))


def measure(t, opt, d, ratios, seeds, steps, positions, base_lr, base_eps) -> dict:
    """{str(ratio): [seed][step]{"name|layer": rms}} of the gate tensors' loss gradients under derivation ``d``."""
    rules = parameterize(d, opt, PRESETS["mup"].gauge)
    base = {name: t.base_sizes[name] for name in t.graph.dims}
    blocks = {s: 1 for s in roles.blocks(t.graph)}
    axes = {axis: 2.0 for axis in set(t.stacks.values())}
    names, out = gate_names(t.graph), {}
    for r in ratios:
        out[str(r)] = []
        for seed in range(seeds):
            gen = torch.Generator().manual_seed(seed)
            tokens = torch.randint(0, 256, (1, positions), generator=gen)
            targets = torch.randint(0, 256, (1, positions), generator=gen)
            run = finite_trace(t.graph, d, rules, opt, base, {"width": float(r), **axes}, tokens, targets, steps,
                               base_depth=blocks, base_lr=base_lr, base_eps=base_eps, seed=seed)
            out[str(r)].append([{f"{n}|{i}": x.double().pow(2).mean().sqrt().item() for (n, i), x in g.items() if n in names}
                                for g in run["grads"]])
    return out


def summarize(rms: dict, ratios) -> dict:
    """{(name, layer, step): (mean, sd) | None} of the per-seed slopes; None where an RMS is 0 or not finite."""
    first = rms[str(ratios[0])][0]
    out = {}
    for step, key in ((s, k) for s in range(len(first)) for k in first[s]):
        series = [[run[step].get(key, 0.0) for run in rms[str(r)]] for r in ratios]
        name, layer = key.rsplit("|", 1)
        if all(math.isfinite(v) and v > 0 for ys in series for v in ys):
            sl = [slope([float(r) for r in ratios], [ys[s] for ys in series]) for s in range(len(series[0]))]
            out[(name, int(layer), step)] = (statistics.mean(sl), statistics.stdev(sl) if len(sl) > 1 else float("nan"))
        else:
            out[(name, int(layer), step)] = None
    return out


def table(model: str, summaries: dict, engines: dict, seeds: int) -> str:
    lines = [f"{'model':12s} {'variant':9s} {'name':34s} {'L':>1s} {'t':>1s} {'slope':>13s} {'init':>5s} {'train':>5s}  diff / z vs random"]
    for var, summ in summaries.items():
        for (name, layer, step), s in summ.items():
            init, train = engines[var]
            head = f"{model:12s} {var:9s} {name:34s} {layer:1d} {step:1d} "
            tail = f"{str(init.get(name)):>5s} {str(train.get(name)):>5s}"
            if s is None:
                lines.append(f"{head}{'zero':>13s} {tail}")
                continue
            line, ref = f"{head}{s[0]:6.2f} +-{s[1]:4.2f} {tail}", summaries.get("random", {}).get((name, layer, step))
            if var == "symmetric" and ref is not None:
                diff, sd = s[0] - ref[0], math.sqrt((s[1] ** 2 + ref[1] ** 2) / seeds)
                line += f"  {diff:6.2f} / {diff / sd:6.1f}" if sd > 0 else f"  {diff:6.2f} / -"
            lines.append(line)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--ratios", default="1,2,4,8")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--eps", type=float, default=BASE_EPS, help="base eps: 1 damps a gradient below its engine scale")
    ap.add_argument("--from-json", help="re-print a saved run with freshly derived engine columns")
    args = ap.parse_args()
    t, opt = traced(args.model), OPTIMIZERS[args.optimizer]
    path = f"results/copy_deviation_{args.model}_{args.optimizer}_eps{args.eps:g}.json"
    ratios = tuple(int(x) for x in args.ratios.split(","))
    if args.from_json:
        with open(args.from_json) as f:
            raw = json.load(f)
    variants = tuple(raw["rms"]) if args.from_json else ("symmetric", "random")
    engines, rms = {}, {}
    for v in variants:
        with variant(t.graph, v == "random"):
            d, at_init = derivations(t, opt)
            if not args.from_json:
                rms[v] = measure(t, opt, d, ratios, args.seeds, args.steps, args.positions, args.lr, args.eps)
        engines[v] = ({n: width_exp(m) for n, m in at_init.grad.items()}, {n: width_exp(m) for n, m in d.grad.items()})
    if not args.from_json:
        raw = {"ratios": ratios, "seeds": args.seeds, "rms": rms}
    summaries = {v: summarize(x, raw["ratios"]) for v, x in raw["rms"].items()}
    if not args.from_json:
        os.makedirs("results", exist_ok=True)
        rows = [{"variant": v, "name": n, "layer": layer, "step": s, "slope": x} for v, sm in summaries.items()
                for (n, layer, s), x in sm.items()]
        with open(path, "w") as f:
            json.dump({**raw, "summary": rows}, f)
    print(table(args.model, summaries, engines, raw["seeds"]))


if __name__ == "__main__":
    main()
