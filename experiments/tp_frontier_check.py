"""The engine's exponents against the Tensor Programs limit on the frontier replicas' block graphs (validation).

Each replica (`experiments/models/`: DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3, and K3 with a plain residual stream) is
traced by the frontend, its rules derived for an optimizer, and the graph trained in the width limit
(`tensor_engine.tp`, every primitive's `limit`) under those rules. Every row where the limit's leading order differs from
the engine's exponent is printed with its quantity, tensor, step and both exponents (`tp.compare`): forward and
gradient scales, per-step changes, parameter updates. Nothing here feeds a derivation.

    python -m experiments.tp_frontier_check --model deepseek_v4 --optimizer adam --steps 2
"""
from __future__ import annotations

import argparse
import functools
from dataclasses import replace
from collections import Counter

import torch

from tensor_engine import ADAM, MUON, SGD, derive_for, roles
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterize import parameterize
from tensor_engine.tp.compare import compare

from experiments.models.frontier import REPLICAS

OPTIMIZERS = {"sgd": SGD, "adam": ADAM, "muon": MUON}


@functools.cache
def traced(model: str):
    rep = REPLICAS[model]
    torch.manual_seed(0)
    return trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                 axes=rep.trace_axes)


def limit_rows(model: str, optimizer: str, steps: int = 2, *, batch: int = 1, positions: int = 32, virtual: int = 8,
               sample: int = 256, depth: float = 2.0, base_lr: float = 0.02, seed: int = 0, robust: bool = False,
               **kwargs):
    """The comparison rows of one replica / optimizer: the limit of its graph at ``depth`` blocks per stack, trained
    ``steps`` steps from a fixed token batch, against `derive_for`'s exponents. Returns (rows, trace issues)."""
    t = traced(model)
    graph, opt = t.graph, OPTIMIZERS[optimizer]
    d = derive_for(graph, opt)
    at_init = derive_for(graph, opt, replace(d.assumptions, gradient_scale="init"))
    rules = parameterize(d, opt, PRESETS["mup"].gauge)
    base = {name: t.base_sizes[name] for name in graph.dims}
    streams = roles.blocks(graph)
    gen = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 256, (batch, positions), generator=gen)
    targets = torch.randint(0, 256, (batch, positions), generator=gen)
    ratios = {axis: depth for axis in set(t.stacks.values())}
    rows = compare(graph, d, rules, opt, base, tokens, targets, steps, base_depth={s: 1 for s in streams},
                   ratios=ratios, init_derivation=at_init, base_lr=base_lr, virtual=virtual, sample=sample, seed=seed, robust=robust, **kwargs)
    return rows, d


def report(rows) -> str:
    bad = [r for r in rows if r.verdict != "agree"]
    counts = Counter(r.verdict.split(";")[0] for r in rows)
    lines = [f"{len(rows)} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))]
    lines += [str(r) for r in bad]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append")
    ap.add_argument("--optimizer", action="append")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--virtual", type=int, default=8)
    ap.add_argument("--positions", type=int, default=32)
    ap.add_argument("--robust", action="store_true", help="re-run with a quarter of the particles and flag residues that "
                    "shrink like N^-1/2 (Monte Carlo noise of a moment that is exactly zero)")
    args = ap.parse_args()
    for model in args.model or sorted(REPLICAS):
        for name in args.optimizer or ("sgd", "adam"):
            rows, _ = limit_rows(model, name, args.steps, virtual=args.virtual, positions=args.positions, robust=args.robust)
            print(f"== {model} / {name}\n{report(rows)}\n", flush=True)


if __name__ == "__main__":
    main()
