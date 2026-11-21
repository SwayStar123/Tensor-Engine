"""Generic coordinate check for engine graphs (validation of the theory, not an engine input).

Trains the graph for a few Adam steps at several widths or depths and reports the RMS
change of every tensor (block tensors averaged over layers). Correct rules give curves
that are flat in the scaled axis. The baseline strips the engine's scaling along that
axis (for depth: plain muP, residual branches unscaled, no depth LR/eps factors).

    python -m experiments.coord_check --axis depth
    python -m experiments.coord_check --axis width
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, ExposureUndetermined, Mono, Undetermined, derive, parameterize
from tensor_engine.exponents import without_axes
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer

BASE = {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 256}
BASE_DEPTH = {"stream": 2}
BATCH, SEQ = 8, 32


def strip_axis(rules, derivation, axis):
    """Remove the engine's scaling along one axis (the baseline)."""
    def drop(value):
        if isinstance(value, ExposureUndetermined):
            return replace(value, known=without_axes(value.known, (axis,)))
        return value if value is None or isinstance(value, Undetermined) else without_axes(value, (axis,))

    stripped = {k: replace(r, multiplier=drop(r.multiplier), init_std=drop(r.init_std), lr=drop(r.lr),
                           eps=drop(r.eps)) for k, r in rules.items()}
    factors = {k: drop(v) for k, v in derivation.factors.items()}
    return stripped, replace(derivation, factors=factors)


def measure(graph, derivation, rules, ratios, steps, seed, base_lr, base_eps):
    torch.manual_seed(seed)
    model = GraphModel(graph, derivation, rules, Shape(BASE, ratios, BASE_DEPTH)).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1234)
    tokens = torch.randint(0, BASE["vocab"], (BATCH, SEQ), device="cuda", generator=gen)
    targets = torch.randint(0, BASE["vocab"], (BATCH, SEQ), device="cuda", generator=gen)
    opt = torch.optim.Adam(param_groups(model, base_lr, base_eps, base_betas=(0.9, 0.99)))
    with torch.no_grad():
        _, before = model(tokens, record=True)
    for _ in range(steps):
        logits, _ = model(tokens)
        opt.zero_grad()
        loss_fn(logits, targets).backward()
        opt.step()
    with torch.no_grad():
        _, after = model(tokens, record=True)
    return {name: sum((a - b).pow(2).mean().sqrt().item() for a, b in zip(after[name], before[name])) / len(before[name])
            for name in before}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=["width", "depth"], default="depth")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--alpha", default=None, help="impose residual scale L^-alpha (default: engine derives it)")
    args = ap.parse_args()

    scale = None if args.alpha is None else Mono.of(depth=f"-{args.alpha}")
    graph = deep_transformer(branch_scale=scale)
    derivation = derive(graph, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    ratios_list = [1, 2, 4, 8, 16]
    stripped_rules, stripped_derivation = strip_axis(rules, derivation, args.axis)
    runs = {"engine": (derivation, rules), "baseline": (stripped_derivation, stripped_rules)}

    show = ["stream", "q_norm", "scores", "attn", "act", "W_down", "res_mlp", "ln_f", "unembed"]
    results = {}
    for label, (d, r) in runs.items():
        results[label] = {}
        for ratio in ratios_list:
            ratios = {"width": 1.0, "depth": 1.0, args.axis: float(ratio)}
            per_seed = [measure(graph, d, r, ratios, args.steps, s, args.lr, 1e-12) for s in range(args.seeds)]
            results[label][ratio] = {k: sum(m[k] for m in per_seed) / len(per_seed) for k in per_seed[0]}
        print(f"\n{label}: RMS change after {args.steps} Adam steps vs {args.axis} ratio")
        print("ratio  " + "  ".join(f"{k:>9}" for k in show))
        for ratio in ratios_list:
            print(f"{ratio:<6} " + "  ".join(f"{results[label][ratio][k]:9.4f}" for k in show))
        slope = {k: math.log(results[label][ratios_list[-1]][k] / results[label][ratios_list[0]][k]) / math.log(ratios_list[-1])
                 for k in show}
        print("slope  " + "  ".join(f"{slope[k]:9.3f}" for k in show))

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, label in zip(axes, results):
        for k in show:
            ax.loglog(ratios_list, [results[label][r][k] for r in ratios_list], marker="o", label=k)
        ax.set_title(f"{label} — {args.axis}")
        ax.set_xlabel(f"{args.axis} multiplier")
    axes[0].set_ylabel(f"RMS change after {args.steps} steps")
    axes[1].legend(fontsize=7)
    out = Path("results") / f"coord_check_transformer_{args.axis}{'' if args.alpha is None else '_alpha' + args.alpha}.png"
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nplot: {out}")


if __name__ == "__main__":
    main()
