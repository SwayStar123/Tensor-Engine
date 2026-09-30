"""Coordinate check: do engine-derived rules keep activation updates O(1) across width?

Trains the MLP from `tests/models.py` for a few Adam/SGD steps at several widths and
reports the RMS change of every hidden activation and of the logits. Under a correct
parameterization these curves are flat in width; under standard parameterization
(SP) they grow. Output: a table on stdout and a plot in results/.

    python -m experiments.coord_check_mlp --optimizer adam
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from tensor_engine import SGD, Adam, derive, parameterize
from tensor_engine.torch_bridge import init_, param_groups
from tests.models import mlp

D_IN, D_OUT, BATCH = 32, 10, 64
DEPTH = 3


def forward(P: dict[str, torch.Tensor], x: torch.Tensor):
    acts = {}
    h = x
    for i in range(DEPTH):
        w, b = ("W_in", "b_in") if i == 0 else (f"W_h{i}", f"b_h{i}")
        h = torch.relu(h @ P[w].T + P[b])
        acts[f"h{i}"] = h
    acts["logits"] = h @ P["W_out"].T + P["b_out"]
    return acts


def standard_rules(rules):
    """SP for comparison: init 1/sqrt(fan_in) (via the engine's own table), no width scaling of lr/eps."""
    from dataclasses import replace
    from tensor_engine import Mono
    sp = {}
    for name, r in rules.items():
        std = Mono.of(width="-1/2") if name.startswith("W_") and name != "W_in" else Mono()
        sp[name] = replace(r, init_std=std, lr=Mono(), eps=Mono() if r.eps is not None else None)
    return sp


def run(width: int, rules, optimizer: str, base_lr: float, steps: int, seed: int, base_width: int):
    torch.manual_seed(seed)
    shapes = {"W_in": (width, D_IN), "b_in": (width,), "W_out": (D_OUT, width), "b_out": (D_OUT,)}
    for i in range(1, DEPTH):
        shapes[f"W_h{i}"], shapes[f"b_h{i}"] = (width, width), (width,)
    P = {k: torch.empty(s, device="cuda", requires_grad=True) for k, s in shapes.items()}
    ratios = {"width": width / base_width}
    # Base std at base width: 1/sqrt(fan_in at base) for weights, 0-mean small biases.
    base_std = {k: (1 / math.sqrt(D_IN) if k == "W_in" else 1 / math.sqrt(base_width) if k.startswith("W_") else 0.0)
                for k in shapes}
    init_(P, rules, ratios, base_std)

    gen = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randn(BATCH, D_IN, device="cuda", generator=gen)
    y = torch.randint(0, D_OUT, (BATCH,), device="cuda", generator=gen)
    groups = param_groups(P, rules, ratios, base_lr, base_eps=1e-8 if optimizer == "adam" else None)
    opt = torch.optim.Adam(groups) if optimizer == "adam" else torch.optim.SGD(groups)

    with torch.no_grad():
        before = forward(P, x)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(forward(P, x)["logits"], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = forward(P, x)
    return {k: (after[k] - before[k]).pow(2).mean().sqrt().item() for k in before}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    widths = [64, 128, 256, 512, 1024, 2048, 4096]
    base_width = widths[0]
    derived = parameterize(derive(mlp(depth=DEPTH)), Adam() if args.optimizer == "adam" else SGD())
    base_lr = 1e-2 if args.optimizer == "adam" else 0.1
    results = {}
    for label, rules in (("engine", derived), ("SP", standard_rules(derived))):
        results[label] = {}
        for w in widths:
            runs = [run(w, rules, args.optimizer, base_lr, args.steps, s, base_width) for s in range(args.seeds)]
            results[label][w] = {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}

    keys = list(results["engine"][widths[0]])
    for label in results:
        print(f"\n{label} ({args.optimizer}): RMS change of activations after {args.steps} steps")
        print("width   " + "  ".join(f"{k:>9}" for k in keys))
        for w in widths:
            print(f"{w:<7} " + "  ".join(f"{results[label][w][k]:9.4f}" for k in keys))
        # Slope of log(change) vs log(width), from smallest to largest width.
        slopes = {k: math.log(results[label][widths[-1]][k] / results[label][widths[0]][k]) / math.log(widths[-1] / widths[0])
                  for k in keys}
        print("slope   " + "  ".join(f"{slopes[k]:9.3f}" for k in keys))

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, label in zip(axes, results):
        for k in keys:
            ax.loglog(widths, [results[label][w][k] for w in widths], marker="o", label=k)
        ax.set_title(f"{label} — {args.optimizer}")
        ax.set_xlabel("width")
    axes[0].set_ylabel(f"RMS activation change after {args.steps} steps")
    axes[0].legend()
    out = Path("results") / f"coord_check_mlp_{args.optimizer}.png"
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nplot: {out}")


if __name__ == "__main__":
    main()
