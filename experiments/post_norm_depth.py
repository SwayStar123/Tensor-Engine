"""P420 B1: post-norm stacks (``x = LN(x + f(x))`` twice per block) along depth.

python -m experiments.post_norm_depth [--seeds 5]

1. Reading: the depth trace of `tests/test_conformance_coverage.py`'s post-norm stack, its residual ops and which
   parameters `roles.blocks` repeats (run at the commit before the refusal: one residual op, f1 only in the block,
   confirms the root cause; two residual ops refutes it). With the refusal the trace raises; printed.
2. Theory, plain torch, slopes in L over L = 2 .. 16 (mean ± se over seeds):
   - gains: one Adam (sign) step of every block's two norm gains at lr L^-p moves the logits like L^(1-p);
   - gradient: the RMS gradient of the first branch's last weight over its copies, over its multiplier, stays flat
     in L with both branches scaled by L^-1/2; with unit branches (the misread rules leave f2 unscaled) it is open.
"""
from __future__ import annotations

import argparse
import math
import statistics

import torch
from torch import nn

from tests.test_conformance_coverage import EXAMPLE, Stack

DEPTHS = (2, 4, 8, 16)
WIDTH = 64


def reading() -> None:
    from tensor_engine import roles
    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace
    try:
        traced = trace(lambda depth: Stack(depth, post=True), EXAMPLE, None, {"x": "BF"}, axes={"depth": (1, 2)})
    except FrontendError as exc:
        print("refused:", exc)
        return
    graph = traced.graph
    print("residual ops:", [op.output.name for op in graph.ops if op.kind == "residual"])
    for name, block in roles.blocks(graph).items():
        print(f"block of {name}:", sorted({op.param.name for op in block.ops if op.param is not None}))


class PostNorm(nn.Module):
    """``x = n2(y + b f2(y)), y = n1(x + b f1(x))`` per block; ``b`` the branch multiplier; init std 1/sqrt(fan_in)."""

    def __init__(self, depth, branch):
        super().__init__()
        self.inp, self.head, self.branch = nn.Linear(8, WIDTH, bias=False), nn.Linear(WIDTH, 4, bias=False), branch
        self.f = nn.ModuleList(nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH, bias=False), nn.ReLU(),
                                             nn.Linear(2 * WIDTH, WIDTH, bias=False)) for _ in range(2 * depth))
        self.n = nn.ModuleList(nn.LayerNorm(WIDTH, bias=False) for _ in range(2 * depth))
        self.norm = nn.LayerNorm(WIDTH, bias=False)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=p.shape[1] ** -0.5)

    def forward(self, x):
        x = self.inp(x)
        for f, n in zip(self.f, self.n):
            x = n(x + self.branch * f(x))
        return self.head(self.norm(x))


def slope(values: dict[int, float]) -> float:
    xs, ys = [math.log(d) for d in values], [math.log(v) for v in values.values()]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def gain_step(seed: int, p: float) -> dict[int, float]:
    out = {}
    for depth in DEPTHS:
        torch.manual_seed(seed)
        model, x = PostNorm(depth, depth ** -0.5), torch.randn(64, 8)
        probe = torch.randn(64, 4)
        logits = model(x)
        (logits * probe).sum().backward()
        with torch.no_grad():
            for n in model.n:
                n.weight -= 1e-3 * depth ** -p * n.weight.grad.sign()
            out[depth] = (model(x) - logits).pow(2).mean().sqrt().item()
    return out


def branch_gradient(seed: int, scaled: bool) -> dict[int, float]:
    out = {}
    for depth in DEPTHS:
        torch.manual_seed(seed)
        model, x = PostNorm(depth, depth ** -0.5 if scaled else 1.0), torch.randn(64, 8)
        (model(x) * torch.randn(64, 4)).sum().backward()
        rms = math.sqrt(statistics.mean(f[2].weight.grad.pow(2).mean().item() for f in model.f[0::2]))
        out[depth] = rms / model.branch       # the stream gradient's part: the multiplier's own factor removed
    return out


def report(label: str, runs: list[dict[int, float]]) -> None:
    slopes = [slope(r) for r in runs]
    se = statistics.stdev(slopes) / math.sqrt(len(slopes))
    print(f"{label}: slope {statistics.mean(slopes):+.3f} ± {se:.3f} over L = {DEPTHS}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    seeds = range(parser.parse_args().seeds)
    reading()
    for p in (0, 1):
        report(f"gain step at lr L^-{p} (theory {1 - p:+d})", [gain_step(s, p) for s in seeds])
    report("f1 last-weight gradient / multiplier, branches L^-1/2 (theory 0)", [branch_gradient(s, True) for s in seeds])
    report("f1 last-weight gradient, unit branches (open)", [branch_gradient(s, False) for s in seeds])


if __name__ == "__main__":
    main()
