"""Wave 7's eps cases (results/blind/W7_summary.md on branch cl-blind-w7) through the damped rows of
`validate.module_conformance`: their minimal repros (W7_findings/repro_*.py there, Linears unbiased) and controls. N1
(two backward paths cancelling at init) and N3 (a pre-stack parameter read only through the blocks) are gradient
readings the derivation misses (todo 'Wave 7 eps classes'); N2 (SOAP's fused matrix) is fixed, and tests/test_damped.py
holds it and the controls.

    python -m experiments.eps_wave7 [CASE ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, SHAMPOO, SOAP, derive_for, parameterize, trace
from tensor_engine.validate import SMALL_SIZES, ERROR_RATE, module_conformance, n_tests

SEEDS = 8

HEADS, BATCH, TOKENS, FEATURES, CLASSES = 2, 4, 5, 8, 10


class Cancel(nn.Module):
    """N1: a trunk behind a small head whose output reaches the loss through two paths cancelling at init."""
    LOSSES = {"exp(u) - u": lambda u: torch.exp(u) - u, "u ** 2": lambda u: u ** 2}

    def __init__(self, width=32, loss="exp(u) - u"):
        super().__init__()
        self.loss = loss
        self.trunk = nn.Linear(16, width, bias=False)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        u = 5.0 * torch.tanh(self.head(torch.relu(self.trunk(x))) / 5.0)
        return self.LOSSES[self.loss](u).sum(-1)


def _attention(qkv, x):
    b, t, d = x.shape
    q, k, v = qkv(x).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)


class Fused(nn.Module):
    """N2: one attention block with a fused q, k, v projection (three row slices)."""

    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(FEATURES, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, CLASSES, bias=False)

    def forward(self, x):
        h = self.inp(x)
        return self.head((h + self.proj(_attention(self.qkv, self.norm(h))))[:, 0])


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.gamma = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        return x + self.proj(_attention(self.qkv, self.norm(x))) * self.gamma


class Prestack(nn.Module):
    """N3: an embedding before a LayerScale stack, the head reading the class token (or, the control, the mean)."""

    def __init__(self, width=32, depth=1, read="cls"):
        super().__init__()
        self.read = read
        self.emb = nn.Linear(FEATURES, width, bias=False)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, CLASSES, bias=False)

    def forward(self, x):
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1), self.emb(x)], dim=1)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.head(h[:, 0] if self.read == "cls" else h.mean(1))


def _tokens(_model):
    return (torch.randn(BATCH, TOKENS, FEATURES),)


WIDTH = {"width": (32, 64)}
WAVE7 = {
    "N1 exp(u) - u": (lambda width: Cancel(width), lambda _: (torch.randn(64, 16),), {"x": "BF"}, WIDTH, ADAM),
    "N1 control u ** 2": (lambda width: Cancel(width, "u ** 2"), lambda _: (torch.randn(64, 16),), {"x": "BF"}, WIDTH,
                          ADAM),
    "N2 soap": (Fused, _tokens, {"x": "BTF"}, WIDTH, SOAP),
    "N2 control muon": (Fused, _tokens, {"x": "BTF"}, WIDTH, MUON),
    "N2 control shampoo": (Fused, _tokens, {"x": "BTF"}, WIDTH, SHAMPOO),
    "N2 control adam, per slice": (Fused, _tokens, {"x": "BTF"}, WIDTH, ADAM),
    "N3 class token": (lambda width, depth: Prestack(width, depth), _tokens, {"x": "BTF"},
                       {**WIDTH, "depth": (1, 2)}, ADAM),
    "N3 control mean": (lambda width, depth: Prestack(width, depth, "mean"), _tokens, {"x": "BTF"},
                        {**WIDTH, "depth": (1, 2)}, ADAM),
}
RATIOS = {"width": (1, 4, 16), "depth": (2, 8, 32)}


def damped_rows(case: str) -> dict[str, list]:
    """The case's damped rows by axis (`module_conformance`, SEEDS seeds; the LayerNorms' lowering internals are
    unobservable, no damped row is)."""
    build, example, layout, axes, optimizer = WAVE7[case]
    traced = trace(build, example, None, layout, axes=axes)
    derivation = derive_for(traced.graph, optimizer)
    result = module_conformance(build, example, traced, derivation, parameterize(derivation, optimizer), optimizer,
                                ratios={axis: RATIOS[axis] for axis in axes}, seeds=SEEDS, allow_unobservable=True)
    return {axis: [c for c in checks if c.quantity == "damped"] for axis, checks in result.items()}


def failing(rows) -> set[str]:
    """The rows failing at their run's level (`validate.gate`'s, over the damped rows) and `SMALL_SIZES`."""
    level = ERROR_RATE / n_tests(rows)
    return {c.name for c in rows if c.failure(SMALL_SIZES, level)}


def main(argv=None):
    for case in (argv if argv is not None else sys.argv[1:]) or WAVE7:
        for axis, rows in damped_rows(case).items():
            fired = failing(rows)
            for c in rows:
                print(f"{case:28s} {axis:6s} {'FAILED' if c.name in fired else 'passed'} {c}", flush=True)


if __name__ == "__main__":
    main()
