"""Blind wave 7's eps cases (results/blind/W7_summary.md on branch cl-blind-w7): their minimal repros (W7_findings/
repro_*.py there, Linears unbiased) and controls, measured by `validate.module_conformance` (tests/test_damped.py).
N1: two backward paths cancelling at init; N2: SOAP's fused matrix; N3: a pre-stack parameter read only through the
blocks."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, SHAMPOO, SOAP, derive_for, parameterize, trace
from tensor_engine.solve import upstream_params
from tensor_engine.validate import module_conformance, powered_seeds

SEEDS = powered_seeds(33)       # 33 needed at 8 seeds (the Shampoo control's damped rows, at the run's every test)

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


def checks(case: str) -> dict[str, list]:
    """The case's checks by axis (`module_conformance`, SEEDS seeds; the LayerNorms' lowering internals are
    unobservable, no damped row is)."""
    build, example, layout, axes, optimizer = WAVE7[case]
    traced = trace(build, example, None, layout, axes=axes)
    derivation = derive_for(traced.graph, optimizer)
    result = module_conformance(build, example, traced, derivation, parameterize(derivation, optimizer), optimizer,
                                ratios={axis: RATIOS[axis] for axis in axes}, seeds=SEEDS, allow_unobservable=True)
    return dict(result)


def behind_position_concats(case: str) -> set[str]:
    """The parameters upstream of the case's positions concats."""
    build, example, layout, axes, _ = WAVE7[case]
    graph = trace(build, example, None, layout, axes=axes).graph
    return upstream_params([t for op in graph.ops if op.kind == "concat" and op.attrs["along"] == "positions"
                            for t in op.inputs])
