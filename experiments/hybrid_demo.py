"""Derive the rules of a hybrid no paper covers: per block one KDA layer and one QK-norm GQA layer (RoPE), each followed
by a fine-grained Stable LatentMoE, on a plain pre-norm stream; along width, depth, experts and granularity, under
Adam, Muon, Per-Head RMS-matched Muon (`BLOCK_UNIT_RMS`) and SOAP. Theory only: nothing is trained.

    python -m experiments.hybrid_demo [--out results/hybrid_demo.txt]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.models.kimi import KDA, Layer
from tensor_engine import ADAM, BLOCK_UNIT_RMS, MUON, SOAP, DerivationError, derive_for, format_table, parameterize, trace
from tensor_engine.geometry import PRESETS
from tensor_engine.primitives.rope import rotary

HEAD_DIM = 16
VOCAB, SEQ = 256, 64
AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)}
OPTIMIZERS = {"adam": ADAM, "muon": MUON, "per_head_muon": BLOCK_UNIT_RMS, "soap": SOAP}


class QKNormGQA(nn.Module):
    """Grouped-query attention (4 query heads per KV head), RMS-normalised q / k, RoPE."""

    def __init__(self, d: int):
        super().__init__()
        self.heads = d // HEAD_DIM
        self.kv_heads = max(1, self.heads // 4)
        self.wq = nn.Linear(d, self.heads * HEAD_DIM, bias=False)
        self.wk = nn.Linear(d, self.kv_heads * HEAD_DIM, bias=False)
        self.wv = nn.Linear(d, self.kv_heads * HEAD_DIM, bias=False)
        self.wo = nn.Linear(self.heads * HEAD_DIM, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = rotary(F.rms_norm(self.wq(x).view(B, T, self.heads, HEAD_DIM), (HEAD_DIM,)))
        k = rotary(F.rms_norm(self.wk(x).view(B, T, self.kv_heads, HEAD_DIM), (HEAD_DIM,)))
        v = self.wv(x).view(B, T, self.kv_heads, HEAD_DIM)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
                                           enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class Hybrid(nn.Module):
    def __init__(self, width: int, depth: int, experts: int, granularity: int):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList([nn.Sequential(Layer(width, KDA(width), experts, granularity),
                                                   Layer(width, QKNormGQA(width), experts, granularity))
                                     for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", action="append", choices=sorted(OPTIMIZERS))
    ap.add_argument("--out")
    args = ap.parse_args()
    torch.manual_seed(0)
    start = time.perf_counter()
    traced = trace(lambda **kw: Hybrid(**kw), lambda m: (torch.randint(0, VOCAB, (2, SEQ)),), None, {"idx": "BT"},
                   axes=AXES)
    lines = [f"traced in {time.perf_counter() - start:.0f}s: {len(traced.graph.params)} parameters"]
    for name in args.optimizer or OPTIMIZERS:
        start = time.perf_counter()
        try:
            d = derive_for(traced.graph, OPTIMIZERS[name])
        except DerivationError as error:
            lines += [f"== {name}: refused: {error}", ""]
            continue
        rules = parameterize(d, OPTIMIZERS[name], PRESETS["mup"].gauge)
        lines += [f"== {name} ({time.perf_counter() - start:.0f}s): issues {d.issues}", format_table(rules),
                  "stated:", *(f"  {s.name}: {s.statement}" for s in d.stated), ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
