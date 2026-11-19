"""Derive a replica along an axis set and print its parameter table, the built shares of its expert uses and its
issues. python experiments/_moe_coverage.py <v41|hybrid|k3> <axes comma-separated> [adam|muon]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from experiments.models import deepseek  # noqa: E402
from experiments.models.kimi import KDA, KimiK3, Layer  # noqa: E402
from tensor_engine import ADAM, MUON, derive_for, format_table, parameterize, trace  # noqa: E402
from tensor_engine.geometry import PRESETS  # noqa: E402
from tensor_engine.primitives.rope import rotary  # noqa: E402

AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8), "granularity": (1, 2)}
HEAD_DIM = 16


def v41(width, depth, experts, granularity):
    built = deepseek.DeepSeekV41(width, depth, experts, granularity)
    for module in built.modules():  # k = 3 per granularity: the replica test's non-degenerate top-k
        if isinstance(module, deepseek.MoE):
            module.k = 3 * granularity
    return built


class QKNormGQA(nn.Module):     # experiments/hybrid_demo.py on cl-hybrid-demo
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
        self.embed = nn.Embedding(256, width)
        self.blocks = nn.ModuleList([nn.Sequential(Layer(width, KDA(width), experts, granularity),
                                                   Layer(width, QKNormGQA(width), experts, granularity))
                                     for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, 256, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


MODELS = {"v41": (v41, 16), "hybrid": (lambda **kw: Hybrid(**kw), 64), "k3": (lambda **kw: KimiK3(**kw), 16)}


def main():
    which, axes = sys.argv[1], {a: AXES[a] for a in sys.argv[2].split(",")}
    opt = {"adam": ADAM, "muon": MUON}[sys.argv[3] if len(sys.argv) > 3 else "adam"]
    torch.manual_seed(0)
    build, seq = MODELS[which]
    traced = trace(build, lambda m: (torch.randint(0, 256, (2, seq)),), None, {"idx": "BT"}, axes=axes)
    start = time.perf_counter()
    d = derive_for(traced.graph, opt)
    rules = parameterize(d, opt, PRESETS["mup"].gauge)
    print(f"== {which} {sorted(axes)} ({time.perf_counter() - start:.0f}s)")
    print(format_table(rules))
    sizes = dict((d.assumptions.propagation.sizes if d.assumptions.propagation else ()))
    for use, h in sorted(sizes.items()):
        print(f"  built size {use}: {h} (change {d.built_changes.get(use)})")
    for name, v in d.under_read.items():
        print(f"  under_read {name}: {v.kind} {v.reason[:200]}")
    for v in d.joint_optimality_unchecked:
        if "built share" in v.reason:
            print(f"  bounded: {v.reason[:300]}")
    print("issues:", d.issues)


if __name__ == "__main__":
    main()
