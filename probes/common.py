"""Shared helpers for the demo probes: release configs as sweep.py builds them. Probe code only; no engine changes."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.release import sweep
from experiments.release.config import RunConfig


def release_cfg(arch, arm="engine", width=None, depth=None, stage="P", gauge="mup", **over):
    proxy_w, proxy_d = sweep.PROTOCOL["proxy"][arch]
    d = sweep.base_config("small", stage, arch, arm, width or proxy_w, depth or proxy_d, -8, 1)
    d["name"] = "probe"
    d["gauge"] = gauge
    d.update(over)
    return RunConfig(**d)


class timed:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t


import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.models.llama import Llama, LlamaBlock
from tensor_engine.primitives.rope import rotary
from tensor_engine import ADAM, MultiplierFree, UnitInit, derive_for, parameterize, trace
from tensor_engine.exponents import Mono
from experiments.release import arms

import os
TRACE_BATCH = int(os.environ.get("TB", arms.TRACE_BATCH))


def derive_rules(builder, vocab, seq, axes, gauges=("mup",), batch=128, tokens=10**9):
    """trace -> derive_for(ADAM) -> parameterize per gauge. Returns (traced, derivation, {gauge: rules}, seconds)."""
    example = lambda model: (torch.randint(0, vocab, (TRACE_BATCH, seq)),)
    with timed() as t:
        traced = trace(builder, example, None, {"idx": "BT"}, axes=axes, scale_bases={"batch": batch, "tokens": tokens})
        derivation = derive_for(traced.graph, ADAM)
    training = arms.engine_training(traced, derivation)
    out = {}
    for g in gauges:
        gauge = MultiplierFree() if g == "mup" else UnitInit()
        out[g] = parameterize(derivation, ADAM, gauge, training=training)
    return traced, derivation, out, t.seconds


FIELDS = ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def rule_row(rule):
    return {f: str(getattr(rule, f)) for f in FIELDS}


def report_derivation(tag, traced, derivation, seconds):
    print(f"--- {tag}: trace+derive {seconds:.1f}s; params {sorted(traced.graph.params)}")
    print("    unresolved:", [str(i) for i in derivation.unresolved])
    print("    issues:", [str(i) for i in derivation.issues])
    cr = {k: [(c.claim, c.axis, str(c)[:160]) for c in v] for k, v in derivation.crossovers.items()}
    print("    crossovers:", cr if cr else "none")


def diff_rules(a, b, name_a, name_b):
    """Table of parameters whose Rule differs (any field), plus only-in-one."""
    print(f"\n### Rule diff {name_a} vs {name_b}")
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a:
        print(f"only in {name_a}: {only_a}")
    if only_b:
        print(f"only in {name_b}: {only_b}")
    n_same = 0
    for n in sorted(set(a) & set(b)):
        ra, rb = rule_row(a[n]), rule_row(b[n])
        d = {f: (ra[f], rb[f]) for f in FIELDS if ra[f] != rb[f]}
        if d:
            print(f"DIFFERS {n}:")
            for f, (x, y) in d.items():
                print(f"    {f}: {x}   ->   {y}")
        else:
            n_same += 1
    print(f"identical rules: {n_same} of {len(set(a) & set(b))} common parameters")


def dump_rules(tag, rules):
    print(f"\n### Rules {tag}")
    for n in sorted(rules):
        print(f"{n}: " + "; ".join(f"{f}={v}" for f, v in rule_row(rules[n]).items()))


# ---- Llama variants (probe code only) ----
class VBlock(LlamaBlock):
    def __init__(self, width, head_dim, qk_norm, seq, act="silu", moe=None):
        super().__init__(width, head_dim, qk_norm, seq)
        self.act = {"silu": F.silu, "gelu": F.gelu, "relu": F.relu}[act]
        if moe is not None:
            from experiments.models.deepseek import MoE
            del self.w1, self.w2, self.w3
            self.moe = MoE(width, moe["experts"], moe.get("granularity", 1), moe.get("k", 2), sparse_moe=False)
        self.use_moe = moe is not None

    def forward(self, x):
        batch, seq, _ = x.shape
        z = self.attn_norm(x)
        q = self.wq(z).view(batch, seq, self.heads, self.head_dim)
        k = self.wk(z).view(batch, seq, self.kv_heads, self.head_dim)
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        x = x + self.wo(y.transpose(1, 2).reshape(batch, seq, -1))
        z = self.mlp_norm(x)
        if self.use_moe:
            return x + self.moe(z)
        return x + self.w2(self.act(self.w1(z)) * self.w3(z))


class VLlama(nn.Module):
    def __init__(self, width, depth, vocab, seq, head_dim=64, qk_norm=True, act="silu", tie=False, moe=None):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([VBlock(width, head_dim, qk_norm, seq, act, moe) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)
        if tie:
            self.out.weight = self.tok.weight

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
