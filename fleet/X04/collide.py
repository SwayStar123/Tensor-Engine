"""F200-X04: trace each model at generic and at coinciding base sizes; the exponent tables must agree.

`python fleet/X04/collide.py one MODEL LABEL` prints one trace's table as JSON;
`python fleet/X04/collide.py all [MODEL...]` runs every case in subprocesses and writes fleet/X04/results.json."""
from __future__ import annotations

import json
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, MSE, derive_for, parameterize, trace
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP, Llama

HERE = Path(__file__).resolve().parent
FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


class TwoWidth(nn.Module):
    def __init__(self, width, width2, d_in=7, d_out=5):
        super().__init__()
        self.a = nn.Linear(d_in, width)
        self.b = nn.Linear(width, width2)
        self.c = nn.Linear(width2, d_out)

    def forward(self, x):
        return self.c(F.relu(self.b(F.relu(self.a(x)))))


class Pool(nn.Module):
    """Per-position features, a mean over positions, a readout."""

    def __init__(self, width, d_in=7, d_out=5):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.mid = nn.Linear(width, width)
        self.out = nn.Linear(width, d_out)

    def forward(self, x):
        return self.out(F.relu(self.mid(F.relu(self.inp(x)))).mean(dim=1))


class LoRA(nn.Module):
    def __init__(self, width, rank=3, d_in=7, d_out=5):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.base = nn.Linear(width, width)
        self.base.weight.requires_grad_(False)
        self.base.bias.requires_grad_(False)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.out = nn.Linear(width, d_out)

    def forward(self, x):
        h = F.relu(self.inp(x))
        return self.out(F.relu(self.base(h) + self.up(self.down(h))))


class Concat(nn.Module):
    """Two branches of widths ``width`` and ``side`` concatenated."""

    def __init__(self, width, side=6, d_in=7, d_out=5):
        super().__init__()
        self.wide = nn.Linear(d_in, width)
        self.narrow = nn.Linear(d_in, side)
        self.mix = nn.Linear(width + side, width)
        self.out = nn.Linear(width, d_out)

    def forward(self, x):
        h = torch.cat((F.relu(self.wide(x)), F.relu(self.narrow(x))), dim=-1)
        return self.out(F.relu(self.mix(h)))


class ViT(nn.Module):
    def __init__(self, width, head_dim=8, patch=2, channels=3, classes=5, grid=3):
        super().__init__()
        self.heads, self.head_dim = width // head_dim, head_dim
        self.embed = nn.Conv2d(channels, width, patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(grid * grid, width) * 0.02)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.fc = nn.Linear(width, 2 * width)
        self.fc_out = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)
        self.width = width

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(self.width, dim=2)
        q, k, v = (t.view(B, T, self.heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.fc_out(F.gelu(self.fc(self.norm2(x))))
        return self.head(self.norm(x).mean(dim=1))


def tokens(batch, seq, vocab):
    return lambda m: (torch.randint(0, vocab, (batch, seq)),)


def mlp(lo=24, d_in=7, d_out=5, batch=3, hi=None, objective=CROSS_ENTROPY):
    return dict(build=lambda w: MLP(w, d_in, d_out), example=lambda m: (torch.randn(batch, d_in),),
                widths=(lo, hi or 2 * lo), layouts={"x": "BF"}, objective=objective)


def gpt(lo=24, vocab=50, block=20, head_dim=8, batch=3, seq=10, tied=False, grow_head=None):
    build = ((lambda w: GPT(w, 1, vocab, block, w // grow_head, tied)) if grow_head
             else (lambda w: GPT(w, 1, vocab, block, head_dim, tied)))
    return dict(build=build, example=tokens(batch, seq, vocab), widths=(lo, 2 * lo), layouts={"idx": "BT"},
                objective=CROSS_ENTROPY, **({"free": {"lm_head": ("width",)}} if tied else {}))


def gpt_depth(lo=24, vocab=50, block=20, head_dim=8, batch=3, seq=10):
    return dict(build=lambda width, depth: GPT(width, depth, vocab, block, head_dim),
                example=tokens(batch, seq, vocab), widths=None, layouts={"idx": "BT"}, objective=CROSS_ENTROPY,
                axes={"width": (lo, 2 * lo), "depth": (1, 2)})


def llama(lo=48, vocab=50, seq=10, head_dim=8, kv=3, batch=5, ratio=None):
    build = ((lambda w: Llama(w, 1, vocab, seq, head_dim, w // head_dim // ratio)) if ratio
             else (lambda w: Llama(w, 1, vocab, seq, head_dim, kv)))
    return dict(build=build, example=tokens(batch, seq, vocab), widths=(lo, 2 * lo), layouts={"idx": "BT"},
                objective=CROSS_ENTROPY)


def cnn(lo=8, classes=7, batch=5, height=6, width=9):
    return dict(build=lambda w: CNN(w, classes), example=lambda m: (torch.randn(batch, 3, height, width),),
                widths=(lo, 2 * lo), layouts={"x": "BCHW"}, objective=CROSS_ENTROPY)


def two_width(w=(24, 48), w2=(40, 80), d_in=7, d_out=5, batch=3):
    return dict(build=lambda width, width2: TwoWidth(width, width2, d_in, d_out),
                example=lambda m: (torch.randn(batch, d_in),), widths=None, layouts={"x": "BF"},
                objective=CROSS_ENTROPY, axes={"width": w, "width2": w2})


def pool(lo=24, d_in=7, d_out=5, batch=3, seq=11):
    return dict(build=lambda w: Pool(w, d_in, d_out), example=lambda m: (torch.randn(batch, seq, d_in),),
                widths=(lo, 2 * lo), layouts={"x": "BTF"}, objective=CROSS_ENTROPY)


def lora(lo=24, rank=3, d_in=7, d_out=5, batch=4):
    return dict(build=lambda w: LoRA(w, rank, d_in, d_out), example=lambda m: (torch.randn(batch, d_in),),
                widths=(lo, 2 * lo), layouts={"x": "BF"}, objective=CROSS_ENTROPY, pretrained=True)


def concat(lo=24, side=6, d_in=7, d_out=5, batch=3):
    return dict(build=lambda w: Concat(w, side, d_in, d_out), example=lambda m: (torch.randn(batch, d_in),),
                widths=(lo, 2 * lo), layouts={"x": "BF"}, objective=CROSS_ENTROPY)


def vit(lo=24, head_dim=8, patch=2, channels=3, classes=5, grid=3, batch=7):
    return dict(build=lambda w: ViT(w, head_dim, patch, channels, classes, grid),
                example=lambda m: (torch.randn(batch, channels, grid * patch, grid * patch),),
                widths=(lo, 2 * lo), layouts={"x": "BCHW"}, objective=CROSS_ENTROPY)


CASES = {
    "mlp": {
        "generic": mlp(),
        "generic2": mlp(lo=40, d_in=9, d_out=6, batch=4),
        "primes": mlp(lo=11, d_in=13, d_out=17, batch=19),
        "d_in=width": mlp(d_in=24),
        "d_in=hi": mlp(d_in=48),
        "d_in=third": mlp(d_in=96),
        "d_out=width": mlp(d_out=24),
        "d_out=hi": mlp(d_out=48),
        "d_in=d_out": mlp(d_in=5),
        "d_in=d_out=width": mlp(d_in=24, d_out=24),
        "d_out=1": mlp(d_out=1),
        "d_in=1": mlp(d_in=1),
        "batch=1": mlp(batch=1),
        "batch=width": mlp(batch=24),
        "batch=d_in": mlp(batch=7),
        "batch=d_out": mlp(batch=5),
        "all=24": mlp(d_in=24, d_out=24, batch=24),
    },
    "mlp_mse": {
        "generic": mlp(objective=MSE),
        "d_out=1": mlp(d_out=1, objective=MSE),
        "d_out=width": mlp(d_out=24, objective=MSE),
        "batch=d_out": mlp(batch=5, objective=MSE),
        "batch=1": mlp(batch=1, objective=MSE),
        "d_in=d_out=batch=width": mlp(d_in=24, d_out=24, batch=24, objective=MSE),
    },
    "gpt": {
        "generic": gpt(),
        "generic2": gpt(lo=40, vocab=70, block=30, batch=4, seq=14),
        "vocab=width": gpt(vocab=24),
        "vocab=hi": gpt(vocab=48),
        "vocab=3width": gpt(vocab=72),
        "vocab=4width": gpt(vocab=96),
        "heads=head_dim": gpt(lo=16, head_dim=4),
        "heads=1": gpt(head_dim=24),
        "head_dim=1": gpt(head_dim=1),
        "block=width": gpt(block=24),
        "block=vocab": gpt(block=50),
        "seq=block": gpt(seq=20),
        "seq=head_dim": gpt(seq=8),
        "seq=heads": gpt(seq=3, batch=5),
        "seq=width": gpt(seq=24, block=30),
        "seq=vocab": gpt(seq=20, vocab=20, block=30),
        "batch=seq": gpt(batch=10),
        "batch=heads": gpt(batch=3, lo=24),
        "batch=1": gpt(batch=1),
        "batch=head_dim": gpt(batch=8),
        "seq=1": gpt(seq=1),
        "primes_heads": gpt(lo=77, head_dim=7, vocab=53, block=29, batch=5, seq=13),
    },
    "gpt_headgrow": {
        "generic": gpt(grow_head=3),
        "head_dim=heads": gpt(lo=16, grow_head=4),
        "heads=1": gpt(grow_head=1),
        "heads=batch=seq": gpt(grow_head=3, batch=3, seq=3),
        "head_dim=seq": gpt(grow_head=3, seq=8),
        "head_dim=vocab": gpt(grow_head=3, vocab=8),
    },
    "gpt_tied": {
        "generic": gpt(tied=True),
        "vocab=width": gpt(tied=True, vocab=24),
        "vocab=hi": gpt(tied=True, vocab=48),
        "vocab=block": gpt(tied=True, block=50),
        "block=width": gpt(tied=True, block=24),
        "batch=seq": gpt(tied=True, batch=10),
    },
    "gpt_depth": {
        "generic": gpt_depth(),
        "heads=depth_hi": gpt_depth(lo=16),
        "vocab=width": gpt_depth(vocab=24),
        "batch=depth_hi": gpt_depth(batch=2),
        "seq=depth_hi": gpt_depth(seq=2),
        "batch=seq": gpt_depth(batch=10),
    },
    "llama": {
        "generic": llama(),
        "generic2": llama(lo=80, vocab=70, seq=14, batch=4),
        "heads=kv": llama(lo=24),
        "heads_hi=kv": llama(kv=12, lo=96),
        "kv=1": llama(kv=1),
        "head_dim=kv": llama(lo=32, head_dim=4, kv=4),
        "head_dim=heads": llama(lo=64, head_dim=8, kv=2),
        "head_dim=2": llama(lo=12, head_dim=2, kv=3),
        "seq=head_dim": llama(seq=8),
        "seq=kv": llama(seq=3),
        "seq=heads": llama(seq=6),
        "batch=kv": llama(batch=3),
        "batch=seq": llama(batch=10),
        "vocab=width": llama(vocab=48),
        "vocab=3width": llama(vocab=144),
        "seq=width": llama(seq=48),
        "kv*head_dim=vocab": llama(vocab=24),
        "batch=1": llama(batch=1),
    },
    "llama_ratio": {
        "generic": llama(ratio=2),
        "ratio=1": llama(ratio=1),
        "kv=head_dim": llama(lo=64, ratio=2, head_dim=4),
        "kv=1": llama(lo=16, ratio=2),
        "ratio=head_dim": llama(lo=64, ratio=8),
    },
    "cnn": {
        "generic": cnn(),
        "generic2": cnn(lo=10, classes=11, batch=4, height=7, width=5),
        "width=channels": cnn(lo=3),
        "classes=width": cnn(classes=8),
        "classes=2width": cnn(classes=16),
        "classes=1": cnn(classes=1),
        "H=W": cnn(height=6, width=6),
        "H=W=3": cnn(height=3, width=3),
        "H=W=1": cnn(height=1, width=1),
        "H=1": cnn(height=1),
        "batch=width": cnn(batch=8),
        "batch=channels": cnn(batch=3),
        "batch=H": cnn(batch=6),
        "batch=1": cnn(batch=1),
        "width=9": cnn(lo=9),
        "width=27": cnn(lo=27),
        "primes": cnn(lo=7, classes=11, batch=13, height=5, width=17),
    },
    "two_width": {
        "generic": two_width(),
        "w2=2w": two_width(w2=(48, 96)),
        "w2=w": two_width(w2=(24, 48)),
        "w2=w_hi_lo": two_width(w=(24, 48), w2=(48, 72)),
        "w=2w2": two_width(w=(80, 160)),
        "w2=d_out": two_width(w2=(5, 10)),
        "w=d_in": two_width(w=(7, 14)),
        "w2=1": two_width(w2=(1, 2)),
        "batch=w2": two_width(batch=40),
        "primes": two_width(w=(11, 22), w2=(13, 26), d_in=17, d_out=19, batch=23),
    },
    "pool": {
        "generic": pool(),
        "seq=d_in": pool(seq=7),
        "seq=width": pool(seq=24),
        "seq=d_out": pool(seq=5),
        "seq=1": pool(seq=1),
        "batch=seq": pool(batch=11),
        "batch=seq=d_in=d_out": pool(batch=6, seq=6, d_in=6, d_out=6),
        "d_out=1": pool(d_out=1),
        "all=24": pool(batch=24, seq=24, d_in=24, d_out=24),
    },
    "lora": {
        "generic": lora(),
        "rank=1": lora(rank=1),
        "rank=d_out": lora(rank=5),
        "rank=d_in": lora(rank=7),
        "rank=batch": lora(rank=4),
        "rank=width": lora(rank=24),
        "d_in=width": lora(d_in=24),
    },
    "concat": {
        "generic": concat(),
        "side=width": concat(side=24),
        "side=hi": concat(side=48),
        "side=d_in": concat(side=7),
        "side=d_out": concat(side=5),
        "side=1": concat(side=1),
        "side=batch": concat(side=3),
        "width+side=hi": concat(lo=12, side=12),
    },
    "vit": {
        "generic": vit(),
        "patch=channels": vit(patch=3),
        "tokens=width": vit(lo=16, grid=4),
        "tokens=head_dim": vit(lo=27, head_dim=9),
        "heads=head_dim": vit(lo=16, head_dim=4),
        "heads=grid=channels": vit(),
        "classes=width": vit(classes=24),
        "classes=tokens": vit(classes=9),
        "batch=tokens": vit(batch=9),
        "patch=1": vit(patch=1),
        "grid=1": vit(grid=1),
        "channels=1": vit(channels=1),
        "fan_in=width": vit(lo=12, head_dim=4, patch=2, channels=3),
        "batch=heads": vit(batch=3),
    },
}


def table(case) -> dict:
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            traced = trace(**case)
            derivation = derive_for(traced.graph, ADAM)
            rules = parameterize(derivation, ADAM)
    except Exception as error:      # a refusal is an allowed outcome: recorded, not compared
        return {"refused": f"{type(error).__name__}: {error}"}
    return {"rules": {name: {field: str(getattr(rule, field)) for field in FIELDS}
                      | {"refused": bool(rule.refused)} for name, rule in rules.items()},
            "stated": sorted({assumption.name for assumption in derivation.stated}),
            "unresolved": sorted(map(str, derivation.unresolved)),
            "factors": {str(name): str(value) for name, value in derivation.factors.items()},
            "warnings": sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught}),
            "bases": {str(k): v for k, v in traced.bases.items()}}


def run_all(models) -> None:
    jobs = [(model, label) for model in models for label in CASES[model]]

    def one(job):
        done = subprocess.run([sys.executable, __file__, "one", *job], capture_output=True, text=True, timeout=3600)
        try:
            return json.loads(done.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            return {"crashed": done.stderr[-2000:]}

    out = HERE / "results.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    with ThreadPoolExecutor(4) as pool_:
        for (model, label), result in zip(jobs, pool_.map(one, jobs)):
            results.setdefault(model, {})[label] = result
            print(model, label, "refused" if "refused" in result else "crashed" if "crashed" in result else "ok",
                  flush=True)
            out.write_text(json.dumps(results, indent=1, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1] == "one":
        print(json.dumps(table(CASES[sys.argv[2]][sys.argv[3]])))
    else:
        run_all(sys.argv[2:] or list(CASES))
