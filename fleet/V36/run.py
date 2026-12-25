"""F200-V36 runs: a small pre-norm transformer, two arms (engine rules, SP), widths x lr grid x seeds, with common
random numbers (seed s fixes init and data stream in every cell). Per run: final eval loss and step-0/step-1 covariates.

Engine arm: per-parameter init std and Adam lr exponents read from the shipped derivation golden
(tests/golden/derivation/deep.txt, `deep / adam / default`; the live trace needs the compiled verified core).
    python fleet/V36/run.py --seeds 0-15 --out runs.jsonl --jobs 4
"""
from __future__ import annotations

import argparse
import json
import math
import re
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
VOCAB, SEQ, LAYERS, HEAD, BATCH, STEPS, BASE_W = 64, 16, 2, 16, 16, 100, 64
WIDTHS = (64, 128, 256, 512)
LOG2_LRS = {"engine": tuple(range(-10, -3)), "sp": tuple(range(-11, -4))}


def golden_exponents():
    """{param: (sigma width exponent, mu width exponent)} from the engine's golden Adam derivation of `deep`."""
    text = (ROOT / "tests/golden/derivation/deep.txt").read_text()
    block = text.split("=== deep / adam / default\n")[1].split("===")[0]
    exp = lambda s: Fraction(0) if s == "1" else Fraction(re.fullmatch(r"n\^\(?(-?[\d/]+)\)?", s).group(1))  # noqa: E731
    out = {}
    for name, sig, mu in re.findall(r"param (\w+): sigma=(\S+) mu=(\S+) grad", block):
        out[name] = (float(exp(sig)), float(exp(mu)))
    return out


def source():
    """Fixed bigram source: sparse Dirichlet next-token laws (seed 0, shared by every run)."""
    g = np.random.default_rng(0)
    probs = g.dirichlet(np.full(VOCAB, 0.1), size=VOCAB)
    return torch.tensor(np.cumsum(probs, -1), dtype=torch.float32)


def sample(cdf, n, gen):
    x = torch.empty(n, SEQ + 1, dtype=torch.long)
    x[:, 0] = torch.randint(0, VOCAB, (n,), generator=gen)
    for t in range(1, SEQ + 1):
        u = torch.rand(n, 1, generator=gen)
        x[:, t] = torch.searchsorted(cdf[x[:, t - 1]], u).squeeze(1).clamp_max(VOCAB - 1)
    return x


def rms(x, g):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g


class GPT(torch.nn.Module):
    """Pre-norm transformer with the golden graph's parameter names (QK-norm, RMS norms, GELU MLP, no biases)."""

    def __init__(self, n):
        super().__init__()
        P = lambda *s: torch.nn.Parameter(torch.empty(*s))  # noqa: E731
        self.n = n
        self.p = torch.nn.ParameterDict({"embed": P(VOCAB, n), "ln_f": P(n), "unembed": P(n, VOCAB)})
        for i in range(LAYERS):
            for k, s in {"ln_attn": (n,), "W_q": (n, n), "W_k": (n, n), "W_v": (n, n), "q_norm": (HEAD,),
                         "k_norm": (HEAD,), "W_o": (n, n), "ln_mlp": (n,), "W_up": (n, 4 * n),
                         "W_down": (4 * n, n)}.items():
                self.p[f"{k}_{i}"] = P(*s)
        self.register_buffer("mask", torch.ones(SEQ, SEQ, dtype=torch.bool).tril())

    def forward(self, idx):
        p, B, T, h = self.p, idx.shape[0], idx.shape[1], self.n // HEAD
        x = p["embed"][idx]
        for i in range(LAYERS):
            a = rms(x, p[f"ln_attn_{i}"])
            split = lambda t: t.view(B, T, h, HEAD).transpose(1, 2)  # noqa: E731
            q = rms(split(a @ p[f"W_q_{i}"]), p[f"q_norm_{i}"])
            k = rms(split(a @ p[f"W_k_{i}"]), p[f"k_norm_{i}"])
            v = split(a @ p[f"W_v_{i}"])
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + o.transpose(1, 2).reshape(B, T, self.n) @ p[f"W_o_{i}"]
            x = x + F.gelu(rms(x, p[f"ln_mlp_{i}"]) @ p[f"W_up_{i}"]) @ p[f"W_down_{i}"]
        return rms(x, p["ln_f"]) @ p["unembed"]


def build(arm, n, log2_lr, gen):
    """Model + Adam groups. Engine: std = n^sigma, lr = 2^log2_lr (n/64)^mu (O(1) constants 1). SP: std 1/sqrt(fan_in)
    for matrices, N(0,1) embedding, unit gains, one global lr."""
    model = GPT(n)
    ex = golden_exponents()
    groups = []
    for name, t in model.p.items():
        base = name.rsplit("_", 1)[0] if name[-1].isdigit() else name
        sig, mu = ex[base]
        with torch.no_grad():
            if t.dim() == 1:
                t.fill_(1.0)
            elif arm == "engine":
                t.copy_(torch.randn(t.shape, generator=gen) * n ** sig)
            else:
                t.copy_(torch.randn(t.shape, generator=gen) * (1.0 if base == "embed" else t.shape[0] ** -0.5))
        scale = (n / BASE_W) ** mu if arm == "engine" else 1.0
        groups.append({"params": [t], "lr": 2.0 ** log2_lr * scale})
    return model, torch.optim.Adam(groups, betas=(0.9, 0.99), eps=1e-12)


def run(job):
    """Full run, or with `aux` only the step-0/step-1 covariates (their means E C for the control variates)."""
    arm, n, log2_lr, seed, aux = job
    torch.set_num_threads(1)
    cdf = source()
    model, opt = build(arm, n, log2_lr, torch.Generator().manual_seed(seed))
    data = torch.Generator().manual_seed(1_000_003 + seed)
    probe = sample(cdf, 32, torch.Generator().manual_seed(7))[:, :-1]
    base = [g["lr"] for g in opt.param_groups]
    warm = max(1, STEPS // 20)
    rec = {"arm": arm, "width": n, "log2_lr": log2_lr, "seed": seed}
    for step in range(STEPS):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warm)
        s = sample(cdf, BATCH, data)
        if step == 1:
            with torch.no_grad():
                rec["dlogit1"] = float((model(probe) - logits0).pow(2).mean().sqrt())
            if aux:
                return rec
        loss = F.cross_entropy(model(s[:, :-1]).flatten(0, 1), s[:, 1:].flatten())
        if step == 0:
            rec["loss0"] = loss.item()
            with torch.no_grad():
                logits0 = model(probe)
        if not torch.isfinite(loss):
            rec["val"] = float("nan")
            return rec
        opt.zero_grad()
        loss.backward()
        opt.step()
    ev = torch.Generator().manual_seed(123)
    with torch.no_grad():
        rec["val"] = float(np.mean([F.cross_entropy(model(e[:, :-1]).flatten(0, 1), e[:, 1:].flatten()).item()
                                    for e in (sample(cdf, 64, ev) for _ in range(4))]))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-15")
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--arms", default="engine,sp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--aux", action="store_true", help="covariates only")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    done = set()
    if Path(a.out).exists():
        done = {(r["arm"], r["width"], r["log2_lr"], r["seed"]) for r in map(json.loads, open(a.out))}
    jobs = [(arm, n, x, s, a.aux) for s in range(lo, hi + 1) for n in sorted(map(int, a.widths.split(",")), reverse=True)
            for arm in a.arms.split(",") for x in LOG2_LRS[arm] if (arm, n, x, s) not in done]
    with Pool(a.jobs) as pool, open(a.out, "a") as f:
        for rec in pool.imap_unordered(run, jobs):
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
