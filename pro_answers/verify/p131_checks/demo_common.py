"""Shared setup for the P131 demo checks: the cl-131-demos skeleton (experiments/models/llama.py) at small width on
char-level text, AdamW with the demos' schedule, and the frozen-feature (linearised) variants.

Requires PYTHONPATH to hold a checkout of origin/cl-131-demos (for experiments.models.llama and tensor_engine).
"""
import math
import os

import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

DATA = os.environ.get("P131_DATA", "tinyshakespeare.txt")
WIDTH, DEPTH, HEAD_DIM, SEQ = 128, 4, 32, 32
BATCH, STEPS, WARMUP_FRAC, FINAL_FRAC = 16, 400, 0.02, 0.1
BETAS, EPS, WD = (0.9, 0.95), 1e-8, 0.1
ARCHS = {"dense": ("attention",), "gdn": ("gdn", "gdn", "gdn", "attention"), "kda": ("kda", "kda", "kda", "attention")}


def _sdpa(q, k, v, is_causal=True, enable_gqa=True, **_):
    """Math attention (identical function; CPU flash SDPA has no forward-mode AD)."""
    rep = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    T = q.shape[2]
    s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    return s.softmax(-1) @ v


F.scaled_dot_product_attention = _sdpa
from experiments.models.llama import Llama  # noqa: E402  (after the patch)


def load_text():
    raw = open(DATA, "rb").read()
    lut = torch.full((256,), -1, dtype=torch.long)
    for i, c in enumerate(sorted(set(raw))):
        lut[c] = i
    ids = lut[torch.tensor(list(raw), dtype=torch.long)]
    split = int(0.9 * len(ids))
    return ids[:split], ids[split:], int(lut.max()) + 1


TRAIN, VAL, VOCAB = load_text()


def batch(gen, n, src=None):
    src = TRAIN if src is None else src
    i = torch.randint(0, len(src) - SEQ - 1, (n,), generator=gen)
    w = torch.stack([src[j:j + SEQ + 1] for j in i.tolist()])
    return w[:, :-1], w[:, 1:]


def val_set(n=256):
    return batch(torch.Generator().manual_seed(12345), n, VAL)


def pilot_set(n=256):
    return batch(torch.Generator().manual_seed(999), n)


def make_model(arch, seed):
    torch.manual_seed(seed)
    return Llama(WIDTH, DEPTH, VOCAB, SEQ, head_dim=HEAD_DIM, mixers=ARCHS[arch], fast=True)


def lr_at(step, base):
    """2% warmup then cosine to 10% (the demos' schedule)."""
    w = max(1, int(WARMUP_FRAC * STEPS))
    if step < w:
        return base * (step + 1) / w
    t = (step - w) / max(1, STEPS - w)
    return base * (FINAL_FRAC + (1 - FINAL_FRAC) * 0.5 * (1 + math.cos(math.pi * t)))


def ce(logits, y):
    return F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())


class Frozen:
    """The model linearised at theta0: f(theta0 + d) ~ f0 + J d (frozen features)."""

    def __init__(self, model):
        self.model = model
        self.p0 = {k: v.detach().clone() for k, v in model.named_parameters()}

    def logits(self, d, x):
        f0, t = jvp(lambda p: functional_call(self.model, p, (x,)), (self.p0,), (d,))
        return f0.detach(), t
