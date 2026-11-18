"""Shared setup: the P131 referee's demo skeleton (`pro_answers/verify/p131_checks/demo_common.py`, imported as is) plus
the architecture variants of the ratio test. A variant is data: keyword changes to the referee's Llama build.

Requires PYTHONPATH to hold a checkout of origin/cl-131-demos and P131_DATA to point at TinyShakespeare.
"""
import contextlib
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "pro_answers", "verify", "p131_checks"))

import demo_common as dc  # noqa: E402  (patches SDPA, imports Llama)
from experiments.models import llama  # noqa: E402

from demo_common import (BATCH, BETAS, EPS, STEPS, WD, Frozen, batch, ce, lr_at, pilot_set, val_set)  # noqa: E402,F401

HYBRID = ("gdn", "gdn", "gdn", "attention")
KDA = ("kda", "kda", "kda", "attention")
# width, mixers, qk_norm, res (every block's mixer and FFN output x res), ffn (FFN hidden / Llama's 11w/4),
# out (logit multiplier), decay_bias (delta mixers' decay-logit init), vocab (embedding and output classes; padding
# classes never occur in the data), depth (blocks), head_dim (heads = width / head_dim), mlp ("swiglu" or "gelu":
# GELU MLP of hidden 4w), tied (the embedding shares the head's weight, the head's init), batch, steps, lr_unit (every
# group's lr factor x lr_unit and the schedule / lr_unit: per-step lrs unchanged), bias_correction (Adam's)
VARIANTS = {
    "dense": {},
    "gdn": {"mixers": HYBRID},
    "kda": {"mixers": KDA},
    "dense_w32": {"width": 32},
    "dense_res4": {"res": 0.25},
    "dense_noqk": {"qk_norm": False},
    "dense_ffn4": {"ffn": 4},
    "dense_out8": {"out": 0.125},
    "gdn_w32": {"mixers": HYBRID, "width": 32},
    "gdn_res4": {"mixers": HYBRID, "res": 0.25},
    "gdn_bias2": {"mixers": HYBRID, "decay_bias": 2.0},
    "gdn_bias8": {"mixers": HYBRID, "decay_bias": -8.0},
    "dense_pad8": {"vocab": 8 * dc.VOCAB},
    "dense_pad64": {"vocab": 64 * dc.VOCAB},
    # the pre-registered replication (research/model_kappa_replication/PREREGISTRATION.md)
    "dense_d2": {"depth": 2},
    "dense_d8": {"depth": 8},
    "dense_b64": {"batch": 64},
    "dense_s1600": {"steps": 1600},
    "dense_h8": {"head_dim": 16},
    "dense_gelu": {"mlp": "gelu"},
    "dense_tied": {"tied": True},
    "dense_out2": {"out": 0.5},
    "dense_out4": {"out": 0.25},
    "gdn_r11": {"mixers": ("gdn", "attention")},
    "dense_unit4": {"lr_unit": 4.0},
    "dense_nobc": {"bias_correction": False},
    # post hoc (REPORT.md): larger lr units, still bit-identical training to dense
    "dense_unit16": {"lr_unit": 16.0},
    "dense_unit64": {"lr_unit": 64.0},
}
DEFAULTS = {"width": dc.WIDTH, "mixers": ("attention",), "qk_norm": True, "res": 1.0, "ffn": 1, "out": 1.0,
            "decay_bias": llama.DECAY_BIAS, "vocab": dc.VOCAB, "depth": dc.DEPTH, "head_dim": dc.HEAD_DIM,
            "mlp": "swiglu", "tied": False, "batch": dc.BATCH, "steps": dc.STEPS, "lr_unit": 1.0,
            "bias_correction": True}


def spec(variant):
    return {**DEFAULTS, **VARIANTS[variant]}


class ScaledBlock(llama.LlamaBlock):
    """A Llama block whose mixer and FFN outputs are multiplied by the class attribute ``res`` (same parameters)."""
    res = 1.0

    def forward(self, x):
        x = x + self.res * self.mixer(self.attn_norm(x))
        return x + self.res * self.mlp(self.mlp_norm(x))


class ScaledLlama(llama.Llama):
    """Llama with logits multiplied by the class attribute ``out``."""
    out_mult = 1.0

    def forward(self, idx):
        return self.out_mult * super().forward(idx)


class WideSwiGLU(llama.SwiGLU):
    mult = 1

    def __init__(self, width):
        torch.nn.Module.__init__(self)
        hidden = self.mult * (11 * width // 4)
        self.w1 = torch.nn.Linear(width, hidden, bias=False)
        self.w3 = torch.nn.Linear(width, hidden, bias=False)
        self.w2 = torch.nn.Linear(hidden, width, bias=False)


class GELUMLP(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.w1 = torch.nn.Linear(width, 4 * width, bias=False)
        self.w2 = torch.nn.Linear(4 * width, width, bias=False)

    def forward(self, z):
        return self.w2(torch.nn.functional.gelu(self.w1(z)))


def mlp_class(s):
    if s["mlp"] == "gelu":
        return GELUMLP
    return type("SwiGLUx", (WideSwiGLU,), {"mult": s["ffn"]}) if s["ffn"] != 1 else llama.SwiGLU


def lr_at(step, base, steps=dc.STEPS):
    """`demo_common.lr_at` (2% warmup, cosine to 10%) over ``steps``."""
    w = max(1, int(dc.WARMUP_FRAC * steps))
    if step < w:
        return base * (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return base * (dc.FINAL_FRAC + (1 - dc.FINAL_FRAC) * 0.5 * (1 + math.cos(math.pi * t)))


class AdamWNoBiasCorrection(torch.optim.Optimizer):
    """torch's AdamW step without Adam's bias correction: p <- p (1 - lr wd) - lr m / (sqrt(v) + eps)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["m"], state["v"] = torch.zeros_like(p), torch.zeros_like(p)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                state["m"].lerp_(p.grad, 1 - b1)
                state["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.addcdiv_(state["m"], state["v"].sqrt().add_(group["eps"]), value=-group["lr"])


def optimizer(variant, groups):
    return (torch.optim.AdamW if spec(variant)["bias_correction"] else AdamWNoBiasCorrection)(groups)


@contextlib.contextmanager
def _patched(**attrs):
    old = {k: getattr(llama, k) for k in attrs}
    for k, v in attrs.items():
        setattr(llama, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(llama, k, v)


def make_model(variant, seed, fast=True):
    """The variant at the demo shape; the base variants draw exactly the referee's init (`demo_common.make_model`)."""
    s = spec(variant)
    torch.manual_seed(seed)
    return finish(s, build_llama(s, s["width"], s["depth"], fast))


def build_llama(s, width, depth, fast):
    with _patched(DECAY_BIAS=s["decay_bias"], SwiGLU=mlp_class(s)):
        return llama.Llama(width, depth, s["vocab"], dc.SEQ, head_dim=s["head_dim"], qk_norm=s["qk_norm"],
                           mixers=s["mixers"], fast=fast)


def finish(s, model):
    """The spec's block scale, logit multiplier and tying on a built Llama."""
    if s["res"] != 1.0:
        cls = type("Block", (ScaledBlock,), {"res": s["res"]})
        for block in model.blocks:
            block.__class__ = cls
    if s["out"] != 1.0:
        model.__class__ = type("Llama", (ScaledLlama,), {"out_mult": s["out"]})
    if s["tied"]:
        model.tok.weight = model.out.weight
    return model
