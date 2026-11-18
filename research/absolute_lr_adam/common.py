"""Shared setup: the P131 referee's demo skeleton (`pro_answers/verify/p131_checks/demo_common.py`, imported as is) plus
the architecture variants of the ratio test. A variant is data: keyword changes to the referee's Llama build.

Requires PYTHONPATH to hold a checkout of origin/cl-131-demos and P131_DATA to point at TinyShakespeare.
"""
import contextlib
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
# classes never occur in the data)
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
}
DEFAULTS = {"width": dc.WIDTH, "mixers": ("attention",), "qk_norm": True, "res": 1.0, "ffn": 1, "out": 1.0,
            "decay_bias": llama.DECAY_BIAS, "vocab": dc.VOCAB}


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
    swiglu = type("SwiGLUx", (WideSwiGLU,), {"mult": s["ffn"]}) if s["ffn"] != 1 else llama.SwiGLU
    torch.manual_seed(seed)
    with _patched(DECAY_BIAS=s["decay_bias"], SwiGLU=swiglu):
        model = llama.Llama(s["width"], dc.DEPTH, s["vocab"], dc.SEQ, head_dim=dc.HEAD_DIM, qk_norm=s["qk_norm"],
                            mixers=s["mixers"], fast=fast)
    if s["res"] != 1.0:
        cls = type("Block", (ScaledBlock,), {"res": s["res"]})
        for block in model.blocks:
            block.__class__ = cls
    if s["out"] != 1.0:
        model.__class__ = type("Llama", (ScaledLlama,), {"out_mult": s["out"]})
    return model
