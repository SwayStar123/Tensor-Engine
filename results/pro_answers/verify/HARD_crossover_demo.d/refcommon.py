"""Referee harness: the demo's dense Engine arm through experiments.release.arms (the shipped module path)."""
import os
import sys

sys.path.insert(0, "/tmp/ref/engine")
import numpy as np
import torch
from experiments.demos import plan
from experiments.release import arms
from experiments.release.config import RunConfig

TOKENS = os.environ.get("REF_TOKENS", "/tmp/ref/data/tokens7.npy")
HOLD = 2_000_000
_trace = arms.trace


def _trace_checked(*args, **kwargs):
    kwargs.setdefault("check", os.environ.get("TRACE_CHECK", "1") == "1")
    return _trace(*args, **kwargs)


arms.trace = _trace_checked
_tokens = None


def tokens():
    global _tokens
    if _tokens is None:
        _tokens = np.load(TOKENS, mmap_mode="r")
    return _tokens


def windows(rng, count, seq, val=False, law="real"):
    """(inputs, targets). law: real | uniform (uniform ids, uniform targets) | shuffled (real ids, targets permuted
    over the batch: unigram targets independent of the inputs) | unitarget (real ids, uniform targets)."""
    data = tokens()
    n = len(data)
    lo, hi = (n - HOLD, n - seq - 2) if val else (0, n - HOLD - seq - 2)
    offsets = rng.integers(lo, hi, size=count)
    w = torch.from_numpy(np.stack([np.asarray(data[o:o + seq + 1], dtype=np.int64) for o in offsets]))
    x, y = w[:, :-1], w[:, 1:]
    if law == "uniform":
        x = torch.from_numpy(rng.integers(0, 50304, size=tuple(x.shape)))
        y = torch.from_numpy(rng.integers(0, 50304, size=tuple(y.shape)))
    elif law == "shuffled":
        y = y.flatten()[torch.from_numpy(rng.permutation(y.numel()))].reshape(x.shape)
    elif law == "unitarget":
        y = torch.from_numpy(rng.integers(0, 50304, size=tuple(y.shape)))
    elif law != "real":
        raise ValueError(law)
    return x, y


def cfg_for(width, log2_lr, seed, batch, steps, seq, head_dim=64, trace_seqs=1, variant="dense"):
    c = plan.config(variant, "engine", width, log2_lr, seed)
    total = steps * batch * seq
    c.update(seq=seq, head_dim=head_dim, batch_seqs=batch, tokens=total, micro_seqs=batch, compile=False,
             reference={"batch_seqs": batch, "tokens": total, "trace_seqs": trace_seqs},
             name=f"ref-d{width}-lr{log2_lr:g}-s{seed}")
    return RunConfig(**c)


def build(cfg):
    return arms.build(cfg, fast=True)
