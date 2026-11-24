"""Referee harness: the demo's Engine arm through experiments.release.arms (the shipped path), real FineWeb-Edu text.
Head dim 64 from width 256 (the demo), 16 below it."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("ENGINE_ROOT", os.path.join(os.path.dirname(__file__), "../../../..")))
from experiments.demos import plan  # noqa: E402
from experiments.release import arms  # noqa: E402
from experiments.release.config import RunConfig  # noqa: E402
from experiments.release.train import _schedule  # noqa: E402

TOKENS = os.environ["REF_TOKENS"]
VOCAB = 50304
_trace = arms.trace


def _trace_checked(*args, **kwargs):
    kwargs.setdefault("check", os.environ.get("TRACE_CHECK", "1") == "1")
    return _trace(*args, **kwargs)


arms.trace = _trace_checked


def windows(rng, count, seq, law="real"):
    """(inputs, targets). law: real | uniform (uniform ids and targets)."""
    data = np.load(TOKENS, mmap_mode="r")
    offsets = rng.integers(0, len(data) - seq - 2, size=count)
    w = torch.from_numpy(np.stack([np.asarray(data[o:o + seq + 1], dtype=np.int64) for o in offsets]))
    if law == "uniform":
        w = torch.from_numpy(rng.integers(0, VOCAB, size=tuple(w.shape)))
    return w[:, :-1], w[:, 1:]


def build(width, log2_lr, seed, batch, steps, seq, variant="dense", arm="engine"):
    """(model, groups, info, cfg) of the demo's arm at a reduced batch / sequence / horizon."""
    c = plan.config(variant, arm, width, log2_lr, seed)
    head_dim = 64 if width >= 256 else 16
    total = steps * batch * seq
    c.update(seq=seq, head_dim=head_dim, batch_seqs=batch, tokens=total, micro_seqs=batch, compile=False,
             reference={"batch_seqs": batch, "tokens": total, "trace_seqs": 1}, name=f"ref2-d{width}-s{seed}")
    cfg = RunConfig(**c)
    model, groups, info = arms.build(cfg, fast=True)
    return model, groups, info, cfg


def schedule(cfg, step, steps):
    return _schedule(step, steps, cfg.warmup_frac, cfg.final_lr_frac)


def linears(model):
    return {name: mod for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}


class InputMoments:
    """Accumulates C = X^T X of every nn.Linear's input over forward calls."""

    def __init__(self, model):
        self.c = {}
        self.hooks = [mod.register_forward_hook(self._hook(name)) for name, mod in linears(model).items()]

    def _hook(self, name):
        def hook(_mod, inputs, _out):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            self.c[name] = self.c.get(name, 0) + x.T @ x
        return hook

    def close(self):
        for hook in self.hooks:
            hook.remove()


def batch_gradient(model, x, y, micro):
    """Mean-loss gradient over the batch, accumulated in chunks of `micro` sequences; returns the loss."""
    model.zero_grad(set_to_none=True)
    total = 0.0
    for lo in range(0, len(x), micro):
        logits = model(x[lo:lo + micro])
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y[lo:lo + micro].flatten(), reduction="sum")
        (loss / x.numel()).backward()
        total += float(loss)
    return total / x.numel()


def sign_count(update, c):
    """P_eff of an executed update on input second moment C (P300 (8)): action = diag part * (1 + (2/pi)(n-1)/P_eff)."""
    n = c.shape[0]
    action = torch.einsum("ij,jk,ik->", update, c, update)
    diag = (update**2 @ torch.diagonal(c)).sum()
    return float((2 / np.pi) * (n - 1) / (action / diag - 1))
