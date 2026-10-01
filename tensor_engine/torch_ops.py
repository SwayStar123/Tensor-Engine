"""The primitives' computations as pure torch functions (what `GraphModel` executes).

One function per op kind, with no model state: `GraphModel._run` calls these, and differential tests
can evaluate exactly the same code against an independent reference (e.g. the executable Lean
definitions in `formal/`), so the formalized and the executed computation are the same functions.
Layouts: activations are (batch, positions, *dims); weights (*out_dims, *in_dims); attention scores
(batch, queries, keys, *lead).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

ACTIVATIONS = {"identity": lambda x: x, "relu": F.relu, "tanh": torch.tanh, "gelu": F.gelu,
               "silu": F.silu, "sigmoid": torch.sigmoid}


def linear(x: torch.Tensor, w: torch.Tensor, n_out: int, n_in: int, factor: float = 1.0,
           transpose: bool = False) -> torch.Tensor:
    """y = factor * W x over the trailing ``n_in`` dims of x (``transpose``: W^T x over ``n_out``)."""
    matrix = w.flatten(n_out).flatten(0, n_out - 1) if n_out > 1 else w.flatten(1)   # (out, in)
    if transpose:
        flat = x.flatten(-n_out) if n_out > 1 else x
        y = flat @ matrix
        out = y.unflatten(-1, w.shape[n_out:]) if n_in > 1 else y
    else:
        flat = x.flatten(-n_in) if n_in > 1 else x
        y = flat @ matrix.T
        out = y.unflatten(-1, w.shape[:n_out]) if n_out > 1 else y
    return out * factor


def bias(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x + b


def act(x: torch.Tensor, fn: str) -> torch.Tensor:
    return ACTIVATIONS[fn](x)


def norm(x: torch.Tensor, n_over: int, gain: torch.Tensor | None = None, eps: float = 1e-12,
         kind: str = "rms") -> torch.Tensor:
    """Normalise over the trailing ``n_over`` dims, optionally times a gain: "rms" (RMSNorm, entries of
    size 1) or "l2" (unit L2 norm, entries of size D^-1/2, as F.normalize / cosine-similarity attention)."""
    dims = tuple(range(-n_over, 0))
    if kind == "l2":
        out = x * torch.rsqrt(x.pow(2).sum(dims, keepdim=True) + eps)
        return out if gain is None else out * gain
    out = x * torch.rsqrt(x.pow(2).mean(dims, keepdim=True) + eps)
    return out if gain is None else out * gain


def gain(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * w            # w varies along a suffix of x's dims


def contract(q: torch.Tensor, k: torch.Tensor, n_over: int, factor: float = 1.0) -> torch.Tensor:
    """Scores: (B, Tq, *lead, d) x (B, Tk, *lead, d) -> (B, Tq, Tk, *lead), times the fused factor."""
    q = q.flatten(-n_over) if n_over > 1 else q
    k = k.flatten(-n_over) if n_over > 1 else k
    return torch.einsum("bq...d,bk...d->bqk...", q, k) * factor


def causal_softmax(scores: torch.Tensor) -> torch.Tensor:
    """Softmax over keys (dim 2), each query attending to itself and earlier positions."""
    T = scores.shape[1]
    mask = torch.ones(T, T, dtype=torch.bool, device=scores.device).tril()
    mask = mask.view(1, T, T, *([1] * (scores.dim() - 3)))
    return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=2)


def attend(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Weighted average of values: p (B, Tq, Tk, *lead), v (B, Tk, *lead, *rest) -> (B, Tq, *lead, *rest)."""
    extra = v.dim() - (p.dim() - 1)
    p = p.reshape(*p.shape, *([1] * extra))
    return (p * v.unsqueeze(1)).sum(2)


def residual(x: torch.Tensor, branch: torch.Tensor, factor: float = 1.0) -> torch.Tensor:
    return x + factor * branch


def normalized_residual(x: torch.Tensor, branch: torch.Tensor, step: torch.Tensor, factor: float = 1.0,
                        eps: float = 1e-12) -> torch.Tensor:
    """nGPT: h = x + factor * step * (branch - x), renormalised (RMS over the last dim)."""
    h = x + factor * step * (branch - x)
    return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)


def rope(x: torch.Tensor, lead: int, base: float = 10000.0) -> torch.Tensor:
    """Rotate-half RoPE over the last dim of x (B, T, *heads, d); ``lead`` = number of dims between
    T and the last."""
    T, d = x.shape[1], x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * inv[None]      # (T, d/2)
    cos, sin = angles.cos(), angles.sin()
    shape = (1, T) + (1,) * lead + (d // 2,)
    cos, sin = cos.view(shape), sin.view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
