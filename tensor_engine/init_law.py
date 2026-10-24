"""Init laws: how a random parameter's entries are drawn at its rule's entry std.

``GAUSSIAN``: i.i.d. N(0, std^2), the law the engine's init claims are proved for.
``ORTHOGONAL`` (Modula's Linear / Conv init, `docs/papers/modular_norm.md` 4.6): each member matrix (rows x cols; a
vector is one column) is a Haar semi-orthogonal Q times std sqrt(max(rows, cols)): entry RMS std, operator norm exactly
std sqrt(max(rows, cols)). No derived exponent changes; why, and which constants do: findings 2026-10-23 "Orthogonal
init changes constants, not exponents" (tested, not proved).
"""
from __future__ import annotations

from typing import Callable

from .assumptions import Choice


class InitLaw(Choice):
    GAUSSIAN = "gaussian"
    ORTHOGONAL = "orthogonal"


def matrices(param, numel: Callable, transposed: bool = False) -> tuple[int, int]:
    """A stored parameter as (members, rows): storage flattens `Param.shape` (group + out + in) in order, so a member is
    numel(group) and its rows numel(out); stored transposed (in + out), the rows are its fan-in. ``numel`` sizes
    dims."""
    if not transposed:
        return numel(param.group_dims), numel(param.out_dims)
    if param.group_dims:
        raise NotImplementedError(f"{param.name}: orthogonal init of a stack of matrices stored transposed")
    return 1, numel(param.in_dims)


def orthogonal_(p, std: float, members: int, rows: int):
    """Fill ``p`` in place: ``members`` stacked (rows x numel / (members rows)) matrices, each ``ORTHOGONAL``, drawn at
    float32 or wider (torch's QR has no half-precision CPU kernel). `codegen._RUNTIME` repeats this loop."""
    import torch

    if p.numel() % (members * rows):
        raise ValueError(f"a tensor of shape {tuple(p.shape)} is not {members} matrices of {rows} rows")
    with torch.no_grad():
        for member in p.view(members, rows, -1):
            draw = torch.empty(member.shape, dtype=torch.promote_types(p.dtype, torch.float32), device=p.device)
            member.copy_(torch.nn.init.orthogonal_(draw, gain=std * max(member.shape) ** 0.5))
    return p
