"""Init laws: how a random parameter's entries are drawn at its rule's entry std.

``GAUSSIAN``: i.i.d. N(0, std^2), the law the engine's init claims are proved for.
``ORTHOGONAL`` (Modula's matrix init, `docs/papers/modular_norm.md` 4.6): each member matrix (rows x cols) is a Haar
semi-orthogonal Q times std sqrt(max(rows, cols)). Its entry RMS is exactly std and its operator norm exactly
std sqrt(max(rows, cols)); a Gaussian's is std (sqrt(rows) + sqrt(cols)) to leading order (Bai-Yin). Both laws give
E|W x|^2 = std^2 rows |x|^2 for x independent of W (rotation invariance; for rows >= cols, |W x| = std sqrt(rows) |x|
for every x) and the same order of operator norm, the two things the rules read, so every derived exponent is the same
under both. Only O(1) constants differ: the operator-norm constant (1 instead of 1 + sqrt(min / max)) and the spread of
the forward RMS. The laws' claims assume independent Gaussian entries; orthogonal entries are dependent, so for this law
the equivalence is checked by tests (`tests/test_init_law.py`), not proved.
"""
from __future__ import annotations

from .assumptions import Choice


class InitLaw(Choice):
    GAUSSIAN = "gaussian"
    ORTHOGONAL = "orthogonal"


def orthogonal_(p, std: float, members: int, rows: int):
    """Fill ``p`` in place: ``members`` stacked (rows x numel / (members rows)) matrices, each ``ORTHOGONAL``, drawn at
    float32 or wider (torch's QR has no half-precision CPU kernel)."""
    import torch

    if p.numel() % (members * rows):
        raise ValueError(f"a tensor of shape {tuple(p.shape)} is not {members} matrices of {rows} rows")
    with torch.no_grad():
        for member in p.view(members, rows, -1):
            dtype = torch.promote_types(member.dtype, torch.float32)
            draw = torch.empty(member.shape, dtype=dtype, device=member.device)
            member.copy_(torch.nn.init.orthogonal_(draw, gain=std * max(member.shape) ** 0.5))
    return p
