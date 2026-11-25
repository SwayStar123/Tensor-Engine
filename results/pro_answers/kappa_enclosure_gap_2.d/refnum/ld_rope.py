"""ld.py with RoPE applied by position. ld.heads calls the engine's rotary on a (g, row, pos, h, c) tensor; rotary
takes dim 1 as the sequence, so it rotated by the ROW index (row S by 0, row H by angle 1, which cancels in
<q~, k~>): the reference run's forward map is NoPE attention, while ld.lipschitz_bound's D and g vectors rotate back
by position. Importing this module replaces ld.heads by the position-rotated version (everything else unchanged)."""
import math

import torch

import ld
from ld import HEAD, P, T, root, rotary


def _rot(x):
    """x (g, row, pos, h, c): rotate by the in-row position."""
    g, rows, pos, h, c = x.shape
    return rotary(x.reshape(g * rows, pos, h, c)).reshape(g, rows, pos, h, c)


def heads(c, groups, gen, dtype=torch.float32):
    r = root(c).to(dtype)

    def draw(h):
        z = torch.randn(groups, h, HEAD, T, generator=gen, dtype=dtype) @ r.T
        return z.reshape(groups, h, HEAD, 2, P).permute(0, 3, 4, 1, 2)
    q, k = draw(4), draw(1)
    qn = _rot(q * (HEAD ** 0.5 / q.norm(dim=-1, keepdim=True)))
    kn = _rot(k * (HEAD ** 0.5 / k.norm(dim=-1, keepdim=True)))
    scores = torch.einsum("grthc,grsc->ghrts", qn, kn[:, :, :, 0]) / HEAD ** 0.5
    mask = torch.ones(P, P, dtype=torch.bool).tril()
    a = scores.masked_fill(~mask, -math.inf).softmax(-1)
    return a, q, k, qn, kn


ld.heads = heads
