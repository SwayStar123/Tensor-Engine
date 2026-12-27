"""The programs the read analysis is tested on (`tests/test_read_levels.py`): two projections p, q of one input, joined
along each axis a tensor has (features, positions, keys, batch, a stack's slot) and read back through a crop, a pick, a
roll, a pad, a fold, a regroup, a chunk view or a pool, so a projection a program never reads is a zero gradient the
engine must not certify."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FEATURES = 3


def cat(m, x, dim=-1):
    return torch.cat([m.p(x), m.q(x)], dim)


def stack(m, x, dim):
    return torch.stack([m.p(x), m.q(x)], dim)


def scores(m, x):
    """Two (batch, query, key) score tensors joined along their keys."""
    p, q = m.p(x), m.q(x)
    return torch.cat([p @ p.transpose(1, 2), q @ q.transpose(1, 2)], 2)


def means(m, x):
    return torch.cat([m.p(x).mean(1, keepdim=True), m.q(x).mean(1, keepdim=True)], 1)


def channels_first(z):
    return z.permute(0, 3, 1, 2)


def channels_last(z):
    return z.permute(0, 2, 3, 1)


# case name -> program (module, x) -> tensor, over a (batch, position, feature) input
SEQUENCE = {
    "cat features, first part": lambda m, x: cat(m, x)[:, :, :m.w],
    "cat features, second part": lambda m, x: cat(m, x)[:, :, m.w:],
    "cat features, one position, first part": lambda m, x: cat(m, x)[:, 0, :m.w],
    "cat features, half of the first part": lambda m, x: cat(m, x)[:, :, :m.w // 2],
    "cat features, across the join": lambda m, x: cat(m, x)[:, :, m.w // 2:m.w + m.w // 2],
    "cat positions, first part": lambda m, x: cat(m, x, 1)[:, :x.shape[1]],
    "cat positions, second part": lambda m, x: cat(m, x, 1)[:, x.shape[1]:],
    "cat positions, one position of the first": lambda m, x: cat(m, x, 1)[:, :1],
    "cat positions, one position of the second": lambda m, x: cat(m, x, 1)[:, x.shape[1]:x.shape[1] + 1],
    "stack slots, first": lambda m, x: stack(m, x, 2)[:, :, 0],
    "stack slots, second": lambda m, x: stack(m, x, 2)[:, :, 1],
    "stack slots, first kept as a slice": lambda m, x: stack(m, x, 2)[:, :, :1],
    "stack positions, first": lambda m, x: stack(m, x, 1)[:, 0],
    "stack positions, second": lambda m, x: stack(m, x, 1)[:, 1],
    "cat features, cropped from the start": lambda m, x: cat(m, x)[:, 1:][:, 0, :m.w],
    "cat features, cropped to the end": lambda m, x: cat(m, x)[:, :x.shape[1]][:, 0, :m.w],
    "cat features, rolled along positions": lambda m, x: torch.roll(cat(m, x), 1, 1)[:, 0, :m.w],
    "cat features, cropped by a negative pad": lambda m, x: F.pad(cat(m, x), (0, 0, -1, 0))[:, 0, :m.w],
    "cat features, regrouped in slots": lambda m, x: cat(m, x).reshape(x.shape[0], -1, 2, m.w)[:, :, :1],
    "cat features, unbound by slot": lambda m, x: cat(m, x).reshape(x.shape[0], -1, 2, m.w).unbind(2)[0],
    "cat features, chunked, first": lambda m, x: cat(m, x).chunk(2, -1)[0],
    "cat features, chunked, second": lambda m, x: cat(m, x).chunk(2, -1)[1],
    "position means joined, folded, first": lambda m, x: means(m, x).flatten(1)[:, :m.w],
    "position means joined, folded, second": lambda m, x: means(m, x).flatten(1)[:, m.w:],
    "cat keys, first part": lambda m, x: scores(m, x)[:, :, :x.shape[1]],
    "cat keys, second part": lambda m, x: scores(m, x)[:, :, x.shape[1]:],
    # literal bounds at the batch of 2 every run executes: a bound read from x.shape[0] is a batch extent baked in
    "cat batch, first part": lambda m, x: torch.cat([m.p(x), m.q(x)], 0)[:2],
    "cat batch, second part": lambda m, x: torch.cat([m.p(x), m.q(x)], 0)[2:],
}

# over a (batch, row, column, feature) input
IMAGE = {
    "image cat features, first part": lambda m, x: cat(m, x)[..., :m.w],
    "image cat features, second part": lambda m, x: cat(m, x)[..., m.w:],
    "image adaptive pool to two, first part": lambda m, x: channels_last(
        F.adaptive_avg_pool2d(channels_first(cat(m, x)), 2))[..., :m.w],
    "image adaptive pool to one, first part": lambda m, x: channels_last(
        F.adaptive_avg_pool2d(channels_first(cat(m, x)), 1))[..., :m.w],
    "image average pool, first part": lambda m, x: channels_last(F.avg_pool2d(channels_first(cat(m, x)), 2))[..., :m.w],
    "image average pool, second part": lambda m, x: channels_last(F.avg_pool2d(channels_first(cat(m, x)), 2))[..., m.w:],
    "image negative pad along rows, first part": lambda m, x: F.pad(cat(m, x), (0, 0, 0, 0, -1, 0))[..., :m.w],
    "image roll along rows, first part": lambda m, x: torch.roll(cat(m, x), 1, 1)[..., :m.w],
    "image rows cropped, first part": lambda m, x: cat(m, x)[:, 1:][..., :m.w],
}

# name -> (layout of x, program, an input's shape)
GRID = {**{name: ("BTF", program, (2, 4, FEATURES)) for name, program in SEQUENCE.items()},
        **{name: ("BHWF", program, (2, 4, 4, FEATURES)) for name, program in IMAGE.items()}}


class Programs(nn.Module):
    """Two bias-free projections of the input; the loss is the sum of the program's output."""

    def __init__(self, width: int, program):
        super().__init__()
        self.w = int(width)
        self.program = program
        self.p = nn.Linear(FEATURES, self.w, bias=False)
        self.q = nn.Linear(FEATURES, self.w, bias=False)

    def forward(self, x):
        return self.program(self, x).sum()
