"""Convolution and pooling cases, traced from plain nn.Modules (width = channels): Conv1d and Conv2d stacks, the
Conv2d one with average or max pooling between the convolutions. The plain forwards record the traced graph's
tensors by name."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import CROSS_ENTROPY, trace

IN, OUT, KERNEL = 3, 5, 3
SEQ, SIDE = 12, 6


class Conv1(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c1 = nn.Conv1d(IN, width, KERNEL, padding=1, bias=False)
        self.c2 = nn.Conv1d(width, width, KERNEL, padding=1, bias=False)
        self.head = nn.Linear(width, OUT, bias=False)

    def forward(self, x):
        return self.head(torch.relu(self.c2(torch.relu(self.c1(x)))).mean(-1))


class Conv2(nn.Module):
    def __init__(self, width, pool):
        super().__init__()
        self.c1 = nn.Conv2d(IN, width, KERNEL, padding=1, bias=False)
        self.c2 = nn.Conv2d(width, width, KERNEL, padding=1, bias=False)
        self.pool = {"avg": nn.AvgPool2d(2), "max": nn.MaxPool2d(2), "none": nn.Identity()}[pool]
        self.head = nn.Linear(width, OUT, bias=False)

    def forward(self, x):
        return self.head(torch.relu(self.c2(self.pool(torch.relu(self.c1(x))))).mean((-2, -1)))


def traced(kind: str, batch: int):
    """The trace of a case at the training step's shape: (Traced, example input shape)."""
    if kind == "conv1d":
        shape, build, layout = (batch, IN, SEQ), Conv1, "BFT"
    else:
        shape, build, layout = (batch, IN, SIDE, SIDE), (lambda width: Conv2(width, kind.split("_")[1])), "BFHW"
    example = torch.randn(*shape)
    return trace(build, lambda model: (example,), widths=(8, 16), layouts={"x": layout}, objective=CROSS_ENTROPY), shape


def conv_shapes(kind: str, width: int) -> dict[str, tuple]:
    kernel = (KERNEL,) if kind == "conv1d" else (KERNEL, KERNEL)
    return {"c1.weight": (width, IN, *kernel), "c2.weight": (width, width, *kernel), "head.weight": (OUT, width)}


def conv_forward(w, x, kind: str):
    """x (B, F, T) or (B, F, H, W) -> (logits (B, out), tensors by the traced graph's names)."""
    conv = F.conv1d if kind == "conv1d" else F.conv2d
    t = {}
    t["c1.weight"] = conv(x, w["c1.weight"], padding=1)
    t["relu"] = h = torch.relu(t["c1.weight"])
    if kind == "conv2d_avg":
        t["pool"] = h = F.avg_pool2d(h, 2)
    elif kind == "conv2d_max":
        t["pool"] = h = F.max_pool2d(h, 2)
    t["c2.weight"] = conv(h, w["c2.weight"], padding=1)
    t["relu_1"] = torch.relu(t["c2.weight"])
    t["mean"] = t["relu_1"].flatten(2).mean(-1)
    t["head.weight"] = t["mean"] @ w["head.weight"].T
    return t["head.weight"], t
