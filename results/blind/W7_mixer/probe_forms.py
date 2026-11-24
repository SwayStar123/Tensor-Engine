"""Which spellings of a learned map across patches trace (exploration; each refusal printed, not raised)."""
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace


class Base(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 2, stride=2)
        self.head = nn.Linear(width, 10)

    def forward(self, image):
        x = self.stem(image).flatten(2).transpose(1, 2)
        return self.head(self.mix(x).mean(dim=1))


class Einsum(Base):
    def __init__(self, width):
        super().__init__(width)
        self.w = nn.Parameter(torch.randn(16, 16) / 4)

    def mix(self, x):
        return x + torch.einsum("qp,bpc->bqc", self.w, x)


class Functional(Base):
    def __init__(self, width):
        super().__init__(width)
        self.w = nn.Parameter(torch.randn(16, 16) / 4)

    def mix(self, x):
        return x + F.linear(x.transpose(1, 2), self.w).transpose(1, 2)


class Conv1x1(Base):
    def __init__(self, width):
        super().__init__(width)
        self.conv = nn.Conv1d(16, 16, 1)

    def mix(self, x):
        return x + self.conv(x)


class Raw(Base):
    def __init__(self, width):
        super().__init__(width)
        self.w = nn.Parameter(torch.randn(16, 16) / 4)

    def mix(self, x):
        return x + self.w @ x


for cls in (Einsum, Functional, Conv1x1, Raw):
    try:
        trace(lambda width: cls(width), lambda model: (torch.randn(2, 3, 8, 8),), None, {"image": "BCHW"},
              axes={"width": (32, 64)})
        print(cls.__name__, "TRACED")
    except Exception as error:
        print(cls.__name__, "->", "".join(traceback.format_exception_only(error)).strip().splitlines()[-1])
