"""Minimal reproducer candidate: a conv patch embed + linear head, verified along width."""
import torch
import torch.nn as nn

from tensor_engine import ADAM, validate
from tensor_engine.objectives import CROSS_ENTROPY


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.patch = nn.Conv2d(3, width, 4, stride=4)
        self.head = nn.Linear(width, 3)

    def forward(self, x):
        return self.head(self.patch(x).mean((2, 3)))


v = validate.verify(Net, lambda m: (torch.randn(2, 3, 8, 8),), {"x": "BCHW"}, ADAM, {"width": (32, 64)},
                    objective=CROSS_ENTROPY, max_seeds=8)
print("refused:", v.refused or "no")
