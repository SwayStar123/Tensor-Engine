"""Shared model for the S03 repros: the README quickstart MLP traced along width."""
import warnings
import torch
from torch import nn
from tensor_engine import MSE, trace

warnings.simplefilter("ignore")


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def graph():
    x = torch.randn(32, 8)
    return trace(MLP, lambda model: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE).graph


def table(d):
    return {name: (str(r.sigma), str(r.mu)) for name, r in d.params.items()}
