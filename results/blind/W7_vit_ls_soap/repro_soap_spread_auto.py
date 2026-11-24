"""SOAP with a declared spectral spread (output side 3/4, input side 1/5) at rank "auto" on a minimal traced MLP."""
from fractions import Fraction

import torch
import torch.nn as nn

from tensor_engine import derive_for, trace
from tensor_engine.calculus import Chain, Rotated


class Tiny(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(8, width)
        self.hidden = nn.Linear(width, width)
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(torch.relu(self.inp(x)))))


OPT = Chain(Rotated(True, True, rank="auto", spread=(Fraction(3, 4), Fraction(1, 5))), "soap_spread")
traced = trace(lambda width: Tiny(width=width), lambda model: (torch.randn(4, 8),), None, {"x": "BF"},
               axes={"width": (32, 64)})
derivation = derive_for(traced.graph, OPT)
print("DERIVED", derivation)
