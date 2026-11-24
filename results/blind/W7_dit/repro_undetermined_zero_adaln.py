"""Repro: DiT's final layer: a zero-init linear of the conditioning gives a shift and scale that modulate a LayerNorm
output, read by a zero-init linear. derive_for succeeds; Derivation.undetermined() is expected to return a list but
raises ValueError 'cannot capture final desiderata: variables absent from solver call' (a Python crash in a report)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, trace


class Repro(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.emb = nn.Linear(8, width)
        self.ada = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out = nn.Linear(width, 4)
        for m in (self.ada, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, c):
        shift, scale = self.ada(F.silu(self.emb(c))).chunk(2, dim=1)
        return self.out(self.norm(self.inp(x)) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))


traced = trace(Repro, lambda _m: (torch.randn(2, 4, 16), torch.randn(2, 8)), (32, 64), {"x": "BTF", "c": "BF"})
print(derive_for(traced.graph, ADAM).undetermined())
