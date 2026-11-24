"""Probe (run against an earlier model.py: fused-free projections, nn.Conv1d convs, x split into heads; superseded):
model.py with the SSD written as its quadratic masked-kernel form (Mamba-2's ssd_minimal, one chunk), its
einsums taken pairwise and the mask applied by multiplication (masked_fill is refused), the mask a buffer (a module-level constant is refused)."""
import torch

import engine_case
import model as M
from tensor_engine import ADAM, derive_for, format_table, parameterize



class Mixer(M.Mixer):
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("mask", torch.tril(torch.ones(M.SEQ, M.SEQ)), persistent=False)

    def ssd(self, x, dt, A, B, C):
        cs = torch.cumsum(dt * A, dim=1).transpose(1, 2)
        L = torch.exp(cs).unsqueeze(-1) * torch.exp(-cs).unsqueeze(-2) * self.mask
        scores = torch.einsum("bln,bsn->bls", C, B).unsqueeze(1) * L
        y = torch.einsum("bhls,bshp->blhp", scores, x * dt.unsqueeze(-1))
        return y.reshape(y.shape[0], M.SEQ, self.inner)


M.Mixer = Mixer
traced = engine_case.traced_model()
derivation = derive_for(traced.graph, ADAM)
print(format_table(parameterize(derivation, ADAM)))
