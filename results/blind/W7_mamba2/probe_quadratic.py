"""Probe: model.py with the SSD written as its quadratic masked-kernel form (Mamba-2's ssd_minimal, one chunk), its
einsums taken pairwise and the mask applied by multiplication (masked_fill is refused)."""
import torch

import engine_case
import model as M
from tensor_engine import ADAM, derive_for, format_table, parameterize

MASK = torch.tril(torch.ones(M.SEQ, M.SEQ))


class Mixer(M.Mixer):
    def ssd(self, x, dt, A, B, C):
        cs = torch.cumsum(dt * A, dim=1).transpose(1, 2)
        L = torch.exp((cs.unsqueeze(-1) - cs.unsqueeze(-2)) * MASK) * MASK
        scores = torch.einsum("bln,bsn->bls", C, B).unsqueeze(1) * L
        return torch.einsum("bhls,bshp->blhp", scores, x * dt.unsqueeze(-1))


M.Mixer = Mixer
traced = engine_case.traced_model()
derivation = derive_for(traced.graph, ADAM)
print(format_table(parameterize(derivation, ADAM)))
