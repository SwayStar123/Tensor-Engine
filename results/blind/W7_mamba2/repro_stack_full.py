"""Repro: model.py with its scan's states collected by one torch.stack (the reference spelling) instead of pairwise
torch.cat: the derivation's refusal in the full model."""
import torch

import engine_case
import model as M
from tensor_engine import ADAM, derive_for


class Mixer(M.Mixer):
    def ssd(self, x, dt, A, B, C):
        decay = torch.exp(dt * A).repeat_interleave(M.HEADDIM, dim=-1).unsqueeze(-1).expand(-1, -1, -1, M.D_STATE)
        write = (dt.repeat_interleave(M.HEADDIM, dim=-1) * x).unsqueeze(-1)
        write = write * B.unsqueeze(2).expand(-1, -1, self.inner, -1)
        state = write[:, 0]
        states = [state]
        for i in range(1, M.SEQ):
            state = decay[:, i] * state + write[:, i]
            states.append(state)
        return (torch.stack(states, dim=1) * C.unsqueeze(2)).sum(-1)


M.Mixer = Mixer
traced = engine_case.traced_model()
derive_for(traced.graph, ADAM)
print("derived")
