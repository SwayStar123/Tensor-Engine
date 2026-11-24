"""Repro: DiT's unpatchify, (batch, tokens, p*p*c) -> (batch, c, H, W): a reshape splitting the token axis into the
patch grid and the features into (p, p, c). Expected: traces (a fixed relabeling of positions and features, as the
patchifying conv's flatten is); observed: FrontendError at the reshape."""
import torch
import torch.nn as nn

from tensor_engine import trace

GRID, PATCH, CHANNELS = 4, 2, 4


class Repro(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.out = nn.Linear(width, PATCH * PATCH * CHANNELS)

    def forward(self, x):
        h = self.out(self.inp(x))                                            # (batch, GRID * GRID, p * p * c)
        h = h.reshape(h.shape[0], GRID, GRID, PATCH, PATCH, CHANNELS)
        h = torch.einsum("nhwpqc->nchpwq", h)
        return h.reshape(h.shape[0], CHANNELS, GRID * PATCH, GRID * PATCH)


trace(Repro, lambda _m: (torch.randn(2, GRID * GRID, 16),), (32, 64), {"x": "BTF"})
print("TRACED")
