import torch
import torch.nn as nn

from tensor_engine import trace


class FiLM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, padding=1)
        self.emb = nn.Linear(4, 2 * width)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x, cond):
        scale, shift = self.emb(cond).chunk(2, dim=1)
        return self.out(self.conv(x) * (1 + scale[:, :, None, None]) + shift[:, :, None, None])


trace(FiLM, lambda m: (torch.randn(2, 3, 4, 4), torch.randn(2, 4)), (8, 16), {"x": "BCHW", "cond": "BF"})
print("TRACED")
