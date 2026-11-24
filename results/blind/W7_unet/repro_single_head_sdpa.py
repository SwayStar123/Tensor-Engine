import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace


class Net(nn.Module):
    """Single-head attention over image tokens written with a head axis of size 1 (b, 1, T, c)."""

    def __init__(self, width):
        super().__init__()
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.q, self.k, self.v, self.proj = (nn.Linear(width, width) for _ in range(4))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        tokens = x.reshape(b, c, height * width).transpose(1, 2)
        q, k, v = (f(tokens).view(b, height * width, 1, c).transpose(1, 2) for f in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, height * width, c)
        return self.out(x + self.proj(a).transpose(1, 2).reshape(b, c, height, width))


trace(Net, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})
print("TRACED")
