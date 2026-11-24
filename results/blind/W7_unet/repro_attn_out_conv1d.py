import torch
import torch.nn as nn

from tensor_engine import trace


class Net(nn.Module):
    """Attention on a (batch, channels, positions) tensor with 1x1 Conv1d projections (DDPM's AttnBlock layout): the
    attention output einsum("bts,bcs->bct") read by a Conv1d."""

    def __init__(self, width):
        super().__init__()
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.q = nn.Conv1d(width, width, 1)
        self.k = nn.Conv1d(width, width, 1)
        self.proj_out = nn.Conv1d(width, width, 1)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        flat = x.reshape(b, c, height * width)
        weight = torch.softmax(torch.einsum("bct,bcs->bts", self.q(flat), self.k(flat)), dim=-1)
        y = flat + self.proj_out(torch.einsum("bts,bcs->bct", weight, flat))
        return self.out(y.reshape(b, c, height, width))


trace(Net, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})
print("TRACED")
