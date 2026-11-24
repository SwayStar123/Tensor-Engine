import traceback

import torch
import torch.nn as nn

from tensor_engine import trace


class Net(nn.Module):
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.q = nn.Conv1d(width, width, 1)
        self.k = nn.Conv1d(width, width, 1)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        flat = x.reshape(b, c, height * width)
        if self.form == "conv1d only":
            y = self.q(flat)
        elif self.form == "conv1d + residual":
            y = flat + self.q(flat)
        elif self.form == "einsum scores":
            weight = torch.softmax(torch.einsum("bct,bcs->bts", self.q(flat), self.k(flat)), dim=-1)
            y = flat + torch.einsum("bts,bcs->bct", weight, flat)
        return self.out(y.reshape(b, c, height, width))


for form in ("conv1d only", "conv1d + residual", "einsum scores"):
    print("=====", form, flush=True)
    try:
        trace(lambda width: Net(width, form), lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})
        print("TRACED", flush=True)
    except Exception:
        traceback.print_exc(limit=0)
