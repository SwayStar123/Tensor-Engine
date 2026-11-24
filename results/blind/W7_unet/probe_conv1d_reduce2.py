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
        self.v = nn.Conv1d(width, width, 1)
        self.proj_out = nn.Conv1d(width, width, 1)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        flat = x.reshape(b, c, height * width)
        if self.form == "conv1d only":
            y = self.q(flat)
        elif self.form == "conv1d + residual":
            y = flat + self.q(flat)
        elif self.form == "scaled scores":
            weight = torch.softmax(torch.einsum("bct,bcs->bts", self.q(flat), self.k(flat)) * c ** -0.5, dim=-1)
            y = flat + torch.einsum("bts,bcs->bct", weight, flat)
        elif self.form == "v projection":
            weight = torch.softmax(torch.einsum("bct,bcs->bts", self.q(flat), self.k(flat)), dim=-1)
            y = flat + torch.einsum("bts,bcs->bct", weight, self.v(flat))
        elif self.form == "proj_out":
            weight = torch.softmax(torch.einsum("bct,bcs->bts", self.q(flat), self.k(flat)), dim=-1)
            y = flat + self.proj_out(torch.einsum("bts,bcs->bct", weight, flat))
        elif self.form == "scores without residual":
            weight = torch.softmax(torch.einsum("bct,bcs->bts", self.q(flat), self.k(flat)), dim=-1)
            y = torch.einsum("bts,bcs->bct", weight, flat)
        return self.out(y.reshape(b, c, height, width))


for form in ("scaled scores", "v projection", "proj_out", "scores without residual"):
    print("=====", form, flush=True)
    try:
        trace(lambda width: Net(width, form), lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})
        print("TRACED", flush=True)
    except Exception:
        traceback.print_exc(limit=0)
