import math
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import trace


class Net(nn.Module):
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.norm = nn.GroupNorm(4, width)
        conv = form.startswith("conv")
        self.q, self.k, self.v, self.proj_out = (nn.Conv1d(width, width, 1) if conv else nn.Linear(width, width)
                                                 for _ in range(4))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        if self.form.startswith("conv"):
            flat = x.reshape(b, c, height * width)
            h = self.norm(flat) if self.form == "conv flat norm" else self.norm(x).reshape(b, c, height * width)
            q, k, v = self.q(h), self.k(h), self.v(h)
            weight = torch.softmax(torch.einsum("bct,bcs->bts", q, k) * (c ** -0.5), dim=-1)
            a = torch.einsum("bts,bcs->bct", weight, v)
            y = (flat + self.proj_out(a)).reshape(b, c, height, width)
        else:
            tokens = self.norm(x).reshape(b, c, height * width).transpose(1, 2)
            heads = 2 if self.form == "tokens sdpa 2 heads" else 1
            q, k, v = (f(tokens).view(b, height * width, heads, c // heads).transpose(1, 2)
                       for f in (self.q, self.k, self.v))
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, height * width, c)
            y = x + self.proj_out(a).transpose(1, 2).reshape(b, c, height, width)
        return self.out(y)


for form in ("conv flat norm", "conv 4d norm", "tokens sdpa 1 head", "tokens sdpa 2 heads"):
    print("=====", form, flush=True)
    try:
        trace(lambda width: Net(width, form), lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})
        print("TRACED", flush=True)
    except Exception:
        traceback.print_exc(limit=0)
