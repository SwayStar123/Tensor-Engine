"""Finding repro hunt for diffusers_unet's refusal: variants of tokens->image reshape before a biased conv."""
import sys
import torch, torch.nn as nn, torch.nn.functional as F
from tensor_engine import ADAM, MSE, derive_for, parameterize, trace

class M(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        self.stem = nn.Conv2d(3, width, 1)
        self.gn0 = nn.GroupNorm(4, width)
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.lin = nn.Linear(width, width)
        self.gn = nn.GroupNorm(4, width)
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.out = nn.Conv2d(width, 3, 1, bias=False)
        self.register_buffer('freqs', torch.exp(-torch.arange(4) / 4.0))
        self.temb = nn.Linear(8, width)

    def forward(self, x, t):
        h = self.stem(x)
        res = h
        B, C, H, W = h.shape
        m = self.mode
        if "gn0" in m:
            h = self.gn0(h)
        t = h.view(B, C, H * W).transpose(1, 2)
        if "attn" in m:
            split = lambda z: z.view(B, -1, 2, C // 2).transpose(1, 2)
            t = F.scaled_dot_product_attention(split(self.q(t)), split(self.k(t)), split(self.v(t)))
            t = t.transpose(1, 2).reshape(B, -1, C)
        h = self.lin(t).transpose(-1, -2).reshape(B, C, H, W)
        if "res" in m:
            h = h + res
        if "div" in m:
            h = h / 1.0
        if "gn1" in m:
            h = self.gn(h)
        if "silu" in m:
            h = F.silu(h)
        h = self.conv(h)
        if 'temb' in m:
            a = t * self.freqs
            h = h + self.temb(torch.cat([a.sin(), a.cos()], dim=-1)[None])[:, :, None, None]
        return self.out(F.silu(h))

for mode in sys.argv[1:]:
    try:
        tr = trace(lambda w: M(w, mode), lambda m: (torch.randn(2, 3, 4, 4), torch.tensor(1)), (8, 16), {"x": "BCHW", "t": ""}, objective=MSE)
        parameterize(derive_for(tr.graph, ADAM), ADAM)
        print(mode, "ANSWERED")
    except Exception as e:
        print(mode, "REFUSED", type(e).__name__, str(e)[:300])
