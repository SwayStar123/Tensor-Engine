"""Control for repro_undetermined_fused_qkv: does undetermined() raise with separate q/k/v (Muon) or with fused QKV (Adam)?"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, derive_for, trace

HEADS = 2


class Block(nn.Module):
    def __init__(self, width=32, fused=True):
        super().__init__()
        self.fused = fused
        self.inp = nn.Linear(8, width)
        if fused:
            self.qkv = nn.Linear(width, 3 * width)
        else:
            self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        h = self.inp(x)
        b, t, d = h.shape
        if self.fused:
            q, k, v = self.qkv(h).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            q, k, v = (f(h).view(b, t, HEADS, d // HEADS).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return self.out(h + y).mean(1)


for fused, opt in ((False, MUON), (True, ADAM)):
    traced = trace(lambda width: Block(width=width, fused=fused), lambda model: (torch.randn(2, 4, 8),), None,
                   {"x": "BTF"}, axes={"width": (32, 64)})
    derivation = derive_for(traced.graph, opt)
    try:
        print("fused", fused, opt.name, "OK", derivation.undetermined())
    except Exception as error:
        print("fused", fused, opt.name, "RAISES", repr(error)[:300])
