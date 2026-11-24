"""derivation.undetermined() on one fused-QKV attention block (timm's qkv Linear -> reshape -> permute -> unbind)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import MUON, derive_for, trace

HEADS = 2


class Block(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(8, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        h = self.inp(x)
        b, t, d = h.shape
        q, k, v = self.qkv(h).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return self.out(h + y).mean(1)


traced = trace(lambda width: Block(width=width), lambda model: (torch.randn(2, 4, 8),), None, {"x": "BTF"},
               axes={"width": (32, 64)})
derivation = derive_for(traced.graph, MUON)
print("UNDETERMINED", derivation.undetermined())
