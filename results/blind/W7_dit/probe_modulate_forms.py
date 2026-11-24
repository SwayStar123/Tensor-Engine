"""Which equivalent writings of the adaLN modulate / gate let the head split after them trace."""
import torch
import torch.nn as nn

import model as M
from tensor_engine import trace

FORMS = {
    "unsqueeze": lambda x, s, b: x * (1 + s.unsqueeze(1)) + b.unsqueeze(1),
    "index_none": lambda x, s, b: x * (1 + s[:, None, :]) + b[:, None, :],
    "expand": lambda x, s, b: x * (1 + s.unsqueeze(1)).expand_as(x) + b.unsqueeze(1).expand_as(x),
    "addcmul": lambda x, s, b: torch.addcmul(b.unsqueeze(1), x, 1 + s.unsqueeze(1)),
    "tokens_first": lambda x, s, b: (x.transpose(0, 1) * (1 + s) + b).transpose(0, 1),
    "view": lambda x, s, b: x * (1 + s.view(s.shape[0], 1, s.shape[1])) + b.view(b.shape[0], 1, b.shape[1]),
    "scale_only": lambda x, s, b: x * (1 + s.unsqueeze(1)),
    "shift_only": lambda x, s, b: x + b.unsqueeze(1),
    "one_plus_first": lambda x, s, b: x * (1 + s).unsqueeze(1) + b.unsqueeze(1),
}


class Base(nn.Module):
    FORM = "unsqueeze"

    def __init__(self, width):
        super().__init__()
        self.patch = nn.Conv2d(4, width, 2, stride=2)
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.cond = nn.Linear(8, 3 * width)
        self.attn = M.Attention(width, 2)
        self.attn2 = M.Attention(width, 2)

    def forward(self, x, c):
        h = self.patch(x).flatten(2).transpose(1, 2)
        shift, scale, gate = self.cond(c).chunk(3, dim=1)
        h = h + gate.unsqueeze(1) * self.attn(FORMS[self.FORM](self.norm(h), shift, scale))
        return self.attn2(self.norm(h))          # a head split after a gated residual


for form in FORMS:
    cls = type(form, (Base,), {"FORM": form})
    try:
        trace(cls, lambda _m: (torch.randn(2, 4, 8, 8), torch.randn(2, 8)), (32, 64), {"x": "BCHW", "c": "BF"})
        print(f"== {form}: TRACED")
    except Exception as error:
        print(f"== {form}: {type(error).__name__}: {error}")
