import traceback
import torch
from torch import nn
from common import *

class Conv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c1 = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.c2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
    def forward(self, x):
        return self.head(torch.relu(self.c2(torch.relu(self.c1(x)))).mean((2, 3)))
XI = torch.randn(8, 3, 6, 6)
tc = trace(Conv, lambda m: (XI,), widths=(4, 8), layouts={"x": "BCHW"}, objective=MSE)
for order in ("setup then channels_last", "channels_last target at setup"):
    try:
        if order.startswith("setup"):
            model, opt, _, _ = setup(Conv, tc)
            model.to(memory_format=torch.channels_last)
        else:
            model, opt, _, _ = setup(lambda w: Conv(w).to(memory_format=torch.channels_last), tc)
        opt.zero_grad(); model(XI.to(memory_format=torch.channels_last)).square().mean().backward(); opt.step()
        print(order, "-> step OK")
    except Exception:
        print(order, "->", "".join(traceback.format_exc().splitlines(True)[-7:]))

class Attn(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Linear(8, width, bias=False)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.register_buffer("mask", ~torch.ones(6, 6, dtype=torch.bool).tril())
    def forward(self, x):
        h = self.emb(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        logits = q @ k.transpose(-1, -2) / q.shape[-1]
        logits = logits.masked_fill(self.mask, torch.finfo(logits.dtype).min)
        return self.head(logits.softmax(-1) @ v)
XS = torch.randn(4, 6, 8)
kws = dict(widths=(4, 8), layouts={"x": "BTF"}, objective=MSE)
ta = attempt("F1 trace buffer-masked attention f32", lambda: trace(Attn, lambda m: (XS,), **kws))
with torch.autocast("cpu", dtype=torch.bfloat16):
    attempt("F3 same under bf16 autocast", lambda: trace(Attn, lambda m: (XS,), **kws))
if ta:
    def f2():
        model = Attn(64)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            h = model.emb(XS); lg = model.q(h) @ model.k(h).transpose(-1, -2)
            out = model(XS)
        return f"logits dtype {lg.dtype}; fill {torch.finfo(lg.dtype).min:.6g} vs traced {torch.finfo(torch.float32).min:.6g}; finite {bool(out.isfinite().all())}"
    attempt("F2 bf16 autocast run", f2)
