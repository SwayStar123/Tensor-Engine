"""Case 5: W (W^T y): the same weight read through its transpose and then itself; and a tied-embedding variant."""
import torch
from torch import nn
import torch.nn.functional as F

from tensor_engine import ADAM, CROSS_ENTROPY, trace
from common import rms, show


class Gram(nn.Module):       # head(W (W^T y)), y = inp(x)
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.w = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        y = self.inp(x)
        return self.head(F.linear(F.linear(y, self.w.weight.t()), self.w.weight))


class Fresh(Gram):           # control: two independent weights
    def __init__(self, width):
        super().__init__(width)
        self.v = nn.Linear(width, width, bias=False)

    def forward(self, x):
        y = self.inp(x)
        return self.head(F.linear(F.linear(y, self.v.weight.t()), self.w.weight))


class WideGram(nn.Module):       # z = W (W^T x), W: 8 x width, then a plain MLP on z
    def __init__(self, width):
        super().__init__()
        self.w = nn.Linear(width, 8, bias=False)
        self.inp = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def gram(self, x):
        return F.linear(F.linear(x, self.w.weight.t()), self.w.weight)

    def forward(self, x):
        return self.head(torch.tanh(self.inp(self.gram(x))))


class WideFresh(WideGram):      # control: z = W (V^T x)
    def __init__(self, width):
        super().__init__(width)
        self.v = nn.Linear(width, 8, bias=False)

    def gram(self, x):
        return F.linear(F.linear(x, self.v.weight.t()), self.w.weight)


class TiedDirect(nn.Module):     # logits = E[ids] E^T: the readout meets its own rows
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(32, width)

    def forward(self, ids):
        return F.linear(self.emb(ids), self.emb.weight)


x, ids = torch.randn(32, 8), torch.randint(0, 32, (8, 16))
for label, Net, example, layouts, kw in (
        ("W (W^T y)", Gram, lambda m: (x,), {"x": "BF"}, {}),
        ("W (V^T y) (control)", Fresh, lambda m: (x,), {"x": "BF"}, {}),
        ("W (W^T x), W 8 x width", WideGram, lambda m: (x,), {"x": "BF"}, {}),
        ("W (V^T x), W, V 8 x width (control)", WideFresh, lambda m: (x,), {"x": "BF"}, {}),
        ("E[ids] E^T (tied, direct)", TiedDirect, lambda m: (ids,), {"ids": "BT"}, {"objective": CROSS_ENTROPY})):
    print("==", label)
    try:
        traced = trace(Net, example, (32, 64), layouts, **kw)
    except Exception as e:
        print("  trace refused:", type(e).__name__, str(e)[:500])
        continue
    try:
        derivation, rules = show(traced, ADAM, stated=("independence", "Z-dot", "transpose", "tied"))
        print("  forward:", {t: str(s) for t, s in derivation.forward.items()})
        if hasattr(Net, "gram"):        # executed at the engine's own init (shipped `Traced.init_`)
            for width in (64, 256, 1024, 4096):
                torch.manual_seed(0)
                model = Net(width)
                traced.init_(model, rules, {"width": width})
                with torch.no_grad():
                    print(f"  executed width {width}: rms of the Gram read {rms(model.gram(torch.randn(256, 8))):.4f}")
    except Exception as e:
        print("  derive refused:", type(e).__name__, str(e)[:500])

print("== executed: RMS of W (W^T y) vs W (V^T y), W, V ~ N(0, 1/n), y ~ N(0, 1)")
for n in (64, 256, 1024, 4096):
    torch.manual_seed(0)
    w, v, y = torch.randn(n, n) / n ** 0.5, torch.randn(n, n) / n ** 0.5, torch.randn(16, n)
    print(f"  n {n}: same {rms(y @ w @ w.t()):.3f}  fresh {rms(y @ v @ w.t()):.3f}")
