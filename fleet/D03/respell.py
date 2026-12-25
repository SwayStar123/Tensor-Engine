"""Equivalent respellings: each pair computes the same function; the engine's rule tables must agree parameter by parameter."""
import math, sys
import torch, torch.nn as nn, torch.nn.functional as F
from tensor_engine import ADAM, MSE, derive_for, parameterize, trace
from models import TimeMLP

class Film(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        w, self.mode = width, mode
        self.time = TimeMLP(w)
        self.stem = nn.Conv2d(3, w, 3, padding=1)
        self.n = nn.GroupNorm(4, w)
        self.film = nn.Linear(w, 2 * w)
        self.c = nn.Conv2d(w, w, 3, padding=1)
        self.out = nn.Conv2d(w, 3, 1)

    def norm(self, h):
        if "manualgn" not in self.mode:
            return self.n(h)
        B, C, H, W = h.shape
        g = h.reshape(B, 4, C // 4, H, W)
        g = (g - g.mean(dim=(2, 3, 4), keepdim=True)) / torch.sqrt(g.var(dim=(2, 3, 4), keepdim=True, unbiased=False) + 1e-5)
        return g.reshape(B, C, H, W) * self.n.weight[None, :, None, None] + self.n.bias[None, :, None, None]

    def forward(self, x, t):
        m = self.mode
        h = self.stem(x)
        e = self.film(self.time(t))
        C = h.shape[1]
        if "slice" in m:
            g, b = e[:, :C], e[:, C:]
        elif "split" in m:
            g, b = torch.split(e, C, dim=1)
        else:
            g, b = e.chunk(2, dim=1)
        hn = self.norm(h)
        if "addcmul" in m:
            h = torch.addcmul(b[:, :, None, None], hn, g[:, :, None, None])
        elif "unsq" in m:
            h = g.unsqueeze(-1).unsqueeze(-1) * hn + b.unsqueeze(-1).unsqueeze(-1)
        elif "view" in m:
            h = hn * g.view(-1, C, 1, 1) + b.view(-1, C, 1, 1)
        else:
            h = hn * g[:, :, None, None] + b[:, :, None, None]
        if "sigmoid" in m:
            a = self.c(h * torch.sigmoid(h))
        else:
            a = self.c(F.silu(h))
        if "rsqrt2" in m:      # NOT equivalent to base: control, (2a)/2 spelled out
            a = (a + a) / 2
        return self.out(F.silu(a))

def table(mode):
    tr = trace(lambda w: Film(w, mode), lambda m: (torch.randn(4, 3, 8, 8), torch.tensor([1, 250, 500, 999])), (8, 16),
               {"x": "BCHW", "t": "B"}, objective=MSE)
    rules = parameterize(derive_for(tr.graph, ADAM), ADAM)
    return {k: str((v.shape, v.multiplier, v.init_std, v.lr, v.eps, v.weight_decay, v.one_minus_beta1, v.one_minus_beta2)) for k, v in rules.items()}

base = table("base")
for mode in sys.argv[1:]:
    try:
        got = table(mode)
    except Exception as e:
        print(mode, "REFUSED", type(e).__name__, str(e)[:300])
        continue
    diff = {k: (base.get(k), got.get(k)) for k in set(base) | set(got) if base.get(k) != got.get(k)}
    print(mode, "SAME" if not diff else f"DIFF {len(diff)}")
    for k, (a, b) in sorted(diff.items()):
        print("   ", k, "\n      base:", str(a)[:400], "\n      got: ", str(b)[:400])
