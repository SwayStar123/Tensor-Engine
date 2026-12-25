"""Repro: a mean pool over channels written as a Linear whose weight is the constant 1/width (frozen or trained)
is read as an iid zero-mean weight. Compares the derivation with `h.mean(-1)` and with the executed forward."""
import math
import sys
import warnings
import torch
from torch import nn
from tensor_engine import ADAM, MSE, derive_for, format_stated, format_table, parameterize, trace

warnings.simplefilter("ignore")
FIN, B = 5, 256
torch.manual_seed(0)
X = torch.randn(B, FIN)


def build(spelling, trainable=False):
    class ChannelPool(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.phi = nn.Linear(FIN, width, bias=False)
            if spelling == "linear":
                self.pool = nn.Linear(width, 1, bias=False)
                nn.init.constant_(self.pool.weight, 1 / width)
                self.pool.weight.requires_grad_(trainable)
            self.out = nn.Linear(1, 2, bias=False)

        def pooled(self, x):
            h = torch.relu(self.phi(x))
            return self.pool(h) if spelling == "linear" else h.mean(-1, keepdim=True)

        def forward(self, x):
            return self.out(self.pooled(x))
    return ChannelPool


def report(spelling, trainable=False):
    model_class = build(spelling, trainable)
    traced = trace(model_class, lambda m: (X,), (8, 16), {"x": "BF"}, objective=MSE)
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    print(f"\n===== {spelling}{' (trainable)' if trainable else ''}")
    print(format_table(rules).split("\n+")[0])
    pooled = [name for name in d.forward if name not in ("x",)]
    print("derived forward exponents:", {name: str(d.forward[name]) for name in pooled})
    if spelling == "linear":
        print("init law of pool.weight:", getattr(traced.graph.params.get("pool.weight"), "init_law", "n/a"))
    rms, weights = [], []
    for width in (64, 256, 1024):
        torch.manual_seed(1)
        model = model_class(width)
        scale = {"width": width}
        try:
            traced.apply_multipliers(model, rules, scale, factors=d.factors)
            traced.init_(model, rules, scale)
        except Exception as exc:
            print(f"setup at {width} REFUSED {type(exc).__name__}: {str(exc)[:300]}")
            return
        with torch.no_grad():
            rms.append(float(model.pooled(X).pow(2).mean().sqrt()))
        if spelling == "linear":
            w = model.pool.weight.detach()
            weights.append((float(w.mean()), float(w.std())))
    slope = (math.log(rms[-1]) - math.log(rms[0])) / math.log(1024 / 64)
    print("executed rms(pooled) at 64, 256, 1024:", [f"{r:.4f}" for r in rms], f"slope n^{slope:+.2f}")
    if weights:
        print("pool.weight (mean, std) after init_:", [(f"{m:.2e}", f"{s:.2e}") for m, s in weights])
    print("stated:", sorted(s.name for s in d.stated))


report("mean")
report("linear")
report("linear", trainable=True)
