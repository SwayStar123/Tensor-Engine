"""Fused qkv eps along width: SOAP sizes it on the query / key rows, Muon and Shampoo on the whole matrix.

One pre-norm attention block with model.py's fused qkv Linear (rows q, k, v) and base init std, traced as
engine_case.py traces; then the quantity SOAP adds eps to at step 1 (case.md: sqrt(v_hat) = |Q_L^T G Q_R|, the r = 20
entries the rank-20 gradient fills), measured in plain torch at the engine's own SOAP inits. Exits 1 when engine and
measurement differ by > 0.25.
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import MUON, SHAMPOO, SOAP, derive_for, parameterize, trace

HEADS, BATCH, TOKENS, FEATURES, CLASSES, BASE, INIT_STD = 2, 4, 5, 8, 10, 32, 0.02
WIDTHS, SEEDS = (32, 64, 128, 256, 512), 6
RANK = BATCH * TOKENS           # the gradient's rank: one outer product per token use (case.md)


class Block(nn.Module):
    def __init__(self, width=BASE):
        super().__init__()
        self.inp = nn.Linear(FEATURES, width)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.head = nn.Linear(width, CLASSES)
        for linear in (self.inp, self.qkv, self.proj, self.head):
            nn.init.normal_(linear.weight, 0.0, INIT_STD)
            nn.init.zeros_(linear.bias)

    def forward(self, x):
        h = self.inp(x)
        b, t, d = h.shape
        q, k, v = self.qkv(self.norm(h)).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return self.head((h + self.proj(y))[:, 0])


def engine_rules(optimizer):
    traced = trace(lambda width: Block(width=width), lambda model: (torch.randn(BATCH, TOKENS, FEATURES),), None,
                   {"x": "BTF"}, axes={"width": (BASE, 2 * BASE)})
    return parameterize(derive_for(traced.graph, optimizer), optimizer)


def slope(xs, ys):
    """OLS slope of log y on log x and its standard error."""
    lx, ly = torch.tensor(xs).log(), torch.tensor(ys).log()
    dx = lx - lx.mean()
    b = (dx * (ly - ly.mean())).sum() / (dx ** 2).sum()
    resid = ly - ly.mean() - b * dx
    return b.item(), math.sqrt((resid ** 2).sum().item() / (len(xs) - 2) / (dx ** 2).sum().item())


def measure(init_exponents, width, seed):
    """Step-1 readings of qkv's gradient at the engine's inits (base std INIT_STD, times (n / 32)^exponent)."""
    torch.manual_seed(seed)
    model = Block(width)
    with torch.no_grad():
        for name, exponent in init_exponents.items():
            model.get_parameter(name).normal_(0.0, INIT_STD * (width / BASE) ** exponent)
    x = torch.randn(BATCH, TOKENS, FEATURES)
    F.cross_entropy(model(x), torch.randint(CLASSES, (BATCH,))).backward()
    g, n = model.qkv.weight.grad, width
    q_left = torch.linalg.eigh(g @ g.T)[1]         # L, R after step 1 are (1 - beta2) G G^T, (1 - beta2) G^T G
    q_right = torch.linalg.eigh(g.T @ g)[1]
    rotated = (q_left.T @ g @ q_right).abs().flatten().topk(RANK).values     # sqrt(v_hat) on its nonzero entries
    bias = model.qkv.bias.grad
    return {"qkv.weight sqrt(v_hat), rms of its 20 entries": rotated.square().mean().sqrt().item(),
            "qkv.weight ||G||_F / sqrt(20), whole matrix": g.norm().item() / math.sqrt(RANK),
            "qkv.weight ||G||_F / sqrt(20), value rows": g[2 * n:].norm().item() / math.sqrt(RANK),
            "qkv.weight ||G||_F / sqrt(20), query rows": g[:n].norm().item() / math.sqrt(RANK),
            "qkv.bias gradient rms, value rows": bias[2 * n:].square().mean().sqrt().item(),
            "qkv.bias gradient rms, query rows": bias[:n].square().mean().sqrt().item()}


torch.set_default_dtype(torch.float64)
rules = {name: engine_rules(optimizer) for name, optimizer in (("SOAP", SOAP), ("MUON", MUON), ("SHAMPOO", SHAMPOO))}
for name, by_param in rules.items():
    print(f"engine {name:8s} qkv.weight eps = {by_param['qkv.weight'].eps}   qkv.bias eps = {by_param['qkv.bias'].eps}"
          f"   qkv.weight init = {by_param['qkv.weight'].init_std}   proj.weight eps = {by_param['proj.weight'].eps}")
soap = rules["SOAP"]
init_exponents = {name: float(soap[name].init_std.get("width"))
                  for name in ("inp.weight", "qkv.weight", "proj.weight", "head.weight")}
print("measured at SOAP's init exponents", init_exponents, f"widths {WIDTHS}, {SEEDS} seeds, step-1 gradient")
runs = [(width, measure(init_exponents, width, seed)) for width in WIDTHS for seed in range(SEEDS)]
fits = {key: slope([float(w) for w, _ in runs], [m[key] for _, m in runs]) for key in runs[0][1]}
for key, (b, se) in fits.items():
    print(f"  {key:52s} width slope {b:+.3f} +- {se:.3f}")
engine = float(soap["qkv.weight"].eps.get("width"))
measured, se = fits["qkv.weight sqrt(v_hat), rms of its 20 entries"]
print(f"SOAP qkv.weight eps along width: engine {engine:+.3f}, measured {measured:+.3f} +- {se:.3f}")
if abs(engine - measured) > 0.25:
    print("MISMATCH")
    sys.exit(1)
print("MATCH")
