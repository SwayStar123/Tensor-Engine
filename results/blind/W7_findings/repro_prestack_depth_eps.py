"""eps along depth of a parameter before the stack whose positions the loss does not read (a ViT patch embedding).

A class token is prepended to embedded tokens, L attention blocks with LayerScale follow, the head reads the class
token only: the embedding's gradient arrives through the L branches alone. Control: the head reads the mean over
positions (an identity path to the embedding). The quantity eps is added to at step 1 (Adam: |g| per entry; SOAP /
Muon / Shampoo: the gradient's singular values or their powers, the same depth exponent) is measured in plain torch at
the engine's own inits. Exits 1 when engine and measurement differ by > 0.25 on the class-token read.
"""
import math
import re
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, SHAMPOO, SOAP, derive_for, parameterize, trace

HEADS, BATCH, TOKENS, FEATURES, CLASSES, INIT_STD, LAYERSCALE_INIT = 2, 4, 4, 8, 10, 0.02, 0.1
WIDTH, DEPTHS, SEEDS = 64, (1, 2, 4, 8, 16, 32), 6


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.gamma = nn.Parameter(torch.full((width,), LAYERSCALE_INIT))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return x + self.proj(y) * self.gamma


class Model(nn.Module):
    def __init__(self, width=32, depth=1, read="cls"):
        super().__init__()
        self.read = read
        self.emb = nn.Linear(FEATURES, width)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * INIT_STD)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, CLASSES)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, INIT_STD)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1), self.emb(x)], dim=1)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.head(h[:, 0] if self.read == "cls" else h.mean(1))


def engine_rules(optimizer, read):
    traced = trace(lambda width, depth: Model(width, depth, read), lambda model: (torch.randn(BATCH, TOKENS, FEATURES),),
                   None, {"x": "BTF"}, axes={"width": (32, 64), "depth": (1, 2)})
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)
    return {traced.engine_name(name): rules[traced.engine_name(name)] for name, _ in Model().named_parameters()}


def slope(xs, ys):
    """OLS slope of log y on log x and its standard error."""
    lx, ly = torch.tensor(xs).log(), torch.tensor(ys).log()
    dx = lx - lx.mean()
    b = (dx * (ly - ly.mean())).sum() / (dx ** 2).sum()
    resid = ly - ly.mean() - b * dx
    return b.item(), math.sqrt((resid ** 2).sum().item() / (len(xs) - 2) / (dx ** 2).sum().item())


def measure(init_depth, read, depth, seed):
    """Step-1 gradient RMS of the embedding at the engine's inits (the base init times L^exponent, per parameter)."""
    torch.manual_seed(seed)
    model = Model(WIDTH, depth, read)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.mul_(depth ** init_depth[re.sub(r"^blocks\.\d+\.", "blocks.0.", name)])
    x = torch.randn(BATCH, TOKENS, FEATURES)
    F.cross_entropy(model(x), torch.randint(CLASSES, (BATCH,))).backward()
    return {"emb.weight": model.emb.weight.grad.square().mean().sqrt().item(),
            "emb.bias": model.emb.bias.grad.square().mean().sqrt().item(),
            "cls": model.cls.grad.square().mean().sqrt().item()}


torch.set_default_dtype(torch.float64)
mismatch = False
for read in ("cls", "mean"):
    rules = {name: engine_rules(optimizer, read)
             for name, optimizer in (("ADAM", ADAM), ("SOAP", SOAP), ("MUON", MUON), ("SHAMPOO", SHAMPOO))}
    for name, by_param in rules.items():
        print(f"read={read:4s} engine {name:8s} eps: emb.weight {by_param['emb.weight'].eps}   emb.bias "
              f"{by_param['emb.bias'].eps}   cls {by_param['cls'].eps}")
    adam = rules["ADAM"]
    init_depth = {name: 0.0 if rule.init_std is None else float(rule.init_std.get("depth")) for name, rule in adam.items()}
    print(f"read={read:4s} measured at the engine's init depth exponents (nonzero: "
          f"{ {k: v for k, v in init_depth.items() if v} }), width {WIDTH}, depths {DEPTHS}, {SEEDS} seeds")
    runs = [(depth, measure(init_depth, read, depth, seed)) for depth in DEPTHS for seed in range(SEEDS)]
    for key in ("emb.weight", "emb.bias", "cls"):
        measured, se = slope([float(depth) for depth, _ in runs], [m[key] for _, m in runs])
        engine = float(adam[key].eps.get("depth"))
        print(f"read={read:4s} {key:10s} step-1 gradient rms depth slope: engine {engine:+.3f}, measured "
              f"{measured:+.3f} +- {se:.3f}")
        mismatch |= read == "cls" and abs(engine - measured) > 0.25
print("MISMATCH" if mismatch else "MATCH")
sys.exit(int(mismatch))
