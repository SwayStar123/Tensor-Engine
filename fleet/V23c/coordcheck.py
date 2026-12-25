"""3-seed coordinate check of a width parameterization of the DiT block.

A parameterization maps each parameter name to (init-variance exponent or None for zero init, lr exponent), relative to
base width N0 where the init std is PyTorch's default (zero-init layers stay zero) and lr = base lr. The statistic per
parameter is rms over output coordinates of ΔW·x (W_T - W_0 applied to the layer's step-T input; ΔE[y] for the
embedding, Δb for biases) after T steps; its log-log slope in width is 0 under a correct (maximal, stable) rule.
"""
import math, os, sys
import torch
from torch import nn
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dit import DiT, C, IMG, CLASSES, HEADS

N0, WIDTHS, SEEDS = 32, (32, 64, 128, 256, 512), (0, 1, 2)
T = int(os.environ.get("CC_STEPS", 4))     # steps before the statistic is read


def newton_schulz(g, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if tall else x


class Opt:
    """sgd / adam / sign (Lion) / muon (matrices orthogonalised; vectors and the embedding as declared by `vec`)."""
    def __init__(self, kind, params, lrs, vec="adam"):
        self.kind, self.params, self.lrs, self.vec, self.t = kind, params, lrs, vec, 0
        self.m = {p: torch.zeros_like(p) for p in params}
        self.v = {p: torch.zeros_like(p) for p in params}

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, lr in zip(self.params, self.lrs):
            g = p.grad
            kind = self.kind
            if kind == "muon" and (p.ndim != 2 or getattr(p, "is_embedding", False)):
                kind = self.vec
            if kind == "sgd":
                p -= lr * g
            elif kind == "adam":
                self.m[p].mul_(0.9).add_(g, alpha=0.1)
                self.v[p].mul_(0.99).addcmul_(g, g, value=0.01)
                mh, vh = self.m[p] / (1 - 0.9 ** self.t), self.v[p] / (1 - 0.99 ** self.t)
                p -= lr * mh / (vh.sqrt() + 1e-30)
            elif kind == "sign":
                p -= lr * torch.sign(0.9 * self.m[p] + 0.1 * g)
                self.m[p].mul_(0.99).add_(g, alpha=0.01)
            elif kind == "muon":
                self.m[p].mul_(0.9).add_(g)
                o = newton_schulz(self.m[p])
                p -= lr * o
            elif kind == "colnorm":          # Muon on a vector viewed as one column: g / |g|
                self.m[p].mul_(0.9).add_(g)
                p -= lr * self.m[p] / (self.m[p].norm() + 1e-30)


@torch.no_grad()
def logits(model, x0, t, y):
    """The attention logits (scale * q.k) at these inputs."""
    got = {}
    h = model.qkv.register_forward_hook(lambda m, i, o: got.__setitem__("qkv", o))
    model(x0, t, y)
    h.remove()
    b, s, _ = got["qkv"].shape
    q, k, _ = got["qkv"].reshape(b, s, 3, HEADS, model.width // HEADS).permute(2, 0, 3, 1, 4)
    return q @ k.transpose(-2, -1) * model.attn_scale


def run(kind, rule, width, seed, base_lr, vec="adam", mup_attention=False):
    torch.manual_seed(seed)
    model = DiT(width, mup_attention=mup_attention)
    model.cls.weight.is_embedding = True
    ratio = width / N0
    with torch.no_grad():
        for name, p in model.named_parameters():
            init, _ = rule[name]
            if init is None:
                p.zero_()
            elif p.abs().sum() > 0:
                # PyTorch's default variance exponent: -1 when fan_in grows with width, else 0
                fan_in = dict(model.named_modules())[name.rsplit(".", 1)[0]].weight.shape[1]
                natural = -1.0 if name != "cls.weight" and fan_in % width == 0 else 0.0
                p.mul_(ratio ** ((init - natural) / 2))
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    lrs = [base_lr * ratio ** rule[n][1] for n in names]
    opt = Opt(kind, params, lrs, vec)
    w0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    g = torch.Generator().manual_seed(1000 + seed)
    x0 = torch.randn(16, C, IMG, IMG, generator=g)
    target = torch.randn(16, C, IMG, IMG, generator=g)
    t = torch.rand(16, generator=g) * 1000
    y = torch.randint(0, CLASSES, (16,), generator=g)
    logits0 = logits(model, x0, t, y)
    for _ in range(T):
        for p in params:
            p.grad = None
        ((model(x0, t, y) - target) ** 2).mean().backward()
        opt.step()
    inputs = {}
    hooks = [m.register_forward_hook(lambda m, i, o, k=k: inputs.__setitem__(k, i[0].detach()))
             for k, m in model.named_modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        out = model(x0, t, y)
        for h in hooks:
            h.remove()
        stat = {}
        for n, p in model.named_parameters():
            d = p - w0[n]
            mod = n.rsplit(".", 1)[0]
            if n == "cls.weight":
                stat[n] = d[y].pow(2).mean().sqrt().item()
            elif n.endswith("bias"):
                stat[n] = d.pow(2).mean().sqrt().item()
            else:
                stat[n] = (inputs[mod] @ d.T).pow(2).mean().sqrt().item()
        stat["LOGITS"] = (logits(model, x0, t, y) - logits0).pow(2).mean().sqrt().item()
        stat["OUTPUT"] = out.pow(2).mean().sqrt().item()
    return stat


def slopes(kind, rule, base_lr, vec="adam", widths=WIDTHS, mup_attention=False):
    """name -> (mean slope over seeds, per-seed slopes)."""
    per_seed = []
    for s in SEEDS:
        rows = [run(kind, rule, w, s, base_lr, vec, mup_attention) for w in widths]
        lw = torch.tensor([math.log(w) for w in widths])
        sl = {}
        for k in rows[0]:
            ly = torch.tensor([math.log(max(r[k], 1e-30)) for r in rows])
            lc = lw - lw.mean()
            sl[k] = float((lc * (ly - ly.mean())).sum() / (lc * lc).sum())
        per_seed.append(sl)
    return {k: (sum(d[k] for d in per_seed) / len(per_seed), [round(d[k], 2) for d in per_seed]) for k in per_seed[0]}
