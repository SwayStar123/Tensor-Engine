"""P132's tiny byte-level dense / GDN x3 + attention / KDA x3 + attention LMs (`cl-verify-p132`
`pro_answers/verify/p132_checks/tiny.py`), with the width a parameter (heads = width / 16) so the engine can trace it.
At width 64 the build draws the same parameters in the same order as P132's. Primitives are the shipped
`delta_rule`, `bounded_decay`, `short_conv` and `kimi.KDA`; the corpora are read from a checkout of b984aea (P132's)."""
import glob
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.models.kimi import KDA
from tensor_engine.activations import bounded_decay
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.torch_ops import delta_rule

WIDTH, HD, LAYERS, SEQ, BATCH, VOCAB = 64, 16, 4, 64, 16, 256
CORPUS_ROOT = os.environ.get("CORPUS_ROOT", "")


def corpus(name):
    pats = {"prose": ["docs/*.md", "docs/research/*.md", "docs/papers/*.md"],
            "code": ["tensor_engine/*.py", "tensor_engine/*/*.py", "tests/*.py"]}[name]
    files = sorted(f for p in pats for f in glob.glob(os.path.join(CORPUS_ROOT, p)))
    if not files:
        raise FileNotFoundError(f"no {name} corpus under CORPUS_ROOT={CORPUS_ROOT!r}")
    data = b"\n".join(open(f, "rb").read() for f in files)
    t = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
    n = len(t) * 9 // 10
    return t[:n], t[n:]


def batches(tokens, n, bs, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(tokens) - SEQ - 1, (n, bs), generator=g)
    for row in idx:
        x = torch.stack([tokens[i:i + SEQ + 1] for i in row])
        yield x[:, :-1], x[:, 1:]


def rope(x):  # x (B, T, H, hd)
    T, hd = x.shape[1], x.shape[-1]
    f = 1e4 ** (-torch.arange(0, hd, 2, dtype=x.dtype) / hd)
    ang = torch.arange(T, dtype=x.dtype)[:, None] * f
    c, s = ang.cos()[None, :, None], ang.sin()[None, :, None]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


def lin(i, o):
    m = nn.Linear(i, o, bias=False)
    nn.init.normal_(m.weight, std=i ** -0.5)
    return m


class Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.heads = d // HD
        self.q, self.k, self.v, self.o = lin(d, d), lin(d, d), lin(d, d), lin(d, d)

    def forward(self, x):
        B, T, _ = x.shape
        sh = (B, T, self.heads, HD)
        q, k, v = rope(self.q(x).view(sh)), rope(self.k(x).view(sh)), self.v(x).view(sh)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class GDN(nn.Module):
    """Gated DeltaNet: per-head scalar decay, write strength, short convs, L2 q/k, head RMSNorm, sigmoid output gate."""
    def __init__(self, d):
        super().__init__()
        self.heads = h = d // HD
        self.wq, self.wk, self.wv = lin(d, d), lin(d, d), lin(d, d)
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(h, HD, 4) / 2) for _ in range(3))
        self.b_proj, self.a_proj = lin(d, h), lin(d, h)
        self.a_bias = nn.Parameter(torch.zeros(h))
        self.g_proj, self.o_proj = lin(d, d), lin(d, d)

    def forward(self, x):
        B, T, _ = x.shape
        sh = (B, T, self.heads, HD)
        q = F.normalize(F.silu(short_conv(self.wq(x).view(sh), self.q_conv)), dim=-1)
        k = F.normalize(F.silu(short_conv(self.wk(x).view(sh), self.k_conv)), dim=-1)
        v = F.silu(short_conv(self.wv(x).view(sh), self.v_conv))
        beta = torch.sigmoid(self.b_proj(x))
        decay = bounded_decay(self.a_proj(x) + self.a_bias).unsqueeze(-1)
        o = F.rms_norm(delta_rule(q, k, v, decay, beta), (HD,))
        g = torch.sigmoid(self.g_proj(x)).view(sh)
        return self.o_proj((g * o).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up, self.down = lin(d, 4 * d), lin(4 * d, d)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Layer(nn.Module):
    def __init__(self, mixer, d):
        super().__init__()
        self.d = d
        self.mix, self.mlp = mixer, MLP(d)

    def forward(self, x):
        x = x + self.mix(F.rms_norm(x, (self.d,)))
        return x + self.mlp(F.rms_norm(x, (self.d,)))


class LM(nn.Module):
    def __init__(self, arch, d=WIDTH):
        super().__init__()
        rec = {"dense": Attn, "gdn": GDN, "kda": KDA}[arch]
        self.d = d
        self.emb = nn.Embedding(VOCAB, d)
        nn.init.normal_(self.emb.weight)
        self.layers = nn.ModuleList(Layer(Attn(d) if (i % 4 == 3) else rec(d), d) for i in range(LAYERS))
        self.head = lin(d, VOCAB)

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(F.rms_norm(h, (self.d,)))


def group_of(name):
    """P132's parameter role from the module structure (same roles across architectures)."""
    if name.startswith("emb"):
        return "emb"
    if name.startswith("head"):
        return "unemb"
    if ".mlp.up" in name:
        return "mlp_in"
    if ".mlp.down" in name:
        return "mlp_out"
    if any(name.endswith(f".mix.{p}.weight") for p in "qkvo"):
        return "attn_o" if name.endswith(".o.weight") else "attn_qkv"
    if ".o_proj" in name:
        return "mix_o"
    if any(s in name for s in (".wq", ".wk", ".wv", "_conv")):
        return "mix_qkv"
    return "mix_gate"   # write strength, decay, decay bias / A, output gate


def build(arch, seed, d=WIDTH):
    torch.manual_seed(seed)
    return LM(arch, d)


def evaluate(model, val, n=12):
    with torch.no_grad():
        return sum(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                   for x, y in batches(val, n, 32, 12345)) / n


def schedule(t, steps):
    """P132's: 5% linear warmup, then cosine to 10%."""
    warm = steps // 20
    return (t + 1) / warm if t < warm else 0.1 + 0.45 * (1 + math.cos(math.pi * (t - warm) / (steps - warm)))
