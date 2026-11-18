"""Tiny byte-level dense / 3:1 GDN-hybrid / 3:1 KDA-hybrid LMs, per-group Adam training and Adam-response kappa_g.
Imports the shipped primitives (delta_rule, bounded_decay, short_conv, kimi.KDA) from the Tensor-Engine checkout at
$TE_ROOT (default /home/user/Tensor-Engine)."""
import math, os, sys, glob
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.environ.get("TE_ROOT", "/home/user/Tensor-Engine"))
from tensor_engine.torch_ops import delta_rule
from tensor_engine.activations import bounded_decay
from tensor_engine.primitives.shortconv import short_conv
from experiments.models.kimi import KDA

D_MODEL, HEADS, HD, LAYERS, SEQ, BATCH, VOCAB = 64, 4, 16, 4, 64, 16, 256
torch.set_num_threads(1)
ROOT = os.environ.get("TE_ROOT", "/home/user/Tensor-Engine")


def corpus(name):
    pats = {"prose": ["docs/*.md", "docs/research/*.md", "docs/papers/*.md"],
            "code": ["tensor_engine/*.py", "tensor_engine/*/*.py", "tests/*.py"]}[name]
    files = sorted(f for p in pats for f in glob.glob(os.path.join(ROOT, p)))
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
        self.q, self.k, self.v, self.o = lin(d, d), lin(d, d), lin(d, d), lin(d, d)

    def forward(self, x):
        B, T, _ = x.shape
        sh = (B, T, HEADS, HD)
        q, k, v = rope(self.q(x).view(sh)), rope(self.k(x).view(sh)), self.v(x).view(sh)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class GDN(nn.Module):
    """Gated DeltaNet: per-head scalar decay, write strength, short convs, L2 q/k, head RMSNorm, sigmoid output gate."""
    def __init__(self, d):
        super().__init__()
        self.wq, self.wk, self.wv = lin(d, d), lin(d, d), lin(d, d)
        self.q_conv, self.k_conv, self.v_conv = (nn.Parameter(torch.randn(HEADS, HD, 4) / 2) for _ in range(3))
        self.b_proj, self.a_proj = lin(d, HEADS), lin(d, HEADS)
        self.a_bias = nn.Parameter(torch.zeros(HEADS))
        self.g_proj, self.o_proj = lin(d, d), lin(d, d)

    def forward(self, x):
        B, T, _ = x.shape
        sh = (B, T, HEADS, HD)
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
    def __init__(self, mixer):
        super().__init__()
        self.mix, self.mlp = mixer, MLP(D_MODEL)

    def forward(self, x):
        x = x + self.mix(F.rms_norm(x, (D_MODEL,)))
        return x + self.mlp(F.rms_norm(x, (D_MODEL,)))


class LM(nn.Module):
    def __init__(self, arch):
        super().__init__()
        rec = {"dense": Attn, "gdn": GDN, "kda": KDA}[arch]
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        nn.init.normal_(self.emb.weight)
        self.layers = nn.ModuleList(Layer(Attn(D_MODEL) if (i % 4 == 3) else rec(D_MODEL)) for i in range(LAYERS))
        self.head = lin(D_MODEL, VOCAB)

    def forward(self, x):
        h = self.emb(x)
        if hasattr(self, "row_scale"):
            h = h * self.row_scale[x].unsqueeze(-1)
        for l in self.layers:
            h = l(h)
        return self.head(F.rms_norm(h, (D_MODEL,)))


def group_of(name):
    """Parameter role from the module structure (same roles across architectures)."""
    if name.startswith("emb"):
        return "emb"
    if name.startswith("head"):
        return "unemb"
    if ".mlp.up" in name:
        return "mlp_in"
    if ".mlp.down" in name:
        return "mlp_out"
    attn = any(name.endswith(f".mix.{p}.weight") for p in "qkvo")
    if attn:
        return "attn_o" if name.endswith(".o.weight") else "attn_qkv"
    if ".o_proj" in name:
        return "mix_o"
    if any(s in name for s in (".wq", ".wk", ".wv", "_conv")):
        return "mix_qkv"
    return "mix_gate"   # write strength, decay, decay bias / A, output gate


def groups(model):
    out = {}
    for n, p in model.named_parameters():
        out.setdefault(group_of(n), []).append(p)
    return out


def build(arch, seed, row_scale=None):
    """``row_scale`` s_v: embedding row v stored as W'_v = W_v / s_v, so Adam's step on row v is s_v times the lr."""
    torch.manual_seed(seed)
    m = LM(arch)
    if row_scale is not None:
        m.register_buffer("row_scale", row_scale.clone())
        with torch.no_grad():
            m.emb.weight.div_(row_scale.unsqueeze(-1))
    return m


def evaluate(model, val, n=12):
    with torch.no_grad():
        return sum(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                   for x, y in batches(val, n, 32, 12345)) / n


def train(arch, data, lrs, seed, steps=400, return_model=False, row_scale=None):
    tr, val = data
    model = build(arch, seed, row_scale)
    gs = groups(model)
    opt = torch.optim.Adam([{"params": gs[g], "lr": lrs[g], "base": lrs[g]} for g in gs], betas=(0.9, 0.95), eps=1e-8)
    warm = steps // 20
    for t, (x, y) in enumerate(batches(tr, steps, BATCH, 1000 + seed)):
        s = (t + 1) / warm if t < warm else 0.1 + 0.45 * (1 + math.cos(math.pi * (t - warm) / (steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = pg["base"] * s
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return (float("nan"), None) if return_model else float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    v = evaluate(model, val)
    return (v, (model, opt)) if return_model else v


def kappa(model, data, direction=None, nprobe=4, seed=777, eps=1e-5, secant=False):
    """kappa_g: RMS logit movement per unit lr along group g's Adam step direction (default: the first bias-corrected
    Adam step, sign of the minibatch gradient; else ``direction[name]``), central difference in float64.
    ``secant``: the one-sided finite step (f(theta + eps U) - f(theta)) / eps at a realistic lr ``eps`` instead."""
    import copy
    tr, _ = data
    m = copy.deepcopy(model).double()
    params = dict(m.named_parameters())
    probes = list(batches(tr, nprobe, BATCH, seed))
    dirs = []
    for x, y in probes:
        if direction is None:
            m.zero_grad()
            F.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
            dirs.append({n: -params[n].grad.sign() for n in params})
        else:
            dirs.append({n: direction[n].double() for n in params})
    out = {}
    with torch.no_grad():
        for g in sorted(eps) if isinstance(eps, dict) else sorted({group_of(n) for n in params}):
            acc = 0.0
            for (x, _), d in zip(probes, dirs):
                base = m(x)
                sel = [n for n in params if group_of(n) == g]
                e = eps[g] if isinstance(eps, dict) else eps
                for n in sel:
                    params[n].add_(e * d[n])
                up = m(x)
                for n in sel:
                    params[n].sub_((1 if secant else 2) * e * d[n])
                dn = base if secant else m(x)
                if not secant:
                    for n in sel:
                        params[n].add_(e * d[n])
                acc += ((up - dn) / ((1 if secant else 2) * e)).pow(2).mean().item()
            out[g] = math.sqrt(acc / len(probes))
    return out


def adam_direction(model, opt):
    """The current Adam update direction -m_hat/(sqrt(v_hat)+eps) per parameter (unit lr)."""
    d = {}
    for pg in opt.param_groups:
        b1, b2 = pg["betas"]
        for p in pg["params"]:
            st = opt.state[p]
            t = float(st["step"])
            d[p] = -(st["exp_avg"] / (1 - b1 ** t)) / ((st["exp_avg_sq"] / (1 - b2 ** t)).sqrt() + pg["eps"])
    return {n: d[p] for n, p in model.named_parameters()}
