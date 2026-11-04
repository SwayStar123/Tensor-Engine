"""Bisection part 2: the remaining families."""
import sys, math
sys.path.insert(0, "results/arch_probe"); sys.path.insert(0, ".")
import torch, torch.nn as nn, torch.nn.functional as F
import models as M
from tryit import try_
from tensor_engine import torch_ops as ops
tok = lambda _m: (torch.randint(0, M.V, (2, M.T)),)
seqf = lambda _m: (torch.randn(2, M.T, 6),)
img8 = lambda _m: (torch.randn(2, 3, 8, 8),)
L = {"tokens": "BT"}; X = {"x": "BTF"}

print("== 2 positive control: engine's own torch_ops.delta_rule / short_conv on the same TokenLM")
class DR(nn.Module):
    def __init__(s, w, erase, decay, h=2):
        super().__init__(); s.h, s.dk, s.erase, s.decay = h, w // h, erase, decay
        s.q, s.k, s.v, s.o = (nn.Linear(w, w, bias=False) for _ in range(4))
        s.b = nn.Linear(w, h, bias=False); s.g = nn.Linear(w, w, bias=False)
    def forward(s, x):
        B, T, _ = x.shape; sh = (B, T, s.h, s.dk)
        q, k, v = s.q(x).view(sh), F.normalize(s.k(x).view(sh), dim=-1), s.v(x).view(sh)
        beta = torch.sigmoid(s.b(x)) if s.erase else None
        dec = torch.sigmoid(s.g(x)).view(sh) if s.decay else None
        return s.o(ops.delta_rule(q, k, v, dec, beta, erase=s.erase).reshape(B, T, -1))
try_("GLA via torch_ops.delta_rule(erase=False, decay)", lambda w: M.TokenLM(w, DR(w, False, True)), tok, L)
try_("DeltaNet via torch_ops.delta_rule(erase=True, beta)", lambda w: M.TokenLM(w, DR(w, True, False)), tok, L)
try_("Gated DeltaNet via torch_ops.delta_rule(erase, beta, decay)", lambda w: M.TokenLM(w, DR(w, True, True)), tok, L)

print("== 2c RWKV token shift")
class Shift(nn.Module):
    def __init__(s, w, mode):
        super().__init__(); s.mode = mode; s.m = nn.Parameter(torch.full((w,), 0.5)); s.l = nn.Linear(w, w)
    def forward(s, x):
        if s.mode == "F.pad": sh = F.pad(x, (0, 0, 1, 0))[:, :M.T]
        elif s.mode == "cat_zeros": sh = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
        elif s.mode == "ZeroPad2d": sh = nn.ZeroPad2d((0, 0, 1, 0))(x)[:, :M.T]
        elif s.mode == "roll_no_mask": sh = torch.roll(x, 1, 1)
        return s.l(x * s.m + sh * (1 - s.m))
for mode in ("F.pad", "cat_zeros", "roll_no_mask"):
    try_(f"token shift via {mode}", lambda w, mode=mode: M.TokenLM(w, Shift(w, mode)), tok, L)

print("== 3 recurrent")
class Cell(nn.Module):
    def __init__(s, w, h0, stack, kind="lstm"):
        super().__init__(); s.w, s.h0m, s.stack, s.kind = w, h0, stack, kind
        s.inp = nn.Linear(6, w); s.wx = nn.Linear(w, 4 * w); s.wh = nn.Linear(w, 4 * w, bias=False); s.head = nn.Linear(w, 2)
        if h0 == "param": s.h0 = nn.Parameter(torch.zeros(w)); s.c0 = nn.Parameter(torch.zeros(w))
    def forward(s, x):
        x = s.inp(x); b = x.shape[0]
        if s.h0m == "param": h, c = s.h0.expand(b, -1), s.c0.expand(b, -1)
        else: h, c = torch.zeros(b, s.w), torch.zeros(b, s.w)
        outs = []
        for t in range(M.T):
            i, f, g, o = (s.wx(x[:, t]) + s.wh(h)).chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c); outs.append(h)
        return s.head(torch.stack(outs, 1) if s.stack else h)
try_("LSTM cell unrolled, zeros h0, last state", lambda w: Cell(w, "zeros", False), seqf, X)
try_("LSTM cell unrolled, learned h0, last state", lambda w: Cell(w, "param", False), seqf, X)
try_("LSTM cell unrolled, learned h0, all states (stack)", lambda w: Cell(w, "param", True), seqf, X)
class Single(nn.Module):
    """One LSTM-cell step on a (B, F) input: no position axis."""
    def __init__(s, w):
        super().__init__(); s.w = w; s.inp = nn.Linear(6, w); s.wx = nn.Linear(w, 4 * w); s.head = nn.Linear(w, 2)
    def forward(s, x):
        i, f, g, o = s.wx(s.inp(x)).chunk(4, -1)
        c = torch.sigmoid(i) * torch.tanh(g); return s.head(torch.sigmoid(o) * torch.tanh(c))
try_("single LSTM step on (B,F), h0=0 folded away", lambda w: Single(w), lambda _m: (torch.randn(2, 6),), {"x": "BF"})
class Single2(nn.Module):
    """Two steps with an explicit hidden-to-hidden matrix, input (B,F), same x each step."""
    def __init__(s, w):
        super().__init__(); s.inp = nn.Linear(6, w); s.wh = nn.Linear(w, w, bias=False); s.head = nn.Linear(w, 2)
    def forward(s, x):
        x = s.inp(x); h = torch.tanh(x); h = torch.tanh(x + s.wh(h)); return s.head(h)
try_("2-step vanilla RNN (B,F), first step peeled", lambda w: Single2(w), lambda _m: (torch.randn(2, 6),), {"x": "BF"})

print("== 4 GNN dense adjacency")
A = torch.rand(M.NN_, M.NN_).round()
class DenseGCN(nn.Module):
    def __init__(s, w, mode):
        super().__init__(); s.mode = mode; s.lin = nn.Linear(5, w, bias=False); s.lin2 = nn.Linear(w, w, bias=False); s.head = nn.Linear(w, 2)
        s.register_buffer("A", A / A.sum(1, keepdim=True).clamp(min=1))
    def forward(s, x):
        h = s.lin(x)
        if s.mode == "nodes_as_pos": h = s.A @ h
        elif s.mode == "nodes_as_pos_matmul_T": h = torch.matmul(s.A, h)
        elif s.mode == "nodes_as_pos_transpose": h = (h.t() @ s.A.t()).t()
        return s.head(s.lin2(F.relu(h)))
for mode in ("nodes_as_pos", "nodes_as_pos_transpose"):
    for lay in ("TF", "BF"):
        try_(f"dense GCN {mode}, layout {lay}", lambda w, mode=mode: DenseGCN(w, mode), lambda _m: (torch.randn(M.NN_, 5),), {"x": lay})

print("== 5 ConvNeXt bisect")
class CN(nn.Module):
    def __init__(s, w, ls, ln, dw, mlp):
        super().__init__(); s.ls, s.ln, s.dw_, s.mlp = ls, ln, dw, mlp
        s.stem = nn.Conv2d(3, w, 2, stride=2)
        s.dw = nn.Conv2d(w, w, 3, padding=1, groups=w) if dw else nn.Conv2d(w, w, 3, padding=1)
        s.norm = nn.LayerNorm(w); s.fc1 = nn.Linear(w, 4 * w); s.fc2 = nn.Linear(4 * w, w)
        s.gamma = nn.Parameter(1e-6 * torch.ones(w)); s.head = nn.Linear(w, 4)
    def forward(s, x):
        x = s.stem(x); h = s.dw(x).permute(0, 2, 3, 1)
        if s.ln: h = s.norm(h)
        if s.mlp: h = s.fc2(F.gelu(s.fc1(h)))
        if s.ls: h = h * s.gamma
        return s.head((x + h.permute(0, 3, 1, 2)).mean((2, 3)))
for kw in (dict(ls=False, ln=False, dw=True, mlp=False), dict(ls=False, ln=True, dw=True, mlp=False),
           dict(ls=False, ln=True, dw=True, mlp=True), dict(ls=True, ln=True, dw=True, mlp=True),
           dict(ls=False, ln=True, dw=False, mlp=True)):
    try_(f"ConvNeXt-ish {kw}", lambda w, kw=kw: CN(w, **kw), img8, {"x": "BCHW"})
class CN2(CN):
    def forward(s, x):
        x = s.stem(x); h = s.dw(x).permute(0, 2, 3, 1); h = s.fc2(F.gelu(s.fc1(s.norm(h))))
        h = h * s.gamma.view(1, 1, 1, -1)
        return s.head((x + h.permute(0, 3, 1, 2)).mean((2, 3)))
try_("layer scale as gamma.view(1,1,1,-1)", lambda w: CN2(w, True, True, True, True), img8, {"x": "BCHW"})
class CN3(CN):
    def forward(s, x):
        x = s.stem(x); h = s.dw(x).permute(0, 2, 3, 1); h = s.fc2(F.gelu(s.fc1(s.norm(h))))
        h = h.permute(0, 3, 1, 2) * s.gamma.view(1, -1, 1, 1)
        return s.head((x + h).mean((2, 3)))
try_("layer scale in NCHW (gamma.view(1,-1,1,1))", lambda w: CN3(w, True, True, True, True), img8, {"x": "BCHW"})
class CN4(CN):
    def __init__(s, w):
        super().__init__(w, True, True, True, True); s.gamma = nn.Parameter(torch.ones(w))
    def forward(s, x):
        x = s.stem(x); h = s.dw(x).permute(0, 2, 3, 1); h = s.fc2(F.gelu(s.fc1(s.norm(h))))
        return s.head((x + h.permute(0, 3, 1, 2)).mean((2, 3)) * s.gamma)
try_("layer scale after pooling (a (B,F) gain)", lambda w: CN4(w), img8, {"x": "BCHW"})

print("== 6 Swin bisect")
class SW(nn.Module):
    def __init__(s, w, roll, rpb, mask):
        super().__init__(); s.roll, s.rpb_on, s.mask_on = roll, rpb, mask
        s.b = M.SwinBlock(w); s.patch = nn.Conv2d(3, w, 2, stride=2); s.head = nn.Linear(w, 4)
    def forward(s, x):
        return s.head(s.b(s.patch(x).permute(0, 2, 3, 1)).mean((1, 2)))
class SwinNoRoll(M.SwinBlock):
    def forward(s, x):
        b, hh, ww, c = x.shape
        t = s.norm1(x).view(b, hh // M.WS, M.WS, ww // M.WS, M.WS, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, M.WS * M.WS, c)
        nw = t.shape[0]; qkv = s.qkv(t).view(nw, M.WS * M.WS, 3, s.h, c // s.h).permute(2, 0, 3, 1, 4)
        att = ((qkv[0] @ qkv[1].transpose(-1, -2)) / math.sqrt(c // s.h)).softmax(-1)
        o = (att @ qkv[2]).transpose(1, 2).reshape(nw, M.WS * M.WS, c)
        o = s.proj(o).view(b, hh // M.WS, ww // M.WS, M.WS, M.WS, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hh, ww, c)
        x = x + o
        return x + s.fc2(F.gelu(s.fc1(s.norm2(x))))
class SW2(SW):
    def __init__(s, w): nn.Module.__init__(s); s.b = SwinNoRoll(w); s.patch = nn.Conv2d(3, w, 2, stride=2); s.head = nn.Linear(w, 4)
try_("window attention, no roll / no bias / no mask (window partition via view+permute only)", lambda w: SW2(w), img8, {"x": "BCHW"})
class SwinBias(SwinNoRoll):
    def forward(s, x):
        b, hh, ww, c = x.shape
        t = s.norm1(x).view(b, hh // M.WS, M.WS, ww // M.WS, M.WS, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, M.WS * M.WS, c)
        nw = t.shape[0]; qkv = s.qkv(t).view(nw, M.WS * M.WS, 3, s.h, c // s.h).permute(2, 0, 3, 1, 4)
        att = (qkv[0] @ qkv[1].transpose(-1, -2)) / math.sqrt(c // s.h)
        att = (att + s.rpb[s.rpi].view(M.WS * M.WS, M.WS * M.WS, -1).permute(2, 0, 1).unsqueeze(0)).softmax(-1)
        o = (att @ qkv[2]).transpose(1, 2).reshape(nw, M.WS * M.WS, c)
        o = s.proj(o).view(b, hh // M.WS, ww // M.WS, M.WS, M.WS, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hh, ww, c)
        x = x + o
        return x + s.fc2(F.gelu(s.fc1(s.norm2(x))))
class SW3(SW):
    def __init__(s, w): nn.Module.__init__(s); s.b = SwinBias(w); s.patch = nn.Conv2d(3, w, 2, stride=2); s.head = nn.Linear(w, 4)
try_("window attention + relative position bias table (rpb[rpi] gather)", lambda w: SW3(w), img8, {"x": "BCHW"})

print("== 7 MLA bisect")
class MLA2(M.MLA):
    """Same MLA but the rope key is its own Linear (no fused kvr+rope output)."""
    def __init__(s, w):
        super().__init__(w); kvr = s.kvr; s.kv_a = nn.Linear(w, kvr, bias=False); s.k_rope_proj = nn.Linear(w, s.rope, bias=False)
    def forward(s, x):
        b = x.shape[0]
        q = s.q_b(s.q_norm(s.q_a(x))).view(b, M.T, s.h, s.nope + s.rope).transpose(1, 2)
        q_nope, q_rope = q[..., :s.nope], s.rot(q[..., s.nope:])
        kv = s.kv_b(s.kv_norm(s.kv_a(x))).view(b, M.T, s.h, s.nope + s.vdim).transpose(1, 2)
        k_nope, v = kv[..., :s.nope], kv[..., s.nope:]
        k_rope = s.rot(s.k_rope_proj(x)).unsqueeze(1).expand(-1, s.h, -1, -1)
        o = F.scaled_dot_product_attention(torch.cat([q_nope, q_rope], -1), torch.cat([k_nope, k_rope], -1), v, is_causal=True)
        return s.o(o.transpose(1, 2).reshape(b, M.T, -1))
try_("MLA with split kv_a / k_rope projections", lambda w: M.TokenLM(w, MLA2(w)), tok, L)
class MLA3(MLA2):
    def rot(s, x): return x
try_("MLA split projections, no rope rotation", lambda w: M.TokenLM(w, MLA3(w)), tok, L)

print("== 9 Perceiver bisect")
class Perc(nn.Module):
    def __init__(s, w, ln_lat, expand):
        super().__init__(); s.ln_lat, s.expand = ln_lat, expand
        s.inp = nn.Linear(6, w); s.lat = nn.Parameter(torch.randn(M.LAT, w)); s.nq = nn.LayerNorm(w)
        s.q, s.k, s.v, s.o = (nn.Linear(w, w, bias=False) for _ in range(4)); s.head = nn.Linear(w, 4); s.h = 2
    def sp(s, x): return x.view(x.shape[0], -1, s.h, x.shape[-1] // s.h).transpose(1, 2)
    def forward(s, x):
        b = x.shape[0]; kv = s.inp(x)
        lat = s.lat.unsqueeze(0).expand(b, -1, -1) if s.expand else s.lat.unsqueeze(0)
        qin = s.nq(lat) if s.ln_lat else lat
        a = F.scaled_dot_product_attention(s.sp(s.q(qin)), s.sp(s.k(kv)), s.sp(s.v(kv)))
        return s.head(s.o(a.transpose(1, 2).reshape(a.shape[0], M.LAT, -1)).mean(1))
try_("cross-attn from a (L,W) latent parameter, no LN on latents", lambda w: Perc(w, False, True), seqf, X)
try_("cross-attn from latents, LN on latents", lambda w: Perc(w, True, True), seqf, X)

print("== 11 MTP / tied / label smoothing bisect")
class TiedLogits(nn.Module):
    def __init__(s, w, k, ret):
        super().__init__(); s.emb = nn.Embedding(M.V, w); s.trunk = M.Blk(w); s.norm = nn.LayerNorm(w)
        s.heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w)) for _ in range(k)); s.lm = nn.Linear(w, M.V, bias=False)
        s.lm.weight = s.emb.weight; s.ret = ret
    def forward(s, tokens):
        h = s.trunk(s.emb(tokens)); outs = [s.lm(s.norm(h + hd(h))) for hd in s.heads]
        return outs[0] if s.ret == "first" else (outs[0] + outs[1] if s.ret == "sum" else tuple(outs))
try_("tied embedding head, logits out (1 head)", lambda w: TiedLogits(w, 1, "first"), tok, L)
try_("MTP k=2 tied head, logits summed", lambda w: TiedLogits(w, 2, "sum"), tok, L)
try_("MTP k=2 tied head, tuple of logits returned", lambda w: TiedLogits(w, 2, "tuple"), tok, L)
class CEOnly(nn.Module):
    def __init__(s, w, smooth, tgt_in):
        super().__init__(); s.emb = nn.Embedding(M.V, w); s.lm = nn.Linear(w, M.V, bias=False); s.smooth, s.tgt_in = smooth, tgt_in
    def forward(s, tokens, targets=None):
        logits = s.lm(s.emb(tokens))
        t = targets if s.tgt_in else tokens
        return F.cross_entropy(logits.reshape(-1, M.V), t.reshape(-1), label_smoothing=s.smooth)
try_("CE(label_smoothing=0.1), targets = input ids", lambda w: CEOnly(w, 0.1, False), tok, L)
try_("CE(label_smoothing=0), targets = input ids", lambda w: CEOnly(w, 0.0, False), tok, L)
try_("CE(label_smoothing=0), targets = separate input", lambda w: CEOnly(w, 0.0, True),
     lambda _m: (torch.randint(0, M.V, (2, M.T)), torch.randint(0, M.V, (2, M.T))), {"tokens": "BT", "targets": "BT"})
class MTPslice(M.MTP):
    def forward(s, tokens, targets):
        h = s.trunk(s.emb(tokens)); loss = 0.0
        for i, hd in enumerate(s.heads):
            lg = s.lm_head(s.norm(h + hd(h)))
            loss = loss + F.cross_entropy(lg[:, :M.T - i].reshape(-1, M.V), targets[:, i:].reshape(-1), label_smoothing=s.s)
        return loss
try_("MTP with slicing instead of roll, CE inside", lambda w: MTPslice(w), lambda _m: (torch.randint(0, M.V, (2, M.T)), torch.randint(0, M.V, (2, M.T))), {"tokens": "BT", "targets": "BT"})

print("== 12 CLIP bisect")
class Clip2(nn.Module):
    def __init__(s, w, scale, form):
        super().__init__(); s.i = nn.Linear(6, w); s.emb = nn.Embedding(M.V, w); s.t = nn.Linear(w, w); s.form = form
        s.ls = nn.Parameter(torch.tensor(math.log(1 / 0.07))) if scale else None
    def forward(s, image, tokens):
        i = F.normalize(s.i(image), dim=-1); t = F.normalize(s.t(s.emb(tokens).mean(1)), dim=-1)
        if s.form == "t()": lg = i @ t.t()
        elif s.form == "transpose": lg = torch.matmul(i, t.transpose(0, 1))
        elif s.form == "einsum": lg = torch.einsum("bf,cf->bc", i, t)
        elif s.form == "mul_sum_batchpairs": lg = (i.unsqueeze(1) * t.unsqueeze(0)).sum(-1)
        elif s.form == "paired_only": lg = (i * t).sum(-1, keepdim=True)
        if s.ls is not None: lg = lg * s.ls.exp()
        return lg
for form in ("t()", "transpose", "einsum", "mul_sum_batchpairs", "paired_only"):
    try_(f"CLIP logits {form}, no temperature", lambda w, form=form: Clip2(w, False, form),
         lambda _m: (torch.randn(4, 6), torch.randint(0, M.V, (4, M.T))), {"image": "BF", "tokens": "BT"})
try_("CLIP logits paired_only with learned temperature (exp)", lambda w: Clip2(w, True, "paired_only"),
     lambda _m: (torch.randn(4, 6), torch.randint(0, M.V, (4, M.T))), {"image": "BF", "tokens": "BT"})

print("== 13 VAE bisect")
class V2(nn.Module):
    def __init__(s, w, std, noise):
        super().__init__(); s.std, s.noise = std, noise
        s.enc = nn.Sequential(nn.Linear(8, w), nn.ReLU()); s.mu, s.lv = nn.Linear(w, 4), nn.Linear(w, 4)
        s.dec = nn.Sequential(nn.Linear(4, w), nn.ReLU(), nn.Linear(w, 8))
    def forward(s, x, eps=None):
        h = s.enc(x); mu = s.mu(h); sd = F.softplus(s.lv(h)) if s.std == "softplus" else torch.sigmoid(s.lv(h))
        e = eps if s.noise == "input" else (torch.randn(2, 4) if s.noise == "randn" else F.dropout(torch.ones_like(mu), 0.5, True))
        return s.dec(mu + e * sd)
try_("reparam, std=softplus, eps as input", lambda w: V2(w, "softplus", "input"), lambda _m: (torch.randn(2, 8), torch.randn(2, 4)), {"x": "BF", "eps": "BF"})
try_("reparam, std=softplus, torch.randn(2,4) in forward", lambda w: V2(w, "softplus", "randn"), lambda _m: (torch.randn(2, 8),), {"x": "BF"})
class V3(V2):
    def forward(s, x, eps=None):
        h = s.enc(x); mu = s.mu(h); lv = s.lv(h)
        return s.dec(mu + eps * torch.exp(0.5 * lv))
try_("reparam, std=exp(0.5*logvar) (the standard form), eps input", lambda w: V3(w, "softplus", "input"), lambda _m: (torch.randn(2, 8), torch.randn(2, 4)), {"x": "BF", "eps": "BF"})
class V4(V2):
    def forward(s, x):
        h = s.enc(x); mu = s.mu(h); lv = s.lv(h)
        kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        return s.dec(mu) * kl
try_("KL term only (pow, exp on activations)", lambda w: V4(w, "softplus", "input"), lambda _m: (torch.randn(2, 8),), {"x": "BF"})
