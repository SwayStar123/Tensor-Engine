"""Small pure-torch models for the architecture probe. Each `build(width)` returns an nn.Module; width = model dim."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 4          # fixed sequence length
V = 32         # vocab
NS = 4         # SSM state size


class TokenLM(nn.Module):
    """embedding -> mixer(x: B,T,W) -> head. The mixer is the family under test."""
    def __init__(self, width, mixer, tied=False):
        super().__init__()
        self.emb = nn.Embedding(V, width)
        self.mixer = mixer
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, V, bias=False)
        if tied:
            self.head.weight = self.emb.weight

    def forward(self, tokens):
        h = self.emb(tokens)
        h = h + self.mixer(self.norm(h))
        return self.head(h)


# ---------------- 1. Mamba ----------------
class SelectiveSSM(nn.Module):
    def __init__(self, width, mode, conv="t", expfn=torch.exp, const_A=False):
        super().__init__()
        self.mode, self.convmode, self.expfn = mode, conv, expfn
        di = 2 * width
        self.di = di
        self.in_proj = nn.Linear(width, 2 * di, bias=False)
        self.conv = nn.Conv1d(di, di, 3, groups=di, padding=2)
        self.x_proj = nn.Linear(di, 2 + 2 * NS, bias=False)     # dt_rank=2, B, C
        self.dt_proj = nn.Linear(2, di)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, NS + 1).float()).repeat(di, 1))
        if const_A:
            nn.init.constant_(self.A_log, 0.0)
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, width, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        xz = self.in_proj(x)
        xi, z = xz.chunk(2, dim=-1)
        if self.convmode == "t":
            xi = self.conv(xi.transpose(1, 2))[:, :, :t].transpose(1, 2)
        elif self.convmode == "T":
            xi = self.conv(xi.transpose(1, 2))[:, :, :T].transpose(1, 2)
        elif self.convmode == "padleft":     # causal conv via explicit left pad, padding=0
            xi = F.pad(xi.transpose(1, 2), (2, 0))
            xi = nn.functional.conv1d(xi, self.conv.weight, self.conv.bias, groups=self.di).transpose(1, 2)
        xi = F.silu(xi)
        dbc = self.x_proj(xi)
        dt, B, C = dbc[..., :2], dbc[..., 2:2 + NS], dbc[..., 2 + NS:]
        dt = F.softplus(self.dt_proj(dt))                      # B,T,di
        A = -self.expfn(self.A_log)                             # di,NS
        dA = dt.unsqueeze(-1) * A                              # B,T,di,NS
        dBx = dt.unsqueeze(-1) * B.unsqueeze(2) * xi.unsqueeze(-1)
        if self.mode == "loop":
            h = torch.zeros(b, self.di, NS)
            ys = []
            for i in range(T):
                h = self.expfn(dA[:, i]) * h + dBx[:, i]
                ys.append((h * C[:, i].unsqueeze(1)).sum(-1))
            y = torch.stack(ys, dim=1)
        elif self.mode == "cumprod":
            a = self.expfn(dA)
            P = torch.cumprod(a, dim=1)
            h = P * torch.cumsum(dBx / P, dim=1)
            y = (h * C.unsqueeze(2)).sum(-1)
        else:   # logcumsum
            cum = torch.cumsum(dA, dim=1)
            h = self.expfn(cum) * torch.cumsum(self.expfn(-cum) * dBx, dim=1)
            y = (h * C.unsqueeze(2)).sum(-1)
        y = y + xi * self.D
        return self.out_proj(y * F.silu(z))


def mamba(mode, **kw):
    return lambda w: TokenLM(w, SelectiveSSM(w, mode, **kw))


# ---------------- 2. linear attention families ----------------
class GLA(nn.Module):
    """h = 2 heads, key dim = value dim = width/2. mode: gla (data-dep decay loop), retnet (fixed decay, parallel),
    rwkv (token shift + wkv loop), delta (delta rule loop)."""
    def __init__(self, width, mode, heads=2):
        super().__init__()
        self.mode, self.h, self.dk = mode, heads, width // heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.g = nn.Linear(width, width, bias=False)
        self.beta = nn.Linear(width, heads, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.mix = nn.Parameter(torch.full((width,), 0.5))
        self.w = nn.Parameter(torch.zeros(width))
        gamma = 1 - 2.0 ** (-5 - torch.arange(heads).float())
        idx = torch.arange(T)
        D = (gamma.view(heads, 1, 1) ** (idx.view(1, T, 1) - idx.view(1, 1, T)).clamp(min=0)) * (idx.view(T, 1) >= idx.view(1, T))
        self.register_buffer("D", D)

    def heads(self, x):
        return x.view(x.shape[0], T, self.h, self.dk).transpose(1, 2)    # B,H,T,dk

    def forward(self, x):
        b = x.shape[0]
        if self.mode == "rwkv":
            shifted = F.pad(x, (0, 0, 1, 0))[:, :T]
            x = x * self.mix + shifted * (1 - self.mix)
        q, k, v = self.heads(self.q(x)), self.heads(self.k(x)), self.heads(self.v(x))
        if self.mode == "retnet":
            att = (q @ k.transpose(-1, -2)) * self.D
            out = att @ v
        else:
            S = torch.zeros(b, self.h, self.dk, self.dk)
            outs = []
            if self.mode == "gla":
                alpha = torch.sigmoid(self.heads(self.g(x)))
            if self.mode == "rwkv":
                alpha = torch.exp(-torch.exp(self.w)).view(1, self.h, self.dk)
            if self.mode == "delta":
                beta = torch.sigmoid(self.beta(x)).transpose(1, 2).unsqueeze(-1)   # B,H,T,1
                k = F.normalize(k, dim=-1)
            for i in range(T):
                if self.mode == "delta":
                    ki, vi, bi = k[:, :, i], v[:, :, i], beta[:, :, i]
                    pred = (S * ki.unsqueeze(-1)).sum(-2)                         # k^T S
                    S = S + ki.unsqueeze(-1) * (bi * (vi - pred)).unsqueeze(-2)
                else:
                    a = alpha[:, :, i] if self.mode == "gla" else alpha
                    S = a.unsqueeze(-1) * S + k[:, :, i].unsqueeze(-1) * v[:, :, i].unsqueeze(-2)
                outs.append((q[:, :, i].unsqueeze(-1) * S).sum(-2))
            out = torch.stack(outs, dim=2)
        out = out.transpose(1, 2).reshape(b, T, -1)
        if self.mode == "gla":
            out = out * F.silu(self.g(x))
        return self.o(out)


def lin_attn(mode):
    return lambda w: TokenLM(w, GLA(w, mode))


# ---------------- 3. recurrent ----------------
class SeqRNN(nn.Module):
    """cell in {lstm, gru, cell_lstm, cell_gru}; input B,T,F floats."""
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(6, width)
        if kind == "lstm":
            self.rnn = nn.LSTM(width, width, batch_first=True)
        elif kind == "gru":
            self.rnn = nn.GRU(width, width, batch_first=True)
        elif kind == "cell_lstm":
            self.wx, self.wh = nn.Linear(width, 4 * width), nn.Linear(width, 4 * width, bias=False)
        else:
            self.wx, self.wh = nn.Linear(width, 3 * width), nn.Linear(width, 3 * width)
        self.head = nn.Linear(width, 2)
        self.width = width

    def forward(self, x):
        x = self.inp(x)
        b = x.shape[0]
        if self.kind in ("lstm", "gru"):
            out = self.rnn(x)[0]
            return self.head(out)
        h = torch.zeros(b, self.width)
        c = torch.zeros(b, self.width)
        outs = []
        for t in range(T):
            if self.kind == "cell_lstm":
                i, f, g, o = (self.wx(x[:, t]) + self.wh(h)).chunk(4, dim=-1)
                c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                h = torch.sigmoid(o) * torch.tanh(c)
            else:
                xr, xz, xn = self.wx(x[:, t]).chunk(3, dim=-1)
                hr, hz, hn = self.wh(h).chunk(3, dim=-1)
                r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
                n = torch.tanh(xn + r * hn)
                h = (1 - z) * n + z * h
            outs.append(h)
        return self.head(torch.stack(outs, dim=1))


def rnn(kind):
    return lambda w: SeqRNN(w, kind)


# ---------------- 4. GNN ----------------
NN_ = 6
EDGES = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 2, 4, 1], [1, 2, 3, 4, 5, 0, 3, 5, 1, 4]])


class GNN(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.lin = nn.Linear(5, width, bias=False)
        self.att = nn.Parameter(torch.randn(2, width) / math.sqrt(width))
        self.lin2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2)
        self.register_buffer("edge_index", EDGES)
        self.register_buffer("deg", torch.bincount(EDGES[1], minlength=NN_).float().clamp(min=1))

    def forward(self, x):
        src, dst = self.edge_index
        h = self.lin(x)                                       # N, W
        if self.kind == "gcn_index_add":
            out = torch.zeros_like(h).index_add_(0, dst, h[src]) / self.deg.unsqueeze(-1)
        elif self.kind == "gcn_scatter_add":
            out = torch.zeros_like(h).scatter_add(0, dst.unsqueeze(-1).expand(-1, h.shape[-1]), h[src]) \
                / self.deg.unsqueeze(-1)
        else:   # gat: edge softmax via exp and index_add denominators
            e = F.leaky_relu((h[src] * self.att[0]).sum(-1) + (h[dst] * self.att[1]).sum(-1), 0.2)
            ex = torch.exp(e)
            denom = torch.zeros(NN_).index_add_(0, dst, ex)
            alpha = ex / denom[dst]
            out = torch.zeros_like(h).index_add_(0, dst, alpha.unsqueeze(-1) * h[src])
        out = self.lin2(F.relu(out))
        return self.head(out)


def gnn(kind):
    return lambda w: GNN(w, kind)


# ---------------- 5. ConvNeXt ----------------
class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x):
        h = self.dw(x).permute(0, 2, 3, 1)
        h = self.fc2(F.gelu(self.fc1(self.norm(h)))) * self.gamma
        return x + h.permute(0, 3, 1, 2)


class ConvNeXt(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.stem = nn.Conv2d(3, w, 2, stride=2)
        self.stem_norm = LayerNorm2d(w)
        self.block = ConvNeXtBlock(w)
        self.head = nn.Linear(w, 4)

    def forward(self, x):
        h = self.block(self.stem_norm(self.stem(x)))
        return self.head(h.mean((2, 3)))


def timm_convnext(w):
    from timm.models.convnext import ConvNeXt as C
    return C(in_chans=3, num_classes=4, depths=(1, 1, 1, 1), dims=(w, w, 2 * w, 2 * w), kernel_sizes=3, patch_size=2)


# ---------------- 6. Swin ----------------
WS, SHIFT, HW = 2, 1, 4


class SwinBlock(nn.Module):
    def __init__(self, dim, heads=2):
        super().__init__()
        self.h = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.fc1, self.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)
        self.rpb = nn.Parameter(torch.zeros((2 * WS - 1) ** 2, heads))
        coords = torch.stack(torch.meshgrid(torch.arange(WS), torch.arange(WS), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (WS - 1)
        self.register_buffer("rpi", (rel[..., 0] * (2 * WS - 1) + rel[..., 1]).view(-1))
        img = torch.zeros(1, HW, HW, 1)
        cnt = 0
        for hs in (slice(0, -WS), slice(-WS, -SHIFT), slice(-SHIFT, None)):
            for ws in (slice(0, -WS), slice(-WS, -SHIFT), slice(-SHIFT, None)):
                img[:, hs, ws, :] = cnt
                cnt += 1
        mw = img.view(1, HW // WS, WS, HW // WS, WS, 1).permute(0, 1, 3, 2, 4, 5).reshape(-1, WS * WS)
        m = (mw.unsqueeze(1) - mw.unsqueeze(2)) != 0
        self.register_buffer("mask", m.float() * -100.0)

    def forward(self, x):                      # x: B,H,W,C
        b, hh, ww, c = x.shape
        s = self.norm1(x)
        s = torch.roll(s, (-SHIFT, -SHIFT), (1, 2))
        s = s.view(b, hh // WS, WS, ww // WS, WS, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, WS * WS, c)
        nw = s.shape[0]
        qkv = self.qkv(s).view(nw, WS * WS, 3, self.h, c // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-1, -2)) / math.sqrt(c // self.h)
        att = att + self.rpb[self.rpi].view(WS * WS, WS * WS, -1).permute(2, 0, 1).unsqueeze(0)
        att = att.view(b, nw // b, self.h, WS * WS, WS * WS) + self.mask.unsqueeze(1).unsqueeze(0)
        att = att.view(nw, self.h, WS * WS, WS * WS).softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(nw, WS * WS, c)
        o = self.proj(o).view(b, hh // WS, ww // WS, WS, WS, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hh, ww, c)
        x = x + torch.roll(o, (SHIFT, SHIFT), (1, 2))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Swin(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.patch = nn.Conv2d(3, w, 2, stride=2)
        self.block = SwinBlock(w)
        self.head = nn.Linear(w, 4)

    def forward(self, x):
        h = self.patch(x).permute(0, 2, 3, 1)       # B,4,4,W needs 8x8 input -> HW=4
        return self.head(self.block(h).mean((1, 2)))


def timm_swin(w):
    from timm.models.swin_transformer import SwinTransformer
    return SwinTransformer(img_size=8, patch_size=2, window_size=2, embed_dim=w, depths=(1, 1), num_heads=(2, 4),
                           num_classes=4)


# ---------------- 7. MLA ----------------
class MLA(nn.Module):
    """DeepSeek-V2/V3 MLA: low-rank q and kv, decoupled rope part shared across heads for k."""
    def __init__(self, width, heads=2, nope=4, rope=4, vdim=4, qr=None, kvr=None):
        super().__init__()
        qr, kvr = qr or width // 2, kvr or width // 2
        self.h, self.nope, self.rope, self.vdim = heads, nope, rope, vdim
        self.q_a, self.q_norm = nn.Linear(width, qr, bias=False), nn.LayerNorm(qr)
        self.q_b = nn.Linear(qr, heads * (nope + rope), bias=False)
        self.kv_a = nn.Linear(width, kvr + rope, bias=False)
        self.kv_norm = nn.LayerNorm(kvr)
        self.kv_b = nn.Linear(kvr, heads * (nope + vdim), bias=False)
        self.o = nn.Linear(heads * vdim, width, bias=False)
        inv = 1.0 / (10000 ** (torch.arange(0, rope, 2).float() / rope))
        ang = torch.arange(T).float()[:, None] * inv[None]
        self.register_buffer("cos", torch.cat([ang.cos()] * 2, -1))
        self.register_buffer("sin", torch.cat([ang.sin()] * 2, -1))
        self.kvr = kvr

    def rot(self, x):
        h = x.shape[-1] // 2
        return x * self.cos + torch.cat([-x[..., h:], x[..., :h]], -1) * self.sin

    def forward(self, x):
        b = x.shape[0]
        q = self.q_b(self.q_norm(self.q_a(x))).view(b, T, self.h, self.nope + self.rope).transpose(1, 2)
        q_nope, q_rope = q[..., :self.nope], self.rot(q[..., self.nope:])
        ckv = self.kv_a(x)
        c, k_rope = ckv[..., :self.kvr], ckv[..., self.kvr:]
        kv = self.kv_b(self.kv_norm(c)).view(b, T, self.h, self.nope + self.vdim).transpose(1, 2)
        k_nope, v = kv[..., :self.nope], kv[..., self.nope:]
        k_rope = self.rot(k_rope).unsqueeze(1).expand(-1, self.h, -1, -1)
        qq, kk = torch.cat([q_nope, q_rope], -1), torch.cat([k_nope, k_rope], -1)
        o = F.scaled_dot_product_attention(qq, kk, v, is_causal=True)
        return self.o(o.transpose(1, 2).reshape(b, T, -1))


def mla(w):
    return TokenLM(w, MLA(w))


def hf_deepseek(w):
    import transformers
    cfg = transformers.DeepseekV3Config(
        vocab_size=V, hidden_size=w, intermediate_size=2 * w, moe_intermediate_size=w, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, q_lora_rank=w // 2, kv_lora_rank=w // 2,
        qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, n_routed_experts=2, num_experts_per_tok=1, n_group=1, topk_group=1, first_k_dense_replace=1,
        max_position_embeddings=8, attention_dropout=0.0)
    return HFTokens(transformers.DeepseekV3ForCausalLM(cfg))


class HFTokens(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.model = m

    def forward(self, tokens):
        return self.model(tokens, return_dict=False)[0]


# ---------------- 8. BN ResNet ----------------
def tv_resnet(train):
    def build(w):
        import torchvision
        m = torchvision.models.ResNet(torchvision.models.resnet.BasicBlock, [1, 1, 1, 1], num_classes=4, width_per_group=64)
        # width scaling: rebuild with custom stem width
        m.conv1 = nn.Conv2d(3, w, 3, 1, 1, bias=False)
        m.bn1 = nn.BatchNorm2d(w)
        m.inplanes = w
        m.layer1 = m._make_layer(torchvision.models.resnet.BasicBlock, w, 1)
        m.layer2 = m._make_layer(torchvision.models.resnet.BasicBlock, 2 * w, 1, stride=2)
        m.layer3 = nn.Identity()
        m.layer4 = nn.Identity()
        m.fc = nn.Linear(2 * w, 4)
        return m.train(train)
    return build


# ---------------- 9. Perceiver ----------------
LAT = 4


class Perceiver(nn.Module):
    def __init__(self, w, heads=2):
        super().__init__()
        self.inp = nn.Linear(6, w)
        self.latents = nn.Parameter(torch.randn(LAT, w))
        self.nq, self.nkv = nn.LayerNorm(w), nn.LayerNorm(w)
        self.q, self.k, self.v, self.o = (nn.Linear(w, w, bias=False) for _ in range(4))
        self.sa_qkv = nn.Linear(w, 3 * w, bias=False)
        self.sa_o = nn.Linear(w, w, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))
        self.head = nn.Linear(w, 4)
        self.h = heads

    def split(self, x):
        b, n, c = x.shape
        return x.view(b, n, self.h, c // self.h).transpose(1, 2)

    def forward(self, x):                       # x: B,T,6
        b = x.shape[0]
        kv = self.nkv(self.inp(x))
        lat = self.latents.unsqueeze(0).expand(b, -1, -1)
        a = F.scaled_dot_product_attention(self.split(self.q(self.nq(lat))), self.split(self.k(kv)), self.split(self.v(kv)))
        lat = lat + self.o(a.transpose(1, 2).reshape(b, LAT, -1))
        q, k, v = self.sa_qkv(lat).chunk(3, -1)
        a = F.scaled_dot_product_attention(self.split(q), self.split(k), self.split(v))
        lat = lat + self.sa_o(a.transpose(1, 2).reshape(b, LAT, -1))
        lat = lat + self.mlp(lat)
        return self.head(lat.mean(1))


# ---------------- 10. U-ViT ----------------
class Blk(nn.Module):
    def __init__(self, w, heads=2):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.o = nn.Linear(w, 3 * w, bias=False), nn.Linear(w, w, bias=False)
        self.fc1, self.fc2 = nn.Linear(w, 4 * w), nn.Linear(4 * w, w)
        self.h = heads

    def forward(self, x):
        b = x.shape[0]
        q, k, v = (t.view(b, T, self.h, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, T, -1))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class UViT(nn.Module):
    def __init__(self, w, depth=2):
        super().__init__()
        self.emb = nn.Embedding(V, w)
        self.down = nn.ModuleList(Blk(w) for _ in range(depth))
        self.mid = Blk(w)
        self.skip = nn.ModuleList(nn.Linear(2 * w, w) for _ in range(depth))
        self.up = nn.ModuleList(Blk(w) for _ in range(depth))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, V, bias=False)

    def forward(self, tokens):
        h = self.emb(tokens)
        skips = []
        for blk in self.down:
            h = blk(h)
            skips.append(h)
        h = self.mid(h)
        for blk, lin in zip(self.up, self.skip):
            h = blk(lin(torch.cat([h, skips.pop()], dim=-1)))
        return self.head(self.norm(h))


# ---------------- 11. MTP + tied + label smoothing ----------------
class MTP(nn.Module):
    def __init__(self, w, k=2, smoothing=0.1):
        super().__init__()
        self.emb = nn.Embedding(V, w)
        self.trunk = Blk(w)
        self.heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w)) for _ in range(k))
        self.norm = nn.LayerNorm(w)
        self.lm_head = nn.Linear(w, V, bias=False)
        self.lm_head.weight = self.emb.weight
        self.k, self.s = k, smoothing

    def forward(self, tokens, targets):
        h = self.trunk(self.emb(tokens))
        loss = 0.0
        for i, head in enumerate(self.heads):
            logits = self.lm_head(self.norm(h + head(h)))
            tgt = torch.roll(targets, -i, 1)[:, :T - i]
            loss = loss + F.cross_entropy(logits[:, :T - i].reshape(-1, V), tgt.reshape(-1), label_smoothing=self.s)
        return loss


class LS_CE(nn.Module):
    """Single head, tied embeddings, label-smoothed CE, no MTP."""
    def __init__(self, w):
        super().__init__()
        self.emb = nn.Embedding(V, w)
        self.trunk = Blk(w)
        self.norm = nn.LayerNorm(w)
        self.lm_head = nn.Linear(w, V, bias=False)
        self.lm_head.weight = self.emb.weight

    def forward(self, tokens, targets):
        logits = self.lm_head(self.norm(self.trunk(self.emb(tokens))))
        return F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), label_smoothing=0.1)


class LS_CE_untied_logits(nn.Module):
    """Untied head, logits returned (loss outside the module), for isolating the tied / smoothing effects."""
    def __init__(self, w):
        super().__init__()
        self.emb = nn.Embedding(V, w)
        self.trunk = Blk(w)
        self.lm_head = nn.Linear(w, V, bias=False)

    def forward(self, tokens):
        return self.lm_head(self.trunk(self.emb(tokens)))


# ---------------- 12. CLIP ----------------
class CLIP(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.img = nn.Sequential(nn.Linear(6, w), nn.GELU(), nn.Linear(w, w))
        self.emb = nn.Embedding(V, w)
        self.txt = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, image, tokens):
        i = F.normalize(self.img(image), dim=-1)
        t = F.normalize(self.txt(self.emb(tokens).mean(1)), dim=-1)
        logits = self.logit_scale.exp() * i @ t.t()
        labels = torch.arange(logits.shape[0])
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


# ---------------- 13. VAE ----------------
class VAE(nn.Module):
    def __init__(self, w, latent=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(8, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU())
        self.mu, self.logvar = nn.Linear(w, latent), nn.Linear(w, latent)
        self.dec = nn.Sequential(nn.Linear(latent, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 8))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        rec = F.mse_loss(self.dec(z), x)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return rec + kl


class VAEFixedNoise(VAE):
    """Same, but the noise is an input (no randn in forward)."""
    def forward(self, x, eps):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + eps * torch.exp(0.5 * logvar)
        return F.mse_loss(self.dec(z), x) - 0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


# ---------------- 14. MLP-Mixer ----------------
class Mixer(nn.Module):
    def __init__(self, w, tok_hidden=8):
        super().__init__()
        self.inp = nn.Linear(6, w)
        self.n1, self.n2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.t1, self.t2 = nn.Linear(T, tok_hidden), nn.Linear(tok_hidden, T)
        self.c1, self.c2 = nn.Linear(w, 4 * w), nn.Linear(4 * w, w)
        self.head = nn.Linear(w, 4)

    def forward(self, x):
        h = self.inp(x)
        h = h + self.t2(F.gelu(self.t1(self.n1(h).transpose(1, 2)))).transpose(1, 2)
        h = h + self.c2(F.gelu(self.c1(self.n2(h))))
        return self.head(h.mean(1))


# ---------------- workaround / positive-control variants ----------------
from tensor_engine.torch_ops import delta_rule  # noqa: E402  (bare name: fx autowrap sees module globals only)


class DeltaRuleMixer(nn.Module):
    """GLA / DeltaNet / Gated DeltaNet through the engine's own `delta_rule` op."""
    def __init__(self, w, erase, decay, heads=2):
        super().__init__()
        self.h, self.dk, self.erase, self.decay = heads, w // heads, erase, decay
        self.q, self.k, self.v, self.o = (nn.Linear(w, w, bias=False) for _ in range(4))
        self.b = nn.Linear(w, heads, bias=False)
        self.g = nn.Linear(w, w, bias=False)

    def forward(self, x):
        B, T_, _ = x.shape
        sh = (B, T_, self.h, self.dk)
        q, k, v = self.q(x).view(sh), F.normalize(self.k(x).view(sh), dim=-1), self.v(x).view(sh)
        beta = torch.sigmoid(self.b(x)) if self.erase else None
        dec = torch.sigmoid(self.g(x)).view(sh) if self.decay else None
        return self.o(delta_rule(q, k, v, dec, beta, erase=self.erase).reshape(B, T_, -1))


def delta_mixer(erase, decay):
    return lambda w: TokenLM(w, DeltaRuleMixer(w, erase, decay))


class ConvNeXtNoLS(nn.Module):
    """ConvNeXt block without layer scale (the only construct that blocked the trace)."""
    def __init__(self, w):
        super().__init__()
        self.stem = nn.Conv2d(3, w, 2, stride=2)
        self.dw = nn.Conv2d(w, w, 3, padding=1, groups=w)
        self.norm = nn.LayerNorm(w)
        self.fc1, self.fc2 = nn.Linear(w, 4 * w), nn.Linear(4 * w, w)
        self.head = nn.Linear(w, 4)

    def forward(self, x):
        x = self.stem(x)
        h = self.fc2(F.gelu(self.fc1(self.norm(self.dw(x).permute(0, 2, 3, 1)))))
        return self.head((x + h.permute(0, 3, 1, 2)).mean((2, 3)))


class TiedLogits(nn.Module):
    """Tied embedding / head, one head, logits out (loss outside the module)."""
    def __init__(self, w):
        super().__init__()
        self.emb = nn.Embedding(V, w)
        self.trunk = Blk(w)
        self.norm = nn.LayerNorm(w)
        self.lm = nn.Linear(w, V, bias=False)
        self.lm.weight = self.emb.weight

    def forward(self, tokens):
        return self.lm(self.norm(self.trunk(self.emb(tokens))))


class ClipPaired(nn.Module):
    """Two towers, paired logits (i * t).sum(-1) with a learned log-temperature; no B x B similarity matrix."""
    def __init__(self, w):
        super().__init__()
        self.i = nn.Sequential(nn.Linear(6, w), nn.GELU(), nn.Linear(w, w))
        self.emb = nn.Embedding(V, w)
        self.t = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, image, tokens):
        i = F.normalize(self.i(image), dim=-1)
        t = F.normalize(self.t(self.emb(tokens).mean(1)), dim=-1)
        return (i * t).sum(-1, keepdim=True) * self.logit_scale.exp()


class VAESoftplus(nn.Module):
    """Reparameterisation with the noise as an input and std = softplus(.) (no exp / randn in forward)."""
    def __init__(self, w, latent=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(8, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU())
        self.mu, self.s = nn.Linear(w, latent), nn.Linear(w, latent)
        self.dec = nn.Sequential(nn.Linear(latent, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 8))

    def forward(self, x, eps):
        h = self.enc(x)
        return self.dec(self.mu(h) + eps * F.softplus(self.s(h)))


class RNN2Step(nn.Module):
    """A hand-unrolled two-step RNN on a (B, F) input with step one peeled (no zero state): the only unrolled form that traced."""
    def __init__(self, w):
        super().__init__()
        self.inp, self.wh, self.head = nn.Linear(6, w), nn.Linear(w, w, bias=False), nn.Linear(w, 2)

    def forward(self, x):
        x = self.inp(x)
        h = torch.tanh(x)
        return self.head(torch.tanh(x + self.wh(h)))


class BlkSlice(Blk):
    """`Blk` with q, k, v taken by slicing (a `for t in qkv.chunk(3)` generator breaks the standalone block trace of a depth axis)."""
    def forward(self, x):
        b, w = x.shape[0], x.shape[-1]
        qkv = self.qkv(self.n1(x))
        q, k, v = (qkv[..., i * w:(i + 1) * w].view(b, T, self.h, -1).transpose(1, 2) for i in range(3))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, T, -1))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class UViTDepth(UViT):
    """U-ViT whose depth (blocks per half, with their long skips) is a scaling axis."""
    def __init__(self, w, depth):
        super().__init__(w, depth)
        self.down = nn.ModuleList(BlkSlice(w) for _ in range(depth))
        self.mid = BlkSlice(w)
        self.up = nn.ModuleList(BlkSlice(w) for _ in range(depth))
