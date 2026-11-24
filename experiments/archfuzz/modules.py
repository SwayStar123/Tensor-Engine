"""The plain-PyTorch pieces the synthesizer composes (`synth.case`): written as a user would, without the engine.

Streams: ``tok`` (B, T, F), ``vec`` (B, F), ``img`` (B, C, H, W). A piece maps a stream to one of the same type and
width; a `Layer` wraps a branch of pieces in its stream style; a `Block` is the layers a stack repeats.
``writing``: another spelling of the same function (`synth.rewrites`); None is the first one."""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

ACTIVATIONS = {"relu": F.relu, "gelu": F.gelu, "silu": F.silu, "tanh": torch.tanh}
VOCAB, CLASSES, SEQ, BATCH, IMAGE, PATCH, FEATURES, CHANNELS = 32, 8, 8, 4, 8, 2, 12, 3
PATCHES = (IMAGE // PATCH) ** 2     # the tokens of a patch stem, and of an image laid out as tokens (`Tokens`)


@dataclass(frozen=True)
class Dims:
    """The sizes of one build: stream width ``d``, attention heads, the independent hidden width (None: a multiple of
    ``d``), the routed members and the positions of a token stream."""
    d: int
    heads: int
    hidden: int | None
    members: int
    seq: int

    def inner(self, ratio: int) -> int:
        return self.hidden or ratio * self.d


class Activation(nn.Module):
    def __init__(self, dims, act):
        super().__init__()
        self.act = ACTIVATIONS[act]

    def forward(self, x):
        return self.act(x)


class Identity(nn.Module):
    """nn.Identity as a piece: its output aliases its input."""

    def __init__(self, dims):
        super().__init__()
        self.same = nn.Identity()

    def forward(self, x):
        return self.same(x)


class Projection(nn.Module):
    """A Linear; written as a kernel-1 Conv1d over (B, T, F) tokens (``conv1d``) or as ``x @ W.T + b`` (``matmul``)."""

    def __init__(self, dims, bias, writing=None):
        super().__init__()
        self.writing = writing
        if writing == "conv1d":
            self.conv = nn.Conv1d(dims.d, dims.d, 1, bias=bias)
        else:
            self.fc = nn.Linear(dims.d, dims.d, bias=bias)

    def forward(self, x):
        if self.writing == "conv1d":
            return self.conv(x.transpose(1, 2)).transpose(1, 2)
        if self.writing == "matmul":
            y = x @ self.fc.weight.T
            return y if self.fc.bias is None else y + self.fc.bias
        return self.fc(x)


class MLP(nn.Module):
    """Linear, activation, Linear; ``zero``: the output projection starts at zero."""

    def __init__(self, dims, act, ratio, bias, zero):
        super().__init__()
        self.up = nn.Linear(dims.d, dims.inner(ratio), bias=bias)
        self.down = nn.Linear(dims.inner(ratio), dims.d, bias=bias)
        self.act = ACTIVATIONS[act]
        if zero:
            nn.init.zeros_(self.down.weight)

    def forward(self, x):
        return self.down(self.act(self.up(x)))


class GLU(nn.Module):
    """A gated linear unit: SwiGLU's two projections, or one projection chunked in two (``split``: by Tensor.split)."""

    def __init__(self, dims, act, ratio, chunked, writing=None):
        super().__init__()
        inner = dims.inner(ratio)
        self.chunked, self.act, self.inner, self.writing = chunked, ACTIVATIONS[act], inner, writing
        if chunked:
            self.up = nn.Linear(dims.d, 2 * inner, bias=False)
        else:
            self.gate = nn.Linear(dims.d, inner, bias=False)
            self.up = nn.Linear(dims.d, inner, bias=False)
        self.down = nn.Linear(inner, dims.d, bias=False)

    def forward(self, x):
        if not self.chunked:
            gate, up = self.gate(x), self.up(x)
        elif self.writing == "split":
            gate, up = self.up(x).split(self.inner, dim=-1)
        else:
            gate, up = self.up(x).chunk(2, dim=-1)
        return self.down(self.act(gate) * up)


class Gate(nn.Module):
    """x * sigmoid(W x) (``swap``: sigmoid(W x) * x); ``zero``: W starts at zero, so the gate starts at one half."""

    def __init__(self, dims, bias, zero, writing=None):
        super().__init__()
        self.writing = writing
        self.fc = nn.Linear(dims.d, dims.d, bias=bias)
        if zero:
            nn.init.zeros_(self.fc.weight)

    def forward(self, x):
        if self.writing == "swap":
            return torch.sigmoid(self.fc(x)) * x
        return x * torch.sigmoid(self.fc(x))


class Bottleneck(nn.Module):
    """Down to a fixed rank and back."""

    def __init__(self, dims, rank, act):
        super().__init__()
        self.down = nn.Linear(dims.d, rank, bias=False)
        self.up = nn.Linear(rank, dims.d, bias=False)
        self.act = ACTIVATIONS[act]

    def forward(self, x):
        return self.up(self.act(self.down(x)))


class SplitCat(nn.Module):
    """The features chunked in two, each half through its own projection, concatenated back."""

    def __init__(self, dims, act):
        super().__init__()
        self.a = nn.Linear(dims.d // 2, dims.d // 2)
        self.b = nn.Linear(dims.d // 2, dims.d // 2, bias=False)
        self.act = ACTIVATIONS[act]

    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat([self.a(a), self.act(self.b(b))], dim=-1)


class Concat(nn.Module):
    """The stream beside a transformed copy, concatenated over features and projected back (``sum``: each projected
    by its own columns of that matrix, and added)."""

    def __init__(self, dims, act, writing=None):
        super().__init__()
        self.writing = writing
        self.side = nn.Linear(dims.d, dims.d)
        if writing == "sum":
            self.merge_x = nn.Linear(dims.d, dims.d, bias=False)
            self.merge_side = nn.Linear(dims.d, dims.d, bias=False)
        else:
            self.merge = nn.Linear(2 * dims.d, dims.d, bias=False)
        self.act = ACTIVATIONS[act]

    def forward(self, x):
        if self.writing == "sum":
            return self.merge_x(x) + self.merge_side(self.act(self.side(x)))
        return self.merge(torch.cat([x, self.act(self.side(x))], dim=-1))


class Dropout(nn.Module):
    def __init__(self, dims, p):
        super().__init__()
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return self.drop(x)


class Scan(nn.Module):
    """A projection of the tokens rolled or cumulated along positions."""

    def __init__(self, dims, form):
        super().__init__()
        self.form = form
        self.fc = nn.Linear(dims.d, dims.d, bias=False)

    def forward(self, x):
        if self.form == "roll":
            return self.fc(torch.roll(x, 1, 1))
        return self.fc(torch.cumsum(x, dim=1))


class TokenConv(nn.Module):
    """A Conv1d along positions of a (B, T, F) stream."""

    def __init__(self, dims, kernel, bias, depthwise):
        super().__init__()
        self.conv = nn.Conv1d(dims.d, dims.d, kernel, padding=kernel // 2, bias=bias,
                              groups=dims.d if depthwise else 1)

    def forward(self, x):
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    """Multi-head self-attention. ``form``: F.scaled_dot_product_attention (``masked``: causal by a buffer mask, not
    ``is_causal``), a hand-written softmax (unmasked), or nn.MultiheadAttention; ``kv``: query heads per key/value head
    (GQA); ``fused``: one qkv projection; ``qk_norm``: a parameter-free RMS norm of each head's queries and keys;
    ``rope``: transformers' rotary tables; ``mup``: scores over head_dim, not its root. Written with heads split by
    reshape + permute (``permute``), or the hand-written scores as an einsum (``einsum``)."""

    def __init__(self, dims, form, causal, kv, fused, qk_norm, rope, bias, mup, writing=None):
        super().__init__()
        self.writing = writing
        d, self.heads = dims.d, dims.heads
        self.head_dim, self.kv_heads = d // dims.heads, dims.heads // kv
        self.form, self.causal, self.fused, self.qk_norm, self.rope = form, causal, fused, qk_norm, rope
        self.scale = 1 / self.head_dim if mup else 1 / math.sqrt(self.head_dim)
        if form == "masked" or (causal and form == "mha"):
            self.register_buffer("mask", torch.tril(torch.ones(dims.seq, dims.seq, dtype=torch.bool)), persistent=False)
        if form == "mha":
            self.attn = nn.MultiheadAttention(d, dims.heads, bias=bias, batch_first=True)
            return
        if fused:
            self.qkv = nn.Linear(d, 3 * d, bias=bias)
        else:
            self.q = nn.Linear(d, d, bias=bias)
            self.k = nn.Linear(d, self.kv_heads * self.head_dim, bias=bias)
            self.v = nn.Linear(d, self.kv_heads * self.head_dim, bias=bias)
        self.out = nn.Linear(d, d, bias=bias)
        if rope:
            frequencies = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float) / self.head_dim))
            self.register_buffer("inv_freq", frequencies)

    def rotate(self, x, cos, sin):
        return x * cos + rotate_half(x) * sin

    def forward(self, x):
        if self.form == "mha":
            if self.causal:
                return self.attn(x, x, x, attn_mask=~self.mask, need_weights=False)[0]
            return self.attn(x, x, x, need_weights=False)[0]
        B, T, C = x.shape
        if self.fused:
            q, k, v = self.qkv(x).split(C, dim=2)
        else:
            q, k, v = self.q(x), self.k(x), self.v(x)
        if self.writing == "permute":
            q = q.reshape(B, T, self.heads, self.head_dim).permute(0, 2, 1, 3)
            k = k.reshape(B, T, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
            v = v.reshape(B, T, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        else:
            q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = F.rms_norm(q, (self.head_dim,)), F.rms_norm(k, (self.head_dim,))
        if self.rope:
            angles = torch.arange(T)[:, None].float() * self.inv_freq
            angles = torch.cat((angles, angles), dim=-1)
            cos, sin = torch.cos(angles)[None, None], torch.sin(angles)[None, None]
            q, k = self.rotate(q, cos, sin), self.rotate(k, cos, sin)
        if self.kv_heads != self.heads:
            k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
            v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        if self.form == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, scale=self.scale)
        elif self.form == "masked":
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask, scale=self.scale)
        elif self.writing == "einsum":
            y = torch.softmax(torch.einsum("bhqd,bhkd->bhqk", q, k) * self.scale, dim=-1) @ v
        else:
            y = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1) @ v
        return self.out(y.transpose(1, 2).contiguous().view(B, T, C))


class MoE(nn.Module):
    """A router, top-k, and transformers' batched dispatch over (members, out, in) expert matrices."""

    def __init__(self, dims, k, softmax, normalize, gated):
        super().__init__()
        d, members = dims.d, dims.members
        self.router = nn.Linear(d, members, bias=False)
        self.up = nn.Parameter(torch.randn(members, (2 if gated else 1) * d, d) / d ** 0.5)
        self.down = nn.Parameter(torch.randn(members, d, d) / d ** 0.5)
        self.k, self.softmax, self.normalize, self.gated = k, softmax, normalize, gated

    def expert(self, h):
        if not self.gated:
            return F.gelu(h)
        gate, up = h.chunk(2, dim=-1)
        return F.silu(gate) * up

    def forward(self, x):
        b, t, d = x.shape
        rows = x.reshape(-1, d)
        logits = self.router(rows)
        scores = torch.softmax(logits, dim=-1) if self.softmax else torch.sigmoid(logits)
        weights, members = torch.topk(scores, self.k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(-1, keepdim=True)
        ids = members.reshape(-1)
        slots = rows.repeat_interleave(self.k, dim=0)
        h = self.expert(torch.bmm(self.up[ids], slots.unsqueeze(-1)).squeeze(-1))
        y = torch.bmm(self.down[ids], h.unsqueeze(-1)).squeeze(-1) * weights.reshape(-1).unsqueeze(-1)
        return y.view(-1, self.k, d).sum(1).reshape(b, t, d)


class ImageConv(nn.Module):
    """A Conv2d; a dense 1 x 1 one written as a Linear over channels-last (``linear``)."""

    def __init__(self, dims, kernel, bias, depthwise, writing=None):
        super().__init__()
        self.writing = writing
        if writing == "linear":
            self.fc = nn.Linear(dims.d, dims.d, bias=bias)
        else:
            self.conv = nn.Conv2d(dims.d, dims.d, kernel, padding=kernel // 2, bias=bias,
                                  groups=dims.d if depthwise else 1)

    def forward(self, x):
        if self.writing == "linear":
            return self.fc(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.conv(x)


class Excite(nn.Module):
    """Squeeze-and-excitation: each channel scaled by a sigmoid of a projection of the pooled channels."""

    def __init__(self, dims, rank):
        super().__init__()
        self.down = nn.Linear(dims.d, rank)
        self.up = nn.Linear(rank, dims.d)

    def forward(self, x):
        gate = torch.sigmoid(self.up(F.relu(self.down(x.mean((2, 3))))))
        return x * gate.unsqueeze(-1).unsqueeze(-1)


PIECES = {"identity": Identity, "act": Activation, "linear": Projection, "mlp": MLP, "glu": GLU, "gate": Gate,
          "bottleneck": Bottleneck, "splitcat": SplitCat, "concat": Concat, "dropout": Dropout, "scan": Scan,
          "tokenconv": TokenConv, "attn": Attention, "moe": MoE, "conv": ImageConv, "excite": Excite}


class HandRMSNorm(nn.Module):
    """RMS norm spelled out, with a gain."""

    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


class FunctionalNorm(nn.Module):
    """nn.LayerNorm, nn.RMSNorm or nn.GroupNorm written as its functional on the module's own parameters."""

    def __init__(self, kind, d, affine, groups):
        super().__init__()
        self.kind, self.d, self.groups = kind, d, groups
        self.weight = nn.Parameter(torch.ones(d)) if affine else None
        self.bias = nn.Parameter(torch.zeros(d)) if affine and kind != "rms" else None

    def forward(self, x):
        if self.kind == "layer":
            return F.layer_norm(x, (self.d,), self.weight, self.bias)
        if self.kind == "rms":
            return F.rms_norm(x, (self.d,), self.weight)
        return F.group_norm(x, self.groups, self.weight, self.bias)


def norm(kind: str, d: int, affine: bool, groups: int, writing=None) -> nn.Module:
    """``groups``: GroupNorm's count."""
    if writing == "functional":
        return FunctionalNorm(kind, d, affine, groups)
    if kind == "layer":
        return nn.LayerNorm(d, elementwise_affine=affine)
    if kind == "rms":
        return nn.RMSNorm(d, elementwise_affine=affine)
    if kind == "handrms":
        return HandRMSNorm(d)
    if kind == "batch1d":
        return nn.BatchNorm1d(d, affine=affine)
    if kind == "batch2d":
        return nn.BatchNorm2d(d, affine=affine)
    return nn.GroupNorm(groups, d, affine=affine)


class Layer(nn.Module):
    """One branch in its stream style: pre-norm, post-norm, a bare residual, ReZero (a zero scalar gain), LayerScale
    (a small per-feature gain), a normalised stream (nGPT's step back onto the sphere), or no residual (plain).
    ``norm``: None for none. ``swap``: the branch times its gain, not the gain times the branch."""

    def __init__(self, style, norm, pieces, d, channels_first, writing=None):
        super().__init__()
        self.style, self.norm, self.branch, self.writing = style, norm, nn.Sequential(*pieces), writing
        self.dim = 1 if channels_first else -1
        if style == "rezero":
            self.gain = nn.Parameter(torch.zeros(()))
        if style == "scale":
            self.gain = nn.Parameter(torch.full((d, 1, 1) if channels_first else (d,), 0.1))
        if style == "sphere":
            self.rate = nn.Parameter(torch.full((d, 1, 1) if channels_first else (d,), 0.05))

    def forward(self, x):
        if self.style == "post":
            return self.norm(x + self.branch(x))
        if self.style == "sphere":
            step = F.normalize(self.branch(x), dim=self.dim) - x
            return F.normalize(x + self.rate * step, dim=self.dim)
        y = self.branch(x if self.norm is None else self.norm(x))
        if self.style == "plain":
            return y
        if self.style in ("rezero", "scale"):
            return x + (y * self.gain if self.writing == "swap" else self.gain * y)
        return x + y


class Block(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Stem(nn.Module):
    """The input to the first stream. ``kind``: token ids (``positions``: a learned table added; ``segments``: a
    second id input embedded and added), dense tokens or vectors through a Linear, a (B, C, T) series through a Conv1d,
    an image through a Conv2d, or image patches as tokens."""

    def __init__(self, kind, d, positions, segments, bias):
        super().__init__()
        self.kind = kind
        if kind == "tokens":
            self.embed = nn.Embedding(VOCAB, d)
        elif kind in ("dense", "vector"):
            self.embed = nn.Linear(FEATURES, d, bias=bias)
        elif kind == "series":
            self.embed = nn.Conv1d(FEATURES, d, 3, padding=1, bias=bias)
        elif kind == "image":
            self.embed = nn.Conv2d(CHANNELS, d, 3, padding=1, bias=bias)
        else:
            self.embed = nn.Conv2d(CHANNELS, d, PATCH, stride=PATCH, bias=bias)
        self.positions = nn.Embedding(PATCHES if kind == "patches" else SEQ, d) if positions else None
        self.segments = nn.Embedding(2, d) if segments else None

    def forward(self, x, segment=None):
        h = self.embed(x)
        if self.kind == "series":
            h = h.transpose(1, 2)
        if self.kind == "patches":
            B, C, H, W = h.shape
            h = h.reshape(B, C, H * W).transpose(1, 2)
        if self.segments is not None:
            h = h + self.segments(segment)
        if self.positions is not None:
            h = h + self.positions(torch.arange(0, h.shape[1], device=h.device))
        return h


class Tokens(nn.Module):
    """An image pooled 2 x 2 and laid out as tokens."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(2)

    def forward(self, x):
        x = self.pool(x)
        B, C, H, W = x.shape
        return x.reshape(B, C, H * W).transpose(1, 2)


class Pool(nn.Module):
    """Positions reduced to one vector: the mean, the last token, or an image's global average."""

    def __init__(self, form):
        super().__init__()
        self.form = form
        if form == "gap":
            self.pool, self.flat = nn.AdaptiveAvgPool2d(1), nn.Flatten()

    def forward(self, x):
        if self.form == "gap":
            return self.flat(self.pool(x))
        if self.form == "last":
            return x[:, -1]
        return x.mean(dim=1)


class Net(nn.Module):
    """stem, the unrepeated ``pre`` layers, an optional change of stream type (``mid``), the repeated blocks, the
    ``post`` layers, a final norm, an optional pool, the readout; None for an absent part. ``sequential``: the blocks
    as an nn.Sequential, not a loop over an nn.ModuleList."""

    def __init__(self, stem, pre, mid, blocks, post, final_norm, pool, head, sequential=False):
        super().__init__()
        self.stem, self.pre, self.mid, self.sequential = stem, pre, mid, sequential
        self.blocks = nn.Sequential(*blocks) if sequential else nn.ModuleList(blocks)
        self.post, self.final_norm, self.pool, self.head = post, final_norm, pool, head

    def body(self, x):
        x = self.pre(x)
        if self.mid is not None:
            x = self.mid(x)
        if self.sequential:
            x = self.blocks(x)
        else:
            for block in self.blocks:
                x = block(x)
        x = self.post(x)
        if self.final_norm is not None:
            x = self.final_norm(x)
        if self.pool is not None:
            x = self.pool(x)
        return self.head(x)

    def forward(self, x):
        return self.body(self.stem(x))


class TwoInputNet(Net):
    def forward(self, x, segment):
        return self.body(self.stem(x, segment))


def example(kind: str, segments: bool) -> tuple:
    if kind == "tokens":
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        return (ids, torch.randint(0, 2, (BATCH, SEQ))) if segments else (ids,)
    if kind == "dense":
        return (torch.randn(BATCH, SEQ, FEATURES),)
    if kind == "vector":
        return (torch.randn(BATCH, FEATURES),)
    if kind == "series":
        return (torch.randn(BATCH, FEATURES, SEQ),)
    return (torch.randn(BATCH, CHANNELS, IMAGE, IMAGE),)
