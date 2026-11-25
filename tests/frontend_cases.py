"""T5, Mamba and NeoX, each with equivalent forms of a construct the frontend once crashed on, and a stack whose blocks
add two outside values."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

AXES = {"width": (32, 64), "depth": (1, 2)}


# ----- T5: relative-position bias owned by each stack ----------------------------------------------------------------

T5_VOCAB, T5_HEADS, BUCKETS, MAX_DISTANCE, SRC_LEN, TGT_LEN = 32, 2, 8, 16, 4, 3


def relative_position_bucket(relative_position, bidirectional):
    buckets, num_buckets = torch.zeros_like(relative_position), BUCKETS
    if bidirectional:
        num_buckets //= 2
        buckets = buckets + (relative_position > 0).to(torch.long) * num_buckets
        relative_position = torch.abs(relative_position)
    else:
        relative_position = -torch.min(relative_position, torch.zeros_like(relative_position))
    max_exact = num_buckets // 2
    is_small = relative_position < max_exact
    if_large = max_exact + (torch.log(relative_position.float() / max_exact) / math.log(MAX_DISTANCE / max_exact)
                            * (num_buckets - max_exact)).to(torch.long)
    if_large = torch.min(if_large, torch.full_like(if_large, num_buckets - 1))
    return buckets + torch.where(is_small, relative_position, if_large)


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))


class T5Attention(nn.Module):
    """``manual``: scores + the stack's (heads, q, k) bias, softmax; else the case's SDPA with the bias as its mask."""

    def __init__(self, width, causal, manual):
        super().__init__()
        self.manual = manual
        self.register_buffer("visible", torch.ones(TGT_LEN, TGT_LEN, dtype=torch.bool).tril() if causal else None)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))

    def forward(self, x, memory, position_bias=None):
        batch, queries, width = x.shape
        q = self.q(x).view(batch, queries, T5_HEADS, width // T5_HEADS).transpose(1, 2)
        k = self.k(memory).view(batch, memory.shape[1], T5_HEADS, width // T5_HEADS).transpose(1, 2)
        v = self.v(memory).view(batch, memory.shape[1], T5_HEADS, width // T5_HEADS).transpose(1, 2)
        if self.manual:
            scores = q @ k.transpose(-1, -2)
            if position_bias is not None:
                scores = scores + position_bias
            if self.visible is not None:
                scores = scores.masked_fill(~self.visible, float("-inf"))
            out = scores.softmax(-1) @ v
        else:
            bias = None
            if position_bias is not None:
                bias = position_bias.permute(2, 0, 1).unsqueeze(0)
                if self.visible is not None:
                    bias = bias.masked_fill(~self.visible, float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
        return self.o(out.transpose(1, 2).reshape(batch, queries, width))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.wi, self.wo = nn.Linear(width, 4 * width, bias=False), nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        return self.wo(F.relu(self.wi(x)))


class T5Block(nn.Module):
    def __init__(self, width, decoder, causal, manual):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(width), T5Attention(width, causal and decoder, manual)
        self.cross_norm = RMSNorm(width) if decoder else None
        self.cross = T5Attention(width, False, manual) if decoder else None
        self.ff_norm, self.ff = RMSNorm(width), FeedForward(width)

    def forward(self, x, position_bias, memory=None):
        h = self.attn_norm(x)
        x = x + self.attn(h, h, position_bias)
        if self.cross is not None:
            x = x + self.cross(self.cross_norm(x), memory)
        return x + self.ff(self.ff_norm(x))


class T5Stack(nn.Module):
    def __init__(self, width, depth, decoder, causal, manual):
        super().__init__()
        self.decoder, self.manual = decoder, manual
        self.relative_attention_bias = nn.Embedding(BUCKETS, T5_HEADS)
        self.blocks = nn.ModuleList(T5Block(width, decoder, causal, manual) for _ in range(depth))
        self.final_norm = RMSNorm(width)

    def forward(self, x, memory=None):
        positions = torch.arange(x.shape[1], dtype=torch.long, device=x.device)
        buckets = relative_position_bucket(positions[None, :] - positions[:, None], not self.decoder)
        bias = self.relative_attention_bias(buckets)
        if self.manual:
            bias = bias.permute(2, 0, 1).unsqueeze(0)       # added to the scores inside each block
        for block in self.blocks:
            x = block(x, bias, memory)
        return self.final_norm(x)


class T5(nn.Module):
    def __init__(self, width=64, depth=2, causal=True, manual=False):
        super().__init__()
        self.shared = nn.Embedding(T5_VOCAB, width)
        self.encoder = T5Stack(width, depth, False, causal, manual)
        self.decoder = T5Stack(width, depth, True, causal, manual)
        self.lm_head = nn.Linear(width, T5_VOCAB, bias=False)
        self.lm_head.weight = self.shared.weight
        self.head_scale = width ** -0.5

    def forward(self, tokens, decoder_tokens):
        memory = self.encoder(self.shared(tokens))
        return self.lm_head(self.decoder(self.shared(decoder_tokens), memory) * self.head_scale)


def t5_example(_model):
    return torch.randint(0, T5_VOCAB, (2, SRC_LEN)), torch.randint(0, T5_VOCAB, (2, TGT_LEN))


T5_LAYOUTS = {"tokens": "BT", "decoder_tokens": "BT"}


# ----- Mamba: A = -1 fixed ---------------------------------------------------------------------------------------------

MAMBA_VOCAB, SEQ, STATES, KERNEL = 16, 6, 4, 4


def states(v):
    return v.unsqueeze(-1).expand(-1, -1, -1, STATES)


class Mixer(nn.Module):
    """``conv``: "unfold" windows (the case) or a depthwise "conv1d" on (batch, channels, tokens); ``drive``: both
    factors of the product "expanded" to its shape, or both "broadcast" in it."""

    def __init__(self, width, conv, drive):
        super().__init__()
        inner, rank = 2 * width, width // 16
        self.conv, self.drive = conv, drive
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        if conv == "unfold":
            self.conv_weight = nn.Parameter(torch.randn(inner, KERNEL) / 2)
            self.conv_bias = nn.Parameter(torch.zeros(inner))
        else:
            self.conv1d = nn.Conv1d(inner, inner, KERNEL, groups=inner, padding=KERNEL - 1)
            nn.init.zeros_(self.conv1d.bias)
        self.dt_in = nn.Linear(inner, rank, bias=False)
        self.B_proj, self.C_proj = nn.Linear(inner, STATES, bias=False), nn.Linear(inner, STATES, bias=False)
        self.dt_proj = nn.Linear(rank, inner)
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, width, bias=False)

    def causal_conv(self, x):
        if self.conv == "conv1d":
            return self.conv1d(x.transpose(1, 2))[:, :, :SEQ].transpose(1, 2)
        windows = F.pad(x, (0, 0, KERNEL - 1, 0)).unfold(1, KERNEL, 1)
        return (windows * self.conv_weight).sum(-1) + self.conv_bias

    def forward(self, u):
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.causal_conv(x))
        s = self.dt_proj(self.dt_in(x))
        decay = states(torch.sigmoid(-s))
        scaled = F.softplus(s) * x
        B = self.B_proj(x).unsqueeze(2)
        drive = (states(scaled) * B.expand(-1, -1, scaled.shape[-1], -1) if self.drive == "expanded"
                 else scaled.unsqueeze(-1) * B)
        h = drive[:, 0]
        hs = [h.unsqueeze(1)]
        for t in range(1, SEQ):
            h = decay[:, t] * h + drive[:, t]
            hs.append(h.unsqueeze(1))
        y = (torch.cat(hs, dim=1) * self.C_proj(x).unsqueeze(2)).sum(-1) + x * self.D
        return self.out_proj(y * F.silu(z))


class MambaBlock(nn.Module):
    def __init__(self, width, conv, drive):
        super().__init__()
        self.norm, self.mixer = nn.RMSNorm(width, eps=1e-5), Mixer(width, conv, drive)

    def forward(self, h):
        return h + self.mixer(self.norm(h))


class Mamba(nn.Module):
    def __init__(self, width=64, depth=2, conv="unfold", drive="expanded"):
        super().__init__()
        self.embedding = nn.Embedding(MAMBA_VOCAB, width)
        self.blocks = nn.ModuleList(MambaBlock(width, conv, drive) for _ in range(depth))
        self.norm_f = nn.RMSNorm(width, eps=1e-5)
        self.head = nn.Linear(width, MAMBA_VOCAB, bias=False)

    def forward(self, tokens):
        h = self.embedding(tokens)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))


def mamba_example(_model):
    return (torch.randint(0, MAMBA_VOCAB, (2, SEQ)),)


# ----- NeoX: parallel residual, partial rotary --------------------------------------------------------------------

NEOX_VOCAB, NEOX_LEN, NEOX_HEADS = 64, 16, 4


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class NeoXAttention(nn.Module):
    """``qkv``: "separate" projections (the case), or one fused ``query_key_value`` laid out per head
    ("interleaved", NeoX's and HF's `view(B, T, -1, 3 * head_dim).transpose(1, 2).chunk(3, -1)`) or "blocked"
    (q, k, v in turn, split before the head view)."""

    def __init__(self, width, qkv):
        super().__init__()
        self.qkv, self.head_dim = qkv, width // NEOX_HEADS
        self.rotary_ndims = self.head_dim // 4
        if qkv == "separate":
            self.query, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
        else:
            self.query_key_value = nn.Linear(width, 3 * width)
        self.dense = nn.Linear(width, width)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.rotary_ndims, 2).float() / self.rotary_ndims))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rope(self, x, cos, sin):
        x_rot, x_pass = x[..., :self.rotary_ndims], x[..., self.rotary_ndims:]
        return torch.cat((x_rot * cos + rotate_half(x_rot) * sin, x_pass), dim=-1)

    def heads(self, t, B, T):
        return t.view(B, T, NEOX_HEADS, self.head_dim).transpose(1, 2)

    def forward(self, x):
        B, T, C = x.shape
        if self.qkv == "separate":
            q, k, v = (self.heads(proj(x), B, T) for proj in (self.query, self.key, self.value))
        elif self.qkv == "interleaved":
            q, k, v = self.query_key_value(x).view(B, T, -1, 3 * self.head_dim).transpose(1, 2).chunk(3, dim=-1)
        else:
            q, k, v = self.query_key_value(x).split(C, dim=-1)
            q, k, v = (self.heads(t, B, T) for t in (q, k, v))
        freqs = torch.outer(torch.arange(NEOX_LEN, device=x.device, dtype=self.inv_freq.dtype), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.head_dim ** -0.5)
        return self.dense(y.transpose(1, 2).reshape(B, T, C))


class NeoXLayer(nn.Module):
    def __init__(self, width, qkv):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = NeoXAttention(width, qkv)
        self.dense_h_to_4h, self.dense_4h_to_h = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        mlp = self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(self.post_attention_layernorm(x))))
        return x + self.attention(self.input_layernorm(x)) + mlp


class NeoX(nn.Module):
    def __init__(self, width=64, depth=2, qkv="separate"):
        super().__init__()
        self.embed_in = nn.Embedding(NEOX_VOCAB, width)
        self.layers = nn.ModuleList(NeoXLayer(width, qkv) for _ in range(depth))
        self.final_layer_norm = nn.LayerNorm(width)
        self.embed_out = nn.Linear(width, NEOX_VOCAB, bias=False)

    def forward(self, idx):
        x = self.embed_in(idx)
        for layer in self.layers:
            x = layer(x)
        return self.embed_out(self.final_layer_norm(x))


def neox_example(_model):
    return (torch.randint(0, NEOX_VOCAB, (2, NEOX_LEN)),)


# ----- a block adding a second outside value to itself ----------------------------------------------------------------

CARRIED_VOCAB, CARRIED_LEN = 16, 8


class CarriedBlock(nn.Module):
    """Both ``x`` and ``memory`` enter an add with one operand from outside the block (``memory``'s first if
    ``memory_first``); only ``x`` is carried on."""

    def __init__(self, width, memory_first):
        super().__init__()
        self.memory_first = memory_first
        self.f, self.g = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x, memory):
        if self.memory_first:
            z = memory + self.g(memory)
            return x + self.f(memory) + z
        y = x + self.f(memory)
        z = memory + self.g(memory)
        return y + z


class Carried(nn.Module):
    def __init__(self, width=64, depth=2, memory_first=False):
        super().__init__()
        self.embed, self.memory = nn.Embedding(CARRIED_VOCAB, width), nn.Embedding(CARRIED_VOCAB, width)
        self.blocks = nn.ModuleList(CarriedBlock(width, memory_first) for _ in range(depth))
        self.out = nn.Linear(width, CARRIED_VOCAB)

    def forward(self, idx):
        x, memory = self.embed(idx), self.memory(idx)
        for block in self.blocks:
            x = block(x, memory)
        return self.out(x)


def carried_example(_model):
    return (torch.randint(0, CARRIED_VOCAB, (2, CARRIED_LEN)),)
