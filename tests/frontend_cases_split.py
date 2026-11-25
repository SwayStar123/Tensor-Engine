"""Modules for `tests/test_frontend_cases_split.py`: feature splits (head reshapes) of tensors in a recorded physical
layout, from the wave-7 DiT, Mamba-2 and improved-DDPM U-Net cases."""
import math

import torch
import torch.nn.functional as F
from torch import nn

HEADS, KERNEL, SEQ = 2, 4, 6

# adaLN modulation spellings (`W7_dit/probe_modulate_forms.py`), which record a physical token layout
MODULATE = {
    "unsqueeze": lambda x, s, b: x * (1 + s.unsqueeze(1)) + b.unsqueeze(1),
    "index_none": lambda x, s, b: x * (1 + s[:, None, :]) + b[:, None, :],
    "view": lambda x, s, b: x * (1 + s.view(s.shape[0], 1, s.shape[1])) + b.view(b.shape[0], 1, b.shape[1]),
    "scale_only": lambda x, s, b: x * (1 + s.unsqueeze(1)),
    "shift_only": lambda x, s, b: x + b.unsqueeze(1),
    "one_plus_first": lambda x, s, b: x * (1 + s).unsqueeze(1) + b.unsqueeze(1),
    "none": lambda x, s, b: x,                  # no modulation: the token layout stays canonical
}

# head split spellings of (batch, tokens, 3 width) into (batch, tokens, 3, heads, head_dim)
SPLIT = {
    "reshape": lambda t, heads: t.reshape(t.shape[0], t.shape[1], 3, heads, t.shape[2] // (3 * heads)),
    "view": lambda t, heads: t.view(t.shape[0], t.shape[1], 3, heads, -1),
}


class TimmAttention(nn.Module):
    """timm's Attention: fused qkv Linear, (B, N, 3, H, hd) split, SDPA, output projection."""

    def __init__(self, width, split):
        super().__init__()
        self.split = split
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = SPLIT[self.split](self.qkv(x), HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, c))


class MHAAttention(nn.Module):
    """The same function as `TimmAttention`, as `nn.MultiheadAttention` (the DiT case's concession)."""

    def __init__(self, width):
        super().__init__()
        self.mha = nn.MultiheadAttention(width, HEADS, batch_first=True)

    def forward(self, x):
        return self.mha(x, x, x, need_weights=False)[0]


class DiTBlock(nn.Module):
    """A patch embedding, then DiT's adaLN-modulated attention block (``attention``: "mha" or a `SPLIT` key)."""

    def __init__(self, width, modulate="unsqueeze", attention="reshape"):
        super().__init__()
        self.modulate = MODULATE[modulate]
        self.patch = nn.Conv2d(4, width, 2, stride=2)
        self.cond = nn.Linear(8, 3 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = MHAAttention(width) if attention == "mha" else TimmAttention(width, attention)
        self.out = nn.Linear(width, 16)
        for parameter in self.parameters():     # DiT's init, alike in both attention forms
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter.view(parameter.shape[0], -1))
            else:
                nn.init.zeros_(parameter)

    def forward(self, x, c):
        h = self.patch(x).flatten(2).transpose(1, 2)
        shift, scale, gate = self.cond(c).chunk(3, dim=1)
        h = h + gate.unsqueeze(1) * self.attn(self.modulate(self.norm(h), shift, scale))
        return self.out(h)


class Residual(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def forward(self, x):
        return x + self.attn(x)


class AttentionStack(nn.Module):
    """A patch embedding, then ``depth`` residual attentions reading the stream itself (archfuzz's shrunk stack)."""

    def __init__(self, width, depth, attention):
        super().__init__()
        self.patch = nn.Conv2d(4, width, 2, stride=2)
        self.blocks = nn.ModuleList(Residual(MHAAttention(width) if attention == "mha" else
                                             TimmAttention(width, attention)) for _ in range(depth))
        self.out = nn.Linear(width, 16)
        for name, parameter in self.named_parameters():     # MultiheadAttention's zero biases, in both forms
            if name.endswith("bias"):
                nn.init.zeros_(parameter)

    def forward(self, x):
        h = self.patch(x).flatten(2).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


DIT_LAYOUTS = {"x": "BCHW", "c": "BF"}



def timm_name(name):
    """A `MultiheadAttention` parameter's name in the timm form."""
    for mha, timm in (("mha.in_proj_", "qkv."), ("mha.out_proj.", "proj.")):
        name = name.replace(mha, timm)
    return name


def dit_example(_model):
    return torch.randn(2, 4, 8, 8), torch.randn(2, 8)


class HeadsAfterConv(nn.Module):
    """Mamba-2's x after its unfold short conv, scaled per head by dt: split into (heads, head_dim) ("split") or kept
    whole with dt copied to each head's channels ("repeat", the Mamba-2 case's concession)."""

    def __init__(self, width, form="split"):
        super().__init__()
        self.form = form
        self.inp = nn.Linear(3, width, bias=False)
        self.taps = nn.Parameter(torch.randn(width, KERNEL) / 2)
        self.dt = nn.Linear(3, HEADS, bias=False)
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, u):
        x = (F.pad(self.inp(u), (0, 0, KERNEL - 1, 0)).unfold(1, KERNEL, 1) * self.taps).sum(-1)
        dt = torch.sigmoid(self.dt(u))
        if self.form == "repeat":
            return self.out(dt.repeat_interleave(x.shape[-1] // HEADS, dim=-1) * x)
        y = dt.unsqueeze(-1) * x.reshape(x.shape[0], x.shape[1], HEADS, x.shape[2] // HEADS)
        return self.out(y.reshape(y.shape[0], y.shape[1], -1))


def heads_example(_model):
    return (torch.randn(2, SEQ, 3),)


class ConvAttention(nn.Module):
    """improved-DDPM's AttentionBlock with 1x1 Conv1d q / k / v on (batch, channels, positions), separate or ``fused``
    into one qkv conv split per head; heads split in that conv layout ("conv") or after a transpose to tokens
    ("tokens"): the same parameters and function."""

    def __init__(self, width, layout="conv", fused=False):
        super().__init__()
        self.layout = layout
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.norm = nn.GroupNorm(4, width)
        if fused:
            self.qkv = nn.Conv1d(width, 3 * width, 1)
        else:
            self.q, self.k, self.v = (nn.Conv1d(width, width, 1) for _ in range(3))
        self.proj_out = nn.Conv1d(width, width, 1)
        self.out = nn.Conv2d(width, 3, 1)

    def heads(self, t):
        """(batch, heads, head features, positions)."""
        b, c, positions = t.shape
        if self.layout == "conv":
            return t.reshape(b, HEADS, c // HEADS, positions)
        return t.transpose(1, 2).reshape(b, positions, HEADS, c // HEADS).permute(0, 2, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        flat = x.reshape(b, c, height * width)
        h = self.norm(flat)
        if hasattr(self, "qkv"):
            q, k, v = self.heads(self.qkv(h)).split(c // HEADS, dim=2)
        else:
            q, k, v = (self.heads(proj(h)) for proj in (self.q, self.k, self.v))
        scale = 1.0 / math.sqrt(math.sqrt(c // HEADS))
        weight = torch.softmax(torch.einsum("bhct,bhcs->bhts", q * scale, k * scale), dim=-1)
        a = torch.einsum("bhts,bhcs->bhct", weight, v).reshape(b, c, height * width)
        return self.out((flat + self.proj_out(a)).reshape(b, c, height, width))


def conv_example(_model):
    return (torch.randn(2, 3, 4, 4),)


class LegacyQKVAttention(nn.Module):
    """improved-DDPM's QKVAttentionLegacy (`W7_unet/repro_fused_qkv_attention.py`): fused qkv, heads merged into the
    batch."""

    def __init__(self, width):
        super().__init__()
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.qkv = nn.Conv1d(width, 3 * width, 1)
        self.out = nn.Conv1d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        qkv = self.qkv(x.reshape(b, c, height * width)).reshape(b * HEADS, 3 * c // HEADS, height * width)
        q, k, v = qkv.split(c // HEADS, dim=1)
        weight = torch.softmax(torch.einsum("bct,bcs->bts", q, k), dim=-1)
        return self.out(torch.einsum("bts,bcs->bct", weight, v).reshape(b, c, height * width))


PATCH, CHANNELS = 2, 4


def unpatchify_einsum(h, height, width):
    """DiT's unpatchify, its grid read from the image's sizes."""
    h = h.reshape(h.shape[0], height // PATCH, width // PATCH, PATCH, PATCH, CHANNELS)
    return torch.einsum("nhwpqc->nchpwq", h).reshape(h.shape[0], CHANNELS, height, width)


def unpatchify_dit(h, height, width):
    """DiT's own unpatchify: the grid side is the square root of the token count."""
    side = int(h.shape[1] ** 0.5)
    h = h.reshape(shape=(h.shape[0], side, side, PATCH, PATCH, CHANNELS))
    return torch.einsum("nhwpqc->nchpwq", h).reshape(shape=(h.shape[0], CHANNELS, side * PATCH, side * PATCH))


# the patches' features as image positions (each patch's features ordered (row, column, channel) or (channel, row,
# column)), or kept as features ("per_patch", the DiT case's concession)
UNPATCHIFY = {
    "per_patch": lambda h, height, width: h,
    "einsum": unpatchify_einsum,
    "permute": lambda h, height, width: h.reshape(h.shape[0], height // PATCH, width // PATCH, PATCH, PATCH, CHANNELS)
    .permute(0, 5, 1, 3, 2, 4).reshape(h.shape[0], CHANNELS, height, width),
    "pixel_shuffle": lambda h, height, width: F.pixel_shuffle(
        h.transpose(1, 2).reshape(h.shape[0], -1, height // PATCH, width // PATCH), PATCH),
    "fold": lambda h, height, width: F.fold(h.transpose(1, 2), (height, width), PATCH, stride=PATCH),
    "pixel_shuffle_keyword": lambda h, height, width: F.pixel_shuffle(
        h.transpose(1, 2).reshape(h.shape[0], -1, height // PATCH, width // PATCH), upscale_factor=PATCH),
    "pixel_shuffle_computed": lambda h, height, width: F.pixel_shuffle(
        h.transpose(1, 2).reshape(h.shape[0], -1, height // PATCH, width // PATCH), height // (height // PATCH)),
    "fold_computed": lambda h, height, width: F.fold(h.transpose(1, 2), (height, width), height // (height // PATCH),
                                                     stride=PATCH),
    "literal": lambda h, height, width: unpatchify_einsum(h, 8, 8),
    "dit": unpatchify_dit,
}


class Unpatchify(nn.Module):
    """A patch embedding and a per-patch output projection, unpatchified to the image (`UNPATCHIFY`)."""

    def __init__(self, width, form="einsum"):
        super().__init__()
        self.form = form
        self.patch = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.out = nn.Linear(width, PATCH * PATCH * CHANNELS)

    def forward(self, x):
        h = self.out(self.patch(x).flatten(2).transpose(1, 2))
        return UNPATCHIFY[self.form](h, x.shape[2], x.shape[3])


def image_example(_model):
    return (torch.randn(2, CHANNELS, 8, 8),)
