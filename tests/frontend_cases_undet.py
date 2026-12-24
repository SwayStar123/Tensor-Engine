"""Wave 7's minimal modules on which `Derivation.undetermined` raised: three with a parameter whose rows are sliced
(a chunked modulation, a FiLM linear, a fused QKV) and an attention whose key bias no gradient reaches."""
import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS = 2


class ZeroAdaLN(nn.Module):
    """DiT's final layer: a zero-init linear of the conditioning gives the shift and scale of a LayerNorm output."""

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(16, width)
        self.emb = nn.Linear(8, width)
        self.ada = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out = nn.Linear(width, 4)
        for m in (self.ada, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, c):
        shift, scale = self.ada(F.silu(self.emb(c))).chunk(2, dim=1)
        return self.out(self.norm(self.inp(x)) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))


class FiLMBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.emb = nn.Linear(width, 2 * width)

    def forward(self, x, emb):
        scale, shift = self.emb(emb).chunk(2, dim=1)
        h = self.norm(x) * (1 + scale)[:, :, None, None] + shift[:, :, None, None]
        return x + self.conv(F.silu(h))


class FiLM(nn.Module):
    """A conv residual stack whose blocks read a per-sample embedding through a FiLM (scale, shift) linear."""

    def __init__(self, width=8, depth=1):
        super().__init__()
        self.cond = nn.Linear(4, width)
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.blocks = nn.ModuleList(FiLMBlock(width) for _ in range(depth))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x, c):
        emb = self.cond(c)
        h = self.conv_in(x)
        for block in self.blocks:
            h = block(h, emb)
        return self.out(h)


class Attention(nn.Module):
    """One attention block: ``fused``, timm's qkv Linear -> reshape -> permute -> unbind; else separate q / k / v.
    Logits over sqrt(head_dim), or ``unscaled`` (T5's); ``proj``: an output projection on the heads."""

    def __init__(self, width=32, fused=True, unscaled=False, proj=False):
        super().__init__()
        self.fused, self.scale = fused, 1.0 if unscaled else None
        self.inp = nn.Linear(8, width)
        if fused:
            self.qkv = nn.Linear(width, 3 * width)
        else:
            self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))
        self.proj = nn.Linear(width, width) if proj else None
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        h = self.inp(x)
        b, t, d = h.shape
        if self.fused:
            q, k, v = self.qkv(h).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            q, k, v = (f(h).view(b, t, HEADS, d // HEADS).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(1, 2).reshape(b, t, d)
        return self.out(h + (y if self.proj is None else self.proj(y))).mean(1)


def adaln_example(_model):
    return torch.randn(2, 4, 16), torch.randn(2, 8)


def film_example(_model):
    return torch.randn(2, 3, 4, 4), torch.randn(2, 4)


def attention_example(_model):
    return (torch.randn(2, 4, 8),)
