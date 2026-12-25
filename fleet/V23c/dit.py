"""DiT block with adaLN-Zero conditioning, patch embedding and unpatchify (width = hidden size)."""
import math
import torch
from torch import nn

C, IMG, P, CLASSES, FREQ, HEADS = 2, 8, 2, 10, 16, 2


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiT(nn.Module):
    def __init__(self, width, zero=True, mup_attention=False):
        super().__init__()
        self.width = width
        d, d0 = width // HEADS, 32 // HEADS
        self.attn_scale = 1 / (math.sqrt(d0) * (d / d0)) if mup_attention else 1 / math.sqrt(d)  # 1/d vs SDPA's 1/sqrt(d)
        self.patch = nn.Linear(C * P * P, width)
        self.t1 = nn.Linear(FREQ, width)
        self.t2 = nn.Linear(width, width)
        self.cls = nn.Embedding(CLASSES, width)
        self.mod = nn.Linear(width, 6 * width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)
        self.fmod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, P * P * C)
        self.register_buffer("pos", torch.randn(1, (IMG // P) ** 2, 1).expand(1, (IMG // P) ** 2, width).clone() * 0 +
                             torch.sin(torch.arange((IMG // P) ** 2).float()[None, :, None] *
                                       torch.linspace(0.1, 1.0, width)[None, None, :]))
        freqs = torch.exp(-math.log(10000) * torch.arange(FREQ // 2).float() / (FREQ // 2))
        self.register_buffer("freqs", freqs)
        if zero:
            for m in (self.mod, self.fmod, self.out):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t, y):
        b = x.shape[0]
        g, gw = x.shape[-2] // P, x.shape[-1] // P
        patches = x.reshape(b, C, g, P, gw, P).permute(0, 2, 4, 1, 3, 5).reshape(b, g * gw, C * P * P)
        h = self.patch(patches) + self.pos
        arg = t[:, None] * self.freqs[None]
        temb = torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)
        c = self.t2(nn.functional.silu(self.t1(temb))) + self.cls(y)
        c = nn.functional.silu(c)
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(c).chunk(6, dim=-1)
        a = modulate(nn.functional.layer_norm(h, (self.width,)), sh1, sc1)
        q, k, v = self.qkv(a).reshape(b, g * gw, 3, HEADS, self.width // HEADS).permute(2, 0, 3, 1, 4)
        o = nn.functional.scaled_dot_product_attention(q, k, v, scale=self.attn_scale).transpose(1, 2).reshape(b, g * gw, self.width)
        h = h + g1.unsqueeze(1) * self.proj(o)
        m = modulate(nn.functional.layer_norm(h, (self.width,)), sh2, sc2)
        h = h + g2.unsqueeze(1) * self.fc2(nn.functional.gelu(self.fc1(m)))
        fsh, fsc = self.fmod(c).chunk(2, dim=-1)
        out = self.out(modulate(nn.functional.layer_norm(h, (self.width,)), fsh, fsc))
        return out.reshape(b, g, gw, C, P, P).permute(0, 3, 1, 4, 2, 5).reshape(b, C, x.shape[-2], x.shape[-1])
