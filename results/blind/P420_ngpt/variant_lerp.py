"""Probe only (not shown to the blind solver): model.py with each update written as torch.lerp(h, branch, alpha) on a
plain learned alpha (no init/scale reparameterisation), to see whether the frontend maps that form to its normalised
residual. Attention by matmul: with einsum the fake-tensor run that lowers it fails on torch.lerp."""
import torch
import torch.nn.functional as F

import model as base


class Block(base.Block):
    def forward(self, h):
        b, t, _ = h.shape
        q = self.q(h).view(b, t, base.HEADS, self.head_dim)
        k = self.k(h).view(b, t, base.HEADS, self.head_dim)
        v = self.v(h).view(b, t, base.HEADS, self.head_dim)
        q = base.unit_rms(q) * self.s_q
        k = base.unit_rms(k) * self.s_k
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        probs = torch.softmax(q @ k.transpose(-2, -1) * self.score_scale, dim=-1)
        attn = (probs @ v).transpose(1, 2).reshape(b, t, self.width)
        h = base.unit_rms(torch.lerp(h, base.unit_rms(self.o(attn)), self.alpha_attn))
        return base.unit_rms(torch.lerp(h, base.unit_rms(self.down(F.gelu(self.up(h)))), self.alpha_mlp))


class Model(base.Model):
    def __init__(self, width=32, depth=1):
        super().__init__(width, depth)
        self.blocks = torch.nn.ModuleList(Block(width) for _ in range(depth))
