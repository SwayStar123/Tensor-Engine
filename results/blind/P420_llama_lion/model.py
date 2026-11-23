import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 16
BATCH = 4
N_HEADS = 4
MLP_RATIO = 8 / 3
ROPE_BASE = 10000.0
NORM_EPS = 1e-6
INIT_STD = 0.02
ATTN_RESIDUAL = 1.0
MLP_RESIDUAL = 1.0


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = N_HEADS
        self.head_dim = width // N_HEADS
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x):
        batch, seq, width = x.shape
        positions = torch.arange(seq, device=x.device, dtype=x.dtype)
        angles = torch.outer(positions, self.inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        q = self.q(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)
        return self.o(y.transpose(1, 2).contiguous().view(batch, seq, width))


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = int(MLP_RATIO * width)
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.attn = Attention(width)
        self.mlp_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.mlp = SwiGLU(width)
        self.attn_residual = ATTN_RESIDUAL
        self.mlp_residual = MLP_RESIDUAL

    def forward(self, x):
        x = x + self.attn_residual * self.attn(self.attn_norm(x))
        return x + self.mlp_residual * self.mlp(self.mlp_norm(x))


class Model(nn.Module):
    def __init__(self, width=64, depth=2):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.final_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.lm_head = nn.Linear(width, VOCAB, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=64, depth=2)
    idx = torch.randint(0, VOCAB, (BATCH, SEQ))
    logits = model(idx)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.roll(-1, dims=1).reshape(-1))
    loss.backward()
    print(tuple(logits.shape), loss.item())
    for name, p in model.named_parameters():
        print(name, tuple(p.shape))
