import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 64
SEQ = 16
HEAD_DIM = 8
GROUP = 2
ROPE_THETA = 10000.0
NORM_EPS = 1e-6
INIT_STD = 0.02


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.n_heads = width // HEAD_DIM
        self.n_kv_heads = self.n_heads // GROUP
        self.q = nn.Linear(width, self.n_heads * HEAD_DIM, bias=False)
        self.k = nn.Linear(width, self.n_kv_heads * HEAD_DIM, bias=False)
        self.v = nn.Linear(width, self.n_kv_heads * HEAD_DIM, bias=False)
        self.o = nn.Linear(self.n_heads * HEAD_DIM, width, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        inv = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
        angles = torch.outer(torch.arange(SEQ).float(), inv)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def rope(self, x):
        return x * self.cos + rotate_half(x) * self.sin

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_norm(self.q(x).view(B, T, self.n_heads, HEAD_DIM)).transpose(1, 2)
        k = self.k_norm(self.k(x).view(B, T, self.n_kv_heads, HEAD_DIM)).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv_heads, HEAD_DIM).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        k = k.repeat_interleave(GROUP, dim=1)
        v = v.repeat_interleave(GROUP, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(HEAD_DIM))
        return self.o(y.transpose(1, 2).reshape(B, T, self.n_heads * HEAD_DIM))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(width, 3 * width, bias=False)
        self.up = nn.Linear(width, 3 * width, bias=False)
        self.down = nn.Linear(3 * width, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.attn = Attention(width)
        self.mlp_norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.mlp = MLP(width)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.RMSNorm(width, eps=NORM_EPS)
        self.head = nn.Linear(width, VOCAB, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    for width, depth in ((32, 1), (64, 2)):
        model = Model(width=width, depth=depth)
        idx = torch.randint(0, VOCAB, (2, SEQ))
        logits = model(idx)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), idx.reshape(-1))
        loss.backward()
        print(width, depth, tuple(logits.shape), float(loss), sum(p.numel() for p in model.parameters()))
