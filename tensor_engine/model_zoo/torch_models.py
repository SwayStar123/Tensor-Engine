"""Ordinary PyTorch models, written without reference to the engine, for the frontend."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, width: int, d_in: int = 32, d_out: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.fc2 = nn.Linear(width, width)
        self.head = nn.Linear(width, d_out)

    def forward(self, x):
        return self.head(F.relu(self.fc2(F.relu(self.fc1(x)))))


class Block(nn.Module):
    def __init__(self, width: int, head_dim: int, attention_scale: float | None = None):
        super().__init__()
        self.n_head = width // head_dim
        self.ln_1 = nn.LayerNorm(width)
        self.c_attn = nn.Linear(width, 3 * width)
        self.c_proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.c_fc = nn.Linear(width, 4 * width)
        self.c_out = nn.Linear(4 * width, width)
        self.width, self.head_dim, self.attention_scale = width, head_dim, attention_scale

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(self.ln_1(x)).split(self.width, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attention_scale)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.c_proj(y)
        return x + self.c_out(F.gelu(self.c_fc(self.ln_2(x))))


class GPT(nn.Module):
    """nanoGPT-style: widening adds heads at a fixed head size. ``attention_scale``: sdpa's (None: 1/sqrt(head_dim))."""

    def __init__(self, width: int, n_layer: int = 2, vocab: int = 64, block_size: int = 32,
                 head_dim: int = 16, tied: bool = False, attention_scale: float | None = None):
        super().__init__()
        self.wte = nn.Embedding(vocab, width)
        self.wpe = nn.Embedding(block_size, width)
        self.h = nn.ModuleList([Block(width, head_dim, attention_scale) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.wte.weight

    def forward(self, idx):
        pos = torch.arange(0, idx.shape[1], device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.h:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def rope_tables(angles):
    """cos and sin of float32 ``angles``, computed in float64 and rounded once: their bytes do not depend on which
    float32 kernel (MKL or SLEEF, vector width, threads) the machine would run (the execution golden hashes them)."""
    wide = angles.double()
    return wide.cos().float(), wide.sin().float()


class LlamaBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, n_kv_head: int, block_size: int):
        super().__init__()
        self.n_head, self.n_kv_head, self.head_dim = width // head_dim, n_kv_head, head_dim
        self.attn_norm = nn.RMSNorm(width)
        self.wq = nn.Linear(width, width, bias=False)
        self.wk = nn.Linear(width, n_kv_head * head_dim, bias=False)
        self.wv = nn.Linear(width, n_kv_head * head_dim, bias=False)
        self.wo = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.RMSNorm(width)
        self.w1 = nn.Linear(width, 3 * width, bias=False)
        self.w3 = nn.Linear(width, 3 * width, bias=False)
        self.w2 = nn.Linear(3 * width, width, bias=False)
        exponents = torch.arange(0, head_dim, 2).float() / head_dim
        inv = 1.0 / (10000 ** exponents.double()).float()           # the power rounded once from float64 too
        angles = torch.outer(torch.arange(block_size).float(), inv)
        cos, sin = rope_tables(torch.cat((angles, angles), dim=-1))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def rope(self, x):
        # tables cover the full block (inputs must be block_size long): torch.fx cannot slice a
        # buffer by a traced length
        return x * self.cos + rotate_half(x) * self.sin

    def forward(self, x):
        B, T, C = x.shape
        h = self.attn_norm(x)
        q = self.wq(h).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        group = self.n_head // self.n_kv_head
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(y.transpose(1, 2).contiguous().view(B, T, C))
        h = self.mlp_norm(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class Llama(nn.Module):
    """RMSNorm, RoPE, SwiGLU, grouped-query attention; no biases. ``kv_heads`` fixed: widening
    adds query heads while key/value heads stay (the GQA-muP setting)."""

    def __init__(self, width: int, n_layer: int = 2, vocab: int = 64, block_size: int = 32, head_dim: int = 16,
                 kv_heads: int = 2):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([LlamaBlock(width, head_dim, kv_heads, block_size) for _ in range(n_layer)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))


class CNN(nn.Module):
    def __init__(self, width: int, classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, 2 * width, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(2 * width)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(2 * width, classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.fc(self.flat(self.pool(x)))
