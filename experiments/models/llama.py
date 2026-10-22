"""Release Llama replica used by the pre-registered transfer experiment."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.primitives.rope import rotary


class LlamaBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, qk_norm: bool, seq: int):
        super().__init__()
        heads = width // head_dim
        if heads == 0 or width % head_dim or width % 4:
            raise ValueError(f"Llama width {width} must be divisible by head_dim {head_dim} and by 4")
        self.heads = heads
        self.kv_heads = max(1, heads // 4)
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        hidden = 11 * width // 4      # ~Llama's 8/3, exactly proportional to width so it traces as a power law
        self.attn_norm = nn.RMSNorm(width)
        self.wq = nn.Linear(width, heads * head_dim, bias=False)
        self.wk = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(heads * head_dim, width, bias=False)
        self.mlp_norm = nn.RMSNorm(width)
        self.w1 = nn.Linear(width, hidden, bias=False)
        self.w3 = nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        batch, seq, _ = x.shape
        z = self.attn_norm(x)
        q = self.wq(z).view(batch, seq, self.heads, self.head_dim)
        k = self.wk(z).view(batch, seq, self.kv_heads, self.head_dim)
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        if self.qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        q, k = rotary(q), rotary(k)
        repeat = self.heads // self.kv_heads
        k = k.repeat_interleave(repeat, dim=2)
        v = v.repeat_interleave(repeat, dim=2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.wo(y.transpose(1, 2).reshape(batch, seq, -1))
        z = self.mlp_norm(x)
        return x + self.w2(F.silu(self.w1(z)) * self.w3(z))


class Llama(nn.Module):
    def __init__(self, width: int, depth: int, vocab: int, seq: int, head_dim: int = 64, qk_norm: bool = True):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([LlamaBlock(width, head_dim, qk_norm, seq) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
