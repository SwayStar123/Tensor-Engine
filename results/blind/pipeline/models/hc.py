"""A Llama-style language model on hyper-connections (Zhu et al. 2024, dynamic variant): the token embedding copied
into 4 residual streams (`STREAMS`); every sublayer (GQA attention with RoPE and RMS-normalised queries / keys, or a
SwiGLU feed-forward) reads a weighted mix of the streams, writes its output into every stream with a per-stream weight
and mixes the streams by an unconstrained 4 x 4 matrix. Each coefficient is a static learned part (read: stream 0 only,
write: 1 into every stream, mixing: the identity) plus a dynamic part, a learned scalar gate times tanh of one
projection of the flattened, normalised streams. The streams are summed before the final norm and the untied head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

STREAMS = 4
ROPE_BASE = 10000.0


def rotary(x):
    """Rotate-half RoPE over the last dim of x (B, T, heads, d)."""
    T, d = x.shape[1], x.shape[-1]
    inv = ROPE_BASE ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * inv[None]
    shape = (1, T, 1, d // 2)
    cos, sin = angles.cos().view(shape), angles.sin().view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    """Causal GQA attention (kv heads = heads / 4) with RoPE, RMS-normalising queries and keys per head."""

    def __init__(self, width: int, head_dim: int):
        super().__init__()
        self.heads = width // head_dim
        self.kv_heads = max(1, self.heads // 4)
        self.head_dim = head_dim
        self.wq = nn.Linear(width, self.heads * head_dim, bias=False)
        self.wk = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(width, self.kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(self.heads * head_dim, width, bias=False)

    def forward(self, z):
        batch, seq, _ = z.shape
        q = F.rms_norm(self.wq(z).view(batch, seq, self.heads, self.head_dim), (self.head_dim,))
        k = F.rms_norm(self.wk(z).view(batch, seq, self.kv_heads, self.head_dim), (self.head_dim,))
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(batch, seq, -1))


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = 11 * width // 4
        self.w1 = nn.Linear(width, hidden, bias=False)
        self.w3 = nn.Linear(width, hidden, bias=False)
        self.w2 = nn.Linear(hidden, width, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)) * self.w3(z))


class HyperConnection(nn.Module):
    """One sublayer's read a, write c and mixing B from one projection of the flattened, RMS-normalised streams,
    [read logits (n), write logits (n), mixing logits (n x n)] = fn x: a_j = base_pre_j + alpha_pre tanh(.),
    c_j = base_post_j + alpha_post tanh(.), B_jk = base_res_jk + alpha_res tanh(.)."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre = nn.Parameter(F.one_hot(torch.tensor(0), n).float())       # read stream 0
        self.base_post = nn.Parameter(torch.ones(n))                               # write into every stream
        self.base_res = nn.Parameter(torch.eye(n))                                 # keep every stream

    def forward(self, X):                       # X (B, T, n, d)
        B, T, n = X.shape[0], X.shape[1], self.n
        h = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))      # (B, T, (2 + n) n)
        pre = self.base_pre + self.alpha_pre * torch.tanh(h[..., :n])
        post = self.base_post + self.alpha_post * torch.tanh(h[..., n:2 * n])
        res = self.base_res + self.alpha_res * torch.tanh(h[..., 2 * n:].reshape(B, T, n, n))
        return pre, post, res


class Sublayer(nn.Module):
    """X'_k = sum_j B_jk X_j + c_k F(norm(sum_j a_j X_j))."""

    def __init__(self, d: int, body: nn.Module):
        super().__init__()
        self.hc, self.norm, self.body = HyperConnection(STREAMS, d), nn.RMSNorm(d), body

    def forward(self, X):
        pre, post, comb = self.hc(X)
        branch = self.body(self.norm(torch.einsum("btj,btjd->btd", pre, X)))
        return torch.einsum("btjk,btjd->btkd", comb, X) + post[..., None] * branch[..., None, :]


class Block(nn.Module):
    def __init__(self, d: int, head_dim: int):
        super().__init__()
        self.attn = Sublayer(d, Attention(d, head_dim))
        self.mlp = Sublayer(d, SwiGLU(d))

    def forward(self, X):
        return self.mlp(self.attn(X))


class HC(nn.Module):
    def __init__(self, width: int, depth: int, vocab: int = 256, head_dim: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width, head_dim) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(X.sum(2)))
