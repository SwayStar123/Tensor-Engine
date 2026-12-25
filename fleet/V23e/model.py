"""Plain-PyTorch decoder: per-head QK-norm with learned gains, and mHC (n streams, Sinkhorn residual mixing)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# the engine's recognised mHC ops (same math as hand-written; the frontend refuses the hand-written forms, see REPORT)
from tensor_engine.primitives.mix import mix
from tensor_engine.torch_ops import hyper_residual, sinkhorn

STREAMS = 4
HEAD_DIM = 8


class HyperConnection(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre, self.base_post = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.base_res = nn.Parameter(torch.zeros(n, n))

    def forward(self, X):
        B, T, n = X.shape[0], X.shape[1], self.n
        mixes = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))
        pre = torch.sigmoid(mixes[..., :n] * self.alpha_pre + self.base_pre)
        post = 2 * torch.sigmoid(mixes[..., n:2 * n] * self.alpha_post + self.base_post)
        res = sinkhorn(mixes[..., 2 * n:].reshape(B, T, n, n) * self.alpha_res + self.base_res)
        return pre, post, res


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.heads = d // HEAD_DIM
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.q_norm, self.k_norm = nn.RMSNorm(HEAD_DIM), nn.RMSNorm(HEAD_DIM)   # learned per-head-dim gains

    def forward(self, z):
        B, T, _ = z.shape
        q, k, v = (p(z).view(B, T, self.heads, HEAD_DIM).transpose(1, 2) for p in (self.q, self.k, self.v))
        q, k = self.q_norm(q), self.k_norm(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, z):
        return self.down(F.gelu(self.up(z)))


class Sublayer(nn.Module):
    """X' = H_res X + H_post (x) F(norm(H_pre X))."""

    def __init__(self, d, body):
        super().__init__()
        self.hc, self.norm, self.body = HyperConnection(STREAMS, d), nn.RMSNorm(d), body

    def forward(self, X):
        pre, post, res = self.hc(X)
        return hyper_residual(X, res, post, self.body(self.norm(mix(pre, X))))


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn, self.mlp = Sublayer(d, Attention(d)), Sublayer(d, MLP(d))

    def forward(self, X):
        return self.mlp(self.attn(X))


class Decoder(nn.Module):
    def __init__(self, width, depth=1, vocab=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        X = self.embed(ids).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for layer in self.layers:
            X = layer(X)
        return self.head(self.norm(X.mean(2)))
