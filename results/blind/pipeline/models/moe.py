"""A Llama-style mixture-of-experts language model: pre-norm blocks of causal GQA attention (RoPE) and a top-k routed
MoE of SwiGLU experts (optionally plus a shared expert), a token embedding, a final RMSNorm and an untied head.

Every routed expert is evaluated densely for clarity; only the k selected experts of a token contribute to its output,
so an expert's parameters get gradient only from the tokens routed to it."""
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    """Causal GQA attention (kv heads = heads / 4) with RoPE."""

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
        q = rotary(self.wq(z).view(batch, seq, self.heads, self.head_dim))
        k = rotary(self.wk(z).view(batch, seq, self.kv_heads, self.head_dim))
        v = self.wv(z).view(batch, seq, self.kv_heads, self.head_dim)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        return self.wo(y.transpose(1, 2).reshape(batch, seq, -1))


def route(scores, values, k, normalize, scale, bias=None):
    """Per token, the k experts with the largest scores (+ bias, which changes the selection only and gets no
    gradient); weights = their scores (divided by the selected scores' sum if ``normalize``) times ``scale``; the
    weighted sum of the selected experts' outputs. scores (B, T, N), values (B, T, N, d) -> (B, T, d)."""
    ranking = scores if bias is None else scores + bias.detach()
    index = ranking.detach().topk(k, dim=-1).indices                          # (B, T, k)
    weights = scores.gather(-1, index)
    if normalize:
        weights = weights / weights.sum(-1, keepdim=True)
    chosen = values.gather(2, index.unsqueeze(-1).expand(*index.shape, values.shape[-1]))      # (B, T, k, d)
    return (weights.unsqueeze(-1) * chosen).sum(2) * scale


class MoE(nn.Module):
    """``experts * granularity`` routed SwiGLU experts of hidden width ``width / granularity``, ``k * granularity``
    active per token; ``router``: "softmax" (over the experts) or "sigmoid" scores; ``shared``: one dense SwiGLU expert
    of hidden width ``width`` every token passes through; ``balance``: a non-gradient per-expert selection bias."""

    def __init__(self, width: int, experts: int, k: int, granularity: int, router: str, normalize: bool,
                 scale: float, shared: bool, balance: bool):
        super().__init__()
        n_experts, hidden = experts * granularity, width // granularity
        self.k, self.softmax, self.normalize, self.scale = k * granularity, router == "softmax", normalize, scale
        self.router = nn.Linear(width, n_experts, bias=False)
        self.w_gate = nn.Parameter(torch.randn(n_experts, hidden, width) / width ** 0.5)
        self.w_up = nn.Parameter(torch.randn(n_experts, hidden, width) / width ** 0.5)
        self.w_down = nn.Parameter(torch.randn(n_experts, width, hidden) / hidden ** 0.5)
        self.register_buffer("balance", torch.zeros(n_experts) if balance else None)
        self.shared = shared
        if shared:
            self.shared_gate = nn.Linear(width, width, bias=False)
            self.shared_up = nn.Linear(width, width, bias=False)
            self.shared_down = nn.Linear(width, width, bias=False)

    def forward(self, x):
        logits = self.router(x)
        scores = logits.softmax(-1) if self.softmax else torch.sigmoid(logits)
        # every expert's SwiGLU output: hidden[b, t, e] = silu(w_gate[e] x) * (w_up[e] x), values[b, t, e] = w_down[e] h
        hidden = F.silu(torch.einsum("bti,eoi->bteo", x, self.w_gate)) * torch.einsum("bti,eoi->bteo", x, self.w_up)
        values = torch.einsum("btei,eoi->bteo", hidden, self.w_down)
        out = route(scores, values, self.k, self.normalize, self.scale, self.balance)
        if self.shared:
            out = out + self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))
        return out


class Block(nn.Module):
    def __init__(self, width: int, head_dim: int, moe: dict):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width)
        self.attn = Attention(width, head_dim)
        self.moe_norm = nn.RMSNorm(width)
        self.moe = MoE(width, **moe)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.moe(self.moe_norm(x))


class MoELM(nn.Module):
    def __init__(self, width: int, depth: int, experts: int, k: int = 2, granularity: int = 1,
                 router: str = "softmax", normalize: bool = True, scale: float = 1.0, shared: bool = False,
                 balance: bool = False, vocab: int = 256, head_dim: int = 16):
        super().__init__()
        moe = dict(experts=experts, k=k, granularity=granularity, router=router, normalize=normalize, scale=scale,
                   shared=shared, balance=balance)
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([Block(width, head_dim, moe) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
