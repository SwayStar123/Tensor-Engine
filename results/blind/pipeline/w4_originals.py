"""Wave-4 (P180-P189) originals the engine traces, built from the repo's own modules and torch-level primitives:
a Llama-MoE (`experiments.models.llama.Attention`, `grouped_linear` experts, `route`, as test_routing's and
deepseek.py's MoE), a hyper-connection LM (`mix`, `hyper_residual`, tanh coefficients, no Sinkhorn) and DeepSeek-V4's
mHC LM (`experiments.models.deepseek.Sublayer` / `Collapse` around Llama attention and SwiGLU). Import with PYTHONPATH
at the fixed base worktree; the standalone copies are models/moe.py, hc.py, mhc.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.models.deepseek import STREAMS, Collapse, Sublayer
from experiments.models.llama import Attention, SwiGLU
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.mix import mix
from tensor_engine.primitives.route import route
from tensor_engine.torch_ops import hyper_residual

HEAD_DIM = 16


class MoE(nn.Module):
    """``experts * granularity`` routed SwiGLU experts of hidden ``width / granularity``, ``k * granularity`` active;
    softmax or sigmoid scores; optional shared SwiGLU expert and non-gradient selection bias ``balance``."""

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
        hidden = F.silu(grouped_linear(x, self.w_gate)) * grouped_linear(x, self.w_up)
        values = grouped_linear(hidden, self.w_down, batched=True)
        out = route(scores, values, self.k, normalize=self.normalize, scale=self.scale, bias=self.balance)
        if self.shared:
            out = out + self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))
        return out


class MoEBlock(nn.Module):
    def __init__(self, width: int, moe: dict):
        super().__init__()
        self.attn_norm = nn.RMSNorm(width)
        self.attn = Attention(width, HEAD_DIM, qk_norm=False)
        self.moe_norm = nn.RMSNorm(width)
        self.moe = MoE(width, **moe)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.moe(self.moe_norm(x))


class MoELM(nn.Module):
    def __init__(self, width: int, depth: int, experts: int, k: int = 2, granularity: int = 1,
                 router: str = "softmax", normalize: bool = True, scale: float = 1.0, shared: bool = False,
                 balance: bool = False, vocab: int = 256):
        super().__init__()
        moe = dict(experts=experts, k=k, granularity=granularity, router=router, normalize=normalize, scale=scale,
                   shared=shared, balance=balance)
        self.tok = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([MoEBlock(width, moe) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))


class HyperConnection(nn.Module):
    """Dynamic hyper-connection coefficients from one projection of the flattened normalised streams, [read (n),
    write (n), mixing (n x n)] = fn x; each = static (e_0 / ones / identity) + scalar gate x tanh(.)."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre = nn.Parameter(F.one_hot(torch.tensor(0), n).float())
        self.base_post = nn.Parameter(torch.ones(n))
        self.base_res = nn.Parameter(torch.eye(n))

    def forward(self, X):
        B, T, n = X.shape[0], X.shape[1], self.n
        h = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))      # (B, T, (2 + n) n)
        pre = self.base_pre + self.alpha_pre * torch.tanh(h[..., :n])
        post = self.base_post + self.alpha_post * torch.tanh(h[..., n:2 * n])
        res = self.base_res + self.alpha_res * torch.tanh(h[..., 2 * n:].reshape(B, T, n, n))
        return pre, post, res


class HCSublayer(nn.Module):
    def __init__(self, d: int, body: nn.Module):
        super().__init__()
        self.hc, self.norm, self.body = HyperConnection(STREAMS, d), nn.RMSNorm(d), body

    def forward(self, X):
        pre, post, comb = self.hc(X)
        return hyper_residual(X, comb, post, self.body(self.norm(mix(pre, X))))


class HCBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.attn = HCSublayer(d, Attention(d, HEAD_DIM, qk_norm=True))
        self.mlp = HCSublayer(d, SwiGLU(d))

    def forward(self, X):
        return self.mlp(self.attn(X))


class HC(nn.Module):
    def __init__(self, width: int, depth: int, vocab: int = 256):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([HCBlock(width) for _ in range(depth)])
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(X.sum(2)))


class MHCBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.attn = Sublayer(d, Attention(d, HEAD_DIM, qk_norm=True))
        self.mlp = Sublayer(d, SwiGLU(d))

    def forward(self, X):
        return self.mlp(self.attn(X))


class MHC(nn.Module):
    def __init__(self, width: int, depth: int, vocab: int = 256):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([MHCBlock(width) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(self.collapse(X)))
