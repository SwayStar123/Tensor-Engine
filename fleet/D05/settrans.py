"""PointNet max pool and set-transformer pooling (PMA: one learned seed attending over the set), spelled several ways."""
import sys
import torch
import torch.nn.functional as F
from torch import nn
from harness import N, B, FIN, compare, SGD, ADAM


def pma_sdpa(self, h):
    seed = self.seed.expand(h.shape[0], -1, -1)
    return F.scaled_dot_product_attention(self.q(seed), self.k(h), self.v(h)).squeeze(1)


def pma_manual(self, h):
    seed = self.seed.expand(h.shape[0], -1, -1)
    scores = self.q(seed) @ self.k(h).transpose(1, 2) / h.shape[-1] ** 0.5
    return (scores.softmax(-1) @ self.v(h)).squeeze(1)


def pma_einsum(self, h):
    seed = self.seed.expand(h.shape[0], -1, -1)
    scores = torch.einsum("bqd,bnd->bqn", self.q(seed), self.k(h)) / h.shape[-1] ** 0.5
    return torch.einsum("bqn,bnd->bqd", scores.softmax(-1), self.v(h)).squeeze(1)


def pma_weighted_sum(self, h):
    seed = self.seed.expand(h.shape[0], -1, -1)
    scores = (self.q(seed) * self.k(h)).sum(-1) / h.shape[-1] ** 0.5      # B, N
    return (scores.softmax(-1).unsqueeze(-1) * self.v(h)).sum(1)


def pma_logsumexp(self, h):
    seed = self.seed.expand(h.shape[0], -1, -1)
    scores = (self.q(seed) * self.k(h)).sum(-1) / h.shape[-1] ** 0.5
    weights = (scores - scores.logsumexp(-1, keepdim=True)).exp()
    return (weights.unsqueeze(-1) * self.v(h)).sum(1)


def pma_exp_norm(self, h):
    seed = self.seed.expand(h.shape[0], -1, -1)
    scores = ((self.q(seed) * self.k(h)).sum(-1) / h.shape[-1] ** 0.5).exp()
    return ((scores / scores.sum(-1, keepdim=True)).unsqueeze(-1) * self.v(h)).sum(1)


def pma_mha(self, h):
    return self.mha(self.seed.expand(h.shape[0], -1, -1), h, h, need_weights=False)[0].squeeze(1)


POOLS = {f.__name__: f for f in (pma_sdpa, pma_manual, pma_einsum, pma_weighted_sum, pma_logsumexp, pma_exp_norm,
                                 pma_mha)}


def make(pool):
    class SetTransformer(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.enc = nn.Linear(FIN, width, bias=False)
            self.seed = nn.Parameter(torch.randn(1, 1, width))
            self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
            if pool is pma_mha:
                self.mha = nn.MultiheadAttention(width, 1, bias=False, batch_first=True)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.head(torch.relu(pool(self, torch.relu(self.enc(x)))))
    return SetTransformer


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(B, N, FIN)
    opt = {"adam": ADAM, "sgd": SGD}[sys.argv[1] if len(sys.argv) > 1 else "adam"]
    only = sys.argv[2:]
    cases = {k: (make(p), lambda m: (x,), {"x": "BTF"}) for k, p in POOLS.items() if not only or k in only}
    compare(cases, opt=opt)
