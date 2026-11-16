"""The F -> infinity coefficient c1 = lim c(F)/F of eq. (30): P106 (3.3)-(3.7) = P117 (44)-(48), by Monte Carlo.

Independent of c30.py: the macro logits use Gaussian H_ev ~ N(0, Q_a I) (the CLT of M_e a_e), and the local hidden row
(g, q, u) is a fresh draw per member. One local draw per member is unbiased for m_e (independent across e) and b_e.
"""
import math
import torch
from c30 import MU, phi, dphi, dsilu

torch.set_default_dtype(torch.float64)
F_ = torch.nn.functional
QA = 0.35577551981735217                     # E silu(q)^2, q ~ N(0, 1) (P106 quotes 0.35577551981735217)


def sample(S, V, P, k, N, gen):
    toks = torch.randint(V, (S, P), generator=gen)
    labels = torch.randint(V, (S, P), generator=gen)
    n = F_.one_hot(toks, V).sum(1).double()                                       # S,V occupancy
    cnt = torch.einsum("spv,spa->sva", F_.one_hot(toks, V).double(), F_.one_hot(labels, V).double())  # S,V,A
    z = torch.randn(S, N, V, generator=gen)
    I = torch.zeros(S, N, V).scatter_(1, z.topk(k, dim=1).indices, 1.0)
    s = phi(z)
    Hm = torch.randn(S, N, V, V, generator=gen) * math.sqrt(QA)                    # H_ev in R^A (A = V)
    b = torch.randn(S, V, V, generator=gen)
    ell = b + torch.einsum("snv,snva->sva", I * s, Hm)
    Delta = n[..., None] * torch.softmax(ell, -1) - cnt                             # S,V,A
    Cr = I * dphi(z) * torch.einsum("sva,snva->snv", Delta, Hm)
    nr = Cr.norm(dim=2, keepdim=True)
    d = -MU * dphi(z) * torch.where(nr > 0, Cr / nr.clamp_min(1e-300), torch.zeros_like(Cr))
    g = torch.randn(S, N, V, generator=gen)                                        # local row of M (centred or not)
    q = torch.randn(S, N, V, generator=gen)
    u = torch.randn(S, N, V, generator=gen)
    gD = torch.einsum("sna,sva->snv", g, Delta)
    A_, B_ = dsilu(q) * u, F_.silu(q)

    def part(X):
        w = (I * s * X * gD)
        nrm = w.norm(dim=2, keepdim=True)
        return torch.where(nrm > 0, X * w / nrm.clamp_min(1e-300), torch.zeros_like(w))

    beta = -MU * (part(A_) + part(B_))                                               # S,N,V
    m = g[:, :, None, :] * beta[..., None]                                           # S,N,V,A: g beta
    y = (I * d)[..., None] * m
    tot = y.sum(1)
    num = (n[..., None] * (tot * tot)).sum((1, 2)) - (n[:, None, :, None] * y * y).sum((1, 2, 3))
    den = (n[:, None, :] * (I * d) ** 2 * beta ** 2).sum((1, 2))
    return num, den


def c1_hat(V, P, k, kappa, samples, batch=100000, seed=0):
    gen = torch.Generator().manual_seed(seed)
    N = round(k / kappa)
    out = [sample(batch, V, P, k, N, gen) for _ in range(samples // batch)]
    n, d = (torch.cat(c) for c in zip(*out))
    r = n.sum() / d.sum()
    se = (n - r * d).std() * math.sqrt(len(n)) / d.sum()
    return (r / (k - 1)).item(), (se / (k - 1)).item()
