"""P78 referee: Monte Carlo of the answer's wide-stream coefficient c, eq. (30), vectorised over samples.

ablate="no_hessian": logits without the experts' term (delta independent of M), the referee's claim that c = 0 then.
"""
import math
import torch

torch.set_default_dtype(torch.float64)
F_ = torch.nn.functional
MU = math.sqrt(2 / math.pi)


def phi(z):
    return torch.sqrt(F_.softplus(z))


def dphi(z):
    return torch.sigmoid(z) / (2 * phi(z))


def dsilu(q):
    sg = torch.sigmoid(q)
    return sg * (1 + q * (1 - sg))



def sample(S, V, P, k, N, F, gen, ablate=None):
    z = torch.randn(S, N, V, generator=gen)
    q = torch.randn(S, N, F, V, generator=gen)
    u = torch.randn(S, N, F, V, generator=gen)
    b = torch.randn(S, V, V, generator=gen)                    # b[a, v]
    M = torch.randn(S, V, N, F, generator=gen) / math.sqrt(F)
    toks = torch.randint(V, (S, P), generator=gen)
    labels = torch.randint(V, (S, P), generator=gen)
    ar = torch.arange(S)[:, None]
    zt = z.gather(2, toks[:, None, :].expand(S, N, P)).transpose(1, 2)            # S,P,N
    qt = q.gather(3, toks[:, None, None, :].expand(S, N, F, P)).permute(0, 3, 1, 2)  # S,P,N,F
    ut = u.gather(3, toks[:, None, None, :].expand(S, N, F, P)).permute(0, 3, 1, 2)
    I = torch.zeros(S, P, N).scatter_(2, zt.topk(k, dim=2).indices, 1.0)
    a = F_.silu(qt) * ut
    s = phi(zt)
    bt = b.gather(2, toks[:, None, :].expand(S, V, P)).transpose(1, 2)            # S,P,V
    ell = bt if ablate == "no_hessian" else bt + torch.einsum("spn,spnh,sanh->spa", I * s, a, M)
    delta = torch.softmax(ell, -1) - F_.one_hot(labels, V)
    m = torch.einsum("sanh,spa->spnh", M, delta)
    tau = (a * m).sum(-1)
    oh = F_.one_hot(toks, V).to(z.dtype)                                          # S,P,V
    Cr = torch.einsum("spn,spv->snv", I * dphi(zt) * tau, oh)
    w = (I * s)[..., None] * m
    CG = torch.einsum("spnh,spv->snhv", w * dsilu(qt) * ut, oh)
    CU = torch.einsum("spnh,spv->snhv", w * F_.silu(qt), oh)

    def T(C):                                  # S,...,V -> S,P,... : mu C_{t_p} / |C|
        nrm = C.norm(dim=-1, keepdim=True)
        Cn = torch.where(nrm > 0, C / nrm.clamp_min(1e-300), torch.zeros_like(C))
        return MU * torch.einsum("s...v,spv->sp...", Cn, oh)

    d = -dphi(zt) * T(Cr)                                                        # S,P,N
    beta = -dsilu(qt) * ut * T(CG) - F_.silu(qt) * T(CU)                         # S,P,N,F
    y = torch.einsum("sanh,spnh->spna", M, beta) * (d * I)[..., None]            # d M beta on selected
    tot = y.sum(2)
    num = (tot * tot).sum((1, 2)) - (y * y).sum((1, 2, 3))
    den = ((d * I) ** 2 * (beta * beta).sum(-1)).sum((1, 2))
    return num, den


def c_hat(V, P, k, kappa, F, samples, batch=20000, seed=0, ablate=None):
    gen = torch.Generator().manual_seed(seed)
    N = round(k / kappa)
    nums, dens = [], []
    for _ in range(samples // batch):
        n, d = sample(batch, V, P, k, N, F, gen, ablate)
        nums.append(n)
        dens.append(d)
    n, d = torch.cat(nums), torch.cat(dens)
    r = n.sum() / d.sum()
    se = (n - r * d).std() * math.sqrt(len(n)) / d.sum()
    return (F * r / (k - 1)).item(), (F * se / (k - 1)).item()


if __name__ == "__main__":
    import sys
    for args in [(4, 4, 2, 0.5, 4), (2, 1, 2, 0.5, 1), (4, 1, 2, 0.5, 1)]:
        print(args, c_hat(*args, samples=200000), "no_hessian", c_hat(*args, samples=200000, ablate="no_hessian"))
