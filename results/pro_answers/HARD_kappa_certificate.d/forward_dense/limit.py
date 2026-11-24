"""The width limit of the dense proxy's forward Gram chain on a given id pattern (forward_dense.md, Theorem L), and
the two forward-only roles' limits on it. Numerical: the SwiGLU kernel by Gauss-Hermite quadrature (Mehler series),
the attention kernel E[A K^ A^T] by Monte Carlo over head blocks (q, k) with the values integrated exactly, the
norm.weight functional by Monte Carlo over the step row's Gaussian. Supplies no constant of a certificate.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import chain as C
from tensor_engine.primitives.rope import rotary

P, HEAD = C.P, C.HEAD


def _hermite_coefficients(order=60, nodes=200):
    """a_k^2 with E[f(u) f(v)] = sum_k a_k^2 c^k for unit Gaussians of correlation c, f = SiLU (Mehler):
    a_k = E[f(u) He_k(u)] / sqrt(k!), by Gauss-Hermite quadrature on the normalised recurrence."""
    x, wts = np.polynomial.hermite_e.hermegauss(nodes)
    wts = wts / math.sqrt(2 * math.pi)
    f = x / (1 + np.exp(-x))
    out, h_prev, h = [], np.zeros_like(x), np.ones_like(x)
    for k in range(order):
        out.append((wts * f * h).sum() ** 2)
        h_prev, h = h, (x * h - math.sqrt(k) * h_prev) / math.sqrt(k + 1)
    return torch.tensor(out, dtype=torch.float64)


MEHLER = _hermite_coefficients()


def silu_kernel(c):
    """E[silu(u) silu(v)] at unit variances and correlation c (elementwise)."""
    out = torch.zeros_like(c)
    for a2 in reversed(MEHLER.tolist()):
        out = out * c + a2
    return out


def normalised(k):
    d = (k.diagonal() + C.EPS).rsqrt()
    return k * d[:, None] * d[None]


def attention_kernel(kh, groups, gen):
    """E[mean over heads of A K^ A^T] (T x T), A the heads' causal attention weights on each row; the values integrated
    exactly (v independent of q, k, rows N(0, K^)); Monte Carlo over ``groups`` KV groups of 4 heads."""
    r = C.root(kh)
    heads = 4 * groups

    def draw(h):    # (h*64, T) -> (2, P, h, 64)
        z = torch.randn(h * HEAD, C.T, generator=gen, dtype=torch.float64) @ r.T
        return rotary(F.rms_norm(z.reshape(h, HEAD, 2, P).permute(2, 3, 0, 1), (HEAD,)))
    q, k = draw(heads), draw(groups).repeat_interleave(4, 2)
    scores = torch.einsum("bthc,bshc->bhts", q, k) / math.sqrt(HEAD)
    mask = torch.ones(P, P, dtype=torch.bool).tril()
    a = scores.masked_fill(~mask, -math.inf).softmax(-1)        # (2, heads, P, P)
    out = torch.zeros(C.T, C.T, dtype=torch.float64)
    for i in range(2):
        for j in range(2):
            block = kh[i * P:(i + 1) * P, j * P:(j + 1) * P]
            out[i * P:(i + 1) * P, j * P:(j + 1) * P] = torch.einsum("hts,su,hvu->tv", a[i], block, a[j]) / heads
    return out


def limit_gram(ids, groups, gen):
    """The final stream Gram K_infinity (T x T) of the id pattern ``ids``."""
    k = (ids[:, None] == ids[None]).to(torch.float64)
    for _ in range(C.DEPTH):
        k = k + attention_kernel(normalised(k), groups, gen)
        kh = normalised(k)
        k = k + kh * silu_kernel(kh)
    return k


def out_limit(kt, targets):
    """(a, b) of out.weight at Lambda = 1 in the limit (two-particle independence exact)."""
    return C.out_kernel(kt, targets)


def norm_limit(kt, targets, samples, gen):
    """(a, b0) of norm.weight (eta = 1, n sigma_out = 16) in the limit: E[h_a m_c / den] = K~_aS K~_SS^-1 E[h_S m_c / den]."""
    _, onehot, pi = C.class_maps(targets)
    ss, hs = kt[:P, :P], kt[P:, :P]
    h = torch.randn(samples, P, generator=gen, dtype=torch.float64) @ C.root(ss).T
    m = h @ onehot
    den = (m.pow(2).sum(1) - h.sum(1).pow(2) / C.K_CLASSES).sqrt()
    field = h.T @ (m / den[:, None]) / samples                 # (P, D)
    x = 16 * math.sqrt(2 / math.pi) * hs @ torch.linalg.solve(ss, field)
    return C._quadratic(x, x, pi)


if __name__ == "__main__":
    import sys
    patterns, groups = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(1)
    rows = []
    for r in range(patterns):
        gen = torch.Generator().manual_seed(7000 + r)
        ids = torch.arange(C.T)
        if r:                   # pattern 0: id-disjoint rows (Theorem Z: exactly 0)
            p, q = (int(v) for v in torch.randint(0, P, (2,), generator=gen))
            ids[P + p] = q      # the held-out row's position p repeats the step row's position q
        else:
            p = q = -1
        k = limit_gram(ids, groups, gen)
        kt = normalised(k)
        acc = []
        for s in range(64):     # the step row's targets
            targets = torch.multinomial(C.zipf(), P, True, generator=gen)
            acc.append([*out_limit(kt, targets), *norm_limit(kt, targets, 20000, gen)])
        acc = torch.tensor(acc).mean(0)
        rows.append([p, q, *acc.tolist(), k.diagonal().mean().item(), torch.linalg.eigvalsh(kt)[0].item(),
                     kt[P:, :P].abs().max().item()])
        print(" ".join(f"{v:.5e}" if isinstance(v, float) else str(v) for v in rows[-1]), flush=True)
    x = torch.tensor(rows[1:], dtype=torch.float64)
    names = ["a_out", "b_out", "a_norm", "b0_norm"]
    print("coincidence patterns: mean +- se over", len(x))
    for i, name in enumerate(names):
        print(f"  {name}: {x[:, 2 + i].mean():.5e} +- {x[:, 2 + i].std() / len(x) ** 0.5:.1e}")
    torch.save(torch.tensor(rows, dtype=torch.float64), "runs/limit_patterns.pt")
