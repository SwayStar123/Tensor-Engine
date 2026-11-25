"""limit_direct: the dense proxy's limit Gram recursion on one id pattern with entrywise error radii.

Init law: master's limit law (map.md F3): tok N(0, 1), every hidden matrix N(0, 1/fan_in), gains 1.
State: K (64 x 64 stream Gram, step row = positions 0..31, held row = 32..63), radii E >= |K_hat - K_inf| entrywise.
Proved ingredients are marked P, numerical inputs N, in limit_direct.md; this file is a prototype, not a certificate
(floating point, no interval rounding).

Origin: verbatim copy of results/pro_answers/HARD_kappa_certificate.d/limit_direct/ld.py (read-only copy in the swarm
scratchpad, ref/HARD_kappa_certificate.d/limit_direct/ld.py); only the repo-root sys.path line below was added.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
import math

import numpy as np
import torch

from tensor_engine.primitives.rope import rotary

P, T, HEAD = 32, 64, 64
VOCAB = 50304


def mehler(order=80, nodes=240):
    """a_k^2, k < order: E[silu(u) silu(v)] = sum a_k^2 c^k (unit Gaussians of correlation c)."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2 * math.pi)
    f = x / (1 + np.exp(-x))
    out, h_prev, h = [], np.zeros_like(x), np.ones_like(x)
    for k in range(order):
        out.append((w * f * h).sum() ** 2)
        h_prev, h = h, (x * h - math.sqrt(k) * h_prev) / math.sqrt(k + 1)
    return np.array(out), (w * f * f).sum()


A2, SILU2 = mehler()
A2T = torch.tensor(A2)
TAIL = SILU2 - A2.sum()          # sum of the dropped a_k^2 (>= 0 up to rounding)


def g(c):
    """c * kappa(c): the SwiGLU branch kernel at unit diagonal."""
    out = torch.zeros_like(c)
    for a in reversed(A2.tolist()):
        out = out * c + a
    return out * c


def gprime_majorant(x):
    """sum (k+1) a_k^2 x^k for x >= 0: bounds |g'| on [-x, x]; the dropped tail adds TAIL * (order + 1) at x <= 1."""
    out = torch.zeros_like(x)
    for k in reversed(range(len(A2))):
        out = out * x + (k + 1) * A2[k]
    return out


def normalise(k):
    d = k.diagonal().rsqrt()
    return k * d[:, None] * d[None]


def normalise_radii(k, e):
    """Radii of C = K_ab / sqrt(K_aa K_bb) around normalise(k) from entrywise radii e of K (interval evaluation)."""
    d_lo, d_hi = k.diagonal() - e.diagonal(), k.diagonal() + e.diagonal()
    assert (d_lo > 0).all()
    y_lo = (d_hi[:, None] * d_hi[None]).rsqrt()
    y_hi = (d_lo[:, None] * d_lo[None]).rsqrt()
    x_lo, x_hi = k - e, k + e
    lo = torch.minimum(x_lo * y_lo, x_lo * y_hi).clamp_min(-1)
    hi = torch.maximum(x_hi * y_lo, x_hi * y_hi).clamp_max(1)
    c = normalise(k)
    r = torch.maximum(hi - c, c - lo)
    r.fill_diagonal_(0)
    return r


def root(c):
    lam, vec = torch.linalg.eigh(c)
    return vec * lam.clamp_min(0).sqrt()


def heads(c, groups, gen, dtype=torch.float32):
    """One batch of KV groups at the correlation matrix c: (A (G, 4, 2, P, P) causal weights, q, k raw (G, 2, P, h, 64),
    q~, k~ normalised and rotated)."""
    r = root(c).to(dtype)

    def draw(h):
        z = torch.randn(groups, h, HEAD, T, generator=gen, dtype=dtype) @ r.T        # [g, h, channel, t]
        return z.reshape(groups, h, HEAD, 2, P).permute(0, 3, 4, 1, 2)                # [g, row, pos, h, channel]
    q, k = draw(4), draw(1)
    qn = rotary(q * (HEAD ** 0.5 / q.norm(dim=-1, keepdim=True)))
    kn = rotary(k * (HEAD ** 0.5 / k.norm(dim=-1, keepdim=True)))
    scores = torch.einsum("grthc,grsc->ghrts", qn, kn[:, :, :, 0]) / HEAD ** 0.5
    mask = torch.ones(P, P, dtype=torch.bool).tril()
    a = scores.masked_fill(~mask, -math.inf).softmax(-1)                              # [g, h, row, t, s]
    return a, q, k, qn, kn


def full(a):
    """Block-diagonal (.., 64, 64) from (.., 2, P, P)."""
    out = a.new_zeros(*a.shape[:-3], T, T)
    out[..., :P, :P] = a[..., 0, :, :]
    out[..., P:, P:] = a[..., 1, :, :]
    return out


def attention_kernel(c, n, gen, batch=500):
    """Sample mean and entrywise sample variance (over KV groups) of (1/4) sum_h A_h c A_h^T."""
    s1 = torch.zeros(T, T, dtype=torch.float64)
    s2 = torch.zeros(T, T, dtype=torch.float64)
    c32 = c.to(torch.float32)
    done = 0
    while done < n:
        b = min(batch, n - done)
        a = full(heads(c, b, gen)[0])                                                # [g, h, 64, 64]
        y = (a @ c32 @ a.transpose(-1, -2)).mean(1).double()
        s1 += y.sum(0)
        s2 += (y * y).sum(0)
        done += b
    mean = s1 / n
    return mean, (s2 / n - mean * mean).clamp_min(0) * n / (n - 1)


def bernstein(var, n, width, log_term):
    """Maurer-Pontil empirical Bernstein radius for summands in an interval of the given width."""
    return (2 * var * log_term / n).sqrt() + 7 * width * log_term / (3 * (n - 1))


def lipschitz_bound(c, e, rho, n, gen, batch=2, signed=False):
    """Z(e): per-group values of the pathwise bound of |D Att(c)[delta]| for |delta| <= e entrywise (zero diagonal),
    with |m| widened by 4 rho (explicit dependence on the tube). Returns mean, variance over groups, second moment and
    the mean of the three parts (explicit, q, k). ``signed``: no absolute values, rho ignored: the mean is the Price
    form of D Att(c)[e] itself (used to check the formula against finite differences)."""
    mod = (lambda x: x) if signed else torch.abs
    rho = 0.0 if signed else rho
    s1 = torch.zeros(T, T, dtype=torch.float64)
    s2 = torch.zeros(T, T, dtype=torch.float64)
    parts = torch.zeros(3, T, T, dtype=torch.float64)
    done = 0
    while done < n:
        b = min(batch, n - done)
        a, q, k, qn, kn = heads(c, b, gen, torch.float64)
        af = full(a)                                                                  # [g, h, 64, 64]
        explicit = af @ e @ af.transpose(-1, -2)
        # q part: D[t, s, :] = A[t, s] P_{q_t} R_t^T (k~_s - kbar_t) / |q_t|
        qnorm = q.norm(dim=-1).permute(0, 3, 1, 2)                                    # [g, h, row, t]
        qhat = q.permute(0, 3, 1, 2, 4) / qnorm[..., None]                            # [g, h, row, t, c]
        kt = kn[:, :, :, 0]                                                           # [g, row, s, c]
        kbar = torch.einsum("ghrts,grsc->ghrtc", a, kt)
        diff = kt[:, None, :, None, :, :] - kbar[:, :, :, :, None, :]                 # [g, h, row, t, s, c]
        diff = rotary(diff.reshape(b * 8, P, P, HEAD), inverse=True).reshape(b, 4, 2, P, P, HEAD)
        diff = diff - qhat[..., None, :] * (diff * qhat[..., None, :]).sum(-1, keepdim=True)
        d = a[..., None] * diff / qnorm[..., None, None]
        dfull = d.new_zeros(b, 4, T, T, HEAD)
        dfull[:, :, :P, :P] = d[:, :, 0]
        dfull[:, :, P:, P:] = d[:, :, 1]
        ed = torch.einsum("st,ghvtc->ghvsc", c, dfull)
        qmat = mod(torch.einsum("ghusc,ghvsc->ghuv", dfull, ed))
        dn = dfull.norm(dim=-1).sum(-1)                                               # [g, h, u]
        qpart = e * (qmat + rho * dn[..., :, None] * dn[..., None, :])
        # k part: G[u, a, :] = A[u, a] P_{k_a} R_a^T q~_u / |k_a|
        knorm = k.norm(dim=-1)[..., 0]                                                # [g, row, a]
        khat = (k[..., 0, :] / knorm[..., None])[:, None, :, :, None, :]              # [g, 1, row, a, 1, c]
        qt = qn.permute(0, 3, 1, 2, 4)                                                # [g, h, row, u, c]
        back = qt[:, :, :, None, :, :].expand(b, 4, 2, P, P, HEAD)                    # [g, h, row, a, u, c]
        back = rotary(back.reshape(b * 8, P, P, HEAD), inverse=True).reshape(b, 4, 2, P, P, HEAD)
        back = back - khat * (back * khat).sum(-1, keepdim=True)
        back = back / knorm[:, None, :, :, None, None]
        gvec = a[..., None] * back.transpose(3, 4)                                    # [g, h, row, u, a, c]
        cross = torch.zeros(b, 4, T, T, dtype=torch.float64)
        same = torch.zeros(b, 4, T, T, dtype=torch.float64)
        pfull = af @ c @ af.transpose(-1, -2)                                         # [g, h, 64, 64]
        nfull = c @ af.transpose(-1, -2)                                              # [g, h, a, v]
        for i in range(2):
            gi = gvec[:, :, i].reshape(b, 4, P * P, HEAD)
            ri = slice(i * P, (i + 1) * P)
            for j in range(i, 2):
                rj = slice(j * P, (j + 1) * P)
                gj = gvec[:, :, j].reshape(b, 4, P * P, HEAD)
                w = mod(gi @ gj.transpose(-1, -2)).reshape(b, 4, P, P, P, P)          # [u, a, v, b]
                m = c[ri, rj]
                ai, aj = a[:, :, i], a[:, :, j]
                mm = (m[None, None, None, :, None, :] - (m @ aj.transpose(-1, -2))[:, :, None, :, :, None]
                      - (ai @ m)[:, :, :, None, None, :] + (ai @ m @ aj.transpose(-1, -2))[:, :, :, None, :, None])
                z = torch.einsum("ghuavb,ab->ghuv", (mod(mm) + 4 * rho) * w, e[ri, rj])
                cross[:, :, ri, rj] = z
                if j != i:
                    cross[:, :, rj, ri] = z.transpose(-1, -2)
            s = mod(gi @ gi.transpose(-1, -2)).reshape(b, 4, P, P, P, P)
            s = torch.diagonal(s, dim1=2, dim2=4).permute(0, 1, 4, 2, 3)              # [u, a, b]: <G_ua, G_ub>
            s = s * e[ri, ri]                                                         # zero on a = b
            nn = nfull[:, :, ri, :]                                                   # [g, h, a, v]
            core = mod(2 * pfull[:, :, ri, :][:, :, :, None, None, :] - nn[:, :, None, :, None, :]
                       - nn[:, :, None, None, :, :]) + 4 * rho                        # [u, a, b, v]
            same[:, :, ri, :] = 0.5 * torch.einsum("ghuab,ghuabv->ghuv", s, core)
        kpart = cross + same + same.transpose(-1, -2)
        tot = (explicit + qpart + kpart).mean(1)
        s1 += tot.sum(0)
        s2 += (tot * tot).sum(0)
        parts += torch.stack((explicit.mean(1).sum(0), qpart.mean(1).sum(0), kpart.mean(1).sum(0)))
        done += b
    mean = s1 / n
    return mean, (s2 / n - mean * mean).clamp_min(0) * n / (n - 1), s2 / n, parts / n
