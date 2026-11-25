"""Referee's own definitions (independent of the provers' modules).

Positions: `rows` rows of r, T = rows * r; D channels (even); H query heads, one key head.
x has shape (H + 1, T, D): x[:H] the queries q_h, x[H] the keys k.
A_h[u, a] = softmax over causal a <= u in u's row of <q~_u, k~_a>/sqrt(D), q~ = sqrt(D) R_u q/|q|, k~ likewise.
F(x; M) = (1/H) sum_h A_h M A_h^T.
L_delta = (1/2) sum_roles sum_{a != b} delta_ab <grad_{x_a}, grad_{x_b}>  (exact, by nested forward-mode jets along the
eigenvectors of delta).   j = L F(C) + F(delta),   h = L^2 F(C) + 2 L F(delta).
"""
import math

import torch
from torch.func import jvp, vmap

torch.set_num_threads(1)
DT = torch.float64
ROPE_BASE = 10000.0


def rope_mats(r, D, rows=2):
    """R[t] (T, D, D): rotate-half RoPE of in-row position t % r, angle (t % r) * base^(-2i/D) on the pair (i, i + D/2)."""
    half = D // 2
    inv = ROPE_BASE ** (-torch.arange(0, D, 2, dtype=DT) / D)
    R = torch.zeros(rows * r, D, D, dtype=DT)
    for t in range(rows * r):
        ang = (t % r) * inv
        c, s = ang.cos(), ang.sin()
        for i in range(half):
            R[t, i, i] = c[i]
            R[t, i, i + half] = -s[i]
            R[t, i + half, i] = s[i]
            R[t, i + half, i + half] = c[i]
    return R


def causal(r, rows=2):
    t = torch.arange(rows * r)
    return (t[:, None] // r == t[None, :] // r) & (t[None, :] <= t[:, None])


def attn(x, R, mask, H):
    """A (H, T, T) from x (H + 1, T, D); differentiable, elementary operations only."""
    D = x.shape[-1]
    rD = math.sqrt(D)
    xh = x / (x * x).sum(-1, keepdim=True).sqrt()
    qt = rD * torch.einsum('tij,htj->hti', R, xh[:H])
    kt = rD * torch.einsum('tij,tj->ti', R, xh[H])
    s = torch.einsum('hui,ai->hua', qt, kt) / rD
    w = torch.exp(s) * mask
    return w / w.sum(-1, keepdim=True)


def F(x, M, R, mask, H):
    A = attn(x, R, mask, H)
    return torch.einsum('hua,ab,hvb->uv', A, M, A) / H


def directions(delta, H, D, roles=None):
    """Eigen-directions of the Price operator: (lam (n,), V (n, H+1, T, D)) with
    L f = (1/2) sum_n lam_n d^2/dt^2 f(x + t V_n).  roles: subset of range(H+1) (default all)."""
    T = delta.shape[0]
    lam, W = torch.linalg.eigh(delta)
    roles = list(range(H + 1)) if roles is None else roles
    V = torch.zeros(len(roles), T, D, H + 1, T, D, dtype=DT)
    for n, rho in enumerate(roles):
        for j in range(T):
            for i in range(D):
                V[n, j, i, rho, :, i] = W[:, j]
    lam_all = lam[None, :, None].expand(len(roles), T, D).reshape(-1)
    return lam_all, V.reshape(-1, H + 1, T, D)


def L_apply(f, delta, H, D, roles=None, chunk=None):
    """Returns the function x -> (L_delta f)(x) (restricted to `roles` if given)."""
    lam, V = directions(delta, H, D, roles)

    def second(x, v):
        return jvp(lambda y: jvp(f, (y,), (v,))[1], (x,), (v,))[1]

    def Lf(x):
        d2 = vmap(lambda v: second(x, v), chunk_size=chunk)(V)
        return 0.5 * torch.einsum('n,n...->...', lam, d2)
    return Lf


def oracle_j(x, C, delta, R, mask, H):
    D = x.shape[-1]
    f = lambda y: F(y, C, R, mask, H)
    return L_apply(f, delta, H, D)(x) + F(x, delta, R, mask, H)


def oracle_h(x, C, delta, R, mask, H, chunk=None, roles1=None, roles2=None):
    """h = L^2 F(C) + 2 L F(delta); with roles1/roles2 the operator product L^{roles1} L^{roles2} F(C) only."""
    D = x.shape[-1]
    fC = lambda y: F(y, C, R, mask, H)
    fd = lambda y: F(y, delta, R, mask, H)
    if roles1 is not None:
        inner = L_apply(fC, delta, H, D, roles2)
        return L_apply(inner, delta, H, D, roles1, chunk)(x)
    inner = L_apply(fC, delta, H, D)
    return L_apply(inner, delta, H, D, chunk=chunk)(x) + 2 * L_apply(fd, delta, H, D)(x)


def rand_corr(T, gen, mix=0.7, rank=None):
    """Random PD correlation matrix (mix < 1 keeps it PD); rank given -> PSD of that rank (singular if rank < T)."""
    k = T + 2 if rank is None else rank
    G = torch.randn(T, k, generator=gen, dtype=DT)
    C = G @ G.T
    d = C.diagonal().sqrt()
    C = C / d[:, None] / d[None, :]
    if rank is None:
        C = mix * C + (1 - mix) * torch.eye(T, dtype=DT)
    return C


def rand_sym0(T, gen, scale=1.0):
    d = torch.randn(T, T, generator=gen, dtype=DT) * scale
    d = (d + d.T) / 2
    d.fill_diagonal_(0)
    return d
