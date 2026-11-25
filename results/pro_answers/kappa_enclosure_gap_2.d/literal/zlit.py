"""Gap 1's literal Z_uv(e; X, C) (T1..T4 with the three widenings, both u<->v copies), differentiable, any size.

Layout: q (n, H, T, D), k (n, T, D), T = 2 r positions in two rows of r; for each role and channel the T-vector
over positions is N(0, C). kappa = sqrt(D) replaces the 8 of D = 64 (QK norm to sqrt(D), scores / sqrt(D)).
Z_entry(...) returns (n,) values for one entry (u, v); tau > 0 replaces every |x| by sqrt(x^2 + tau^2) (and every
vector norm |D_us| likewise, except where D_us = 0 identically). Also: the pathwise directional-derivative bounds of literal.md (Lemma D).
"""
import math

import torch

DT = torch.float64
BASE = 10000.0
CG = 2 / math.sqrt(3)


def angles(r, D):
    """(2r, D/2): engine RoPE angle of each position (in-row index) and feature pair (i, i + D/2)."""
    inv = BASE ** (-torch.arange(0, D, 2, dtype=DT) / D)
    return (torch.arange(2 * r, dtype=DT) % r)[:, None] * inv[None]


def rotate(x, ang, inverse=False):
    h = x.shape[-1] // 2
    c, s = ang.cos(), ang.sin()
    x1, x2 = x[..., :h], x[..., h:]
    if inverse:
        return torch.cat([x1 * c + x2 * s, -x1 * s + x2 * c], -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def support(u, r):
    """Positions s of u's row with s <= u (bool, (2r,))."""
    t = torch.arange(2 * r)
    return (t // r == u // r) & (t <= u)


def row(q, k, u, r):
    """Row u of every head: A (n,H,T), g_ua (n,H,T,D), D_us (n,H,T,D), p_u = kappa/|q_u| (n,H)."""
    n, H, T, D = q.shape
    kap = math.sqrt(D)
    ang = angles(r, D)
    kn = k.norm(dim=-1)
    khat = k / kn[..., None]
    kt = kap * rotate(khat, ang)
    qu = q[:, :, u]
    qn = qu.norm(dim=-1)
    qhat = qu / qn[..., None]
    qt = kap * rotate(qhat, ang[u])
    s = torch.einsum("nhd,ntd->nht", qt, kt) / kap
    A = s.masked_fill(~support(u, r), -math.inf).softmax(-1)
    back = rotate(qt[:, :, None, :].expand(n, H, T, D), ang, inverse=True)
    g = (back - khat[:, None] * (back * khat[:, None]).sum(-1, keepdim=True)) / kn[:, None, :, None]
    diff = rotate(kt[:, None] - torch.einsum("nht,ntd->nhd", A, kt)[:, :, None], ang[u], inverse=True)
    diff = diff - qhat[:, :, None] * (diff * qhat[:, :, None]).sum(-1, keepdim=True)
    Dv = A[..., None] * diff / qn[:, :, None, None]
    return A, g, Dv, kap / qn


def _phi(Ru, Rv, C, e, rho, u, v, r, ab, widen, parts):
    Au, gu, Du, _ = Ru
    Av, gv, Dv, _ = Rv
    su, sv = support(u, r), support(v, r)
    out = {}
    out["T1"] = torch.einsum("nha,ab,nhb->nh", Au, e, Av)
    if u != v:
        B = torch.einsum("nhsd,st,nhtd->nh", Du[:, :, su], C[su][:, sv], Dv[:, :, sv])
        nu, nv = Du[:, :, su].pow(2).sum(-1), Dv[:, :, sv].pow(2).sum(-1)
        # D_us = 0 identically at in-row position 0: S_u = 0 there, also in the smoothed Z^tau
        Su = ab(nu.clamp_min(1e-300).sqrt()).sum(-1) if u % r else nu.sum(-1)
        Sv = ab(nv.clamp_min(1e-300).sqrt()).sum(-1) if v % r else nv.sum(-1)
        out["T2"] = e[u, v] * (ab(B) + (rho * Su * Sv if widen else 0))
    else:
        out["T2"] = torch.zeros_like(out["T1"])
    w = 4 * rho if widen else 0.0
    CAv = torch.einsum("ab,nhb->nha", C, Av)
    AuC = torch.einsum("nha,ab->nhb", Au, C)
    ACA = (Au * CAv).sum(-1)
    m = C - CAv[..., :, None] - AuC[..., None, :] + ACA[..., None, None]
    GG = torch.einsum("nhad,nhbd->nhab", gu, gv)
    out["T3"] = (e * Au[..., :, None] * Av[..., None, :] * (ab(m) + w) * ab(GG)).sum((-1, -2))
    nn = 2 * ACA[..., None, None] - CAv[..., :, None] - CAv[..., None, :]
    GU = torch.einsum("nhad,nhbd->nhab", gu, gu)
    out["T4"] = 0.5 * (e * Au[..., :, None] * Au[..., None, :] * (ab(nn) + w) * ab(GU)).sum((-1, -2))
    return out if parts else sum(out.values())


def Z_entry(q, k, C, e, u, v, r, rho=None, tau=0.0, widen=True, parts=False):
    """Z_uv = (1/H) sum_h (Phi_h(u,v) + Phi_h(v,u)); parts=True: dict of the four terms (both copies, head mean)."""
    rho = e.max().item() if rho is None else rho
    ab = (lambda x: (x * x + tau * tau).sqrt()) if tau > 0 else torch.abs
    Ru, Rv = row(q, k, u, r), row(q, k, v, r)
    a = _phi(Ru, Rv, C, e, rho, u, v, r, ab, widen, parts)
    b = _phi(Rv, Ru, C, e, rho, v, u, r, ab, widen, parts)
    if parts:
        return {name: (a[name] + b[name]).mean(1) for name in a}
    return (a + b).mean(1)


def noise(n, H, D, T, gen):
    return torch.randn(n, H, D, T, generator=gen, dtype=DT), torch.randn(n, D, T, generator=gen, dtype=DT)


def apply(L, xi):
    """(q, k) = xi @ L^T per channel; the same xi with another root L' is the common-random-number coupling."""
    return (xi[0] @ L.T).transpose(-1, -2), (xi[1] @ L.T).transpose(-1, -2)


def sample(C, n, H, D, gen, root=None):
    L = torch.linalg.cholesky(C) if root is None else root
    return apply(L, noise(n, H, D, C.shape[0], gen))


def grads(q, k, C, e, u, v, r, **kw):
    """Z (n,), per-sample gradients gq (n,H,T,D), gk (n,T,D) (autograd; sign(0) = 0)."""
    q = q.clone().requires_grad_(True)
    k = k.clone().requires_grad_(True)
    z = Z_entry(q, k, C, e, u, v, r, **kw)
    gq, gk = torch.autograd.grad(z.sum(), (q, k))
    return z.detach(), gq, gk


def omega(x, Cinv, e, alpha):
    """omega_a = sum_b e_ab |w_b| + alpha/(1-alpha) |e_a|_2 ||w||_F, w = C^-1 x over positions; x (..., T, D)."""
    w = torch.einsum("ab,...bd->...ad", Cinv, x)
    wn = w.norm(dim=-1)
    fro = wn.pow(2).sum(-1, keepdim=True).sqrt()
    return wn @ e + alpha / (1 - alpha) * e.norm(dim=0) * fro


def z2t(q, k, C, e, u, v, r, alpha=None, **kw):
    """Z (n,), Z2^T (n,) = (1/2) sum_roles sum_a omega_a |grad_{x_a} Z|, and its role parts (k, q)."""
    lam = torch.linalg.eigvalsh(C)[0].item()
    alpha = e.norm().item() / lam if alpha is None else alpha
    Cinv = torch.linalg.inv(C)
    z, gq, gk = grads(q, k, C, e, u, v, r, **kw)
    pk = 0.5 * (omega(k, Cinv, e, alpha) * gk.norm(dim=-1)).sum(-1)
    pq = 0.5 * (omega(q, Cinv, e, alpha) * gq.norm(dim=-1)).sum((-1, -2))
    return z, pk + pq, pk, pq


def lemma_d_bounds(q, k, e, u, v, r, om_k, om_q, rho=None):
    """Pathwise bounds of Lemma D: (bk, bq) with sum_a om_k[a] |grad_{k_a} Z| <= bk and
    sum_{h,a} om_q[h,a] |grad_{q_{h,a}} Z| <= bq.  om_k (n,T), om_q (n,H,T)."""
    rho = e.max().item() if rho is None else rho
    n, H, T, D = q.shape
    kap = math.sqrt(D)
    rel = support(u, r) | support(v, r)
    rk = kap / k.norm(dim=-1)                                  # (n,T)
    rs = rk[:, rel].max(-1).values                              # r*
    eps = (rk * om_k)[:, rel].max(-1).values                    # max_a r_a omega_a
    p = kap / q.norm(dim=-1)                                    # (n,H,T)
    pp = p[:, :, u] * p[:, :, v] * (u != v)
    cg = CG
    br = (2 + 2 * cg / kap) * (1 + 4 * rho) + 2 + (2 + 4 * rho) + 2 + (1 + 2 * rho) * 2 * cg / kap
    bk = (2 * eps[:, None] * rho * (2 + 2 * (2 + 1 / kap) * (1 + rho) * pp + rs[:, None] ** 2 * br)).mean(1)
    eu, ev = p[:, :, u] * om_q[:, :, u], p[:, :, v] * om_q[:, :, v]
    es = eu + ev if u != v else 2 * eu
    bq = (rho * es * (2 + (4 + 2 * cg / kap) * (1 + rho) * pp
                      + rs[:, None] ** 2 * (8 + 4 / kap + rho * (12 + 12 / kap)))).sum(1) / H
    return bk, bq
