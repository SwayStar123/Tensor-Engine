"""Per-sample attention functionals at full size (T = 64 positions in two rows of P = 32, D = 64 channels, 4 query
heads sharing one key), float64.

Layout (binding for plug-ins): q (n, 4, T, D), k (n, T, D): channel vectors of positions t = 0..63 (row S = 0..31,
row H = 32..63); for each channel and role the 64-vector over positions is N(0, C). All returned matrices are
(n, T, T), already head-averaged ((1/4) sum_h).

API
  sample_X(C, n, gen, root=None, batch=None) -> (q, k)      root: any L with L L^T = C (default Cholesky)
  weights(q, k) -> W namespace: A (n,4,T,T) block-diagonal causal softmax, qt, kt (normalised, rotated), qnorm, knorm
  F(q, k, M)  -> (1/4) sum_h A_h M A_h^T  (the attention summand at matrix M)
  Z_parts(q, k, C, e, rho=None, signed=False) -> dict of (n, T, T) per-sample parts:
      T1  explicit A e A^T                       T2a e_uv |sum C <D_u, D_v>|   T2w rho e_uv (sum|D_u|)(sum|D_v|)
      T3a sum e A A |m| |<g, g>|  (k cross)       T3w 4 rho sum e A A |<g, g>|
      T4a (1/2) sum e A A |n| |<g, g>| + its u<->v transpose (k same)     T4w the 4 rho widening of T4, same
    Z1 = T1 + T2a + T3a + T4a (no widenings), Z = Z1 + T2w + T3w + T4w. This is the reading of J used by ld.py and
    by the Price check (explicit, q and k-cross terms once, k-same with its u<->v copy): Z1 >= |j(X; C, Delta)| for
    |Delta| <= e. Gap 1's literal reading doubles the three u<->v symmetric terms: Z_gap1 = Z + T1 + T2a + T2w + T3a
    + T3w. signed=True: no absolute values, rho = 0, e may be any symmetric zero-diagonal delta: then
    T1 + T2a + T3a + T4a is the Price integrand j(X; C, delta) whose mean is J(C)[delta].
  Z1(parts), Z(parts), Z_gap1(parts): the sums above.

Plug-in: a second-order functional Z2(q, k, C, e, r) should take this layout and return (n, T, T) (or (n, len(uv))
for a subset of entries); weights(q, k) gives A, qt, kt, norms so that it need not recompute the softmax.
"""
import math
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
from tensor_engine.primitives.rope import rotary  # noqa: E402

T, P, D, H = 64, 32, 64, 4
ROWS = (slice(0, P), slice(P, T))
DT = torch.float64


def sample_X(C, n, gen, root=None, batch=None):
    """Draws in ld.heads' order (per batch: q noise (b, 4, D, T), then k noise (b, 1, D, T)), so with
    root = ld.root(C) and batch = ld's batch the samples are identical to ld's."""
    L = torch.linalg.cholesky(C) if root is None else root
    batch = batch or n
    qs, ks = [], []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        zq = torch.randn(b, H, D, T, generator=gen, dtype=DT)
        zk = torch.randn(b, 1, D, T, generator=gen, dtype=DT)
        qs.append((zq @ L.T).transpose(-1, -2))
        ks.append((zk @ L.T)[:, 0].transpose(-1, -2))
    return torch.cat(qs), torch.cat(ks)


def rot(x, inverse=False):
    """x (N, P, X, D): rotate by the in-row angle of the index along dim 1 (engine RoPE)."""
    return rotary(x, inverse=inverse)


def rot_rows(x):
    """x (..., T, D): RoPE at in-row positions."""
    shp = x.shape
    return rot(x.reshape(-1, P, 1, D)).reshape(shp)


def weights(q, k):
    n = q.shape[0]
    qnorm, knorm = q.norm(dim=-1), k.norm(dim=-1)
    qt = rot_rows(q * (math.sqrt(D) / qnorm[..., None]))
    kt = rot_rows(k * (math.sqrt(D) / knorm[..., None]))
    A = q.new_zeros(n, H, T, T)
    mask = torch.ones(P, P, dtype=torch.bool).tril()
    for r in ROWS:
        s = qt[:, :, r] @ kt[:, None, r].transpose(-1, -2) / math.sqrt(D)
        A[:, :, r, r] = s.masked_fill(~mask, -math.inf).softmax(-1)
    return SimpleNamespace(A=A, qt=qt, kt=kt, qnorm=qnorm, knorm=knorm, q=q, k=k)


def F(q, k, M, w=None):
    A = (w or weights(q, k)).A
    return (A @ M @ A.transpose(-1, -2)).mean(1)


def _d_vectors(w, i):
    """D_us (n, 4, u, s, D) for u, s in row i: A_us P_{q_u} R_u^T (k~_s - kbar_u) / |q_u|."""
    r = ROWS[i]
    a, kt = w.A[:, :, r, r], w.kt[:, r]
    n = a.shape[0]
    qhat = w.q[:, :, r] / w.qnorm[:, :, r, None]
    diff = kt[:, None, None] - (a @ kt[:, None])[:, :, :, None]
    diff = rot(diff.reshape(n * H, P, P, D), inverse=True).reshape(n, H, P, P, D)
    diff = diff - qhat[:, :, :, None] * (diff * qhat[:, :, :, None]).sum(-1, keepdim=True)
    return a[..., None] * diff / w.qnorm[:, :, r, None, None]


def _g_vectors(w, i):
    """A_ua g_ua (n, 4, u, a, D), g_ua = P_{k_a} R_a^T q~_u / |k_a|, u, a in row i."""
    r = ROWS[i]
    a, qt = w.A[:, :, r, r], w.qt[:, :, r]
    n = a.shape[0]
    back = qt[:, :, None].expand(n, H, P, P, D)                      # [a, u]
    back = rot(back.reshape(n * H, P, P, D), inverse=True).reshape(n, H, P, P, D)
    khat = (w.k[:, r] / w.knorm[:, r, None])[:, None, :, None]
    back = back - khat * (back * khat).sum(-1, keepdim=True)
    back = back / w.knorm[:, None, r, None, None]
    return a[..., None] * back.transpose(2, 3)


def Z_parts(q, k, C, e, rho=None, signed=False, w=None):
    w = w or weights(q, k)
    mod = (lambda x: x) if signed else torch.abs
    rho = 0.0 if signed else (e.max().item() if rho is None else rho)
    n = q.shape[0]
    A = w.A
    z = lambda: q.new_zeros(n, H, T, T)
    out = {name: z() for name in ("T2a", "T2w", "T3a", "T3w", "T4a", "T4w")}
    out["T1"] = A @ e @ A.transpose(-1, -2)
    dv = [_d_vectors(w, i) for i in range(2)]
    gv = [_g_vectors(w, i) for i in range(2)]
    dn = [d.norm(dim=-1).sum(-1) for d in dv]
    pfull = A @ C @ A.transpose(-1, -2)
    nfull = C @ A.transpose(-1, -2)                                   # [a, v]
    for i, ri in enumerate(ROWS):
        for j, rj in enumerate(ROWS):
            ed = torch.einsum("st,bhvtc->bhvsc", C[ri, rj], dv[j])
            qm = torch.einsum("bhusc,bhvsc->bhuv", dv[i], ed)
            out["T2a"][:, :, ri, rj] = e[ri, rj] * mod(qm)
            out["T2w"][:, :, ri, rj] = rho * e[ri, rj] * dn[i][..., :, None] * dn[j][..., None, :]
            if j < i:
                continue
            gg = mod(gv[i].reshape(n, H, P * P, D) @ gv[j].reshape(n, H, P * P, D).transpose(-1, -2))
            gg = gg.reshape(n, H, P, P, P, P)                          # [u, a, v, b]
            ai, aj, m = A[:, :, ri, ri], A[:, :, rj, rj], C[ri, rj]
            mm = (m[:, None, :] - (m @ aj.transpose(-1, -2))[:, :, None, :, :, None]
                  - (ai @ m)[:, :, :, None, None, :] + (ai @ m @ aj.transpose(-1, -2))[:, :, :, None, :, None])
            t3a = torch.einsum("nhuavb,ab->nhuv", mod(mm) * gg, e[ri, rj])
            t3w = 4 * rho * torch.einsum("nhuavb,ab->nhuv", gg, e[ri, rj])
            for name, val in (("T3a", t3a), ("T3w", t3w)):
                out[name][:, :, ri, rj] = val
                if j != i:
                    out[name][:, :, rj, ri] = val.transpose(-1, -2)
        s = mod(torch.einsum("nhuac,nhubc->nhuab", gv[i], gv[i])) * e[ri, ri]     # [u, a, b], zero on a = b
        nn = nfull[:, :, ri]                                                       # [a, v]
        core = mod(2 * pfull[:, :, ri, None, None, :] - nn[:, :, None, :, None, :] - nn[:, :, None, None, :, :])
        out["T4a"][:, :, ri] = 0.5 * torch.einsum("nhuab,nhuabv->nhuv", s, core)
        out["T4w"][:, :, ri] = 2 * rho * s.sum((-1, -2))[..., None].expand(n, H, P, T)
    for name in ("T4a", "T4w"):
        out[name] = out[name] + out[name].transpose(-1, -2)
    return {name: val.mean(1) for name, val in out.items()}


def Z1(p):
    return p["T1"] + p["T2a"] + p["T3a"] + p["T4a"]


def Z(p):
    return Z1(p) + p["T2w"] + p["T3w"] + p["T4w"]


def Z_gap1(p):
    return Z(p) + p["T1"] + p["T2a"] + p["T2w"] + p["T3a"] + p["T3w"]
