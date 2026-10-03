"""Shared helpers for the Tensor Programs tests: Python transcriptions of the Lean limit objects of NETSOR⊤+ programs.

A program spec is (mat, tr, sig, inputs, moments): inputs(g, m, k, n, lib) is x^k (unscaled) from the G-vars g[0..k-1]
and the moments m[0..k-1]; moments(g, m, b, lib) is the row function psi_b of the moment m_b (None: no moment, read as
0). `_limit_m` evaluates the limit row map `Programs.GenX.zG K θ*` (limit parameters `thetaStarG`, whose fifth slot
holds the limit moments m*_b = E psi_b(m*_<b; Z)) by Monte Carlo over ξ; `_tsteps_layout` is the instruction layout of
`Programs.GenX.tMat` / `tTr` (MlpTDefs.lean). Shared by tests/test_claims_programs.py and the other Tensor Programs tests.
"""
import math

import numpy as np


def _cls_g(mat, tr, s):
    return 2 * mat[s] + int(tr[s])


def _opp_g(mat, tr, s):
    return 2 * mat[s] + 1 - int(tr[s])


def _chol_rec_c(gram, cl, k, s, memo):
    """`Programs.cholRec` with a class map cl (division by 0 read as 0)."""
    key = (k, s)
    if key in memo:
        return memo[key]
    if s < k:
        if cl[s] == cl[k]:
            acc = sum(_chol_rec_c(gram, cl, s, t, memo) * _chol_rec_c(gram, cl, k, t, memo)
                      for t in range(s) if cl[t] == cl[k])
            piv = _chol_rec_c(gram, cl, s, s, memo)
            val = (gram[k][s] - acc) / piv if piv != 0 else 0.0
        else:
            val = 0.0
    elif s == k:
        acc = sum(_chol_rec_c(gram, cl, k, t, memo) ** 2 for t in range(k) if cl[t] == cl[k])
        val = math.sqrt(max(gram[k][k] - acc, 0.0))
    else:
        val = 0.0
    memo[key] = val
    return val


def _moment(prog, g, m, b, lib):
    val = prog[4](g, m, b, lib)
    return 0.0 if val is None else float(val.mean())


def _limit_m(prog, samples=1_000_000, seed=0):
    """The limit row map with moments (`Programs.GenX.zG K θ*`, `thetaStarG`), by Monte Carlo over ξ ~ N(0, I_K):
    as `_limit_g`, and at stage b the limit moment m*_b = E psi_b(m*_<b; Z_<b) (`Programs.GenX.momStar_eq`)."""
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    xi = np.random.default_rng(seed).standard_normal((K, samples))
    z, dirs, L, lam, c, m = [], [], {}, {}, {}, []
    for k in range(K):
        m.append(_moment(prog, z, m, k, np))
        # only the inputs of k's class enter the Cholesky row of k (other Gram entries are never read)
        xs = {b: sig[b] * inputs(z, m, b, samples, np) for b in range(k + 1) if cl[b] == cl[k]}
        gram = [[float(np.mean(xs[a_] * xs[b])) if (a_ in xs and b in xs) else 0.0 for b in range(k + 1)]
                for a_ in range(k + 1)]
        memo = {}
        for t in range(k + 1):
            L[k, t] = _chol_rec_c(gram, cl, k, t, memo)
        same = [s for s in range(k) if cl[s] == cl[k]]
        opp = [t for t in range(k) if cl[t] == _opp_g(mat, tr, k)]
        for t in opp:
            c[k, t] = float(np.mean(xi[t] * xs[k])) - sum(L[k, u] * float(np.mean(xi[t] * dirs[u])) for u in same)
        used_later = any(mat[j] == mat[k] for j in range(k + 1, K))
        lam[k] = 1.0 / L[k, k] if used_later and L[k, k] != 0 else 0.0

        def gam(s):
            return lam[s] * (L[s, s] * xi[s] + sum(c[s, t] * dirs[t] for t in range(s)
                                                  if cl[t] == _opp_g(mat, tr, s)))
        z.append(L[k, k] * xi[k] + sum(L[k, s] * gam(s) for s in same) + sum(c[k, t] * dirs[t] for t in opp))
        dirs.append(lam[k] * (xs[k] - sum(L[k, u] * dirs[u] for u in same)))
    m.append(_moment(prog, z, m, K, np))
    return c, L, z, m


def _tsteps_layout(T):
    """The instruction layout of `Programs.GenX.tMat` / `tTr` / `tPhi` / `tPsi` (MlpTDefs.lean)."""
    bsz = 2 * T + 3
    K = 2 + bsz * (T + 1)
    lay = dict(bsz=bsz, K=K, f=lambda t: 2 + T + bsz * t, b=lambda t: 2 + 2 * T + 2 + bsz * t,
               out=lambda t: 2 + T + 1 + bsz * t, p=lambda r, t: 2 + r + bsz * t,
               q=lambda r, t: 2 + T + 2 + r + bsz * t,
               pos=lambda k: (k - 2) % bsz, step=lambda k: (k - 2) // bsz)
    return lay
