"""Shared helpers for the Tensor Programs tests: Python transcriptions of the Lean limit objects of NETSOR⊤+ programs.

A program spec is (mat, tr, sig, inputs, moments): inputs(g, m, k, n, lib) is x^k (unscaled) from the G-vars g[0..k-1]
and the moments m[0..k-1]; moments(g, m, b, lib) is the row function psi_b of the moment m_b (None: no moment, read as
0). `_limit_m` evaluates the limit row map `Programs.GenX.zG K θ*` (limit parameters `thetaStarG`, whose fifth slot
holds the limit moments m*_b = E psi_b(m*_<b; Z)) by Monte Carlo over ξ; `_tsteps_layout` is the instruction layout of
`Programs.GenX.tMat` / `tTr` (MlpTDefs.lean). Shared by the Tensor Programs tests (`tp_programs.py`).
"""
import math

import numpy as np

from tensor_engine.calculus import MUON, SGD, Assignment
from tensor_engine.param_geometry import both_fans_grow

# Muon on the operators whose fans both grow (the hidden matrix), SGD elsewhere (input and readout layers, vectors).
MUON_HIDDEN_SGD_EDGES = Assignment([(both_fans_grow, MUON, None), (lambda _param, _geometry: True, SGD, None)],
                                   "muon_hidden_sgd_edges")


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


def _gam(s, lam, L, xi, c, dirs, cl, mat, tr):
    """The limit row map's pending term gamma_s of a use whose matrix is used again."""
    return lam[s] * (L[s, s] * xi[s] + sum(c[s, t] * dirs[t] for t in range(s) if cl[t] == _opp_g(mat, tr, s)))


def _moment(prog, g, m, b, lib):
    val = prog[4](g, m, b, lib)
    return 0.0 if val is None else float(val.mean())


def _limit_m(prog, samples=1_000_000, seed=0):
    """The limit row map with moments (`Programs.GenX.zG K θ*`, `thetaStarG`), by Monte Carlo over ξ ~ N(0, I_K):
    as `_limit_g`, and at stage b the limit moment m*_b = E psi_b(m*_<b; Z_<b) (`Programs.GenX.momStar_eq`).
    Returns (c, L, z, m); `_limit_m_xi` also returns the Gaussian rows ξ."""
    return _limit_m_xi(prog, samples, seed)[:4]


def _limit_m_xi(prog, samples=1_000_000, seed=0):
    """`_limit_m` and the K x samples Gaussian rows ξ it ran on."""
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
        z.append(L[k, k] * xi[k] + sum(L[k, s] * _gam(s, lam, L, xi, c, dirs, cl, mat, tr) for s in same)
                 + sum(c[k, t] * dirs[t] for t in opp))
        dirs.append(lam[k] * (xs[k] - sum(L[k, u] * dirs[u] for u in same)))
    m.append(_moment(prog, z, m, K, np))
    return c, L, z, m, xi


class Lin:
    """An affine form a·ξ + c in the Gaussian row ξ ~ N(0, I_K)."""

    def __init__(self, coef, const=0.0):
        self.coef, self.const = coef, const

    def __add__(self, o):
        return Lin(self.coef + o.coef, self.const + o.const) if isinstance(o, Lin) else Lin(self.coef, self.const + o)

    __radd__ = __add__

    def __sub__(self, o):
        return self + (-1.0) * o

    def __mul__(self, o):
        # the product of two forms is only ever read through its mean (a moment's row function, `_moment`)
        if isinstance(o, Lin):
            return _Mean(float(self.coef @ o.coef) + self.const * o.const)
        return Lin(o * self.coef, o * self.const)

    __rmul__ = __mul__


class _Mean:
    def __init__(self, v):
        self.v = v

    def mean(self):
        return self.v


def _limit_exact(prog, tol=1e-12):
    """`_limit_m` evaluated exactly for programs whose inputs are linear in the G-vars: every G-var is an affine form
    in ξ, so every expectation is an inner product of coefficient vectors. Pivots below `tol` are read as 0
    (`Programs.cholRec` divides by 0 as 0). Returns (z, m): the G-var forms and the limit moments."""
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    e = np.eye(K)
    zero = Lin(np.zeros(K))
    z, dirs, L, lam, c, m, xs = [], [], {}, {}, {}, [], []
    for k in range(K):
        m.append(_moment(prog, z, m, k, None))
        x = inputs(z, m, k, 1, np)
        xs.append(sig[k] * x if isinstance(x, Lin) else Lin(np.zeros(K), sig[k] * float(np.asarray(x).mean())))
        same = [s for s in range(k) if cl[s] == cl[k]]
        for s in same:
            num = (xs[k] * xs[s]).mean() - sum(L[s, t] * L[k, t] for t in same if t < s)
            L[k, s] = num / L[s, s] if abs(L[s, s]) > tol else 0.0
        diag = (xs[k] * xs[k]).mean() - sum(L[k, t] ** 2 for t in same)
        L[k, k] = math.sqrt(diag) if diag > tol else 0.0
        opp = [t for t in range(k) if cl[t] == _opp_g(mat, tr, k)]
        for t in opp:
            c[k, t] = xs[k].coef[t] - sum(L[k, u] * dirs[u].coef[t] for u in same)
        used_later = any(mat[j] == mat[k] for j in range(k + 1, K))
        lam[k] = 1.0 / L[k, k] if used_later and L[k, k] > 0 else 0.0

        def gam(s):
            return lam[s] * (L[s, s] * Lin(e[s]) + sum((c[s, t] * dirs[t] for t in range(s)
                                                        if cl[t] == _opp_g(mat, tr, s)), zero))
        z.append(L[k, k] * Lin(e[k]) + sum((L[k, s] * gam(s) for s in same), zero)
                 + sum((c[k, t] * dirs[t] for t in opp), zero))
        dirs.append(lam[k] * (xs[k] - sum((L[k, u] * dirs[u] for u in same), zero)))
    m.append(_moment(prog, z, m, K, None))
    return z, m


def _tsteps_layout(T):
    """The instruction layout of `Programs.GenX.tMat` / `tTr` / `tPhi` / `tPsi` (MlpTDefs.lean)."""
    bsz = 2 * T + 3
    K = 2 + bsz * (T + 1)
    lay = dict(bsz=bsz, K=K, f=lambda t: 2 + T + bsz * t, b=lambda t: 2 + 2 * T + 2 + bsz * t,
               out=lambda t: 2 + T + 1 + bsz * t, p=lambda r, t: 2 + r + bsz * t,
               q=lambda r, t: 2 + T + 2 + r + bsz * t,
               pos=lambda k: (k - 2) % bsz, step=lambda k: (k - 2) // bsz)
    return lay
