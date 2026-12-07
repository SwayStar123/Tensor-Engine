"""Executable NETSOR programs (stage-3 backprop, general NETSOR-T, one muP SGD step of an MLP) and their Monte Carlo
limits, in the spec format of tp_helpers; shared by the Tensor Programs numerics."""
import math

import numpy as np
import torch

from tensor_engine import torch_ops

from .tp_helpers import _chol_rec_c, _cls_g, _moment, _opp_g

D = torch.float64


def _prog_t(kind):
    """Backprop through a 2-layer tanh MLP at init, as a NETSOR⊤ program of class FwdThenBwd:
        g0 = W0 1, g1 = W1 tanh(g0)                         (forward pass)
      "reuse" (loss ½‖g1‖²: the backward signal is the forward output):
        g2 = W1ᵀ g1, g3 = W0ᵀ (tanh'(g0) g2)              (backward pass)
      "fresh" (linear readout with a fresh vector v = W2 1):
        g2 = W2 1, g3 = W1ᵀ g2, g4 = W0ᵀ (tanh'(g0) g3)
    Returns (mat, tr, sigma, inputs) with inputs(g, k, lib) = x^k (unscaled)."""
    th = lambda lib, v: lib.tanh(v)
    if kind == "reuse":
        mat, tr, sig = (0, 1, 1, 0), (False, False, True, True), (1.0, 1.2, 0.9, 1.1)

        def inputs(g, k, n, lib):
            return [lambda: lib.ones(n) if lib is np else torch.ones(n, dtype=D), lambda: th(lib, g[0]),
                    lambda: g[1], lambda: (1 - th(lib, g[0]) ** 2) * g[2]][k]()
    else:
        mat, tr, sig = (0, 1, 2, 1, 0), (False, False, False, True, True), (1.0, 1.2, 1.0, 0.9, 1.1)

        def inputs(g, k, n, lib):
            one = (lambda: np.ones(n)) if lib is np else (lambda: torch.ones(n, dtype=D))
            return [one, lambda: th(lib, g[0]), one, lambda: g[2], lambda: (1 - th(lib, g[0]) ** 2) * g[3]][k]()
    return mat, tr, sig, inputs


def _limit_t(kind, samples=2_000_000, seed=0):
    """The limit Z = phiT θ* ξ (`Programs.thetaStar`) by Monte Carlo over ξ."""
    mat, tr, sig, inputs = _prog_t(kind)
    xi = np.random.default_rng(seed).standard_normal((len(mat), samples))
    z, theta = [], []
    for k in range(len(mat)):
        x = sig[k] * inputs(z, k, samples, np)
        a = math.sqrt(np.mean(x ** 2))
        b, part = 0.0, [s for s in range(k) if mat[s] == mat[k]]
        if tr[k] and part:
            s = part[0]
            xs = sig[s] * inputs(z, s, samples, np)
            b = float(np.mean(z[s] * x) / np.mean(xs ** 2))
            z.append(b * xs + a * xi[k])
        else:
            z.append(a * xi[k])
        theta.append((a, b))
    return theta, z


def _prog_g():
    """A training-step-like general NETSOR⊤ program (not in class FwdThenBwd): the backprop program "reuse" above
    (g0 = W0 1, g1 = W1 tanh(g0), g2 = W1ᵀ g1, g3 = W0ᵀ (tanh'(g0) g2)), then
        g4 = W1 tanh(g0 + 0.5 g3)   (W1 forward again, on an input that depends on the backward pass)
        g5 = W0 g3                  (W0 forward again, on its own transposed output)."""
    mat, tr, sig = (0, 1, 1, 0, 1, 0), (False, False, True, True, False, False), (1.0, 1.2, 0.9, 1.1, 1.0, 0.8)

    def inputs(g, k, n, lib):
        tanh = (lambda v: torch.tanh(v)) if lib is torch else np.tanh
        one = (lambda: np.ones(n)) if lib is np else (lambda: torch.ones(n, dtype=D))
        return [one, lambda: tanh(g[0]), lambda: g[1], lambda: (1 - tanh(g[0]) ** 2) * g[2],
                lambda: tanh(g[0] + 0.5 * g[3]), lambda: g[3]][k]()
    return mat, tr, sig, inputs


def _run_g(n, gen):
    mat, tr, sig, inputs = _prog_g()
    w = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(max(mat) + 1)]
    g = []
    for k in range(len(mat)):
        g.append(torch_ops.linear(inputs(g, k, n, torch), w[mat[k]], 1, 1, factor=sig[k] / math.sqrt(n),
                                  transpose=tr[k]))
    return g


def _limit_g(samples=1_000_000, seed=0):
    """The limit Z = `Programs.zG K θ* ξ` (row map with the limit parameters `Programs.thetaStarG`), by Monte Carlo
    over ξ: Z_k = Σ_(s<k, same) L_ks γ_s + L_kk ξ_k + Σ_(t<k, opposite) c_tk dir_t, γ_s = λ_s (L_ss ξ_s +
    Σ_(t<s, opposite) c_ts dir_t), dir_k = λ_k (x~^k − Σ_(u<k, same) L_ku dir_u), c_tk = E[ξ_t x~^k] −
    Σ_u L_ku E[ξ_t dir_u] (= E[ξ_t res_k]), λ_k = 1/L_kk for a use whose matrix is used again."""
    mat, tr, sig, inputs = _prog_g()
    K = len(mat)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    xi = np.random.default_rng(seed).standard_normal((K, samples))
    z, dirs, L, lam, c = [], [], {}, {}, {}
    for k in range(K):
        xs = [sig[b] * inputs(z, b, samples, np) for b in range(k + 1)]
        gram = [[float(np.mean(xs[a_] * xs[b])) for b in range(k + 1)] for a_ in range(k + 1)]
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
    return c, L, z


def _stats_g(g, lib):
    tanh = (lambda v: torch.tanh(v)) if lib is torch else np.tanh
    return [float((g[2] * tanh(g[0])).mean()), float(g[3].mean()), float((g[4] * g[1]).mean()),
            float((g[4] ** 2).mean()), float((g[5] * g[0]).mean()), float((g[5] * g[3]).mean()),
            float((g[5] ** 2).mean())]


ETA, RHO_M, S_M = 0.5, 0.6, 0.8


def _lib_fns(lib):
    """act = tanh, act' = 1 - tanh², and the logistic loss derivative ℓ'(f) = -1/(1 + e^f) (label +1)."""
    tanh = torch.tanh if lib is torch else np.tanh
    return tanh, (lambda v: 1 - tanh(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _hbar(g, lib):
    """h̄1' = ρ g0 + s g1 - η ρ g5 act'(g0): the first-layer pre-activation on ξ̄ after the step."""
    _, dact, _ = _lib_fns(lib)
    return RHO_M * g[0] + S_M * g[1] - ETA * RHO_M * g[5] * dact(g[0])


def _ones(n, lib):
    return torch.ones(n, dtype=D) if lib is torch else np.ones(n)


def _prog_mlp(dl_override=None):
    """`Programs.GenX.mlpMat`, `mlpTr`, σ ≡ 1, `mlpPhi`, `mlpPsi` with act = tanh: g0 = h1, g1 (h̄1 = ρ g0 + s g1),
    g2 = v, g3 = h2 = W tanh(g0)/√n, g4 a placeholder, g5 = Wᵀ δh2/√n (δh2 = ℓ'(m4) v act'(h2)),
    g6 = W tanh(h̄1')/√n; m4 = f, m5 = ms(δh2), m6 = ⟨tanh(h1), tanh(h̄1')⟩_n, m7 = f'. The loss derivative is the
    logistic one unless `dl_override` is given."""
    mat, tr, sig = (0, 1, 2, 3, 4, 3, 3), (False,) * 5 + (True, False), (1.0,) * 7

    def inputs(g, m, k, n, lib):
        act, dact, dl = _lib_fns(lib)
        dl = dl_override or dl
        if k == 3:
            return act(g[0])
        if k == 5:
            return dl(m[4]) * g[2] * dact(g[3])
        if k == 6:
            return act(_hbar(g, lib))
        return _ones(n, lib)

    def moments(g, m, b, lib):
        act, dact, dl = _lib_fns(lib)
        dl = dl_override or dl
        if b == 4:
            return g[2] * act(g[3])
        if b == 5:
            return (dl(m[4]) * g[2] * dact(g[3])) ** 2
        if b == 6:
            return act(g[0]) * act(_hbar(g, lib))
        if b == 7:
            return (g[2] - ETA * dl(m[4]) * act(g[3])) * act(g[6] - ETA * m[6] * dl(m[4]) * g[2] * dact(g[3]))
        return None
    return mat, tr, sig, inputs, moments


def _run_m(prog, n, gen, keep=False, w=None):
    """The executed NETSOR⊤+ program; returns (G-vars, moments m_0..m_K[, matrices]). ``w``: matrices drawn so far,
    shared with the other programs run on the same draws (`_deg_runs`) and so kept."""
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    shared = w is not None
    w = {} if w is None else w
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if mat[k] not in w:
            w[mat[k]] = torch.randn(n, n, generator=gen, dtype=D)
        x = sig[k] * inputs(g, m, k, n, torch)
        g.append(torch_ops.linear(x, w[mat[k]], 1, 1, factor=1 / math.sqrt(n), transpose=tr[k]))
        if not (keep or shared) and not any(mat[j] == mat[k] for j in range(k + 1, K)):
            del w[mat[k]]
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w) if keep else (g, m)


def _stats_mlp(g, m, lib):
    _, dact, _ = _lib_fns(lib)
    dh1 = ETA * RHO_M * g[5] * dact(g[0])                       # first-layer feature change on ξ̄ (up to sign)
    return [m[4], m[5], m[6], m[7], float((dh1 ** 2).mean()), float((g[5] ** 2).mean()),
            float((g[6] * g[3]).mean()), float((g[6] ** 2).mean()), float((g[5] * g[0]).mean())]


XI, XBAR = torch.tensor([1.0, 0.0], dtype=D), torch.tensor([RHO_M, S_M], dtype=D)


def _mlp_forward(U, W, v, x):
    """(h1, h2, f) of f(x) = <v, tanh(W tanh(U x)/√n)>_n, by the executed op `torch_ops.linear`."""
    h1 = U @ x
    h2 = torch_ops.linear(torch.tanh(h1), W, 1, 1, factor=1 / math.sqrt(len(v)))
    return h1, h2, (v * torch.tanh(h2)).sum() / len(v)


def _mlp_sgd_step(U, W, v):
    """f(ξ) and the weights after one μP SGD step (lr η n on U, W, v; loss log(1 + e^-f) at ξ = (1, 0)), by torch
    autograd on the executed op."""
    U, W, v = (a.clone().requires_grad_(True) for a in (U, W, v))
    f = _mlp_forward(U, W, v, XI)[2]
    gU, gW, gv = torch.autograd.grad(torch.nn.functional.softplus(-f), (U, W, v))
    with torch.no_grad():
        n = len(v)
        return float(f), (U - ETA * n * gU, W - ETA * n * gW, v - ETA * n * gv)


_PIV_TOL = 1e-7


def _chol_rec_tol(gram, cl, k, s, memo):
    """`Programs.cholRec` with a class map (division by 0 read as 0), zero pivots detected up to _PIV_TOL."""
    key = (k, s)
    if key in memo:
        return memo[key]
    if s < k:
        if cl[s] == cl[k]:
            acc = sum(_chol_rec_tol(gram, cl, s, t, memo) * _chol_rec_tol(gram, cl, k, t, memo)
                      for t in range(s) if cl[t] == cl[k])
            piv = _chol_rec_tol(gram, cl, s, s, memo)
            val = (gram[k][s] - acc) / piv if piv != 0 else 0.0
        else:
            val = 0.0
    elif s == k:
        acc = sum(_chol_rec_tol(gram, cl, k, t, memo) ** 2 for t in range(k) if cl[t] == cl[k])
        rad = gram[k][k] - acc
        val = math.sqrt(rad) if rad > _PIV_TOL * max(1.0, gram[k][k]) else 0.0
    else:
        val = 0.0
    memo[key] = val
    return val


def _limit_deg(prog, exact_m=None, samples=1_000_000, seed=0, with_m=False):
    """As `_limit_m`, with zero pivots read as 0 (`_chol_rec_tol`), antithetic ξ, and limit moments overridden by their
    exact values where given (a moment that is 0 in the limit must be 0 exactly for its pivot to be 0)."""
    exact_m = exact_m or {}
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    half = np.random.default_rng(seed).standard_normal((K, samples // 2))
    xi = np.concatenate([half, -half], axis=1)
    z, dirs, L, lam, c, m = [], [], {}, {}, {}, []
    for k in range(K):
        m.append(exact_m.get(k, _moment(prog, z, m, k, np)))
        xs = {b: sig[b] * inputs(z, m, b, xi.shape[1], np) for b in range(k + 1) if cl[b] == cl[k]}
        gram = [[float(np.mean(xs[a_] * xs[b])) if (a_ in xs and b in xs) else 0.0 for b in range(k + 1)]
                for a_ in range(k + 1)]
        memo = {}
        for t in range(k + 1):
            L[k, t] = _chol_rec_tol(gram, cl, k, t, memo)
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
    if with_m:
        m.append(exact_m.get(K, _moment(prog, z, m, K, np)))
        return L, z, m
    return L, z
