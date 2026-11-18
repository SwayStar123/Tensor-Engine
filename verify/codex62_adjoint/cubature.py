"""The two certified Gaussian cubatures (sol sec. 2, astra sec. 3) with the answers' own parameter rules.

Float64 evaluation (the grid sums are not outward-rounded; float error ~1e-13 << the 1e-4 certified slack)."""
import math
import time
from fractions import Fraction as Fr
import numpy as np
from common import integrand


def sol_params(A, Gf, t, s, delta=1 / 8192):
    r = A.shape[1]
    kappa = math.ceil(max(math.sqrt(r), 2 * np.abs(A).sum(1).max()))
    L = math.ceil(math.log2(24 * r / delta))
    h = 8 / (kappa * L)
    d = np.diag(Gf)
    Mt = np.mean(np.exp(d[:t] / 2))
    Ms = np.mean(np.exp(d[t:] / 2))
    ell = 1 / (t * t * s * s) / (Mt * Ms) ** 2 * (1 - 1e-9)  # single monomial: beta_bar = 1/(t^2 s^2), C = 1
    D = math.ceil(math.log2(2 * r * (1 + h) ** (r - 1) / (delta * ell)))
    R = math.ceil(math.sqrt(2 * D))
    J = math.ceil(R / h)
    return dict(r=r, kappa=kappa, L=L, h=h, D=D, R=R, J=J, nodes=(2 * J + 1) ** r, delta=delta)


def astra_params(A, t, s):
    r = A.shape[1]
    rng_t = A[:t].max(0) - A[:t].min(0)
    rng_s = A[t:].max(0) - A[t:].min(0)
    V = [max(Fr(1), Fr(math.ceil(100 * max(a, b)), 100)) for a, b in zip(rng_t, rng_s)]
    h = [1 / (3 * v) for v in V]
    Ms = [math.ceil(4 * v / hh) + math.ceil(6 / hh) for v, hh in zip(V, h)]
    nodes = 1
    for m in Ms:
        nodes *= 2 * m + 1
    return dict(r=r, V=[float(v) for v in V], h=[float(x) for x in h], M=Ms, nodes=nodes)


def grid_sum(A, t, s, idx, hs, Ms, chunk=4_000_000):
    """sum over |n_j|<=M_j of F(n h) prod_j h_j phi(n_j h_j)."""
    axes = [np.arange(-M, M + 1) * h for h, M in zip(hs, Ms)]
    wts = [h * np.exp(-a * a / 2) / math.sqrt(2 * math.pi) for h, a in zip(hs, axes)]
    shape = [len(a) for a in axes]
    total = int(np.prod(shape))
    acc = 0.0
    for start in range(0, total, chunk):
        lin = np.arange(start, min(total, start + chunk))
        sub = np.unravel_index(lin, shape)
        Y = np.stack([axes[j][sub[j]] for j in range(len(axes))], 1)
        W = np.ones(len(lin))
        for j in range(len(axes)):
            W *= wts[j][sub[j]]
        acc += (integrand(A, t, s, idx, Y) * W).sum()
    return acc


def sol_run(A, Gf, t, s, idx, max_nodes=5e8):
    p = sol_params(A, Gf, t, s)
    if p["nodes"] > max_nodes:
        return p, None
    t0 = time.time()
    S = grid_sum(A, t, s, idx, [p["h"]] * p["r"], [p["J"]] * p["r"])
    p["seconds"] = time.time() - t0
    dl = p["delta"]
    return p, (S / (1 + dl), S / (1 - 2 * dl))


def astra_run(A, t, s, idx, max_nodes=5e8):
    p = astra_params(A, t, s)
    if p["nodes"] > max_nodes:
        return p, None
    t0 = time.time()
    Q = grid_sum(A, t, s, idx, p["h"], p["M"])
    p["seconds"] = time.time() - t0
    eta, r = 1e-7, p["r"]
    return p, (Q / (1 + eta) ** r, Q / (1 - eta) ** (2 * r))
