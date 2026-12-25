"""Frozen predictions (theory only, no executed optimizer): SOAP step-one operator norm, AdaMuon NS-stage stable-rank ratio."""
import json
import math
import sys

import numpy as np
from scipy.special import eval_gegenbauer, comb
from scipy.integrate import quad

from tensor_engine.update_norms import ADAMUON

NS = ADAMUON.transform.inner.inner.orthogonaliser.rules.singular_value_map
U = {"float32": 2.0 ** -24, "float64": 2.0 ** -53}


def spectrum(law, n, rng):
    """Singular values of the gradient laws (MP: rank-4 signal + iid noise at B = n; flat: linspace(1/2, 1))."""
    if law == "flat":
        return np.linspace(0.5, 1.0, n) * 2.0
    noise = rng.standard_normal((n, n)) / math.sqrt(n)        # MP (quarter circle) edge 2
    u, v = rng.standard_normal((n, 4)), rng.standard_normal((n, 4))
    signal = (u / np.linalg.norm(u, axis=0)) @ np.diag([6.0, 5.0, 4.0, 3.0]) @ (v / np.linalg.norm(v, axis=0)).T
    return np.linalg.svd(signal + noise, compute_uv=False)


def soap_op(s, eps, u, rng, c=1.0):
    """||F||_op, F = Adam's step-one sign map of Q_L^T G Q_R with eigh backward error eta = c u s_max^2 / sqrt(n) per entry
    on each Gram (first-order eigenvector perturbation, rotation capped at full mixing)."""
    n = len(s)
    eta = c * u * s.max() ** 2 / math.sqrt(n)
    el, er = rng.standard_normal((n, n)) * eta, rng.standard_normal((n, n)) * eta
    el, er = (el + el.T) / math.sqrt(2), (er + er.T) / math.sqrt(2)
    si, sj = s[:, None], s[None, :]
    gap = si ** 2 - sj ** 2
    np.fill_diagonal(gap, 1.0)
    r = (si * er - sj * el) / gap
    cap = np.maximum(si, sj)
    r = np.clip(r, -cap, cap)
    np.fill_diagonal(r, s)
    return np.linalg.norm(r / (np.abs(r) + eps), 2)


def kernel_modes(k, lmax=60):
    """Funk-Hecke eigenvalues lambda_l (P_l(1) = 1) and multiplicities of sgn(z . w) on S^(k-1), odd l."""
    if k == 1:
        return [(1.0, 1)]
    out = []
    a = (k - 2) / 2
    for l in range(1, lmax, 2):
        if k == 2:
            lam = 2 * math.sin(l * math.pi / 2) / (l * math.pi)
            mult = 2
        else:
            w = lambda t: (1 - t * t) ** ((k - 3) / 2)
            norm = quad(w, -1, 1)[0]
            p = lambda t: eval_gegenbauer(l, a, t) / eval_gegenbauer(l, a, 1.0)
            lam = 2 * quad(lambda t: p(t) * w(t), 0, 1, limit=200)[0] / norm
            mult = int(comb(l + k - 1, k - 1) - comb(l + k - 3, k - 1))
        out.append((abs(lam), mult))
    return out


def adamuon_ns_ratio(k, n):
    """r = sigma_max sqrt(n) / ||.||_F of NS(Sign(M)) for k equal lag terms: discrete kernel modes above BBP plus a
    quarter-circle bulk carrying the remaining energy, through the engine's quintic map."""
    modes = sorted(kernel_modes(k), reverse=True) if k is not None else []      # None: full-rank M, bulk only
    vals, energy, count = [], 0.0, 0
    for lam, mult in modes:
        rest = 1 - energy
        if lam ** 2 * n <= rest or count + mult > n:
            break
        vals += [lam] * mult
        energy += mult * lam ** 2
        count += mult
    m = n - count
    edge = 2 * math.sqrt(max(1 - energy, 0.0) / n)
    q = (np.arange(m) + 0.5) / m                              # quarter-circle quantiles on [0, edge]
    grid = np.linspace(0, 1, 4001)
    cdf = (2 / math.pi) * (np.arcsin(grid) + grid * np.sqrt(1 - grid ** 2))
    bulk = edge * np.interp(q, cdf, grid)
    sig = np.concatenate([vals, bulk])
    out = np.array([float(NS(float(x))) for x in sig])
    return out.max() * math.sqrt(n) / math.sqrt((out ** 2).sum())


def main():
    pred = {"soap": {}, "adamuon_ns": {}, "adamuon_full": {}}
    for law in ("mp", "flat"):
        for dtype in ("float32", "float64"):
            for rel in (1e-6, 1e-4, 1e-2):
                for n in (128, 512, 2048):
                    ops = []
                    for seed in range(3):
                        rng = np.random.default_rng(1000 + seed)
                        s = spectrum(law, n, rng)
                        eps = rel * math.sqrt((s ** 2).mean())
                        ops.append(soap_op(s, eps, U[dtype], rng))
                    pred["soap"][f"{law}|{dtype}|{rel:g}|{n}"] = float(np.mean(ops))
    for k in (2, 3, 5, "flat"):
        for n in (128, 256, 512, 1024, 2048, 4096):
            pred["adamuon_ns"][f"{k}|{n}"] = adamuon_ns_ratio(None if k == "flat" else k, n)
            pred["adamuon_full"][f"{k}|{n}"] = 2.0 if k == "flat" else max(kernel_modes(k))[0] * math.sqrt(n)
    json.dump(pred, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
