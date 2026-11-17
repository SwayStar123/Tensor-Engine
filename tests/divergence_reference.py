"""The exact partial divergence of a spectral map on one matrix (Daleckii-Krein): the reference the Stein divergence's
deterministic equivalent (`equivalents.divergence`) is validated against."""
from __future__ import annotations

import numpy as np


def spectral_divergence(g: np.ndarray, f, df, normalised: bool, divided_difference=None) -> tuple[np.ndarray, np.ndarray]:
    """The partial divergence of F(G) = U f(S) V^T (with ``normalised``, f(S / ||G||_F), as Newton-Schulz after its
    normalisation): D_jl = Sum_i dF_ij / dG_il = V diag(c) V^T with, for k <= r = min(m, n),
    c_k = f'(s_k) + Sum_{l != k} (s_l f(s_l) - s_k f(s_k)) / (s_l^2 - s_k^2) + (m - r) f(s_k) / s_k, and c_k = Sum_l f(s_l) / s_l
    for the n - r null directions of a wide G; the normalisation adds -t_k^2 f'(t_k) / ||G||_F with t = s / ||G||_F (f' in
    t). Returns (V, c)."""
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=True)
    r = min(m, n)
    s = s[:r]
    norm = float(np.linalg.norm(s)) if normalised else 1.0
    if normalised and norm == 0.0:
        raise ValueError("spectral_divergence cannot normalise a zero matrix")
    t = s / norm
    fs, dfs = f(t), df(t) / norm                  # f and its derivative in s
    c = np.zeros(n)
    zero = s == 0
    if np.any(zero) and (not np.all(np.isfinite(dfs[zero])) or np.any(fs[zero] != 0)):
        raise ValueError("spectral_divergence requires f(0) = 0 and finite f'(0) at a zero singular value")
    for k in range(r):
        terms = []
        for ell in range(r):
            if ell == k:
                continue
            if divided_difference is not None:
                terms.append(divided_difference(float(t[k]), float(t[ell])) / norm)
            elif s[ell] == s[k]:
                terms.append(dfs[k] if s[k] == 0 else (fs[k] + s[k] * dfs[k]) / (2.0 * s[k]))
            else:
                terms.append((s[ell] * fs[ell] - s[k] * fs[k]) / (s[ell] ** 2 - s[k] ** 2))
        radial = dfs[k] if s[k] == 0 else fs[k] / s[k]
        c[k] = dfs[k] + sum(terms) + (m - r) * radial
        if normalised:
            c[k] -= t[k] ** 2 * dfs[k]
    if n > r:
        ratios = dfs.copy()
        np.divide(fs, s, out=ratios, where=~zero)
        c[r:] = np.sum(ratios)
    return vt.T, c
