"""One delta-mixer head of experiments/models/llama.py::DeltaMixer in its width limit (numpy, float64): given a
correlation matrix C over the positions, 3*64 + 2 rows i.i.d. N(0, C) (q~, k~, v~, b~, a~; KDA: no a~, its decay is
the constant exp(-5 sigmoid(-4))) and taps i.i.d. N(0, 1/4), shared by the batch rows `seqs` ((lo, hi) ranges). Returns the normalised read
o^_t = o_t / sqrt(|o_t|^2/64 + eps) (H, 64, T) and ms_t. The gate is not sampled (it integrates into kappa_sigma)."""
import numpy as np

CH, TAPS, BIAS, FLOOR = 64, 4, -4.0, -5.0


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def conv(x, w, seqs):
    """x (H, C, T), w (H, C, TAPS): causal, zero-padded per row (seqs: the rows' (lo, hi) position ranges)."""
    y = np.zeros_like(x)
    for lo, hi in seqs:
        for j in range(min(TAPS, hi - lo)):
            y[:, :, lo + j:hi] += w[:, :, j:j + 1] * x[:, :, lo:hi - j]
    return y


def heads(H, chol, rng, mixer="gdn", eps=1e-6, seqs=None):
    T = chol.shape[0]
    seqs = seqs or [(0, T)]

    def rows(*shape):
        return rng.standard_normal(shape + (T,)) @ chol.T

    q, k, v = (silu(conv(rows(H, CH), rng.standard_normal((H, CH, TAPS)) / 2.0, seqs)) for _ in range(3))
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    k = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12)
    beta = sigmoid(rows(H))
    logit = rows(H) + BIAS if mixer == "gdn" else np.full((H, T), BIAS)
    alpha = np.exp(FLOOR * sigmoid(logit))
    o = np.empty((H, CH, T))
    for lo, hi in seqs:
        S = np.zeros((H, CH, CH))
        for t in range(lo, hi):
            S *= alpha[:, t, None, None]
            kt = k[:, :, t]
            S += (beta[:, t, None] * kt)[:, :, None] * (v[:, :, t] - np.einsum("hk,hkv->hv", kt, S))[:, None, :]
            o[:, :, t] = np.einsum("hk,hkv->hv", q[:, :, t], S)
    ms = (o * o).mean(1)
    return o / np.sqrt(ms + eps)[:, None, :], ms


def hermite_sigmoid(K=60, n=200):
    """Normalised Hermite coefficients b_k = E[sigmoid(Z) He_k(Z)] / sqrt(k!) by Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    f = sigmoid(x)
    He = [np.ones_like(x), x.copy()]
    for k in range(1, K):
        He.append(x * He[k] - k * He[k - 1])
    b, fact = [], 1.0
    for k in range(K + 1):
        fact *= max(k, 1)
        b.append((w * f * He[k]).sum() / np.sqrt(fact))
    return np.array(b)


def kappa_sigma(c, n=200):
    """E[sigmoid(Z1) sigmoid(Z2)], corr(Z1, Z2) = c, by 2-D Gauss-Hermite (elementwise in c)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    c = np.asarray(c, dtype=float)
    z2 = c[..., None, None] * x[:, None] + np.sqrt(1.0 - c[..., None, None] ** 2) * x[None, :]
    return (w[:, None] * w[None, :] * sigmoid(x)[:, None] * sigmoid(z2)).sum((-1, -2))
