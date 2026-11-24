"""Per-head forward function of `experiments/models/llama.py::DeltaMixer` at init, in numpy (float64), for sanity checks
of S/out/forward_hybrid.md. A head's Gaussian block given the token Gram Sigma (T x T, unit diagonal): rows q~, k~, v~,
g~ (64 each), b~, a~ (one each), all i.i.d. N(0, Sigma); taps i.i.d. N(0, 1/4). Checks only: no constant of the report
is taken from here."""
import numpy as np

C, K = 64, 4
BIAS, FLOOR, CAP = -4.0, -5.0, 1.0 - 2.0 ** -24


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def conv(x, w, seqs):
    """x (H, C, T), w (H, C, K): causal, zero-padded per sequence."""
    y = np.zeros_like(x)
    for lo, hi in seqs:
        for j in range(K):
            if hi - lo > j:
                y[:, :, lo + j:hi] += w[:, :, j:j + 1] * x[:, :, lo:hi - j]
    return y


def heads(H, chol, seqs, rng, mixer="gdn", eps=1e-6, detail=False):
    """Phi (H, C, T) = gate * rms_norm(delta_rule), and ms(o) (H, T) (and q0.k0 per sequence if detail)."""
    T = chol.shape[0]
    def rows(*shape):
        return rng.standard_normal(shape + (T,)) @ chol.T
    q, k, v = (conv(rows(H, C), rng.standard_normal((H, C, K)) / K ** 0.5, seqs) for _ in range(3))
    q, k, v = silu(q), silu(k), silu(v)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    k = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12)
    beta = sigmoid(rows(H))
    a = rows(H) if mixer == "gdn" else np.zeros((H, T))      # kda: f_down's output is 0 at leading order
    alpha = np.minimum(np.exp(FLOOR * sigmoid(a + BIAS)), CAP)
    gate = sigmoid(rows(H, C))
    o = np.empty((H, C, T))
    for lo, hi in seqs:
        S = np.zeros((H, C, C))
        for t in range(lo, hi):
            S *= alpha[:, t, None, None]
            kt = k[:, :, t]
            proj = np.einsum("hk,hkv->hv", kt, S)
            S += (beta[:, t, None] * kt)[:, :, None] * (v[:, :, t] - proj)[:, None, :]
            o[:, :, t] = np.einsum("hk,hkv->hv", q[:, :, t], S)
    ms = (o * o).mean(1)
    phi = gate * o / np.sqrt(ms + eps)[:, None, :]
    if detail:
        c0 = np.stack([(q[:, :, lo] * k[:, :, lo]).sum(1) for lo, _ in seqs], 1)
        return phi, ms, c0, beta, (v * v).mean(1)
    return phi, ms
