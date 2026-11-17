"""(40)-(43) on the executed block (no conv, so the base law has independent packets): f = y_5 . y_4 / p (|f| <= 1,
F* = 1), T = 6, base C0 = I (block 0, distinct tokens), C = C0 + E with E = theta (J - I) / 2 (all 26 driver channels:
q, k, v, beta, decay). Delta = E_C f - E_C0 f by a coupled MC (same normals through C^1/2 and C0^1/2), L_E (41) by MC
under C0, remainder Delta - L_E against (43)."""
import numpy as np
from common import D, P, check, summary, silu, sigmoid, decay_map, l2, scan, rms

rng = np.random.default_rng(280111)
T, MG, N = 6, 2 * D + P + 2, 4_000_000


def block(z):
    k = l2(silu(z[..., :D]))
    q = l2(silu(z[..., D:2 * D]))
    v = silu(z[..., 2 * D:2 * D + P])
    beta = sigmoid(z[..., -2])
    alpha = decay_map(z[..., -1])
    y = rms(scan(q, k, v, beta, alpha))
    return (y[:, -1] * y[:, -2]).mean(-1)


def sqrtm(C):
    w, Q = np.linalg.eigh(C)
    return (Q * np.sqrt(w)) @ Q.T


for theta in (0.05, 0.1, 0.2, 0.4):
    E = theta * (np.ones((T, T)) - np.eye(T)) / 2
    C = np.eye(T) + E
    Ch = sqrtm(C)
    H = E                                   # C0 = I
    h = np.linalg.eigvalsh(H)
    nu = max(0.0, -h.min())
    K = np.sqrt(MG ** 2 / 2 * np.sum(h ** 2) ** 2 + MG * np.sum(h ** 4))
    J = 0.5 if nu == 0 else (-np.log(1 - nu) - nu) / nu ** 2
    dsum, d2, lsum, l2s, n = 0, 0, 0, 0, 0
    for _ in range(N // 100_000):
        g = rng.standard_normal((100_000, T, MG))
        f0 = block(g)
        f1 = block(np.einsum("ts,nsc->ntc", Ch, g))
        score = 0.5 * (np.einsum("ntc,ts,nsc->n", g, E, g) - MG * np.trace(E))
        dsum, d2 = dsum + (f1 - f0).sum(), d2 + ((f1 - f0) ** 2).sum()
        lsum, l2s = lsum + (f0 * score).sum(), l2s + ((f0 * score) ** 2).sum()
        n += 100_000
    dm, ds = dsum / n, np.sqrt(d2 / n - (dsum / n) ** 2) / np.sqrt(n)
    lm, ls = lsum / n, np.sqrt(l2s / n - (lsum / n) ** 2) / np.sqrt(n)
    rem, rse = dm - lm, np.hypot(ds, ls)
    check(f"(40)-(43) theta={theta}: |Delta - L_E| <= F* K J", abs(rem) - 3 * rse <= K * J,
          f"Delta {dm:.5f} +- {ds:.5f}, L_E {lm:.5f} +- {ls:.5f}, remainder {rem:.5f} +- {rse:.5f}, bound (43) {K * J:.4f} "
          f"(||H|| {np.abs(h).max():.2f}, m_g = {MG})")
summary()
