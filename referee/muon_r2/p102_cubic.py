"""P102 referee: the quintic's cubic mean-response coefficient k(u) = alpha + beta tau(u), tau = sum s_i(u)^4.
(a) T0, T1 (spectral averages of Theta = G/|G|) by Monte Carlo -> beta_{m,n}, k_rank1, k_flat, k(harness offset);
(b) independent check: k(u) from the symmetric response D(a) = E<Phi(G+au) - Phi(G-au), u>/2 = j a (1 + k a^2 + O(a^4))
    with common random numbers, fitted over a in [0.25, 1] (8x8, unit-variance G), for rank-one, rank-two, flat and the
    harness's offset direction; (c) the 10% window by the same response; (d) large shapes vs (39); (e) the m = 12 sign
    change of beta (P102 section 10) at moderate n; (f) (60)'s derivative at 1/sqrt(12)."""
import math
import sys

import numpy as np

COEF = (3.4445, -4.7750, 2.0315)


def q(t):
    for _ in range(5):
        t = COEF[0] * t + COEF[1] * t ** 3 + COEF[2] * t ** 5
    return t


def qprime(t):
    d = np.ones_like(t)
    for _ in range(5):
        d = d * (COEF[0] + 3 * COEF[1] * t ** 2 + 5 * COEF[2] * t ** 4)
        t = COEF[0] * t + COEF[1] * t ** 3 + COEF[2] * t ** 5
    return d


def phi(x):
    """Phi(X) = U q(S/|X|_F) V^T, batched (..., m, n), via the polynomial iteration (the shipped map at eps = 0)."""
    x = x / np.linalg.norm(x, axis=(-2, -1), keepdims=True)
    tr = x.shape[-2] > x.shape[-1]
    if tr:
        x = np.swapaxes(x, -1, -2)
    for _ in range(5):
        s = x @ np.swapaxes(x, -1, -2)
        x = COEF[0] * x + (COEF[1] * s + COEF[2] * s @ s) @ x
    return np.swapaxes(x, -1, -2) if tr else x


def spectral(m, n, samples, rng, chunk=20000):
    """T0 = E sum t q(t), T1 = E sum t^3 q(t), t the singular values of G/|G|; their standard errors and (T0, T1)'s
    per-sample draws reduced to the beta estimate's SE."""
    t0, t1 = [], []
    for k in range(0, samples, chunk):
        g = rng.standard_normal((min(chunk, samples - k), min(m, n), max(m, n)))
        s = np.linalg.svd(g, compute_uv=False)
        t = s / np.linalg.norm(s, axis=1, keepdims=True)
        t0.append((t * q(t)).sum(1))
        t1.append((t ** 3 * q(t)).sum(1))
    return np.concatenate(t0), np.concatenate(t1)


def coefficients(m, n, t0, t1):
    d, L = m * n, m + n + 1
    nu = L / (d + 2)
    D = (m - 1) * (n - 1) * (m + 2) * (n + 2)
    T0, T1 = t0.mean(), t1.mean()
    beta = (d + 1) * (d + 2) / D * (T1 / T0 - nu)
    # delta-method SE of beta
    g = (d + 1) * (d + 2) / D * (t1 - (T1 / T0) * t0) / T0
    se = g.std() / math.sqrt(len(t0))
    alpha = -1 / (2 * (d + 2)) - nu * beta
    return dict(T0=T0, T1=T1, beta=beta, beta_se=se, alpha=alpha, nu=nu, k_rank1=alpha + beta, k_flat=alpha + beta / min(m, n))


def tau(u):
    s = np.linalg.svd(u, compute_uv=False)
    s = s / np.linalg.norm(s)
    return float((s ** 4).sum())


def response_fit(u, samples, rng, amps=(0.25, 0.5, 0.75, 1.0), chunk=50000):
    """j and k(u) from D(a)/a = j(1 + k a^2 + c a^4), CRN over amps; SE by batch means of the per-chunk fits."""
    u = u / np.linalg.norm(u)
    fits = []
    for k in range(0, samples, chunk):
        g = rng.standard_normal((chunk, *u.shape))
        y = [((phi(g + a * u) - phi(g - a * u)) * u).sum((-2, -1)).mean() / (2 * a) for a in amps]
        c = np.polyfit(np.square(amps), y, 2)            # y = c2 a^4 + c1 a^2 + c0
        fits.append((c[2], c[1] / c[2]))
    fits = np.array(fits)
    return fits.mean(0), fits.std(0, ddof=1) / math.sqrt(len(fits))


def window(u, samples, rng, chunk=20000):
    """The first a where <E Phi(G + a u), u> / (j a) = 0.9 (j at a -> 0 from the fit), on a grid, CRN."""
    u = u / np.linalg.norm(u)
    amps = np.linspace(0.05, 6, 120)
    acc = np.zeros(len(amps))
    n = 0
    for k in range(0, samples, chunk):
        g = rng.standard_normal((chunk, *u.shape))
        acc += [((phi(g + a * u) - phi(g - a * u)) * u).sum((-2, -1)).mean() / (2 * a) for a in amps]
        n += 1
    return amps, acc / n


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    m = n = 8
    t0, t1 = spectral(m, n, 4_000_000, rng)
    c = coefficients(m, n, t0, t1)
    print("8x8 spectral (4e6 samples):", {k: round(float(v), 7) for k, v in c.items()})
    import torch
    off = torch.randn((8, 8), generator=torch.Generator().manual_seed(0), dtype=torch.float64).numpy()
    e = off / np.linalg.norm(off)
    dirs = {"rank1": np.outer(np.eye(8)[0], np.eye(8)[0]),
            "rank2 equal": np.diag([1, 1, 0, 0, 0, 0, 0, 0.0]),
            "flat (identity)": np.eye(8),
            "harness offset e": e}
    for name, u in dirs.items():
        tu = tau(u)
        pred = c["alpha"] + c["beta"] * tu
        (j, k), (sj, sk) = response_fit(u, 2_000_000 if name == "rank1" else 1_000_000, rng)
        print(f"  {name:18s} tau={tu:.5f}  affine formula k={pred:.5f} +- {c['beta_se'] * abs(tu - c['nu']):.5f}"
              f"   response fit k={k:.5f} +- {sk:.5f}  (j={j:.5f} +- {sj:.5f})")
    for name in ("rank1", "harness offset e"):
        amps, y = window(dirs[name], 400_000, rng)
        j0 = c["T0"] * math.sqrt(2) * math.exp(math.lgamma(32.5) - math.lgamma(32)) / 64
        L = y / j0
        a10 = amps[np.argmax(L < 0.9)]
        kk = c["alpha"] + c["beta"] * tau(dirs[name])
        print(f"  10% window {name}: a10 = {a10:.3f} (rho s = a/8 = {a10 / 8:.3f}); cubic-only sqrt(0.1/|k|) = "
              f"{math.sqrt(0.1 / abs(kk)):.3f}; L(a) at a=1,2,3: {np.interp([1, 2, 3], amps, L).round(4)}")
    print("larger shapes (P102 (39): d k_rank1 -> c - 1/2 = -29998.64):")
    for m, n, s in ((16, 16, 400000), (64, 64, 20000), (256, 256, 400)):
        t0, t1 = spectral(m, n, s, rng, chunk=min(s, 4000))
        cc = coefficients(m, n, t0, t1)
        print(f"  {m}x{n}: beta={cc['beta']:.6f}+-{cc['beta_se']:.6f} k_rank1={cc['k_rank1']:.6f} d*k_rank1={m * n * cc['k_rank1']:.2f}"
              f"  k_flat={cc['k_flat']:.3e}  mean k={-1 / (2 * (m * n + 2)):.3e}")
    print("m = 12 (P102 section 10: beta_{12,n} > 0 for n >= H^2):")
    for n in (12, 48, 192, 768, 3072, 12288):
        s = 200000 if n <= 192 else 20000
        t0, t1 = spectral(12, n, s, rng, chunk=min(s, 2000 if n > 1000 else 20000))
        cc = coefficients(12, n, t0, t1)
        print(f"  12x{n}: beta={cc['beta']:+.3e}+-{cc['beta_se']:.1e}  k_rank1={cc['k_rank1']:+.3e}  k_flat={cc['k_flat']:+.3e}")
    x = 1 / math.sqrt(12)
    print(f"(60): x q'(x) - q(x) at 1/sqrt 12 = {x * qprime(np.array(x)) - q(np.array(x)):.6f} (> 2.8 claimed); q(x)={q(np.array(x)):.6f}")
