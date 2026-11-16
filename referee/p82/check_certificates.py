"""Targets 1-3 certificates at their tightest points.
(a) (2.2) one-sided Kronecker lower bound against Monte Carlo at extreme ratios (must hold; reports tightness).
(b) Theorem 7 at its boundary |Sigma/v - I|_F = 1/4 (2x2), including the counterexample's orientation: J must be PD.
(c) Theorem 8 (spectral residual certificate): its best margin over a0 at isotropic laws, with the fraction of draws
    where T_G restricted to u-perp is PSD (if T|u-perp is never PSD the certificate is <= 0 for every a0).
(d) Theorem 12 (eps >= 310 rms): the eps at which the counterexample law's j_+ actually turns positive.
(e) sizes of the proved neighbourhoods (5.15), (5.7) at engine scale."""
import numpy as np
from ns import C0, Q0, q, dq, phi, stein_j

rng = np.random.default_rng(5)

print("(a) one-sided Kronecker G = A^1/2 Z, bound (2.2) j_i >= c0 / (sqrt(S + 2 v_i) + eps)")
for m, n, ratio, eps0 in ((2, 2, 1e-6, 0.0), (3, 4, 1e-4, 0.0), (4, 3, 1e-6, 1e-3), (2, 8, 1e-8, 0.0)):
    v = np.geomspace(1, ratio, m)
    S = n * v.sum()
    eps = eps0 * np.sqrt(S)
    N = 200_000
    g = rng.standard_normal((N, m, n)) * np.sqrt(v)[:, None]
    f = phi(g, eps)
    rows = (f * g).sum(2)                     # n v_i j_i per draw
    j = rows.mean(0) / (n * v)
    se = rows.std(0) / np.sqrt(N) / (n * v)
    bound = C0 / (np.sqrt(S + 2 * v) + eps)
    print(f"  {m}x{n} ratio {ratio:g} eps0 {eps0:g}: j/bound = {np.round(j / bound, 3)} (SE/bound {np.round(se / bound, 3)})")
    assert (j + 5 * se >= bound).all()

print("(b) Theorem 7 boundary, 2x2, eps = 0")
s2 = np.sqrt(2)
Hs = [np.eye(2) / s2, np.diag([1, -1]) / s2, np.array([[0, 1], [1, 0]]) / s2, np.array([[0, 1], [-1, 0]]) / s2]
Bm = np.stack([h.ravel() for h in Hs])
dirs = {"counterexample orientation": Bm.T @ np.diag([-1, 1, 1, -1]) @ Bm / 2,
        "vec(I) rank-one": np.outer(Bm[0], Bm[0])}
for k in range(4):
    X = rng.standard_normal((4, 4))
    dirs[f"random {k}"] = X + X.T
for name, E in dirs.items():
    E = E / np.linalg.norm(E) / 4
    Sig = np.eye(4) + E
    J, se = stein_j(np.linalg.cholesky(Sig), (2, 2), 400_000, rng=rng)
    lo = np.linalg.eigvalsh(J)[0] * 2
    print(f"  {name}: least eig*rms = {lo:+.3f} (entry SE ~{se.max() * 2:.3f})")
    assert lo > 0

print("(c) Theorem 8 margins, isotropic Sigma = I")


def residual(g, eps, a0s):
    m, n = g.shape[-2:]
    if m > n:
        g = np.swapaxes(g, -1, -2)
        m, n = n, m
    s = np.linalg.svd(g, compute_uv=False)
    R = np.linalg.norm(s, axis=1)
    L = R + eps
    alpha, u, t = R / L, s / R[:, None], s / L[:, None]
    d = dq(t)
    qt = q(t)
    lows, psd_perp = [], []
    for a0 in a0s:
        Dm = d - a0
        Pi = np.eye(m) - alpha[:, None, None] * u[:, :, None] * u[:, None, :]
        X = Dm[:, :, None] * Pi
        lo = np.linalg.eigvalsh((X + np.swapaxes(X, 1, 2)) / 2)[:, 0]
        i, j = np.triu_indices(m, 1)
        if len(i):
            dm = (qt[:, i] - qt[:, j]) / (t[:, i] - t[:, j])
            dp = (qt[:, i] + qt[:, j]) / (t[:, i] + t[:, j])
            lo = np.minimum(lo, np.minimum(dm.min(1), dp.min(1)) - a0)
        if n > m:
            lo = np.minimum(lo, (qt / t).min(1) - a0)
        lows.append(np.maximum(0, -lo) / L)
    # T restricted to u-perp PSD? (a0 = 0): compress D to t-perp and check the scalar coefficients
    perp = []
    for k in range(len(g)):
        Q, _ = np.linalg.qr(np.column_stack([u[k], np.eye(m)[:, :m - 1]]))
        c = Q[:, 1:].T @ np.diag(d[k]) @ Q[:, 1:]
        ok = np.linalg.eigvalsh(c)[0] >= 0 if m > 1 else True
        i, j = np.triu_indices(m, 1)
        if len(i):
            ok &= ((qt[k, i] - qt[k, j]) / (t[k, i] - t[k, j])).min() >= 0
        perp.append(ok)
    return np.array(lows), np.mean(perp)


a0s = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 64, 256, 1024])
for shape in ((2, 2), (4, 4), (8, 8), (4, 16)):
    for eps0 in (0.0, 1e-3, 1.0, 30.0, 310.0):
        d = shape[0] * shape[1]
        S, lam = d, 1.0
        eps = eps0 * np.sqrt(S)
        g = rng.standard_normal((20000, *shape))
        pen, frac = residual(g, eps, a0s)
        margin = a0s / (np.sqrt(S + 2 * lam) + eps) - pen.mean(1)
        k = margin.argmax()
        print(f"  {shape} eps0={eps0:g}: best margin*rms {margin[k] * np.sqrt(S):+.4f} at a0={a0s[k]:g}; "
              f"T|u-perp PSD in {frac:.3f} of draws")

print("(d) counterexample law Sigma_delta (delta = 1e-3): eps0 where j_+ turns positive vs Theorem 12's 310")
delta = 1e-3
scale = np.array([np.sqrt(delta), 1, 1, np.sqrt(delta)])
Sh = Bm.T * scale
N = 400_000
w = rng.standard_normal((N, 4))
g = (w @ Sh.T).reshape(N, 2, 2)
S = np.trace(Sh @ Sh.T)
for eps0 in (0.0, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0):
    h = 1e-6 * np.linalg.norm(g, axis=(1, 2))[:, None, None]
    fd = ((phi(g + h * Hs[0], eps0 * np.sqrt(S)) - phi(g - h * Hs[0], eps0 * np.sqrt(S))) * Hs[0]).sum((1, 2)) / (2 * h[:, 0, 0])
    print(f"  eps0={eps0:g}: j_+*rms = {fd.mean() * np.sqrt(S):+.4f} +- {fd.std() / np.sqrt(N) * np.sqrt(S):.4f}")

print("(e) neighbourhood sizes")
for d in (4, 1e4, 1e6):
    print(f"  (5.15) d={d:g}: kappa <= {(4 * np.sqrt(d) + 1) / (4 * np.sqrt(d) - 1):.6f}")
for m, amin in ((2, 1e-3), (1000, 1e-3), (1000, 1e-6)):
    a = np.geomspace(1, amin, m)
    n = 1000
    S = n * a.sum()
    b = C0 / np.sqrt(S + 2)
    x = amin * b ** 2 * n / Q0 ** 2
    print(f"  (5.7) one-sided anchor m={m}, n={n}, a_min={amin:g}: delta_F < {np.sqrt(1 - (1 + x) ** (-2 / 3)):.3g}")
