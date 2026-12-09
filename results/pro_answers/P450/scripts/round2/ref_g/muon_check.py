"""Referee check of G item 3: descent cosine c_{K,r} = min over unit sigma in R^r_+ of sum s p_K(s)/|p_K(s)|,
the uniform ratio bound, and the MP (Frobenius-normalised) cosine. Independent search: exhaustive grid over two-level
spectra (k values u, r-k values v) plus random multi-level restarts with L-BFGS-B on sphere coordinates."""
import numpy as np
from scipy.optimize import minimize
a, b, c = 3.4445, -4.7750, 2.0315
def pK(x, K):
    for _ in range(K):
        x = a * x + b * x**3 + c * x**5
    return x
def cosf(s, K):
    s = np.abs(s); s = s / np.linalg.norm(s); p = pK(s, K)
    return (s @ p) / np.linalg.norm(p)
K = 5
xs = np.linspace(1e-7, 1, 2_000_001)
for Kq in [1, 5]:
    q = pK(xs, Kq) / xs
    print(f"K={Kq}: min p_K(x)/x on (0,1] = {q.min():.6g}, max = {q.max():.6g}, ratio = {q.min()/q.max():.6g}")
th = np.linspace(0, np.pi / 2, 2_000_001)
S = np.stack([np.cos(th), np.sin(th)]); P = pK(S, K)
cos2 = (S * P).sum(0) / np.linalg.norm(P, axis=0)
print(f"r=2 grid: min cos = {cos2.min():.5f} at theta = {th[cos2.argmin()]:.5f}")
rng = np.random.default_rng(5)
for r in [3, 4, 8, 16]:
    best = 1.0
    # two-level spectra: k copies of u, r-k copies of v, u^2 k + v^2 (r-k) = 1
    for k in range(1, r):
        for t in np.linspace(1e-4, np.pi / 2 - 1e-4, 200001)[::4]:
            u = np.cos(t) / np.sqrt(k); v = np.sin(t) / np.sqrt(r - k)
            s = np.array([u] * k + [v] * (r - k))
            best = min(best, cosf(s, K))
    two = best
    for trial in range(300):
        res = minimize(lambda z: cosf(z, K), rng.random(r) + 1e-3, method='L-BFGS-B',
                       bounds=[(1e-9, None)] * r)
        best = min(best, res.fun)
    print(f"r={r}: two-level grid min = {two:.5f}, after 300 L-BFGS restarts = {best:.5f}")
# MP Frobenius-normalised cosine (quarter-circle quantiles, own construction via inverse CDF in closed form)
from scipy.optimize import brentq
def qc_cdf(s):  # quarter circle density sqrt(4 - s^2)/pi on [0,2]
    return (s * np.sqrt(4 - s**2) / 2 + 2 * np.arcsin(s / 2)) / np.pi
grid = np.linspace(0, 2, 400001); cdf = qc_cdf(grid)
for n in [10**3, 10**4, 10**5, 10**6]:
    sv = np.interp((np.arange(n) + 0.5) / n, cdf, grid)
    for nm, s in [("Frob", sv / np.linalg.norm(sv)), ("spec", sv / sv.max())]:
        p = pK(s, K)
        print(f"MP n={n:8d} {nm}: cos = {(s@p)/(np.linalg.norm(s)*np.linalg.norm(p)):.4f}, rel dist to linear = "
              f"{np.linalg.norm(p - a**K*s)/np.linalg.norm(a**K*s):.4g}")
print("a^K =", a**K, " a^(2K) =", a**(2 * K))
