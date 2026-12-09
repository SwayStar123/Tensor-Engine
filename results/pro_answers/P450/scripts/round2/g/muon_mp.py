"""Item 3: Muon NS_K on (a) a full-rank Gaussian matrix (Marchenko-Pastur), Frobenius vs spectral normalisation;
(b) the deterministic descent cosine bound for rank-r momenta. Quintic NS coefficients (a,b,c) = (3.4445,-4.7750,2.0315)."""
import numpy as np
from scipy.optimize import minimize
a, b, c = 3.4445, -4.7750, 2.0315
p = lambda x: a * x + b * x**3 + c * x**5
def pK(x, K):
    for _ in range(K): x = p(x)
    return x
def mp_sv(n, m=None):
    """singular values of an n x n iid N(0,1/n) matrix via MP quantiles (quarter-circle law on [0,2])."""
    from scipy.interpolate import interp1d
    s = np.linspace(0, 2, 200001); dens = np.sqrt(np.clip(4 - s**2, 0, None)) / np.pi
    cdf = np.cumsum(dens); cdf /= cdf[-1]
    q = (np.arange(n) + 0.5) / n
    return np.interp(q, cdf, s)
K = 5
print("(a) full-rank square Gaussian momentum, K=5")
rng = np.random.default_rng(1)
for n in [256, 1024]:
    G = rng.standard_normal((n, n)) / np.sqrt(n)
    sv = np.linalg.svd(G, compute_uv=False)
    for name, sig in [("Frobenius", sv / np.linalg.norm(sv)), ("spectral", sv / sv.max())]:
        out = pK(sig, K)
        cos = sig @ out / (np.linalg.norm(sig) * np.linalg.norm(out))
        lin = np.linalg.norm(out - a**K * sig) / np.linalg.norm(a**K * sig)
        print(f"  sample n={n:7d} {name:9s} cos<G,NS>={cos:.4f}  rel.dist to a^K*G/|G|_F = {lin:.3g}")
for n in [10**3, 10**4, 10**5, 10**6, 10**7, 10**8]:
    sv = mp_sv(n)
    for name, sig in [("Frobenius", sv / np.linalg.norm(sv)), ("spectral", sv / sv.max())]:
        out = pK(sig, K)
        cos = sig @ out / (np.linalg.norm(sig) * np.linalg.norm(out))
        lin = np.linalg.norm(out - a**K * sig) / np.linalg.norm(a**K * sig)
        print(f"  MP     n={n:9d} {name:9s} cos={cos:.4f}  rel.dist to linear = {lin:.3g}")
print("  a^K =", a**K)
print("(b) rank-r descent cosine  inf over unit sigma in R^r_+ of sum s p_K(s) / |p_K(s)|, K = 5")
for r in [1, 2, 3, 4, 8, 16]:
    best = 1.0
    for trial in range(200):
        x0 = rng.random(r)
        f = lambda z: (lambda s: (s @ pK(s, K)) / np.linalg.norm(pK(s, K)))(np.abs(z) / np.linalg.norm(z))
        res = minimize(f, x0, method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-12, 'maxiter': 20000})
        best = min(best, res.fun)
    print(f"  r={r:3d}: min cos = {best:.4f}")
xs = np.linspace(1e-6, 1, 200001)
for K_ in [1, 2, 3, 5]:
    rK = pK(xs, K_) / xs
    print(f"  K={K_}: min_(0,1] p_K(x)/x = {rK.min():.4f}, max = {rK.max():.4f}, ratio = {rK.min()/rK.max():.4g}")
