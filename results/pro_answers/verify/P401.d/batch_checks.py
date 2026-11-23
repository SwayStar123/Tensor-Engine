"""numpy checks of the large-batch claims in the reference dynamics (step one, repeated one-signed batch):
astra (7), sol (4)-(5), the antipodal obstructions. Monte Carlo over the Gaussian features (common random numbers),
Gauss-Hermite over the read r ~ N(0, 1). Negative controls marked."""
from math import pi, sqrt

import numpy as np

import ref

rng = np.random.default_rng(1)
SIGMA1, S, ETA, N = 1.2, 1.0, 1.0, 400000
MU = SIGMA1 / sqrt(2 * pi)
_h, _hw = np.polynomial.hermite_e.hermegauss(60)
RN, RW = np.abs(_h[_h > 0]), 2 * _hw[_h > 0] / sqrt(2 * pi)        # |r| nodes, weights summing to 1


def features(K, n=N):
    w, v = np.linalg.eigh(K)
    return np.maximum(SIGMA1 * rng.standard_normal((n, len(K))) @ (v * np.sqrt(np.clip(w, 0, None))).T, 0)


def F_abs(X, chi, eps, probes):
    """|F_{1,p}(|r|)| at each |r| node (rows) and probe feature column (columns)."""
    z = X @ chi / (S * len(chi))
    return np.stack([ETA * (probes * (r * z / (r * z + eps))[:, None]).mean(0) for r in RN])


def V1(X, chi, eps, probes=None):
    F = F_abs(X, chi, eps, X if probes is None else probes)
    return float(RW @ (F ** 2).mean(1))


def astra7(chi, eps, with_ratio=True):
    cb, M = chi.mean(), chi.max()
    u = RN * cb * MU / (S * eps)
    return ETA ** 2 * ((cb / M) ** 2 if with_ratio else 1.0) * MU ** 2 * float(RW @ (u / (1 + u)) ** 2)


def sol5(X, chi, eps, r0=1.0):
    """sol (5) at step one with pooled probes: the worst probe's m and M_2, P(|r| >= r0) k^2 eta^2."""
    from scipy.special import erfc
    Astar = X @ chi / (S * len(chi))
    m = (X * Astar[:, None]).mean(0).min()
    M2 = (X * Astar[:, None] ** 2).mean(0).max()
    return erfc(r0 / sqrt(2)) * (m * m / (M2 + eps / r0 * m)) ** 2 * ETA ** 2


def corr(B, low=-0.9):
    G = rng.standard_normal((B, 3))
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    return G @ G.T


print("## 1. floors against V_1 (pooled probes = the batch); 'ratio' = floor / V_1 must be <= 1")
for B in (1, 2, 8, 64, 256):
    for eps in (1e-6, 0.5):
        K = corr(B)
        K[-1] = K[:, -1] = K[0]                     # a duplicated example: a singular Gram
        K[-1, -1] = 1.0
        chi = rng.uniform(0.2, 1.0, B)
        X = features(K)
        v = V1(X, chi, eps)
        print(f"B={B:3d} eps_hat={eps:g}: V_1={v:.5f}  astra(7)/V_1={astra7(chi, eps) / v:.3f}  "
              f"sol(5)/V_1={sol5(X, chi, eps) / v:.3f}")

print("B = 1 by quadrature (the Monte Carlo error above is about 0.6% of V_1; (7) is tight in the sign limit):")
for eps in (1e-6, 0.5):
    chi = 0.7
    F = ref.F_single(RN, np.array([chi]), [ETA], (0.9, 0.99), SIGMA1, S, eps)
    print(f"  eps_hat={eps:g}: V_1={float(RW @ F ** 2):.7f}  astra(7)/V_1={astra7(np.array([chi]), eps) / float(RW @ F ** 2):.6f}")

print("\n## 2. NEGATIVE CONTROL for the (chi_bar / M)^2 factor of astra (7): antipodal pair, slopes (1, 0.02), by "
      "quadrature (the two features have disjoint support, so each probe sees its own example at slope chi_b / 2)")
chi = np.array([1.0, 0.02])
for eps in (1e-6, 0.05, 0.5):
    v = float(np.mean([RW @ ref.F_single(RN, np.array([c / 2]), [ETA], (0.9, 0.99), SIGMA1, S, eps) ** 2 for c in chi]))
    print(f"eps_hat={eps:g}: V_1={v:.6f}; (7) = {astra7(chi, eps):.6f} (holds: {astra7(chi, eps) <= v}); "
          f"without the factor {astra7(chi, eps, False):.6f} (violated: {astra7(chi, eps, False) > v})")

print("\n## 3. held-out antipodal probe (astra): V_1 on that probe is 0")
X = features(np.array([[1.0, -1.0], [-1.0, 1.0]]))
print("V_1 =", V1(X[:, :1], np.array([1.0]), 0.5, probes=X[:, 1:]),
      "; control, probe at cosine 0:", round(V1(*(lambda Y: (Y[:, :1], np.array([1.0]), 0.5, Y[:, 1:]))(
          features(np.eye(2)))), 5))

print("\n## 4. sol's cluster: the probe in the batch, B - 1 others at cosine c to it, equal slopes; V_1 on the probe")
for c in (-1.0, -0.99):
    for eps in (0.5, 1e-6):
        row = []
        for B in (1, 4, 32, 256):
            K = np.full((B, B), 1.0)
            K[0, 1:] = K[1:, 0] = c
            X = features(K, 200000)
            row.append(f"B={B}: {V1(X, np.ones(B), eps, probes=X[:, :1]):.5f}")
        print(f"cosine {c} eps_hat={eps:g} | " + "  ".join(row))
print(f"eta^2 mu^2 = {ETA ** 2 * MU ** 2:.5f} (the sign-step value at B = 1)")
