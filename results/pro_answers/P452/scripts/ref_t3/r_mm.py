"""Referee check of T3 Prop 4.3 (MM k=3 under FB, sign descent): xi1=e1, xi2=xi*=e2, d=2, relu features, W lr t/n,
v lr t*b.  (1) exact n->inf limit at fixed t (own derivation, bivariate normal CDFs):
  m2(t) = t K2* [ 1/2 P(H1>0, H2>-t c12) + (1/2 - 2 Phi(-t b)) P(H1>0, H2>t c12) ],
  c12 = E[1[X1>0]X2] = phi0/2, K2* = E[1[X2>0]X2] = phi0.
(2) exact finite-n sampler (O(n) per draw; H exactly Gaussian given U), antithetic v -> -v, n = 2500 and 1e5.
"""
import numpy as np
from scipy import stats

phi0 = 1 / np.sqrt(2 * np.pi)
cov = np.array([[0.5, 1 / (2 * np.pi)], [1 / (2 * np.pi), 0.5]])
mvn = stats.multivariate_normal(mean=[0, 0], cov=cov)


def P_pos(a):  # P(H1>0, H2>a)
    return 1 - stats.norm.cdf(0, scale=np.sqrt(.5)) - stats.norm.cdf(a, scale=np.sqrt(.5)) + mvn.cdf([0, a])


def limit(t, b):
    c12 = phi0 / 2
    return t * phi0 * (0.5 * P_pos(-t * c12) + (0.5 - 2 * stats.norm.cdf(-t * b)) * P_pos(t * c12))


def pred(b):
    pH2 = 1 / np.sqrt(np.pi)
    p11 = 0.25 + np.arcsin(1 / np.pi) / (2 * np.pi)
    return phi0 * (phi0 / 2 * pH2 * 0.5 + 2 * b * phi0 * p11)


def draw(n, t, b, rng, flip):
    U = rng.standard_normal((n, 2))
    x1, x2 = np.maximum(U[:, 0], 0), np.maximum(U[:, 1], 0)
    Xm = np.stack([x1, x2], 1)
    H = rng.standard_normal((n, 2)) @ np.linalg.cholesky(Xm.T @ Xm / n).T
    v0 = rng.standard_normal(n)
    out = []
    for sgn in ([1, -1] if flip else [1]):
        v = sgn * v0
        H1, H2 = H[:, 0], H[:, 1]
        s1 = np.sign(v @ np.maximum(H1, 0) / n - 1)
        p1 = (x1 > 0)
        h1 = H2 - s1 * t * np.sign(v) * (H1 > 0) * np.sum(p1 * x2) / n
        v1 = v - t * b * s1 * (H1 > 0)
        s2 = np.sign(v1 @ np.maximum(h1, 0) / n - 1)
        K1 = np.sum(p1 * x2) / n
        K2 = np.sum((x2 > 0) * x2) / n
        m = np.mean(-s1 * t * np.sign(v) * (H1 > 0) * K1 - s2 * t * np.sign(v1) * (h1 > 0) * K2)
        out.append(m)
    return np.mean(out)


rng = np.random.default_rng(99)
for b in [1.0, 0.0]:
    for t in [0.1, 0.2]:
        lim = limit(t, b)
        res = {}
        for n, reps in [(2500, 3000), (100000, 200)]:
            vals = np.array([draw(n, t, b, rng, True) for _ in range(reps)])
            res[n] = (vals.mean() / t ** 2, vals.std(ddof=1) / np.sqrt(reps) / t ** 2, vals.std(ddof=1) / t ** 2)
        print(f"b={b} t={t}: exact limit m2/t^2 = {lim / t**2:.5f}, leading-order pred {pred(b):.5f}; "
              + "; ".join(f"n={n}: {m:.5f} +- {s:.5f} (pair sd {sd:.4f})" for n, (m, s, sd) in res.items()))
