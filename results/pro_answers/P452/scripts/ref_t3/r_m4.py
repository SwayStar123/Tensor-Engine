"""Referee check of T3 Prop 4.2 (M4 fails under FB): Lion, relu, frozen readout v, labels 1, xi1=e1, xi2=xi*=e2, d=2.

(1) Closed-form n->inf limit at fixed t (exact while chi1, chi2 < 0):
    m2(t) = (t/2) P(H1>0, |H2| < t a2) E[1[X1<=0<X2] X*], a2 = E[1[X1>0]X2] = phi0/2, E[1[X1<=0<X2]X2] = phi0/2,
    (H1,H2) ~ N(0, [[1/2, 1/(2pi)],[1/(2pi), 1/2]]).  Bivariate normal CDF (scipy), no Monte Carlo.
(2) Exact finite-n sampler (own derivation, O(n) per draw): given U, (H1_i, H2_i) are iid N(0, X^T X / n) exactly;
    Lion step 2 sign pattern 1[(A1 & x1_j>0) | (A2 & x2_j>0)] (both terms >= 0 when chi1,chi2 < 0); m2 from column sums.
    Many draws -> E[m2] at n = 1250, 2500, 5000, 20000, 1e5.
(3) The author's full n x n simulation (imported from scripts/t3/m4fb.py) at n=2500 with more antithetic pairs.
"""
import sys
import numpy as np
from scipy import stats

phi0 = 1 / np.sqrt(2 * np.pi)
cov = np.array([[0.5, 1 / (2 * np.pi)], [1 / (2 * np.pi), 0.5]])
mvn = stats.multivariate_normal(mean=[0, 0], cov=cov)


def limit(t):
    a2 = phi0 / 2
    h = t * a2
    # P(H1>0, -h<H2<h) = P(H2<h) - P(H2<-h) - [P(H1<0,H2<h) - P(H1<0,H2<-h)]
    pH2 = stats.norm.cdf(h, scale=np.sqrt(0.5)) - stats.norm.cdf(-h, scale=np.sqrt(0.5))
    p = pH2 - (mvn.cdf([0, h]) - mvn.cdf([0, -h]))
    return 0.5 * t * p * (phi0 / 2)


def exact_draw(n, t, rng):
    U = rng.standard_normal((n, 2))
    x1, x2 = np.maximum(U[:, 0], 0), np.maximum(U[:, 1], 0)
    xs = x2
    Xm = np.stack([x1, x2], 1)
    L = np.linalg.cholesky(Xm.T @ Xm / n)
    H = rng.standard_normal((n, 2)) @ L.T
    v = rng.standard_normal(n)
    sv = np.sign(v)
    H1, H2 = H[:, 0], H[:, 1]
    A1 = H1 > 0
    p1 = x1 > 0
    p2 = x2 > 0
    a2n = np.sum(p1 * x2) / n
    h1 = H2 + t * sv * A1 * a2n                      # exact h_1(xi2) = W1 x2
    A2 = h1 > 0
    chi1 = v @ np.maximum(H1, 0) / n - 1
    chi2 = v @ np.maximum(h1, 0) / n - 1             # f at theta_1 on xi2 (W1 x2 = h1)
    K1 = np.sum(p1 * xs) / n
    K12 = np.sum((p1 | p2) * xs) / n
    K2 = np.sum(p2 * xs) / n
    kap = np.where(A1 & A2, K12, np.where(A1, K1, np.where(A2, K2, 0.0)))
    m = t * np.mean(sv * (A1 * K1 + kap))
    # antithetic partner v -> -v (same U, W0)
    h1m = H2 - t * sv * A1 * a2n
    A2m = h1m > 0
    kapm = np.where(A1 & A2m, K12, np.where(A1, K1, np.where(A2m, K2, 0.0)))
    mm = t * np.mean(-sv * (A1 * K1 + kapm))
    ok = chi1 < 0 and chi2 < 0
    return 0.5 * (m + mm), ok


if __name__ == "__main__":
    for t in [0.25, 0.5]:
        print(f"t={t}: closed-form limit m2 = {limit(t):.6f}; t^2 * 0.011225 = {t * t * phi0 / 2 / np.sqrt(np.pi) * 0.5 * phi0 / 2:.6f}")
    rng = np.random.default_rng(123)
    for n, reps in [(1250, 4000), (2500, 4000), (5000, 3000), (20000, 1000), (100000, 300)]:
        vals, oks = zip(*[exact_draw(n, 0.5, rng) for _ in range(reps)])
        vals = np.array(vals)
        print(f"exact sampler n={n}: E[m2] = {vals.mean():.6f} +- {vals.std(ddof=1) / np.sqrt(reps):.6f} "
              f"(per-pair sd {vals.std(ddof=1):.5f}); chi<0 in {np.mean(oks):.3f}")
    if len(sys.argv) > 1:
        sys.path.insert(0, "../t3")
        from m4fb import lion_run
        e1, e2 = np.eye(2)
        vals = []
        for s in range(int(sys.argv[1])):
            mp = lion_run(2500, [e1, e2], e2, 0.5, 0.9, 0.99, 7000 + s)[0]
            mm = lion_run(2500, [e1, e2], e2, 0.5, 0.9, 0.99, 7000 + s, flip=True)[0]
            vals.append(0.5 * (mp + mm))
        vals = np.array(vals)
        print(f"author's full n x n, n=2500, t=0.5, {len(vals)} fresh antithetic pairs: {vals.mean():.6f} +- "
              f"{vals.std(ddof=1) / np.sqrt(len(vals)):.6f} (per-pair sd {vals.std(ddof=1):.5f})")
