"""CE1 with relu (atom case): rows with h1 < 0 < h2 read sign(chi2): f2^(1) -> L(sign zeta), L(+1) = -L(-1).
Prediction (eta = 1): |L| = (E[min(Z,a); Z>0] + a/2) / (2 sqrt(2 pi)), a = sqrt(2/pi)  (= 0.1352)."""
import numpy as np
from scipy import stats
import ce1_log as ce

rng = np.random.default_rng(11)
relu = lambda x: np.maximum(x, 0.0)
for n, reps in [(10000, 200), (100000, 100)]:
    vals, sg = [], []
    for _ in range(reps):
        s1, s2 = rng.standard_normal(n), rng.standard_normal(n)
        S = np.stack([s1, s2], 1)
        h = rng.standard_normal((n, 2)) @ np.linalg.cholesky(S.T @ S / n).T
        R = rng.standard_normal(n)
        chi1, chi2 = np.mean(R * relu(h[:, 0])) - 1.0, np.mean(R * relu(h[:, 1]))
        A, B = chi1 * (h[:, 0] > 0), chi2 * (h[:, 1] > 0)
        y = -np.sign(R) * ce.column_average(s1, s2)(np.arctan2(B, A))
        y[(A == 0) & (B == 0)] = 0.0  # sign(G_ij) = 0 exactly
        vals.append(np.mean(R * relu(h[:, 1] + y)))
        sg.append(np.sign(chi2))
    vals, sg = np.array(vals), np.array(sg)
    print(f"n={n}: mean f2^(1) on chi2>0: {vals[sg > 0].mean():.4f}, on chi2<0: {vals[sg < 0].mean():.4f}, "
          f"P(chi2>0)={np.mean(sg > 0):.3f}, sd within={vals[sg > 0].std():.4f}")
a = np.sqrt(2 / np.pi)
m = (stats.norm.pdf(0) - stats.norm.pdf(a)) + a * stats.norm.sf(a)
print(f"predicted |L| = {(m + a / 2) / (2 * np.sqrt(2 * np.pi)):.4f}")
