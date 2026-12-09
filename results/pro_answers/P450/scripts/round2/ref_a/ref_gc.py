"""Referee check of Lemma GC (orthonormal conditioning) on an adaptive two-sided program.

x1 = u (initial), a1 = W x1, y1 = relu(a1 - 1) + u' (left query, depends on W), b1 = W^T y1,
x2 = sign(b1) * |u|^(1/2) (right query, depends on W through b1).
q1 = x1/|x1|, residual r2 = x2 - q1 q1^T x2, q2 = r2/|r2|; p1 = y1/|y1| (P list before x2's query).
Claim: zeta = (I - p1 p1^T) W q2 is, given F_{t-1}, N(0, (1/n)(I - p1 p1^T)).
Tests: n * zeta_alpha^2 / (1 - p1_alpha^2) has mean 1 and 4th moment 3; zeta_alpha uncorrelated with F-measurable
coordinates (a1_alpha, b1_alpha, x2_alpha, y1_alpha); zeta orthogonal to p1.
"""
import numpy as np

n, trials = 64, 40000
rng = np.random.default_rng(11)
stats = []
for _ in range(trials):
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    u, u2 = rng.standard_normal((2, n))
    a1 = W @ u
    y1 = np.maximum(a1 - 1, 0) + u2
    b1 = W.T @ y1
    x2 = np.sign(b1) * np.sqrt(np.abs(u))
    q1 = u / np.linalg.norm(u)
    r2 = x2 - q1 * (q1 @ x2)
    q2 = r2 / np.linalg.norm(r2)
    p1 = y1 / np.linalg.norm(y1)
    wq = W @ q2
    zeta = wq - p1 * (p1 @ wq)
    a = 0
    stats.append((np.sqrt(n) * zeta[a] / np.sqrt(1 - p1[a] ** 2), a1[a], b1[a], x2[a], y1[a], abs(p1 @ zeta)))
s = np.array(stats)
w = s[:, 0]
print(f"trials={trials} n={n}: E w^2={np.mean(w**2):.4f} (1)  E w^4={np.mean(w**4):.3f} (3)  E w={np.mean(w):+.4f} (0)")
for k, name in enumerate(("a1", "b1", "x2", "y1"), start=1):
    print(f"  corr(w, {name}_0) = {np.corrcoef(w, s[:, k])[0, 1]:+.4f};  corr(w^2, {name}_0^2) = {np.corrcoef(w**2, s[:, k]**2)[0, 1]:+.4f}")
print(f"  max |<p1, zeta>| = {s[:, 5].max():.1e}; 2-sigma band for corr ~ {2/np.sqrt(trials):.4f}")
