"""CE1 (T4b): hidden W, step 1 of sign / Adam / Lion (all = sign at step 1), B = 2, chi2 -> 0.

Exact law of the executed n x n network: given the inputs s1, s2 the rows of W are iid, so
(h1_i, h2_i) ~ N(0, S^T S / n) iid; R iid N(0,1) frozen readout. (dW s2)_i = -(eta/n) sum_j sign(G_ij) s2_j with
sign(G_ij) = sign(R_i) sign(A_i s1_j + B_i s2_j), A = chi1 psi'(h1), B = chi2 psi'(h2); the column average is a step
function of the angle atan2(B, A), evaluated exactly in O(n log n).
Prints the regression slope of sqrt(n) f2^(1) on zeta = sqrt(n) f2^(0), against the population prediction.
Usage: python3 ce1_log.py [act]  (act = silu | cos  ; cos: psi(x) = x - sin x, psi' double zeros)
"""
import sys
import numpy as np

ETA = 1.0
ACT = sys.argv[1] if len(sys.argv) > 1 else "silu"


def sig(x):
    return 0.5 * (1 + np.tanh(x / 2))


if ACT == "silu":
    psi = lambda x: x * sig(x)
    dpsi = lambda x: sig(x) * (1 + x * (1 - sig(x)))
else:
    psi = lambda x: x - np.sin(x)
    dpsi = lambda x: 1 - np.cos(x)


def column_average(s1, s2):
    """Return Phi(theta) = mean_j sign(cos t s1_j + sin t s2_j) s2_j as a vectorised function."""
    n = s1.size
    a = np.mod(np.arctan2(s2, s1) - np.pi / 2, 2 * np.pi)  # arc_j = [a_j, a_j + pi)
    order = np.argsort(a)
    a_sorted = a[order]
    cum = np.concatenate([[0.0], np.cumsum(s2[order])])
    ends = a_sorted + np.pi  # sorted as well
    tot = s2.sum()

    def inside(x):  # sum of s2_j over arcs containing x (x in [0, 4pi))
        started = cum[np.searchsorted(a_sorted, x, side="right")]
        ended = cum[np.searchsorted(ends, x, side="right")]
        return started - ended

    def phi(theta):
        t = np.mod(theta, 2 * np.pi)
        return (2 * (inside(t) + inside(t + 2 * np.pi)) - tot) / n

    return phi


def run(n, reps, rng):
    zeta, out = np.empty(reps), np.empty(reps)
    for r in range(reps):
        s1, s2 = rng.standard_normal(n), rng.standard_normal(n)
        S = np.stack([s1, s2], 1)
        L = np.linalg.cholesky(S.T @ S / n)
        h = rng.standard_normal((n, 2)) @ L.T
        R = rng.standard_normal(n)
        f1, f2 = np.mean(R * psi(h[:, 0])), np.mean(R * psi(h[:, 1]))
        chi1, chi2 = f1 - 1.0, f2 - 0.0
        A, B = chi1 * dpsi(h[:, 0]), chi2 * dpsi(h[:, 1])
        y = -ETA * np.sign(R) * column_average(s1, s2)(np.arctan2(B, A))
        zeta[r] = np.sqrt(n) * f2
        out[r] = np.sqrt(n) * np.mean(R * psi(h[:, 1] + y))
    return zeta, out


def predicted_slope(n, rng, m=4_000_000):
    """Population prediction: sqrt(n) f2^(1) = zeta + sqrt(n) T(zeta) + O(1); slope of E[zeta * .]/E[zeta^2]."""
    h1, h2 = rng.standard_normal(m), rng.standard_normal(m)
    d1, d2 = dpsi(h1), dpsi(h2)
    sig2 = np.mean(psi(rng.standard_normal(m)) ** 2)
    zs = np.sqrt(sig2) * np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    w = np.exp(-zs ** 2 / (2 * sig2))
    T = []
    for z in zs:
        c2 = z / np.sqrt(n)  # chi1 = -1
        T.append(-ETA * (2 / np.pi) * np.sqrt(n) * np.mean(d2 ** 2 * c2 / np.sqrt(d1 ** 2 + c2 ** 2 * d2 ** 2)))
    T = np.array(T)
    return 1 + np.sum(w * zs * T) / np.sum(w * zs ** 2)


if __name__ == "__main__":
    rng = np.random.default_rng(20261210)
    for n, reps in [(1000, 400), (10000, 400), (100000, 200), (1000000, 60)]:
        z, o = run(n, reps, rng)
        slope = np.cov(z, o)[0, 1] / np.var(z, ddof=1)
        resid = o - slope * z
        se = np.std(resid, ddof=2) / (np.std(z) * np.sqrt(reps))
        print(f"{ACT} n={n:>8d} reps={reps}: slope={slope:8.3f} (se {se:.3f})  "
              f"pred={predicted_slope(n, rng):8.3f}  sd(sqrt n f2^1)={np.std(o):.3f}  mean={np.mean(o):.3f}")
