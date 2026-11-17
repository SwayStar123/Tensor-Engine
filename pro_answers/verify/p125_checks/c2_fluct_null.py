"""Claims 3 and 4 (plus (8.2), (8.10), (9.3), (9.8), (9.9)).
3: polar's fluctuation projected on a full-rank mean starts at s^4 (<M, DPhi_P(M)[E]> = 0); NS5's does not (control).
4: the null block of a rank-deficient mean: polar keeps E||Phi_null||^2 -> N - r; NS5's falls like s^2 / theta^2
   (9.9), but only once q'(0) s ||G22||_op / ||M||_F << 1 -- located here."""
import math

import numpy as np

from common import EPS, ns5, polar, q, report

fails = 0
rng = np.random.default_rng(3)


def qprime(u, h=1e-20):
    """Complex-step derivative: exact to rounding for the polynomial q."""
    return q(np.asarray(u, dtype=complex) + 1j * h).imag / h


def mean_matrix(theta, n, m):
    x = np.zeros((n, m))
    x[np.arange(len(theta)), np.arange(len(theta))] = theta
    return x


# (8.2) exactly: <M, DPhi_P(M)[E]> = 0 by central differences; NS5's (9.3) nonzero for a k^-1 spectrum
for n, m in ((32, 32), (32, 96)):
    theta = 1 / np.arange(1, n + 1)
    M = mean_matrix(theta, n, m)
    R = np.linalg.norm(theta)
    t = theta / R
    K = float(t ** 2 @ qprime(t))
    worst_p, worst_q, worst_93, shrink = 0.0, 0.0, 0.0, 0.0
    for _ in range(20):
        E = rng.standard_normal((n, m))
        h = 1e-5
        dp = (np.sum(M * polar(M + h * E)) - np.sum(M * polar(M - h * E))) / (2 * h)
        dp4 = (np.sum(M * polar(M + 1e-4 * E)) - np.sum(M * polar(M - 1e-4 * E))) / 2e-4
        shrink = max(shrink, abs(dp) / abs(dp4))     # central-difference truncation: ~h^2, i.e. 1e-2 per decade
        dq = (np.sum(M * ns5(M + h * E, 0)) - np.sum(M * ns5(M - h * E, 0))) / (2 * h)
        pred = float(np.sum(t * (qprime(t) - K) * np.diag(E)[:n]))
        worst_p = max(worst_p, abs(dp))
        worst_q = max(worst_q, abs(dq))
        worst_93 = max(worst_93, abs(dq - pred) / max(abs(pred), 1e-12))
    fails += report(f"(8.2) <M,DPhi_P[E]> = 0 ({n}x{m}, k^-1)", worst_p < 1e-3 and shrink < 0.03,
                    f"max {worst_p:.2e} at h=1e-5, |FD(1e-5)|/|FD(1e-4)| <= {shrink:.3g} (truncation ~h^2: derivative is 0)")
    fails += report(f"control: NS5 <M,DPhi_Q[E]> != 0 ({n}x{m})", worst_q > 1e-2, f"max {worst_q:.3g}")
    fails += report(f"(9.3) NS5 projected derivative ({n}x{m})", worst_93 < 1e-3, f"max rel err {worst_93:.2e}")

# Var <M, Phi(M + sZ)> vs s: polar slope 4 with constant (8.10); NS5 slope 2 with constant (9.3)
for n, m in ((32, 32), (32, 96)):
    theta = 1 / np.arange(1, n + 1)
    M = mean_matrix(theta, n, m)
    R = np.linalg.norm(theta)
    t = theta / R
    K = float(t ** 2 @ qprime(t))
    i, j = np.triu_indices(n, 1)
    v2_coef = 2 * np.sum(1 / (theta[i] + theta[j]) ** 2) + (m - n) / 2 * np.sum(theta ** -2.0)
    q_coef = float(np.sum(t ** 2 * (qprime(t) - K) ** 2))
    S = np.array([1e-4, 2e-4, 4e-4]) * theta.min()
    reps = 4000
    vp, vq = [], []
    for s in S:
        Z = rng.standard_normal((reps, n, m))
        sp = np.array([np.sum(M * polar(M + s * z)) for z in Z])
        sq = np.array([np.sum(M * ns5(M + s * z, 0)) for z in Z])
        vp.append(sp.var(ddof=1))
        vq.append(sq.var(ddof=1))
        print(f"  {n}x{m} s={s:.3e}: Var_P {vp[-1]:.4e} pred(8.10) {s ** 4 * v2_coef:.4e} | Var_Q {vq[-1]:.4e} "
              f"pred(9.3) {s ** 2 * q_coef:.4e}")
    slope_p = np.polyfit(np.log(S), np.log(vp), 1)[0]
    slope_q = np.polyfit(np.log(S), np.log(vq), 1)[0]
    ratio_p = np.array(vp) / (S ** 4 * v2_coef)
    ratio_q = np.array(vq) / (S ** 2 * q_coef)
    # sampling sd of a variance ratio with 4000 draws: ~ sqrt(2/4000) (Gaussian) to ~sqrt(8/4000) (chi-square mix)
    fails += report(f"polar projected Var ~ s^4 ({n}x{m})", abs(slope_p - 4) < 0.15, f"slope {slope_p:.3f}")
    fails += report(f"(8.10) constant ({n}x{m})", np.abs(ratio_p - 1).max() < 0.15, f"ratios {np.round(ratio_p, 3)}")
    fails += report(f"control: NS5 projected Var ~ s^2 ({n}x{m})", abs(slope_q - 2) < 0.15, f"slope {slope_q:.3f}")
    fails += report(f"(9.3) variance constant ({n}x{m})", np.abs(ratio_q - 1).max() < 0.15, f"ratios {np.round(ratio_q, 3)}")

# lag law of (8.10): Cov(S_t, S_{t+k}) = r^2 v2 for correlated Z
n = m = 32
theta = 1 / np.arange(1, n + 1)
M = mean_matrix(theta, n, m)
s = 2e-4 * theta.min()
i, j = np.triu_indices(n, 1)
v2 = s ** 4 * 2 * np.sum(1 / (theta[i] + theta[j]) ** 2)
for r in (0.8, 0.5):
    Z1 = rng.standard_normal((6000, n, m))
    Z2 = r * Z1 + math.sqrt(1 - r * r) * rng.standard_normal((6000, n, m))
    a = np.array([np.sum(M * polar(M + s * z)) for z in Z1])
    b = np.array([np.sum(M * polar(M + s * z)) for z in Z2])
    cov = np.cov(a, b)[0, 1]
    fails += report(f"lag covariance r^2 v2 at r={r}", abs(cov / (r * r * v2) - 1) < 0.15,
                    f"cov/v2 {cov / v2:.4f} vs r^2 {r * r:.4f} (r^1 would be {r:.2f})")

# Null block, rank one, 32x32: polar -> N - 1; NS5 -> 0 like (9.9), only past q'(0) s ||G22|| / theta ~ 1
n = m = 32
print("\n  rank-one 32x32, s = 1: E||Phi_null||_F^2 (rows/cols 2..32) and phi_11")
print(f"  {'theta':>9} {'d':>8} {'polar null':>10} {'NS5 null':>10} {'(9.9) null':>10} {'NS5 phi11':>10} {'(9.8)':>10}")
qp0, q1 = qprime(0.0), q(1.0)
qp1 = qprime(1.0)
rows = []
for theta in np.geomspace(10, 1e6, 11):
    nulls_p, nulls_q, phis = [], [], []
    for _ in range(200):
        x = rng.standard_normal((n, m))
        x[0, 0] += theta
        P, Q = polar(x), ns5(x)
        nulls_p.append(np.sum(P[1:, 1:] ** 2))
        nulls_q.append(np.sum(Q[1:, 1:] ** 2))
        phis.append(Q[0, 0])
    pred_null = (n - 1) * (m - 1) * qp0 ** 2 / theta ** 2
    pred_phi = q1 - ((n - 1) * (m - 1) * qp1 + (n + m - 2) * q1) / (2 * theta ** 2)
    rows.append((theta, np.mean(nulls_p), np.mean(nulls_q), pred_null, np.mean(phis), pred_phi))
    print(f"  {theta:9.3g} {theta / math.sqrt(n):8.3g} {np.mean(nulls_p):10.4f} {np.mean(nulls_q):10.4f} "
          f"{pred_null:10.4g} {np.mean(phis):10.6f} {pred_phi:10.6f}")
rows = np.array(rows)
fails += report("polar null block stays ~ N - 1 = 31", np.all(np.abs(rows[:, 1] - 31) < 1.0))
big = rows[:, 0] >= 1e5
fails += report("NS5 null block matches (9.9) once theta >> q'(0) s (sqrt n + sqrt m)",
                np.all(np.abs(rows[big, 2] / rows[big, 3] - 1) < 0.1), f"ratios {np.round(rows[big, 2] / rows[big, 3], 3)}")
small = rows[:, 0] <= 1e3
fails += report("NS5 null block is O(1) (> 5) for theta <= 1e3 (d <= 177)", np.all(rows[small, 2] > 5),
                f"{np.round(rows[small, 2], 2)}")
fails += report("(9.8) NS5 rank-one phi approaches q(1) from above (theta >= 1e5)",
                np.all(rows[big, 4] > q1) and np.all(np.abs(rows[big, 4] - rows[big, 5]) < 1e-6),
                f"phi-q(1) {rows[big, 4] - q1}, pred {rows[big, 5] - q1}")
print(f"  q(1) = {q1:.12f}, q'(0) = {qp0:.8f}, q'(1) = {qp1:.8f}, eps used {EPS}")
fails += report("q anchors (Prop 2)", 0.696436409469 < q1 < 0.696436409471 and abs(qp0 - 484.876287100) < 1e-5
                and abs(qp1 + 1.02886861004) < 1e-6)
print(f"\nFAILS {fails}")
