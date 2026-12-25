"""F200-G26 referee check: joint output change of several parameter groups (numpy only, ~20 s).

Run: python fleet/G26/check_g26.py   (exit 0 iff every check holds; each line prints the measured numbers)
"""
import itertools
import math
import sys

import numpy as np

rng = np.random.default_rng(26)
FAILED = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILED.append(name)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ---------------------------------------------------------------- claim 1
def two_layer(n, d, U):
    """f_u = v . tanh(W x_u) / sqrt(n); v, W, x independent Gaussian draws. Returns f, Jacobians (U, params)."""
    W, v, X = rng.standard_normal((n, d)) / math.sqrt(d), rng.standard_normal(n), rng.standard_normal((U, d))
    f = lambda W, v: np.tanh(X @ W.T) @ v / math.sqrt(n)
    H = np.tanh(X @ W.T)
    Jv = H / math.sqrt(n)
    JW = ((1 - H ** 2) * v)[:, :, None] * X[:, None, :] / math.sqrt(n)
    return W, v, f, Jv, JW.reshape(U, -1)


def claim1():
    n, d = 64, 16
    # (a) one use (scalar output, one sample): SGD changes of independent groups are exactly parallel
    cs, ratio = [], []
    for _ in range(200):
        W, v, f, Jv, JW = two_layer(n, d, 1)
        r = f(W, v) - rng.standard_normal(1)
        dv, dW = -Jv @ (Jv.T @ r), -JW @ (JW.T @ r)
        cs.append(cos(dv, dW))
        ratio.append(abs(dv + dW)[0] / math.hypot(dv[0], dW[0]))
    check("1a independent draws, one use: cosine", min(cs) == 1.0,
          f"min cosine over 200 draws = {min(cs):.3f}; joint / quadrature-sum mean = {np.mean(ratio):.3f} (orthogonal would be 1)")
    # (b) many uses: cross term equals r^T K_v K_W r, cosine far from 0
    cs, err = [], []
    for _ in range(200):
        W, v, f, Jv, JW = two_layer(n, d, 8)
        r = f(W, v) - rng.standard_normal(8)
        Kv, KW = Jv @ Jv.T, JW @ JW.T
        dv, dW = -Kv @ r, -KW @ r
        cs.append(cos(dv, dW))
        err.append(abs(dv @ dW - r @ Kv @ KW @ r) / abs(dv @ dW))
    check("1b independent draws, 8 uses: mean cosine", np.mean(cs) > 0.5 and max(err) < 1e-9,
          f"mean {np.mean(cs):.3f}, min {min(cs):.3f}; |<dv,dW> - r'KvKWr| rel <= {max(err):.1e}")
    # (c) first-order hypothesis: executed joint change - sum of per-group contributions = Theta(lr^2)
    W, v, f, Jv, JW = two_layer(n, d, 8)
    r = f(W, v) - rng.standard_normal(8)
    gv, gW = Jv.T @ r, (JW.T @ r).reshape(W.shape)
    res = []
    for lr in (1e-2, 5e-3):
        joint = f(W - lr * gW, v - lr * gv) - f(W, v)
        parts = (f(W, v - lr * gv) - f(W, v)) + (f(W - lr * gW, v) - f(W, v))
        res.append(np.linalg.norm(joint - parts) / np.linalg.norm(joint))
    check("1c cross-group remainder is second order", 1.8 < res[0] / res[1] < 2.2 and res[0] > 0,
          f"relative remainder {res[0]:.2e} at lr 1e-2, {res[1]:.2e} at 5e-3 (ratio {res[0] / res[1]:.2f}, 2 = linear in lr relative)")
    # (d) dependent (identical) draws, disjoint uses: exactly orthogonal changes
    w = rng.standard_normal(d)
    x = rng.standard_normal(d)
    J1, J2 = np.vstack([x, 0 * x]), np.vstack([0 * x, x])        # f = (w1.x, w2.x), w1 = w2 = w at init
    r = np.array([w @ x - 1.0, w @ x + 2.0])
    d1, d2 = -J1 @ (J1.T @ r), -J2 @ (J2.T @ r)
    check("1d tied draws, disjoint uses: orthogonal", d1 @ d2 == 0.0 and np.linalg.norm(d1) > 0 < np.linalg.norm(d2), f"<d1,d2> = {d1 @ d2}")
    # (e) PSD kernels can anti-align: SGD cross term negative
    K1, vv, r = np.diag([1.0, 0.0]), np.array([1.0, -2.0]), np.array([1.0, 1.0])
    K2 = np.outer(vv, vv)
    c = cos(-K1 @ r, -K2 @ r)
    check("1e SGD cross term can be negative", c < 0, f"cosine {c:.3f}, yet both descend: r'K1r={r @ K1 @ r}, r'K2r={r @ K2 @ r}")
    # (f) where independence does give orthogonality: updates (not draws) independent and sign-symmetric, in mean only
    cs = []
    for U in (8, 512):
        c_U = []
        for _ in range(300):
            A, B = rng.standard_normal((2, U, 32))
            c_U.append(cos(A @ rng.standard_normal(32), B @ rng.standard_normal(32)))
        cs.append((abs(np.mean(c_U)), np.std(c_U)))
    check("1f independent symmetric updates: orthogonal in mean, spread U^-1/2",
          cs[0][0] < 4 * cs[0][1] / math.sqrt(300) and abs(cs[0][1] * math.sqrt(8) - 1) < 0.15 and abs(cs[1][1] * math.sqrt(512) - 1) < 0.15,
          f"U=8: |mean| {cs[0][0]:.3f}, std {cs[0][1]:.3f}; U=512: |mean| {cs[1][0]:.4f}, std {cs[1][1]:.4f}")


# ---------------------------------------------------------------- claim 2
def sign_cov_exact(a, b, rho, m=20001):
    """Cov(sign U, sign V), U ~ N(a, 1), V ~ N(b, 1), corr rho (Plackett): (2/pi) int_0^asin(rho) exp(-(a^2 - 2ab sin t + b^2) / (2 cos^2 t)) dt."""
    t = np.linspace(0.0, math.asin(rho), m)
    y = np.exp(-(a * a - 2 * a * b * np.sin(t) + b * b) / (2 * np.cos(t) ** 2))
    return 2 / math.pi * float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(t)))


def gauss_pair(rho, N):
    z = rng.standard_normal((2, N))
    return z[0], rho * z[0] + math.sqrt(1 - rho * rho) * z[1]


def claim2():
    N = 4_000_000
    worst = 0.0
    for rho in (-0.95, -0.5, -0.1, 0.0, 0.2, 0.6, 0.9, 0.99):
        u, v = gauss_pair(rho, N)
        su, sv = np.sign(u * 3.0), np.sign(v * 0.2)                  # scales do not matter
        cov = np.mean(su * sv) - su.mean() * sv.mean()
        worst = max(worst, abs(cov - 2 / math.pi * math.asin(rho)) * math.sqrt(N))
    check("2a centred jointly Gaussian: (2/pi) arcsin rho", worst < 4.5, f"max |MC - formula| = {worst:.2f} standard errors (8 rho, N={N})")
    rows, worst = [], 0.0
    for a, b, rho in ((0.5, 0.5, 0.6), (1.0, -1.0, 0.6), (2.0, 0.3, -0.8), (1.5, 1.5, 0.9)):
        u, v = gauss_pair(rho, N)
        su, sv = np.sign(u + a), np.sign(v + b)
        cov, exact, naive = np.mean(su * sv) - su.mean() * sv.mean(), sign_cov_exact(a, b, rho), 2 / math.pi * math.asin(rho)
        worst = max(worst, abs(cov - exact) * math.sqrt(N))
        rows.append(f"(a={a},b={b},rho={rho}): MC {cov:+.4f} exact {exact:+.4f} arcsin-law {naive:+.4f}")
        if not (abs(exact) < abs(naive) and abs(cov - naive) * math.sqrt(N) > 20):
            FAILED.append("2b separation")
    check("2b nonzero means: arcsin law WRONG, Plackett integral right, |cov| strictly smaller", worst < 4.5, "; ".join(rows))
    # marginally Gaussian, uncorrelated, not jointly Gaussian: V = U on |U| < c, -U outside, E[U^2; |U|<c] = 1/2
    u = rng.standard_normal(N)
    lo, hi = 1.0, 2.0
    for _ in range(60):                                              # E[U^2;|U|<c] = erf(c/sqrt2) - c sqrt(2/pi) exp(-c^2/2)
        c = (lo + hi) / 2
        lo, hi = (c, hi) if math.erf(c / math.sqrt(2)) - c * math.sqrt(2 / math.pi) * math.exp(-c * c / 2) < 0.5 else (lo, c)
    v = np.where(np.abs(u) < c, u, -u)
    rho_hat, e = np.corrcoef(u, v)[0, 1], np.mean(np.sign(u) * np.sign(v))
    check("2c Gaussian marginals without joint Gaussianity: counterexample", abs(rho_hat) < 5 / math.sqrt(N) * 3 and abs(e - (2 * math.erf(c / math.sqrt(2)) - 1)) < 5 / math.sqrt(N),
          f"c={c:.4f}: corr {rho_hat:+.5f}, var V {v.var():.4f}, E sign sign = {e:.4f} (law predicts 0)")
    # group level: E <J_g sign g, J_h sign h> = sum_ij M_ij (2/pi) arcsin R_ij, not a function of one aggregate rho
    p, U, T = 6, 5, 400_000
    L = rng.standard_normal((2 * p, 2 * p))
    S = L @ L.T
    D = np.sqrt(np.diag(S))
    R = S / np.outer(D, D)
    g = rng.standard_normal((T, 2 * p)) @ np.linalg.cholesky(S).T
    Jg, Jh = rng.standard_normal((2, U, p))
    M = Jg.T @ Jh
    mc_terms = np.einsum("ti,ij,tj->t", np.sign(g[:, :p]), M, np.sign(g[:, p:]))
    exact = float(np.sum(M * 2 / math.pi * np.arcsin(R[:p, p:])))
    rho_agg = float(np.sum(M * S[:p, p:]) / math.sqrt(np.sum((Jg.T @ Jg) * S[:p, :p]) * np.sum((Jh.T @ Jh) * S[p:, p:])))
    zs = abs(mc_terms.mean() - exact) / (mc_terms.std() / math.sqrt(T))
    check("2d group level: entrywise sum with the Jacobian overlap", zs < 4.5, f"MC {mc_terms.mean():+.4f} vs sum_ij M_ij (2/pi) asin R_ij = {exact:+.4f} ({zs:.2f} s.e.); output-level raw-gradient cosine {rho_agg:+.3f} is a different number")
    # two pairs with equal mean entry correlation, different sign covariance (arcsin is nonlinear)
    a1, a2 = np.mean(2 / math.pi * np.arcsin([0.5, 0.5])), np.mean(2 / math.pi * np.arcsin([1.0, 0.0]))
    check("2e mean correlation does not determine mean sign covariance", abs(a1 - 1 / 3) < 1e-12 and abs(a2 - 0.5) < 1e-12, f"entry rho (.5,.5) -> {a1:.4f}; (1,0) -> {a2:.4f}; both mean rho .5")
    # damped sign (Adam with eps at one step: g / (|g| + eps)) leaves the law
    u, v = gauss_pair(0.6, N)
    rows = []
    for eps in (0.0, 0.3, 3.0):
        x, y = u / (np.abs(u) + eps), v / (np.abs(v) + eps)
        rows.append((eps, float(np.mean(x * y) / math.sqrt(np.mean(x * x) * np.mean(y * y)))))
    check("2f eps moves the normalised cross moment from (2/pi) asin rho to rho", abs(rows[0][1] - 2 / math.pi * math.asin(0.6)) < 3e-3 and rows[0][1] < rows[1][1] < rows[2][1] < 0.6,
          ", ".join(f"eps/sigma={e}: {c:.4f}" for e, c in rows) + f"; law {2 / math.pi * math.asin(0.6):.4f}, rho 0.6")


# ---------------------------------------------------------------- claim 3
def claim3():
    ok_id = ok_tri = ok_eig = ok_kap = True
    for _ in range(2000):
        k, U = int(rng.integers(2, 7)), int(rng.integers(1, 12))
        V = rng.standard_normal((k, U)) * rng.exponential(1.0, (k, 1))
        s = np.linalg.norm(V, axis=1)
        C = (V @ V.T) / np.outer(s, s)
        S2 = float(np.sum(V.sum(0) ** 2))
        tol = 1e-9 * (1 + S2)
        ok_id &= abs(S2 - s @ C @ s) < tol
        ok_tri &= max(0.0, 2 * s.max() - s.sum()) ** 2 - tol <= S2 <= s.sum() ** 2 + tol
        lam = np.linalg.eigvalsh(C)
        ok_eig &= lam[0] * (s @ s) - tol <= S2 <= lam[-1] * (s @ s) + tol
        kap = np.abs(C - np.eye(k)).max()
        cross = s.sum() ** 2 - s @ s
        ok_kap &= max(0.0, s @ s - kap * cross) - tol <= S2 <= s @ s + kap * cross + tol
    check("3a identity S^2 = s'Cs and the three bound families hold", ok_id and ok_tri and ok_eig and ok_kap,
          f"2000 random configurations: identity {ok_id}, triangle/polygon {ok_tri}, eigenvalue {ok_eig}, pairwise-kappa {ok_kap}")
    # two groups: exact both ways
    s1, s2, kap = 3.0, 1.5, 0.4
    hi = np.array([s1, 0]) + s2 * np.array([kap, math.sqrt(1 - kap ** 2)])
    lo = np.array([s1, 0]) + s2 * np.array([-kap, math.sqrt(1 - kap ** 2)])
    check("3b two groups: sqrt(s1^2 + s2^2 +- 2 kappa s1 s2) attained", abs(hi @ hi - (s1 ** 2 + s2 ** 2 + 2 * kap * s1 * s2)) < 1e-12 and abs(lo @ lo - (s1 ** 2 + s2 ** 2 - 2 * kap * s1 * s2)) < 1e-12,
          f"range [{np.linalg.norm(lo):.4f}, {np.linalg.norm(hi):.4f}], quadrature {math.hypot(s1, s2):.4f}")
    # k >= 3: pairwise lower bound not attained once kappa > 1/(k-1): s = (10, 1, 1), kappa = 0.9
    s, kap = np.array([10.0, 1.0, 1.0]), 0.9
    formula = (1 + kap) * (s @ s) - kap * s.sum() ** 2
    grid = np.linspace(-kap, kap, 181)
    best = math.inf
    for c12, c13, c23 in itertools.product(grid, grid, grid):
        if 1 + 2 * c12 * c13 * c23 - c12 ** 2 - c13 ** 2 - c23 ** 2 >= 0:          # PSD (2x2 minors hold as |c| <= 1)
            best = min(best, s @ s + 2 * (c12 * s[0] * s[1] + c13 * s[0] * s[2] + c23 * s[1] * s[2]))
    true_min = 66 + 2 * math.cos(2 * math.acos(kap))
    check("3c pairwise-kappa lower bound is valid but NOT exact for k >= 3, kappa > 1/(k-1)", formula < best - 1 and abs(best - true_min) < 0.05,
          f"formula S^2 >= {formula:.2f}; true minimum over PSD overlaps {best:.2f} (closed form {true_min:.2f})")
    # attained when kappa <= 1/(k-1)
    k, kap = 4, 0.3
    s = np.array([2.0, 1.0, 0.7, 1.3])
    C = (1 + kap) * np.eye(k) - kap * np.ones((k, k))
    V = np.linalg.cholesky(C) * s[:, None]
    S2 = float(np.sum(V.sum(0) ** 2))
    Cp = (1 - kap) * np.eye(k) + kap * np.ones((k, k))
    S2p = float(np.sum((np.linalg.cholesky(Cp) * s[:, None]).sum(0) ** 2))
    check("3d pairwise-kappa bounds attained for kappa <= 1/(k-1) (lower) and always (upper)", abs(S2 - ((1 + kap) * (s @ s) - kap * s.sum() ** 2)) < 1e-9 and abs(S2p - ((1 - kap) * (s @ s) + kap * s.sum() ** 2)) < 1e-9,
          f"k=4, kappa=.3: S^2 in [{S2:.4f}, {S2p:.4f}]")
    # one use: polygon lower bound 0 unattainable, the minimum is a signed subset sum
    s = np.array([3.0, 2.0, 2.0])
    m1 = min(abs(float(np.dot(e, s))) for e in itertools.product((-1, 1), repeat=3))
    tri = np.array([[3.0, 0.0], [2 * -0.75, 2 * math.sqrt(1 - 0.75 ** 2)], [2 * -0.75, -2 * math.sqrt(1 - 0.75 ** 2)]])
    check("3e lower bound max(0, 2 max s - sum s) needs >= 2 uses", m1 == 1.0 and np.linalg.norm(tri.sum(0)) < 1e-12 and np.allclose(np.linalg.norm(tri, axis=1), s),
          f"s=(3,2,2): bound 0, attained in the plane, minimum {m1} on one use")
    # the orthogonal (quadrature) join is neither bound
    k = 5
    e = np.ones((k, 3))
    poly = np.array([[math.cos(2 * math.pi * i / k), math.sin(2 * math.pi * i / k), 0.0] for i in range(k)])
    r_hi, r_lo = np.linalg.norm(e.sum(0)) / np.linalg.norm(e), np.linalg.norm(poly.sum(0)) / np.linalg.norm(poly)
    check("3f quadrature join is neither bound: S / sqrt(sum s^2) spans [0, sqrt k]", abs(r_hi - math.sqrt(k)) < 1e-12 and r_lo < 1e-12,
          f"k={k}: aligned groups {r_hi:.3f}, closed polygon {r_lo:.1e}")

claim1()
claim2()
claim3()
print("FAILED: " + ", ".join(FAILED) if FAILED else "ALL CHECKS PASS")
sys.exit(1 if FAILED else 0)
