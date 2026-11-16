"""P115's remaining claims: §1.1, §2.2, §3 (softmax reductions), §5.2-5.3, §6.2, §6.4, §7, §9, §10."""
import math

import numpy as np
from scipy import integrate, special, stats

from common import check, control, hess, mse, residual, softmax, summary

rng = np.random.default_rng(1150)


def limit_residual():
    print("\n== §1.1 ||r(f) - r0|| <= ||f||/2, row sums of |H| <= 1/2; §1.2 (1); §2.2 E[r^T f] = s^2 E tr H")
    ok = True
    for _ in range(2000):
        K = int(rng.integers(2, 40))
        f = rng.standard_normal(K) * rng.uniform(0, 5)
        r0 = np.full(K, 1 / K)
        r0[0] -= 1
        ok &= np.linalg.norm(residual(f, 0) - r0) <= 0.5 * np.linalg.norm(f) + 1e-15
        ok &= np.abs(hess(f)).sum(1).max() <= 0.5 + 1e-15
    check("§1.1 Lipschitz 1/2", ok, "")
    K = 7
    r = np.full((K, K), 1 / K) - np.eye(K)
    H0 = np.eye(K) / K - 1 / K**2
    check("(1) r_c.r_d and r_c H0 r_d", np.allclose(r.T @ r, np.eye(K) - 1 / K) and np.allclose(r.T @ H0 @ r, (np.eye(K) - 1 / K) / K), "")
    s, N = 0.7, 400_000
    f = s * rng.standard_normal((N, 5))
    p = softmax(f)
    rr = p.copy()
    rr[:, 0] -= 1
    lhs, rhs = (rr * f).sum(1), s**2 * (1 - (p**2).sum(1))
    d = lhs - rhs
    check("§2.2 E[r^T f] = s^2 E tr H (Stein)", abs(d.mean()) < 4 * d.std() / np.sqrt(N), f"{lhs.mean():.5g} vs {rhs.mean():.5g}")


def laplace_reduction():
    print("\n== §3.1 (10): E p_1^2 = int_0^inf t L(t)^(K-1) M_2(t) dt, 1-D Gaussian transforms, at K up to 50304")
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    for K, s in ((8, 0.6), (512, 0.4), (50304, 0.125)):
        def integrand(xi):                                            # t = xi / K
            t = xi / K
            L = w @ np.exp(-t * np.exp(s * x))
            M2 = w @ np.exp(2 * s * x - t * np.exp(s * x))
            return t * np.exp((K - 1) * np.log(L)) * M2 / K
        val = integrate.quad(integrand, 0, np.inf, limit=400, epsabs=0, epsrel=1e-11)[0]
        N = 4000 if K == 50304 else 200_000
        P = softmax(s * rng.standard_normal((N, K)))
        m, se = mse(P[:, 0] ** 2)
        mS = (P**2).sum(1)
        m2, se2 = mse(mS / K)
        check(f"(10) E p_1^2 K={K}", abs(val - m) < 4 * se and abs(val - m2) < 4 * se2,
              f"Laplace {val:.6g} vs MC {m:.6g}±{se:.1g} / via S2 {m2:.6g}±{se2:.1g}")
        if K == 8:
            bad = integrate.quad(lambda xi: integrand(xi) * np.exp(-np.log(w @ np.exp(-xi / K * np.exp(s * x)))), 0, np.inf)[0]
            control("(10) with L^K instead of L^(K-1)", abs(bad - m) > 4 * se, f"{bad:.6g}")


def heat_expansion():
    print("\n== §3.2 (11)-(12) generator identities (finite differences); (13), (15) bounds; first-order coefficient")
    K, h = 6, 1e-4
    x0, y0 = rng.standard_normal(K) * 0.7, rng.standard_normal(K) * 0.7

    def lap(F, x):
        return sum((F(x + h * e) - 2 * F(x) + F(x - h * e)) / h**2 for e in np.eye(K))

    S = lambda j: (lambda x: (softmax(x) ** j).sum())
    p = softmax(x0)
    S2, S3 = (p**2).sum(), (p**3).sum()
    check("(11) Delta S2 = 2 S2 - 8 S3 + 6 S2^2", abs(lap(S(2), x0) - (2 * S2 - 8 * S3 + 6 * S2**2)) < 1e-5, "")
    check("(11) Delta p_y = -2 p_y^2 + 2 p_y S2", abs(lap(lambda x: softmax(x)[0], x0) - (-2 * p[0] ** 2 + 2 * p[0] * S2)) < 1e-5, "")
    control("(11) with -2 sum_u instead of -2a sum_u", abs(lap(S(2), x0) - (2 * S2 - 4 * S3 + 6 * S2**2)) > 1e-3, "")
    q = softmax(y0)
    mixed = sum((softmax(x0 + h * e) @ softmax(y0 + h * e) - softmax(x0 + h * e) @ softmax(y0 - h * e)
                 - softmax(x0 - h * e) @ softmax(y0 + h * e) + softmax(x0 - h * e) @ softmax(y0 - h * e)) / (4 * h**2) for e in np.eye(K))
    pred = p @ q - (p * q * q).sum() - (p * p * q).sum() + (p @ q) ** 2
    check("(12) cross generator on p.q", abs(mixed - pred) < 1e-5, f"{mixed:.8f} vs {pred:.8f}")
    # E S2 under f ~ N(0, s^2 I): 1/K + s^2 (K-1)/K^2 + O(s^4); (13) with m = 2; (15)
    for K, s in ((8, 0.2), (50304, 0.125)):
        N = 200_000 if K == 8 else 3000
        S2s = (softmax(s * rng.standard_normal((N, K))) ** 2).sum(1)
        m, se = mse(S2s)
        first = 1 / K + s**2 * (K - 1) / K**2
        rem13 = (2 * s**2) ** 2 / 2 * (2**2) * (4**2)
        check(f"(13) m=2 K={K}", abs(m - first) <= rem13, f"|err| {abs(m-first):.2e} <= {rem13:.2e} (relative to E S2: {rem13/m:.3g})")
        check(f"(15) E S2 <= e^(2 s^2)/K, K={K}", m - 4 * se <= np.exp(2 * s**2) / K, f"{m:.6g} <= {np.exp(2*s**2)/K:.6g}")
        check(f"first-order coefficient s^2(K-1)/K^2, K={K}", abs((m - 1 / K) / (s**2 * (K - 1) / K**2) - 1) < 0.15 + 4 * se / (s**2 / K),
              f"(E S2 - 1/K) / (s^2 (K-1)/K^2) = {(m - 1/K)/(s**2*(K-1)/K**2):.3f}")


def readout_bounds():
    print("\n== §3.3 (18)-(19): pointwise bounds on the conditional gain and curvature")
    from p110_checks import compact
    ok, worst = True, 0.0
    for _ in range(300):
        V, K = int(rng.integers(3, 10)), int(rng.integers(2, 30))
        Q = rng.standard_normal((V, V))
        hH, hT = rng.standard_normal(V) * 2, rng.standard_normal(V) * 2
        F = (rng.standard_normal((K, V)) / V) @ np.stack([hH, hT], 1)
        Ea, Eb, (S, T, D, tau, al, be, U) = compact(F, Q, hH, hT, 0, 1)
        X = np.stack([hH, hT], 1)
        B0 = U.T @ X
        Z = V * F @ B0.T @ np.linalg.inv(B0 @ B0.T)
        Y, rr = np.abs(Z).max(), U.shape[1]
        ar, qQ, sS, t = np.sqrt(rr) / V, np.linalg.norm(Q, 2), 1 / V**2, tau / V**2
        lam = 0.7
        bA = lam * V * (4 * qQ * ar**2 * Y**2 + 2 * abs(t))
        bB = lam**2 * V**2 * (2 * (2 * qQ * ar**2 * Y**2 + abs(t)) ** 2 + 16 * qQ**2 * sS * ar**2 * Y**2 + 2 * (al + abs(be)) / V**4)
        ok &= abs(Ea) <= bA * (1 + 1e-12) and -1e-15 <= Eb <= bB * (1 + 1e-12)
        worst = max(worst, Eb / bB)
    check("(18)-(19) hold", ok, f"max curvature / bound {worst:.3g}")


def counterexample_52_and_smooth_mean():
    print("\n== §5.2 (34)-(36); §5.3 (37)-(41), (43)-(44) on F = sin with an exact characteristic function")
    K, V, mu, sig = 8, 4, 0.8, 1.3
    N = 300_000
    xb = mu + sig / np.sqrt(V) * rng.standard_normal(N)
    z = rng.standard_normal((N, V, K))
    r0 = np.full(K, 1 / K)
    r0[0] -= 1
    H0 = np.eye(K) / K - 1 / K**2
    Gr = np.einsum("nvk,nv->nk", z, z @ r0) / V
    b = xb**2 * np.einsum("nk,kl,nl->n", Gr, H0, Gr)
    wK = (K - 1) / K**2
    pred = wK * (1 + K / V) * (mu**2 + sig**2 / V)
    m, se = mse(b)
    check("(34) E b_V", abs(m - pred) < 4 * se, f"{m:.5g} vs {pred:.5g}")
    E = lambda V: wK * (1 + K / V) * (mu**2 + sig**2 / V)
    B = wK * mu**2
    check("(36) two-width relative residual = -K sigma^2/(2 mu^2 V^2)", abs((2 * E(2 * V) - E(V) - B) / B + K * sig**2 / (2 * mu**2 * V**2)) < 1e-14, "")
    # §5.3 with X = 0.3 + U(-1, 1): Y = U(-1,1); E e^{i s Y} = sin(s)/s; E sin(mu + Ybar) = Im(e^{i mu} (sin(1/V)V)^V)
    mu = 0.3
    A = lambda V: np.imag(np.exp(1j * mu) * (np.sin(1 / V) * V) ** V)
    m2, m3, m4, m5, m6 = (1 / (j + 1) for j in (2, 3, 4, 5, 6))
    var = 1 / 3
    c1 = -np.sin(mu) / 2 * var
    c2 = np.sin(mu) / 8 * var**2                                            # (40): third moment 0, D^4 sin = sin
    C2, C3 = m3 / 6 + m4 / 8, m4 / 6 + m5 / 12 + m6 / 48
    ok2 = all(abs(A(V) - np.sin(mu) - c1 / V) <= C2 / V**2 for V in (1, 2, 4, 16, 64))
    ok3 = all(abs(A(V) - np.sin(mu) - c1 / V - c2 / V**2) <= C3 / V**3 for V in (1, 2, 4, 16, 64))
    check("(38) remainder", ok2, f"V^2 |R2| at 64 = {64**2 * abs(A(64) - np.sin(mu) - c1/64):.4g} <= C2 = {C2:.4g}")
    check("(41) remainder with (40) c2", ok3, f"V^3 |R3| at 64 = {64**3 * abs(A(64) - np.sin(mu) - c1/64 - c2/64**2):.4g} <= C3 = {C3:.4g}")
    rich = lambda V: A(V // 2) / 3 - 2 * A(V) + 8 / 3 * A(2 * V)
    check("(43)-(44)", all(abs(2 * A(2 * V) - A(V) - np.sin(mu)) <= 1.5 * C2 / V**2 and abs(rich(V) - np.sin(mu)) <= 5 * C3 / V**3
                          for V in (2, 4, 16, 64)), "")
    control("(40) c2 with 1/4 in place of 1/8", abs(64**3 * (A(64) - np.sin(mu) - c1 / 64 - 2 * c2 / 64**2)) > 64**3 * abs(A(64) - np.sin(mu) - c1 / 64 - c2 / 64**2) * 10, "")


def ustat_and_series():
    print("\n== §6.2 (48) collision-partition identity; §6.4 (52)-(54) bounded normaliser series")
    V = 7
    f = rng.standard_normal((3, V))
    brute = sum(f[0, i] * f[1, j] * f[2, k] for i in range(V) for j in range(V) for k in range(V) if len({i, j, k}) == 3)
    s = lambda *idx: np.prod(f[list(idx)], 0).sum()
    part = (s(0) * s(1) * s(2) - s(0, 1) * s(2) - s(0, 2) * s(1) - s(1, 2) * s(0) + 2 * s(0, 1, 2))
    check("(48) d = 3", abs(brute - part) < 1e-10, f"{brute:.6g} vs {part:.6g}")
    # (52): X in [0, H] ~ H Beta(2, 3), target (eps + EX)^-a
    a, eps, Hx = 0.5, 0.1, 1.0
    c = eps + Hx
    rho = Hx / c
    EX = Hx * 2 / 5
    target = (eps + EX) ** -a

    def T(xs):
        Y = (Hx - xs) / c
        e = np.zeros(len(xs) + 1)                                       # elementary symmetric polynomials
        e[0] = 1
        for y in Y:
            e[1:] = e[1:] + y * e[:-1]
        U = e / np.array([math.comb(len(xs), j) for j in range(len(xs) + 1)])
        return c**-a * sum(special.poch(a, j) / math.factorial(j) * U[j] for j in range(len(xs) + 1))
    for V in (4, 16):
        vals = np.array([T(Hx * rng.beta(2, 3, V)) for _ in range(40000)])
        mean_pred = c**-a * sum(special.poch(a, j) / math.factorial(j) * ((Hx - EX) / c) ** j for j in range(V + 1))
        m, se = mse(vals)
        bias_bound = min(c**-a * (rho / s) ** (V + 1) * (1 - s) ** -a for s in np.linspace(rho + 1e-3, 1 - 1e-3, 2000))
        check(f"(52) E T_V = truncated series, V={V}", abs(m - mean_pred) < 4 * se, f"{m:.6g} vs {mean_pred:.6g}")
        check(f"(53) 0 <= bias <= bound, V={V}", 0 <= target - mean_pred <= bias_bound, f"bias {target-mean_pred:.3g} <= {bias_bound:.3g}")
        check(f"(54) Var bound, V={V}", vals.var() <= a**2 * Hx**2 / (2 * V) * eps ** (-2 * a - 2) and
              (vals >= c**-a - 1e-12).all() and (vals <= eps**-a + 1e-12).all(), f"Var {vals.var():.3g} <= {a**2*Hx**2/(2*V)*eps**(-2*a-2):.3g}")


def normalisers():
    print("\n== §7.1 (56), (58) tangents; §7.2 (59); §7.4 (66)-(67); §9.1 (84)-(86); §9.2 (87)-(90)")
    pop = rng.standard_normal((50, 2)) @ np.array([[1.0, 0.4], [0.0, 0.8]]) + 0.3
    X, Xd = pop[:, 0], pop[:, 1]
    eps, h = 0.2, 1e-6
    rms = lambda X: X / np.sqrt(np.mean(X**2) + eps)
    ln = lambda X: (X - X.mean()) / np.sqrt(np.var(X) + eps)
    s = np.sqrt(np.mean(X**2) + eps)
    fd = (rms(X + h * Xd) - rms(X - h * Xd)) / (2 * h)
    check("(56) RMSNorm tangent", np.abs(fd - (Xd / s - X * np.mean(X * Xd) / s**3)).max() < 1e-8, "")
    Y, Yd = X - X.mean(), Xd - Xd.mean()
    sl = np.sqrt(np.mean(Y**2) + eps)
    fd = (ln(X + h * Xd) - ln(X - h * Xd)) / (2 * h)
    check("(58) LayerNorm tangent", np.abs(fd - (Yd / sl - Y * np.mean(Y * Yd) / sl**3)).max() < 1e-8, "")
    d, sg, sp = 4, 1.7, 1.0
    G = sg * rng.standard_normal((400_000, d))
    m, se = mse(np.linalg.norm(G, axis=1) ** -sp)
    pred = sg**-sp * 2 ** (-sp / 2) * special.gamma((d - sp) / 2) / special.gamma(d / 2)
    check("(59) E||sigma G_d||^-s", abs(m - pred) < 4 * se, f"{m:.5g} vs {pred:.5g}")
    # (66): H_i ~ N(0, s2), V = 6, a = 1/2
    V, a, s2, eps = 6, 0.5, 0.8, 0.3
    N = 1_000_000
    S = (np.sqrt(s2) * rng.standard_normal((N, V))) ** 2
    U = rng.beta(a, V / 2 - a, N)
    Zs = eps**-a * np.exp(-U * S.sum(1) / (2 * eps))
    m, se = mse(Zs)
    check("(66) unbiased (eps + s2)^-a", abs(m - (eps + s2) ** -a) < 4 * se, f"{m:.6g} vs {(eps+s2)**-a:.6g}")
    check("(67) second moment", abs((Zs**2).mean() / (eps ** (-2 * a) * (1 + 2 * s2 / eps) ** -a) - 1) < 0.01, "")
    # (84)-(86): X = 2 Beta(2, 2) (mean 1, m2 = 1.2), certified q0 = eps + 1, M2 = 1.2
    a, eps = 0.5, 0.3
    mu, m2 = 1.0, 1.2
    q0, M2 = eps + mu, m2
    tau, c = q0, 2 * M2 / q0
    N = 400_000
    Tt = rng.gamma(a, 1 / tau, N)
    Nn = rng.poisson(c * Tt)
    prods = np.array([np.prod(1 - 2 * rng.beta(2, 2, k) / c) for k in Nn])
    Zs = tau**-a * np.exp(-(eps - tau) * Tt) * prods
    m, se = mse(Zs)
    Dd = 2 * (eps + mu) - tau - m2 / c
    check("(85) E Z = (eps + mu)^-a", abs(m - (eps + mu) ** -a) < 4 * se, f"{m:.5g} vs {(eps+mu)**-a:.5g}")
    check("(85) E Z^2 = (tau D)^-a, E N = a c / tau", abs((Zs**2).mean() / (tau * Dd) ** -a - 1) < 0.02 and abs(Nn.mean() / (a * c / tau) - 1) < 0.01, "")
    check("(86) E Z^2 <= 2^a q0^-2a", (tau * Dd) ** -a <= 2**a * q0 ** (-2 * a) + 1e-15, "")
    # (88)-(90): F(m) = 1/(0.5 + m), X ~ U(0, 1), n0 = 4, gamma = 3/2: unbiased for F(1/2) = 1
    Fm = lambda m: 1 / (0.5 + m)
    n0, g = 4, 1.5
    N = 300_000
    lev = rng.geometric(1 - 2**-g, N)                                  # P(L = l) = (1 - 2^-g) 2^-g(l-1)
    pl = (1 - 2**-g) * 2.0 ** (-g * (lev - 1))
    Y0 = Fm(rng.uniform(0, 1, (N, n0)).mean(1))
    out, count = np.empty(N), n0 + n0 * 2.0**lev
    for i in range(N):
        n = n0 * 2 ** lev[i]
        xs = rng.uniform(0, 1, n)
        A_, B_ = xs[: n // 2].mean(), xs[n // 2:].mean()
        out[i] = Y0[i] + (Fm((A_ + B_) / 2) - (Fm(A_) + Fm(B_)) / 2) / pl[i]
    m, se = mse(out)
    check("(88) randomised telescoping unbiased", abs(m - 1.0) < 4 * se, f"{m:.5f}±{se:.1g} vs 1")
    pred_count = n0 + 2 * n0 * (1 - 2**-g) / (1 - 2 ** (1 - g))
    check("(90) expected sample count", abs(count.mean() / pred_count - 1) < 0.02, f"{count.mean():.3f} vs {pred_count:.3f}")
    L1, Hh, mm2, mm4 = 1 / 0.25, 2 / 0.125, 1 / 12, 1 / 80
    vb = L1**2 * mm2 / n0 + 3 * Hh**2 * mm4 / (16 * n0**2 * (1 - 2**-g) * (1 - 2 ** (g - 2)))
    check("(89) variance bound", out.var() <= vb, f"{out.var():.3g} <= {vb:.3g}")
    plain = np.array([Fm(rng.uniform(0, 1, n0).mean()) for _ in range(100_000)])
    control("plain F(mean of n0) is biased", abs(plain.mean() - 1) > 4 * plain.std() / np.sqrt(len(plain)), f"{plain.mean():.4f}")


def confidence():
    print("\n== §10.3 (95) coverage; Student-t at R = 32 on a skewed replica law; §10.4 (96)")
    R, t = 32, np.log(6 / 0.05)
    pz, M = 0.03, 1.0                                                       # X in {0, 1}, mean 0.03
    trials = 40000
    X = (rng.uniform(size=(trials, R)) < pz).astype(float)
    m = R // 2
    vhat = ((X[:, 0::2][:, :m] - X[:, 1::2][:, :m]) ** 2 / 2).mean(1)
    vplus = np.minimum(0.25, vhat + 0.5 * np.sqrt(t / (2 * m)))
    rad = np.sqrt(2 * vplus * t / R) + 2 * 1.0 * t / (3 * R)
    miss = (np.abs(X.mean(1) - pz) > rad).mean()
    check("(95) miss rate <= 3 e^-t", miss <= 3 * np.exp(-t), f"{miss:.4f} <= {3*np.exp(-t):.4f}")
    tq = stats.t.ppf(1 - 0.00135, R - 1)
    se = X.std(1, ddof=1) / np.sqrt(R)
    tmiss = (np.abs(X.mean(1) - pz) > tq * se).mean()
    check("Student-t 3-sigma interval under-covers on a skewed law (P115 §10.2)", tmiss > 0.0027 * 5,
          f"miss {tmiss:.3f} vs nominal 0.0027")
    xs = rng.standard_t(3, 10**6)
    Lc = 2.0
    check("(96) |E X - E clip X| <= E X^2 / (4L)", abs(np.mean(xs) - np.mean(np.clip(xs, -Lc, Lc))) <= np.mean(xs**2) / (4 * Lc), "")


if __name__ == "__main__":
    limit_residual()
    laplace_reduction()
    heat_expansion()
    readout_bounds()
    counterexample_52_and_smooth_mean()
    ustat_and_series()
    normalisers()
    confidence()
    summary()
