"""P105 checks: F_eps = E sign(sum a_r K_r(s_r)) and T_eps = E[K_1 sign(...)] with no background.

m = 2: exact 1-D quadrature through the threshold reduction (3.1) and the betainc CDF of the spherical law.
m = 3: 2-D quadrature (the third coordinate in closed form). Run: python -m referee.row0_r2.p105.
"""
import math

import mpmath as mp
import numpy as np

from tools.referee_p85.common import Angular, check, slope, summary
from .mpcache import trim

mp.mp.dps = 30
EPSS = [mp.mpf(10) ** -k for k in range(4, 13)]
S1, S2, S3 = Angular(8, "0.7"), Angular(8, "0.5"), Angular(5, "0.6")
U1, U2, U3 = mp.mpf("1.3"), mp.mpf("0.8"), mp.mpf("1.1")
QSTAR = mp.gamma(mp.mpf(2) / 3) ** 2 / mp.gamma(mp.mpf(1) / 3)


def J(lam):
    """(6.2)."""
    return mp.quad(lambda th: mp.sqrt(max(lam - mp.cos(th) ** 2, 0)), [0, mp.acos(min(mp.sqrt(lam), 1)) if lam < 1 else 0, mp.pi / 2])


def Kx(x2, eps):
    """(eps + X^2)^(-3/2), X = sqrt(u)|s|."""
    return (eps + x2) ** mp.mpf(-1.5)


def mass_x(ang, u, x):
    """Pr(sqrt(u)|s| < x)."""
    return ang.mass(x / mp.sqrt(u)) if x > 0 else mp.mpf(0)


def thresh(a_other, a_mine, rest, eps):
    """X^2 at which |a_mine| (eps + X^2)^-3/2 = |rest|, i.e. the switch point of the remaining coordinate."""
    return (abs(a_mine) / abs(rest)) ** (mp.mpf(2) / 3) - eps


def two(a1, a2, eps, coincident=False):
    """F_eps (or T_eps) for m = 2 by 1-D quadrature over s1; eps = 0 gives the limit (K -> |s|^-3, T -> 2p1(0)/sqrt u1 weight)."""
    sg = mp.sign(a1)
    if a1 * a2 > 0:
        return None

    def inner(s):
        x1 = U1 * s * s
        k1 = Kx(x1, eps)
        t = thresh(a1, a2, a1 * k1, eps)     # sign flips (to sign a2) when X2^2 < t
        pr = mass_x(S2, U2, mp.sqrt(t)) if t > 0 else mp.mpf(0)
        w = eps * k1 if coincident else 1
        return S1.p(s) * w * sg * (1 - 2 * pr)

    sig = mp.sqrt(eps / U1) if eps else mp.mpf("1e-30")
    pts = sorted({mp.mpf(0), S1.beta} | {sig * 3 ** k for k in range(80) if 0 < sig * 3 ** k < S1.beta})
    # the switch reaches |s2| = beta2 at s1 = s_b
    xb = ((abs(a1) / abs(a2)) ** (mp.mpf(2) / 3) * (eps + U2 * S2.beta ** 2) - eps) / U1
    if xb > 0 and mp.sqrt(xb) < S1.beta:
        pts = sorted(set(pts) | {mp.sqrt(xb)})
    r = (abs(a2) / abs(a1)) ** (mp.mpf(2) / 3)
    if eps and r < 1:   # the switch reaches X2 = 0 at X1^2 = eps (1 - r)/r (sqrt kink)
        pts = sorted(set(pts) | {mp.sqrt(eps * (1 - r) / (r * U1))})
    return 2 * mp.quad(inner, pts)


def Fdiff(a1, a2, eps):
    """F_eps - F_0 by one quadrature of the pointwise difference (no cancellation between two O(1) integrals)."""
    sg = mp.sign(a1)
    r = (abs(a2) / abs(a1)) ** (mp.mpf(2) / 3)

    def inner(s):
        x1 = U1 * s * s
        te, t0 = r * (eps + x1) - eps, r * x1
        pe = mass_x(S2, U2, mp.sqrt(te)) if te > 0 else mp.mpf(0)
        return S1.p(s) * sg * (-2) * (pe - mass_x(S2, U2, mp.sqrt(t0)))

    sig = mp.sqrt(eps / U1)
    pts = sorted({mp.mpf(0), S1.beta} | {sig * 3 ** k for k in range(80) if 0 < sig * 3 ** k < S1.beta})
    x2b = U2 * S2.beta ** 2
    for xb in ((x2b + eps) / r - eps, x2b / r, eps * (1 - r) / r):   # last: the eps-switch point X2^2 = 0 (sqrt kink)
        if xb > 0 and mp.sqrt(xb / U1) < S1.beta:
            pts = sorted(set(pts) | {mp.sqrt(xb / U1)})
    return 2 * mp.quad(inner, pts)


def qdens(ang, u, a, x):
    """Density of Q = Z^2 = u s^2 / |a|^(2/3)."""
    c = u / abs(a) ** (mp.mpf(2) / 3)
    return ang.p(mp.sqrt(x / c)) / mp.sqrt(c * x) if x > 0 else mp.mpf(0)


def cstar(a1, a2, L):
    """(3.3)."""
    b1 = S1.p0 * abs(a1) ** (mp.mpf(1) / 3) / mp.sqrt(U1)
    b2 = S2.p0 * abs(a2) ** (mp.mpf(1) / 3) / mp.sqrt(U2)
    top = min(U1 * S1.beta ** 2 / abs(a1) ** (mp.mpf(2) / 3), U2 * S2.beta ** 2 / abs(a2) ** (mp.mpf(2) / 3))
    f = lambda x: qdens(S1, U1, a1, x) * qdens(S2, U2, a2, x) - (b1 * b2 / x if x < L else 0)
    return b1 * b2 * mp.log(4 * L) + mp.quad(f, sorted({mp.mpf(0), L, top})), b1, b2


def two_kernel():
    third = mp.mpf(1) / 3
    for a1, a2 in ((mp.mpf(1), mp.mpf("-0.6")), (mp.mpf(1), mp.mpf("-1.7")), (mp.mpf("-0.8"), mp.mpf("0.5"))):
        sg = mp.sign(a1)
        A = 2 * sg * S1.p0 * S2.p0 / mp.sqrt(U1 * U2) * ((abs(a1) / abs(a2)) ** third - (abs(a2) / abs(a1)) ** third)
        cs, b1, b2 = cstar(a1, a2, mp.mpf("0.01"))
        cs2, _, _ = cstar(a1, a2, mp.mpf("0.003"))
        k = abs(a2) ** (-2 * third) - abs(a1) ** (-2 * third)
        B = 2 * sg * k * (cs + b1 * b2 * (1 - mp.log(abs(k))))
        tag = f"a=({mp.nstr(a1, 3)}, {mp.nstr(a2, 3)})"
        check(f"(3.3) C_* independent of L, {tag}", abs(cs - cs2) < 1e-15, f"{mp.nstr(cs, 15)} vs {mp.nstr(cs2, 15)}")
        d, r = [], []
        for eps in EPSS:
            d.append(Fdiff(a1, a2, eps))
            r.append(d[-1] - A * eps * mp.log(1 / eps) - B * eps)
        lim = two(a1, a2, mp.mpf(0))
        f4 = two(a1, a2, EPSS[0])
        check(f"Fdiff against two separate quadratures at 1e-4, {tag}", abs((f4 - lim) - d[0]) < 1e-20, f"{mp.nstr(f4 - lim, 15)} vs {mp.nstr(d[0], 15)}")
        rat = [x / (A * e * mp.log(1 / e)) for x, e in zip(d, EPSS)]
        sl = slope(EPSS[3:], r[3:])
        check(f"(3.7)-(3.9) two-term expansion, {tag}", sl > 1.3 and abs(r[-1] / (B * EPSS[-1])) < 1e-3,
              f"A = {mp.nstr(A, 8)}, B = {mp.nstr(B, 8)}; remainder slope {sl:.3f}; remainder/(B eps) at 1e-12 {mp.nstr(r[-1] / (B * EPSS[-1]), 4)}; "
              f"(F-F0)/(A eps log) {mp.nstr(rat[0], 5)} -> {mp.nstr(rat[-1], 5)}")
        sec = (math.log(abs(float(d[6]))) - math.log(abs(float(d[0])))) / (math.log(float(EPSS[6])) - math.log(float(EPSS[0])))
        print(f"      {tag}: secant slope 1e-4..1e-10 of F - F0 = {sec:.4f}; pure eps log eps: {1 - math.log(2.5) / (6 * math.log(10)):.4f}")
        check(f"(3.13) not O(eps), {tag}", abs(d[-1]) / (EPSS[-1] * mp.log(1 / EPSS[-1])) > 0.9 * abs(A), f"|F - F0|/(eps log 1/eps) at 1e-12 {mp.nstr(abs(d[-1]) / (EPSS[-1] * mp.log(1 / EPSS[-1])), 6)} vs |A| {mp.nstr(abs(A), 6)}")
    # equal magnitudes: exactly constant; same signs: exactly sign(a1)
    e = mp.mpf("1e-5")
    check("(3.1) equal magnitudes: F_eps = F_0", abs(Fdiff(mp.mpf(1), mp.mpf(-1), e)) < 1e-25 and abs(Fdiff(mp.mpf(1), mp.mpf(-1), mp.mpf("1e-9"))) < 1e-25, "difference < 1e-25")


def threshold_identity_mc():
    """(3.1): sign(a1 K1 + a2 K2) = sigma sign(Z2^2 - Z1^2 + h), and F_eps by Monte Carlo against the quadrature at eps = 1e-3."""
    rng = np.random.default_rng(5)
    n = 4_000_000
    x1 = float(S1.beta) * (2 * rng.beta(float(S1.alpha) + 1, float(S1.alpha) + 1, n) - 1)
    x2 = float(S2.beta) * (2 * rng.beta(float(S2.alpha) + 1, float(S2.alpha) + 1, n) - 1)
    a1, a2, eps = 1.0, -0.6, 1e-3
    k = lambda s, u: eps / (eps + u * s * s) ** 1.5
    lhs = np.sign(a1 * k(x1, float(U1)) + a2 * k(x2, float(U2)))
    z1, z2 = float(U1) * x1 ** 2 / abs(a1) ** (2 / 3), float(U2) * x2 ** 2 / abs(a2) ** (2 / 3)
    rhs = np.sign(z2 - z1 + eps * (abs(a2) ** (-2 / 3) - abs(a1) ** (-2 / 3)))
    m, se = lhs.mean(), lhs.std() / math.sqrt(n)
    q = float(two(mp.mpf(a1), mp.mpf(a2), mp.mpf(eps)))
    check("(3.1) threshold identity and quadrature (MC)", np.mean(lhs != rhs) < 1e-6 and abs(m - q) < 4 * se,
          f"mismatch rate {np.mean(lhs != rhs):.1e}; MC {m:.5f} +- {se:.5f} vs quadrature {q:.5f}")


def counterexample():
    """Theorem 2: F_eps - F_0 = -(1/2) P(2T + V <= eps) - 2 B_eps ~ -1/(2 log^2(1/eps))."""
    G = lambda x: 1 / mp.log(1 / x) if 0 < x <= 1 / mp.e else (mp.mpf(1) if x > 1 / mp.e else mp.mpf(0))
    ok23, ok24, rows = True, True, []
    for k in (4, 8, 12, 30, 100, 300):
        eps = mp.mpf(10) ** -k
        # P(2T + V <= eps) = int g(t) G(eps - 2t), t = e^-y, g dt = dy / y^2
        P = mp.quad(lambda y: G(eps - 2 * mp.e ** -y) / y ** 2, [-mp.log(eps / 2), -mp.log(eps / 2) + 1, -mp.log(eps / 2) + 20, mp.inf])
        Qb = lambda y: 2 * mp.sqrt(min(y, mp.mpf(1) / 16))
        Be = mp.quad(lambda y: y ** -0.5 * (Qb(2 * y + eps) - Qb(2 * y)), [0, eps, (mp.mpf(1) / 16 - eps) / 2, mp.mpf(1) / 32, mp.mpf(1) / 16])
        tot = -P / 2 - 2 * Be
        ok23 = ok23 and 1 / (mp.log(4 / eps) * mp.log(2 / eps)) <= P <= 1 / (mp.log(2 / eps) * mp.log(1 / eps))
        ok24 = ok24 and 0 <= Be <= 4 * eps + eps / mp.sqrt(2) * mp.log(1 / (32 * eps))
        rows.append((k, tot * 2 * mp.log(1 / eps) ** 2))
    check("Theorem 2: (2.3) and (2.4) bounds", ok23 and ok24, f"(2.3) {ok23}, (2.4) {ok24}")
    check("(2.1) F_eps - F_0 ~ -1/(2 log^2(1/eps))", abs(rows[-1][1] + 1) < 0.01 and abs(rows[-1][1] + 1) < abs(rows[0][1] + 1),
          f"(F - F0) 2 log^2(1/eps): {[(k, mp.nstr(v, 6)) for k, v in rows]}")
    # the densities: p_r = 1 on |s| < 1/4, omega_r <= 24 (check omega for r = 1 from the mixture)
    # bump of p_1 on s = sqrt(1 - t), t = e^-z: p_1(s) ds = (1/2) g(t) dt / 2 per side, g(t) dt = dz / z^2
    mass = 2 * mp.mpf(1) / 4 + 2 * mp.quad(lambda z: 1 / (4 * z * z), [1, 10, mp.inf])
    bump = lambda z: abs(mp.sqrt(1 - mp.e ** -z) * mp.e ** z / (2 * z * z) - 1) / (1 - mp.e ** -z) * mp.e ** -z / (2 * mp.sqrt(1 - mp.e ** -z))
    om = 2 * (1 / (mp.mpf(1) / 4) - (1 / mp.sqrt(1 - 1 / mp.e) - 1) + mp.quad(bump, [1, 3, 10, 50, mp.inf]))
    check("Theorem 2 densities admissible", abs(mass - 1) < 1e-12 and om <= 24, f"mass {mp.nstr(mass, 12)}, omega_1 {mp.nstr(om, 8)}")


def T_two():
    """(6.6)-(6.7), (7.3): T_eps for m = 2."""
    third = mp.mpf(1) / 3
    c1 = 2 * S1.p0 / mp.sqrt(U1)
    c2 = 2 * S2.p0 / mp.sqrt(U2)
    p1pp = mp.diff(S1.p, 0, 2)
    for a1, a2 in ((mp.mpf(1), mp.mpf("-0.6")), (mp.mpf(1), mp.mpf(-1)), (mp.mpf("-0.8"), mp.mpf("1.7"))):
        sg = mp.sign(a1)
        bj = (abs(a2) / abs(a1)) ** third
        half = -2 * sg * c1 * c2 * J(bj ** 2)
        logc = sg * p1pp / (2 * U1 ** mp.mpf(1.5))
        # (6.7) constants: f_j(x) = (2/sqrt u) p(x/sqrt u); L_j = sqrt(u) beta / 2
        f1 = lambda x: 2 / mp.sqrt(U1) * S1.p(x / mp.sqrt(U1))
        f2 = lambda x: 2 / mp.sqrt(U2) * S2.p(x / mp.sqrt(U2))
        L1, L2 = mp.sqrt(U1) * S1.beta / 2, mp.sqrt(U2) * S2.beta / 2
        D1 = max(abs(mp.diff(f1, x, 2)) for x in mp.linspace(0, L1, 60)) / 2
        D2 = max(abs(mp.diff(f2, x, 2)) for x in mp.linspace(0, L2, 60)) / 2
        R = min(L1, L2 / (2 * bj))
        E2 = D2 * bj ** 3 / 3 + c2 * D1 * bj * R + 1 / R ** 3 + c1 * c2 * bj / R
        rs, rr, worst = [], [], 0
        for eps in EPSS:
            t = two(a1, a2, eps, coincident=True)
            rs.append(t - sg * c1 - half * mp.sqrt(eps))
            rr.append(rs[-1] - logc * eps * mp.log(1 / eps))
            bound = eps * (D1 * mp.asinh(R / mp.sqrt(eps)) + 1 / R ** 3 + c1 / (2 * R ** 2) + 2 * E2)
            worst = max(worst, abs(rs[-1]) / bound)
        tag = f"a=({mp.nstr(a1, 3)}, {mp.nstr(a2, 3)})"
        check(f"(6.6)-(6.7) sqrt(eps) term and bound, {tag}", worst <= 1, f"J(beta^2) = {mp.nstr(J(bj ** 2), 10)}; max |R|/bound {mp.nstr(worst, 4)}")
        # fit (T - c1 - sqrt-term)/eps = A' log(1/eps) + B' + sqrt(eps)(C' + C'' log(1/eps)) (the next order) over 1e-4..1e-12
        X = mp.matrix([[mp.log(1 / e), 1, mp.sqrt(e), mp.sqrt(e) * mp.log(1 / e)] for e in EPSS])
        y = mp.matrix([x / e for x, e in zip(rs, EPSS)])
        coef = mp.lu_solve(X.T * X, X.T * y)
        resid = max(abs(v) for v in (X * coef - y))
        af = coef[0]
        check(f"(7.3) eps log coefficient p1''(0)/(2 u1^3/2), {tag}", abs(af / logc - 1) < 1e-3,   # eps^3/2 log terms with coefficients ~300 limit the fit to ~1e-4
              f"fit (T - c1 - sqrt-term)/eps = A' log(1/eps) + B' + sqrt(eps)(C' + C'' log): A' = {mp.nstr(af, 9)} vs {mp.nstr(logc, 9)}, "
              f"B' = {mp.nstr(coef[1], 6)}, C' = {mp.nstr(coef[2], 6)}, max residual {mp.nstr(resid, 3)}")
    check("(6.2) J(1) = 1", abs(J(mp.mpf(1)) - 1) < 1e-25, f"{mp.nstr(J(mp.mpf(1)), 20)}")
    lam = mp.mpf("0.4")
    j61 = mp.quad(lambda t: mp.sqrt(max(lam * (1 + t * t) - 1, 0)) / (1 + t * t) ** mp.mpf(1.5), [0, mp.sqrt(1 / lam - 1), 10, mp.inf])
    check("(6.1) = (6.2)", abs(j61 - J(lam)) < 1e-20, f"{mp.nstr(j61, 15)} vs {mp.nstr(J(lam), 15)}")


def interaction_integrals():
    """(7.6)-(7.7): the universal pair integral = 2 Q_* (opposite or both negative), 0 (both positive)."""
    q1 = mp.quad(lambda v: -mp.expm1(-third_() * mp.log1p(v ** -3)), [0, 1, mp.inf])   # 1 - v/(1+v^3)^(1/3), stable at large v
    check("(7.7) int [1 - v/(1+v^3)^(1/3)] = Q_*", abs(q1 - QSTAR) < 1e-20, f"{mp.nstr(q1, 15)} vs {mp.nstr(QSTAR, 15)}")
    jm = mp.quad(lambda v: mp.expm1(-third_() * mp.log1p(-v ** -3)), [1, 2, mp.inf])
    check("(7.7) J_- = 1 - Q_*", abs(jm - (1 - QSTAR)) < 1e-15, f"{mp.nstr(jm, 15)} vs {mp.nstr(1 - QSTAR, 15)}")
    w = lambda y: abs(y) ** (-mp.mpf(4) / 3) / 3
    br = lambda y, z: mp.sign(1 + y + z) - mp.sign(1 + y) - mp.sign(1 + z) + 1
    # one positive (y > 0), one negative (z < 0): nonzero only for -1 - y < z < -1 -> 2
    opp = mp.quad(lambda y: w(y) * 2 * mp.quad(w, [-1 - y, -1]), [0, 1, mp.inf])
    # both negative
    def negneg(y):
        pts = sorted({-mp.inf, -1 - y if y > -1 else -mp.mpf(1), -mp.mpf(1), mp.mpf(0)} | ({-1 - y} if -1 - y < 0 else set()))
        pts = [p for p in pts if p <= 0]
        return w(y) * mp.quad(lambda z: w(z) * br(y, z), pts)
    nn = mp.quad(negneg, [-mp.inf, -2, -1, -mp.mpf("0.5"), 0])
    check("(7.6) pair integrals", abs(opp - 2 * QSTAR) < 1e-9 and abs(nn - 2 * QSTAR) < 1e-8,
          f"opposite {mp.nstr(opp, 12)}, both negative {mp.nstr(nn, 12)}, 2Q_* {mp.nstr(2 * QSTAR, 12)} (both positive: bracket = 0 identically)")


def third_():
    return mp.mpf(1) / 3


def three(a, eps):
    """F_eps for m = 3 by 2-D quadrature over (s1, s2); s3 in closed form. eps = 0 for F_0."""
    a1, a2, a3 = a

    def k(x2):
        return (eps + x2) ** mp.mpf(-1.5) if eps else x2 ** mp.mpf(-1.5)

    def given12(s1, s2):
        h = a1 * k(U1 * s1 * s1) + a2 * k(U2 * s2 * s2)
        if h * a3 > 0:
            return mp.sign(h)
        t = (abs(a3) / abs(h)) ** (mp.mpf(2) / 3) - eps     # a3 dominates when X3^2 < t
        pr = mass_x(S3, U3, mp.sqrt(t)) if t > 0 else mp.mpf(0)
        return mp.sign(h) * (1 - 2 * pr)

    def outer(s1):
        x1 = U1 * s1 * s1
        # zero of a1 K1 + a2 K2 in s2
        z = (abs(a2) / abs(a1)) ** (mp.mpf(2) / 3) * (eps + x1) - eps
        sig = mp.sqrt(max(eps, mp.mpf("1e-40")) / U2)
        pts = {mp.mpf(0), S2.beta} | {sig * 4 ** j for j in range(60) if sig * 4 ** j < S2.beta}
        if z > 0 and mp.sqrt(z / U2) < S2.beta:
            pts |= {mp.sqrt(z / U2) * f for f in (mp.mpf("0.9"), 1, mp.mpf("1.1"))}
        trim()
        return S1.p(s1) * 2 * mp.quad(lambda s2: S2.p(s2) * given12(s1, s2), sorted(p for p in pts if p <= S2.beta))

    sig = mp.sqrt(max(eps, mp.mpf("1e-40")) / U1)
    pts = sorted({mp.mpf(0), S1.beta} | {sig * 3 ** j for j in range(80) if sig * 3 ** j < S1.beta})
    return 2 * mp.quad(outer, pts)


def general_m():
    """Theorem 7 (5.2) and (5.5) for m = 3, by 2-D quadrature (dps 15)."""
    with mp.workdps(15):
        a = (mp.mpf(1), mp.mpf("-0.6"), mp.mpf("0.45"))
        ps = [(S1, U1), (S2, U2), (S3, U3)]
        cf = 0
        for i in range(3):
            for j in range(3):
                if a[i] > 0 > a[j]:
                    cf += 2 * ps[i][0].p0 * ps[j][0].p0 / mp.sqrt(ps[i][1] * ps[j][1]) * ((a[i] / abs(a[j])) ** third_() - (abs(a[j]) / a[i]) ** third_())
        f0 = three(a, 0)
        es = [mp.mpf(10) ** -k for k in (4, 6, 8, 10)]
        res = [(three(a, e) - f0) / e - cf * mp.log(1 / e) for e in es]
        rf, e0 = r_f(a, ps)
        check("(5.1)-(5.2) m = 3 pair coefficient: (F - F0)/eps - C_F log(1/eps) bounded", max(res) - min(res) < 0.05 * abs(cf) * mp.log(mp.mpf(10) ** 6),
              f"C_F = {mp.nstr(cf, 8)}; (F - F0)/eps - C_F log(1/eps) at 1e-4..1e-10: {[mp.nstr(x, 6) for x in res]}")
        check("(5.5) explicit remainder R_F", all(abs(x) <= rf for x, e in zip(res, es) if e <= e0), f"max |.|/R_F {mp.nstr(max(abs(x) for x in res) / rf, 4)}, R_F = {mp.nstr(rf, 6)}, eps_0 = {mp.nstr(e0, 4)}")


def r_f(a, ps):
    """(5.3)-(5.4) for spherical laws: g_i decreasing from gamma_i to 0, so M = V = max gamma_i."""
    n = len(a)
    r = [abs(x) ** third_() for x in a]
    gam = [2 * r[i] * S.p0 / mp.sqrt(u) for i, (S, u) in enumerate(ps)]
    g = lambda i, z: 2 * r[i] / mp.sqrt(ps[i][1]) * ps[i][0].p(r[i] * z / mp.sqrt(ps[i][1]))
    G = lambda i, z: ps[i][0].mass(r[i] * z / mp.sqrt(ps[i][1]))
    M = V = max(gam)
    A = max(mp.quad(lambda z: abs(g(i, z) - gam[i]) / z, [0, mp.mpf("0.5"), 1]) for i in range(n))
    D = max(abs(G(i, z) - gam[i] * z) / z ** 2 for i in range(n) for z in mp.linspace(mp.mpf("1e-3"), 1, 400))
    D0 = mp.mpf(4) / 3 * 2 ** (mp.mpf(5) / 3)
    N = n - 1
    qq = 1 / mp.mpf(2 * N)
    Cc = N * (N - 1) * M ** 2 * (N * qq ** (-mp.mpf(2) / 3) + 6 * mp.sqrt(D0) * qq ** (mp.mpf(1) / 6))
    E = max(Cc + 2 * N * D, 2 + 2 * N * M)
    W = 1 + M / 3 + 2 * V
    Js = M * (mp.mpf(1) / 4 + mp.log(1 + mp.sqrt(2)) / 2) + A / 2 + M
    t = [x ** -2 for x in r]
    lam = [sum(gam[j] for j in range(n) if a[j] * a[i] < 0) for i in range(n)]
    b = [(2 * M + V) * mp.sqrt(x) for x in t]
    Q = mp.fprod(1 + x for x in b) - 1 - sum(b)
    RF = Q + sum(t[i] * (2 * lam[i] * Js + E * W + gam[i] * lam[i] / 2 * abs(mp.log(t[i]))) for i in range(n))
    return RF, min(1, min(1 / x for x in t))


def interaction():
    """Lemma 6 (4.4), (7.4) and (7.9) for a = (1, -0.6, 0.45): with b2 < 0 < b3 the defect is exactly
    A(h, tau) = 2 Pr(1 + Y2 < 0 < 1 + Y2 + Y3) = 2 h int_0^vmax f2(h v) G3(h w(v)) dv, a 1-D integral."""
    a1, a2, a3 = mp.mpf(1), mp.mpf("-0.6"), mp.mpf("0.45")
    B2, B3 = abs(a2 / a1), a3 / a1
    f = lambda S, u, x: 2 / mp.sqrt(u) * S.p(x / mp.sqrt(u))
    G3 = lambda x: (lambda z: 3 * z / 2 - z ** 3 / 2)(min(x / (mp.sqrt(U3) * S3.beta), 1))   # d_k = 5: Pr(|z| < Z) = 3Z/2 - Z^3/2
    c = [2 * S.p0 / mp.sqrt(u) for S, u in ((S1, U1), (S2, U2), (S3, U3))]
    bt2, bt3 = B2 ** third_(), B3 ** third_()
    C2 = 2 * QSTAR * c[1] * c[2] * bt2 * bt3

    def calA(h, tau):
        v2max = B2 ** (mp.mpf(2) / 3) - tau
        if v2max <= 0:
            return mp.mpf(0)

        def inner(v):
            y2 = B2 / (tau + v * v) ** mp.mpf(1.5)
            if y2 <= 1:
                return mp.mpf(0)
            w2 = (B3 / (y2 - 1)) ** (mp.mpf(2) / 3) - tau
            return f(S2, U2, h * v) * G3(h * mp.sqrt(w2)) if w2 > 0 else mp.mpf(0)
        # w2 = 0 where y2 = 1 + B3 tau^(-3/2)
        vz = (B2 / (1 + B3 * tau ** mp.mpf(-1.5))) ** (mp.mpf(2) / 3) - tau if tau > 0 else mp.mpf(0)
        pts = sorted({mp.mpf(0), mp.sqrt(v2max)} | ({mp.sqrt(vz)} if vz > 0 else set()))
        trim()
        return 2 * h * mp.quad(inner, pts)

    # Lemma 6 constants for indices 2, 3: L_j = sqrt(u_j) beta_j / 2, M_j = sup f_j = c_j, A_j = max(M_j, 1/L_j)
    L2, L3 = mp.sqrt(U2) * S2.beta / 2, mp.sqrt(U3) * S3.beta / 2
    A2, A3 = max(c[1], 1 / L2), max(c[2], 1 / L3)
    q0, D0 = mp.mpf(1) / 4, mp.mpf(4) / 3 * 2 ** (mp.mpf(5) / 3)
    CA = 2 * 2 * q0 ** (-mp.mpf(2) / 3) * A2 * A3 * bt2 * bt3 + 6 * mp.sqrt(D0) * q0 ** (mp.mpf(1) / 6) * c[1] * bt2 * A3 * bt3
    worst, rat = 0, []
    for h in (mp.mpf("1e-1"), mp.mpf("1e-2"), mp.mpf("1e-3"), mp.mpf("1e-4"), mp.mpf("1e-6")):
        for tau in (0, mp.mpf("0.01"), mp.mpf("0.3")):
            if 2 ** third_() * max(bt2, bt3) * h <= min(L2, L3):
                worst = max(worst, abs(calA(h, tau)) / (CA * h * h))
        rat.append(calA(h, 0) / (C2 * h * h))
    check("Lemma 6 (4.4) |A(h, tau)| <= C_A h^2", worst <= 1, f"max |A|/(C_A h^2) {mp.nstr(worst, 4)}, C_A = {mp.nstr(CA, 6)}")
    check("(7.4) A(h, 0)/h^2 -> 2 Q_* S_2", abs(rat[-1] - 1) < 1e-6 and abs(rat[-2] - 1) < abs(rat[1] - 1),
          f"ratio at h = 1e-1..1e-6: {[mp.nstr(x, 10) for x in rat]}")
    # (7.9): V_eps = int k_delta f1 A(h, tau) dx, h = sqrt(eps + x^2), tau = eps/h^2; V/eps = A' log(1/eps) + B' + ...
    top = mp.sqrt(U1) * S1.beta
    es = [mp.mpf(10) ** -k for k in (8, 12, 16, 22, 30)]
    vs = []
    with mp.workdps(40):   # needs > log10(1/eps) digits: at 25, V/eps at 1e-30 is off by 0.7
        assert abs(G3(mp.mpf("0.3")) - S3.mass(mp.mpf("0.3") / mp.sqrt(U3))) < 1e-15
        for e in es:
            d = mp.sqrt(e)
            pts = sorted({mp.mpf(0), top} | {d * 10 ** j for j in range(0, 40) if d * 10 ** j < top})
            g = lambda x: e / (e + x * x) ** mp.mpf(1.5) * f(S1, U1, x) * calA(mp.sqrt(e + x * x), e / (e + x * x))
            vs.append(mp.quad(g, pts) / e)
    pred = c[0] * C2 / 2
    loc = [(v2 - v1) / mp.log(e1 / e2) for v1, v2, e1, e2 in zip(vs, vs[1:], es, es[1:])]
    check("(7.9) V_eps/(eps log(1/eps)) -> c1 Q_* S_2", all(abs(x / pred - 1) < 1e-3 for x in loc),
          f"local slopes of V/eps in log(1/eps) over 1e-8, 1e-12, 1e-16, 1e-22, 1e-30: {[mp.nstr(x, 7) for x in loc]} vs c1 Q_* S_2 = {mp.nstr(pred, 7)}")


def loglog():
    """Prop. 10: eps int_0^R x^2 / ((eps + x^2)^3/2 log(e/x)) = eps log log(1/eps) + O(eps)."""
    R = mp.mpf("0.5")
    vals = []
    for k in (4, 10, 30, 100, 300):
        eps = mp.mpf(10) ** -k
        sig = mp.sqrt(eps)
        pts = sorted({mp.mpf(0), R} | {sig * 10 ** j for j in range(400) if sig * 10 ** j < R})
        v = eps * mp.quad(lambda x: x * x / ((eps + x * x) ** mp.mpf(1.5) * mp.log(mp.e / x)), pts)
        vals.append((v - eps * mp.log(mp.log(1 / eps))) / eps)
    check("Prop. 10 eps log log(1/eps) + O(eps)", max(vals) - min(vals) < 1, f"(I - eps log log)/eps at 1e-4..1e-300: {[mp.nstr(x, 5) for x in vals]}")


def secant():
    v = 1 - math.log(2.5) / (6 * math.log(10))
    e1, e2 = 1e-4, 1e-10
    direct = (math.log(e2 * math.log(1 / e2)) - math.log(e1 * math.log(1 / e1))) / (math.log(e2) - math.log(e1))
    check("secant slope of eps log(1/eps), 1e-4..1e-10", abs(v - direct) < 1e-12 and abs(v - 0.9336766652) < 1e-9, f"{v:.10f}")


PARTS = (secant, threshold_identity_mc, two_kernel, T_two, interaction_integrals, interaction, counterexample, loglog, general_m)

if __name__ == "__main__":
    import sys
    for part in PARTS:
        if len(sys.argv) == 1 or part.__name__ in sys.argv[1:]:
            part()
    summary()
