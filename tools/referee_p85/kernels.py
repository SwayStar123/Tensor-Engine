"""P85 sections 5, 7-11: kernel expansions, identity-step coefficients, gate, curvature, counterexamples.

Run: python -m tools.referee_p85.kernels [section ...]. Every check prints PASS/FAIL against a stated prediction.
"""
import math
import sys

import mpmath as mp
import numpy as np
from scipy import integrate, interpolate, special, stats

from .common import EPSS, Angular, K, check, even_int, slope, summary

ZETA = 2 / (3 * mp.sqrt(3))
ETA = mp.mpf("0.5")


def psi(t):
    return t / (abs(t) + ETA)


def consts(a):
    """(8.1)-(8.4) constants for an Angular law."""
    al, c = a.alpha, a.c
    L = abs(al) * max(1, (mp.mpf(3) / 4) ** (al - 1))
    D = abs(al * (al - 1)) / 2 * max(1, (mp.mpf(3) / 4) ** (al - 2))
    D1 = 8 + 4 * c + c * D / 4 + abs(al) * c * (2 + 2 * mp.log(2))
    D2 = 3 * mp.pi * c * D / 8 + 25 * mp.sqrt(5) / 216 * (32 + c * (8 + 4 * abs(al)))
    E2 = mp.pi * c * L / 8 + 1 + c / 2
    return D1, D2, E2


def test_function_fact():
    """Section 7: the prompt's 'fact' fails for a non-smooth phi, and its log coefficient is (p phi)''(0), not p''(0)."""
    a = Angular(8, "0.7")
    u = mp.mpf("1.3")
    ratios = []
    for eps in map(mp.mpf, EPSS):
        v = even_int(lambda s: K(s, eps, u) * a.p(s) * min(abs(s), 1), eps, u, a.beta)
        ratios.append(v / (2 * a.p0 * mp.sqrt(eps) / u))
    check("sec 7: phi = min(|s|,1) gives 2 p0 sqrt(eps)/u, not O(eps log)", abs(ratios[-1] - 1) < 1e-3,
          f"ratio to 2p0 sqrt(eps)/u: {mp.nstr(ratios[0], 6)} (1e-4) .. {mp.nstr(ratios[-1], 8)} (1e-10)")
    # smooth phi = cos(3 s): residual / eps must stay bounded with (p phi)''(0), drift like log with p''(0)
    p2 = -2 * a.alpha * a.c / a.beta ** 3
    good, bad = [], []
    for eps in map(mp.mpf, (1e-6, 1e-8, 1e-10, 1e-12)):
        v = even_int(lambda s: K(s, eps, u) * a.p(s) * mp.cos(3 * s), eps, u, a.beta)
        base = v - 2 * a.p0 / mp.sqrt(u)
        good.append((base - (p2 - 9 * a.p0) / (2 * u ** 1.5) * eps * mp.log(1 / eps)) / eps)
        bad.append((base - p2 / (2 * u ** 1.5) * eps * mp.log(1 / eps)) / eps)
    check("sec 7: log coefficient is (p phi)''(0)", abs(good[-1] - good[-2]) < 0.02 * abs(bad[-1] - bad[-2]),
          f"(residual/eps) change 1e-10 -> 1e-12: with (p phi)'' {mp.nstr(good[-1] - good[-2], 4)}, with p'' {mp.nstr(bad[-1] - bad[-2], 4)}")


def kernel_expansions():
    """(8.6) I_1, (8.7)-(8.9) I_2, (8.21)-(8.22) unequal radii."""
    for d in (2, 3, 5, 8):
        for beta, u in ((mp.mpf("0.7"), mp.mpf("1.3")), (mp.mpf("0.3"), mp.mpf("0.4"))):
            a = Angular(d, beta)
            D1, D2, E2 = consts(a)
            w = u * beta ** 2
            A, B = 2 * a.c / mp.sqrt(w), -a.alpha * a.c * w ** -1.5
            Q = w ** -1.5 * (D1 + 2 * abs(a.alpha) * a.c * abs(mp.log(w)))
            r1, r2, r9, ord1, ord2 = [], [], [], [], []
            for eps in map(mp.mpf, (1e-1, 1e-2) + EPSS):
                I1 = even_int(lambda s: a.p(s) * K(s, eps, u), eps, u, beta)
                I2 = even_int(lambda s: a.p(s) * K(s, eps, u) ** 2, eps, u, beta)
                e1 = I1 - A - eps * mp.log(1 / eps) * B
                e2 = I2 - 3 * mp.pi * a.c / (8 * mp.sqrt(w)) / mp.sqrt(eps) + a.alpha * a.c * mp.pi / (8 * w ** 1.5) * mp.sqrt(eps)
                e9 = I2 - 3 * mp.pi * a.c / (8 * mp.sqrt(w)) / mp.sqrt(eps)
                r1.append(abs(e1) / (eps * Q))
                r2.append(abs(e2) / (D2 * eps ** 1.5 * w ** -2.5))
                r9.append(abs(e9) / (E2 * mp.sqrt(eps) * w ** -1.5))
                ord1.append(e1)
                ord2.append(e2)
            tag = f"d={d} beta={beta} u={u}"
            check(f"(8.6) I_1 bound {tag}", max(r1) <= 1, f"max |r1|/(eps Q) {mp.nstr(max(r1), 4)}; r1 slope {slope(EPSS, ord1[2:]):.3f}")
            check(f"(8.8)-(8.9) I_2 bounds {tag}", max(r2) <= 1 and max(r9) <= 1,
                  f"max |r2|/bound {mp.nstr(max(r2), 4)}, max (8.9) ratio {mp.nstr(max(r9), 4)}; r2 slope {slope(EPSS, ord2[2:]):.3f}")
    a = Angular(8, "0.7")
    _, D2, _ = consts(a)
    for uh, u1 in ((mp.mpf("0.6"), mp.mpf("1.3")), (mp.mpf("2.0"), mp.mpf("0.5"))):
        J0 = mp.quad(lambda t: 1 / ((1 + uh * t * t) ** 1.5 * (1 + u1 * t * t) ** 1.5), [-mp.inf, 0, mp.inf])
        J2 = mp.quad(lambda t: t * t / ((1 + uh * t * t) ** 1.5 * (1 + u1 * t * t) ** 1.5), [-mp.inf, 0, mp.inf])
        rat = []
        for eps in map(mp.mpf, EPSS):
            v = even_int(lambda s: a.p(s) * K(s, eps, uh) * K(s, eps, u1), eps, min(uh, u1), a.beta)
            r = v - (a.c / a.beta * J0 / mp.sqrt(eps) - mp.sqrt(eps) * a.alpha * a.c / a.beta ** 3 * J2)
            rat.append(abs(r) / (D2 * eps ** 1.5 * a.beta ** -5 * min(uh, u1) ** -2.5))
        check(f"(8.21)-(8.22) U_H={uh} U_1={u1}", max(rat) <= 1, f"max |R|/bound {mp.nstr(max(rat), 4)}")


def gate():
    """(9.1) exact zero; (9.2)-(9.3) coincident gate with the gate derivative in training; (10.23)-(10.26)."""
    u, Z, B = mp.mpf("1.3"), mp.mpf("1.7"), mp.mpf("-0.25")
    a8 = Angular(8, "0.7")
    gam = 1 - a8.beta
    eps = mp.mpf("1e-6")
    odd = mp.quad(lambda s: a8.p(s) * s * gam * K(s, eps, u) * mp.sign(B + Z * K(s, eps, u)), [-a8.beta, -0.01, 0, 0.01, a8.beta])
    check("(9.1) held-only gate derivative: exact zero", abs(odd) < 1e-20, f"integral {mp.nstr(odd, 3)}")
    g = lambda x: x / (1 + x * x) ** 1.5
    for name, f in (("sign", mp.sign), ("damped", psi), ("id", lambda t: t)):
        # sign needs |B| below the largest training perturbation |Z| gam max|g| / sqrt(u) for a nonzero coefficient
        B = mp.mpf("-0.05") if name == "sign" else mp.mpf("-0.25")
        for d in (8, 3):
            a = Angular(d, "0.7")
            # sign switches where g(x) = y: one root on each side of argmax g = 1/sqrt(2), for x of the sign of y
            y = -B * mp.sqrt(u) / (Z * gam)
            xm = 1 / mp.sqrt(2)
            roots = [mp.sign(y) * mp.findroot(lambda x: g(x) - abs(y), x0, solver="bisect") for x0 in ((mp.mpf(0), xm), (xm, mp.mpf(1e6)))] \
                if abs(y) < g(xm) else []
            coef = gam * a.p0 / u * mp.quad(lambda x: g(x) * f(B + Z * gam / mp.sqrt(u) * g(x)), sorted(set([-mp.inf, -1, 0, 1, mp.inf] + roots)))
            res, rat = [], []
            for eps in map(mp.mpf, EPSS):
                br = _brk(eps, u, a.beta)
                kinks = [mp.sqrt(eps / u) * x for x in roots]
                v = mp.quad(lambda s: a.p(s) * gam * s * K(s, eps, u) * f(B + Z * gam * s * K(s, eps, u)),
                            sorted(set([-a.beta] + [-x for x in br] + br + [a.beta] + kinks)))
                r = v - mp.sqrt(eps) * coef
                res.append(r)
                rat.append(abs(r) / (gam * a.omega() * eps / u ** 1.5))
            check(f"(9.2)-(9.3) gate {name} d={d}", max(rat) <= 1 and coef != 0,
                  f"coefficient {mp.nstr(coef, 6)}; max |R|/bound {mp.nstr(max(rat), 4)}; R slope {slope(EPSS, res):.3f}")
    for d in (8, 3, 2):
        a = Angular(d, "0.7")
        _, _, _ = consts(a)
        L = abs(a.alpha) * max(1, (mp.mpf(3) / 4) ** (a.alpha - 1))
        D = abs(a.alpha * (a.alpha - 1)) / 2 * max(1, (mp.mpf(3) / 4) ** (a.alpha - 2))
        Dg = a.c * D + 16 + a.c * (mp.mpf(16) / 3 + 4 * abs(a.alpha))
        rat = []
        for eps in map(mp.mpf, EPSS):
            v = even_int(lambda s: a.p(s) * s * s * K(s, eps, u) ** 2, eps, u, a.beta)
            r = v - (mp.pi * a.c / (8 * a.beta * u ** 1.5) * mp.sqrt(eps) - 3 * mp.pi * a.alpha * a.c / (8 * a.beta ** 3 * u ** 2.5) * eps ** 1.5)
            rat.append(abs(r) / (Dg * eps ** 2 / (a.beta ** 4 * u ** 3)))
        check(f"(10.23)-(10.24) d={d}", max(rat) <= 1, f"max |R|/bound {mp.nstr(max(rat), 4)}")
    for d in (8, 3):
        a = Angular(d, "0.7")
        coef = gam ** 2 * a.p0 / u ** 1.5 * mp.quad(lambda x: g(x) ** 2 * psi(B + Z * gam / mp.sqrt(u) * g(x)) ** 2, [-mp.inf, -1, 0, 1, mp.inf])
        rat = []
        for eps in map(mp.mpf, EPSS):
            v = 2 * mp.quad(lambda s: a.p(s) * gam ** 2 * s * s * K(s, eps, u) ** 2 * (psi(B + Z * gam * s * K(s, eps, u)) ** 2 + psi(B - Z * gam * s * K(s, eps, u)) ** 2) / 2,
                            _brk(eps, u, a.beta) + [a.beta])
            rat.append(abs(v - mp.sqrt(eps) * coef) / (4 * gam ** 2 * a.omega() / (27 * u * u) * eps))
        check(f"(10.25)-(10.26) damped d={d}", max(rat) <= 1, f"max |R|/bound {mp.nstr(max(rat), 4)}")


def _brk(eps, u, top):
    sig = mp.sqrt(eps / u)
    out, x = [mp.mpf(0)], sig
    while x < top:
        out.append(x)
        x *= 4
    return out


def r_fun(a, b):
    """r(t) = t^2 [psi(b + a t)^2 - 1] + (2 eta/|a|) t, in the cancellation-free form of (10.14) for y = |a| t > 2(|b| + eta)."""
    la, bs = abs(a), mp.sign(a) * b
    e = bs + ETA

    def r(t):
        y = la * t
        if y > 2 * (abs(b) + ETA):
            if y == mp.inf:
                return (2 * ETA * e + ETA ** 2) / la ** 2
            return (2 * ETA * e * y / (y + e) + ETA ** 2 * y * y / (y + e) ** 2) / la ** 2
        return t * t * (psi(b + a * t) ** 2 - 1) + 2 * ETA / la * t
    return r


def curvature():
    """(10.4) psi^2 identity, (10.12)-(10.13) and (10.17) coincident damped curvature, (10.18)-(10.21)."""
    for t in (mp.mpf("-1.3"), mp.mpf("0.2")):
        # E[sign(t+N-) - sign(t+N+)] = -2 Pr(N- < -t < N+) = -4 F(-t)(1 - F(-t)), F the CDF of N
        F = mp.mpf(1) / 2 + (-t) / (2 * (ETA + abs(t)))
        check(f"(10.4) t={t}", abs(1 - 4 * F * (1 - F) - psi(t) ** 2) < 1e-25, f"{mp.nstr(1 - 4 * F * (1 - F), 15)} vs {mp.nstr(psi(t) ** 2, 15)}")
    third = mp.mpf(1) / 3
    for a_ in (mp.mpf("0.9"), mp.mpf("-2.5")):
        r = r_fun(a_, mp.mpf(0))
        I = mp.quad(lambda x: r(abs(x) ** -3) if x else r(mp.inf), [-mp.inf, -1, 0, 1, mp.inf])
        check(f"(10.17) I(a,0) a={a_}", abs(I / (32 * mp.pi / (9 * mp.sqrt(3)) * (ETA / abs(a_)) ** (5 * third)) - 1) < 1e-10,
              f"{mp.nstr(I, 12)} vs {mp.nstr(32 * mp.pi / (9 * mp.sqrt(3)) * (ETA / abs(a_)) ** (5 * third), 12)}")
    u = mp.mpf("1.3")
    for d in (8, 3):
        ang = Angular(d, "0.7")
        for a_, b in ((mp.mpf("0.9"), mp.mpf("0")), (mp.mpf("1.5"), mp.mpf("-0.4")), (mp.mpf("-0.6"), mp.mpf("-0.8"))):
            k = 2 * ETA / abs(a_)
            q = lambda z: psi(z) ** 2
            r = r_fun(a_, b)
            I = mp.quad(lambda x: r(abs(x) ** -3) if x else r(mp.inf), sorted([-mp.inf, -1, 0, 1, mp.inf] + ([-abs(b / a_) ** -third, abs(b / a_) ** -third] if b else [])))
            H = abs(b) + ETA
            la = abs(a_)
            M = 8 * H * H / la ** 2
            L = (6 * H + 32 * H * H / (27 * ETA)) / la
            Ds = (24 * H ** 3 + 128 * H ** 4 / (27 * ETA)) / la ** 3
            res, rat = [], []
            for eps in map(mp.mpf, EPSS):
                kink = []
                if a_ * b < 0:
                    x = mp.cbrt(eps) * abs(b / a_) ** (2 * third)
                    if x < 1:
                        kink = [mp.cbrt(eps) / mp.sqrt(u) * abs(a_ / b) ** third * mp.sqrt(1 - x)]
                Q = even_int(lambda s: ang.p(s) * K(s, eps, u) ** 2 * q(b + a_ * K(s, eps, u)), eps, u, ang.beta, kink)
                I1 = even_int(lambda s: ang.p(s) * K(s, eps, u), eps, u, ang.beta)
                I2 = even_int(lambda s: ang.p(s) * K(s, eps, u) ** 2, eps, u, ang.beta)
                R = Q - (I2 - k * I1 + ang.p0 / mp.sqrt(u) * mp.cbrt(eps) * I)
                res.append(R)
                rat.append(abs(R) / (eps ** (2 * third) * (ang.p0 / mp.sqrt(u) * (3 * mp.sqrt(2) * Ds + 3 * L / 4) + ang.omega() * M ** third * L ** (2 * third) / u)))
            check(f"(10.12)-(10.13) d={d} a={a_} b={b}", max(rat) <= 1,
                  f"max |R|/bound {mp.nstr(max(rat), 4)}; R slope {slope(EPSS, res):.3f}; eps^(1/3) term at 1e-6 {mp.nstr(ang.p0 / mp.sqrt(u) * mp.mpf('0.01') * I, 4)}")
    c0 = mp.sqrt(2 / mp.pi)
    fold = lambda g: 2 * mp.quad(lambda x: g(x) * mp.npdf(x), [0, 1, 5, mp.inf])
    w0, w2 = 0, 0
    for de in (mp.mpf(10) ** -k for k in range(0, 8)):
        F0 = fold(lambda x: x * x / (x + de) ** 2)
        F2 = fold(lambda x: x ** 4 / (x + de) ** 2)
        w0 = max(w0, abs(F0 - 1 + 2 * c0 * de * mp.log(1 / de)) / ((2 + mp.mpf(7) / 2 * c0) * de))
        e2 = F2 - 1 + 2 * c0 * de
        w2 = max(w2, e2 / (3 * de * de)) if e2 >= 0 else mp.inf
    check("(10.19)-(10.20) folded-normal bounds", w0 <= 1 and w2 <= 1, f"max ratios {mp.nstr(w0, 4)}, {mp.nstr(w2, 4)}")
    for eps in map(mp.mpf, (1e-4, 1e-8)):
        v = 2 * mp.quad(lambda s: K(s, eps, u) * mp.log(K(s, eps, u)), _brk(eps, u, 10) + [mp.inf])
        pred = (mp.log(1 / eps) + 6 * mp.log(2) - 6) / mp.sqrt(u)
        check(f"(10.21) eps={mp.nstr(eps, 2)}", abs(v - pred) < 1e-15, f"{mp.nstr(v, 15)} vs {mp.nstr(pred, 15)}")


def counterexample_51():
    """(5.1)-(5.2): sign descent with ell_1 = ell': E(eps + beta^2 U)^-1/2 expansion; first correction order 1."""
    b0, dv, sv = mp.mpf("0.6"), 8, mp.mpf(1)
    nu, lam = mp.mpf(dv) / 2, dv / (2 * sv ** 2)
    EU = lambda q: lam ** q * mp.gamma(nu - q) / mp.gamma(nu)
    Eg = lambda f: mp.quad(lambda x: f(x) * lam ** nu / mp.gamma(nu) * x ** (nu - 1) * mp.exp(-lam * x), [0, 1, 5, mp.inf])
    m0 = EU(0.5) / b0
    res, rat = [], []
    for eps in map(mp.mpf, (1e-2, 1e-3) + EPSS[:4]):
        m = Eg(lambda x: (eps + b0 * b0 * x) ** -0.5)
        r = m - (m0 - eps * EU(1.5) / (2 * b0 ** 3))
        res.append(m - m0)
        rat.append(abs(r) / (mp.mpf(3) / 8 * EU(2.5) / b0 ** 5 * eps ** 2))
    sl = slope((1e-2, 1e-3) + EPSS[:4], res)
    check("(5.1)-(5.2) Taylor and remainder", max(rat) <= 1 and abs(sl - 1) < 0.01, f"max |R|/bound {mp.nstr(max(rat), 4)}; slope of mu_eps - mu_0 {sl:.4f}")


def counterexample_52():
    """(5.4)-(5.6): d_1 = tanh X correlated with C = (X, Y): coincident sign correction of order eps^(1/4)."""
    beta, dv = 0.7, 6
    lam = dv / 2.0           # sigma_v = 1
    phi = stats.norm.pdf
    Hf = lambda z: 2 * integrate.quad(lambda y: y * math.tanh(y) * phi(y), z, np.inf, epsabs=0, epsrel=1e-12)[0]
    kappa = Hf(0.0)
    zs = np.concatenate([[0], np.geomspace(1e-8, 40, 800)])
    Hz = np.array([Hf(z) for z in zs])
    Hi = interpolate.PchipInterpolator(zs, Hz)
    H = lambda z: float(Hi(z)) if z < 40 else 0.0

    def G(t):  # E_X H(X tanh X t)
        x0 = 1 / math.sqrt(t)
        pts = sorted({x0 * f for f in (0.1, 1, 10) if x0 * f < 30})
        return 2 * integrate.quad(lambda x: phi(x) * H(x * math.tanh(x) * t), 0, 30, points=pts, limit=400, epsabs=0, epsrel=1e-10)[0]
    ts = np.geomspace(1e-3, 1e7, 500)
    Gi = interpolate.PchipInterpolator(np.log(ts), np.log([G(t) for t in ts]))
    Gf = lambda t: math.exp(float(Gi(math.log(t)))) if t > 1e-3 else kappa
    gam = stats.gamma(dv / 2, scale=1 / lam)
    us, uw = special.roots_genlaguerre(60, dv / 2 - 1)
    uw = uw / uw.sum()
    us = us / lam
    p0 = 1 / (2 * beta)
    eu = lambda q: lam ** q * special.gamma(dv / 2 - q) / special.gamma(dv / 2)
    vals, lo, hi = [], [], []
    epss = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
    for eps in epss:
        tot = 0.0
        for u, wgt in zip(us, uw):
            sig = math.sqrt(eps / u)
            pts = [sig * f for f in (0.1, 1, 10, 100, 1000) if sig * f < beta]
            inner = integrate.quad(lambda s: eps / (eps + u * s * s) ** 1.5 * Gf(eps / (eps + u * s * s) ** 1.5), 0, beta, points=pts, limit=400, epsabs=0, epsrel=1e-9)[0] / beta
            mdiff = 1 / (beta * math.sqrt(u)) - 1 / math.sqrt(eps + beta * beta * u)
            tot += wgt * (kappa * mdiff + inner)
        vals.append(tot)
        lo.append(4 * p0 * phi(1) * H(1) / (3 * math.sqrt(3)) * (gam.cdf(2) - gam.cdf(1)) * eps ** 0.25)
        D0 = 8 ** 0.25 * special.gamma(0.25) / (2 * math.pi) + math.sqrt(2 / math.pi)
        J12 = math.sqrt(math.pi) * special.gamma(0.25) / special.gamma(0.75)
        hi.append(D0 * p0 * J12 * eu(0.5) * eps ** 0.25 + kappa / (2 * beta ** 3) * eu(1.5) * eps)
    sl = slope(epss[3:], vals[3:])
    check("(5.5)-(5.6) eps^(1/4) bracket", all(l <= v <= h for l, v, h in zip(lo, vals, hi)),
          f"mu_0 - mu_eps / eps^(1/4): {vals[0] / epss[0] ** 0.25:.4f} .. {vals[-1] / epss[-1] ** 0.25:.4f}; lower/upper coefficient {lo[-1] / epss[-1] ** 0.25:.4f}, {(hi[-1] - kappa / (2 * beta ** 3) * eu(1.5) * epss[-1]) / epss[-1] ** 0.25:.4f}")
    check("(5.5)-(5.6) order 1/4 (not 1/3)", abs(sl - 0.25) < 0.02, f"fitted slope over 1e-7..1e-10 {sl:.4f}")


def low_dim():
    """(11.1) d_k = 1; (11.3)-(11.4) d_v = 1 log divergence; (11.5)-(11.6) gate curvature at d_v = 1, 2."""
    beta, u = mp.mpf("0.7"), mp.mpf("1.3")
    rat = []
    for eps in map(mp.mpf, (1e-2,) + EPSS[:3]):
        k1 = K(beta, eps, u)
        r = k1 - (eps * u ** -1.5 * beta ** -3 - mp.mpf(3) / 2 * eps ** 2 * u ** -2.5 * beta ** -5)
        k2 = k1 ** 2 - (eps ** 2 * u ** -3 * beta ** -6 - 3 * eps ** 3 * u ** -4 * beta ** -8)
        rat.append(max(abs(r) / (mp.mpf(15) / 8 * eps ** 3 * u ** -3.5 * beta ** -7), abs(k2) / (6 * eps ** 4 * u ** -5 * beta ** -10)))
    check("(11.1)-(11.2) d_k = 1", max(rat) <= 1, f"max |R|/bound {mp.nstr(max(rat), 4)}")
    a = Angular(8, beta)
    sv = mp.mpf(1)
    for dv in (1, 2):
        nu, lam = mp.mpf(dv) / 2, dv / (2 * sv * sv)
        fU = lambda x: lam ** nu / mp.gamma(nu) * x ** (nu - 1) * mp.exp(-lam * x)
        vals = []
        for eps in map(mp.mpf, (1e-6, 1e-8, 1e-10)):
            # E_U E_s s^2 K^2 (gate curvature without (1-beta)^2, beta fixed): inner over s, outer over U
            inner = lambda x: even_int(lambda s: a.p(s) * s * s * K(s, eps, x) ** 2, eps, x, beta)
            vals.append(mp.quad(lambda x: fU(x) * inner(x), [0, eps, eps * 1e3, 1e-3, 1, 10, mp.inf]))
        if dv == 2:
            pred = 1 / (2 * sv ** 2)
            check("(11.6) d_v = 2 gate curvature tends to a constant", abs(vals[-1] / pred - 1) < 0.01, f"E s^2 K^2: {[mp.nstr(v, 6) for v in vals]} -> {mp.nstr(pred, 6)}")
        else:
            EabsS = beta * 2 * a.c / (8 - 1)
            pred = 3 * mp.sqrt(mp.pi) / (8 * mp.sqrt(2) * sv) * EabsS
            sc = [v * mp.sqrt(e) for v, e in zip(vals, (1e-6, 1e-8, 1e-10))]
            check("(11.5) d_v = 1 gate curvature diverges like eps^(-1/2)", abs(sc[-1] / pred - 1) < 0.01, f"sqrt(eps) E s^2 K^2: {[mp.nstr(v, 6) for v in sc]} -> {mp.nstr(pred, 6)}")
    # (11.3): d_v = 1, beta fixed (tau = 0): E_U I_1 vs A_1 c_U log(1/eps)
    nu, lam = mp.mpf(1) / 2, mp.mpf(1) / 2
    cU = mp.sqrt(lam) / mp.gamma(nu)
    A1 = 2 * a.c / beta
    E1 = ZETA * a.omega() * beta ** 2 / beta ** 2
    fU = lambda x: lam ** nu / mp.gamma(nu) * x ** (nu - 1) * mp.exp(-lam * x)
    rat = []
    for eps in map(mp.mpf, (1e-4, 1e-6, 1e-8)):
        inner = lambda x: even_int(lambda s: a.p(s) * K(s, eps, x), eps, x, beta)
        v = mp.quad(lambda x: fU(x) * inner(x), [0, eps * 1e-3, eps, eps * 1e3, 1e-3, 1, 10, mp.inf])
        rat.append(abs(v - A1 * cU * mp.log(1 / eps)) / (cU * (2 + 2 * ZETA * a.omega() + A1 * (lam + mp.exp(-lam) / lam))))
    check("(11.3) d_v = 1 log divergence of the bounded-step gain", max(rat) <= 1, f"max |err|/bound {mp.nstr(max(rat), 4)}")


SECTIONS = [test_function_fact, kernel_expansions, gate, curvature, counterexample_51, counterexample_52, low_dim]

if __name__ == "__main__":
    for f in SECTIONS:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()
    summary()
