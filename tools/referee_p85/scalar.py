"""P85 scalar boundary layers (sections 2, 3, 4.1, 4.3, 6): exact 1-D/2-D quadrature against the expansions and bounds.

Run: python -m tools.referee_p85.scalar. Every check prints PASS/FAIL against a stated prediction.
"""
import mpmath as mp

from .common import EPSS, Angular, K, check, even_int, slope, summary

ZETA = 2 / (3 * mp.sqrt(3))
U = mp.mpf("1.3")
ETA = mp.mpf("0.5")   # damped Adam's eps_A


def omega_table():
    """(2.1): omega(f_d) = int |f_d - c| / x^2 = d - 2 (d >= 3), 4/pi (d = 2)."""
    for d in (2, 3, 4, 5, 8, 16):
        a = Angular(d, 1)
        inner = 2 * mp.quad(lambda x: abs(a.p(x) - a.c) / x ** 2, [0, mp.mpf(1) / 2, 1])
        val = inner + 2 * a.c   # exterior: int_{|x|>1} c / x^2 = 2c
        check(f"(2.1) omega d={d}", abs(val - a.omega()) < 1e-12, f"quad {mp.nstr(val, 12)} vs {mp.nstr(a.omega(), 12)}")


def concentration():
    """(2.2): Pr(|s| <= R) <= 2 P_beta R, P_beta = max(1, c max(1, (3/4)^alpha)) / beta."""
    worst = 0
    for d in (2, 3, 4, 8):
        for beta in (0.2, 0.7, 1):
            a = Angular(d, beta)
            pb = max(1, a.c * max(1, mp.mpf(3) / 4 ** 0 * (mp.mpf(3) / 4) ** a.alpha / (mp.mpf(3) / 4) ** 0)) / a.beta
            pb = max(mp.mpf(1), a.c * max(mp.mpf(1), (mp.mpf(3) / 4) ** a.alpha)) / a.beta
            for r in mp.linspace(1e-4, 1.2, 60):
                worst = max(worst, a.mass(r) / (2 * pb * r))
    check("(2.2) concentration bound", worst <= 1, f"max Pr / bound = {mp.nstr(worst, 6)}")


def density_replacement():
    """(2.3): sup s^2 K = zeta sqrt(eps)/u, and |int (p - p0) K F| <= zeta omega sqrt(eps)/u for F = sign(s - 0.3 beta)."""
    eps = mp.mpf("1e-6")
    sup = max(s * s * K(s, eps, U) for s in mp.linspace(1e-5, 3e-3, 20001))
    check("(2.3) sup s^2 K", abs(sup / (ZETA * mp.sqrt(eps) / U) - 1) < 1e-6, f"ratio {mp.nstr(sup / (ZETA * mp.sqrt(eps) / U), 10)}")
    for d in (2, 3, 8):
        a = Angular(d, 0.7)
        f = lambda s: (a.p(s) - a.p0) * K(s, eps, U) * mp.sign(s - mp.mpf("0.2"))
        lhs = abs(even_int(f, eps, U, 1, (mp.mpf("0.2"), a.beta)) + 2 * mp.quad(lambda s: -a.p0 * K(s, eps, U), [1, mp.inf]))
        bound = ZETA * a.omega() * mp.sqrt(eps) / U
        check(f"(2.3) replacement d={d}", lhs <= bound, f"|err| {mp.nstr(lhs, 5)} <= {mp.nstr(bound, 5)}")


def R_eps(eps, a, b, u):
    """(3.4): exact half-width of {K > |b/a|}."""
    h = mp.cbrt(eps)
    x = abs(a / b) ** (mp.mpf(2) / 3) - h
    return h / mp.sqrt(u) * mp.sqrt(x) if x > 0 else mp.mpf(0)


def J_i(b, a, u):
    return 4 * mp.sign(a) / mp.sqrt(u) * abs(a / b) ** (mp.mpf(1) / 3) if a * b < 0 else mp.mpf(0)


def J_c(b, a, u):
    return -2 * mp.sign(a) / mp.sqrt(u) * abs(b / a) ** (mp.mpf(2) / 3) if a * b < 0 else mp.mpf(0)


def F_sign(ang, eps, b, a, u):
    """E_s sign(b + a K(s)), exact via the threshold radius and the beta-function CDF."""
    if a * b > 0:
        return mp.sign(b)
    return mp.sign(b) + 2 * mp.sign(a) * ang.mass(R_eps(eps, a, b, u))


def T_sign(ang, eps, b, a, u):
    """int p K sign(b + a K): quadrature with the threshold as a breakpoint."""
    r = R_eps(eps, a, b, u) if a * b < 0 else None
    f = lambda s: ang.p(s) * K(s, eps, u) * (mp.sign(b + a * K(s, eps, u)))
    return even_int(f, eps, u, ang.beta, (r,) if r else ())


def scalar_sign():
    """(3.1)-(3.3) independent and (3.7)-(3.9) coincident, sign; d_k = 8 and d_k = 2, several (a, b)."""
    for d in (8, 2):
        ang = Angular(d, "0.7")
        for a, b in ((mp.mpf("1.5"), mp.mpf("-0.4")), (mp.mpf("-0.3"), mp.mpf("2.0")), (mp.mpf("0.8"), mp.mpf("0.5"))):
            h3 = lambda e: mp.cbrt(e)
            ri, rc, bi, bc = [], [], [], []
            for eps in map(mp.mpf, EPSS):
                h = h3(eps)
                ri.append(F_sign(ang, eps, b, a, U) - mp.sign(b) - h * ang.p0 * J_i(b, a, U))
                bi.append(h * h * (a * b < 0) * (4 * ang.p0 / mp.sqrt(U) * abs(b / a) ** (mp.mpf(1) / 3)
                                                 + 2 * ang.omega() / U * abs(a / b) ** (mp.mpf(2) / 3)))
                rc.append(T_sign(ang, eps, b, a, U) - 2 * ang.p0 / mp.sqrt(U) * mp.sign(a) - h * ang.p0 * J_c(b, a, U))
                bc.append(min(ZETA * ang.omega() * mp.sqrt(eps) / U
                              + 2 * ang.p0 / mp.sqrt(U) * eps ** (q / 2) * abs(b / a) ** q * (a * b < 0)
                              for q in (mp.mpf(2) / 3, mp.mpf(5) / 6, 1, mp.mpf(4) / 3)))
            tag = f"d={d} a={a} b={b}"
            check(f"(3.3) indep remainder bound {tag}", all(abs(r) <= B for r, B in zip(ri, bi)),
                  f"max |R|/bound {mp.nstr(max(abs(r) / B if B else abs(r) for r, B in zip(ri, bi)), 4)}")
            check(f"(3.9) coinc remainder bound {tag}", all(abs(r) <= B for r, B in zip(rc, bc)),
                  f"max |R|/bound {mp.nstr(max(abs(r) / B for r, B in zip(rc, bc)), 4)}")
            if a * b < 0:
                # leading correction measured vs predicted, and the remainder's order (2/3 for d=8: h^2; d=2: eps^(1/2) density)
                lead_i = [(F_sign(ang, mp.mpf(e), b, a, U) - mp.sign(b)) / (mp.cbrt(e) * ang.p0 * J_i(b, a, U)) for e in (EPSS[0], EPSS[-1])]
                check(f"(3.2) J_i coefficient {tag}", abs(lead_i[1] - 1) < 2e-3 and abs(lead_i[1] - 1) < abs(lead_i[0] - 1),
                      f"measured/predicted {mp.nstr(lead_i[0], 8)} (1e-4), {mp.nstr(lead_i[1], 8)} (1e-10)")
                lead_c = [(T_sign(ang, mp.mpf(e), b, a, U) - 2 * ang.p0 / mp.sqrt(U) * mp.sign(a)) / (mp.cbrt(e) * ang.p0 * J_c(b, a, U))
                          for e in (EPSS[0], EPSS[-1])]
                check(f"(3.8) J_c coefficient {tag}", abs(lead_c[1] - 1) < 2e-2 and abs(lead_c[1] - 1) < abs(lead_c[0] - 1),
                      f"measured/predicted {mp.nstr(lead_c[0], 8)} (1e-4), {mp.nstr(lead_c[1], 8)} (1e-10)")
                sl = slope(EPSS, ri)
                check(f"indep remainder order {tag}", abs(sl - 2 / 3) < 0.05, f"slope {sl:.4f} (h^2 -> 2/3)")
                sc = slope(EPSS, rc)
                print(f"      coinc remainder slope {tag}: {sc:.4f}")


def psi(t):
    return t / (abs(t) + ETA)


def EN(g, kinks=()):
    """E g(N) for damped Adam's noise: N = eta w / (1 - |w|) with w uniform on (-1, 1) (the CDF map of (3.12))."""
    ws = sorted({mp.mpf(-1), mp.mpf(0), mp.mpf(1)} | {k / (ETA + abs(k)) for k in kinks})
    return mp.quad(lambda w: g(ETA * w / (1 - abs(w))) / 2, ws)


def tint(f, kinks=()):
    """int_0^inf f(t) dt, split at kinks and decades (algebraic tails)."""
    pts = sorted({mp.mpf(0), mp.inf} | {mp.mpf(10) ** k for k in range(-6, 13)} | {mp.mpf(k) for k in kinks if k > 0})
    return mp.quad(f, pts)


def damped():
    """(3.12) sign mixture, (3.16)-(3.17) moments, (3.19) b = 0 closed forms, (3.13)-(3.15) at b != 0."""
    for t in (mp.mpf("-2.3"), mp.mpf("0.1"), mp.mpf("0.9")):
        fN = lambda n: ETA / (2 * (ETA + abs(n)) ** 2)
        # density quadrature on log-spaced panels (n = -t +- e^x), independent of the CDF the identity rests on
        side = lambda sg: mp.quad(lambda x: fN(-t + sg * mp.e ** x) * mp.e ** x, sorted({-80, -10, 0, 10, 80, mp.log(abs(t))}))   # the density's kink n = 0 sits at x = log|t|
        direct = side(1) - side(-1)
        check(f"(3.12) t={t}", abs(direct - psi(t)) < 1e-12, f"E sign(t+N) by direct density quad {mp.nstr(direct, 15)} vs {mp.nstr(psi(t), 15)}")
    for q in (mp.mpf(1) / 3, mp.mpf(5) / 6):
        e = 2 * mp.quad(lambda x: mp.e ** (x * (q + 1)) * ETA / (2 * (ETA + mp.e ** x) ** 2), [-200, -10, 0, 10, 200])
        check(f"(3.16) q={mp.nstr(q, 4)}", abs(e / (ETA ** q * mp.gamma(1 + q) * mp.gamma(1 - q)) - 1) < 1e-10, f"{mp.nstr(e, 12)} vs {mp.nstr(ETA ** q * mp.gamma(1 + q) * mp.gamma(1 - q), 12)}")
        worst = max(EN(lambda n: abs(b + n) ** -q, (-b,)) for b in mp.linspace(-3, 3, 25))
        check(f"(3.17) q={mp.nstr(q, 4)}", worst <= ETA ** -q * (2 - q) / (1 - q), f"sup {mp.nstr(worst, 6)} <= {mp.nstr(ETA ** -q * (2 - q) / (1 - q), 6)}")
    third = mp.mpf(1) / 3
    for a in (mp.mpf("0.7"), mp.mpf("-2.0")):
        ji = 2 / (3 * mp.sqrt(U)) * tint(lambda t: t ** (-4 * third) * psi(a * t))
        jc = 2 / (3 * mp.sqrt(U)) * tint(lambda t: t ** (-third) * (psi(a * t) - mp.sign(a)))
        pi_i = 4 * mp.pi / (3 * mp.sqrt(3) * mp.sqrt(U)) * mp.sign(a) * (abs(a) / ETA) ** third
        pi_c = -4 * mp.pi / (3 * mp.sqrt(3) * mp.sqrt(U)) * mp.sign(a) * (ETA / abs(a)) ** (2 * third)
        check(f"(3.19) a={a}", abs(ji / pi_i - 1) < 1e-10 and abs(jc / pi_c - 1) < 1e-10, f"J_i {mp.nstr(ji, 12)} vs {mp.nstr(pi_i, 12)}; J_c {mp.nstr(jc, 12)} vs {mp.nstr(pi_c, 12)}")
    for a, b in ((mp.mpf("0.7"), mp.mpf("-0.3")), (mp.mpf("-2.0"), mp.mpf("1.1"))):
        jc14 = 2 / (3 * mp.sqrt(U)) * tint(lambda t: t ** (-third) * (psi(b + a * t) - mp.sign(a)), (abs(b / a),))
        jc15 = -2 * mp.sign(a) / mp.sqrt(U) * abs(a) ** (-2 * third) * EN(lambda n: max(-mp.sign(a) * (b + n), 0) ** (2 * third), (-b,))
        jcN = EN(lambda n: J_c(b + n, a, U), (-b,))
        ji13 = 2 / (3 * mp.sqrt(U)) * tint(lambda t: t ** (-4 * third) * (psi(b + a * t) - psi(b)), (abs(b / a),))
        jiN = EN(lambda n: J_i(b + n, a, U), (-b,))
        check(f"(3.13)-(3.15) a={a} b={b}", abs(jc14 / jc15 - 1) < 1e-10 and abs(jc14 / jcN - 1) < 1e-10 and abs(ji13 / jiN - 1) < 1e-10,
              f"J_c (3.14) {mp.nstr(jc14, 12)} (3.15) {mp.nstr(jc15, 12)} E_N J_c {mp.nstr(jcN, 12)}; J_i (3.13) {mp.nstr(ji13, 12)} E_N {mp.nstr(jiN, 12)}")


def damped_layers():
    """Damped Adam: exact int p psi(b + aK) and int p K psi(b + aK) against psi(b) + h p0 J_i,eta and 2p0/sqrt(u) sign(a) + h p0 J_c,eta; (3.18)."""
    third = mp.mpf(1) / 3
    fN = lambda n: ETA / (2 * (ETA + abs(n)) ** 2)
    n56 = ETA ** (5 * third / 2) * mp.gamma(1 + 5 * third / 2) * mp.gamma(1 - 5 * third / 2)
    for d in (8, 3):
        ang = Angular(d, "0.7")
        for a, b in ((mp.mpf("1.5"), mp.mpf("-0.4")), (mp.mpf("-0.3"), mp.mpf("0")), (mp.mpf("0.8"), mp.mpf("0.5"))):
            Ji = 2 / (3 * mp.sqrt(U)) * tint(lambda t: t ** (-4 * third) * (psi(b + a * t) - psi(b)), (abs(b / a),))
            Jc = 2 / (3 * mp.sqrt(U)) * tint(lambda t: t ** (-third) * (psi(b + a * t) - mp.sign(a)), (abs(b / a),))
            ri, rc, bc = [], [], []
            for eps in map(mp.mpf, EPSS):
                h = mp.cbrt(eps)
                kink = R_eps(eps, a, b, U) if a * b < 0 else None
                F = even_int(lambda s: ang.p(s) * psi(b + a * K(s, eps, U)), eps, U, ang.beta, (kink,) if kink else ())
                T = even_int(lambda s: ang.p(s) * K(s, eps, U) * psi(b + a * K(s, eps, U)), eps, U, ang.beta, (kink,) if kink else ())
                ri.append(F - psi(b) - h * ang.p0 * Ji)
                rc.append(T - 2 * ang.p0 / mp.sqrt(U) * mp.sign(a) - h * ang.p0 * Jc)
                bc.append(ZETA * ang.omega() * mp.sqrt(eps) / U + 2 * ang.p0 / mp.sqrt(U) * eps ** (5 * third / 4) * abs(a) ** (-5 * third / 2) * (abs(b) ** (5 * third / 2) + n56))
            tag = f"d={d} a={a} b={b}"
            si, sc = slope(EPSS, ri), slope(EPSS, rc)
            lead = (ri[-1] + h * ang.p0 * Ji) / (h * ang.p0 * Ji)
            check(f"damped indep coefficient {tag}", abs(lead - 1) < 3e-3, f"measured/predicted at 1e-10: {mp.nstr(lead, 8)}; remainder slope {si:.3f}")
            check(f"damped coinc (3.18) bound {tag}", all(abs(r) <= B for r, B in zip(rc, bc)),
                  f"max |R|/bound {mp.nstr(max(abs(r) / B for r, B in zip(rc, bc)), 4)}; remainder slope {sc:.3f}; "
                  f"coefficient measured/predicted at 1e-10 {mp.nstr((rc[-1] + mp.cbrt(EPSS[-1]) * ang.p0 * Jc) / (mp.cbrt(EPSS[-1]) * ang.p0 * Jc), 8)}")


def multichannel():
    """(4.2) m = 2, sign, independent coordinates: exact (outer quad over s2, inner closed form) vs expansion and eps^(8/15) T."""
    third = mp.mpf(1) / 3
    for d in (8, 3):
        a1s = Angular(d, "0.7")
        a2s = Angular(d, "0.5")
        u1, u2 = U, mp.mpf("0.8")
        for a1, a2, b in ((mp.mpf("1.5"), mp.mpf("-0.9"), mp.mpf("-0.4")), (mp.mpf("1.5"), mp.mpf("2.0"), mp.mpf("-0.4"))):
            res, bnd = [], []
            for eps in map(mp.mpf, EPSS):
                h = mp.cbrt(eps)
                r2 = R_eps(eps, a2, b, u2) if a2 * b < 0 else None
                inner = lambda s2: a2s.p(s2) * F_sign(a1s, eps, b + a2 * K(s2, eps, u2), a1, u1) if b + a2 * K(s2, eps, u2) != 0 else 0
                F = even_int(inner, eps, u2, a2s.beta, (r2,) if r2 else ())
                exp_ = mp.sign(b) + h * (a1s.p0 * J_i(b, a1, u1) + a2s.p0 * J_i(b, a2, u2))
                res.append(F - exp_)
                T = mp.mpf(0)
                rr, Pp = [], []
                for ang, a, u in ((a1s, a1, u1), (a2s, a2, u2)):
                    r = abs(a / b) ** third / mp.sqrt(u)
                    v = abs(b / a) ** third / mp.sqrt(u)
                    T += 4 * ang.p0 * r + 12 * ang.p0 * v + 6 * ang.omega() * r * r
                    rr.append(r)
                    Pp.append(max(mp.mpf(1), ang.c * max(mp.mpf(1), (mp.mpf(3) / 4) ** ang.alpha)) / ang.beta)
                T += 8 * 2 * (4) ** (2 * third) * Pp[0] * Pp[1] * rr[0] * rr[1]
                bnd.append(eps ** (mp.mpf(8) / 15) * T)
            tag = f"d={d} a=({a1},{a2}) b={b}"
            check(f"(4.2) multichannel bound {tag}", all(abs(r) <= B for r, B in zip(res, bnd)),
                  f"max |R|/bound {mp.nstr(max(abs(r) / B for r, B in zip(res, bnd)), 4)}; R slope {slope(EPSS, res):.3f}")


def coinc_multichannel():
    """(4.15) case (b) with a second (independent) channel: held = training channel 1, scalar V = 1."""
    third = mp.mpf(1) / 3
    q = 5 * third / 2
    jq = mp.sqrt(mp.pi) * mp.gamma(mp.mpf(3) / 4) / mp.gamma(mp.mpf(5) / 4)
    mq = 4 / mp.mpf(5) ** (mp.mpf(5) / 4)
    d = 8
    s1, s2 = Angular(d, "0.7"), Angular(d, "0.5")
    u1, u2 = U, mp.mpf("0.8")
    for a1, a2, b in ((mp.mpf("1.5"), mp.mpf("-0.9"), mp.mpf("-0.4")), (mp.mpf("-0.6"), mp.mpf("1.2"), mp.mpf("0.3"))):
        devs, bnds, devs_m1 = [], [], []
        for eps in map(mp.mpf, EPSS[:5]):
            h = mp.cbrt(eps)
            I1 = even_int(lambda s: s1.p(s) * K(s, eps, u1), eps, u1, s1.beta)

            def inner(bp):
                if a1 * bp >= 0:
                    return mp.sign(a1) * I1
                r = R_eps(eps, a1, bp, u1)
                inside = even_int(lambda s: s1.p(s) * K(s, eps, u1), eps, u1, min(r, s1.beta)) if r > 0 else 0
                return mp.sign(a1) * (2 * inside - I1)   # sign(a1) inside the threshold radius, -sign(a1) outside
            r2 = R_eps(eps, a2, b, u2) if a2 * b < 0 else None
            T = even_int(lambda t: s2.p(t) * inner(b + a2 * K(t, eps, u2)), eps, u2, s2.beta, (r2,) if r2 else ())
            lead = 2 * s1.p0 / mp.sqrt(u1) * mp.sign(a1) + h * s1.p0 * J_c(b, a1, u1)
            devs.append(T - lead)
            devs_m1.append(inner(b) - lead)
            Cb = 2 * s1.p0 / mp.sqrt(u1) * abs(b / a1) ** q
            Db = ZETA * s1.omega() / u1 + 2 * s1.p0 / mp.sqrt(u1) * s2.p0 / mp.sqrt(u2) * (jq * abs(a2 / a1) ** q + mp.pi * abs(a2 / a1) ** (2 * third))
            Eb = 2 * s1.p0 / mp.sqrt(u1) * s2.omega() / u2 * (mq * abs(a2 / a1) ** q + abs(a2 / a1) ** (2 * third))
            bnds.append(Cb * eps ** (mp.mpf(5) / 12) + Db * mp.sqrt(eps) + Eb * eps)
        extra = [x - y for x, y in zip(devs, devs_m1)]
        tag = f"a=({a1},{a2}) b={b}"
        check(f"(4.15) coincident multichannel bound {tag}", all(abs(r) <= B for r, B in zip(devs, bnds)),
              f"max |R|/bound {mp.nstr(max(abs(r) / B for r, B in zip(devs, bnds)), 4)}")
        sl = slope(EPSS[:5], extra)
        check(f"(4.15) second channel's effect is O(sqrt eps) {tag}", sl > 0.45, f"slope of (m=2 minus m=1) {sl:.3f}")


def unequal_u():
    """(6.1)-(6.2): s_H = s_1 with U_H = v != U_1 = u."""
    ang = Angular(8, "0.7")
    v = mp.mpf("0.6")
    for u in (mp.mpf("1.3"), mp.mpf("0.2")):
        a, b = mp.mpf("1.5"), mp.mpf("-0.4")
        lam = u / v
        res, bnd = [], []
        for eps in map(mp.mpf, EPSS):
            h = mp.cbrt(eps)
            r = R_eps(eps, a, b, u)
            T = even_int(lambda s: ang.p(s) * K(s, eps, v) * mp.sign(b + a * K(s, eps, u)), eps, v, ang.beta, (r,))
            J = -2 * mp.sign(a) * u / v ** mp.mpf(1.5) * abs(b / a) ** (mp.mpf(2) / 3)
            res.append(T - 2 * ang.p0 / mp.sqrt(v) * mp.sign(a) - h * ang.p0 * J)
            bnd.append(min(ZETA * ang.omega() * mp.sqrt(eps) / v + 20 * ang.p0 / mp.sqrt(v) * max(1, lam) ** ps * h ** ps * abs(b / a) ** (2 * ps / 3)
                           for ps in (1, mp.mpf(1.5), 2)))
        lead = (res[-1] + mp.cbrt(EPSS[-1]) * ang.p0 * J) / (mp.cbrt(EPSS[-1]) * ang.p0 * J)
        check(f"(6.1)-(6.2) u/v={mp.nstr(lam, 3)}", all(abs(x) <= B for x, B in zip(res, bnd)) and abs(lead - 1) < 2e-2,
              f"max |R|/bound {mp.nstr(max(abs(x) / B for x, B in zip(res, bnd)), 4)}; coefficient measured/predicted at 1e-10 {mp.nstr(lead, 6)}")


def damped_square():
    """(10.4)-(10.5): E_s psi(b + a K)^2 = psi(b)^2 + h p0 J^(2) + O(h^2), J^(2) = E[J_i(b+N-) - J_i(b+N+)]."""
    ang = Angular(8, "0.7")
    F = lambda n: mp.mpf(1) / 2 + n / (2 * (ETA + abs(n)))
    for a, b in ((mp.mpf("1.5"), mp.mpf("-0.4")), (mp.mpf("-0.3"), mp.mpf("0.9"))):
        # N- has density 2 f (1 - F), N+ density 2 f F: J^(2) = E_N[J_i(b + N) 2 (1 - 2 F(N))]
        J2 = EN(lambda n: J_i(b + n, a, U) * 2 * (1 - 2 * F(n)), (-b,))
        res = []
        for eps in map(mp.mpf, EPSS):
            kink = R_eps(eps, a, b, U) if a * b < 0 else None
            v = even_int(lambda t: ang.p(t) * psi(b + a * K(t, eps, U)) ** 2, eps, U, ang.beta, (kink,) if kink else ())
            res.append(v - psi(b) ** 2 - mp.cbrt(eps) * ang.p0 * J2)
        rel = [r / (mp.cbrt(e) * ang.p0 * J2) for r, e in zip(res, EPSS)]
        # the coefficient is right iff the relative error dies like h (remainder O(h^2)): slope 1/3, and below 1% at 1e-10
        check(f"(10.5) damped square a={a} b={b}", abs(rel[-1]) < 1e-2 and abs(slope(EPSS[3:], rel[3:]) - 1 / 3) < 0.05,
              f"relative error of h p0 J2: {[mp.nstr(x, 3) for x in rel]}, slope {slope(EPSS[3:], rel[3:]):.3f}")


def nobg_sign():
    """Not in the answer: sign with no background (b = 0), m = 2, case (a). The table's limit psi(Z') = 0 is wrong; the
    limit is E sign(a1 U1^-3/2 |s1|^-3 + a2 U2^-3/2 |s2|^-3) (the kernel's eps-free tail ratio)."""
    s1, s2 = Angular(8, "0.7"), Angular(8, "0.5")
    u1, u2 = U, mp.mpf("0.8")
    for a1, a2 in ((mp.mpf("1.5"), mp.mpf("-0.9")), (mp.mpf("-0.4"), mp.mpf("2.0"))):
        # limit: sign = sign(a1) iff |s1| < |s2| (|a1/a2| U2 / U1 ... ) i.e. |a1| U1^-3/2 |s1|^-3 > |a2| U2^-3/2 |s2|^-3
        rho = abs(a1 / a2) ** (mp.mpf(1) / 3) * mp.sqrt(u2 / u1)
        lim = 2 * mp.quad(lambda t: s2.p(t) * (mp.sign(a2) + (mp.sign(a1) - mp.sign(a2)) * s1.mass(rho * t)), [0, s2.beta])
        devs = []
        for eps in map(mp.mpf, EPSS):
            def inner(t):
                b = a2 * K(t, eps, u2)
                return F_sign(s1, eps, b, a1, u1)
            devs.append(even_int(lambda t: s2.p(t) * inner(t), eps, u2, s2.beta) - lim)
        sl = slope(EPSS, devs)
        check(f"no-background sign limit a=({a1},{a2})", abs(lim) > 0.05 and abs(devs[-1]) < 1e-3,
              f"limit {mp.nstr(lim, 8)} (table: 0); F_eps - limit {mp.nstr(devs[0], 4)} (1e-4) .. {mp.nstr(devs[-1], 4)} (1e-10), slope {sl:.3f}")


if __name__ == "__main__":
    import sys
    parts = [omega_table, concentration, density_replacement, scalar_sign, damped, damped_layers, multichannel,
             coinc_multichannel, unequal_u, nobg_sign, damped_square]
    for f in parts:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()
    summary()
