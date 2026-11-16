"""P103 scalar checks: damped-Adam coincident curvature Q_eps = E_{a,b} int p K^2 psi(b + aK)^2 against (2)-(11), (12)-(15),
(23)-(25), (31)-(32), (34), (42), (45), (80).

Run: python -m referee.row0_r2.p103. Every check prints PASS/FAIL against a stated prediction.
"""
import math

import mpmath as mp
import numpy as np

from tools.referee_p85.common import Angular, K, check, slope, summary
from .gauss import C, CHI, D0, D2

mp.mp.dps = 40
U = mp.mpf("1.3")
ETA = mp.mpf(1) / 2
EPSS = [mp.mpf(10) ** -k for k in range(4, 13)]
LAM = 7 * mp.log(2) - 7 - mp.euler
ANG = Angular(8, "0.7")
CASES = {"A": (1, "0.7", "0.3"), "B": ("0.6", "1.2", "-0.8"), "C": (1, 0, 0), "D": ("0.5", "0.5", 0), "E": (1, "0.7", -1)}


def psi(t):
    return t / (abs(t) + ETA)


def density_consts(ang):
    rp = ang.beta / 2
    mpp = max(abs(mp.diff(ang.p, s, 2)) for s in mp.linspace(0, rp, 201)) / 2
    return rp, mpp


RP, MP = density_consts(ANG)


def delta_p(eps):
    """(1)."""
    return mp.pi * MP / (8 * U ** 1.5) * mp.sqrt(eps) + ANG.omega() / (U ** 3 * RP ** 4) * eps ** 2


class Case:
    def __init__(self, sa, sb, rho):
        self.args = (sa, sb, rho)
        self.al, self.be, self.rho = mp.mpf(sa), mp.mpf(sb), mp.mpf(rho)
        self.A = 2 * C * ETA / self.al
        self.h = mp.log(self.al / ETA) + CHI
        ra = self.be / self.al
        Ta = max(1, 2 * ra)
        self.ra, self.Ta = ra, Ta
        self.Ca = max(Ta ** 2 + self.A * (1 + abs(self.h)) * Ta, 2 * self.A * ra * (abs(self.h) + 3) + 12 * ETA ** 2 / self.al ** 2)
        low = 2 * Ta ** 2 + 8 * C * self.al / (27 * ETA) * Ta ** 3 + self.A * (1 / mp.e + Ta * mp.log(Ta) + (1 + abs(self.h)) * Ta)
        high = self.A * (2 * ra + ra ** 2 * (8 / mp.e + 8 * abs(self.h) + 16 + 12 * mp.log(2))) + 72 * ETA ** 2 / self.al ** 2
        self.La = max(low, high)

    def v(self, t):
        return mp.sqrt(max(self.al ** 2 * t * t + 2 * self.rho * self.al * self.be * t + self.be ** 2, 0))

    def R(self, t):
        """(6)."""
        return t * t * D0(self.v(t), ETA) - self.A * t * mp.log(t) - self.A * self.h * t

    def Ja(self):
        """(7), in y = log t."""
        with mp.workdps(110):   # t^2 D0 - A t log t cancels ~ log10(t) digits; t reaches e^150
            hp = Case(*self.args)
            f = lambda y: hp.R(mp.e ** y) * mp.e ** (-y / 3)
            val = mp.mpf(2) / 3 * mp.quad(f, [-150, -20, -5, 0, 5, 20, 60, 150])
        return +val

    def S(self, eps):
        """(2)."""
        p0 = ANG.p0
        return (3 * mp.pi * p0 / (8 * mp.sqrt(U)) / mp.sqrt(eps)
                - self.A * p0 / mp.sqrt(U) * (mp.log(1 / eps) + 2 * mp.log(self.al / ETA) + LAM))

    def Q(self, eps):
        """(12) by quadrature: I_2 - int p K^2 D0(v(K)); breakpoints at the kernel decades, the eps^(1/3) crossover, v's zero."""
        sig = mp.sqrt(eps / U)
        pts = {mp.mpf(0), ANG.beta}
        x = sig
        while x < ANG.beta:
            pts.add(x)
            x *= 3
        for kk in (self.be / self.al, 1, 10, mp.mpf("0.1")):
            if kk > 0:
                s = ((eps / kk) ** (mp.mpf(2) / 3) - eps) / U
                if s > 0 and mp.sqrt(s) < ANG.beta:
                    pts.add(mp.sqrt(s))
        pts = sorted(pts)
        i2 = 2 * mp.quad(lambda s: ANG.p(s) * K(s, eps, U) ** 2, pts)
        dfc = 2 * mp.quad(lambda s: ANG.p(s) * K(s, eps, U) ** 2 * D0(self.v(K(s, eps, U)), ETA), pts)
        return i2 - dfc


def qstar(t):
    return t * (1 - mp.log(t)) if t <= 1 else 1 + mp.log(t)


def lemmas():
    eps = mp.mpf("1e-6")
    sig = mp.sqrt(eps / U)
    pts = [0, sig, 10 * sig, 100 * sig, 1e3 * sig, mp.inf]
    i2 = 2 * mp.quad(lambda s: K(s, eps, U) ** 2, pts)
    i1 = 2 * mp.quad(lambda s: K(s, eps, U), pts)
    ilog = 2 * mp.quad(lambda s: K(s, eps, U) * mp.log(K(s, eps, U)), pts)
    is2 = 2 * mp.quad(lambda s: s * s * K(s, eps, U) ** 2, pts)
    check("(23) int K^2, int K", abs(i2 / (3 * mp.pi / (8 * mp.sqrt(U * eps))) - 1) < 1e-25 and abs(i1 * mp.sqrt(U) / 2 - 1) < 1e-25,
          f"{mp.nstr(i2, 15)}, {mp.nstr(i1, 15)}")
    pred = (mp.log(1 / eps) + 6 * (mp.log(2) - 1)) / mp.sqrt(U)
    check("(24) int K log K", abs(ilog - pred) < 1e-25, f"{mp.nstr(ilog, 15)} vs {mp.nstr(pred, 15)}")
    check("(25) int s^2 K^2", abs(is2 / (mp.pi / (8 * U ** 1.5) * mp.sqrt(eps)) - 1) < 1e-25, f"{mp.nstr(is2, 15)}")
    q = 2 * mp.quad(lambda x: qstar(abs(x) ** -3), [0, 1, mp.inf])
    check("(31) int q*(|x|^-3) = 21/2", abs(q - mp.mpf(21) / 2) < 1e-25, f"{mp.nstr(q, 15)}")
    for h in (mp.mpf("0.01"), mp.mpf(3)):
        val = 2 * mp.quad(lambda x: mp.log(1 + h / x ** 2), [0, mp.sqrt(h), mp.inf])
        check(f"(32) h={h}", abs(val - 2 * mp.pi * mp.sqrt(h)) < 1e-15, f"{mp.nstr(val, 15)}")


def deficits():
    """(13)-(15) on a grid w in [1e-3, 1e7] for two eta."""
    bad = []
    for eta in (ETA, mp.mpf(2)):
        worst = [0, 0, 0, 0]
        for w in [mp.mpf(10) ** (k / 4) for k in range(-12, 29)]:
            d = eta / w
            e0 = D0(w, eta) - 2 * C * eta / w * (mp.log(w / eta) + CHI)
            e2 = D2(w, eta) - 2 * C * eta / w
            b = 3 * eta ** 2 / w ** 2
            worst[0] = max(worst[0], -e0 / b, e0 / b)
            worst[1] = max(worst[1], e2 / b, -e2 / b)
            if e0 < -1e-30 or e2 > 1e-30:
                bad.append((eta, w))
            de0 = mp.diff(lambda x: D0(x, eta) - 2 * C * eta / x * (mp.log(x / eta) + CHI), w)
            de2 = mp.diff(lambda x: D2(x, eta) - 2 * C * eta / x, w)
            worst[2] = max(worst[2], abs(de0) / (6 * eta ** 2 / w ** 3))
            worst[3] = max(worst[3], abs(de2) / (6 * eta ** 2 / w ** 3))
        check(f"(13)-(14) sign and size eta={eta}", not bad and worst[0] <= 1 and worst[1] <= 1,
              f"max |e0|/(3eta^2/w^2) {mp.nstr(worst[0], 5)}, |e2|/.. {mp.nstr(worst[1], 5)}, sign violations {bad}")
        check(f"(15) eta={eta}", worst[2] <= 1 and worst[3] <= 1, f"max |e_j'|/(6eta^2/w^3) {mp.nstr(worst[2], 5)}, {mp.nstr(worst[3], 5)}")
    # (17): J(delta) + c log delta -> c/2 (log 2 - gamma)
    d = mp.mpf("1e-12")
    from .gauss import J
    check("(17)", abs(J(d) + C * mp.log(d) - C / 2 * (mp.log(2) - mp.euler)) < 1e-10, f"{mp.nstr(J(d) + C * mp.log(d), 15)}")


def identity_mc():
    """(12) at fixed t: E psi(b + a t)^2 = 1 - D0(v(t)), Monte Carlo, 4e6 draws per point, 4-sigma."""
    rng = np.random.default_rng(1)
    for name, (sa, sb, rho) in CASES.items():
        cs = Case(sa, sb, rho)
        z1, z2 = rng.standard_normal((2, 4_000_000))
        a = float(sa) * z1
        b = float(sb) * (float(rho) * z1 + math.sqrt(1 - float(rho) ** 2) * z2)
        worst = 0
        for t in (0.05, 0.7, 3.0, 40.0):
            y = (b + a * t) / (np.abs(b + a * t) + float(ETA))
            m, se = np.mean(y * y), np.std(y * y) / 2000
            gap = abs(m - float(1 - D0(cs.v(mp.mpf(t)), ETA)))
            worst = max(worst, gap / se if se > 0 else (0 if gap < 1e-15 else math.inf))   # rho = -1: b + a t = 0 at t = sb/sa
        check(f"(12) Gaussian averaging, case {name}", worst < 4, f"max |MC - formula| / SE = {worst:.2f}")


def full_mc():
    """Q_eps at eps = 1e-3 and 1e-4: Monte Carlo over (s, a, b), 2e7 draws, against the quadrature of (12)."""
    rng = np.random.default_rng(2)
    al = (ANG.d - 1) / 2
    for name in ("A", "B", "E"):
        cs = Case(*CASES[name])
        sa, sb, rho = map(float, CASES[name])
        for eps in (1e-3, 1e-4):
            tot, tot2, n = 0.0, 0.0, 0
            for _ in range(10):
                x = 2 * rng.beta(al, al, 2_000_000) - 1
                s = float(ANG.beta) * x
                k = eps / (eps + float(U) * s * s) ** 1.5
                z1, z2 = rng.standard_normal((2, s.size))
                a = sa * z1
                b = sb * (rho * z1 + math.sqrt(1 - rho ** 2) * z2)
                y = k * k * ((b + a * k) / (np.abs(b + a * k) + float(ETA))) ** 2
                tot, tot2, n = tot + y.sum(), tot2 + (y * y).sum(), n + y.size
            m = tot / n
            se = math.sqrt((tot2 / n - m * m) / n)
            q = float(cs.Q(mp.mpf(eps)))
            check(f"(12) full MC case {name} eps={eps:g}", abs(m - q) < 4 * se, f"MC {m:.6f} +- {se:.6f}, quadrature {q:.6f}")


def scalar():
    for name, (sa, sb, rho) in CASES.items():
        cs = Case(sa, sb, rho)
        ja = cs.Ja()
        check(f"(8) |J_a| <= 21 C_a / 2, case {name}", abs(ja) <= mp.mpf(21) / 2 * cs.Ca, f"J_a = {mp.nstr(ja, 12)}, bound {mp.nstr(21 * cs.Ca / 2, 6)}")
        # (34) envelopes on a t-grid
        ts = [mp.mpf(10) ** (k / 4) for k in range(-24, 41)]
        e1 = max(abs(cs.R(t)) / (cs.Ca * qstar(t)) for t in ts)
        e2 = max(t * abs(mp.diff(cs.R, t)) / cs.La for t in ts)
        check(f"(34) envelopes case {name}", e1 <= 1 and e2 <= 1, f"max |R_a|/(C_a q*) {mp.nstr(e1, 4)}, max t|R_a'|/L_a {mp.nstr(e2, 4)}")
        diffs, rems, rat5, rat11 = [], [], 0, 0
        for eps in EPSS:
            q = cs.Q(eps)
            dlt = q - cs.S(eps)
            nxt = -ANG.p0 * ja / mp.sqrt(U) * mp.cbrt(eps)
            diffs.append(dlt)
            rems.append(dlt - nxt)
            b5 = 21 * ANG.p0 * cs.Ca / (2 * mp.sqrt(U)) * mp.cbrt(eps) + delta_p(eps)
            b11 = 3 * mp.pi * ANG.p0 * cs.La / mp.sqrt(U) * mp.sqrt(eps) + delta_p(eps)
            rat5, rat11 = max(rat5, abs(dlt) / b5), max(rat11, abs(dlt - nxt) / b11)
        check(f"(5) |Q - S| bound case {name}", rat5 <= 1, f"max |Q-S|/bound {mp.nstr(rat5, 4)}")
        check(f"(11) |Q - S - eps^1/3 term| bound case {name}", rat11 <= 1, f"max ratio {mp.nstr(rat11, 4)}")
        s1 = slope(EPSS[4:], diffs[4:])
        check(f"(3) order of Q - S case {name}", abs(s1 - 1 / 3) < 0.03, f"slope 1e-8..1e-12 {s1:.4f} (pred 1/3)")
        r0 = diffs[0] / (-ANG.p0 * ja / mp.sqrt(U) * mp.cbrt(EPSS[0]))
        r1 = diffs[-1] / (-ANG.p0 * ja / mp.sqrt(U) * mp.cbrt(EPSS[-1]))
        check(f"(10) eps^1/3 coefficient case {name}", abs(r1 - 1) < 0.02 and abs(r1 - 1) < abs(r0 - 1),
              f"(Q-S)/(-p0 J_a eps^1/3/sqrt u) = {mp.nstr(r0, 6)} at 1e-4, {mp.nstr(r1, 6)} at 1e-12")
        s2 = slope(EPSS[4:], rems[4:])
        check(f"(10)-(11) remainder order case {name}", abs(s2 - 0.5) < 0.06, f"slope {s2:.4f} (pred 1/2); remainder at 1e-12 {mp.nstr(rems[-1], 4)}")
        lead = 3 * mp.pi * ANG.p0 / (8 * mp.sqrt(U))
        cert = max(abs(cs.Q(e) / (lead / mp.sqrt(e)) - 1) / (8 * cs.A / (3 * mp.pi) * mp.sqrt(e) * abs(mp.log(1 / e) + 2 * mp.log(cs.al / ETA) + LAM)
                   + 28 * cs.Ca / mp.pi * e ** (mp.mpf(5) / 6) + 8 * mp.sqrt(U) / (3 * mp.pi * ANG.p0) * mp.sqrt(e) * delta_p(e)) for e in EPSS[::4])
        check(f"(80) certificate case {name}", cert <= 1, f"max LHS/RHS {mp.nstr(cert, 4)}")
        if name == "C":
            pred = 16 * mp.pi * (2 ** (mp.mpf(1) / 6) * mp.gamma(mp.mpf(2) / 3) / mp.sqrt(mp.pi)) / (3 * mp.sqrt(3)) * (ETA / cs.al) ** (mp.mpf(5) / 3)
            check("(42) closed J_a at b = 0", abs(ja / pred - 1) < 1e-15, f"{mp.nstr(ja, 15)} vs {mp.nstr(pred, 15)}")
        if name == "D":
            j0 = Case(ETA, 0, 0).Ja()
            check("(45) J_a > 86/135 and J_0 - J_a <= 94/135", ja > mp.mpf(86) / 135 and 0 <= j0 - ja <= mp.mpf(94) / 135,
                  f"J_a {mp.nstr(ja, 10)}, J_0 {mp.nstr(j0, 10)}, J_0 - J_a {mp.nstr(j0 - ja, 6)}")


if __name__ == "__main__":
    lemmas()
    deficits()
    identity_mc()
    scalar()
    full_mc()
    summary()
