"""Quadrature-test fixtures for the engine's row-0 integrals: exact values at the actual eps and each limit form's error.

Laws: s ~ beta q.k with d_k = 8, beta = 0.7 (second channel beta = 0.5), u = 1.3 (second 0.8), eta = 0.5.
Run: python -m referee.row0_r2.fixtures.
"""
import mpmath as mp

from tools.referee_p85.common import K
from . import p103, p104, p105

mp.mp.dps = 30
GRID = [mp.mpf(10) ** -k for k in (4, 6, 8, 10)]


def curvature():
    cs = p103.Case(*p103.CASES["A"])
    ja = cs.Ja()
    lead = 3 * mp.pi * p103.ANG.p0 / (8 * mp.sqrt(p103.U))
    print("P103 coincident damped-Adam curvature Q_eps, sigma_a = 1, sigma_b = 0.7, rho = 0.3 (case A)")
    print("  eps      Q_eps (exact)          rel.err leading   rel.err S_eps (3 terms)   rel.err S + eps^1/3 term")
    for e in GRID:
        q = cs.Q(e)
        s = cs.S(e)
        n = s - p103.ANG.p0 * ja / mp.sqrt(p103.U) * mp.cbrt(e)
        print(f"  {mp.nstr(e, 1):7s}  {mp.nstr(q, 18):22s} {mp.nstr(abs(lead / mp.sqrt(e) / q - 1), 3):17s} {mp.nstr(abs(s / q - 1), 3):25s} {mp.nstr(abs(n / q - 1), 3)}")
    print(f"  J_a = {mp.nstr(ja, 15)}")


def gain():
    P0, U = p104.P0, p104.U0
    sb = mp.mpf("0.8")
    Hf = lambda t: mp.atan(sb * t) / mp.pi
    ma = lambda q: 2 ** (q / 2) * mp.gamma((q + 1) / 2) / mp.sqrt(mp.pi)
    La = sb ** p104.AL * ma(p104.AL) * ma(-p104.AL) / 2
    mu0 = 2 * P0 / mp.sqrt(U)
    print("P104 coincident sign gain, a ~ N(0,1), b ~ N(0, 0.8^2) independent, V = sign(a), fixed u")
    print(f"  mu_0 = {mp.nstr(mu0, 18)}, Gamma = -2 p0 E[W|b/a|^2/3]/sqrt(u) = {mp.nstr(-2 * P0 * La / mp.sqrt(U), 15)}")
    print("  eps      mu_eps (exact)         rel.err mu_0   rel.err mu_0 + Gamma eps^1/3")
    for e in GRID:
        mu = mu0 + (p104.sint(lambda k: k, e, U) - mu0) - 2 * p104.sint(lambda k: k * Hf(1 / k), e, U)
        g = mu0 - 2 * P0 * La / mp.sqrt(U) * mp.cbrt(e)
        print(f"  {mp.nstr(e, 1):7s}  {mp.nstr(mu, 18):22s} {mp.nstr(abs(mu0 / mu - 1), 3):14s} {mp.nstr(abs(g / mu - 1), 3)}")


def nobackground():
    a1, a2 = mp.mpf(1), mp.mpf("-0.6")
    third = mp.mpf(1) / 3
    S1, S2, U1, U2 = p105.S1, p105.S2, p105.U1, p105.U2
    A = 2 * S1.p0 * S2.p0 / mp.sqrt(U1 * U2) * ((abs(a1) / abs(a2)) ** third - (abs(a2) / abs(a1)) ** third)
    cs, b1, b2 = p105.cstar(a1, a2, mp.mpf("0.01"))
    k = abs(a2) ** (-2 * third) - abs(a1) ** (-2 * third)
    B = 2 * k * (cs + b1 * b2 * (1 - mp.log(abs(k))))
    f0 = p105.two(a1, a2, mp.mpf(0))
    c1, c2 = 2 * S1.p0 / mp.sqrt(U1), 2 * S2.p0 / mp.sqrt(U2)
    half = -2 * c1 * c2 * p105.J((abs(a2) / abs(a1)) ** (2 * third))
    print("P105 sign without background, m = 2, a = (1, -0.6)")
    print(f"  F_0 = {mp.nstr(f0, 18)}, A = {mp.nstr(A, 12)}, B = {mp.nstr(B, 12)}; T_0 = {mp.nstr(c1, 18)}, sqrt-eps coefficient {mp.nstr(half, 12)}")
    print("  eps      F_eps - F_0 (exact)    rel.err F_0 + A eps log + B eps   T_eps (exact)          rel.err T_0   rel.err T_0 + coeff sqrt(eps)")
    for e in GRID:
        d = p105.Fdiff(a1, a2, e)
        t = p105.two(a1, a2, e, coincident=True)
        print(f"  {mp.nstr(e, 1):7s}  {mp.nstr(d, 12):22s} {mp.nstr(abs((A * e * mp.log(1 / e) + B * e) / d - 1), 3):33s} {mp.nstr(t, 18):22s} "
              f"{mp.nstr(abs(c1 / t - 1), 3):13s} {mp.nstr(abs((c1 + half * mp.sqrt(e)) / t - 1), 3)}")


if __name__ == "__main__":
    curvature()
    gain()
    nobackground()
