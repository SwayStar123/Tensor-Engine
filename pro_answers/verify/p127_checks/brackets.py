"""Referee check of P127 section 5 (Gauss / Gauss-Radau brackets, floor comparison, algebraic certificate, indeterminacy).
Toy row (P126): d = 8, C = 0.5 I + 0.5 exp(-|i-j|/3), R = R_of(C, 1e-6), theta = 1, a uniform on the prefix of length T,
conditional on ||q||^2 = rho^2: centered row h ~ N(0, rho^2/64 H R H^T). mu(dz) = E[X; Z in dz], X = (a.y)^T R (a.y)."""
import itertools
import math
import time
from fractions import Fraction as F
import numpy as np
import mpmath as mp
from scipy import stats
from common import check, summary
from brk_lib import (MomentTable, toy_R, center, gauss_from_moments, radau_from_moments, rule, exactness,
                     truth_gh, truth_mc, D_H)

mp.mp.dps = 110
T0 = time.time()
inv2 = lambda z: z ** -2
KMAX = 5
RHO2 = (4, 8, 16, 32, 64)
GH_N = {3: (100, 120), 4: (44, 52), 5: (22, 26), 6: (13, 15), 7: (9, 11), 8: (8, 9)}

# ------------------------------------------------------------------ Part 1: section 5.1 / 5.4
print("=== Part 1 (5.1, 5.4): Gauss lower / Gauss-Radau upper brackets of E[X/Z^2 | rho] ===")
RES = {}
ctrl = {"gauss_not_upper": 0, "radau_not_lower": 0, "testable": 0, "mid": 0, "mid_n": 0, "mid_pw": 0}
for T in range(3, 9):
    R = toy_R(T)
    MT = MomentTable(R, 2 * KMAX)
    nlo, nhi = GH_N[T]
    for rho2 in RHO2:
        M = MT.moments(rho2)
        g1, g2 = truth_gh(R, rho2, nlo), truth_gh(R, rho2, nhi)
        tru, tol = g2, max(4 * abs(g2 - g1), 2e-15)
        if T == 8:
            mc, se = truth_mc(R, rho2, 10_000_000, 1000 + rho2)
            check(f"T=8 rho2={rho2}: GH truth vs MC 1e7 (antithetic)", abs(mc - tru) < 4 * se + tol,
                  f"GH {tru:.10f} (n={nhi}, |n-diff| {abs(g2 - g1):.1e}), MC {mc:.10f} +- {se:.1e}")
            tol = max(tol, 4 * se) if abs(g2 - g1) > 1e-9 else tol
        # cross-check M_0..M_2 against a direct multi-index sum (independent of (7.1)'s occupancy counting)
        if rho2 == 16 and T <= 5:
            H = center(T)
            Sg = mp.matrix((rho2 / 64 * H @ R @ H.T).tolist())
            direct = []
            for j in range(3):
                tot = mp.mpf(0)
                for idx in itertools.product(range(T), repeat=j + 2):
                    rv = [0] * T
                    for i in idx:
                        rv[i] += 1
                    qf = mp.fsum(rv[u] * rv[w] * Sg[u, w] for u in range(T) for w in range(T))
                    tot += R[idx[0], idx[1]] * mp.exp(qf / 2) / mp.mpf(T) ** (j + 2)
                direct.append(tot)
            err = max(abs(direct[j] - M[j]) / M[j] for j in range(3))
            check(f"T={T}: occupancy (7.1) M_0..M_2 == direct multi-index sum", err < 1e-12, f"max rel diff {mp.nstr(err, 3)} (direct uses float Sigma)")
        Gs, Rs = [], []
        for k in range(1, KMAX + 1):
            xs, ws, im = gauss_from_moments(M, k)
            xr, wr, imr = radau_from_moments(M, k)
            ok_rule = (min(ws) > 0 and min(wr) > 0 and min(xs) > 1 and im < 1e-60 and imr < 1e-60
                       and exactness(xs, ws, M, 2 * k - 1) < 1e-80 and exactness(xr, wr, M, 2 * k) < 1e-80)
            if not ok_rule:
                check(f"T={T} rho2={rho2} k={k}: rules valid (positive weights, nodes>1, exact)", False,
                      f"minw {mp.nstr(min(ws), 3)} {mp.nstr(min(wr), 3)} exact {mp.nstr(exactness(xs, ws, M, 2 * k - 1), 3)}")
            G, Rd = rule(xs, ws, inv2), rule(xr, wr, inv2)
            Gs.append(G)
            Rs.append(Rd)
            okb = float(G) <= tru + tol and tru - tol <= float(Rd)
            if not okb:
                check(f"T={T} rho2={rho2} k={k}: G <= truth <= R", False, f"G {mp.nstr(G, 15)} truth {tru:.15f} R {mp.nstr(Rd, 15)} tol {tol:.1e}")
            w = float(Rd - G)
            if w > 3 * tol:
                ctrl["testable"] += 1
                ctrl["gauss_not_upper"] += float(G) < tru - tol   # control: Gauss used as an upper bound is violated
                ctrl["radau_not_lower"] += float(Rd) > tru + tol  # control: Radau used as a lower bound is violated
                if not (float(G) < tru - tol and float(Rd) > tru + tol):
                    print(f"   [control near-miss] T={T} rho2={rho2} k={k}: truth-G {tru - float(G):.2e}, R-truth {float(Rd) - tru:.2e}, tol {tol:.1e}")
            # control: fixed node at the interior point m = M1/M0 (inside the support): upper bound must break somewhere
            if k >= 2:                                             # k=1: nu_0 = M1 - m M0 = 0 by construction
                try:
                    xm, wm, imm = radau_from_moments(M, k, a=M[1] / M[0])
                except ZeroDivisionError:
                    imm = 1
                if imm < 1e-30 and min(xm) > 0:
                    ctrl["mid_n"] += 1
                    ctrl["mid"] += float(rule(xm, wm, inv2)) < tru - tol
                    # pointwise: the Hermite interpolant p (node m, double nodes xm[1:]) satisfies f - p = c (z-m) prod (z-xi)^2 f^(2k+1)(eta)/(2k+1)!
                    # so p < f on (1, m): the pointwise certificate is lost; test p(z) < f(z) at z = (1+m)/2 via p = Hermite interpolant
                    zt = (1 + xm[0]) / 2
                    nodes = [xm[0]] + [x for x in xm[1:] for _ in (0, 1)]
                    vals = []
                    for i, x in enumerate(nodes):                 # divided differences with repeated nodes
                        vals.append(inv2(x))
                    dd = [list(vals)]
                    for lev in range(1, len(nodes)):
                        prev = dd[-1]
                        row = []
                        for i in range(len(prev) - 1):
                            x0, x1 = nodes[i], nodes[i + lev]
                            row.append((prev[i + 1] - prev[i]) / (x1 - x0) if x1 != x0 else -2 * x0 ** -3)
                        dd.append(row)
                    pz, prod = mp.mpf(0), mp.mpf(1)
                    for lev in range(len(nodes)):
                        pz += dd[lev][0] * prod
                        prod *= zt - nodes[lev]
                    ctrl["mid_pw"] += pz < inv2(zt)
        RES[(T, rho2)] = (Gs, Rs, tru, tol, M)
        mono = all(Gs[i + 1] >= Gs[i] - mp.mpf(10) ** -90 for i in range(KMAX - 1)) and all(Rs[i + 1] <= Rs[i] + mp.mpf(10) ** -90 for i in range(KMAX - 1))
        wid = [float(Rs[i] - Gs[i]) for i in range(KMAX)]
        check(f"T={T} rho2={rho2}: G_k <= truth <= R_(k+1), k=1..5, and monotone (5.4)", mono and all(float(g) <= tru + tol for g in Gs) and all(float(r) >= tru - tol for r in Rs),
              f"truth {tru:.12f} (tol {tol:.1e}); widths " + " ".join(f"{x:.2e}" for x in wid)
              + "; ratios " + " ".join(f"{wid[i + 1] / wid[i]:.3f}" for i in range(KMAX - 1)))
    print(f"   [T={T} done, {time.time() - T0:.0f}s]", flush=True)
check("control: Gauss as UPPER bound is violated (truth > G + tol) in >= 95% of cases with width > 3 tol", ctrl["gauss_not_upper"] >= 0.95 * ctrl["testable"] > 0,
      f"{ctrl['gauss_not_upper']}/{ctrl['testable']}")
check("control: Radau as LOWER bound is violated (truth < R - tol) in >= 95% of cases with width > 3 tol", ctrl["radau_not_lower"] >= 0.95 * ctrl["testable"] > 0,
      f"{ctrl['radau_not_lower']}/{ctrl['testable']}")
print(f"   control: fixed node at interior point m=M1/M0: upper bound broken in {ctrl['mid']}/{ctrl['mid_n']} real-node cases")
check("control: fixed node inside the support (m = M1/M0): interpolant drops below z^-2 on (1, m) (pointwise certificate lost) in every case", ctrl["mid_pw"] == ctrl["mid_n"] > 0,
      f"pointwise violation in {ctrl['mid_pw']}/{ctrl['mid_n']}; integrated value nonetheless stayed >= truth in {ctrl['mid_n'] - ctrl['mid']}/{ctrl['mid_n']} (not a failing control)")
# fixed node at 0: the rule needs f(0) = inf; report the weight
M = RES[(8, 32)][4]
x0, w0, _ = radau_from_moments(M, 3, a=0)
print(f"   control: fixed node at 0 (T=8, rho2=32, k=3): node-0 weight {mp.nstr(w0[0], 6)} > 0 times f(0)=1/0^2=inf -> "
      f"rule = +inf (trivially valid upper bound, not a failing control); without the node-0 term it is "
      f"{mp.nstr(rule(x0[1:], w0[1:], inv2), 10)} vs truth {RES[(8, 32)][2]:.10f}")
x5, w5, _ = radau_from_moments(M, 3, a=mp.mpf(1) / 2)
print(f"   fixed node at 0.5 (outside support): {mp.nstr(rule(x5, w5, inv2), 12)} >= truth {RES[(8, 32)][2]:.10f} (valid, looser than node 1: {mp.nstr(RES[(8, 32)][1][2], 12)})")

print("--- width table (T=8): k ->   1        2        3        4        5")
for rho2 in RHO2:
    Gs, Rs, tru, tol, _ = RES[(8, rho2)]
    print(f"   rho2={rho2:3d} (v~{rho2 / 64 * 0.875:.3f}): " + " ".join(f"{float(Rs[i] - Gs[i]):.2e}" for i in range(KMAX))
          + f"   rel width k=5 {float(Rs[-1] - Gs[-1]) / tru:.2e}")
print("--- width table (T=3) for comparison")
for rho2 in RHO2:
    Gs, Rs, tru, tol, _ = RES[(3, rho2)]
    print(f"   rho2={rho2:3d}: " + " ".join(f"{float(Rs[i] - Gs[i]):.2e}" for i in range(KMAX)))

# ------------------------------------------------------------------ Part 2: section 5.2
print("\n=== Part 2 (5.2): Gauss-Radau interval inside the Jensen-floor interval at n = 2k ===")


def floor_interval(M, n, m):
    m = mp.mpf(m)
    cm = lambda j: mp.fsum(mp.binomial(j, i) * (-1 / m) ** i * M[i] for i in range(j + 1))   # E X (1-Z/m)^j
    lo = mp.fsum((j + 1) * cm(j) for j in range(n)) / m ** 2
    return lo, lo + (1 + n / m) * cm(n)


allin, facs, trin = True, [], True
for T in (3, 5, 8):
    for rho2 in RHO2:
        Gs, Rs, tru, tol, M = RES[(T, rho2)]
        H = center(T)
        Sig = rho2 / 64 * H @ toy_R(T) @ H.T
        EZ = float(np.mean(np.exp(np.diag(Sig) / 2)))
        for mname, m in (("M1/M0", M[1] / M[0]), ("E Z", mp.mpf(EZ)), ("m=1", mp.mpf(1))):
            row = []
            for k in range(1, KMAX + 1):
                lo, hi = floor_interval(M, 2 * k, m)
                ins = Gs[k - 1] >= lo - mp.mpf(10) ** -90 and Rs[k - 1] <= hi + mp.mpf(10) ** -90
                allin &= bool(ins)
                trin &= lo - tol <= tru <= hi + tol
                fac = float((hi - lo) / (Rs[k - 1] - Gs[k - 1]))
                row.append(fac)
                facs.append(fac)
            if T in (3, 8):
                print(f"   T={T} rho2={rho2:3d} m={mname:5s}: floor width / GR width, k=1..5: " + " ".join(f"{x:.3g}" for x in row))
check("(5.2) GR interval contained in floor interval for all T in {3,5,8}, rho2, k=1..5, m in {M1/M0, EZ, 1}", allin,
      f"improvement factor min {min(facs):.3g}, median {np.median(facs):.3g}, max {max(facs):.3g}")
check("(2.4) truth inside floor interval in all cases", trin, "")

# ------------------------------------------------------------------ Part 3: section 5.3
print("\n=== Part 3 (5.3): exact rational certificates L <= z^-r <= U ===")


def pmul(p, q):
    out = [F(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def pval(p, z):
    acc = F(0)
    for c in reversed(p):
        acc = acc * z + c
    return acc


def sinv(Q, deg):
    B = [F(1) / Q[0]]
    for n in range(1, deg + 1):
        B.append(-sum(Q[i] * B[n - i] for i in range(1, min(n, len(Q) - 1) + 1)) / Q[0])
    return B


def trim(p):
    while len(p) > 1 and p[-1] == 0:
        p = p[:-1]
    return p


def cert(nodes, r, radau, drop_factor=False, keepB=None):
    Q = [F(1)]
    for xi in nodes:
        Q = pmul(Q, [F(1), -1 / xi])
        Q = pmul(Q, [F(1), -1 / xi])
    if radau and not drop_factor:
        Q = pmul(Q, [F(1), F(-1)])
    B = sinv(Q, r - 1) if keepB is None else keepB
    num = [F(0)] * max(len(Q) + len(B) - 1, 1)
    QB = pmul(Q, B)
    num = [-c for c in QB]
    num[0] += 1
    low_ok = all(c == 0 for c in num[:r])
    return trim(num[r:]), B, Q, low_ok, num


zgrid = sorted({F(1) + F(1, 10 ** j) for j in range(1, 13)} | {F(1)}
               | {F(x).limit_denominator(10 ** 6) for x in np.logspace(0, 4, 400)})
Gs8, Rs8, tru8, _, M8 = RES[(8, 32)]
for r in (1, 2, 3):
    for k in range(1, 5):
        xs, ws, _ = gauss_from_moments(M8, k)
        xr, wr, _ = radau_from_moments(M8, k)
        for den in (10 ** 6, 10 ** 2):
            gn = [F(float(x)).limit_denominator(den) for x in xs]
            rn = [F(float(x)).limit_denominator(den) for x in xr[1:]]
            L, B, Q, okL, _ = cert(gn, r, False)
            U, BR, QR, okU, _ = cert(rn, r, True)
            degs = (len(L) - 1, len(U) - 1)
            taylor_nonneg = all(c >= 0 for c in sinv(Q, 12)) and all(c >= 0 for c in sinv(QR, 12))
            ineq = all(F(1) / z ** r - pval(L, z) >= 0 for z in zgrid) and all(pval(U, z) - F(1) / z ** r >= 0 for z in zgrid)
            ident = all(F(1) / z ** r - pval(L, z) == pval(Q, z) * pval(B, z) / z ** r for z in zgrid[::40])
            Lint = mp.fsum(mp.mpf(c.numerator) / c.denominator * M8[i] for i, c in enumerate(L))
            Uint = mp.fsum(mp.mpf(c.numerator) / c.denominator * M8[i] for i, c in enumerate(U))
            if r == 2:
                Gk, Rk = Gs8[k - 1], Rs8[k - 1]
                sinvg = sum(1 / x for x in gn)
                sinvr = sum(1 / x for x in rn)
                fB = B == [F(1), 2 * sinvg] and BR == [F(1), 1 + 2 * sinvr]
            else:
                Gk = rule(xs, ws, lambda z: z ** -r)
                Rk = rule(xr, wr, lambda z: z ** -r)
                fB = True
            ok = okL and okU and degs == (2 * k - 1, 2 * k) and taylor_nonneg and ineq and ident and fB and Lint <= Gk + 1e-60 and Uint >= Rk - 1e-60
            check(f"(5.3) r={r} k={k} nodes rounded to 1/{den}: degrees, L<=z^-r<=U on grid, B formulas, int L <= G_k, int U >= R_k+1", ok,
                  f"deg {degs}, Taylor>=0 {taylor_nonneg}, grid {ineq}, identity {ident}, B-formula {fB}; "
                  f"int L {mp.nstr(Lint, 12)} vs G {mp.nstr(Gk, 12)} (diff {mp.nstr(Gk - Lint, 3)}); int U {mp.nstr(Uint, 12)} vs R {mp.nstr(Rk, 12)} (diff {mp.nstr(Uint - Rk, 3)})")
# control: drop (1 - z) in Q_R
for k in range(1, 5):
    xr, _, _ = radau_from_moments(M8, k)
    rn = [F(float(x)).limit_denominator(10 ** 6) for x in xr[1:]]
    Ubad, _, _, okb, _ = cert(rn, 2, True, drop_factor=True)
    viol = sum(pval(Ubad, z) < F(1) / z ** 2 for z in zgrid)
    _, BR, _, _, _ = cert(rn, 2, True)
    _, _, _, okb2, numb = cert(rn, 2, True, drop_factor=True, keepB=BR)
    check(f"control k={k}: drop (1-z) in Q_R (own Taylor B) breaks U >= z^-2", viol > 0,
          f"violated at {viol}/{len(zgrid)} grid points; with B_R kept, 1-Q B_R not divisible by z^2: {not okb2} (low coeffs {[str(c) for c in numb[:2]]})")

# ------------------------------------------------------------------ Part 4: section 5.5
print("\n=== Part 4 (5.5): explicit indeterminacy H ~ N(0,v), Z = cosh H, X = cosh 2H ===")
mp.mp.dps = 60


def gexp(f, v, mean=0, extra=0):
    """E f(H), H ~ N(0,v), by tanh-sinh on period-length pieces."""
    s = mp.sqrt(v)
    lo, hi = mean - 14 * s - 1 - extra, mean + 14 * s + 1 + extra
    npts = int(min(2000, max(40, (hi - lo) / v)))
    pts = [lo + (hi - lo) * i / npts for i in range(npts + 1)]
    return mp.quad(lambda x: f(x) * mp.exp(-x * x / (2 * v)), pts) / mp.sqrt(2 * mp.pi * v)


TABLE = {mp.mpf(1) / 8: 5.29e-28, mp.mpf(1) / 4: 1.88e-13, mp.mpf(1) / 2: 2.11e-6, mp.mpf(1): 4.20e-3, mp.mpf(2): 1.12e-1}
for v, tab in TABLE.items():
    c = mp.exp(-2 * mp.pi ** 2 / v)
    hs = lambda x: (mp.cos(2 * mp.pi * x / v) - c) / (1 + c)
    worst = mp.mpf(0)
    for j in range(-6, 7):
        val = gexp(lambda x: mp.exp(j * x) * hs(x), v, mean=j * v)
        worst = max(worst, abs(val) / mp.exp(j * j * v / 2))
    check(f"v={mp.nstr(v, 3)}: E[e^(jH) h*(H)] = 0, j=-6..6", worst < mp.mpf(10) ** -40, f"max |E e^(jH) h*| / E e^(jH) = {mp.nstr(worst, 3)}")
    # moments of mu_+ and mu_- agree directly
    mdiff = max(abs(gexp(lambda x: mp.cosh(2 * x) * mp.cosh(x) ** j * hs(x), v, extra=(j + 2) * v))
                / gexp(lambda x: mp.cosh(2 * x) * mp.cosh(x) ** j, v, extra=(j + 2) * v) for j in range(0, 5))
    xg = [mp.mpf(i) / 50 for i in range(-500, 501)]
    pos = min(min(1 + hs(x), 1 - hs(x)) for x in xg)
    idn = max(abs(mp.cosh(2 * x) / mp.cosh(x) ** 2 - (2 - mp.sech(x) ** 2)) for x in xg)
    Dv = mp.pi ** 2 / (v * mp.sqrt(2 * mp.pi * v)) * (mp.exp(-15 * mp.pi ** 2 / (8 * v)) + 3 * mp.exp(-7 * mp.pi ** 2 / (8 * v)))
    Ip = gexp(lambda x: (2 - mp.sech(x) ** 2) * (1 + hs(x)), v)
    Im = gexp(lambda x: (2 - mp.sech(x) ** 2) * (1 - hs(x)), v)
    Es = gexp(lambda x: mp.sech(x) ** 2, v)
    diff = Ip - Im
    pred = 2 * Dv / (1 + c)
    check(f"v={mp.nstr(v, 3)}: |int z^-2 dmu+ - int z^-2 dmu-| = 2 D_v/(1+c) (5.1)-(5.2); table {tab:.2e}",
          abs(abs(diff) - pred) < 1e-8 * pred and mdiff < 1e-40 and pos >= 0 and idn < 1e-50 and abs(float(pred) - tab) < 0.006 * tab,
          f"quadrature |diff| {mp.nstr(abs(diff), 12)}, formula {mp.nstr(pred, 12)}, rel err {mp.nstr(abs(abs(diff) - pred) / pred, 3)}; "
          f"moment diff (j=0..4) {mp.nstr(mdiff, 3)}; min(1 +- h*) {mp.nstr(pos, 3)}; X/Z^2 identity err {mp.nstr(idn, 3)}")
    sgn_answer = Ip - (2 - Es - Dv / (1 + c))
    sgn_mine = Ip - (2 - Es + Dv / (1 + c))
    print(f"   sign: int z^-2 dmu+ = {mp.nstr(Ip, 20)}; answer's '2 - E sech^2 - D/(1+c)' off by {mp.nstr(sgn_answer, 3)}, "
          f"'2 - E sech^2 + D/(1+c)' off by {mp.nstr(sgn_mine, 3)}")
    if v >= mp.mpf(1) / 2:
        check(f"v={mp.nstr(v, 3)}: SIGN in the displayed int z^-2 dmu_pm = 2 - E sech^2 -/+ D_v/(1+c)", abs(sgn_answer) < 1e-6 * Dv,
              f"answer's sign residual {mp.nstr(sgn_answer, 4)}, flipped-sign residual {mp.nstr(sgn_mine, 4)} (D_v = {mp.nstr(Dv, 4)})")
    # residue check: E[sech^2 H cos(2 pi H/v)] - c E sech^2 = -D_v (my contour computation)
    Ec = gexp(lambda x: mp.sech(x) ** 2 * mp.cos(2 * mp.pi * x / v), v)
    ph = lambda z: mp.exp(-z * z / (2 * v)) / mp.sqrt(2 * mp.pi * v)
    dph = lambda z: -z / v * ph(z)
    resid = c * 2 * mp.pi * 1j * (dph(1j * mp.pi / 2 - 2j * mp.pi) + dph(3j * mp.pi / 2 - 2j * mp.pi))
    print(f"   residues: E[sech^2 cos] - c E sech^2 = {mp.nstr(Ec - c * Es, 15)}; c*2*pi*i*sum Res = {mp.nstr(resid, 15)}; -D_v = {mp.nstr(-Dv, 15)}")

# a moments-only bracket of the base measure must keep width >= the gap: Gauss/Radau on mu_0 = E[X; cosh H in dz]
for v, dps in ((mp.mpf(1), 250), (mp.mpf(1), 500), (mp.mpf(2), 500), (mp.mpf(2), 900), (mp.mpf(1) / 2, 300)):
  with mp.workdps(dps):
      Mv = []
      for j in range(0, 2 * 9 + 1):
          tot = mp.mpf(0)
          for i in range(j + 1):
              for s2 in (2, -2):
                  s = 2 * i - j + s2
                  tot += mp.binomial(j, i) / mp.mpf(2) ** (j + 1) * mp.exp(s * s * v / 2)
          Mv.append(tot)
      c = mp.exp(-2 * mp.pi ** 2 / v)
      Dv = mp.pi ** 2 / (v * mp.sqrt(2 * mp.pi * v)) * (mp.exp(-15 * mp.pi ** 2 / (8 * v)) + 3 * mp.exp(-7 * mp.pi ** 2 / (8 * v)))
      ws_, okall, Gl, Rl = [], True, [], []
      for k in range(1, 10):
          xs, ws, _ = gauss_from_moments(Mv, k)
          xr, wr, _ = radau_from_moments(Mv, k)
          Gl.append(rule(xs, ws, inv2))
          Rl.append(rule(xr, wr, inv2))
          ws_.append(Rl[-1] - Gl[-1])
          ex = max(exactness(xs, ws, Mv, 2 * k - 1), exactness(xr, wr, Mv, 2 * k))
          okall &= bool(min(ws) > 0 and min(wr) > 0 and ex < mp.mpf(10) ** -20)
      with mp.workdps(40):
          tru = 2 - gexp(lambda x: mp.sech(x) ** 2, v)
      check(f"cosh model v={mp.nstr(v, 3)} (dps {dps}): rules valid, G_k <= 2 - E sech^2 <= R_k+1, widths >= 2D_v/(1+c) = {mp.nstr(2 * Dv / (1 + c), 4)} (k=1..9)",
            okall and all(w >= 2 * Dv / (1 + c) for w in ws_) and all(g <= tru + 1e-30 <= r + 2e-30 for g, r in zip(Gl, Rl)),
            f"M_0 = {mp.nstr(Mv[0], 5)}, truth {mp.nstr(tru, 8)}; G_9 {mp.nstr(Gl[-1], 8)} R_10 {mp.nstr(Rl[-1], 8)}; widths " + " ".join(mp.nstr(w, 4) for w in ws_))

print("--- engine-scale variance v (toy T=8): v = ||q||^2 Var(h_u|q=unit)/... at chi_8 quantiles of ||q||")
R8 = toy_R(8)
H8 = center(8)
kap = np.diag(H8 @ R8 @ H8.T)
for p in (0.5, 1e-3, 1e-6, 1e-10):
    q2 = stats.chi2.isf(p, 8) * R8[7, 7]
    vp = q2 * R8[0, 0] / 64 * (1 - 1 / 8)
    vmax = q2 * kap.max() / 64
    Dv = lambda v: math.pi ** 2 / (v * math.sqrt(2 * math.pi * v)) * (math.exp(-15 * math.pi ** 2 / (8 * v)) + 3 * math.exp(-7 * math.pi ** 2 / (8 * v)))
    print(f"   tail {p:.0e}: ||q|| = {math.sqrt(q2):.3f} (||q||^2 = {q2:.2f}); v (prompt approx) = {vp:.4f}, v (max_u (HRH)_uu exact) = {vmax:.4f}; "
          f"gap 2D_v/(1+c) at that v: {2 * Dv(vp) / (1 + math.exp(-2 * math.pi ** 2 / vp)):.2e}")
print(f"   max_u (HRH)_uu = {kap.max():.4f}, min {kap.min():.4f} (prompt approx R_uu(1-1/T) = {0.875:.4f})")

print(f"\n[{time.time() - T0:.0f}s]")
summary()
