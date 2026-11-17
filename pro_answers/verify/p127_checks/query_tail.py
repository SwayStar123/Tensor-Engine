"""Referee check of P127 section 6 (query tails): (6.1) MGF, the (6.2) counterexample, the chi_8 tail (6.3), and the
conditional clip-and-integrate certificate for Omega_tt in the P126 toy (d = 8, theta = 1, T = 8, t = 7)."""
import math
import time
import numpy as np
import mpmath as mp
from scipy import integrate, special, stats
from common import check, summary
from brk_lib import (MomentTable, toy_R, center, gauss_from_moments, radau_from_moments, rule, exactness, truth_gh, D_H)

T0 = time.time()
mp.mp.dps = 30


def tilted(w, x):
    """e^{x w/2} chi^2_8 density(w)."""
    return w ** 3 * math.exp(-(1 - x) * w / 2) / 96.0 if w > 0 else 0.0


# ------------------------------------------------------------------ Part A: (6.1)
print("=== Part A (6.1): unconditional MGF of beta^T h ===")
T = 8
R = toy_R(T)
H = center(T)
K = H @ R @ H.T
Rtt = R[T - 1, T - 1]
L = np.linalg.cholesky(R + 1e-15 * np.eye(T))
rng = np.random.default_rng(61)
dirs = {"e_7": np.eye(T)[7], "e_0": np.eye(T)[0], "e_0 - e_7": np.eye(T)[0] - np.eye(T)[7]}
XS = (0.05, 0.1, 0.2, 0.24, 0.6, 0.95)
XMC = [x for x in XS if x < 0.25]                              # MC variance finite iff E e^{2 beta h} < inf iff 4x < 1
acc = {(nm, x): [0.0, 0.0] for nm in dirs for x in XMC}
NMC = 10_000_000
for _ in range(NMC // 1_000_000):
    q = rng.standard_normal((1_000_000, D_H)) * math.sqrt(Rtt)
    Kk = L @ rng.standard_normal((1_000_000, T, D_H))
    hc = (np.einsum("bc,btc->bt", q, Kk) / D_H) @ H.T          # centered row h
    for nm, b0 in dirs.items():
        base = Rtt * (b0 @ K @ b0) / D_H ** 2
        hb = hc @ b0
        for x in XMC:
            e = np.exp(hb * math.sqrt(x / base))
            acc[(nm, x)][0] += e.sum()
            acc[(nm, x)][1] += (e * e).sum()
for name, b0 in dirs.items():
    for x in XS:
        formula = (1 - x) ** (-D_H / 2)
        quad = integrate.quad(lambda w: tilted(w, x), 0, np.inf, limit=400)[0]
        msg = f"formula {formula:.8f}, chi2 quadrature {quad:.8f}"
        ok = abs(quad - formula) < 1e-8 * formula
        if x in XMC:
            s1, s2_ = acc[(name, x)]
            m = s1 / NMC
            se = math.sqrt((s2_ / NMC - m * m) / NMC)
            msg += f", MC 1e7 {m:.6f} +- {se:.1e} (z {(m - formula) / se:.2f})"
            ok &= abs(m - formula) < 4.5 * se
        check(f"(6.1) beta ~ {name}, x = {x}", ok, msg)
for x in (1.0, 1.02, 1.1):
    tr = [integrate.quad(lambda w: tilted(w, x), 0, W, limit=400)[0] for W in (1e2, 1e3, 1e4)]
    print(f"   x = {x}: truncated chi2 integrals up to w = 1e2, 1e3, 1e4: " + ", ".join(f"{t:.3e}" for t in tr))
    check(f"(6.1) divergence at x = {x} >= 1 (truncated integral grows >10x per decade)", tr[2] > 10 * tr[1] > 100 * tr[0], "")
x = 0.99
check("(6.1) near threshold x = 0.99", abs(integrate.quad(lambda w: tilted(w, x), 0, np.inf, limit=1000)[0] / (1 - x) ** -4 - 1) < 1e-6,
      f"quad {integrate.quad(lambda w: tilted(w, x), 0, np.inf, limit=1000)[0]:.6e} vs {(1 - x) ** -4:.6e}")

# ------------------------------------------------------------------ Part B: (6.2) counterexample
print("\n=== Part B (6.2): repeated-token counterexample, d=8, prefix A^(T-1) B, query at B ===")


class Counter:
    """Conditional on ||q||^2 = rho2: D = g_B - g_A ~ N(0, s2), s2 = 2 rho2/64, h_B = u D, h_A = -D/T, u = 1 - 1/T."""

    def __init__(self, T, n):
        self.T, self.n, self.u = T, n, mp.mpf(1) - mp.mpf(1) / T

    def parts(self, rho2):
        T, u = self.T, self.u
        s2 = 2 * mp.mpf(rho2) / 64
        m = (T - 1) / mp.mpf(T) * mp.exp(s2 / (2 * T * T)) + mp.exp(u * u * s2 / 2) / T
        return s2, m, u * u * s2

    def Z(self, D):
        T = self.T
        return (T - 1) / mp.mpf(T) * mp.exp(-D / T) + mp.exp(self.u * D) / T

    def EXZj(self, s2, j):
        """E[X Z^j], X = y_B^2 = e^{2 u D} (exact lognormal sum)."""
        T, u = self.T, self.u
        return mp.fsum(mp.binomial(j, l) * ((T - 1) / mp.mpf(T)) ** (j - l) * mp.mpf(T) ** -l
                       * mp.exp((2 * u + l * u - mp.mpf(j - l) / T) ** 2 * s2 / 2) for l in range(j + 1))

    def EXS(self, rho2):
        s2, m, _ = self.parts(rho2)
        cm = lambda j: mp.fsum(mp.binomial(j, i) * (-1 / m) ** i * self.EXZj(s2, i) for i in range(j + 1))
        return mp.fsum((j + 1) * cm(j) for j in range(self.n)) / m ** 2

    def gauss(self, f, s2):
        s = mp.sqrt(s2)
        pts = [k * s for k in range(-12, 13)] + [mp.mpf(0)]
        hi = (self.n + 3) * self.u * s2 + 12 * s                # cover the tilted region
        pts = sorted(set(pts + [hi * i / 40 for i in range(41)]))
        return mp.quad(lambda D: f(D) * mp.exp(-D * D / (2 * s2)), pts) / mp.sqrt(2 * mp.pi * s2)

    def EXZ2(self, rho2):
        s2, _, _ = self.parts(rho2)
        return self.gauss(lambda D: mp.exp(2 * self.u * D) / self.Z(D) ** 2, s2)

    def EXR_direct(self, rho2):
        s2, m, _ = self.parts(rho2)
        n = self.n

        def f(D):
            Z = self.Z(D)
            return mp.exp(2 * self.u * D) * (1 - Z / m) ** n * (1 / Z ** 2 + n / (m * Z))
        return self.gauss(f, s2)

    def EXR(self, rho2):
        """(lo, hi) for E[X R_{2,n}(Z;m)|q] = E[X/Z^2] - E[X S_{2,n}] (no cancellation at large vB: max term ~ result)."""
        _, _, vB = self.parts(rho2)
        exs = self.EXS(rho2)
        if float(vB) < 50:
            v = self.EXZ2(rho2) - exs
            return v, v
        return -exs, -exs + self.T ** 2                          # E[X/Z^2] = T^2 E p_B^2 in [0, T^2]


for T_, n_ in ((8, 6), (8, 4), (7, 6)):
    C = Counter(T_, n_)
    worst = mp.mpf(0)
    for rho2 in (4, 16, 64, 128):
        d1 = C.EXR_direct(rho2)
        d2 = C.EXR(rho2)[0]
        worst = max(worst, abs(d1 - d2) / abs(d1))
    check(f"T={T_} n={n_}: E[X R_2n | q] direct quadrature == E[X/Z^2] - exact E[X S_2n] (rho2 = 4..128)", worst < 1e-15, f"max rel diff {mp.nstr(worst, 3)}")

# (6.2) lower bound and growth exponent
for T_, n_ in ((8, 6), (8, 4), (7, 6), (16, 6)):
    C = Counter(T_, n_)
    u2 = float((1 - 1 / T_) ** 2)
    vthr = math.log(2 * T_) / (n_ + 0.5)
    okb, rows = True, []
    for vB in (vthr, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0):
        if vB < vthr:
            continue
        rho2 = vB * 64 / (2 * u2)
        lo = C.EXR(rho2)[0]
        lb = n_ * mp.mpf(T_) ** -(n_ - 1) * mp.mpf(2) ** (-n_ - 1) * mp.exp(n_ * (n_ + 1) * mp.mpf(vB) / 2)
        okb &= lo >= lb
        rows.append(f"vB={vB:.3g}: {mp.nstr(lo, 4)} >= {mp.nstr(lb, 4)} (x{mp.nstr(lo / lb, 3)})")
    check(f"(6.2) lower bound T={T_} n={n_} for vB >= log(2T)/(n+1/2) = {vthr:.3f}", okb, "; ".join(rows))
    v1, v2 = 60.0, 120.0
    l1 = mp.log(C.EXR(v1 * 64 / (2 * u2))[0])
    l2 = mp.log(C.EXR(v2 * 64 / (2 * u2))[0])
    slope = float((l2 - l1) / (v2 - v1))
    check(f"(6.2) growth exponent d log E[XR|q] / d vB -> n(n+1)/2 = {n_ * (n_ + 1) / 2} (T={T_}, n={n_})", abs(slope - n_ * (n_ + 1) / 2) < 0.05,
          f"slope between vB=60 and 120: {slope:.4f}")
# small-vB: E p_B^2 <= 1 (physical observable bounded)
for T_ in (7, 8):
    C = Counter(T_, 6)
    pb = [C.EXZ2(rho2) / T_ ** 2 for rho2 in (1, 8, 64, 256, 1024, 4096)]
    check(f"T={T_}: E[p_B^2 | q] in [0,1] for rho2 = 1..4096", all(0 <= p <= 1 for p in pb), " ".join(mp.nstr(p, 5) for p in pb))

# outer chi^2_8 integral, truncated
print("--- truncated outer integrals I(W) = int_0^W E[X R_2n | rho2] chi2_8(rho2) d rho2")


def log_integrand(C, rho2):
    return mp.log(C.EXR(rho2)[0]) + 3 * mp.log(rho2) - rho2 / 2 - mp.log(96)


def trunc_integrals(C, Ws):
    grid = sorted(set(list(np.linspace(0.25, 64, 64)) + list(np.geomspace(64, max(Ws), 140)) + list(Ws)))
    lg = [log_integrand(C, mp.mpf(g)) for g in grid]
    out, acc = {}, mp.mpf(0)
    for i in range(1, len(grid)):
        acc += (grid[i] - grid[i - 1]) * (mp.exp(lg[i]) + mp.exp(lg[i - 1])) / 2
        if grid[i] in Ws:
            out[grid[i]] = acc
    return out, lg[-1] - lg[-2], grid[-1] - grid[-2]


Ws = [100.0, 1000.0, 4000.0, 16000.0, 40000.0]
for T_, n_ in ((8, 6), (16, 6), (8, 4), (7, 6), (8, 8)):
    C = Counter(T_, n_)
    rate = n_ * (n_ + 1) * 2 * (1 - 1 / T_) ** 2 / 128 - 0.5
    crit = n_ * (n_ + 1) * 2 * (1 - 1 / T_) ** 2
    out, dl, dg = trunc_integrals(C, Ws)
    diverge = crit >= 64
    vals = [out[W] for W in Ws]
    grows = vals[-1] > 1e3 * vals[1]
    conv = abs(vals[-1] - vals[-2]) < 1e-6 * abs(vals[-1]) and abs(vals[-2] - vals[-3]) < 1e-3 * abs(vals[-2])
    check(f"T={T_} n={n_}: n(n+1)2(1-1/T)^2 = {crit:.4f} {'>=' if diverge else '<'} 64 -> {'diverges' if diverge else 'converges'}",
          grows if diverge else conv,
          "I(W) for W=" + ",".join(f"{W:g}" for W in Ws) + ": " + ", ".join(mp.nstr(v, 5) for v in vals)
          + f"; asymptotic log-integrand slope {float(dl / dg):.5f} vs predicted rate {rate:.5f}")

print("--- relevance: toy first-block queries and the general divergence threshold n(n+1) kappa R_tt / 64 >= 1")
for T_ in (8, 32):
    Rt = toy_R(T_)
    Ht = center(T_)
    kap = np.diag(Ht @ Rt @ Ht.T).max()
    nmin = next(n for n in range(2, 200, 2) if n * (n + 1) * kap * Rt[-1, -1] / 64 >= 1)
    print(f"   toy T={T_}: query variance R_tt = {Rt[-1, -1]:.8f} (unit), kappa = max_u Var(h_u)/(rho^2/64) = {kap:.4f}; "
          f"smallest even n with divergent sixth-order-type remainder: n = {nmin}; counterexample kappa = 2(1-1/T)^2 = {2 * (1 - 1 / T_) ** 2:.4f}")
# numeric confirmation of the toy's growth exponent n(n+1) kappa/2 at T=8, n=6 (moments of (7.1))
mp.mp.dps = 60
Rt = toy_R(8)
Ht = center(8)
kap = np.diag(Ht @ Rt @ Ht.T).max()
MT6 = MomentTable(Rt, 6)


def toy_EXS(rho2, n):
    with mp.workdps(int(40 + 64 * rho2 / 64 * kap / 2 / 2.3 * 1.2)):
        M = MT6.moments(rho2)
        Sig = rho2 / 64 * np.diag(Ht @ Rt @ Ht.T)
        m = mp.fsum(mp.exp(mp.mpf(s) / 2) for s in Sig) / 8
        cm = lambda j: mp.fsum(mp.binomial(j, i) * (-1 / m) ** i * M[i] for i in range(j + 1))
        return mp.fsum((j + 1) * cm(j) for j in range(n)) / m ** 2


r1, r2 = 4000.0, 8000.0
sl = float((mp.log(-toy_EXS(r2, 4)) - mp.log(-toy_EXS(r1, 4))) / (r2 - r1))
check("toy T=8, n=4: log|E X S_2,4| slope in rho2 -> n(n+1) kappa/128", abs(sl - 20 * kap / 128) < 0.02 * 20 * kap / 128,
      f"slope {sl:.5f} vs {20 * kap / 128:.5f} (chi2 decay 0.5)")

# ------------------------------------------------------------------ Part C: chi_8 tail and (6.3)
print("\n=== Part C: chi_8 tail and (6.3) ===")
tail = lambda r: math.exp(-r * r / 2) * (1 + r * r / 2 + r ** 4 / 8 + r ** 6 / 48)
for r in (2.0, 4.0, 8.0):
    check(f"Pr(chi_8 > {r}) closed form", abs(tail(r) - stats.chi.sf(r, 8)) < 1e-12 * stats.chi.sf(r, 8), f"{tail(r):.6e} vs scipy {stats.chi.sf(r, 8):.6e}")
check("Pr(R > 8) < 7.61e-11", tail(8.0) < 7.61e-11, f"{tail(8.0):.6e}")
for p in (0, 1, 2, 4, 6):
    for r in (4.0, 8.0):
        f63 = 2 ** (p / 2) * float(mp.gammainc((8 + p) / 2, r * r / 2)) / math.gamma(4)
        q = integrate.quad(lambda x: x ** p * stats.chi.pdf(x, 8), r, np.inf, epsabs=0, epsrel=1e-12)[0]
        check(f"(6.3) E[R^{p} 1(R>{r})]", abs(f63 - q) < 1e-9 * q, f"formula {f63:.8e} quad {q:.8e}")

# ------------------------------------------------------------------ Part D: section 6.3 construction for Omega_tt
print("\n=== Part D (6.3): conditional clip-and-integrate certificate for Omega_77, toy T=8 ===")
mp.mp.dps = 110


def causal_a(T):
    return np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]


def omega2(a, Q, K, R, d=D_H):
    """Copied from p126_checks/score_closure.py (answer P126 (67))."""
    KA, RA = a @ K, a @ R
    aKa = np.einsum("tu,tu->t", a, KA)
    Qd = np.diag(Q)
    bKb = np.diag(K)[None, :] - 2 * KA + aKa[:, None]
    trDK = a @ np.diag(K) - aKa
    g = (Qd / d)[:, None] * a * (bKb - trDK[:, None])
    tr = ((a @ (R * K) @ a.T)
          - np.einsum("tv,sv,tv->ts", RA, a, KA)
          - np.einsum("su,tu,su->ts", KA, a, RA)
          + (a @ R @ a.T) * (a @ K @ a.T))
    G = g @ R @ a.T
    return Q / d * tr + 0.5 * (G + G.T)


T, t = 8, 7
R = toy_R(T)
a = causal_a(T)
Om0 = (a @ R @ a.T)[t, t]
Om2 = omega2(a, R, R, R)[t, t]
MT = MomentTable(R, 10)
Rmax = R.max()
rmax = 8 * math.sqrt(R[t, t])
KK = 5


def cert(nr):
    x, w = np.polynomial.legendre.leggauss(nr)
    rho = (x + 1) / 2 * rmax
    w = w / 2 * rmax
    dens = stats.chi.pdf(rho / math.sqrt(R[t, t]), 8) / math.sqrt(R[t, t])
    lo = hi = semi = 0.0
    wid = []
    kused = []
    for r_, w_, f_ in zip(rho, w, dens):
        M = MT.moments(r_ * r_)
        G, U = 0.0, Rmax
        for k in range(KK, 0, -1):                               # largest k whose rules are numerically valid
            try:
                xs, ws, im = gauss_from_moments(M, k)
                xr, wr, imr = radau_from_moments(M, k)
            except ZeroDivisionError:
                continue
            if (im < 1e-40 and imr < 1e-40 and min(ws) > 0 and min(wr) > 0 and min(xs) > 1 and min(xr[1:]) > 1
                    and exactness(xs, ws, M, 2 * k - 1) < 1e-40 and exactness(xr, wr, M, 2 * k) < 1e-40):
                G = max(0.0, float(rule(xs, ws, lambda z: z ** -2)))
                U = min(Rmax, float(rule(xr, wr, lambda z: z ** -2)))
                kused.append(k)
                break
        lo += w_ * f_ * G
        hi += w_ * f_ * U
        semi += w_ * f_ * truth_gh(R, r_ * r_, 8)
        wid.append((r_, U - G))
    tl = tail(8.0) * Rmax
    print(f'   GL-{nr}: k used per node: {kused}')
    return lo, hi + tl, semi, wid, tl


lo40, hi40, semi40, wid, tl = cert(40)
lo60, hi60, semi60, _, _ = cert(60)
print(f"   GL-40: [{lo40:.10f}, {hi40:.10f}] width {hi40 - lo40:.3e} (tail term {tl:.2e}); GL-60: [{lo60:.10f}, {hi60:.10f}]; "
      f"GL 40 vs 60 change: lo {abs(lo40 - lo60):.1e}, hi {abs(hi40 - hi60):.1e}")
print("   conditional width (k=5) at rho: " + ", ".join(f"{r_:.2f}:{w_:.1e}" for r_, w_ in wid[::4]))
print(f"   GH(8^7)-in-rho semi-exact Omega_77 = {semi40:.10f} (GL60 {semi60:.10f})")
# head MC
rng = np.random.default_rng(633)
Lr = np.linalg.cholesky(R + 1e-15 * np.eye(T))
N, s, s2 = 0, 0.0, 0.0
while N < 40_000_000:
    B = 1_000_000
    q = rng.standard_normal((B, D_H)) * math.sqrt(R[t, t])
    Kk = Lr @ rng.standard_normal((B, T, D_H))
    g = np.einsum("bc,btc->bt", q, Kk) / D_H
    vals = []
    for sg in (1, -1):
        e = np.exp(sg * g - (sg * g).max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        vals.append(np.einsum("bi,ij,bj->b", p, R, p))
    v = (vals[0] + vals[1]) / 2
    s += v.sum()
    s2 += (v * v).sum()
    N += B
mc = s / N
se = math.sqrt((s2 / N - mc * mc) / N)
print(f"   head MC (4e7 heads, antithetic): Omega_77 = {mc:.10f} +- {se:.1e}")
check("(6.3) certificate contains head MC", lo40 - 4 * se <= mc <= hi40 + 4 * se, f"[{lo40:.10f}, {hi40:.10f}] vs {mc:.10f}")
check("(6.3) certificate contains GH semi-exact value", lo40 <= semi40 <= hi40, f"{semi40:.10f}")
clos = Om0 + Om2
err = semi40 - clos
print(f"   closure Omega0 + Omega2 = {Om0:.10f} + {Om2:.10f} = {clos:.10f}; Omega_77 - closure = {err:.3e} = {err / Om2 * 100:.2f}% of theta^2 Omega2 "
      f"(MC-based {(mc - clos) / Om2 * 100:.2f}% +- {se / Om2 * 100:.2f}%)")
check("(6.3) certified interval excludes the closure value and resolves its error to <10% of itself",
      not (lo40 <= clos <= hi40) and (hi40 - lo40) < 0.1 * abs(err),
      f"certified width {hi40 - lo40:.3e} vs closure error {abs(err):.3e} (ratio {(hi40 - lo40) / abs(err):.3f}); "
      f"certified closure error in [{(lo40 - clos) / Om2 * 100:.3f}%, {(hi40 - clos) / Om2 * 100:.3f}%] of Omega2")
print(f"\n[{time.time() - T0:.0f}s]")
summary()
