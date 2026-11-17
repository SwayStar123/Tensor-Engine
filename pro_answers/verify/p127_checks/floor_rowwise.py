"""P127 sections 2-3: Jensen-floor remainder, hypercontractive and O(T^2) bounds (toy of P126, d=8, theta=1)."""
import math
import time
import numpy as np
import mpmath as mp
from scipy import special, integrate
from common import check, summary
from floor_lib import (toy_R, row_sigma, moments_mp, moments_f64, pair_monos, central_from_raw, S_poly_moment,
                       A_rn, S_rn, R_exact, D_p, gauss_sampler, gh_rule, mc_stats, multisets)

rng = np.random.default_rng(12345)
t0 = time.time()
NMC = 10_000_000
CH = 1_000_000

# ---------------------------------------------------------------- (2.1)-(2.3) algebra
print("=== (2.1) identity, mpmath dps 40")
mp.mp.dps = 40
worst = mp.mpf(0)
nbig = 0
for r in range(1, 5):
    for n in range(1, 9):
        for _ in range(40):
            m = mp.mpf(rng.uniform(0.3, 6))
            z = mp.mpf(rng.uniform(0.01, 4)) * m * (3 if rng.random() < 0.5 else 1)
            nbig += abs(1 - z / m) > 1
            S = m ** -r * mp.fsum(mp.binomial(r + j - 1, j) * (1 - z / m) ** j for j in range(n))
            lhs = z ** -r - S
            rhs = (1 - z / m) ** n * mp.fsum(mp.binomial(n + j - 1, j) * m ** -j * z ** (j - r) for j in range(r))
            worst = max(worst, abs(lhs - rhs) / max(abs(lhs), abs(z ** -r), mp.mpf(1)))
check("(2.1) identity r=1..4, n=1..8 (even and odd), random z>0, m>0", worst < 1e-25,
      f"max rel err {mp.nstr(worst, 3)}, cases with |1-z/m|>1: {nbig}/1280")

print("=== (2.2) sign and A_{r,n}(m) bound on z>=1")
zs = np.concatenate([np.linspace(1, 3, 400), np.geomspace(3, 200, 400)])
ok_even, worst_ratio = True, 0.0
for r in range(1, 5):
    for n in (2, 4, 6, 8):
        for m in (1.0, 1.01, 1.3, 2.0, 5.0):
            for z in zs:
                rem = float(R_exact(mp.mpf(z), mp.mpf(m), r, n))
                bnd = A_rn(r, n, m) * (1 - z / m) ** n
                ok_even &= (rem >= 0) and rem <= bnd * (1 + 1e-12)
                if bnd > 0:
                    worst_ratio = max(worst_ratio, rem / bnd)
            ok_even &= A_rn(r, n, m) <= math.comb(n + r - 1, r - 1) + 1e-12
check("(2.2) 0<=rem<=A(1-z/m)^n on z>=1, n even, m>=1; A<=binom(n+r-1,r-1)", ok_even,
      f"max rem/bound {worst_ratio:.6f} (->1 as z->1)")
neg_odd = min(float(R_exact(mp.mpf(z), mp.mpf(1.3), 2, 3)) for z in zs)
check("CONTROL (2.2) sign fails for odd n (must fire: min remainder < 0)", neg_odd < 0, f"min rem r=2,n=3,m=1.3: {neg_odd:.3e}")
zlow = 0.2
rem_low = float(R_exact(mp.mpf(zlow), mp.mpf(1.0), 2, 2))
check("CONTROL (2.2) A-bound fails for z<1 (must fire)", rem_low > A_rn(2, 2, 1.0) * (1 - zlow) ** 2,
      f"z=0.2,m=1,r=2,n=2: rem {rem_low:.4f} > bound {A_rn(2, 2, 1.0) * 0.64:.4f}")
check("CONTROL A_{4,6}(m)<=84 needs m>=1 (m=0.5 must exceed)", A_rn(4, 6, 0.5) > 84, f"A_46(0.5)={A_rn(4, 6, 0.5):.1f}")
a46 = [A_rn(4, 6, m) for m in np.linspace(1, 10, 1000)]
explicit = [1 + 6 / m + 21 / m ** 2 + 56 / m ** 3 for m in np.linspace(1, 10, 1000)]
check("(2.3) A_{4,6}(m) explicit formula and max over m>=1 is 84", max(a46) <= 84 + 1e-12 and np.allclose(a46, explicit),
      f"max {max(a46):.6f} at m=1")
w23 = 0.0
for n in (2, 4, 6):
    for _ in range(200):
        m, z = rng.uniform(1, 3), rng.uniform(0.05, 20)
        w23 = max(w23, abs(R_exact(z, m, 2, n) - (1 - z / m) ** n * (1 / z ** 2 + n / (m * z))) / max(1e-300, abs(R_exact(z, m, 2, n))))
check("(2.3) r=2 form equals (2.1)", w23 < 1e-9, f"max rel diff {w23:.2e}")


# ---------------------------------------------------------------- (2.4)-(2.7) conditional on rho
def cond_exact(T, rho2, nmax=6, dps=50):
    R = toy_R(T)
    Sig, a = row_sigma(R, T, rho2)
    mp.mp.dps = dps
    m = mp.fsum(mp.mpf(float(a[i])) * mp.exp(mp.mpf(float(Sig[i, i])) / 2) for i in range(T))
    p1 = {(0, T - 1): a[0] * a[T - 1]}
    p2 = {(u, v): R[u, v] * a[u] * a[v] for u in range(T) for v in range(T)}
    M1 = moments_mp(Sig, a, pair_monos(p1), nmax, dps)
    M2 = moments_mp(Sig, a, pair_monos(p2), nmax, dps)
    return R, Sig, a, m, M1, M2


def mc_row(Sig, a, R, m, ns, N=NMC, seed=0):
    """MC: X1 = p_0 p_{T-1}, X2 = p^T R p. Returns per-observable dict of statistics."""
    r = np.random.default_rng(seed)
    L = gauss_sampler(Sig)
    T = len(a)
    keys = ["truth"] + [f"rem{n}" for n in ns] + [f"Xdn{n}" for n in ns] + [f"XS{n}" for n in ns]
    acc = {o: {k: [0.0, 0.0] for k in keys} for o in ("X1", "X2")}
    zmin = np.inf
    for _ in range(N // CH):
        h = r.standard_normal((CH, L.shape[1])) @ L.T
        y = np.exp(h)
        u = y * a
        Z = u.sum(1)
        zmin = min(zmin, Z.min())
        X = {"X1": u[:, 0] * u[:, T - 1], "X2": np.einsum('ci,ij,cj->c', u, R, u)}
        d = 1 - Z / m
        for o, Xo in X.items():
            vals = {"truth": Xo / Z ** 2}
            for n in ns:
                vals[f"rem{n}"] = Xo * d ** n * (1 / Z ** 2 + n / (m * Z))
                vals[f"Xdn{n}"] = Xo * d ** n
                vals[f"XS{n}"] = Xo * sum((j + 1) * d ** j for j in range(n)) / m ** 2
            for k, v in vals.items():
                acc[o][k][0] += v.sum()
                acc[o][k][1] += (v ** 2).sum()
    out = {}
    for o in acc:
        out[o] = {}
        for k, (s1, s2) in acc[o].items():
            mu = s1 / N
            out[o][k] = (mu, math.sqrt(max(s2 / N - mu ** 2, 0) / N))
    return out, zmin


print("=== (2.4)-(2.7) conditional on rho: exact moments (mpmath) + 1e7 MC")
NS = (2, 4, 6)
table = []
allZ1 = True
for T in range(3, 9):
    for rho2 in (4.0, 8.0, 16.0, 32.0):
        R, Sig, a, m, M1, M2 = cond_exact(T, rho2)
        mf = float(m)
        res, zmin = mc_row(Sig, a, R, mf, NS, seed=T * 100 + int(rho2))
        allZ1 &= zmin >= 1 - 1e-12
        for o, M in (("X1", M1), ("X2", M2)):
            for n in NS:
                Lw = S_poly_moment(M, m, 2, n)
                Xd, canc = central_from_raw(M, m, n)
                Xd64, _ = central_from_raw([float(x) for x in M], mf, n)
                B = (1 + n / m) * Xd
                truth, se_t = res[o]["truth"]
                rem, se_r = res[o]["rem%d" % n]
                xdmc, se_x = res[o]["Xdn%d" % n]
                xsmc, se_s = res[o]["XS%d" % n]
                table.append(dict(T=T, rho2=rho2, o=o, n=n, m=mf, L=float(Lw), B=float(B), Xd=float(Xd), canc=float(canc),
                                  f64err=abs(Xd64 - float(Xd)) / abs(float(Xd)), truth=truth, se_t=se_t, rem=rem, se_r=se_r,
                                  xdmc=xdmc, se_x=se_x, xsmc=xsmc, se_s=se_s, Mabs=float(M[0])))
    print(f"  T={T} done ({time.time() - t0:.0f}s)", flush=True)
check("Z>=1 in all MC samples (Jensen floor), hence m=E[Z|q]>=1", allZ1, "min Z over all runs >= 1")

print("  T rho2 obs n | m | exact lower E[XS] | exact bound (1+n/m)E[Xd^n] | MC truth (se) | MC rem (se) | rem/bound |"
      " MC E[Xd^n] vs exact (z) | cancel | f64 relerr")
z_moment, z_lower, z_heavy, z_contain, ratios = 0.0, 0.0, 0.0, True, []
for e in table:
    zx = abs(e["xdmc"] - e["Xd"]) / max(e["se_x"], 1e-300)
    zs = abs(e["xsmc"] - e["L"]) / max(e["se_s"], 1e-300)
    if e["rho2"] <= 16:
        z_moment = max(z_moment, zx)
        z_lower = max(z_lower, zs)
    else:
        z_heavy = max(z_heavy, zx, zs)
    z_contain &= (e["truth"] >= e["L"] - 4 * e["se_t"]) and (e["truth"] <= e["L"] + e["B"] + 4 * e["se_t"])
    z_contain &= (e["rem"] >= -4 * e["se_r"]) and (e["rem"] <= e["B"] + 4 * e["se_r"])
    ratios.append((e["T"], e["rho2"], e["o"], e["n"], e["rem"] / e["B"]))
    print(f"  {e['T']} {e['rho2']:4.0f} {e['o']} {e['n']} | {e['m']:.5f} | {e['L']:.10e} | {e['B']:.3e} | {e['truth']:.8e} ({e['se_t']:.1e})"
          f" | {e['rem']:.3e} ({e['se_r']:.1e}) | {e['rem'] / e['B']:.3f} | {zx:.2f} | {e['canc']:.1e} | {e['f64err']:.1e}")
check("(2.6)/(2.7) exact E[X(1-Z/m)^n] agrees with 1e7 MC (max |z|, rho2<=16)", z_moment < 4.5, f"max |z| = {z_moment:.2f} over {len(table)} cases")
check("(2.6) exact E[X S_2n] agrees with MC of pointwise polynomial (max |z|, rho2<=16)", z_lower < 4.5, f"max |z| = {z_lower:.2f}")
print(f"  rho2=32: plain-MC max |z| = {z_heavy:.2f}; X d^n is heavy-tailed there, plain-MC se unreliable -> re-checked by importance sampling in floor_rowwise_is.py")
check("(2.4) bracket [E XS, E XS + (1+n/m)E X d^n] contains MC truth and MC remainder in [0,bound] (4se)", z_contain,
      f"{len(table)} cases")
rr = np.array([x[4] for x in ratios])
print(f"  rem/bound range over T=3..8, rho2=4..32, n=2,4,6: [{rr.min():.3f}, {rr.max():.3f}]")
for n in NS:
    sel = [x for x in ratios if x[3] == n]
    print(f"  n={n}: rem/bound min {min(x[4] for x in sel):.3f} max {max(x[4] for x in sel):.3f}")
# coefficient controls
ctrl = [e for e in table if e["rem"] - 4 * e["se_r"] > e["Xd"] * 1.0]
check("CONTROL coefficient 1 in place of 1+n/m (must be violated somewhere)", len(ctrl) > 0,
      f"{len(ctrl)}/{len(table)} cases with true remainder > 1*E[X d^n]")
cmp = [(e["T"], e["rho2"], e["n"], (e["n"] + 1) * e["m"] ** e["n"] / (1 + e["n"] / e["m"])) for e in table if e["o"] == "X1"]
print("  prompt coefficient (n+1)m^n / answer coefficient (1+n/m): range "
      f"[{min(c[3] for c in cmp):.3f}, {max(c[3] for c in cmp):.3f}]")
check("answer coefficient 1+n/m <= prompt (n+1)m^n (m>=1)", all(c[3] >= 1 for c in cmp), "all cases")
canc = np.array([e["canc"] for e in table])
f64 = np.array([e["f64err"] for e in table])
print(f"  cancellation factor sum|terms|/|E X d^n|: max {canc.max():.2e} (n=6, small rho); float64 rel err max {f64.max():.2e}")
check("float64 evaluation of (2.7) loses accuracy ~ cancellation*eps (answer's warning is real)", f64.max() > 1e-12,
      f"max float64 rel err {f64.max():.2e}, max cancellation {canc.max():.2e}")

# odd-n control on the lower bound: is E[X S_{2,3}] above the truth?
print("=== CONTROL: odd n lower bound (n=3,5) via Gauss-Hermite truth at T=3,4")


def gh_truth(T, rho2, npts):
    R = toy_R(T)
    Sig, a = row_sigma(R, T, rho2)
    L = gauss_sampler(Sig)
    h, w = gh_rule(L, npts)
    y = np.exp(h)
    u = y * a
    Z = u.sum(1)
    X1 = u[:, 0] * u[:, T - 1]
    X2 = np.einsum('ci,ij,cj->c', u, R, u)
    return R, Sig, a, Z, w, X1, X2


for T, npts in ((3, 120), (4, 48)):
    for rho2 in (8.0, 32.0):
        R, Sig, a, Z, w, X1, X2 = gh_truth(T, rho2, npts)
        _, _, _, Zb, wb, X1b, X2b = gh_truth(T, rho2, npts - 16)
        _, _, _, m, M1, M2 = cond_exact(T, rho2, nmax=7)
        mf = float(m)
        for o, Xo, Xob, M in (("X1", X1, X1b, M1), ("X2", X2, X2b, M2)):
            tr = float(w @ (Xo / Z ** 2))
            trb = float(wb @ (Xob / Zb ** 2))
            for n in (2, 3, 4, 5, 6):
                Lw = float(S_poly_moment(M, m, 2, n))
                remq = float(w @ (Xo * R_exact(Z, mf, 2, n)))
                remqb = float(wb @ (Xob * R_exact(Zb, mf, 2, n)))
                Xd = float(central_from_raw(M, m, n)[0])
                B = (1 + n / mf) * Xd
                line = (f"T={T} rho2={rho2:.0f} {o} n={n}: GH truth {tr:.15e} (GH conv {abs(tr - trb):.1e}) lower {Lw:.15e} "
                        f"true rem {tr - Lw:.4e} (direct GH {remq:.4e}, conv {abs(remq - remqb):.1e}) bound {B:.4e} ratio {(tr - Lw) / B if n % 2 == 0 else float('nan'):.4f}")
                if n % 2 == 0:
                    check(f"(2.4) GH bracket T={T} rho2={rho2:.0f} {o} n={n}", 0 <= remq <= B and abs((tr - Lw) - remq) < 1e-12 + 1e-6 * remq, line)
                else:
                    check(f"CONTROL odd n lower bound fails T={T} rho2={rho2:.0f} {o} n={n} (must fire: truth < E[XS])", tr - Lw < 0, line)

# ---------------------------------------------------------------- larger T by MC
print("=== larger T (16, 32) by 1e7 MC: true remainder vs bound (both MC on same samples) + (3.3)")
for T in (16, 32):
    R = toy_R(T)
    for rho2 in (4.0, 8.0, 16.0, 32.0):
        Sig, a = row_sigma(R, T, rho2)
        m = float(a @ np.exp(np.diag(Sig) / 2))
        res, zmin = mc_row(Sig, a, R, m, NS, seed=T * 1000 + int(rho2))
        for o in ("X1", "X2"):
            for n in NS:
                rem, se_r = res[o]["rem%d" % n]
                xd, se_x = res[o]["Xdn%d" % n]
                B = (1 + n / m) * xd
                extra = ""
                if o == "X2":
                    D = {p: D_p(Sig, a, p)[0] for p in (n - 1, n)}
                    b33 = (n + 1) * D[n - 1] ** (n / 2) + n * D[n] ** ((n + 1) / 2)
                    extra = f" | (3.3) bound (K=1) {b33:.3e}, (3.3)/true {b33 / rem:.1f}"
                print(f"  T={T} rho2={rho2:.0f} {o} n={n}: m={m:.6f} truth {res[o]['truth'][0]:.6e} rem {rem:.3e}({se_r:.1e}) "
                      f"(2.4)bound {B:.3e}({(1 + n / m) * se_x:.1e}) ratio {rem / B:.3f}{extra}")
                check(f"(2.4) T={T} rho2={rho2:.0f} {o} n={n} remainder in [0, bound]", -4 * se_r <= rem <= B + 4 * (se_r + (1 + n / m) * se_x),
                      f"rem {rem:.3e} bound {B:.3e}")
print(f"  ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- unconditional, Gauss-Laguerre in rho^2/2
print("=== unconditional Omega_tt at T=8 (rho ~ chi_8): GL quadrature of conditional brackets vs direct head MC")
T = 8
R = toy_R(T)
Sig1, a = row_sigma(R, T, 1.0)
p2 = {(u, v): R[u, v] * a[u] * a[v] for u in range(T) for v in range(T)}


def cond_bracket(rho2, n_list=NS):
    Sig = Sig1 * rho2
    mp.mp.dps = 60
    m = mp.fsum(mp.mpf(float(a[i])) * mp.exp(mp.mpf(float(Sig[i, i])) / 2) for i in range(T))
    M = moments_mp(Sig, a, pair_monos(p2), max(n_list), 60)
    out = {}
    for n in n_list:
        Lw = S_poly_moment(M, m, 2, n)
        B = (1 + n / m) * central_from_raw(M, m, n)[0]
        out[n] = (float(Lw), float(Lw + B))
    return out


NGL = 24
xg, wg = special.roots_genlaguerre(NGL, 3)
wg = wg / math.gamma(4)
brs = [cond_bracket(2 * x) for x in xg]
gl = {}
for n in NS:
    lo_raw = sum(w * b[n][0] for w, b in zip(wg, brs))
    hi_raw = sum(w * b[n][1] for w, b in zip(wg, brs))
    lo = sum(w * min(max(b[n][0], 0.0), 1.0) for w, b in zip(wg, brs))
    hi = sum(w * min(max(b[n][1], 0.0), 1.0) for w, b in zip(wg, brs))
    gl[n] = (lo, hi)
    print(f"  GL{NGL} n={n}: raw [{lo_raw:.10e}, {hi_raw:.10e}]  clipped to [0,1]: [{lo:.10e}, {hi:.10e}] width {hi - lo:.2e}")
    print(f"     largest node rho^2={2 * xg[-1]:.1f}: conditional bracket {brs[-1][n]}")
# validated-style quadrature on rho<=8 plus tail bound 7.61e-11 (sec 6.3)
xs_, ws_ = special.roots_legendre(40)
xs, ws = 16 * (xs_ + 1), 16 * ws_
brl = [cond_bracket(2 * x) for x in xs]
quad = {}
for n in NS:
    dens = [w * x ** 3 * math.exp(-x) / 6 for x, w in zip(xs, ws)]
    lo = sum(dw * min(max(b[n][0], 0.0), 1.0) for dw, b in zip(dens, brl))
    hi = sum(dw * min(max(b[n][1], 0.0), 1.0) for dw, b in zip(dens, brl)) + 7.61e-11
    quad[n] = (lo, hi)
    print(f"  Gauss-Legendre(40) on rho in [0,8] + tail: n={n}: [{lo:.10e}, {hi:.10e}]")
print(f"  ({time.time() - t0:.0f}s)")
# direct head MC: q ~ N(0, R_tt I_8), keys per channel ~ N(0,R)
Lk = np.linalg.cholesky(R + 1e-15 * np.eye(T))
r2 = np.random.default_rng(777)
NH = NMC
s1 = s2 = 0.0
rems = {n: [0.0, 0.0] for n in NS}
dsig = np.diag(Sig1)
for _ in range(NH // 500_000):
    nb = 500_000
    q = r2.standard_normal((nb, 8)) * math.sqrt(R[T - 1, T - 1])
    Kk = np.einsum('ij,cjk->cik', Lk, r2.standard_normal((nb, T, 8)))
    g = np.einsum('cik,ck->ci', Kk, q) / 8
    hcent = g - g @ a[:, None]
    y = np.exp(hcent)
    u = y * a
    Z = u.sum(1)
    p = u / Z[:, None]
    om = np.einsum('ci,ij,cj->c', p, R, p)
    s1 += om.sum()
    s2 += (om ** 2).sum()
    rho2 = (q ** 2).sum(1)
    mq = np.exp(np.outer(rho2, dsig) / 2) @ a
    X = om * Z ** 2
    dd = 1 - Z / mq
    for n in NS:
        v = X * dd ** n * (1 / Z ** 2 + n / (mq * Z))
        rems[n][0] += v.sum()
        rems[n][1] += (v ** 2).sum()
mu = s1 / NH
se = math.sqrt((s2 / NH - mu ** 2) / NH)
print(f"  direct head MC Omega_tt (T=8, t=T): {mu:.10e} +- {se:.1e}")
for n in NS:
    rm = rems[n][0] / NH
    rse = math.sqrt(max(rems[n][1] / NH - rm ** 2, 0) / NH)
    print(f"  n={n}: MC unconditional remainder {rm:.3e} ({rse:.1e}); GL bracket width {gl[n][1] - gl[n][0]:.3e}")
    check(f"unconditional GL bracket n={n} contains head-MC Omega_tt (4se)", gl[n][0] - 4 * se <= mu <= gl[n][1] + 4 * se,
          f"[{gl[n][0]:.10e}, {gl[n][1]:.10e}] vs {mu:.10e}+-{se:.1e}")
    check(f"unconditional GL-on-[0,8]+tail bracket n={n} contains head-MC Omega_tt (4se)", quad[n][0] - 4 * se <= mu <= quad[n][1] + 4 * se,
          f"[{quad[n][0]:.10e}, {quad[n][1]:.10e}]")
print(f"  ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- (3.2) hypercontractive
print("=== (3.2) ||Z/m-1||_q <= sqrt(D_{q-1})")


def rand_cov(T, vmax, r):
    G = r.standard_normal((T, T))
    S = G @ G.T
    return S * vmax / np.diag(S).max()


cases = []
for T, rho2 in ((8, 8.0), (8, 32.0), (5, 64.0)):
    Sig, a = row_sigma(toy_R(T), T, rho2)
    cases.append((f"toy T={T} rho2={rho2:.0f}", Sig, a))
for v in (0.1, 0.5, 1.5):
    for k in range(2):
        a = rng.dirichlet(np.ones(4))
        cases.append((f"Wishart T=4 vmax={v} #{k}", rand_cov(4, v, rng), a))
s = np.array([1, -1, 1, -1.0])
cases.append(("rank-1 +-1 (cosh) v=1", np.outer(s, s), np.full(4, 0.25)))
cases.append(("heavy single coord var 2, a=0.02", np.diag([2.0, 0.05, 0.05]), np.array([0.02, 0.49, 0.49])))
viol_D1 = []
for name, Sig, a in cases:
    T = len(a)
    mp.mp.dps = 50
    m = mp.fsum(mp.mpf(float(a[i])) * mp.exp(mp.mpf(float(Sig[i, i])) / 2) for i in range(T))
    jmax = 8 if T <= 5 else 8
    MZ = moments_mp(Sig, a, [(1.0, {})], jmax, 50)
    L = gauss_sampler(Sig)
    r = np.random.default_rng(len(name))
    accq = np.zeros(9)
    N = 4_000_000
    for _ in range(N // CH):
        Zs = np.exp(r.standard_normal((CH, L.shape[1])) @ L.T) @ a
        dz = np.abs(Zs / float(m) - 1)
        for q in range(2, 9):
            accq[q] += (dz ** q).sum()
    for q in range(2, 9):
        Dq = D_p(Sig, a, q - 1)[0]
        if q % 2 == 0:
            nq = float(central_from_raw(MZ, m, q)[0]) ** (1 / q)
            src = "exact"
        else:
            nq = (accq[q] / N) ** (1 / q)
            src = "MC4e6"
        ok = nq <= math.sqrt(Dq) * (1 + (1e-10 if q % 2 == 0 else 0.02))  # q=2 is an equality
        D1 = D_p(Sig, a, 1)[0]
        if nq > math.sqrt(D1) * (1.02 if q % 2 else 1.0):
            viol_D1.append((name, q, nq / math.sqrt(D1)))
        check(f"(3.2) {name} q={q}", ok, f"||Z/m-1||_{q} = {nq:.5e} ({src}), sqrt(D_{q - 1}) = {math.sqrt(Dq):.5e}, ratio {nq / math.sqrt(Dq):.4f}")
check("CONTROL (3.2) with D_1 in place of D_{q-1} (must be violated somewhere)", len(viol_D1) > 0,
      f"{len(viol_D1)} violations; worst {max(viol_D1, key=lambda x: x[2]) if viol_D1 else None}")
print(f"  ({time.time() - t0:.0f}s)")

# ---------------------------------------------------------------- (3.3) vs true remainder at T=8 (exact lower + GH-free MC)
print("=== (3.3) bound vs true conditional remainder, X = p^T R p, K = max|R_ij|")
for e in table:
    if e["o"] == "X2" and e["T"] == 8:
        Sig, a = row_sigma(toy_R(8), 8, e["rho2"])
        n = e["n"]
        K = np.abs(toy_R(8)).max()
        b33 = K * ((n + 1) * D_p(Sig, a, n - 1)[0] ** (n / 2) + n * D_p(Sig, a, n)[0] ** ((n + 1) / 2))
        ok = b33 >= e["rem"] - 4 * e["se_r"] and b33 >= e["B"] * 0
        check(f"(3.3) T=8 rho2={e['rho2']:.0f} n={n}", ok,
              f"true rem {e['rem']:.3e}({e['se_r']:.1e}), (2.4) exact bound {e['B']:.3e}, (3.3) {b33:.3e}, (3.3)/true {b33 / e['rem']:.1f}")

# ---------------------------------------------------------------- (3.4) marked version
print("=== (3.4) marked numerator e^{beta.h}")
for T, rho2, beta in ((8, 8.0, {0: 1, 7: 1}), (8, 8.0, {0: 1, 1: 1, 2: 1, 3: 1}), (8, 32.0, {0: 4}), (5, 64.0, {4: 3})):
    Sig, a = row_sigma(toy_R(T), T, rho2)
    mp.mp.dps = 50
    m = mp.fsum(mp.mpf(float(a[i])) * mp.exp(mp.mpf(float(Sig[i, i])) / 2) for i in range(T))
    M = moments_mp(Sig, a, [(1.0, beta)], 7, 50)
    bvec = np.zeros(T)
    for i, k in beta.items():
        bvec[i] = k
    Sb = Sig @ bvec
    c = a * np.exp(Sb + np.diag(Sig) / 2) / float(m)
    s_ = c.sum()
    EX = math.exp(bvec @ Sig @ bvec / 2)
    check(f"(3.4) tilt constant s = E[XZ]/(E[X] m), T={T} beta={beta}", abs(float(M[1] / (M[0] * m)) - s_) < 1e-10,
          f"s={s_:.10f}, E[XZ]/(E X m)={float(M[1] / (M[0] * m)):.10f}")
    # MC under tilt for odd n: h' ~ N(Sigma beta, Sigma)
    L = gauss_sampler(Sig)
    r = np.random.default_rng(99)
    acc = np.zeros(8)
    N = 4_000_000
    for _ in range(N // CH):
        hz = r.standard_normal((CH, L.shape[1])) @ L.T + Sb
        dz = np.abs(1 - (np.exp(hz) @ a) / float(m))
        for n in range(2, 8):
            acc[n] += (dz ** n).sum()
    for n in range(2, 8):
        tail = (s_ - 1) ** 2 + float(c @ np.expm1((n - 1) * Sig) @ c)
        bnd = EX * tail ** (n / 2)
        bnd_noconst = EX * float(c @ np.expm1((n - 1) * Sig) @ c) ** (n / 2)
        if n % 2 == 0:
            true = float(central_from_raw(M, m, n)[0])
            src = "exact"
        else:
            true = EX * acc[n] / N
            src = "MC tilt"
        check(f"(3.4) T={T} rho2={rho2:.0f} beta={beta} n={n}", true <= bnd * (1 + (0.02 if n % 2 else 1e-10)),
              f"E[X|1-Z/m|^n] {true:.4e} ({src}), bound {bnd:.4e}, ratio {true / bnd:.4f}; without (s-1)^2: {bnd_noconst:.4e} (true/that {true / bnd_noconst:.3f}); s-1={s_ - 1:.3e}")
        if n == 2 and rho2 >= 32:
            check(f"CONTROL (3.4) dropping (s-1)^2 violated at T={T} beta={beta} n=2 (must fire)", true > bnd_noconst,
                  f"true {true:.4e} > {bnd_noconst:.4e}")

# ---------------------------------------------------------------- (3.5)
print("=== (3.5) iid geometry")
worst = 0.0
for T in (1, 2, 3, 5, 8, 32, 256, 4096):
    for v0 in (1 / 64, 1 / 8, 0.5, 2.0):
        Sig = v0 * (np.eye(T) - np.ones((T, T)) / T)
        a = np.full(T, 1 / T)
        for p in range(1, 9):
            Dd, _ = D_p(Sig, a, p) if T <= 512 else (None, None)
            closed = math.exp(p * v0 * (1 - 1 / T)) / T + (1 - 1 / T) * math.exp(-p * v0 / T) - 1
            if Dd is not None:
                worst = max(worst, abs(Dd - closed) / max(abs(closed), 1e-300))
check("(3.5) equality: D_p closed form vs direct sum", worst < 1e-9, f"max rel err {worst:.2e}")
viol = []
for T in list(range(1, 50)) + [64, 128, 256, 1024, 10 ** 5]:
    for A_ in np.concatenate([np.geomspace(1e-4, 50, 300)]):
        lhs = math.exp(-A_ / T) * (1 + math.expm1(A_) / T)
        rhs = 1 + (math.expm1(A_) - A_) / T
        if lhs > rhs * (1 + 1e-13):
            viol.append((T, A_, lhs - rhs))
check("(3.5) inequality e^{-a/T}(1+(e^a-1)/T) <= 1+(e^a-1-a)/T on grid T=1..1e5, a in [1e-4,50]", not viol,
      f"{len(viol)} violations {viol[:3]}")
print("  table v0=1/8, bound/K = (n+1)D_{n-1}^{n/2} + n D_n^{(n+1)/2}:")
target = {(32, 4): 3.42e-5, (32, 6): 3.51e-6, (256, 4): 5.16e-7, (256, 6): 6.56e-9}
for (T, n), tv in target.items():
    v0 = 1 / 8
    Dx = lambda p: math.exp(p * v0 * (1 - 1 / T)) / T + (1 - 1 / T) * math.exp(-p * v0 / T) - 1
    val = (n + 1) * Dx(n - 1) ** (n / 2) + n * Dx(n) ** ((n + 1) / 2)
    check(f"(3.5) table T={T} n={n}", abs(val - tv) / tv < 0.01, f"computed {val:.4e} vs stated {tv:.2e}")

# ---------------------------------------------------------------- exponential moment claim and cosh counterexample
print("=== claim: E e^{beta.h} <= e^{d^2 v/2} for beta>=0 integer of total degree d")
worst, wrong_ctrl = 0.0, 0
for _ in range(3000):
    T = rng.integers(2, 9)
    Sig = rand_cov(T, rng.uniform(0.05, 2), rng)
    v = np.diag(Sig).max()
    dgr = rng.integers(1, 9)
    beta = np.bincount(rng.integers(0, T, dgr), minlength=T)
    lhs = beta @ Sig @ beta / 2
    worst = max(worst, lhs - dgr ** 2 * v / 2)
    wrong_ctrl += lhs > dgr * v / 2 + 1e-12
check("e^{d^2 v/2} bound on nonneg-degree exponential moments", worst <= 1e-12, f"max(log lhs - d^2v/2) = {worst:.2e} (equality for concentrated beta)")
check("CONTROL e^{d v/2} in place of e^{d^2v/2} (must be violated)", wrong_ctrl > 0, f"{wrong_ctrl}/3000 violations")
print("=== cosh counterexample: two opposite scores repeated, Z = cosh H")
vals = []
for T in (2, 8, 64, 512):
    s = np.tile([1.0, -1.0], T // 2)
    Sig_g = 1.0 * np.outer(s, s)
    a = np.full(T, 1 / T)
    Hc = np.eye(T) - np.outer(np.ones(T), a)
    Sig = Hc @ Sig_g @ Hc.T
    D1, m = D_p(Sig, a, 1)
    D5, _ = D_p(Sig, a, 5)
    Gs = np.random.default_rng(5).standard_normal(2_000_000)
    Zs = np.exp(np.outer(Gs, s)).mean(1) if T <= 64 else np.cosh(Gs)
    vals.append((T, D1, D5, np.var(Zs) / m ** 2, np.abs(Zs - np.cosh(Gs)).max()))
    print(f"  T={T}: m={m:.6f} (cosh mean e^0.5={math.exp(.5):.6f}) D_1={D1:.6f} D_5={D5:.4f} MC Var(Z)/m^2={np.var(Zs) / m ** 2:.6f} max|Z-cosh G|={vals[-1][4]:.1e}")
check("cosh counterexample: D_p and Var(Z)/m^2 independent of T", max(v[1] for v in vals) - min(v[1] for v in vals) < 1e-12,
      f"D_1 = {vals[0][1]:.6f} at all T; exact Var cosh/m^2 = {(math.exp(2) + 1) / 2 / math.exp(1) - 1:.6f}")
print(f"total time {time.time() - t0:.0f}s")
summary()
