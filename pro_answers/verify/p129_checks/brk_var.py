"""P129 section 2.4: variance bracket, cosh moment-indeterminacy counterexample, tanh identity, Cov(Z_t, Z_s) formula."""
import numpy as np
import mpmath as mp
from common import check, summary
from brk_core import *

rng = np.random.default_rng(5)

# ------------------------------------------------------------------ variance bracket, exact identity on random atomic measures
mp.mp.dps = 40


def vb(v, w):
    M = mp.fsum(w)
    vb_ = mp.fsum(a * b for a, b in zip(v, w)) / M
    s2 = mp.fsum(a * (b - vb_) ** 2 for a, b in zip(w, v)) / M
    I = mp.fsum(a / b for a, b in zip(w, v))
    return I, M / vb_, M / vb_ + M * s2 / vb_ ** 2, vb_, M, s2


bad = ident = 0
for _ in range(300):
    n = int(rng.integers(2, 8))
    v = [mp.mpf(1 + float(rng.random()) ** 2 * 40) for _ in range(n)]
    w = [mp.mpf(float(rng.random()) + 0.01) for _ in range(n)]
    I, lo, up, vbar, M, s2 = vb(v, w)
    bad += not (lo <= I <= up)
    rhs = mp.fsum(a * (1 / vbar - (b - vbar) / vbar ** 2 + (b - vbar) ** 2 / (vbar ** 2 * b)) for a, b in zip(w, v))
    ident += abs(rhs - I) > mp.mpf(10) ** -30
check("var_bracket_atomic", bad == 0 and ident == 0, f"300 random atomic measures on [1,41]: bracket violations {bad}, identity failures {ident}")
bad = 0
for _ in range(300):
    n = int(rng.integers(2, 8))
    v = [mp.mpf(0.05 + float(rng.random()) * 3) for _ in range(n)]
    w = [mp.mpf(float(rng.random()) + 0.01) for _ in range(n)]
    I, lo, up, *_ = vb(v, w)
    bad += I > up
check("control_var_bracket_v<1", bad > 0, f"supports allowed below 1: upper bound violated in {bad}/300 measures")

R = toy_R()
for pair in PAIRS:
    for node in NODES:
        M = get_moments(pair, node)
        m0, m1, m2 = [to_mp(M[j, j]) for j in range(3)]
        vbar = m1 / m0
        s2 = m2 / m0 - vbar ** 2
        lo, up = m0 / vbar, m0 / vbar + m0 * s2 / vbar ** 2
        tv, se = truth(R, *pair, NODES[node])[0]
        tol = 4 * se + 1e-15
        check(f"var_bracket_toy {pair} {node}", lo <= tv + tol and tv - tol <= up,
              f"truth {tv:.6f}+-{se:.0e} in [{mp.nstr(lo, 7)}, {mp.nstr(up, 7)}], width/value {mp.nstr((up - lo) / tv, 4)}")

# ------------------------------------------------------------------ cosh counterexample
mp.mp.dps = 30


def sech2(x):
    return 1 / mp.cosh(x) ** 2


def dens(x, s2):
    return mp.exp(-x * x / (2 * s2)) / mp.sqrt(2 * mp.pi * s2)


def Eint(f, s2, shift=0, ncut=120):
    s = mp.sqrt(s2)
    Lm = 12 * s + abs(shift) * s2
    pts = [mp.mpf(i) / ncut * 2 * Lm - Lm for i in range(ncut + 1)]
    return mp.quad(lambda x: f(x) * dens(x, s2) * mp.exp(shift * x), pts)


for s2 in (mp.mpf(4), mp.mpf(2), mp.mpf(1), mp.mpf("0.5"), mp.mpf("0.25")):
    k = 2 * mp.pi / s2
    c = mp.exp(-2 * mp.pi ** 2 / s2)
    worst = 0
    for j in range(-6, 7):
        Ej = mp.exp(s2 * j * j / 2)
        val = Eint(lambda x: mp.cos(k * x) - c, s2, shift=j, ncut=int(60 + 2 * k * 12 * mp.sqrt(s2) / mp.pi))
        worst = max(worst, abs(val) / Ej)
    check(f"cosh_moments_s2={s2}", worst < 1e-18, f"max_j |E[e^(jX) h]| / E[e^(jX)] = {mp.nstr(worst, 3)} (j=-6..6, mp.quad)")
for s2 in (mp.mpf("0.1"), mp.mpf("0.05")):
    k = 2 * mp.pi / s2
    c = mp.exp(-2 * mp.pi ** 2 / s2)
    worst = 0
    for j in (-6, 0, 6):
        val = Eint(lambda x: mp.cos(k * x) - c, s2, shift=j, ncut=int(60 + 2 * k * 12 * mp.sqrt(s2) / mp.pi))
        worst = max(worst, abs(val) / mp.exp(s2 * j * j / 2))
    check(f"cosh_moments_s2={s2}", worst < 1e-18, f"max_j |E[e^(jX) h]|/E[e^(jX)] = {mp.nstr(worst, 3)} (j=-6,0,6, mp.quad)")

# positivity of 1 +- h/2 and the gap Delta = E[sech^2 h], via Parseval (non-oscillatory, positive integrand)
mp.mp.dps = 250


def fhat(xi):
    return mp.mpf(2) if xi == 0 else mp.pi * xi / mp.sinh(mp.pi * xi / 2)


def E_sech2_cos(s2, k):
    centre = k
    pts = sorted(set([mp.mpf(0)] + [centre + i * mp.sqrt(1 / s2) for i in range(-12, 13) if centre + i * mp.sqrt(1 / s2) > 0] + [centre * 2 + 60]))
    return mp.quad(lambda xi: fhat(xi) * mp.exp(-s2 * (xi - k) ** 2 / 2), pts) / mp.pi      # (1/2pi) * int over R, integrand even-symmetric part doubled


# validate the Parseval formula against direct quad where direct is feasible (k <= 6.3)
mp.mp.dps = 30
for s2 in (mp.mpf(4), mp.mpf(2), mp.mpf(1)):
    k = 2 * mp.pi / s2
    direct = Eint(lambda x: sech2(x) * mp.cos(k * x), s2, ncut=200)
    # full-line Parseval: (1/2pi) int_R fhat(xi) exp(-s2 (xi-k)^2/2) dxi
    full = mp.quad(lambda xi: fhat(xi) * mp.exp(-s2 * (xi - k) ** 2 / 2), [-mp.inf, -k, 0, k, 2 * k, mp.inf]) / (2 * mp.pi)
    check(f"parseval_s2={s2}", abs(direct - full) < 1e-15 * abs(direct), f"direct {mp.nstr(direct, 12)} vs Parseval {mp.nstr(full, 12)}")

print("sigma^2   k   c=e^{-2pi^2/s2}   E[sech^2]   E[sech^2 cos kX]   Delta=E[sech^2 h]   Delta/E[sech^2]   log10 Delta   -7pi^2/(8 s2) log10")
for s2 in (mp.mpf("0.05"), mp.mpf("0.1"), mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf(1), mp.mpf(2), mp.mpf(4)):
    mp.mp.dps = 250
    k = 2 * mp.pi / s2
    c = mp.exp(-2 * mp.pi ** 2 / s2)
    ec = mp.quad(lambda xi: fhat(xi) * mp.exp(-s2 * (xi - k) ** 2 / 2), [-mp.inf, -k, 0, k / 2, k, 2 * k, mp.inf]) / (2 * mp.pi)
    s = mp.sqrt(s2)
    Es = mp.quad(lambda x: sech2(x) * dens(x, s2), [-12 * s + 12 * s * i / 40 * 2 for i in range(41)] if False else [-14 * s, -7 * s, -3 * s, 0, 3 * s, 7 * s, 14 * s])
    Delta = ec - c * Es
    hmin = min(1 - (1 + c) / 2, 1 - (1 + c) / 2)
    print(f"{mp.nstr(s2, 3):>6} {mp.nstr(k, 5):>9} {mp.nstr(c, 4):>11} {mp.nstr(Es, 8):>10} {mp.nstr(ec, 6):>12} {mp.nstr(Delta, 6):>12} {mp.nstr(Delta / Es, 4):>10} {mp.nstr(mp.log10(Delta), 6):>9} {mp.nstr(-7 * mp.pi ** 2 / (8 * s2) / mp.log(10), 5):>9}")
    check(f"cosh_gap_positive_s2={mp.nstr(s2, 3)}", Delta > 0 and (1 - (1 + c) / 2) > 0, f"Delta = {mp.nstr(Delta, 6)} > 0 and min(1 +- h/2) >= (1-c)/2 = {mp.nstr((1 - c) / 2, 6)} > 0")
mp.mp.dps = 30

# toy operating point: centred score variances Gamma_tt, Gamma_ss on the two query nodes
for node, g in NODES.items():
    G = gamma(R, 7, 6, g)
    print(f"toy node {node}: diag Gamma (row 7) in [{G[:8, :8].diagonal().min():.3f}, {G[:8, :8].diagonal().max():.3f}], largest eigenvalue of Gamma_tt {np.linalg.eigvalsh(G[:8, :8])[-1]:.3f}")

# tanh identity
xs = mp.linspace(-6, 6, 41)
dev = 0
for x in xs:
    p0, p1 = mp.exp(x) / (2 * mp.cosh(x)), mp.exp(-x) / (2 * mp.cosh(x))
    pRp = p0 * p0 - 2 * p0 * p1 + p1 * p1
    dev = max(dev, abs(pRp - mp.tanh(x) ** 2), abs(mp.tanh(x) ** 2 - (1 - 1 / mp.cosh(x) ** 2)))
check("tanh_identity", dev < 1e-25, f"p^T R p = (p0-p1)^2 = tanh^2 X = 1 - sech^2 X, max dev {mp.nstr(dev, 3)} over 41 pts")

# ------------------------------------------------------------------ Cov(Z_t, Z_s) formula
for pair in PAIRS[2:]:
    for node, g in NODES.items():
        t, s = pair
        nt, ns = t + 1, s + 1
        G = gamma(R, t, s, g)
        at, as_ = np.full(nt, 1 / nt), np.full(ns, 1 / ns)
        cov = sum(at[u] * as_[v] * np.exp((G[u, u] + G[nt + v, nt + v]) / 2) * (np.exp(G[u, nt + v]) - 1) for u in range(nt) for v in range(ns))
        L, lam = sampler(R, t, s, g)
        L = L[:, lam > 1e-12 * lam.max()]
        S = np.zeros(5)
        Ns = 2_000_000
        r_ = np.random.default_rng(7)
        vals = []
        for _ in range(4):
            y = np.exp(r_.standard_normal((Ns // 4, L.shape[1])) @ L.T)
            vals.append(np.stack([(y[:, :nt] * at).sum(1), (y[:, nt:] * as_).sum(1)]))
        Zt, Zs = np.concatenate([v[0] for v in vals]), np.concatenate([v[1] for v in vals])
        prod = (Zt - Zt.mean()) * (Zs - Zs.mean())
        mc, se = prod.mean(), prod.std() / np.sqrt(len(prod))
        wrong = (Zt * Zs).mean()
        check(f"cov_formula {pair} {node}", abs(cov - mc) < 4 * se, f"formula {cov:.6f} vs MC {mc:.6f} +- {se:.1e}  (control: formula without '-1' = E[Z_t Z_s] = {np.sum([at[u] * as_[v] * np.exp((G[u, u] + G[nt + v, nt + v]) / 2 + G[u, nt + v]) for u in range(nt) for v in range(ns)]):.4f}, {abs(wrong - mc) / se:.0f} se from MC cov)")
summary()
