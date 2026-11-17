"""Referee check of P127 sections 9-10 on the depth-4 attention toy (P126 Part 6: T = 8, d = 8, theta = 1, alpha^2 = 1/4,
C_{l+1} = C_l + alpha^2 Omega_theta(R_of(C_l))), with per-block defects from the section 2/4/6.3 conditional floor enclosure.
Part 1: (9.4) RMSNorm constants. Part 2: certified enclosure of Omega_theta at each centre (same row: chi_8 nodes; cross rows:
(4.1) U-integral + Wishart nodes (8.3)) vs Monte Carlo truth. Part 3: radii recursion (9.1) and the closure-centred variant.
Part 4: kappa interval (10.3)-(10.5) for a toy readout group. Part 5: adjoint recursion (9.8) on an exact surrogate pair.
Part 6: timing of the enclosure vs T."""
import math
import os
import sys
import time
import mpmath as mp
import numpy as np
from common import check, summary, R_of
from headlaw import (D, EPS, cov_C, causal_a, closure, mc_truth, SameRow, CrossRow, chi8_nodes, wishart_nodes)

T0 = time.time()
SCALE = float(os.environ.get("P127_SCALE", "1"))
T = 8
L_BLK = 4
AL2 = 1 / L_BLK
TH = 1.0


def stamp():
    return f"[{time.time() - T0:.0f}s]"


# ------------------------------------------------------------------ Part 1: (9.4)
print("=== Part 1: (9.4) RMSNorm derivative bounds on the feasible PSD tube ===", flush=True)
mp.mp.dps = 30


def Nij(Cm, i, j, eps):
    return Cm[i][j] / mp.sqrt((Cm[i][i] + eps) * (Cm[j][j] + eps))


def deriv_k(c, dirs, i, j, eps):
    """k-th mixed directional derivative of N_ij at c along dirs (k = len(dirs)), by mpmath.diff."""
    k = len(dirs)
    n = c.shape[0]

    def f(*ts):
        Cm = [[mp.mpf(c[a, b]) + sum(t * dirs[l][a, b] for l, t in enumerate(ts)) for b in range(n)] for a in range(n)]
        return Nij(Cm, i, j, eps)
    return float(mp.diff(f, [0] * k, [1] * k))


rng = np.random.default_rng(94)
worst = {1: 0.0, 2: 0.0, 3: 0.0}
ctrl_fire = False
for trial in range(int(60 * SCALE)):
    n = 4
    eps = [1e-6, 0.1, 1.0][trial % 3]
    G = rng.standard_normal((n, n + rng.integers(0, 3)))
    c = G @ G.T / G.shape[1]
    d0 = np.diag(c) + eps
    r = [0.0, 0.3, 0.6, 0.9][trial % 4]
    # a feasible point C in the tube: C = c + r * E0 with ||E0||_c <= 1 and C PSD
    for _ in range(50):
        E0 = rng.choice([-1.0, 1.0], (n, n)) * np.sqrt(np.outer(d0, d0))
        E0 = np.triu(E0) + np.triu(E0, 1).T
        Cp = c + r * E0 * rng.uniform(0, 1)
        if np.linalg.eigvalsh(Cp).min() >= 0:
            break
    else:
        Cp = c
    dirs = []
    for _ in range(3):
        E = rng.choice([-1.0, 1.0], (n, n)) * np.sqrt(np.outer(d0, d0))       # extreme points of the ||.||_c ball
        dirs.append(np.triu(E) + np.triu(E, 1).T)
    for k in (1, 2, 3):
        for (i, j) in ((0, 1), (2, 2), (1, 3)):
            v = abs(deriv_k(Cp, dirs[:k], i, j, eps))
            bound = {1: 2, 2: 4, 3: 12}[k] / (1 - r) ** k
            worst[k] = max(worst[k], v / bound)
            if k == 1 and v > 1.0 / (1 - r) + 1e-9:
                ctrl_fire = True
for k in (1, 2, 3):
    check(f"(9.4) |D^{k} N_ij[E..]| <= {[2, 4, 12][k - 1]}/(1-r)^{k} (60 random feasible points, extreme +-1 c-directions, mixed)",
          worst[k] <= 1 + 1e-9, f"max ratio to bound {worst[k]:.4f}")
check("(9.4) control: the bound 1/(1-r) (dropping the diagonal term) is violated", ctrl_fire, f"fired: {ctrl_fire}")
print(stamp(), flush=True)

# ------------------------------------------------------------------ Part 2: certified enclosure at the closure centres
print("\n=== Part 2: conditional floor enclosure of Omega_theta at the closure centres (T = 8) vs MC truth ===", flush=True)
NQ = 40                                  # chi_8 nodes per same-row entry
WG = (12, 8, 12)                         # Wishart grid (R1, Z, R2)
NU = 8
N_SAME, N_CROSS = 6, 4


def enclosure(C, n_same=N_SAME, n_cross=N_CROSS, nq=NQ, wg=WG, nu=NU, verbose=False):
    R = R_of(C, EPS)
    Tn = C.shape[0]
    lo, hi, mid = np.zeros((Tn, Tn)), np.zeros((Tn, Tn)), np.zeros((Tn, Tn))
    tm = {"same": 0.0, "cross": 0.0}
    for t in range(Tn):
        t1 = time.time()
        Rp = R[: t + 1, : t + 1]
        pmin, pmax = Rp.min(), Rp.max()
        sr = SameRow(R, t, n_same + 1, TH)
        rho2, w = chi8_nodes(nq, R[t, t])
        l_ = h_ = 0.0
        for x, wx in zip(rho2, w):
            best = (pmin, pmax)
            for n in range(2, n_same + 1, 2):       # every even order is a valid bracket: intersect them
                mn, rm = sr.bracket(x, n)
                best = (max(best[0], mn), min(best[1], mn + rm))
            l_ += wx * best[0]
            h_ += wx * best[1]
        lo[t, t], hi[t, t] = l_, h_
        tm["same"] += time.time() - t1
        for s in range(t):
            t1 = time.time()
            Rts = R[: t + 1, : s + 1]
            pmin, pmax = Rts.min(), Rts.max()
            cr = CrossRow(R, t, s, n_cross, TH)
            G, wG = wishart_nodes(np.array([[R[t, t], R[t, s]], [R[t, s], R[s, s]]]), *wg)
            l_ = h_ = 0.0
            for g, wg_ in zip(G, wG):
                best = (pmin, pmax)
                mn, rm = cr.bracket(g, n_cross, nu)
                best = (max(best[0], mn - rm), min(best[1], mn + rm))
                l_ += wg_ * best[0]
                h_ += wg_ * best[1]
            lo[t, s] = lo[s, t] = l_
            hi[t, s] = hi[s, t] = h_
            tm["cross"] += time.time() - t1
    return lo, hi, tm


# closure trajectory and MC-true trajectory
cs = [cov_C(T)]
for l in range(L_BLK):
    cs.append(cs[-1] + AL2 * closure(cs[-1], TH))
NMC = int(400_000 * SCALE)
deltas, widths = [], []
lohi = []
for l in range(L_BLK):
    c = cs[l]
    t1 = time.time()
    lo, hi, tm = enclosure(c)
    cl = closure(c, TH)
    tru, se = mc_truth(c, TH, NMC, 700 + l)
    inside = np.all((tru >= lo - 4 * se - 1e-12) & (tru <= hi + 4 * se + 1e-12))
    dent = np.maximum(np.abs(lo - cl), np.abs(hi - cl))
    delta = AL2 * np.linalg.norm(dent)
    act = AL2 * np.linalg.norm(tru - cl)
    deltas.append(delta)
    widths.append(np.linalg.norm(hi - lo))
    lohi.append((lo, hi))
    viol = np.max(np.maximum(lo - tru, tru - hi) / np.maximum(se, 1e-12))
    check(f"block {l}: MC truth inside the certified enclosure (all 36 entries, 4 se)", inside,
          f"max (outside distance / se) {viol:.2f}; max width {np.max(hi - lo):.2e}; Frobenius width {np.linalg.norm(hi - lo):.2e}; "
          f"max se {se.max():.1e}")
    print(f"   block {l}: delta_l (certified alpha^2 ||Omega - closure||_F) {delta:.3e} vs actual {act:.3e} ({delta / act:.2f}x); "
          f"P126 (68) gave 3.9e-1..2.0e-1; time same-row {tm['same']:.1f}s, cross-row {tm['cross']:.1f}s {stamp()}", flush=True)
    check(f"block {l}: certified delta_l separates (delta_l < 3x actual closure error)", delta < 3 * act, f"{delta:.3e} vs {act:.3e}")

# convergence of the outer quadrature (block 0, a few entries)
lo_c, hi_c, _ = enclosure(cs[0], nq=60, wg=(16, 10, 16), nu=12)
d_lo = np.abs(lo_c - lohi[0][0]).max()
d_hi = np.abs(hi_c - lohi[0][1]).max()
check("outer quadrature converged (chi 40->60, Wishart 12x8x12 -> 16x10x16, U 8->12): max change < 1e-6", max(d_lo, d_hi) < 1e-6,
      f"lo {d_lo:.2e}, hi {d_hi:.2e}  (NOT a validated quadrature error bound)")
print(stamp(), flush=True)

# ------------------------------------------------------------------ Part 3: radii recursion (9.1)
print("\n=== Part 3: tube (9.1) with the computed local constants ===", flush=True)
iu = np.triu_indices(T)
NS = len(iu[0])


def vec(S):
    w = np.where(iu[0] == iu[1], 1.0, math.sqrt(2))
    return S[iu] * w


def mat(v):
    w = np.where(iu[0] == iu[1], 1.0, 1 / math.sqrt(2))
    S = np.zeros((T, T))
    S[iu] = v * w
    return S + np.triu(S, 1).T


def Fcl(C):
    return C + AL2 * closure(C, TH)


def jac(fun, C, h=1e-6):
    cols = [vec((fun(C + h * mat(e)) - fun(C - h * mat(e))) / (2 * h)) for e in np.eye(NS)]
    return np.array(cols).T                      # Frobenius-isometric coordinates


def hess_norm_est(fun, C, r, ntry=40, h=1e-4, seed=0):
    """max over random unit E and points C' in the r-ball of |d^2/ds^2 fun(C'+sE)|_F (estimate, not a certificate)."""
    rg = np.random.default_rng(seed)
    best = 0.0
    for _ in range(ntry):
        E = mat(rg.standard_normal(NS))
        E /= np.linalg.norm(E)
        P = mat(rg.standard_normal(NS))
        Cp = C + r * rg.uniform() * P / np.linalg.norm(P)
        sd = (fun(Cp + h * E) - 2 * fun(Cp) + fun(Cp - h * E)) / h ** 2
        best = max(best, np.linalg.norm(sd))
    return best


# MC-true chain (the quantity the tube must enclose)
Ct = cs[0].copy()
for l in range(L_BLK):
    tru, _ = mc_truth(Ct, TH, NMC, 900 + l)
    Ct = Ct + AL2 * tru
actual = np.linalg.norm(Ct - cs[-1])
a_l, H_l, Ldiff = [], [], []
for l in range(L_BLK):
    J = jac(Fcl, cs[l])
    a_l.append(np.linalg.svd(J, compute_uv=False)[0])
    H_l.append(hess_norm_est(Fcl, cs[l], 1e-2, seed=l))
# D(F - Fcl) at the centre: CRN finite differences of the MC residual along random directions (estimate)
rgd = np.random.default_rng(5)
for l in range(L_BLK):
    best = 0.0
    for _ in range(3):
        E = mat(rgd.standard_normal(NS))
        E /= np.linalg.norm(E)
        h = 1e-2
        tp, _ = mc_truth(cs[l] + h * E, TH, int(100_000 * SCALE), 77)
        tm_, _ = mc_truth(cs[l] - h * E, TH, int(100_000 * SCALE), 77)
        dd = AL2 * ((tp - closure(cs[l] + h * E, TH)) - (tm_ - closure(cs[l] - h * E, TH))) / (2 * h)
        best = max(best, np.linalg.norm(dd))
    Ldiff.append(best)
print("   per block: a_l = ||D F_closure(c_l)||_F->F, H_l (est. sup over 1e-2 ball), ||D(F - F_closure)E|| (CRN est., 3 dirs):")
for l in range(L_BLK):
    print(f"      l={l}: a {a_l[l]:.4f}, H {H_l[l]:.3f}, D(F-Fcl) {Ldiff[l]:.2e}, delta {deltas[l]:.3e}")
r = 0.0
rs = [0.0]
for l in range(L_BLK):
    a_ex = a_l[l] + 3 * Ldiff[l]              # exact-map Jacobian proxy: closure Jacobian + inflated difference estimate
    r = deltas[l] + a_ex * r + 0.5 * H_l[l] * r * r
    rs.append(r)
check("(9.1) radius r_L encloses the MC-true deviation ||C_L - c_L||_F", rs[-1] >= actual,
      f"r_L {rs[-1]:.3e} vs actual {actual:.3e} ({rs[-1] / actual:.2f}x); ||C_L||_F {np.linalg.norm(Ct):.3f} -> certified "
      f"{rs[-1] / np.linalg.norm(Ct) * 100:.4f}% (P126 (80): 24.7%)")
print(f"   radii r_l: {', '.join(f'{x:.3e}' for x in rs)}")
print(f"   quadratic term share at the last block: {0.5 * H_l[-1] * rs[-2] ** 2 / rs[-1]:.2e} (negligible: tube is linear at this scale)")
# wrong-variant control: drop the a_l amplification (sum of defects only) must under-cover or be much smaller
r_ctrl = sum(deltas)
print(f"   control 'r_L = sum delta_l' (no amplification): {r_ctrl:.3e} vs actual {actual:.3e}")
print(stamp(), flush=True)

# ------------------------------------------------------------------ Part 4: kappa interval
print("\n=== Part 4: kappa interval (10.3)-(10.5), toy readout group ===", flush=True)
TR, HO = np.arange(0, 4), np.arange(4, 8)


def AB(C):
    K = R_of(C, EPS)
    Ab = K[np.ix_(TR, HO)].sum()
    Bb = (K[np.ix_(HO, TR)].sum(1) ** 2).sum()
    return Ab, Bb


def grad_fd(f, C, h=1e-6):
    return np.array([(f(C + h * mat(e)) - f(C - h * mat(e))) / (2 * h) for e in np.eye(NS)])


cL = cs[-1]
A0, B0 = AB(cL)
gA = grad_fd(lambda C: AB(C)[0], cL)
gB = grad_fd(lambda C: AB(C)[1], cL)
HA = hess_norm_est(lambda C: np.array([AB(C)[0]]), cL, rs[-1], seed=11)
HB = hess_norm_est(lambda C: np.array([AB(C)[1]]), cL, rs[-1], seed=12)
eA = np.linalg.norm(gA) * rs[-1] + 0.5 * 2 * HA * rs[-1] ** 2
eB = np.linalg.norm(gB) * rs[-1] + 0.5 * 2 * HB * rs[-1] ** 2
k0 = B0 / A0
cands = [b / a for a in (A0 - eA, A0 + eA) for b in (B0 - eB, B0 + eB)]
kap_lo, kap_hi = min(cands), max(cands)
At, Bt = AB(Ct)
ktrue = Bt / At
check("(10.3) interval contains kappa(C_true)", kap_lo <= ktrue <= kap_hi,
      f"kappa_centre {k0:.6f}, interval [{kap_lo:.6f}, {kap_hi:.6f}] (rel half-width {(kap_hi - kap_lo) / 2 / k0:.2e}), kappa(C_true) {ktrue:.6f}")
e104 = (eB + abs(k0) * eA) / (abs(A0) - eA)
check("(10.4) equals the corner formula's half-width up to second order", abs(e104 - (kap_hi - kap_lo) / 2) / e104 < 0.05,
      f"(10.4) {e104:.3e} vs corners {(kap_hi - kap_lo) / 2:.3e}")
gR = gB - k0 * gA
eR = np.linalg.norm(gR) * rs[-1] + 0.5 * 2 * (HB + abs(k0) * HA) * rs[-1] ** 2
e105 = eR / (A0 - eA)
check("(10.5) direct B - kappa0 A route is no wider than (10.4)", e105 <= e104 * 1.0001, f"(10.5) {e105:.3e} vs (10.4) {e104:.3e} "
      f"(ratio {e105 / e104:.3f}); true |kappa - kappa0| {abs(ktrue - k0):.3e}")
print(stamp(), flush=True)

# ------------------------------------------------------------------ Part 5: adjoint recursion (9.8) on an exact surrogate
print("\n=== Part 5: adjoint recursion (9.8), exact surrogate: F = closure map (theta=1), centre map = closure with Omega_2 x 0.97 ===", flush=True)


def Fsur(C):
    R = R_of(C, EPS)
    a = causal_a(C.shape[0])
    from headlaw import omega0, omega2
    return C + AL2 * (omega0(a, R) + 0.97 * TH ** 2 * omega2(a, R))


Cx = [cs[0]]
cx = [cs[0]]
for l in range(L_BLK):
    Cx.append(Fcl(Cx[-1]))
    cx.append(Fsur(cx[-1]))
fwd = [np.linalg.norm(Cx[l] - cx[l]) for l in range(L_BLK + 1)]
gK = lambda C: grad_fd(lambda Z: AB(Z)[1] / AB(Z)[0], C)
P = [None] * (L_BLK + 1)
p = [None] * (L_BLK + 1)
P[L_BLK], p[L_BLK] = gK(Cx[L_BLK]), gK(cx[L_BLK])
Jx = [jac(Fcl, Cx[l]) for l in range(L_BLK)]
Jc = [jac(Fsur, cx[l]) for l in range(L_BLK)]
for l in reversed(range(L_BLK)):
    P[l] = Jx[l].T @ P[l + 1]
    p[l] = Jc[l].T @ p[l + 1]
# (9.8) terms: eta_l = ||p_l - A(c_l) p_{l+1}|| with A = DF^* of the exact map at the centre
e = np.linalg.norm(P[L_BLK] - p[L_BLK])               # terminal error measured (the e_L initialisation is checked separately)
ok = True
worst_ratio = 0.0
for l in reversed(range(L_BLK)):
    Ac = jac(Fcl, cx[l]).T
    eta = np.linalg.norm(p[l] - Ac @ p[l + 1])
    aP = np.linalg.svd(Ac, compute_uv=False)[0]
    beta = np.linalg.svd(Jx[l].T - Ac, compute_uv=False)[0]          # sup over the actual point (lower bound of sup over the ball)
    e = eta + (aP + beta) * e + beta * np.linalg.norm(p[l + 1])
    act = np.linalg.norm(P[l] - p[l])
    ok &= act <= e * (1 + 1e-9)
    worst_ratio = max(worst_ratio, act / e)
    print(f"   l={l}: eta {eta:.3e}, a^P {aP:.3f}, beta(r) {beta:.3e}, bound e_l {e:.3e}, actual {act:.3e} ({e / act:.2f}x)")
check("(9.8) adjoint radii enclose the actual adjoint deviation (surrogate)", ok, f"max actual/bound {worst_ratio:.3f}")
# control: drop the separate defect eta (forward-only reasoning)
e = np.linalg.norm(P[L_BLK] - p[L_BLK])
fail = False
for l in reversed(range(L_BLK)):
    Ac = jac(Fcl, cx[l]).T
    aP = np.linalg.svd(Ac, compute_uv=False)[0]
    beta = np.linalg.svd(Jx[l].T - Ac, compute_uv=False)[0]
    e = (aP + beta) * e + beta * np.linalg.norm(p[l + 1])
    fail |= np.linalg.norm(P[l] - p[l]) > e
check("(9.8) control: without eta_l the recursion under-covers", fail, f"under-covers: {fail}")
print(stamp(), flush=True)

# ------------------------------------------------------------------ Part 6: enclosure timing vs T
print("\n=== Part 6: enclosure cost vs T (one same-row node, one cross-row Gram node; n_same = 6, n_cross = 4) ===", flush=True)
rows = []
for Tn in (8, 10, 12, 14):
    C = cov_C(Tn)
    R = R_of(C, EPS)
    t1 = time.time()
    sr = SameRow(R, Tn - 1, N_SAME + 1, TH)
    tb_s = time.time() - t1
    t1 = time.time()
    for _ in range(5):
        for n in (2, 4, 6):
            sr.bracket(8.0, n)
    te_s = (time.time() - t1) / 5
    ns_s = sum(len(x[0]) for x in sr.st)
    t1 = time.time()
    cr = CrossRow(R, Tn - 1, Tn - 2, N_CROSS, TH)
    tb_c = time.time() - t1
    t1 = time.time()
    for _ in range(3):
        for n in (2, 4):
            cr.bracket((8.0, 3.0, 8.0), n, NU)
    te_c = (time.time() - t1) / 3
    ns_c = sum(len(x[0]) for x in cr.tab.values())
    rows.append((Tn, ns_s, te_s, ns_c, te_c))
    print(f"   T={Tn}: same-row states {ns_s}, {te_s * 1e3:.1f} ms/node (build {tb_s:.2f}s); cross-row states {ns_c}, "
          f"{te_c * 1e3:.1f} ms/node (build {tb_c:.2f}s)", flush=True)
per_state_c = np.median([r_[4] / r_[3] for r_ in rows])
per_state_s = np.median([r_[2] / r_[1] for r_ in rows])
print(f"   measured cost per state-evaluation: same-row {per_state_s * 1e9:.0f} ns, cross-row {per_state_c * 1e9:.0f} ns (incl. U loop)")


def n_cross_states(nt, ns, k=N_CROSS):
    tot = 0
    for i in range(k + 1):
        for j in range(k + 1 - i):
            for bt, bs in ((i + 1, j + 1), (i + 2, j), (i, j + 2)):
                tot += math.comb(nt + bt - 1, bt) * math.comb(ns + bs - 1, bs)
    return tot


def n_same_states(nt, k=N_SAME + 1):
    return sum(math.comb(nt + j + 1, j + 2) for j in range(k + 1))


nodes_c = WG[0] * WG[1] * WG[2]
for (B, Tn, nblk, lab) in ((1, 8, 4, "toy"), (4, 32, 4, "tiny"), (2, 256, 3, "demo")):
    M = B * Tn
    # all rows; cross entries within a sequence by prefix lengths; cross-sequence pairs use full prefixes
    same = sum(n_same_states(t + 1) for t in range(Tn)) * B * NQ * per_state_s
    within = sum(n_cross_states(t + 1, s + 1) for t in range(Tn) for s in range(t))
    across = sum(n_cross_states(t + 1, s + 1) for t in range(Tn) for s in range(Tn)) * B * (B - 1) / 2
    cross = (within * B + across) * nodes_c * per_state_c
    tot = (same + cross) * nblk
    print(f"   {lab} (B={B}, T={Tn}, M={M}, {nblk} attention blocks): forward enclosure, exact-moment floor (n_same 6, n_cross 4), "
          f"one CPU core: same-row {same:.2e}s, cross-row {cross:.2e}s per block; all blocks {tot:.2e}s = {tot / 3.15e7:.2e} core-years")
summary()
print(stamp())
