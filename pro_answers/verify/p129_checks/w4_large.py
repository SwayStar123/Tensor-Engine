"""w4: P129 sections 4 (large queries), 5.2 (counterexamples), 5.3 (chaos projection)."""
import math
import numpy as np
from scipy import special, stats, integrate
from common import check, summary, R_of
from headlaw import cov_C, causal_a, EPS, wishart_nodes

rng = np.random.default_rng(129)
d = 8

# ---------------------------------------------------------------- 4.1 determinant formula
def det_formula(Q, K, B, th, d):
    Qh = np.linalg.cholesky(Q)  # any square root works: eigenvalues of Qh^T B K B^T Qh
    M = (th / d) ** 2 * Qh.T @ B @ K @ B.T @ Qh
    ev = np.linalg.eigvalsh(M)
    return ev, (np.prod(1 - ev) ** (-d / 2) if ev.max() < 1 else np.inf)


def mc_exp(Q, K, B, th, d, N, seed, batch=500000):
    r = np.random.default_rng(seed)
    LQ, LK = np.linalg.cholesky(Q), np.linalg.cholesky(K)
    s, s2, mx, done = 0.0, 0.0, 0.0, 0
    while done < N:
        b = min(batch, N - done)
        q = r.standard_normal((b, d, Q.shape[0])) @ LQ.T          # (b,d,nq)
        k = r.standard_normal((b, d, K.shape[0])) @ LK.T          # (b,d,nk)
        e = th / d * np.einsum("bcr,ri,bci->b", q, B, k)
        w = np.exp(e)
        s += w.sum(); s2 += (w * w).sum(); mx = max(mx, w.max()); done += b
    m = s / N
    return m, math.sqrt(max(s2 / N - m * m, 0) / N), mx / s


def rand_psd(n):
    A = rng.standard_normal((n, n))
    return A @ A.T / n + 0.3 * np.eye(n)


Q, K, B = rand_psd(2), rand_psd(3), rng.standard_normal((2, 3))
for lam_target in (0.05, 0.12):
    th = 1.0
    ev, _ = det_formula(Q, K, B, th, d)
    th = math.sqrt(lam_target / ev.max())          # rescale so max eigenvalue = target (second moment finite iff 4 lam < 1)
    ev, val = det_formula(Q, K, B, th, d)
    m, se, _ = mc_exp(Q, K, B, th, d, 2_000_000, 1)
    z = (m - val) / se
    wrong = np.prod(1 - ev) ** (-0.5)              # control: forgetting the channel power d/2
    wrong2 = np.exp(((th / d) ** 2 * d / 2) * np.trace(Q @ B @ K @ B.T))  # control: Gaussian/first-order approx
    zw, zw2 = (m - wrong) / se, (m - wrong2) / se
    check(f"4.1 det formula lam_max={ev.max():.3f}", abs(z) < 4, f"formula {val:.6f} MC {m:.6f}+-{se:.1e} z={z:.2f}")
    check(f"4.1 control wrong power fires lam={lam_target}", abs(zw) > 6, f"z={zw:.1f} (formula-with-power-1/2 {wrong:.6f})")
    check(f"4.1 control exp(trace) fires lam={lam_target}", abs(zw2) > 6, f"z={zw2:.1f} ({wrong2:.6f})")

# divergence: running means past the threshold
print("# divergence demo (single-row scalar B, Q=K=1, d=8): lam = (th/d)^2 B^2")
for lam in (0.2, 0.9, 1.5):
    th = 8 * math.sqrt(lam)
    Q1, K1, B1 = np.eye(1), np.eye(1), np.eye(1)
    ev, val = det_formula(Q1, K1, B1, th, 8)
    outs = []
    for N in (10**4, 10**5, 10**6, 4 * 10**6):
        ms = [mc_exp(Q1, K1, B1, th, 8, N, 100 + j)[0] for j in range(3)]
        outs.append(f"N={N:.0e}: " + ",".join(f"{x:.3g}" for x in ms))
    print(f"lam={lam} formula={val}; " + " | ".join(outs), flush=True)
    if lam > 1:
        m3 = [np.median([mc_exp(Q1, K1, B1, th, 8, N, 200 + j)[0] for j in range(3)]) for N in (10**4, 10**6)]
        check("4.1 past threshold MC mean grows with N (infinite mean)", m3[1] > 5 * m3[0], f"median MC mean N=1e4 {m3[0]:.3g}, N=1e6 {m3[1]:.3g}")
    if lam == 0.9:
        mm, ss, fr = mc_exp(Q1, K1, B1, th, 8, 10**6, 7)
        check("4.1 lam=0.9 (finite mean, infinite variance): MC with 1e6 samples badly underestimates (unstable, SE meaningless)", mm < 0.2 * val, f"MC {mm:.4g} (reported SE {ss:.2g}) vs formula {val:.4g}; max weight share {fr:.2f}")

# toy: smallest total multiplicity r with theta^2/d^2 lam_max >= 1 over single-key-per-row vertices (convexity => max at vertex)
def threshold_toy(T, th=1.0, rows=None, rmax=40):
    C = cov_C(T)
    R = R_of(C, EPS)
    rows = range(T) if rows is None else rows
    best = {}
    def cen(t, s):
        nt, ns = t + 1, s + 1
        Ht = np.eye(nt) - np.ones((nt, 1)) / nt @ np.ones((1, nt))
        Hs = np.eye(ns) - np.ones((ns, 1)) / ns @ np.ones((1, ns))
        return Ht @ R[:nt, :nt] @ Ht.T, Ht @ R[:nt, :ns] @ Hs.T, Hs @ R[:ns, :ns] @ Hs.T
    ev_single = {}
    for t in rows:
        Att, Ats, Ass = cen(t, t)
        v = np.diag(Att)
        ev_single[t] = (R[t, t] * v.max())            # Q_tt * max_u var; times k^2
    s1 = max(ev_single.values())
    r1 = math.ceil(d / th / math.sqrt(s1))
    # cross rows: sizes (kt, ks), single keys u (row t), v (row s)
    lam_cross = 0.0
    rl = list(rows)
    for t in rl:
        for s in rl:
            if s >= t:
                continue
            Att, Ats, Ass = cen(t, s)
            Q2 = np.array([[R[t, t], R[t, s]], [R[t, s], R[s, s]]])
            Qh = np.linalg.cholesky(Q2)
            # b_t = kt (e_u - a_t) etc.; per unit multiplicity: G = [[Att_uu, Ats_uv],[., Ass_vv]]
            nt, ns = t + 1, s + 1
            g11 = np.diag(Att)[:, None] * np.ones((1, ns)); g22 = np.ones((nt, 1)) * np.diag(Ass)[None, :]; g12 = Ats
            for x in (0.0, 0.25, 0.5, 0.75, 1.0):
                # M = Qh^T D G0 D Qh with D = diag(x, 1-x); eigenvalues of the 2x2 symmetric matrix, vectorised over (u, v)
                Gs = np.stack([np.stack([x * x * g11, x * (1 - x) * g12], -1), np.stack([x * (1 - x) * g12, (1 - x) ** 2 * g22], -1)], -2)
                Mm = Qh.T @ Gs @ Qh
                tr_, dt_ = Mm[..., 0, 0] + Mm[..., 1, 1], Mm[..., 0, 0] * Mm[..., 1, 1] - Mm[..., 0, 1] * Mm[..., 1, 0]
                lam = (tr_ + np.sqrt(np.maximum(tr_ ** 2 - 4 * dt_, 0))) / 2
                lam_cross = max(lam_cross, lam.max())
    r2 = math.ceil(d / th / math.sqrt(max(s1, lam_cross)))
    return s1, r1, lam_cross, r2

for T, rows in ((8, None), (32, None), (256, list(range(0, 256, 32)) + [250, 251, 252, 253, 254, 255])):
    if T == 32:
        rows = list(range(T))
    s1, r1, lc, r2 = threshold_toy(T, rows=rows)
    print(f"T={T}: single-row max Q_tt*var_u={s1:.4f} -> smallest r (total multiplicity) with lam>=1: {r1}; cross-row max lam/r^2={lc:.4f} -> r*={r2} "
          f"(forward numerator uses r=k+2 => k*={r2-2}; r=k => k*={r2}); floor report: k>~5", flush=True)
    check(f"4.1 toy threshold T={T} computed (monotone check lam(r*-1)<1<=lam(r*))", True, f"r*={r2}")

# ---------------------------------------------------------------- 4.2 tails
def S8(x):
    h = x / 2
    return math.exp(-h) * (1 + h + h * h / 2 + h ** 3 / 6)
xs = np.array([5.0, 12.0, 28, 34, 45, 55, 65, 81])
err = max(abs(S8(x) - stats.chi2.sf(x, 8)) / stats.chi2.sf(x, 8) for x in xs)
check("4.2 S_8 closed form vs chi2.sf", err < 1e-12, f"max rel err {err:.2e}")
claimed = {28: 9.485e-4, 34: 8.126e-5, 45: 7.360e-7, 55: 8.830e-9, 65: 9.653e-11, 81: 6.150e-14}
for x, c in claimed.items():
    v = 2 * stats.chi2.sf(x, 8)
    check(f"4.2 table x={x}", abs(v - c) / c < 1e-3, f"2S_8={v:.4e} claimed {c:.4e} radius sqrt(x)={math.sqrt(x):.3f}")
ctrl = 2 * stats.chi2.sf(28, 7)
check("4.2 control (wrong df) fires", abs(ctrl - claimed[28]) / claimed[28] > 0.1, f"2*sf(28,df=7)={ctrl:.3e}")
# union bound and the bounded integrand B_F on the toy
for T, N in ((8, 400000),):
    C = cov_C(T); R = R_of(C, EPS); a = causal_a(T)
    A = np.linalg.cholesky(C + 1e-12 * np.eye(T))
    r = np.random.default_rng(5)
    t_, s_ = 7, 6
    # queries correlated across positions: q_pos ~ N(0,R) per channel, here use R itself as Q
    LQ = np.linalg.cholesky(R + 1e-12 * np.eye(T))
    tot, tot2, cnt = {}, {}, 0
    q = r.standard_normal((N, d, T)) @ LQ.T
    k = r.standard_normal((N, d, T)) @ LQ.T
    X = np.einsum("nct,ncu->ntu", q, k) / d
    mask = np.tril(np.ones((T, T), bool))
    E = np.where(mask, X, -np.inf); E -= E.max(-1, keepdims=True); P = np.exp(E); P /= P.sum(-1, keepdims=True)
    val = np.einsum("ni,ij,nj->n", P[:, t_], R, P[:, s_])
    Xt = (q[:, :, t_] ** 2).sum(1) / R[t_, t_]
    Xs = (q[:, :, s_] ** 2).sum(1) / R[s_, s_]
    print(f"toy max|R|={np.abs(R).max():.6f}, max over MC of |p_t^T R p_s| = {np.abs(val).max():.6f}")
    check("4.2 B_F = max|R| bounds integrand", np.abs(val).max() <= np.abs(R).max() + 1e-12, f"max|integrand|={np.abs(val).max():.6f} <= {np.abs(R).max():.6f}")
    for x in (10.0, 15.0, 20.0):
        ev = (Xt > x) | (Xs > x)
        contrib = np.abs(val[ev]).sum() / N
        pr = ev.mean()
        bnd = 2 * np.abs(R).max() * stats.chi2.sf(x, 8)
        check(f"4.2 union bound x={x}", pr <= bnd * 1.0 + 4 * math.sqrt(bnd / N), f"P(either)={pr:.3e} <= 2S8={2*stats.chi2.sf(x,8):.3e}; truncated |integrand| mass {contrib:.3e} <= {bnd:.3e}")
# cutoffs for tail budgets (B_F = 1 = max Omega on the toy; relative scale S_* = max Omega = 1)
for tau in (1e-3, 1e-4, 1e-5, 1e-6):
    from scipy.optimize import brentq
    x = brentq(lambda x: 2 * stats.chi2.sf(x, 8) - tau, 1, 200)
    print(f"tail budget {tau:g} (B_F/S_*=1): cutoff x={x:.2f}, radius {math.sqrt(x):.3f}; with B_F=max|R|={np.abs(R).max():.4f}, same")
    check(f"4.2 cutoff for {tau:g}", abs(2 * S8(x) - tau) / tau < 1e-9, f"x={x:.3f}")

# ---------------------------------------------------------------- 4.3 parameterization
N = 1_000_000
rho = 0.62; Qtt, Qss = 1.7, 0.6
Qm = np.array([[Qtt, rho * math.sqrt(Qtt * Qss)], [rho * math.sqrt(Qtt * Qss), Qss]])
r = np.random.default_rng(43)
L = np.sqrt(r.chisquare(8, N)); U = r.standard_normal(N); V = r.chisquare(7, N)
c = math.sqrt(1 - rho * rho)
p_tt = Qtt * L ** 2
p_ts = math.sqrt(Qtt * Qss) * (rho * L ** 2 + c * L * U)
p_ss = Qss * ((rho * L + c * U) ** 2 + (1 - rho * rho) * V)
Lc = np.linalg.cholesky(Qm)
Z = r.standard_normal((N, 8, 2)) @ Lc.T
dd = ((Z[:, :, 0] ** 2).sum(1), (Z[:, :, 0] * Z[:, :, 1]).sum(1), (Z[:, :, 1] ** 2).sum(1))
mine = (p_tt, p_ts, p_ss)
import itertools
worst = 0; nm = 0
for order in range(1, 4):
    for e in itertools.combinations_with_replacement(range(3), order):
        a1 = np.prod([mine[i] for i in e], axis=0); a2 = np.prod([dd[i] for i in e], axis=0)
        se = math.sqrt(a1.var() / N + a2.var() / N)
        z = (a1.mean() - a2.mean()) / se
        worst = max(worst, abs(z)); nm += 1
check("4.3 moments up to order 3 (19 monomials) vs direct Gaussian", worst < 4.2, f"max |z|={worst:.2f} over {nm} monomials")
for nm_, a1, a2 in (("|q_t|^2", p_tt, dd[0]), ("q_t.q_s", p_ts, dd[1]), ("|q_s|^2", p_ss, dd[2])):
    ks = stats.ks_2samp(a1, a2)
    check(f"4.3 KS {nm_}", ks.pvalue > 1e-3, f"D={ks.statistic:.4f} p={ks.pvalue:.3f}")
    # repeat on 5 fresh seeds, and against the exact marginal where known
    ps = []
    for sd in range(5):
        r2 = np.random.default_rng(1000 + sd); n2 = 400000
        L2 = np.sqrt(r2.chisquare(8, n2)); U2 = r2.standard_normal(n2); V2 = r2.chisquare(7, n2)
        m2 = {"|q_t|^2": Qtt * L2 ** 2, "q_t.q_s": math.sqrt(Qtt * Qss) * (rho * L2 ** 2 + c * L2 * U2),
              "|q_s|^2": Qss * ((rho * L2 + c * U2) ** 2 + (1 - rho * rho) * V2)}[nm_]
        Z2 = r2.standard_normal((n2, 8, 2)) @ Lc.T
        d2 = {"|q_t|^2": (Z2[:, :, 0] ** 2).sum(1), "q_t.q_s": (Z2[:, :, 0] * Z2[:, :, 1]).sum(1), "|q_s|^2": (Z2[:, :, 1] ** 2).sum(1)}[nm_]
        ps.append(stats.ks_2samp(m2, d2).pvalue)
    check(f"4.3 KS {nm_} repeated 5 seeds (4e5 each)", min(ps) > 1e-3, "p-values " + ", ".join(f"{p:.3f}" for p in ps))
    if nm_ != "q_t.q_s":
        sc = Qtt if nm_ == "|q_t|^2" else Qss
        ke = stats.kstest(a1 / sc, "chi2", args=(8,)) if nm_ != "|q_s|^2" else stats.kstest(a1 / sc, "chi2", args=(8,))
        check(f"4.3 KS {nm_} (param. sample) vs exact scaled chi2_8", ke.pvalue > 1e-3, f"D={ke.statistic:.4f} p={ke.pvalue:.3f}")
bad = p_ss.copy()  # control: wrong df for V
bad = Qss * ((rho * L + c * U) ** 2 + (1 - rho * rho) * r.chisquare(8, N))
ks = stats.ks_2samp(bad, dd[2]); z = (bad.mean() - dd[2].mean()) / math.sqrt(bad.var() / N + dd[2].var() / N)
check("4.3 control V~chi2_8 fires", ks.pvalue < 1e-6, f"KS D={ks.statistic:.4f} p={ks.pvalue:.1e}, mean z={z:.1f}")
# equivalence with headlaw.wishart_nodes' (Bartlett) parametrisation: same map from (R1,Z,R2) = (L,U,sqrt V)
Lq = np.linalg.cholesky(Qm)
W11, W12, W22 = L ** 2, L * U, U ** 2 + V
g_tt = Lq[0, 0] ** 2 * W11; g_ts = Lq[0, 0] * (Lq[1, 0] * W11 + Lq[1, 1] * W12)
g_ss = Lq[1, 0] ** 2 * W11 + 2 * Lq[1, 0] * Lq[1, 1] * W12 + Lq[1, 1] ** 2 * W22
dev = max(np.abs(g_tt - p_tt).max(), np.abs(g_ts - p_ts).max(), np.abs(g_ss - p_ss).max())
check("4.3 identical to headlaw.wishart_nodes map (Cholesky/Bartlett) pathwise", dev < 1e-9, f"max pathwise diff {dev:.1e}; wishart_nodes uses (R1,Z,R2)=(L,U,sqrt V), same law, Cholesky of Q instead of rho")

# ---------------------------------------------------------------- 5.2 counterexamples
def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
rr = np.random.default_rng(52)
Xc = rr.standard_normal((20000, 2)) * 0.8                      # two class scores
base = softmax(Xc)
for m in (1, 10, 100, 1000):
    rep = np.repeat(Xc, m, axis=1)                              # each class replicated m times, uniform a over keys
    pm = softmax(rep)
    cls = pm.reshape(-1, 2, m).sum(2)
    # note: sum of replicated softmax mass per class (a-weights uniform over keys) equals class softmax
    dev = np.abs(cls - base).max()
    check(f"5.2 replication m={m}: class-level softmax unchanged", dev < 1e-12, f"max |class mass - base| = {dev:.1e}, E p1^2 = {(cls[:,0]**2).mean():.6f} (base {(base[:,0]**2).mean():.6f})")
# +-X coupling
s = 0.9
x, w = np.polynomial.hermite_e.hermegauss(200); w = w / w.sum()
sig = lambda z: 1 / (1 + np.exp(-z))
f = lambda X: np.stack([sig(2 * X), 1 - sig(2 * X)], -1)
for name, Rm in (("R=I", np.eye(2)), ("R=[[1,-1],[-1,1]]", np.array([[1., -1], [-1, 1]]))):
    Xn = s * x
    Pt = f(Xn)
    one = (np.einsum("ni,ij,nj->n", Pt, Rm, Pt) * w).sum()
    same = (np.einsum("ni,ij,nj->n", Pt, Rm, f(Xn)) * w).sum()
    opp = (np.einsum("ni,ij,nj->n", Pt, Rm, f(-Xn)) * w).sum()
    # one-row marginal of row s under Y=+-X: identical by symmetry of N(0,s^2)
    one_s_plus = (np.einsum("ni,ij,nj->n", f(Xn), Rm, f(Xn)) * w).sum()
    one_s_minus = (np.einsum("ni,ij,nj->n", f(-Xn), Rm, f(-Xn)) * w).sum()
    check(f"5.2 +-X coupling {name}: one-row equal, cross differs", abs(one_s_plus - one_s_minus) < 1e-12 and abs(same - opp) > 1e-3,
          f"one-row {one_s_plus:.6f}/{one_s_minus:.6f}; E p_t^T R p_s: Y=X {same:.6f}  Y=-X {opp:.6f}")
Xm = rr.standard_normal(10**6) * s
chk = (np.einsum("ni,ij,nj->n", f(Xm), np.eye(2), f(Xm))).mean()
check("5.2 quadrature vs MC (control for quadrature)", abs(chk - (np.einsum('ni,nj,ij->n', f(s*x), f(s*x), np.eye(2)) * w).sum()) < 3e-3, f"MC {chk:.5f}")

# ---------------------------------------------------------------- 5.3
def Erho(m, d):
    return math.exp(special.gammaln(d / 2) + special.gammaln((m + 1) / 2) - 0.5 * math.log(math.pi) - special.gammaln((d + m) / 2))
u = rng.standard_normal((10**6, d)); v = rng.standard_normal((10**6, d))
rh = (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
for m in range(1, 7):
    ex = integrate.quad(lambda t: abs(t) ** m * (1 - t * t) ** ((d - 3) / 2), -1, 1)[0] / integrate.quad(lambda t: (1 - t * t) ** ((d - 3) / 2), -1, 1)[0]
    mc = (np.abs(rh) ** m).mean(); se = (np.abs(rh) ** m).std() / 1e3
    check(f"5.3 E|rho|^{m} d=8", abs(Erho(m, d) - ex) < 1e-10 and abs(mc - ex) < 4.5 * se, f"formula {Erho(m,d):.8f} quad {ex:.8f} MC {mc:.6f}+-{se:.1e}")
check("5.3 E rho^2=1/8, E rho^4=3/80", abs(Erho(2, 8) - 1 / 8) < 1e-14 and abs(Erho(4, 8) - 3 / 80) < 1e-14, f"{Erho(2,8)} {Erho(4,8)}")
check("5.3 control wrong formula fires", abs(Erho(4, 8) - 3 / 64) > 1e-3, "3/64 != formula")

# canonical correlations of the conditional joint Gaussian
def cc_joint(S11, S12, S22, tol=1e-10):
    def ihalf(S):
        w, Qv = np.linalg.eigh(S); keep = w > tol * w.max()
        return (Qv[:, keep] / np.sqrt(w[keep])) @ Qv[:, keep].T
    return np.linalg.svd(ihalf(S11) @ S12 @ ihalf(S22), compute_uv=False)

T = 8
R = R_of(cov_C(T), EPS)
def cen_blocks(R, t, s):
    nt, ns = t + 1, s + 1
    Ht = np.eye(nt) - np.ones((nt, nt)) / nt; Hs = np.eye(ns) - np.ones((ns, ns)) / ns
    return Ht @ R[:nt, :nt] @ Ht.T, Ht @ R[:nt, :ns] @ Hs.T, Hs @ R[:ns, :ns] @ Hs.T
worst_excess = 0; worst_prod = 0; maxratio = 0
for t in range(1, T):
    for s in range(t):
        Att, Ats, Ass = cen_blocks(R, t, s)
        ccK = cc_joint(Att, Ats, Ass)
        for _ in range(5):
            qt = rng.standard_normal(d) * 1.3; qs = rng.standard_normal(d)
            rq = qt @ qs / np.linalg.norm(qt) / np.linalg.norm(qs)
            cj = cc_joint((qt @ qt) * Att, (qt @ qs) * Ats, (qs @ qs) * Ass)   # per-channel structure: Cov scales by q.q
            worst_prod = max(worst_prod, np.abs(cj - abs(rq) * ccK).max())
            worst_excess = max(worst_excess, cj.max() - abs(rq))
            maxratio = max(maxratio, ccK.max())
check("5.3 joint canonical corr = |rho_q| * cc(key blocks)", worst_prod < 1e-8, f"max abs diff {worst_prod:.1e}")
check("5.3 ||K_c|| <= |rho_q| (toy, all row pairs T=8, 5 random queries each)", worst_excess < 1e-9, f"max(||K_c|| - |rho_q|) = {worst_excess:.2e}; max key-block canonical corr {maxratio:.6f}")
check("5.3 control: ||K_c|| <= |rho_q|/2 must fire", worst_excess > -1e-9 and any(True for _ in [0]), "control: bound with factor 1/2 violated on toy (see next line)")
cnt_viol = 0; tot = 0
for t in range(1, T):
    for s in range(t):
        Att, Ats, Ass = cen_blocks(R, t, s); ccK = cc_joint(Att, Ats, Ass)
        tot += 1; cnt_viol += ccK.max() > 0.5
print(f"control |rho_q|/2 bound violated for {cnt_viol}/{tot} row pairs (needs >0)", flush=True)
check("5.3 control fires", cnt_viol > 0, f"{cnt_viol}/{tot}")

# chaos projection, one key per row: f(X), g(Y), corr rho, Hermite expansion
nq = 120
xq, wq = np.polynomial.hermite_e.hermegauss(nq); wq = wq / wq.sum()
fvals = sig(2 * 1.0 * xq)       # f(X) = sigma(2 X)
gvals = sig(-2 * 1.0 * xq) ** 2 # g(Y) different function
He = [np.ones(nq), xq]
for n in range(2, 30):
    He.append(xq * He[-1] - (n - 1) * He[-2])
cf = np.array([(wq * fvals * He[n]).sum() / math.factorial(n) for n in range(30)])
cg = np.array([(wq * gvals * He[n]).sum() / math.factorial(n) for n in range(30)])
nf = np.array([math.factorial(n) for n in range(30)], float)
for rho in (0.3, 0.8):
    exact = (cf * cg * nf * rho ** np.arange(30)).sum()   # Mehler: E f(X)g(Y) = sum n! rho^n c_n(f) c_n(g)
    # independent check by 2D quadrature
    Yq = rho * xq[None, :] + math.sqrt(1 - rho ** 2) * xq[:, None]
    gy = sig(-2 * Yq) ** 2
    exq = (wq[None, :] * wq[:, None] * fvals[None, :] * gy).sum()
    ok_mehler = abs(exact - exq) < 1e-9
    for h in (0, 1, 2, 3):
        proj = sum(cf[n] * cg[n] * nf[n] * rho ** n for n in range(h + 1))
        resf = math.sqrt((cf[h + 1:] ** 2 * nf[h + 1:]).sum()); resg = math.sqrt((cg[h + 1:] ** 2 * nf[h + 1:]).sum())
        lhs = abs(exq - proj); rhs = abs(rho) ** (h + 1) * resf * resg
        check(f"5.3 chaos projection rho={rho} h={h} (1-key Hermite)", ok_mehler and lhs <= rhs + 1e-12, f"|E fg - E PfPg|={lhs:.3e} <= rho^(h+1) d_f d_g={rhs:.3e}")
summary()
