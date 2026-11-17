"""P127 section 4: Beta/Dirichlet merge of two floors, cross-row brackets, PSD split, envelopes, derivative observables."""
import math
import time
import numpy as np
import mpmath as mp
from scipy import special
from common import check, summary
from floor_lib import (toy_R, signed_R, centering, moments_f64, central_from_raw, A_rn, R_exact, gauss_sampler, gh_rule,
                       mc_stats)

t0 = time.time()
rng = np.random.default_rng(2024)
NMC = 10_000_000
CH = 250_000
D = 8

# ---------------------------------------------------------------- (4.1)
print("=== (4.1) z^-r w^-s = E_{Beta(r,s)} (Uz+(1-U)w)^-(r+s)")
mp.mp.dps = 30


def beta_avg(z, w, r, s):
    c = mp.gamma(r + s) / (mp.gamma(r) * mp.gamma(s))
    return c * mp.quad(lambda u: u ** (r - 1) * (1 - u) ** (s - 1) * (u * z + (1 - u) * w) ** (-(r + s)), [0, 0.5, 1])


for r, s in ((1, 1), (2, 2), (3, 1), (1, 3)):
    errs, ctrl = [], []
    for _ in range(5):
        z, w = mp.mpf(rng.uniform(1, 4)), mp.mpf(rng.uniform(1, 4))
        lhs = z ** -r * w ** -s
        errs.append(abs(beta_avg(z, w, r, s) - lhs) / lhs)
        ctrl.append(max(abs(beta_avg(z, w, s, r) - lhs) / lhs if r != s else 0, abs(beta_avg(z, w, r + 1, s + 1) - lhs) / lhs))
    check(f"(4.1) Beta({r},{s})", max(errs) < 1e-20, f"max rel err {mp.nstr(max(errs), 3)}")
    check(f"CONTROL (4.1) wrong Beta params (swapped / (r+1,s+1)) for ({r},{s}) must fail", min(ctrl) > 1e-4,
          f"min rel err of wrong variants {mp.nstr(min(ctrl), 3)}")
for rr in ((1, 1, 1), (2, 1, 1), (1, 2, 3)):
    zz = [mp.mpf(x) for x in (1.3, 2.7, 1.9)]
    Rt = sum(rr)
    c = mp.gamma(Rt) / mp.fprod(mp.gamma(x) for x in rr)
    f = lambda u1, u2: u1 ** (rr[0] - 1) * u2 ** (rr[1] - 1) * (1 - u1 - u2) ** (rr[2] - 1) * (u1 * zz[0] + u2 * zz[1] + (1 - u1 - u2) * zz[2]) ** (-Rt)
    val = c * mp.quad(lambda u1: mp.quad(lambda u2: f(u1, u2), [0, 1 - u1]), [0, 1])
    lhs = mp.fprod(z ** -k for z, k in zip(zz, rr))
    check(f"(4.1) Dirichlet{rr} J=3", abs(val - lhs) / lhs < 1e-15, f"rel err {mp.nstr(abs(val - lhs) / lhs, 3)}")

# ---------------------------------------------------------------- cross-row machinery


def joint_sigma(R, tl, sl, qt, qs):
    at, as_ = np.full(tl, 1 / tl), np.full(sl, 1 / sl)
    Ht, Hs = centering(at), centering(as_)
    Stt = qt @ qt / D ** 2 * Ht @ R[:tl, :tl] @ Ht.T
    Sss = qs @ qs / D ** 2 * Hs @ R[:sl, :sl] @ Hs.T
    Sts = qt @ qs / D ** 2 * Ht @ R[:tl, :sl] @ Hs.T
    return np.block([[Stt, Sts], [Sts.T, Sss]]), at, as_


def jac_nodes(r, s, N):
    x, w = special.roots_jacobi(N, s - 1, r - 1)
    return (1 + x) / 2, w / w.sum()


def bracket_cross(Sig, at, as_, monos, r, s, n, envelope=None, NU=24):
    """Lower = int E[X S_{P,n}(Z_U;m_U)], upper = lower + int A_{P,n}(m_U) E[W (1-Z_U/m_U)^n]; W = X if no envelope."""
    tl, sl = len(at), len(as_)
    blocks = [np.arange(tl), tl + np.arange(sl)]
    degs = [(i, k - i) for k in range(n + 1) for i in range(k + 1)]
    MX = moments_f64(Sig, [at, as_], blocks, *monos, degs)
    MW = MX if envelope is None else moments_f64(Sig, [at, as_], blocks, *envelope, degs)
    dg = np.diag(Sig)
    mt, ms = float(at @ np.exp(dg[:tl] / 2)), float(as_ @ np.exp(dg[tl:] / 2))
    P = r + s
    U, wU = jac_nodes(r, s, NU)
    lo = rem = canc = 0.0
    for u, wu in zip(U, wU):
        mU = u * mt + (1 - u) * ms
        rawX = [sum(math.comb(k, i) * u ** i * (1 - u) ** (k - i) * MX[(i, k - i)] for i in range(k + 1)) for k in range(n + 1)]
        rawW = [sum(math.comb(k, i) * u ** i * (1 - u) ** (k - i) * MW[(i, k - i)] for i in range(k + 1)) for k in range(n + 1)]
        lU = sum(math.comb(P + j - 1, j) * central_from_raw(rawX, mU, j)[0] for j in range(n)) / mU ** P
        cW, cf = central_from_raw(rawW, mU, n)
        canc = max(canc, cf)
        lo += wu * lU
        rem += wu * A_rn(P, n, mU) * cW
    return lo, lo + rem, rem, (mt, ms), canc


def pair_beta(tl, sl, idx_t, idx_s):
    b = np.zeros(tl + sl)
    for i in idx_t:
        b[i] += 1
    for i in idx_s:
        b[tl + i] += 1
    return b


def quad_monos(Mat, tl, sl, coef_scale, rows):
    """Monomials of x^T Mat y with x = a_row1 * y_row1 (rows=('t','s') etc.); coef_scale*Mat_uv*a a."""
    B, C = [], []
    n1, n2 = (tl if rows[0] == 't' else sl), (tl if rows[1] == 't' else sl)
    off1, off2 = (0 if rows[0] == 't' else tl), (0 if rows[1] == 't' else tl)
    for u in range(n1):
        for v in range(n2):
            b = np.zeros(tl + sl)
            b[off1 + u] += 1
            b[off2 + v] += 1
            B.append(b)
            C.append(coef_scale * Mat[u, v] / (n1 * n2))
    return B, C


def cat(*ms):
    B, C = [], []
    for b, c in ms:
        B += list(b)
        C += list(c)
    return B, C


def mc_cross(R, tl, sl, qt, qs, nodes, N=NMC, seed=0, signedR=None):
    """Shared-key MC. Returns dict of per-sample means/se for observables and pointwise remainder/bound factors."""
    r = np.random.default_rng(seed)
    Lr = np.linalg.cholesky(R[:sl, :sl] + 1e-14 * np.eye(sl))
    at, as_ = np.full(tl, 1 / tl), np.full(sl, 1 / sl)
    Sig, _, _ = joint_sigma(R, tl, sl, qt, qs)
    dg = np.diag(Sig)
    mt, ms = float(at @ np.exp(dg[:tl] / 2)), float(as_ @ np.exp(dg[tl:] / 2))
    Rn = R if signedR is None else signedR
    acc = {}
    covacc = np.zeros((tl + sl, tl + sl))
    gjerr = 0.0

    def add(k, v):
        s1, s2 = acc.get(k, (0.0, 0.0))
        acc[k] = (s1 + v.sum(), s2 + (v ** 2).sum())

    for _ in range(N // CH):
        K = np.einsum('ij,cjk->cik', Lr, r.standard_normal((CH, sl, D)))
        gt = K[:, :tl] @ qt / D
        gs = K @ qs / D
        ht = gt - gt.mean(1, keepdims=True)
        hs = gs - gs.mean(1, keepdims=True)
        hh = np.concatenate([ht, hs], 1)
        covacc += hh.T @ hh
        ut, us = np.exp(ht) * at, np.exp(hs) * as_
        Zt, Zs = ut.sum(1), us.sum(1)
        pt, ps = ut / Zt[:, None], us / Zs[:, None]
        obs = {
            "O1": (pt[:, 0] * ps[:, sl - 1], ut[:, 0] * us[:, sl - 1], 2),
            "O2": (np.einsum('ci,ij,cj->c', pt, Rn[:tl, :sl], ps), np.einsum('ci,ij,cj->c', ut, Rn[:tl, :sl], us), 2),
            "O3": (pt[:, 0] * pt[:, 1] * ps[:, 0] * ps[:, sl - 1], ut[:, 0] * ut[:, 1] * us[:, 0] * us[:, sl - 1], 4),
        }
        Wq = (np.einsum('ci,ij,cj->c', ut, Rn[:tl, :tl], ut), np.einsum('ci,ij,cj->c', us, Rn[:sl, :sl], us))
        obs["Qp"] = ((Wq[0] + Wq[1] + 2 * obs["O2"][1]) / (Zt * Zs), Wq[0] + Wq[1] + 2 * obs["O2"][1], 2)
        obs["Qm"] = ((Wq[0] + Wq[1] - 2 * obs["O2"][1]) / (Zt * Zs), Wq[0] + Wq[1] - 2 * obs["O2"][1], 2)
        obs["W43"] = (0.5 * (Wq[0] + Wq[1]) / (Zt * Zs), 0.5 * (Wq[0] + Wq[1]), 2)
        add("Zt", Zt)
        add("Zs", Zs)
        add("indep", pt[:, 0])
        add("indep2", ps[:, sl - 1])
        for P, (U, wU) in nodes.items():
            ZU = Zt[:, None] * U[None, :] + Zs[:, None] * (1 - U[None, :])
            mU = mt * U + ms * (1 - U)
            r_, s_ = (1, 1) if P == 2 else (2, 2)
            gjerr = max(gjerr, np.abs((ZU ** -P) @ wU * Zt ** r_ * Zs ** s_ - 1).max())
            for n in (2, 4, 6):
                G = (R_exact(ZU, mU[None, :], P, n)) @ wU
                F = ((1 - ZU / mU[None, :]) ** n) @ (wU * np.array([A_rn(P, n, x) for x in mU]))
                for k, (val, X, PP) in obs.items():
                    if PP == P:
                        add(f"{k}_rem{n}", X * G)
                        add(f"{k}_F{n}", np.abs(X) * F)
        for k, (val, X, PP) in obs.items():
            add(k, val)
    out = {k: (s1 / N, math.sqrt(max(s2 / N - (s1 / N) ** 2, 0) / N)) for k, (s1, s2) in acc.items()}
    return out, covacc / N, Sig, gjerr


print("=== cross rows t != s conditional on (q_t, q_s), shared-key MC 1e7")
rho_t2, rho_s2, cphi = 8.0, 12.0, 0.6
qt = math.sqrt(rho_t2) * np.eye(D)[0]
qs = math.sqrt(rho_s2) * (cphi * np.eye(D)[0] + math.sqrt(1 - cphi ** 2) * np.eye(D)[1])
nodes = {2: jac_nodes(1, 1, 24), 4: jac_nodes(2, 2, 24)}
for Rkind in ("toy", "signed"):
    for T in ((4, 5, 6) if Rkind == "toy" else (5,)):
        R = toy_R(T) if Rkind == "toy" else signed_R(T)
        tl, sl = T - 1, T
        Sig, at, as_ = joint_sigma(R, tl, sl, qt, qs)
        res, covmc, _, gjerr = mc_cross(R, tl, sl, qt, qs, nodes, seed=T + (100 if Rkind == "signed" else 0))
        relc = np.abs(covmc - Sig).max() / np.abs(Sig).max()
        check(f"[{Rkind} T={T}] sec 1 joint conditional covariance of centered rows vs shared-key MC", relc < 3e-3,
              f"max |emp - formula| / max|Sigma| = {relc:.1e}")
        check(f"[{Rkind} T={T}] Gauss-Jacobi(24) reproduces Z_t^-r Z_s^-s pointwise", gjerr < 1e-10, f"max rel err {gjerr:.1e}")
        mons = {
            "O1": ([pair_beta(tl, sl, [0], [sl - 1])], [at[0] * as_[sl - 1]]),
            "O2": quad_monos(R[:tl, :sl], tl, sl, 1.0, ('t', 's')),
            "O3": ([pair_beta(tl, sl, [0, 1], [0, sl - 1])], [at[0] * at[1] * as_[0] * as_[sl - 1]]),
        }
        Wtt = quad_monos(R[:tl, :tl], tl, sl, 1.0, ('t', 't'))
        Wss = quad_monos(R[:sl, :sl], tl, sl, 1.0, ('s', 's'))
        Xts = mons["O2"]
        mons["Qp"] = cat(Wtt, Wss, (Xts[0], [2 * c for c in Xts[1]]))
        mons["Qm"] = cat(Wtt, Wss, (Xts[0], [-2 * c for c in Xts[1]]))
        env43 = cat((Wtt[0], [0.5 * c for c in Wtt[1]]), (Wss[0], [0.5 * c for c in Wss[1]]))
        Rblock = np.block([[R[:tl, :tl], R[:tl, :sl]], [R[:sl, :tl], R[:sl, :sl]]])
        check(f"[{Rkind} T={T}] PSD block [[R_tt,R_ts],[R_st,R_ss]] >= 0", np.linalg.eigvalsh(Rblock).min() > -1e-12,
              f"min eig {np.linalg.eigvalsh(Rblock).min():.2e}; min R_ts entry {R[:tl, :sl].min():.3f}")
        brs = {}
        for name, (r_, s_) in (("O1", (1, 1)), ("O2", (1, 1)), ("O3", (2, 2)), ("Qp", (1, 1)), ("Qm", (1, 1))):
            if Rkind == "signed" and name in ("O1", "O3"):
                continue
            if Rkind == "toy" and name in ("Qp", "Qm"):
                continue
            for n in (2, 4, 6):
                env = env43 if (name == "O2" and Rkind == "signed") else None
                lo, hi, rem_b, (mt, ms), canc = bracket_cross(Sig, at, as_, mons[name], r_, s_, n, envelope=env)
                lo48, hi48, *_ = bracket_cross(Sig, at, as_, mons[name], r_, s_, n, envelope=env, NU=48)
                truth, se = res[name]
                if env is None:
                    remmc, rse = res[f"{name}_rem{n}"]
                    Fm, Fse = res[f"{name}_F{n}"]
                    line = (f"truth {truth:.10e}({se:.1e}) lower {lo:.10e} upper {hi:.10e} | true rem (pointwise MC) {remmc:.3e}({rse:.1e}) "
                            f"bound {rem_b:.3e} [MC of bound {Fm:.3e}({Fse:.1e})] ratio {remmc / rem_b:.3f} | GJ24 vs 48 {abs(lo - lo48):.1e}"
                            f" | cancel {canc:.1e}")
                    ok = (lo - 4 * se <= truth <= hi + 4 * se) and (-4 * rse <= remmc <= rem_b + 4 * rse) and abs(Fm - rem_b) <= 4 * Fse + 1e-9 * rem_b
                    check(f"[{Rkind} T={T}] floor bracket {name} n={n} (mixed moments + U-quadrature)", ok, line)
                    brs[(name, n)] = (lo, hi)
                else:
                    line = f"(4.3) envelope lambda=1: truth {truth:.10e}({se:.1e}) bracket [{lo - rem_b:.10e}, {hi:.10e}] width {2 * rem_b:.2e}"
                    check(f"[{Rkind} T={T}] (2.5)+(4.3) bracket p_t^T R_ts p_s n={n}", lo - rem_b - 4 * se <= truth <= hi + 4 * se, line)
                    brs[("O2env", n)] = (lo - rem_b, hi)
        if Rkind == "signed":
            for n in (2, 4, 6):
                Lp, Up = brs[("Qp", n)]
                Lm, Um = brs[("Qm", n)]
                lo, hi = (Lp - Um) / 4, (Up - Lm) / 4
                truth, se = res["O2"]
                check(f"[signed T={T}] (4.2) PSD-split bracket n={n}", lo - 4 * se <= truth <= hi + 4 * se,
                      f"[{lo:.10e}, {hi:.10e}] width {hi - lo:.2e} vs truth {truth:.10e}({se:.1e}); (4.3) width {brs[('O2env', n)][1] - brs[('O2env', n)][0]:.2e}")
            check(f"[signed T={T}] numerator really sign-indefinite", R[:tl, :sl].min() < 0, f"min R_ts {R[:tl, :sl].min():.3f}")
        if Rkind == "toy":
            ind = res["indep"][0] * res["indep2"][0]
            truth, se = res["O1"]
            check(f"[toy T={T}] CONTROL independent-rows tensorization E[p_tu]E[p_sv] differs from truth (must fire)",
                  abs(ind - truth) > 6 * se, f"product {ind:.8e} vs joint {truth:.8e} ({se:.1e}), diff {(ind - truth) / se:.1f} se")
        print(f"  ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- GH exact truth at small rows
print("=== exact tensor Gauss-Hermite truth for cross rows tl=2, sl=3 (3 latent dims)")
R = toy_R(3)
tl, sl = 2, 3
Sig, at, as_ = joint_sigma(R, tl, sl, qt * 2, qs * 1.5)
L = gauss_sampler(Sig)
for npts in (40, 56):
    h, w = gh_rule(L, npts)
    ut, us = np.exp(h[:, :tl]) * at, np.exp(h[:, tl:]) * as_
    Zt, Zs = ut.sum(1), us.sum(1)
    tr1 = w @ (ut[:, 0] * us[:, 2] / (Zt * Zs))
    tr3 = w @ (ut[:, 0] * ut[:, 1] * us[:, 0] * us[:, 2] / (Zt * Zs) ** 2)
    print(f"  GH{npts}: E[p_t0 p_s2] = {tr1:.15e}, E[p_t0 p_t1 p_s0 p_s2] = {tr3:.15e}")
for name, mon, (r_, s_), tr in (("p_t0 p_s2", ([pair_beta(tl, sl, [0], [2])], [at[0] * as_[2]]), (1, 1), tr1),
                                ("p_t0 p_t1 p_s0 p_s2", ([pair_beta(tl, sl, [0, 1], [0, 2])], [at[0] * at[1] * as_[0] * as_[2]]), (2, 2), tr3)):
    for n in (2, 4, 6):
        lo, hi, rem_b, _, canc = bracket_cross(Sig, at, as_, mon, r_, s_, n, NU=48)
        check(f"GH cross bracket {name} n={n}", lo <= tr <= hi,
              f"truth {tr:.15e} in [{lo:.15e}, {hi:.15e}]; true rem {tr - lo:.3e} bound {rem_b:.3e} ratio {(tr - lo) / rem_b:.3f}")
    lo3, *_ = bracket_cross(Sig, at, as_, mon, r_, s_, 3, NU=48)
    check(f"CONTROL GH cross {name}: odd n=3 'lower bound' exceeds truth (must fire)", lo3 > tr, f"S_3 value {lo3:.15e} vs truth {tr:.15e}")

# ---------------------------------------------------------------- softmax derivative + (2.5)
print("=== softmax derivative identity and (2.5) on derivative observables")
g = rng.standard_normal(6)
p = np.exp(g) / np.exp(g).sum()
J = np.zeros((6, 6))
for j in range(6):
    e = np.zeros(6)
    e[j] = 1e-6
    pp = np.exp(g + e) / np.exp(g + e).sum()
    pm = np.exp(g - e) / np.exp(g - e).sum()
    J[:, j] = (pp - pm) / 2e-6
check("dp_i/dg_j = delta_ij p_i - p_i p_j (finite differences)", np.abs(J - (np.diag(p) - np.outer(p, p))).max() < 1e-9,
      f"max err {np.abs(J - (np.diag(p) - np.outer(p, p))).max():.1e}")
T = 6
R = toy_R(T)
a = np.full(T, 1 / T)
Hc = centering(a)
Sig = 8.0 / 64 * Hc @ R @ Hc.T
m = float(a @ np.exp(np.diag(Sig) / 2))
blocks = [np.arange(T)]
wpoly = 2


def row_bracket(betas, coefs, r, n, poly):
    M = moments_f64(Sig, [a], blocks, betas, coefs, [(j,) for j in range(n + 1)], poly=poly)
    raw = [M[(j,)] for j in range(n + 1)]
    lo = sum(math.comb(r + j - 1, j) * central_from_raw(raw, m, j)[0] for j in range(n)) / m ** r
    return lo, A_rn(r, n, m) * central_from_raw(raw, m, n)[0]


Lh = gauss_sampler(Sig)
r2 = np.random.default_rng(31)
acc = {}
for _ in range(NMC // 1_000_000):
    h = r2.standard_normal((1_000_000, Lh.shape[1])) @ Lh.T
    pr = np.exp(h) / np.exp(h).sum(1, keepdims=True)
    for k, v in (("Ydiag", pr[:, 0] * (1 - pr[:, 0]) * h[:, wpoly] ** 2), ("Yoff", -pr[:, 0] * pr[:, 3] * h[:, wpoly] ** 2)):
        s1, s2 = acc.get(k, (0.0, 0.0))
        acc[k] = (s1 + v.sum(), s2 + (v ** 2).sum())
st = {k: (s1 / NMC, math.sqrt((s2 / NMC - (s1 / NMC) ** 2) / NMC)) for k, (s1, s2) in acc.items()}
e0 = np.eye(T)[0]
for n in (2, 4, 6):
    L1, B1 = row_bracket([e0], [a[0]], 1, n, wpoly)
    L2, B2 = row_bracket([2 * e0], [a[0] ** 2], 2, n, wpoly)
    Lc, Bc = row_bracket([e0 + np.eye(T)[i] for i in range(T)] + [2 * e0], [a[0] * a[i] for i in range(T)] + [-a[0] ** 2], 2, n, wpoly)
    truth, se = st["Ydiag"]
    term_lo, term_hi = L1 - L2 - B2, L1 + B1 - L2
    check(f"(2.5) termwise bracket p_0(1-p_0) h_2^2 n={n}", term_lo - 4 * se <= truth <= term_hi + 4 * se,
          f"truth {truth:.10e}({se:.1e}) in [{term_lo:.10e}, {term_hi:.10e}] width {B1 + B2:.2e}")
    check(f"(2.5) contracted bracket p_0(1-p_0) h_2^2 n={n}", Lc - 4 * se <= truth <= Lc + Bc + 4 * se,
          f"[{Lc:.10e}, {Lc + Bc:.10e}] width {Bc:.2e}; termwise/contracted width {(B1 + B2) / Bc:.1f}")
    Lo, Bo = row_bracket([e0 + np.eye(T)[3]], [a[0] * a[3]], 2, n, wpoly)
    truth, se = st["Yoff"]
    check(f"(2.5) bracket -p_0 p_3 h_2^2 n={n}", -Lo - Bo - 4 * se <= truth <= -Lo + 4 * se,
          f"truth {truth:.10e}({se:.1e}) in [{-Lo - Bo:.10e}, {-Lo:.10e}]")
print(f"total time {time.time() - t0:.0f}s")
summary()
