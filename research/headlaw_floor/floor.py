"""Idea 1: Jensen floor + exact lognormal moments, at the P126 score-closure setup.
Centre each score row at its causal-uniform mean: Z~ = sum a_u e^{g~_u} >= 1 (Jensen). Given the queries the centred
scores are Gaussian, so every E[num Z~^k] is a closed-form sum of lognormal moments (multisets, hl_common.Joint /
batch_moments). Even-n Taylor of Z~^-pw around m = E[Z~|q] gives a two-sided bracket; integrate over the query law
(chi_d for one row, Wishart_2 for two rows), truncated with the tail mass charged at the trivial bound max R."""
import os
import sys
import time
import numpy as np
from stieltjes import brackets_from_moments
from hl_common import (D, check, summary, cov_C, R_of, centering, Joint, multisets, batch_moments, bracket_same,
                       bracket_cross, central, chi_nodes, wishart_nodes, tail_coef, taylor_coefs)

T0 = time.time()
U_CUT = 9.0          # |q|/sqrt(R_tt) truncation (chi_8 tail 3e-14)
QUICK = os.environ.get("QUICK") == "1"


def tprint(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ one-row and two-row brackets, integrated over q
def row_moments(R, t, theta, s_tt_scale, kmax, num4=False):
    """Raw moments E[num_tt Z~^k | |q_t|], k <= kmax, at |q_t|^2 = R_tt u^2 for the given u-array (s_tt_scale = u^2)."""
    p = t + 1
    K = centering(R, [p])[0][0]
    Sig = (theta ** 2 * R[t, t] * s_tt_scale / D ** 2)[:, None, None] * K[None]
    m = (np.exp(np.diagonal(Sig, axis1=1, axis2=2) / 2) / p).sum(1)
    Wb = R[:p, :p]
    if num4:
        mom = {(k,): np.array([Joint(Si, [p]).mom4(Wb, Wb, (k,)) for Si in Sig]) for k in range(kmax + 1)}
    else:
        mom = batch_moments(Sig, [p], 0, 0, Wb, [(k,) for k in range(kmax + 1)])
    return mom, m


def same_row(R, t, theta, nq=24, kmax=4, num4=False):
    """Brackets on E[p_t^T R p_t] (pw 2) or E[(p_t^T R p_t)^2] (pw 4): idea 1 for even n <= kmax, Stieltjes for K <= kmax.
    Returns {method: (lo, up)} integrated over chi_d (tail charged at the trivial bound), and the n = 2 main term."""
    pw = 4 if num4 else 2
    u, w, tail = chi_nodes(nq, U_CUT)
    mom, m = row_moments(R, t, theta, u ** 2, kmax, num4)
    rmax = R[:t + 1, :t + 1].max() ** (2 if num4 else 1)
    out = {}
    for n in range(2, kmax + 1, 2):
        lo, up = bracket_same(mom, m, pw, n)
        out[f"taylor{n}"] = (w @ np.clip(lo, 0, rmax), w @ np.clip(up, 0, rmax) + tail * rmax)
    if t > 0:
        for K in range(2, kmax + 1):
            lt, ut_ = bracket_same(mom, m, pw, K - K % 2)
            br = np.array([brackets_from_moments([mom[(k,)][i] for k in range(K + 1)], m[i], K, pw) or (lt[i], ut_[i])
                           for i in range(len(u))])
            out[f"stieltjes{K}"] = (w @ np.clip(br[:, 0], 0, rmax), w @ np.clip(br[:, 1], 0, rmax) + tail * rmax)
    main2 = w @ (sum(taylor_coefs(pw, 2)[k] * central(mom, m, None, k, 0) for k in range(2)) / m ** pw)
    return out, main2


def cross_row(R, t, s_, theta, n=2, nq=16, nr=8, lowers=("tangent", "cs"), num4=False):
    """Brackets on E[p_t^T R p_s] (or E[(p_t^T R p_s)^2] with num4), t != s (numerator >= 0: R >= 0 entrywise).
    Lower bounds: 'tangent' (convexity of (w_t w_s)^-pw), 'product' (exact x_t^n x_s^n moment) or 'cs' (product term
    bounded pathwise by sqrt(num_tt x_t^2n * num_ss x_s^2n), R PSD, i.e. by one-row moments reused across pairs)."""
    pw = 2 if num4 else 1
    pt, ps = t + 1, s_ + 1
    bl = centering(R, [pt, ps])
    S2 = np.array([[R[t, t], R[t, s_]], [R[s_, t], R[s_, s_]]])
    gx, gy, gc, w, excl = wishart_nodes(S2, nq, nr, U_CUT)
    c = theta ** 2 / D ** 2
    Sig = np.empty((len(w), pt + ps, pt + ps))
    Sig[:, :pt, :pt] = c * gx[:, None, None] * bl[0][0]
    Sig[:, pt:, pt:] = c * gy[:, None, None] * bl[1][1]
    Sig[:, :pt, pt:] = c * gc[:, None, None] * bl[0][1]
    Sig[:, pt:, :pt] = c * gc[:, None, None] * bl[1][0]
    dg = np.diagonal(Sig, axis1=1, axis2=2)
    m0 = (np.exp(dg[:, :pt] / 2) / pt).sum(1)
    m1 = (np.exp(dg[:, pt:] / 2) / ps).sum(1)
    degs = sorted({(i, j) for i in range(n + 1) for j in range(n + 1) if (i < n and j < n) or i * j == 0}
                  | ({(i, j) for i in range(n + 1) for j in range(n + 1)} if "product" in lowers else set()))
    if num4:
        mom = {}
        for dg_ in degs:
            mom[dg_] = np.array([Joint(Si, [pt, ps]).mom4(*(2 * [np.pad(R[:pt, :ps], ((0, ps), (pt, 0)))]), dg_) for Si in Sig])
    else:
        mom = batch_moments(Sig, [pt, ps], 0, 1, R[:pt, :ps], degs)
    rmax = R[:pt, :ps].max() ** pw
    out = {}
    for lower in lowers:
        if lower == "cs":
            lo_t, up_, main = bracket_cross(mom, m0, m1, n, "tangent", pw)
            ut = np.sqrt(gx.reshape(nq, nq, nr)[:, 0, 0] / R[t, t])
            us = np.sqrt(gy.reshape(nq, nq, nr)[0, :, 0] / R[s_, s_])
            At = one_row_x2n(R, t, theta, ut, n, num4)
            As = one_row_x2n(R, s_, theta, us, n, num4)
            prod = np.sqrt(np.maximum(At[:, None, None] * As[None, :, None], 0)) * np.ones((1, 1, nr))
            ck = taylor_coefs(pw, n)
            c0 = np.array([tail_coef(pw, n, 1 - 1 / mm) for mm in m0])
            c1 = np.array([tail_coef(pw, n, 1 - 1 / mm) for mm in m1])
            lo = main - c0 * c1 * prod.ravel() / (m0 * m1) ** pw
            lo = np.maximum(lo, lo_t)
        else:
            lo, up_, main = bracket_cross(mom, m0, m1, n, lower, pw)
        out[lower] = (w @ np.clip(lo, 0, rmax), w @ np.clip(up_, 0, rmax) + excl * rmax)
    main2 = sum(taylor_coefs(pw, 2)[i] * taylor_coefs(pw, 2)[j] * central(mom, m0, m1, i, j)
                for i in range(2) for j in range(2)) / (m0 * m1) ** pw
    return out, w @ main2


_X2N = {}


def one_row_x2n(R, t, theta, u, n, num4):
    """E[num_tt x_t^(2n) | |q_t| = sqrt(R_tt) u] (cached per row)."""
    key = (id(R), t, theta, n, num4, u.tobytes())
    if key not in _X2N:
        mom, m = row_moments(R, t, theta, u ** 2, 2 * n, num4)
        _X2N[key] = central(mom, m, None, 2 * n, 0)
    return _X2N[key]


# ------------------------------------------------------------------ control-variate Monte Carlo reference
def mc_cv(R, theta, N, main2, rng, batch=4000):
    """Omega_hat = main2 (exact n = 2 Taylor mean) + MC mean of [p_t^T R p_s - n = 2 polynomial]; also plain MC."""
    T = len(R)
    a = np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]
    diagK = np.array([np.diag(centering(R, [t + 1])[0][0]) for t in range(T)], dtype=object)
    Kd = np.zeros((T, T))
    for t in range(T):
        Kd[t, :t + 1] = diagK[t]
    L = np.linalg.cholesky(R)
    acc = {k: [0.0, 0.0] for k in ("f", "r")}
    done = 0
    mask = np.tril(np.ones((T, T), bool))
    while done < N:
        B = min(batch, N - done)
        Q = L @ rng.standard_normal((B, T, D))
        Kk = L @ rng.standard_normal((B, T, D))
        X = theta * Q @ Kk.swapaxes(-1, -2) / D
        g = np.where(mask, X, 0.0)
        g = g - (a * g).sum(-1, keepdims=True)
        y = np.where(mask, np.exp(g), 0.0)
        Ay = a * y
        Z = Ay.sum(-1)
        s = theta ** 2 * (Q ** 2).sum(-1) / D ** 2
        m = (a * np.exp(s[:, :, None] * Kd[None] / 2)).sum(-1)
        Num = Ay @ R @ Ay.swapaxes(-1, -2)
        f = Num / (Z[:, :, None] * Z[:, None, :])
        x = 1 - Z / m
        poly = Num / (m[:, :, None] * m[:, None, :]) * (1 + x)[:, :, None] * (1 + x)[:, None, :]
        dpoly = np.diagonal(Num, axis1=1, axis2=2) / m ** 2 * (1 + 2 * x)
        ii = np.arange(T)
        poly[:, ii, ii] = dpoly
        for k, v in (("f", f), ("r", f - poly)):
            acc[k][0] += v.sum(0)
            acc[k][1] += (v * v).sum(0)
        done += B
    res = {}
    for k, (s1, s2) in acc.items():
        mu = s1 / N
        res[k] = (mu, np.sqrt(np.maximum(s2 / N - mu * mu, 0) / N))
    return main2 + res["r"][0], res["r"][1], res["f"][0], res["f"][1]


# ------------------------------------------------------------------ Part A: conditional moments and the floor
def part_a():
    print("=== Part A: closed-form conditional moments vs MC; Jensen floor ===")
    rng = np.random.default_rng(1)
    R = R_of(cov_C(8))
    for rows, S in (([6], np.array([[0.4]])), ([6, 4], np.array([[0.4, 0.15], [0.15, 0.3]]))):
        bl = centering(R, rows)
        Sig = np.block([[S[i, j] * bl[i][j] for j in range(len(rows))] for i in range(len(rows))])
        J = Joint(Sig, rows)
        W = np.zeros((J.N, J.N))
        W[J.sl[0], J.sl[-1]] = R[:rows[0], :rows[-1]]
        n = 1_000_000 if not QUICK else 50_000
        X = np.linalg.cholesky(Sig + 1e-13 * np.eye(J.N)) @ rng.standard_normal((J.N, n))
        y = np.exp(X).T
        ay = y * J.a
        num = np.einsum("nu,uv,nv->n", ay, W, ay)
        Z = [ay[:, s_].sum(1) for s_ in J.sl]
        check(f"rows {rows}: Jensen floor min Z~ >= 1", min(z.min() for z in Z) >= 1 - 1e-12, f"min {min(z.min() for z in Z):.6f}")
        degl = [(0,), (1,), (2,), (4,)] if len(rows) == 1 else [(0, 0), (1, 1), (2, 0), (2, 2)]
        zs, zc = [], []
        Jw = Joint(2 * Sig, rows)      # control: E e^X = e^{Var X} (missing the 1/2) <=> Sig -> 2 Sig in exp(Sig/2 ...)
        Jw.Sig, Jw.E = Sig, np.exp(Sig)
        Jw.bh = Jw.a * np.exp(np.diag(Sig))
        for degs in degl:
            f = num * np.prod([Z[r] ** k for r, k in enumerate(degs)], 0)
            se = f.std() / np.sqrt(n)
            zs.append((J.mom2(W, degs) - f.mean()) / se)
            zc.append((Jw.mom2(W, degs) - f.mean()) / se)
            print(f"   rows {rows} degs {degs}: closed {J.mom2(W, degs):.8f}  MC {f.mean():.8f} +- {se:.1e}  z {zs[-1]:+.2f}")
        check(f"rows {rows}: closed-form E[num Z^k] vs MC, max |z| < 4", max(map(abs, zs)) < 4, f"max |z| {max(map(abs, zs)):.2f}")
        check(f"rows {rows}: control 'E e^X = e^Var' must FAIL (|z| > 8)", max(map(abs, zc)) > 8, f"max |z| {max(map(abs, zc)):.1f}")
        if len(rows) == 1:
            f4 = num ** 2 * Z[0]
            v4 = J.mom4(W, W, (1,))
            z4 = (v4 - f4.mean()) / (f4.std() / np.sqrt(n))
            check(f"rows {rows}: degree-4 numerator E[num^2 Z] vs MC |z| < 4", abs(z4) < 4, f"{v4:.8f} vs {f4.mean():.8f}, z {z4:+.2f}")
    # control: uncentred scores have no floor
    g = np.linalg.cholesky(0.4 * R[:6, :6]) @ rng.standard_normal((6, 200000))
    Zu = np.exp(g).mean(0)
    check("control: uncentred Z = mean e^g violates the floor (P(Z < 1) > 0.1)", (Zu < 1).mean() > 0.1, f"P(Z<1) = {(Zu < 1).mean():.3f}, min {Zu.min():.3f}")


# ------------------------------------------------------------------ Part B: conditional bracket vs CV-MC truth
def part_b():
    print("\n=== Part B: conditional brackets at fixed |q| (same row) vs control-variate MC truth ===")
    rng = np.random.default_rng(2)
    for T in (8, 32, 128):
        R = R_of(cov_C(T))
        for t in sorted({2, T - 1}):
            p = t + 1
            K = centering(R, [p])[0][0]
            for q2 in (8.0, 26.1):        # |q|^2 = E chi^2_8 and its 99.9 % quantile
                s = q2 / D ** 2
                J = Joint(s * K, [p])
                n_ = [2, 4, 6] if p <= 32 else [2]
                mom = {(k,): J.mom2(R[:p, :p], (k,)) for k in range(max(n_) + 1)}
                N = 2_000_000 if p <= 32 else 400_000
                if QUICK:
                    N //= 20
                X = np.linalg.cholesky(s * K + 1e-12 * np.eye(p)) @ rng.standard_normal((p, N))
                y = np.exp(X).T / p
                Z = y.sum(1)
                num = np.einsum("nu,uv,nv->n", y, R[:p, :p], y)
                m = J.m[0]
                x = 1 - Z / m
                for n in n_:
                    lo, up = bracket_same(mom, m, 2, n)
                    poly = num / m ** 2 * sum((k + 1) * x ** k for k in range(n))
                    r = num / Z ** 2 - poly
                    tru, se = r.mean(), r.std() / np.sqrt(N)
                    bd = up - lo
                    ok = (tru > -4 * se) and (tru < bd + 4 * se)
                    print(f"   T={T} t={t} |q|^2={q2}: n={n} true remainder {tru:.3e} +- {se:.1e}, bound {bd:.3e} "
                          f"(ratio {bd / tru if tru > 3 * se else float('nan'):.2f}); bound/E[num/Z^2] {bd / (num / Z ** 2).mean():.2e}")
                    check(f"T={T} t={t} q2={q2} n={n}: 0 <= remainder <= bound", ok, f"{tru:.3e} in [0, {bd:.3e}] (se {se:.1e})")
                    if n == 2:
                        # control: the floor-free constant C(n+1, n) (w >= 1 only) is NOT a bound once w < 1 is possible;
                        # control 2: dropping the remainder (zero width) must be rejected
                        check(f"T={T} t={t} q2={q2}: control 'zero remainder' must FAIL (true rem > 5 se)", tru > 5 * se, f"z {tru / se:.1f}")


# ------------------------------------------------------------------ Part C: full Omega brackets
def part_c(T, theta, N_mc, nq=24, nqx=16, nrx=8, conv=False, lowers=("tangent", "cs")):
    print(f"\n=== Part C: full Omega bracket, T={T}, theta={theta} ===")
    R = R_of(cov_C(T))
    meth_d, meth_x = {}, {}
    main2 = np.zeros((T, T))
    t1 = time.time()
    for t in range(T):
        br, main2[t, t] = same_row(R, t, theta, nq=nq, kmax=4 if t < 32 else 2)
        for k, v in br.items():
            meth_d.setdefault(k, {})[t] = v
    tdiag = time.time() - t1
    t1 = time.time()
    for t in range(T):
        for s_ in range(t):
            br, main2[t, s_] = cross_row(R, t, s_, theta, nq=nqx, nr=nrx, lowers=lowers)
            main2[s_, t] = main2[t, s_]
            for k, v in br.items():
                meth_x.setdefault(k, {})[(t, s_)] = v
    tcross = time.time() - t1
    tprint(f"T={T}: diagonal {tdiag:.1f}s, cross {tcross:.1f}s ({T * (T - 1) // 2} pairs)")
    lo, up = np.zeros((T, T)), np.zeros((T, T))
    for t in range(T):
        lo[t, t] = max(v[t][0] for v in meth_d.values() if t in v)
        up[t, t] = min(v[t][1] for v in meth_d.values() if t in v)
        for s_ in range(t):
            lo[t, s_] = lo[s_, t] = max(v[(t, s_)][0] for v in meth_x.values())
            up[t, s_] = up[s_, t] = min(v[(t, s_)][1] for v in meth_x.values())
    check(f"T={T} theta={theta}: every method's bracket is consistent (max lower <= min upper)", bool((lo <= up + 1e-13).all()),
          f"min (up - lo) {(up - lo).min():.2e}")
    if conv:
        ch = []
        for t, s_ in ((T - 1, T - 2), (T - 1, 0), (T // 2, T // 4)):
            br2, _ = cross_row(R, t, s_, theta, nq=nqx + 8, nr=nrx + 2, lowers=("tangent",))
            ch.append(max(abs(br2["tangent"][0] - meth_x["tangent"][(t, s_)][0]), abs(br2["tangent"][1] - meth_x["tangent"][(t, s_)][1])))
        br2, _ = same_row(R, T - 1, theta, nq=2 * nq, kmax=2)
        ch.append(max(abs(br2["taylor2"][0] - meth_d["taylor2"][T - 1][0]), abs(br2["taylor2"][1] - meth_d["taylor2"][T - 1][1])))
        print(f"   quadrature convergence (refined grids, 4 entries): max change {max(ch):.2e}")
        check(f"T={T} theta={theta}: quadrature converged to < 1e-2 of the narrowest bracket", max(ch) < 1e-2 * (up - lo)[np.triu_indices(T, 1)].min(),
              f"max change {max(ch):.2e} vs narrowest off-diagonal width {(up - lo)[np.triu_indices(T, 1)].min():.2e}")
    rng = np.random.default_rng(100 + T)
    om, se, omp, sep = mc_cv(R, theta, N_mc, main2, rng)
    iu = np.triu_indices(T)
    inside = (om >= lo - 4 * se) & (om <= up + 4 * se)
    check(f"T={T} theta={theta}: CV-MC Omega inside [lo, up] (+-4 se) on all {len(iu[0])} entries", bool(inside[iu].all()),
          f"{(~inside[iu]).sum()} outside; max se {se.max():.1e}; plain MC max se {sep.max():.1e}")
    zp = (omp - om) / np.maximum(np.sqrt(se ** 2 + sep ** 2), 1e-12)   # se floor: deterministic entries (row 0)
    check(f"T={T} theta={theta}: CV estimate agrees with plain MC (max |z| < 5)", np.abs(zp[iu]).max() < 5, f"max |z| {np.abs(zp[iu]).max():.2f}")
    rem = om - main2
    zr = rem / np.maximum(se, 1e-15)
    check(f"T={T} theta={theta}: control 'Omega = n=2 main term (no remainder)' must FAIL (max |z| > 8)", np.abs(zr[iu]).max() > 8,
          f"max |z| {np.abs(zr[iu]).max():.1f}")
    half = (up - lo) / 2
    o0 = np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]
    sig = np.abs(om - o0 @ R @ o0.T)
    print(f"   T={T} theta={theta}: max|Omega| {np.abs(om).max():.4f}, ||Omega||_F {np.linalg.norm(om):.4f}, max|Omega-Omega_0| {sig.max():.3e}")
    print(f"   certified half-width (best method per entry): max {half.max():.3e}; max/max|Omega| {half.max() / np.abs(om).max():.3e}; "
          f"||.||_F/||Omega||_F {np.linalg.norm(half) / np.linalg.norm(om):.3e}; ||.||_op/||Omega||_op "
          f"{np.linalg.norm(half, 2) / np.linalg.norm(om, 2):.3e}; max/max|Omega-Omega_0| {half.max() / sig.max():.3e}")
    dd = np.arange(T)
    for k, v in meth_d.items():
        r_ = np.array([(v[t][1] - v[t][0]) / 2 / om[t, t] for t in v if t > 0])
        print(f"   diagonal {k:11s}: half-width/Omega_tt max {r_.max():.3e}, median {np.median(r_):.3e} ({len(r_)} rows)")
    for k, v in meth_x.items():
        r_ = np.array([(b[1] - b[0]) / 2 / om[ts] for ts, b in v.items()])
        print(f"   off-diag {k:11s}: half-width/entry max {r_.max():.3e}, median {np.median(r_):.3e}; "
              f"max half-width/max|Omega| {max((b[1] - b[0]) / 2 for b in v.values()) / np.abs(om).max():.3e}")
    up2 = np.array([meth_x["tangent"][(t, s_)][1] for t in range(T) for s_ in range(t)])
    m2 = np.array([main2[t, s_] for t in range(T) for s_ in range(t)])
    tr = np.array([rem[t, s_] for t in range(T) for s_ in range(t)])
    sg = np.array([se[t, s_] for t in range(T) for s_ in range(t)])
    ok = np.abs(tr) > 5 * sg
    if ok.any():
        print(f"   off-diagonal: (upper - main)/true remainder (entries > 5 se, {ok.sum()}): median {np.median((up2 - m2)[ok] / tr[ok]):.2f}, "
              f"max {np.max((up2 - m2)[ok] / tr[ok]):.2f}")
    return dict(lo=lo, up=up, om=om, se=se, main2=main2, tdiag=tdiag, tcross=tcross)


def part_c_control(T, theta):
    """Control: cross rows with the query correlation dropped (independent q_t, q_s) must leave the bracket."""
    import hl_common as hc
    R = R_of(cov_C(T))
    t, s_ = T - 1, T - 2
    br, _ = cross_row(R, t, s_, theta, lowers=("tangent",))
    orig = wishart_nodes
    g = globals()
    g["wishart_nodes"] = lambda S2, *a, **k: orig(np.diag(np.diag(S2)), *a, **k)
    brc, _ = cross_row(R, t, s_, theta, lowers=("tangent",))
    g["wishart_nodes"] = orig
    return br["tangent"], brc["tangent"]


def part_d(T, N_mc, pairs, rows):
    """Degree-4 monomials (the adjoint's): Psi_tt = E[(p_t^T R p_t)^2], Psi_ts = E[(p_t^T R p_s)^2]."""
    print(f"\n=== Part D: degree-4 monomials, T={T}, theta=1 ===")
    R = R_of(cov_C(T))
    rng = np.random.default_rng(7 + T)
    L = np.linalg.cholesky(R)
    mask = np.tril(np.ones((T, T), bool))
    s1 = s2 = 0.0
    done = 0
    while done < N_mc:
        B = min(4000, N_mc - done)
        X = L @ rng.standard_normal((B, T, D)) @ (L @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
        X = np.where(mask, X, -np.inf)
        P = np.exp(X - X.max(-1, keepdims=True))
        P /= P.sum(-1, keepdims=True)
        F = (P @ R @ P.swapaxes(-1, -2)) ** 2
        s1, s2 = s1 + F.sum(0), s2 + (F * F).sum(0)
        done += B
        om = s1 / done if done == B else om
    mu = s1 / N_mc
    se = np.sqrt(np.maximum(s2 / N_mc - mu * mu, 0) / N_mc)
    for t in rows:
        t1 = time.time()
        br, _ = same_row(R, t, 1.0, nq=24, kmax=4 if t < 16 else 2, num4=True)
        lo, up = max(b[0] for b in br.values()), min(b[1] for b in br.values())
        ok = lo - 4 * se[t, t] <= mu[t, t] <= up + 4 * se[t, t]
        best = min(br, key=lambda k: br[k][1] - br[k][0])
        print(f"   Psi_tt t={t}: MC {mu[t, t]:.6f} +- {se[t, t]:.1e}; " + "; ".join(f"{k} half/val {(b[1] - b[0]) / 2 / mu[t, t]:.2e}" for k, b in br.items())
              + f"  ({time.time() - t1:.1f}s)")
        check(f"T={T} Psi_{t}{t} inside the degree-4 bracket", ok, f"[{lo:.6f}, {up:.6f}] best {best}")
        # control: Psi = Omega^2 (ignores the variance of p^T R p)
        if t == rows[-1]:
            br2, _ = same_row(R, t, 1.0, nq=24, kmax=4)
            o2 = (br2["stieltjes4"][0] + br2["stieltjes4"][1]) / 2
            check(f"T={T} t={t}: control 'Psi_tt = Omega_tt^2' must FAIL (|z| > 8)", abs(o2 ** 2 - mu[t, t]) / se[t, t] > 8,
                  f"Omega^2 {o2 ** 2:.6f} vs Psi {mu[t, t]:.6f}, z {(o2 ** 2 - mu[t, t]) / se[t, t]:.1f}")
    for t, s_ in pairs:
        t1 = time.time()
        br, _ = cross_row(R, t, s_, 1.0, nq=12, nr=6, lowers=("tangent", "cs"), num4=True)
        lo, up = max(b[0] for b in br.values()), min(b[1] for b in br.values())
        ok = lo - 4 * se[t, s_] <= mu[t, s_] <= up + 4 * se[t, s_]
        print(f"   Psi_ts ({t},{s_}): MC {mu[t, s_]:.6f} +- {se[t, s_]:.1e}; " + "; ".join(f"{k} half/val {(b[1] - b[0]) / 2 / mu[t, s_]:.2e}" for k, b in br.items())
              + f"  ({time.time() - t1:.1f}s)")
        check(f"T={T} Psi_({t},{s_}) inside the two-floor degree-4 bracket", ok, f"[{lo:.6f}, {up:.6f}]")


if __name__ == "__main__":
    part_a()
    part_b()
    res8 = part_c(8, 1.0, 400_000 if not QUICK else 20000, conv=True, lowers=("tangent", "cs", "product"))
    br, brc = part_c_control(8, 1.0)
    print(f"   control (T=8, entry (7,6)): bracket [{br[0]:.6f}, {br[1]:.6f}]; independent-query variant [{brc[0]:.6f}, {brc[1]:.6f}]")
    check("T=8 control 'independent queries across rows' must leave the true bracket", brc[1] < br[0] or brc[0] > br[1],
          f"CV-MC {res8['om'][7, 6]:.6f} +- {res8['se'][7, 6]:.1e}")
    for th in (0.5, 2.0):
        part_c(8, th, 200_000 if not QUICK else 20000)
    part_c(32, 1.0, 200_000 if not QUICK else 10000, conv=True)
    part_d(8, 400_000 if not QUICK else 20000, pairs=((7, 6), (7, 0), (5, 2)), rows=(1, 3, 7))
    part_d(32, 1_000_000 if not QUICK else 10000, pairs=(), rows=(3, 15, 31))   # 1e6: the Psi = Omega^2 control needs it at t = 31
    summary()
