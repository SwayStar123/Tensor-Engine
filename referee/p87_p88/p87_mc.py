"""Referee checks for P87 (hidden-group sign atoms at a symmetric Gaussian readout).

Each check compares an exact finite-width simulation at growing m with a limit prediction computed independently
(quadrature / enumeration), and where relevant against the competing prediction it must exclude at the largest m.
Tolerance, fixed a priori (as in referee/p80/atoms_mc.py): 4 SE + |pred| / sqrt(m). Exit code 1 on any failure.
Usage: python referee/p87_p88/p87_mc.py [--quick] [--only=<case>]
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "p80"))
from atoms_mc import FAILS, MU, ONLY, QUICK, TRIALS, WIDTHS, check, curv, hidden_case, mean_se, softmax  # noqa: E402

SQPI = 2 / math.sqrt(math.pi)  # E|Z1 - Z2| for Z iid N(0, 1)


def extrapolate(name, pts, pred, alt=None):
    """Weighted LS fit of sqrt(m)-scaled estimates to c0 + c1 / sqrt(m) (the O(1/m) remainder of E[a_true - a_lead]
    becomes O(m^-1/2) after scaling); checks the intercept c0 against pred (4 SE) and excludes alt."""
    m, y, se = (np.array(v, dtype=float) for v in zip(*pts))
    X = np.stack([np.ones_like(m), m ** -0.5], 1) / se[:, None]
    cov = np.linalg.inv(X.T @ X)
    c0, c1 = cov @ X.T @ (y / se)
    s0 = math.sqrt(cov[0, 0])
    ok = abs(c0 - pred) <= 4 * s0 and (alt is None or abs(c0 - alt) > 4 * s0)
    flag(name, ok, f"intercept {c0:.4f} ± {s0:.4f} (slope {c1:.3f}) vs pred {pred:.4f}"
         + ("" if alt is None else f", alt {alt:.4f}"))


def flag(name, ok, msg):
    print(f"  {name}: {msg}  " + ("PASS" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- target with the Theorem-2 variance reduction
def target_a1(seed, q=(0.5, 0.3, 0.2), N=3, trials=None):
    """sqrt(m) E[a_true - a_lead] -> a1 = 0.0178 (alt 0). On the atom the r0 term is dropped (exact by Theorem 2:
    E[r0^T T | atom] = 0); off the atom the held label is integrated out (r -> p - q)."""
    print("\n== target a1, Theorem-2 estimator (one token, K=3, B=3, tanh(.+0.5), eta/m on W)")
    rng = np.random.default_rng(seed)
    K, trials = len(q), trials or 4 * TRIALS
    xg, wg = np.polynomial.hermite_e.hermegauss(200)
    wg = wg / math.sqrt(2 * math.pi)
    d = (wg / np.cosh(xg + 0.5) ** 2).sum()
    kap = MU ** 2 * d
    a1 = 6 * math.prod(q) * kap * math.sqrt(1 - d) / K * math.sqrt(math.pi / 2)
    u = np.full(K, 1 / K)
    pts = []
    for m in WIDTHS:
        vals = []
        for start in range(0, trials, 1000):
            n = min(1000, trials - start)
            labs = (rng.random((n, N))[..., None] > np.cumsum(q)).sum(-1)
            nk = np.stack([(labs == k).sum(1) for k in range(K)], 1)
            atom = (nk == N // K).all(1)
            e = rng.standard_normal((n, m))
            xh = np.tanh(np.sqrt((e ** 2).mean(1, keepdims=True)) * rng.standard_normal((n, m)) + 0.5)
            R = rng.standard_normal((n, K, m)) / m
            p = softmax(np.einsum("nkm,nm->nk", R, xh))
            L = np.abs(e).mean(1, keepdims=True)
            T = {}
            for mode, coef in (("true", N * p - nk), ("lead", N / K - nk)):
                dh = -L * np.sign(np.einsum("nkm,nk->nm", R, coef))
                T[mode] = np.einsum("nkm,nm->nk", R, (1 - xh ** 2) * dh) * m  # step eta/m, eta = 1
            T = {k: v / m for k, v in T.items()}
            r_atom = p - u
            r_off = p - np.asarray(q)
            da = np.where(atom, -(r_atom * T["true"]).sum(1), -(r_off * (T["true"] - T["lead"])).sum(1))
            vals.append(math.sqrt(m) * da)
        mc, se = mean_se(np.concatenate(vals))
        pts.append((m, mc, se))
        print(f" m={m}: sqrt(m) E[a true - a lead] = {mc:.4f} ± {se:.4f}")
    extrapolate("sqrt(m) E[a true - a lead] -> a1 (extrapolated)", pts, a1, alt=0.0)


# ---------------------------------------------------------------- hidden bias vector, two tokens, rank-2 atoms
def angle_table(nq=120, nth=721):
    """g_t(th) = E[phi'_t sign(cos th phi'_A + sin th phi'_B)], phi' = sech^2(e + 1/2), e_A, e_B iid N(0,1);
    by tensor Gauss-Hermite quadrature. Returns th grid and g (2, nth), plus E phi'."""
    x, w = np.polynomial.hermite_e.hermegauss(nq)
    w = w / math.sqrt(2 * math.pi)
    dA, dB = np.meshgrid(1 / np.cosh(x + 0.5) ** 2, 1 / np.cosh(x + 0.5) ** 2, indexing="ij")
    W2 = np.outer(w, w)
    th = np.linspace(-math.pi, math.pi, nth)
    s = np.sign(np.cos(th)[:, None, None] * dA + np.sin(th)[:, None, None] * dB)
    g = np.stack([(W2 * dA * s).sum((1, 2)), (W2 * dB * s).sum((1, 2))])
    return th, g, (w / np.cosh(x + 0.5) ** 2).sum()


def bias_case(seed, tok_p=(0.5, 0.5), lab_p=((0.6, 0.4), (0.3, 0.7)), N=4, eta=1.0, lam=1.0):
    """x_s = tanh(e_s + b), b in R^m (init 1/2) trained alone by sign, step eta (mu-P for a bias: db = Theta(1)).
    K = 2. Leading direction per coordinate: sign(zeta_j sum_s phi'_sj gamma_s), gamma_s = (n_s2 - n_s1)/2.
    Atom: gamma_s = 0 for every present token; there W = tau(Delta) with Delta = lim sqrt(m) (f_s1 - f_s2),
    tau_t = -eta lam SQPI g_t(angle of (n_A Delta_A, n_B Delta_B)): a function of F only (2 = rank(C)(K-1) modes)."""
    print("\n== hidden bias vector, K=2, B=4, two tokens (rank-2 atoms), tanh(e + b), b0 = 1/2")
    rng = np.random.default_rng(seed)
    tok_p, lab_p = np.asarray(tok_p), np.asarray(lab_p)
    th, g, Ed = angle_table()
    xg, wg = np.polynomial.hermite_e.hermegauss(120)
    wg = wg / math.sqrt(2 * math.pi)
    Ex, Ex2 = (wg * np.tanh(xg + 0.5)).sum(), (wg * np.tanh(xg + 0.5) ** 2).sum()
    C = np.array([[Ex2, Ex ** 2], [Ex ** 2, Ex2]])  # token kernel E[x_s x_t]
    c = eta * lam * SQPI

    def tau(t, wA, wB):  # held-token contrast tangent for direction weights (wA, wB) (scalars or arrays)
        ang = np.arctan2(wB, wA)
        val = np.where(np.asarray(t) == 0, np.interp(ang, th, g[0]), np.interp(ang, th, g[1]))
        return -c * val * ((wA != 0) | (wB != 0))

    A = B_lead = dB = a1 = 0.0
    Pr_atom = 0.0
    held = [(t, y, tok_p[t] * lab_p[t, y]) for t in range(2) for y in range(2)]
    L = np.linalg.cholesky(2 * lam ** 2 * C)
    Dl = rng.standard_normal((400000, 2)) @ L.T  # Delta = lim sqrt(m)(f_1 - f_2) per token, Cov 2 lam^2 C
    for cells in itertools.product(range(4), repeat=N):
        toks, labs = [cc // 2 for cc in cells], [cc % 2 for cc in cells]
        pr = math.prod(tok_p[t] * lab_p[t, y] for t, y in zip(toks, labs))
        n = np.array([toks.count(s) for s in range(2)])
        gam = np.array([sum((y == 1) - (y == 0) for t, y in zip(toks, labs) if t == s) / 2 for s in range(2)])
        atom = (gam == 0).all()
        Pr_atom += pr * atom
        for t, y, ph in held:
            if not atom:
                tl = float(tau(t, gam[0], gam[1]))
                A -= pr * ph * (tl / 2) * (1 if y == 1 else -1)
                B_lead += pr * ph * tl ** 2 / 4
            else:
                tw = tau(t, n[0] * Dl[:, 0], n[1] * Dl[:, 1])
                dB += pr * ph * (tw ** 2).mean() / 4
                a1 -= pr * ph * (Dl[:, t] * tw).mean() / 4
    print(f"  limit: Pr(atom) = {Pr_atom:.4f}, A = {A:.4f}, B_lead = {B_lead:.4f}, dB = E[W^T H0 W] = {dB:.4f}, "
          f"B_true = {B_lead + dB:.4f}, a1 = {a1:.4f}")
    pts = []
    for m in WIDTHS:
        res = {k: [] for k in ("a_t", "b_t", "b_l", "da", "werr", "w2")}
        for start in range(0, TRIALS, 500):
            nb = min(500, TRIALS - start)
            toks = (rng.random((nb, N + 1)) > tok_p[0]).astype(int)
            labs = (rng.random((nb, N + 1)) > lab_p[toks, 0]).astype(int)
            e = rng.standard_normal((nb, 2, m))
            x = np.tanh(e + 0.5)
            d1, d2 = 1 - x ** 2, -2 * x * (1 - x ** 2)
            Z = rng.standard_normal((nb, 2, m))
            f = lam * np.einsum("nkm,nsm->nsk", Z, x) / m
            p = softmax(f)  # (nb, s, k)
            ar = np.arange(nb)
            ns = np.stack([(toks[:, :N] == s).sum(1) for s in range(2)], 1)
            nsk = np.zeros((nb, 2, 2))
            for i in range(N):
                nsk[ar, toks[:, i], labs[:, i]] += 1
            gam = (nsk[..., 1] - nsk[..., 0]) / 2
            atom = (gam == 0).all(1)
            th_, yh = toks[:, N], labs[:, N]
            ph, r = p[ar, th_], p[ar, th_] - np.eye(2)[yh]
            out = {}
            for mode, coef in (("true", ns[..., None] * p - nsk), ("lead", ns[..., None] / 2 - nsk)):
                gj = np.einsum("nsk,nkm,nsm->nm", coef, Z, d1)  # per-coordinate gradient (up to lam/(N m))
                db = -eta * np.sign(gj)
                fd = lam * np.einsum("nkm,nm->nk", Z, d1[ar, th_] * db) / m
                fdd = lam * np.einsum("nkm,nm->nk", Z, d2[ar, th_] * db ** 2) / m
                out[mode] = (-(r * fd).sum(1), curv(ph, fd) + (r * fdd).sum(1), fd)
            res["a_t"].append(out["true"][0])
            res["b_t"].append(out["true"][1])
            res["b_l"].append(out["lead"][1])
            # Theorem-2 estimator: atom -> -(p - u)^T T (exact); off-atom -> held label integrated out
            ft, fl = out["true"][2], out["lead"][2]
            da = np.where(atom, -((ph - 0.5) * ft).sum(1), -((ph - lab_p[th_]) * (ft - fl)).sum(1))
            res["da"].append(math.sqrt(m) * da)
            # dimension bound: on atoms, compare the measured contrast tangent with w(F_m)
            Dm = math.sqrt(m) * (f[..., 0] - f[..., 1])
            tw = tau(th_, ns[:, 0] * Dm[:, 0], ns[:, 1] * Dm[:, 1])
            tm = out["true"][2][:, 0] - out["true"][2][:, 1]
            res["werr"].append(((tm - tw) ** 2)[atom])
            res["w2"].append((tm ** 2)[atom])
        v = {k: np.concatenate(x) for k, x in res.items()}
        print(f" m={m}")
        check("E a true", *mean_se(v["a_t"]), A, m)
        pts.append((m, *mean_se(v["da"])))
        print(f"  sqrt(m) E[a true - a lead] = {pts[-1][1]:.4f} ± {pts[-1][2]:.4f}")
        check("E b lead", *mean_se(v["b_l"]), B_lead, m, alt=B_lead + dB)
        check("E b true", *mean_se(v["b_t"]), B_lead + dB, m, alt=B_lead)
        check("E[b true - b lead] -> E[W^T H0 W]", *mean_se(v["b_t"] - v["b_l"]), dB, m, alt=0.0)
        err, se = mean_se(v["werr"])
        rel = err / v["w2"].mean()
        flag("atom tangent = w(F_m)", rel < 4 / math.sqrt(m) + 4 * se / v["w2"].mean(),
             f"E|tau_m - w(F_m)|^2 / E tau_m^2 = {rel:.4f}, x m = {rel * m:.2f} (bound 4/sqrt(m) = {4 / math.sqrt(m):.4f})")
    extrapolate("sqrt(m) E[a true - a lead] -> a1 (extrapolated)", pts, a1, alt=0.0)


# ---------------------------------------------------------------- ReLU bias: per-coordinate (partial) atoms
def relu_bias_case(seed, tok_p=(0.5, 0.5), lab_p=((0.6, 0.4), (0.3, 0.7)), N=3, eta=1.0, lam=1.0):
    """x_s = relu(e_s + b), b in R^m (init 0) trained alone by sign, step eta. K = 2, B = 3: no batch is balanced, so
    no whole-group tie; Theorem 2 (class permutation) does not apply. Coordinate j has active set S_j (independent
    fair signs). Atom coordinates: S_j = {t}, t a balanced pair. Parity argument (T_lead even, W odd in R):
    B_true - B_lead = E[W^T H0 W] = (c/4)^2/4 sum_t tok_t Pr(t pair), c = eta lam E|Z1 - Z2|; cross term 0;
    a1 = (c/16) mu sum_t tok_t Pr(t pair) (Var Delta_t = 2 lam^2 E relu^2 = lam^2)."""
    print("\n== hidden ReLU bias vector, K=2, B=3 (per-coordinate atoms, no whole-group tie)")
    rng = np.random.default_rng(seed)
    tok_p, lab_p = np.asarray(tok_p), np.asarray(lab_p)
    c = eta * lam * SQPI
    pr_pair = [3 * tok_p[1 - t] * 2 * tok_p[t] ** 2 * lab_p[t, 0] * lab_p[t, 1] for t in range(2)]
    A = B_lead = 0.0
    for cells in itertools.product(range(4), repeat=N):
        toks, labs = [cc // 2 for cc in cells], [cc % 2 for cc in cells]
        pr = math.prod(tok_p[t] * lab_p[t, y] for t, y in zip(toks, labs))
        gam = [sum((y == 1) - (y == 0) for t, y in zip(toks, labs) if t == s) / 2 for s in range(2)]
        for t, y in itertools.product(range(2), range(2)):
            ph = tok_p[t] * lab_p[t, y]
            tl = -c * sum(0.25 * np.sign(sum(gam[s] for s in S)) for S in ((0,), (1,), (0, 1)) if t in S)
            A -= pr * ph * (tl / 2) * (1 if y == 1 else -1)
            B_lead += pr * ph * tl ** 2 / 4
    wt = sum(tok_p[t] * pr_pair[t] for t in range(2))
    dB, a1 = (c / 4) ** 2 / 4 * wt, c / 16 * MU * lam * wt
    print(f"  limit: A = {A:.4f}, B_lead = {B_lead:.4f}, dB = {dB:.4f}, B_true = {B_lead + dB:.4f}, a1 = {a1:.4f}")
    pts = []
    for m in WIDTHS:
        res = {k: [] for k in ("a_t", "b_t", "b_l", "da")}
        for start in range(0, TRIALS, 500):
            nb = min(500, TRIALS - start)
            ar = np.arange(nb)
            toks = (rng.random((nb, N + 1)) > tok_p[0]).astype(int)
            labs = (rng.random((nb, N + 1)) > lab_p[toks, 0]).astype(int)
            e = rng.standard_normal((nb, 2, m))
            x, d1 = np.maximum(e, 0), (e > 0).astype(float)
            Z0 = rng.standard_normal((nb, 2, m))
            ns = np.stack([(toks[:, :N] == s).sum(1) for s in range(2)], 1)
            nsk = np.zeros((nb, 2, 2))
            for i in range(N):
                nsk[ar, toks[:, i], labs[:, i]] += 1
            th_, yh = toks[:, N], labs[:, N]
            da = 0.0
            for sgn in (1, -1):  # antithetic Z -> -Z: cancels the odd (r0-paired) part of W exactly
                Z = sgn * Z0
                p = softmax(lam * np.einsum("nkm,nsm->nsk", Z, x) / m)
                ph, r = p[ar, th_], p[ar, th_] - np.eye(2)[yh]
                out = {}
                for mode, coef in (("true", ns[..., None] * p - nsk), ("lead", ns[..., None] / 2 - nsk)):
                    gj = np.einsum("nsk,nkm,nsm->nm", coef, Z, d1)
                    fd = -eta * lam * np.einsum("nkm,nm->nk", Z, d1[ar, th_] * np.sign(gj)) / m  # relu'' = 0
                    out[mode] = (-(r * fd).sum(1), curv(ph, fd), fd)
                if sgn == 1:
                    res["a_t"].append(out["true"][0])
                    res["b_t"].append(out["true"][1])
                    res["b_l"].append(out["lead"][1])
                da = da - math.sqrt(m) / 2 * ((ph - lab_p[th_]) * (out["true"][2] - out["lead"][2])).sum(1)
            res["da"].append(da)
        v = {k: np.concatenate(x) for k, x in res.items()}
        print(f" m={m}")
        check("E a true", *mean_se(v["a_t"]), A, m)
        check("E b lead", *mean_se(v["b_l"]), B_lead, m)
        check("E[b true - b lead] -> E[W^T H0 W] (cross term 0)", *mean_se(v["b_t"] - v["b_l"]), dB, m, alt=0.0)
        pts.append((m, *mean_se(v["da"])))
        print(f"  sqrt(m) E[a true - a lead] = {pts[-1][1]:.4f} ± {pts[-1][2]:.4f}")
    extrapolate("sqrt(m) E[a true - a lead] -> a1 (extrapolated)", pts, a1, alt=0.0)


# ---------------------------------------------------------------- shared scalar gates: which step is mu-P
def gate_steps(seed, p_g=2, eta=1.0):
    """Prop 8.1 at its step eta sqrt(m) vs the maximal-update step eta (Delta h_j = Theta(1)), balanced K=2, B=2.
    Predictions: E[tangent^2] = eta^2 (2p + p(p-1) 4/pi) / s with s = 1 (eta sqrt(m)) or s = m (eta); the per-unit
    preactivation update has RMS eta sqrt(p) sqrt(m) or eta sqrt(p)."""
    print(f"\n== shared scalar gates (p = {p_g}): step eta sqrt(m) (answer) vs eta (maximal update)")
    rng = np.random.default_rng(seed)
    base = eta ** 2 * (2 * p_g + p_g * (p_g - 1) * 4 / math.pi)
    for m in WIDTHS:
        res = {"big": ([], []), "mup": ([], [])}
        for start in range(0, TRIALS, 1000):
            n = min(1000, TRIALS - start)
            h0 = rng.standard_normal((n, m))
            a = rng.standard_normal((n, p_g, m))
            dR = (rng.standard_normal((n, m)) - rng.standard_normal((n, m))) / m
            d = (dR * (h0 + np.einsum("np,npm->nm", rng.standard_normal((n, p_g)), a))).sum(1)
            dd = np.einsum("nm,npm->np", dR, a)
            s = np.sign((1 / (1 + np.exp(-d)) - 0.5)[:, None] * dd)
            for key, lr in (("big", eta * math.sqrt(m)), ("mup", eta)):
                res[key][0].append((lr * (s * dd).sum(1)) ** 2)
                res[key][1].append(np.sqrt(((lr * np.einsum("np,npm->nm", s, a)) ** 2).mean(1)))
        print(f" m={m}")
        big, mup = (np.concatenate(res[k][0]) for k in ("big", "mup"))
        check("E tangent^2, step eta sqrt(m)", *mean_se(big), base, m)
        check("m E tangent^2, step eta", *mean_se(m * mup), base, m)
        for key, pred in (("big", eta * math.sqrt(p_g * m)), ("mup", eta * math.sqrt(p_g))):
            check(f"RMS per-unit dh ({key})", *mean_se(np.concatenate(res[key][1])), pred, m)


# ---------------------------------------------------------------- answer Counterexample 1 (pooled-scalar rotation)
def ce1(seed, eta=1.0, lam=1.0):
    """x_j = U_j cos(th) + V_j sin(th), th = m^{-1/2} sum M; conditionally (x, d) iid N(0, I2). K = 2, two identical
    inputs, balanced. Answer: E b_true = 0 at every m (alt E[W^T H0 W] = eta^2 lam^2 / 2); Var(W | F) =
    eta^2 lam^2 (1 - 2/pi) > 0. At the maximal-update step (Delta th = Theta(1), eta/m^{3/2} per entry) the tangent
    is O(m^{-1/2}): m E tangent^2 -> eta^2 lam^2 (contrast units: tangent = lam B / sqrt(m))."""
    print("\n== P87 Counterexample 1: matrix group pooled to a scalar with 1/sqrt(m)")
    rng = np.random.default_rng(seed)
    for m in WIDTHS:
        res = {k: [] for k in ("b", "W2", "A", "W", "mup")}
        for start in range(0, TRIALS, 1000):
            n = min(1000, TRIALS - start)
            x, dvec = rng.standard_normal((n, m)), rng.standard_normal((n, m))
            Z = rng.standard_normal((n, 2, m))
            R = lam * Z / m
            f = np.einsum("nkm,nm->nk", R, x)
            fd1 = np.einsum("nkm,nm->nk", R, dvec)
            p = softmax(f)
            u = np.full(2, 0.5)
            gth = ((p - u) * fd1).sum(1)  # dL/dth for the balanced pair (label residuals cancel)
            thd = -eta * math.sqrt(m) * np.sign(gth)
            fd, fdd = fd1 * thd[:, None], -f * thd[:, None] ** 2
            r = p - 0.5  # held label uniform, integrated out (r -> E_y r)
            res["b"].append(curv(p, fd) + (r * fdd).sum(1))
            res["W2"].append(curv(np.full_like(p, 0.5), fd))
            res["A"].append(math.sqrt(m) * (f[:, 0] - f[:, 1]) / math.sqrt(2))
            res["W"].append((fd[:, 0] - fd[:, 1]) / math.sqrt(2))
            res["mup"].append(m * curv(np.full_like(p, 0.5), fd1 * (-eta * np.sign(gth))[:, None]))
        v = {k: np.concatenate(x) for k, x in res.items()}
        print(f" m={m}")
        check("E b_true (exact 0 at every m)", *mean_se(v["b"]), 0.0, m, alt=eta ** 2 * lam ** 2 / 2)
        check("E[T^T H0 T] -> eta^2 lam^2/2", *mean_se(v["W2"]), eta ** 2 * lam ** 2 / 2, m)
        # Var(W | F) by binning F on 200 quantile bins
        bins = np.quantile(v["A"], np.linspace(0, 1, 201))
        idx = np.clip(np.searchsorted(bins, v["A"]) - 1, 0, 199)
        cm = np.bincount(idx, v["W"], 200) / np.bincount(idx, minlength=200)
        resid = (v["W"] - cm[idx]) ** 2
        check("Var(W | F) -> eta^2 lam^2 (1 - 2/pi)", *mean_se(resid), eta ** 2 * lam ** 2 * (1 - 2 / math.pi), m,
              alt=0.0)
        check("m E[T^T H0 T] at Delta th = eta (maximal update)", *mean_se(v["mup"]), eta ** 2 * lam ** 2 / 2, m)


# ---------------------------------------------------------------- answer Counterexample 2 (even atom tangent)
def ce2(seed, lam=1.0):
    """K = 3, x1 = v cos th + w sin th, x2 = -v sin th + w cos th, six balanced rows. Answer: the quadratic term of
    g_th vanishes, the cubic D(PF1, PF2) sets the sign, so W is even: sign g(-R) = -sign g(R) w.p. -> 1
    (the conjectured odd W needs sign g(-R) = +sign g(R)); and sign g = sign D w.p. -> 1."""
    print("\n== P87 Counterexample 2: even atom tangent (K=3)")
    rng = np.random.default_rng(seed)
    P = np.eye(3) - 1 / 3

    def gth(R, x1, x2):
        f1, f2 = np.einsum("nkm,nm->nk", R, x1), np.einsum("nkm,nm->nk", R, x2)
        return 0.5 * (((softmax(f1) - 1 / 3) * f2).sum(1) - ((softmax(f2) - 1 / 3) * f1).sum(1)), f1, f2

    for m in WIDTHS:
        flip, agree = [], []
        for start in range(0, TRIALS, 1000):
            n = min(1000, TRIALS - start)
            x1, x2 = rng.standard_normal((n, m)), rng.standard_normal((n, m))
            R = lam * rng.standard_normal((n, 3, m)) / m
            g, f1, f2 = gth(R, x1, x2)
            gm, _, _ = gth(-R, x1, x2)
            U1, U2 = math.sqrt(m) * f1 @ P, math.sqrt(m) * f2 @ P
            D = (U1 ** 2 * U2).sum(1) - (U2 ** 2 * U1).sum(1)
            flip.append((np.sign(gm) == -np.sign(g)).astype(float))
            agree.append((np.sign(g) == np.sign(D)).astype(float))
        print(f" m={m}")
        fl, ag = np.concatenate(flip), np.concatenate(agree)
        check("Pr[sign g(-R) = -sign g(R)] (even W) -> 1", *mean_se(fl), 1.0, m, alt=0.0)
        check("Pr[sign g = sign D] -> 1", *mean_se(ag), 1.0, m)


# ---------------------------------------------------------------- answer Counterexample 3 (nonatom a1 term)
def ce3(seed, pi_atom=0.5):
    """x(t) = t alpha v, alpha = H ~ N(0,1) a pooled matrix scalar (step 1/m per entry -> alpha moves sqrt(m)),
    rows (1, y=1), (1+S, y=2), S ~ pi delta_0 + (1-pi) U(0,1), held (1, y=1). Answer (6.10): sqrt(m) E[a_true -
    a_lead] -> mu (1 - pi/2) = 0.598 at pi = 1/2; the atom-only formula gives pi mu / 2 = 0.199 (alt)."""
    print(f"\n== P87 Counterexample 3: nonatom contribution to a1 (pi = {pi_atom}), continuous data law")
    rng = np.random.default_rng(seed)
    pts = []
    for m in WIDTHS:
        vals = []
        for start in range(0, 4 * TRIALS, 2000):
            n = min(2000, 4 * TRIALS - start)
            v = rng.standard_normal((n, m))
            Z = rng.standard_normal((n, 2, m))
            H = rng.standard_normal(n)
            S = np.where(rng.random(n) < pi_atom, 0.0, rng.random(n))
            pair = 0.0
            for sgn in (1, -1):  # antithetic Z -> -Z (law-preserving)
                U = sgn * np.einsum("nkm,nm->nk", Z, v) / math.sqrt(m)  # sqrt(m) R v with R = Z/m
                dxv = U / math.sqrt(m)  # R v = R dx/dalpha at t = 1
                f1 = H[:, None] * dxv  # logits of t = 1: alpha R v
                f2 = (1 + S)[:, None] * f1
                r1, r2 = softmax(f1) - np.array([1, 0]), softmax(f2) - np.array([0, 1])
                g = ((r1 * dxv).sum(1) + (1 + S) * (r2 * dxv).sum(1)) / 2
                G = ((np.array([-0.5, 0.5]) * dxv).sum(1) + (1 + S) * (np.array([0.5, -0.5]) * dxv).sum(1)) / 2
                da = sum(s * -(r1 * dxv).sum(1) * -math.sqrt(m) * np.sign(gg) for s, gg in ((1, g), (-1, G)))
                pair = pair + math.sqrt(m) * da / 2  # held = row 1; step 1/m per entry: alpha moves sqrt(m)
            vals.append(pair)
        mc, se = mean_se(np.concatenate(vals))
        pts.append((m, mc, se))
        print(f" m={m}: sqrt(m) E[a true - a lead] = {mc:.4f} ± {se:.4f}")
        flag("(6.10) explicit bound", abs(mc - MU * (1 - pi_atom / 2)) <= 181 / math.sqrt(m) + 4 * se,
             f"|err| {abs(mc - MU * (1 - pi_atom / 2)):.4f} <= 181/sqrt(m) = {181 / math.sqrt(m):.2f}")
    extrapolate("sqrt(m) E[a true - a lead] (extrapolated)", pts, MU * (1 - pi_atom / 2), alt=pi_atom * MU / 2)


# ---------------------------------------------------------------- lemma spot-checks
def lemmas(seed):
    """(8.6): E||S_m(n) - mu abar n||^2 <= (3K+3)/m with a data-dependent n = P xi/||P xi||; Theorem 6 angular
    constant: Pr(|qhat^T v| <= delta) <= 2 sqrt(d) delta for qhat uniform on S^{d-1}."""
    print("\n== P87 lemma spot-checks")
    rng = np.random.default_rng(seed)
    K = 3
    for m in (16, 64, 256):
        errs = []
        for _ in range(200):
            x = np.tanh(rng.standard_normal(m) + 0.5)
            a = 1 - x ** 2
            Z = rng.standard_normal((m, K))
            xi = (x / np.linalg.norm(x)) @ Z
            nvec = xi - xi.mean()
            nvec /= np.linalg.norm(nvec)
            S = (a[:, None] * Z * np.sign(Z @ nvec)[:, None]).mean(0)
            errs.append(((S - MU * a.mean() * nvec) ** 2).sum())
        mc, se = mean_se(np.array(errs))
        flag(f"(8.6) m={m}", mc <= (3 * K + 3) / m, f"E||S - mu abar n||^2 = {mc:.4f} ± {se:.4f} <= {(3 * K + 3) / m:.4f}")
    for dd in (2, 3, 5):
        G = rng.standard_normal((400000, dd))
        qh = G / np.linalg.norm(G, axis=1, keepdims=True)
        worst = max((np.abs(qh[:, 0]) <= dl).mean() / (2 * math.sqrt(dd) * dl) for dl in (0.01, 0.05, 0.2, 0.5))
        flag(f"angular constant d={dd}", worst <= 1, f"max Pr / (2 sqrt(d) delta) = {worst:.3f} <= 1")


CASES = {
    "target": lambda: hidden_case(6),
    "target_a1": lambda: target_a1(11),
    "bias": lambda: bias_case(12),
    "relu_bias": lambda: relu_bias_case(18),
    "gates": lambda: gate_steps(13),
    "ce1": lambda: ce1(14),
    "ce2": lambda: ce2(15),
    "ce3": lambda: ce3(16),
    "lemmas": lambda: lemmas(17),
}

if __name__ == "__main__":
    for name, case in CASES.items():
        if ONLY is None or ONLY == name:
            case()
    print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)
