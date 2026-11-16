"""Referee checks for P80 (sign-descent r0 atoms): exact finite-width Monte Carlo at growing width m vs the limit.

Every check compares a finite-width simulation against a limit prediction computed independently (enumeration over
the declared data law plus column sampling of the feature law), and also against the competing prediction it must
exclude (required at the largest width only). Exit code 1 if any check fails. Tolerance, fixed a priori:
4 SE + |pred| / sqrt(m) (pure-sign near-tie bias).
Usage: python referee/p80/atoms_mc.py [--quick] [--only=<case name substring>]
"""
from __future__ import annotations

import itertools
import math
import sys

import numpy as np

MU = math.sqrt(2 / math.pi)
QUICK = "--quick" in sys.argv
WIDTHS = [64, 256, 1024] if QUICK else [64, 256, 1024, 4096]
TRIALS = 8000 if QUICK else 40000
ONLY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
FAILS: list[str] = []


def tanh_shift(z):
    return np.tanh(z + 0.5)


def relu(z):
    return np.maximum(z, 0.0)


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def curv(p, v):
    """v^T (diag p - p p^T) v, batched."""
    return (p * v * v).sum(-1) - (p * v).sum(-1) ** 2


def check(name, mc, se, pred, m, alt=None):
    tol = 4 * se + abs(pred) / math.sqrt(m)
    ok = abs(mc - pred) <= tol
    line = f"  {name}: MC {mc:.4f} ± {se:.4f}  pred {pred:.4f}  |err| {abs(mc - pred):.4f} tol {tol:.4f}"
    if alt is not None and m == WIDTHS[-1]:
        sep = abs(mc - alt) > tol
        line += f"  alt {alt:.4f} excluded={sep}"
        ok = ok and sep
    print(line + ("  PASS" if ok else "  FAIL"))
    if not ok:
        FAILS.append(name)


def mean_se(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


# ---------------------------------------------------------------- readout group: finite width
def sim_readout(m, trials, tok_p, lab_p, N, phi, lam=1.0, lam_r=1.0, eps=None, rng=None, chunk=400):
    """One sign (eps None) or damped-Adam (u = g/(|g|+eps)) readout step, held row = one fresh (token, label).

    Returns per-trial (a, b) for: 'zero' (R = 0), 'gauss' (R ~ N(0, lam_r^2/m^2)), 'lead' (Gaussian R, gradient with
    the r0 residual 1/K - e_y: the engine's leading-order gradient, sign(0) = 0)."""
    V, K = lab_p.shape
    out = {k: ([], []) for k in ("zero", "gauss", "lead")}
    for start in range(0, trials, chunk):
        n = min(chunk, trials - start)
        toks = rng.choice(V, size=(n, N + 1), p=tok_p)
        u = rng.random((n, N + 1))
        labs = (u[..., None] > np.cumsum(lab_p[toks], -1)).sum(-1)
        ns = np.stack([(toks[:, :N] == v).sum(1) for v in range(V)], 1)  # (n,V)
        nsk = np.zeros((n, V, K))
        for i in range(N):
            nsk[np.arange(n), toks[:, i], labs[:, i]] += 1
        X = phi(rng.standard_normal((n, V, m)))
        R = lam_r * rng.standard_normal((n, K, m)) / m
        f = np.einsum("nkm,nvm->nvk", R, X)
        p = softmax(f)
        held_t, held_y = toks[:, N], labs[:, N]
        Xh = X[np.arange(n), held_t]
        ph = p[np.arange(n), held_t]
        coefs = {"gauss": ns[..., None] * p - nsk, "lead": (ns[..., None] - K * nsk) / K}
        coefs["zero"] = coefs["lead"]
        for mode, coef in coefs.items():
            g = np.einsum("nvk,nvm->nkm", coef, X) / N
            step = np.sign(g) if eps is None else g / (np.abs(g) + eps)
            fdot = -(lam / m) * np.einsum("nkm,nm->nk", step, Xh)
            pm = np.full_like(ph, 1 / K) if mode == "zero" else ph
            r = pm - np.eye(K)[held_y]
            out[mode][0].append(-(r * fdot).sum(-1))
            out[mode][1].append(curv(pm, fdot))
    return {k: (np.concatenate(a), np.concatenate(b)) for k, (a, b) in out.items()}


# ---------------------------------------------------------------- readout group: limit prediction (answer §6-7)
def batches(tok_p, lab_p, N):
    V, K = lab_p.shape
    for cells in itertools.product(range(V * K), repeat=N):
        toks, labs = [c // K for c in cells], [c % K for c in cells]
        pr = math.prod(tok_p[t] * lab_p[t, y] for t, y in zip(toks, labs))
        if pr > 0:
            yield toks, labs, pr


def predict_readout(tok_p, lab_p, N, phi, lam=1.0, lam_r=1.0, ncol=400000, nF=2000, rng=None):
    """A0, B0 (sign(0)=0 on leading atoms) and the Theorem 6.1 increment E[W^T H0 W], by (7.2) (arcsine) and by
    sampling F directly in (6.4). Atoms are detected per column: G_k(V) == 0 exactly with V != 0. Also a1: the
    first-order finite-width gain term, E[a_G - a_lead] = a1 / sqrt(m) + o(m^-1/2), a1 = E[-(H0 F_held)^T W] (the
    held residual's own fluctuation is odd in R, like W), with F_held sampled jointly with F."""
    V, K = lab_p.shape
    H0 = (np.eye(K) - 1 / K) / K
    P = np.eye(K) - 1 / K
    Z = phi(rng.standard_normal((ncol, V)))
    Z2 = phi(rng.standard_normal((ncol, V)))
    kern = Z.T @ Z / ncol  # token kernel E[phi(z_s) phi(z_t)]
    Zs = Z[: ncol // 100]  # columns for the direct-F estimate
    A0 = B0 = dB_arc = dB_dir = a1 = 0.0
    held = [(t, y, tok_p[t] * lab_p[t, y]) for t in range(V) for y in range(K) if tok_p[t] * lab_p[t, y] > 0]
    for toks, labs, pr in batches(tok_p, lab_p, N):
        # exact class coefficients c[k, s] = sum_{i: t_i = s} (1/K - [y_i = k]) (multiples of 1/K)
        c = np.zeros((K, V))
        for t, y in zip(toks, labs):
            c[:, t] += 1 / K
            c[y, t] -= 1
        c = np.round(c * K) / K
        G = Z @ c.T  # (ncol, K) leading gradient up to 1/N
        Vrows = Z[:, toks]  # (ncol, N) training feature column
        atom = (G == 0) & (np.abs(Vrows).sum(1, keepdims=True) > 0)
        C = kern[np.ix_(toks, toks)]
        for t, y, ph in held:
            H = Z[:, t]
            T0 = -lam * (H[:, None] * np.sign(G)).mean(0)
            A0 -= pr * ph * ((1 / K - np.eye(K)[y]) @ T0)
            B0 += pr * ph * T0 @ H0 @ T0
        if not atom.any():
            continue
        # arcsine formula (7.2), over independent column pairs (Z, Z2)
        G2 = Z2 @ c.T
        V2 = Z2[:, toks]
        atom2 = (G2 == 0) & (np.abs(V2).sum(1, keepdims=True) > 0)
        q1 = np.einsum("ni,ij,nj->n", Vrows, C, Vrows)
        q2 = np.einsum("ni,ij,nj->n", V2, C, V2)
        q12 = np.einsum("ni,ij,nj->n", Vrows, C, V2)
        ok = (q1 > 0) & (q2 > 0)
        cosv = np.where(ok, q12 / np.sqrt(np.where(ok, q1 * q2, 1)), 0)
        atom_s = atom[: len(Zs)]
        for t, y, ph in held:
            # direct: (F, F_held) with Cov(F_ik, F_jl) = lam_r^2 C_ij delta_kl over the training rows plus the held row
            w, U = np.linalg.eigh(kern[np.ix_(toks + [t], toks + [t])])
            L = U * np.sqrt(np.clip(w, 0, None))
            Faug = lam_r * np.einsum("ij,fjk->fik", L, rng.standard_normal((nF, N + 1, K)))
            F, Fh = Faug[:, :N] @ H0, Faug[:, N] @ H0
            lin = np.einsum("ci,fik->fck", Zs[:, toks], F)  # (nF, cols, K)
            H, H2 = Z[:, t], Z2[:, t]
            s = 0.0
            for k in range(K):
                for l in range(K):
                    rho = np.clip(P[k, l] / (1 - 1 / K) * cosv, -1, 1)
                    s += H0[k, l] * (H * H2 * atom[:, k] * atom2[:, l] * np.arcsin(rho)).mean()
            dB_arc += pr * ph * 2 * lam ** 2 / math.pi * s
            Wd = -lam * (Zs[:, t][None, :, None] * atom_s[None] * np.sign(lin)).mean(1)  # (nF, K)
            dB_dir += pr * ph * np.einsum("fk,kl,fl->f", Wd, H0, Wd).mean()
            a1 -= pr * ph * (Fh * Wd).sum(1).mean()
    return A0, B0, dB_arc, dB_dir, a1


def readout_case(title, tok_p, lab_p, N, phi, seed, expect_atoms):
    print(f"\n== {title}")
    rng = np.random.default_rng(seed)
    A0, B0, dB_arc, dB_dir, a1 = predict_readout(np.asarray(tok_p), np.asarray(lab_p), N, phi, rng=rng)
    print(f"  limit: A0 = A_G = {A0:.4f}, B0 = {B0:.4f}, dB (7.2 arcsine) = {dB_arc:.4f}, dB (6.4 direct F) = {dB_dir:.4f}"
          f", first-order gain term a1 = {a1:.4f}")
    if expect_atoms:
        if abs(dB_arc - dB_dir) > 0.002 + 0.1 * dB_arc or dB_arc <= 0:
            print("  FAIL arcsine vs direct")
            FAILS.append(title + " arcsine/direct")
    elif dB_arc != 0:
        FAILS.append(title + " spurious atoms")
    BG = B0 + dB_arc
    for m in WIDTHS:
        res = sim_readout(m, TRIALS, np.asarray(tok_p), np.asarray(lab_p), N, phi, rng=rng)
        print(f" m={m}")
        check("E a zero", *mean_se(res["zero"][0]), A0, m)
        check("E a gauss", *mean_se(res["gauss"][0]), A0, m)
        check("E b zero", *mean_se(res["zero"][1]), B0, m, alt=BG if expect_atoms else None)
        check("E b gauss", *mean_se(res["gauss"][1]), BG, m, alt=B0 if expect_atoms else None)
        check("E[a gauss - a lead] vs a1/sqrt(m)", *mean_se(res["gauss"][0] - res["lead"][0]), a1 / math.sqrt(m), m)
        check("E[b gauss - b lead]", *mean_se(res["gauss"][1] - res["lead"][1]), dB_arc, m)


# ---------------------------------------------------------------- hidden group (referee derivation, see report)
def hidden_case(seed, q=(0.5, 0.3, 0.2), N=3, eta=1.0, lam_r=1.0):
    """One token, K = 3, B = 3. x = phi(W e), W_eff ~ N(0, 1/m), trained alone by sign with step eta/m; e frozen.
    Lead = the r0 backward (residual 1/K - e_y). Prediction: kappa = eta mu^2 lam_r E phi'(h); B_lead = kappa^2/K
    Pr(no atom), B_true = kappa^2/K, A_true = A_lead."""
    print("\n== hidden matrix group, K=3, B=3, one token (tanh(.+0.5))")
    rng = np.random.default_rng(seed)
    K = len(q)
    x, wq = np.polynomial.hermite_e.hermegauss(80)
    dphi = lambda h: 1 - np.tanh(h + 0.5) ** 2
    Ephi1 = (wq * dphi(x)).sum() / math.sqrt(2 * math.pi)
    kap = eta * MU ** 2 * lam_r * Ephi1
    p_atom = math.factorial(K) * math.prod(q) if N == K else 0.0
    A = 0.0
    for labs in itertools.product(range(K), repeat=N):
        pr = math.prod(q[y] for y in labs)
        c = np.full(K, N / K) - np.bincount(labs, minlength=K)
        if np.allclose(c, 0):
            continue
        A += pr * kap * (np.full(K, 1 / K) - np.asarray(q)) @ (c / np.linalg.norm(c))
    B_lead, B_true = kap ** 2 / K * (1 - p_atom), kap ** 2 / K
    # first-order gain term: -(H0 f_held)^T W with sqrt(m) f_held -> lam_r sqrt(E x^2) zeta (held = train token)
    Ex2 = (wq * np.tanh(x + 0.5) ** 2).sum() / math.sqrt(2 * math.pi)
    chi_mean = math.sqrt(2) * math.gamma(K / 2) / math.gamma((K - 1) / 2)  # E ||P zeta||
    a1 = p_atom * kap * lam_r * math.sqrt(Ex2) * chi_mean / K
    print(f"  limit: A = {A:.4f}, B_lead = {B_lead:.4f}, B_true = {B_true:.4f}, Pr(atom) = {p_atom:.3f}, a1 = {a1:.4f}")
    for m in WIDTHS:
        res = {"true": ([], []), "lead": ([], [])}
        for start in range(0, TRIALS, 500):
            n = min(500, TRIALS - start)
            labs = (rng.random((n, N + 1))[..., None] > np.cumsum(q)).sum(-1)
            nk = np.stack([(labs[:, :N] == k).sum(1) for k in range(K)], 1)
            e = rng.standard_normal((n, m))
            h = np.sqrt((e ** 2).mean(1, keepdims=True)) * rng.standard_normal((n, m))
            xh = np.tanh(h + 0.5)
            d1, d2 = 1 - xh ** 2, -2 * xh * (1 - xh ** 2)
            R = lam_r * rng.standard_normal((n, K, m)) / m
            p = softmax(np.einsum("nkm,nm->nk", R, xh))
            r = p - np.eye(K)[labs[:, N]]
            abs_e = np.abs(e).sum(1, keepdims=True)
            for mode, coef in (("true", N * p - nk), ("lead", N / K - nk)):
                beta = np.einsum("nkm,nk->nm", R, coef)  # sign(g_ab) = sign(e_b) sign(beta_a), phi' > 0
                dh = -(eta / m) * np.sign(beta) * abs_e
                fdot = np.einsum("nkm,nm->nk", R, d1 * dh)
                fdd = np.einsum("nkm,nm->nk", R, d2 * dh ** 2)
                res[mode][0].append(-(r * fdot).sum(-1))
                res[mode][1].append(curv(p, fdot) + (r * fdd).sum(-1))
        a_t, b_t = (np.concatenate(v) for v in res["true"])
        a_l, b_l = (np.concatenate(v) for v in res["lead"])
        print(f" m={m}")
        check("E a true", *mean_se(a_t), A, m)
        check("E[a true - a lead] vs a1/sqrt(m)", *mean_se(a_t - a_l), a1 / math.sqrt(m), m)
        check("E b lead", *mean_se(b_l), B_lead, m, alt=B_true)
        check("E b true", *mean_se(b_t), B_true, m, alt=B_lead)


# ---------------------------------------------------------------- shared scalar gates (answer Prop 8.1)
def gate_case(seed, p_g=2, eta=1.0):
    """Balanced K=2, B=2 batch, one input, h_j = h0_j + theta.a_j, gates trained by sign with step eta sqrt(m).
    Answer (8.1): held margin tangent -> -eta sign(A) sum_l |B_l|, so E[ddot^2] = eta^2 (2p + p(p-1) 4/pi)."""
    print(f"\n== shared scalar gates (Prop 8.1), p = {p_g}")
    rng = np.random.default_rng(seed)
    pred = eta ** 2 * (2 * p_g + p_g * (p_g - 1) * 4 / math.pi)
    rank1 = eta ** 2 * 2 * p_g  # what a rank(C)(K-1) = 1 Gaussian with the same per-gate law would give if signs agreed
    for m in WIDTHS:
        vals = []
        for start in range(0, TRIALS, 1000):
            n = min(1000, TRIALS - start)
            h0 = rng.standard_normal((n, m))
            a = rng.standard_normal((n, p_g, m))
            th = rng.standard_normal((n, p_g))
            h = h0 + np.einsum("np,npm->nm", th, a)
            dR = (rng.standard_normal((n, m)) - rng.standard_normal((n, m))) / m
            d = (dR * h).sum(1)
            dd = np.einsum("nm,npm->np", dR, a)  # d margin / d theta_l
            g = (1 / (1 + np.exp(-d)) - 0.5)[:, None] * dd
            vals.append(-eta * math.sqrt(m) * (np.sign(g) * dd).sum(1))
        ddot = np.concatenate(vals)
        print(f" m={m}")
        check("E[margin tangent^2]", *mean_se(ddot ** 2), pred, m, alt=rank1)


# ---------------------------------------------------------------- damped Adam, known example (answer §10)
def F_damp(t):
    x = np.linspace(0, 12, 200001)
    y = MU * x ** 2 / (x + t) * np.exp(-x ** 2 / 2)
    return float(((y[1:] + y[:-1]) / 2).sum() * (x[1] - x[0]))


def adam_case(seed, q=0.7, e=0.5, lam=1.0, lam_r=1.0):
    print(f"\n== damped Adam, eps = {e} fixed (s_m = 1), K=2, B=2, q={q}")
    rng = np.random.default_rng(seed)
    tok_p, lab_p = np.array([1.0]), np.array([[q, 1 - q]])
    Fe, Pq, dq = F_damp(2 * e), q ** 2 + (1 - q) ** 2, 2 * q - 1
    A, B = lam * Fe * dq ** 2, Pq * lam ** 2 * Fe ** 2
    print(f"  limit (10.2-10.3): A = {A:.4f}, B = {B:.4f}")
    xg = np.linspace(-12, 12, 400001)
    wg = np.exp(-xg ** 2 / 2) / math.sqrt(2 * math.pi) * (xg[1] - xg[0])
    v = xg ** 2 / (np.abs(xg) + 2 * e)
    var_v = (wg * v ** 2).sum() - ((wg * v).sum()) ** 2
    for m in WIDTHS:
        res = sim_readout(m, TRIALS, tok_p, lab_p, 2, lambda z: z, lam, lam_r, eps=e, rng=rng)
        print(f" m={m}")
        check("E a zero (exact at every m)", *mean_se(res["zero"][0]), A, m)
        check("E b zero vs (10.12)", *mean_se(res["zero"][1]), Pq * lam ** 2 * (Fe ** 2 + var_v / m), m)
        da, db = res["gauss"][0] - res["zero"][0], res["gauss"][1] - res["zero"][1]
        ba = lam * lam_r ** 2 / (4 * m) * (3 / e + 4 * MU / e ** 2)
        bb = lam ** 2 * lam_r ** 2 / (4 * m) * (6 + 45 / (2 * e ** 2))
        for name, x, bound in (("E[a G - a 0]", da, ba), ("E[b G - b 0]", db, bb)):
            mc, se = mean_se(x)
            ok = abs(mc) <= bound + 4 * se
            print(f"  {name}: {mc:+.5f} ± {se:.5f}, m*diff {m * mc:+.3f}, bound (10.10/11) {bound:.5f}"
                  + ("  PASS" if ok else "  FAIL"))
            if not ok:
                FAILS.append(name)


def partial_damp_case(seed, q=0.7, kap=0.1, lam=1.0, lam_r=1.0):
    """eps = kap / sqrt(m): Theorem 11.1's middle case on the balanced batch: direction G/(|G| + kap)."""
    print(f"\n== damped Adam, eps = {kap}/sqrt(m) (Theorem 11.1, 0 < kappa < inf)")
    rng = np.random.default_rng(seed)
    Pq = q ** 2 + (1 - q) ** 2
    zg, wz = np.polynomial.hermite_e.hermegauss(120)
    wz = wz / math.sqrt(2 * math.pi)
    gam = np.abs(lam_r * math.sqrt(2) * zg / 4)  # sqrt(m) (p1 - 1/2) -> lam_r sqrt(2) zeta / 4
    Fb = np.array([F_damp(kap / g) for g in gam])
    B = lam ** 2 * MU ** 2 * Pq + (1 - Pq) * lam ** 2 * (wz * Fb ** 2).sum()
    print(f"  limit: B = {B:.4f} (sign limit {lam ** 2 * MU ** 2:.4f}, eps*>0 limit {Pq * lam ** 2 * MU ** 2:.4f})")
    for m in WIDTHS:
        res = sim_readout(m, TRIALS, np.array([1.0]), np.array([[q, 1 - q]]), 2, lambda z: z, lam, lam_r,
                          eps=kap / math.sqrt(m), rng=rng)
        print(f" m={m}")
        check("E b gauss", *mean_se(res["gauss"][1]), B, m, alt=Pq * lam ** 2 * MU ** 2)


CASES = {
    "known": lambda: readout_case("known example: K=2, B=2, q=0.7, one token, Gaussian features", [1.0], [[0.7, 0.3]], 2,
                                  lambda z: z, 1, True),
    "control": lambda: readout_case("control, no atoms: K=2, B=3, q=0.7", [1.0], [[0.7, 0.3]], 3, lambda z: z, 2, False),
    "k3b3": lambda: readout_case("K=3, B=3, two tokens, token-dependent labels, tanh(.+0.5)", [0.6, 0.4],
                                 [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], 3, tanh_shift, 3, True),
    "rank2": lambda: readout_case("K=2, B=4, two tokens, rank-2 atoms (A,A,B,B), tanh(.+0.5)", [0.5, 0.5],
                                  [[0.6, 0.4], [0.3, 0.7]], 4, tanh_shift, 4, True),
    "relu": lambda: readout_case("K=2, B=3, ReLU: per-column atoms with no balanced batch", [0.5, 0.5],
                                 [[0.6, 0.4], [0.3, 0.7]], 3, relu, 5, True),
    "hidden": lambda: hidden_case(6),
    "gate": lambda: gate_case(7),
    "adam": lambda: adam_case(8),
    "partial": lambda: partial_damp_case(9),
}

if __name__ == "__main__":
    for name, case in CASES.items():
        if ONLY is None or ONLY == name:
            case()
    print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)
