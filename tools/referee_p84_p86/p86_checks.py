"""P86 checks on the tanh -> RMSNorm particle program.
 (A) the complete tangent (6) against finite differences of the explicit program (1);
 (B) the trace identities (17) against explicit matrices; the rho-integrated means (10)-(11) against Monte Carlo over rho;
 (C) full program (rho sampled) at K = 2, 8, 64, 512: E a-hat, E b-hat against A + A1/V + A2/V^2 (exactly affine in K);
 (D) rho-integrated program (20)-(21) with control variates at V = 4..128: V^2 (E - order-1) -> second coefficient,
     V^3 * residual bounded, for K = 2, 8, 64, 512 (alpha_j K-free, beta_j affine in K);
 (E) the unbiased estimators (54) at V = 2, 3, 4; variances (56)-(59); the random-ratio bias (62); the raw U-statistic
     variance (68) at K = 8, 64, 512;
 (F) Richardson residuals (83)-(84) and the two-width criterion (85)-(86);
 (G) the counterexample coefficients (90) at small s;
 (H) sign: the Cantelli bound (95), Gaussian (96)-(98), Edgeworth (101)-(102) and (106)-(107), jackknife (76)."""
import math
import sys

import numpy as np
from scipy.stats import norm, gamma

from p86_model import Setup, features, coefficients, evaluate, program

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


XH = np.array([1.0, 0.5, -0.3, 0.8])
XT = np.array([0.6, 1.0, 0.2, -0.5])
EPS = 0.1
S = Setup(XH, XT, EPS)
S2 = Setup(XH, XT, EPS, nq=280)
check("quadrature converged (theta, Sigma, M3)", np.abs(S.theta - S2.theta).max() < 1e-12
      and np.abs(S.Sigma - S2.Sigma).max() < 1e-12 and np.abs(S.M3 - S2.M3).max() < 1e-10)
print(f"   lambda={S.lam:.4f} q_inf={S.qinf:.5f} t_inf={S.tinf:.5f} mu=E c={S.mu:.5f} Var c={S.nu:.5f} E c^2={S.u2:.5f}")


# ---------------------------------------------------------------- (A)
def fV(W, rho, x, eps):
    h = np.tanh(W @ x)
    q = (h * h).mean() + eps
    return (rho.T @ h) / len(h) / math.sqrt(q)


def partA():
    print("== (A) tangent (6) vs finite differences of program (1)")
    rng = np.random.default_rng(1)
    d0, V, K, eta = 3, 5, 3, 0.7
    xH, xT = rng.standard_normal(d0), rng.standard_normal(d0)
    r0 = np.full(K, 1 / K)
    r0[0] -= 1
    worst = 0
    for trial in range(5):
        W = rng.standard_normal((V, d0)) / math.sqrt(d0)
        rho = rng.standard_normal((V, K))
        hstep = 1e-6
        grad = np.zeros_like(W)
        for i in range(V):
            for k in range(d0):
                E = np.zeros_like(W)
                E[i, k] = hstep
                grad[i, k] = (r0 @ fV(W + E, rho, xT, EPS) - r0 @ fV(W - E, rho, xT, EPS)) / (2 * hstep)
        dW = -eta * V * grad
        cs = 1e-5
        fdot_fd = (fV(W + cs * dW, rho, xH, EPS) - fV(W - cs * dW, rho, xH, EPS)) / (2 * cs)
        u, v = np.tanh(W @ xH), np.tanh(W @ xT)
        q, t = EPS + (u * u).mean(), EPS + (v * v).mean()
        PH = np.eye(V) - np.outer(u, u) / (V * q)
        PT = np.eye(V) - np.outer(v, v) / (V * t)
        D = np.diag((1 - u * u) * (1 - v * v))
        lam = eta * xT @ xH
        fdot = -lam / (V * math.sqrt(q * t)) * rho.T @ PH @ D @ PT @ rho @ r0
        worst = max(worst, np.abs(fdot - fdot_fd).max() / np.abs(fdot).max())
        # program() implementation agrees with the matrix form
        S_loc = type("S", (), {"eps": EPS, "lam": lam})
        a, b = program(S_loc, u[None], v[None], rho[None], K)
        H0 = np.eye(K) / K - np.ones((K, K)) / K ** 2
        assert abs(a[0] + r0 @ fdot) < 1e-12 and abs(b[0] - fdot @ H0 @ fdot) < 1e-12
    check("tangent (6) = d/dc f_V(x_H; W + c dW)", worst < 1e-6, f"max rel err {worst:.1e}")


# ---------------------------------------------------------------- (B)
def partB():
    print("== (B) traces (17) and rho-integrated means (10)-(11)")
    rng = np.random.default_rng(2)
    worst = 0
    for trial in range(50):
        V = rng.integers(2, 9)
        u, v = S.particles(rng, (V,))
        q, t = EPS + (u * u).mean(), EPS + (v * v).mean()
        PH = np.eye(V) - np.outer(u, u) / (V * q)
        PT = np.eye(V) - np.outer(v, v) / (V * t)
        D = np.diag((1 - u * u) * (1 - v * v))
        Q = PH @ D @ PT
        zb = features(u, v).mean(0)
        ell = evaluate("F1", 0, zb, 2, EPS) * math.sqrt(q * t)
        # chi, omega from G2 at two K values: G2 qt = ell^2 + chi + (K-1) omega
        g2a = evaluate("G2", 0, zb, 2, EPS) * q * t
        g2b = evaluate("G2", 0, zb, 3, EPS) * q * t
        om = g2b - g2a
        chi = g2a - ell ** 2 - om
        m, m2 = zb[2], zb[3]
        errs = [np.trace(Q) - (V * m + ell), np.trace(Q @ Q) - (V * m2 + chi), np.trace(Q @ Q.T) - (V * m2 + om)]
        worst = max(worst, max(abs(x) for x in errs))
    check("tr Q, tr Q^2, tr QQ^T of (17)", worst < 1e-12, f"max err {worst:.1e}")
    for K, V in ((3, 4), (5, 3)):
        u, v = S.particles(rng, (V,))
        n = 2_000_000
        rho = rng.standard_normal((n, V, K))
        a, b = program(S, np.broadcast_to(u, (n, V)), np.broadcast_to(v, (n, V)), rho, K)
        zb = features(u, v).mean(0)
        R = (K - 1) / K
        Ea = S.lam * R * (evaluate("F0", 0, zb, K, EPS) + evaluate("F1", 0, zb, K, EPS) / V)
        Eb = S.lam ** 2 * R / K * (evaluate("G0", 0, zb, K, EPS) + evaluate("G1", 0, zb, K, EPS) / V
                                   + evaluate("G2", 0, zb, K, EPS) / V ** 2)
        for nm, x, want in (("a", a, Ea), ("b", b, Eb)):
            se = x.std() / math.sqrt(n)
            check(f"(10)-(11) E_rho[{nm}-hat | w] K={K} V={V}", abs(x.mean() - want) < 4 * se,
                  f"{x.mean():.6f}+-{se:.6f} vs {float(want):.6f}")
        # control: dropping the tr(Q^2) term must be rejected
        g2 = evaluate("G2", 0, zb, K, EPS)
        q, t = EPS + (u * u).mean(), EPS + (v * v).mean()
        wrong = Eb - S.lam ** 2 * R / K * (V * zb[3] + 0) / (q * t) / V ** 2
        se = b.std() / math.sqrt(n)
        check(f"control K={K} V={V}: (11) without tr(Q^2) rejected", abs(b.mean() - wrong) > 6 * se,
              f"z={(b.mean() - wrong) / se:.1f}")


# ---------------------------------------------------------------- (C)
def partC(coef):
    print("== (C) full program with sampled readouts: E a-hat, E b-hat vs A + A1/V + A2/V^2")
    rng = np.random.default_rng(3)
    for K in (2, 8, 64, 512):
        c = coef[K]
        for V in (8, 32):
            per = max(200, 4_000_000 // (V * K))
            reps = max(20, 400_000 // per) if K < 512 else 100
            a_all, b_all = [], []
            for _ in range(reps):
                u, v = S.particles(rng, (per, V))
                rho = rng.standard_normal((per, V, K))
                a, b = program(S, u, v, rho, K)
                a_all.append(a)
                b_all.append(b)
            a, b = np.concatenate(a_all), np.concatenate(b_all)
            pa = c['A'][0] + c['A'][1] / V + c['A'][2] / V ** 2
            pb = c['B'][0] + c['B'][1] / V + c['B'][2] / V ** 2
            sa, sb = a.std() / math.sqrt(len(a)), b.std() / math.sqrt(len(b))
            # allowance for the O(V^-3) remainder: the size of the V^-2 term at this V times 1/V (generous)
            tol_a = 4 * sa + abs(c['A'][2]) / V ** 3 * 4
            tol_b = 4 * sb + abs(c['B'][2]) / V ** 3 * 4
            check(f"K={K:3d} V={V:2d} E a-hat", abs(a.mean() - pa) < tol_a,
                  f"{a.mean():.6f}+-{sa:.6f} vs {pa:.6f} (A={c['A'][0]:.6f})")
            check(f"K={K:3d} V={V:2d} E b-hat", abs(b.mean() - pb) < tol_b,
                  f"{b.mean():.6g}+-{sb:.2g} vs {pb:.6g} (B={c['B'][0]:.6g}, E b-hat / B = {b.mean() / c['B'][0]:.3f})")
            if K == 512 and V == 8:
                check("control: E b-hat / B far from 1 at K=512, V=8", b.mean() / c['B'][0] > 10)


# ---------------------------------------------------------------- (D)
def rho_integrated(rng, V, Ks, n, chunk=200_000):
    """Control-variate estimates of E[F0 + F1/V] and, per K, E[G0 + G1/V + G2/V^2] (eqs (20)-(21) / prefactors)."""
    th = S.theta
    gF = evaluate("F0", 1, th, 2, EPS) + evaluate("F1", 1, th, 2, EPS) / V
    gG = {K: evaluate("G0", 1, th, K, EPS) + evaluate("G1", 1, th, K, EPS) / V + evaluate("G2", 1, th, K, EPS) / V ** 2
          for K in Ks}
    xa, xb = [], {K: [] for K in Ks}
    for _ in range(max(1, n // chunk)):
        u, v = S.particles(rng, (chunk, V))
        zb = features(u, v).mean(1).T
        dz = zb - th[:, None]
        xa.append(evaluate("F0", 0, zb, 2, EPS) + evaluate("F1", 0, zb, 2, EPS) / V - gF @ dz)
        for K in Ks:
            xb[K].append(evaluate("G0", 0, zb, K, EPS) + evaluate("G1", 0, zb, K, EPS) / V
                         + evaluate("G2", 0, zb, K, EPS) / V ** 2 - gG[K] @ dz)
    xa = np.concatenate(xa)
    out = {"a": (xa.mean(), xa.std() / math.sqrt(len(xa)))}
    for K in Ks:
        x = np.concatenate(xb[K])
        out[K] = (x.mean(), x.std() / math.sqrt(len(x)))
    return out


def partD(coef):
    print("== (D) rho-integrated program (20)-(21), control variates: second coefficients and V^-3 remainders")
    rng = np.random.default_rng(4)
    Ks = (2, 8, 64, 512)
    table = {}
    for V in (4, 8, 16, 32, 64, 128):
        n = 4_000_000 if V <= 32 else 2_000_000
        table[V] = rho_integrated(rng, V, Ks, n, chunk=200_000 if V <= 32 else 50_000)
    al = coef[2]['alpha']
    print("      V   V^2(Ea - 1st)/lamR  alpha2    V^3 resid_a   | K: V^2(Eb - 1st)/pref  beta2   V^3 resid_b")
    res = {"a": [], **{K: [] for K in Ks}}
    for V, row in table.items():
        m, s = row["a"]
        x2 = V * V * (m - al[0] - al[1] / V)
        x3 = V ** 3 * (m - al[0] - al[1] / V - al[2] / V ** 2)
        res["a"].append((V, x2, V * V * s, x3, V ** 3 * s))
        line = f"   {V:4d}  {x2:+.5f}+-{V*V*s:.5f}  {al[2]:+.5f}  {x3:+.4f}+-{V**3*s:.4f}"
        for K in Ks:
            be = coef[K]['beta']
            mb, sb = row[K]
            y2 = V * V * (mb - be[0] - be[1] / V)
            y3 = V ** 3 * (mb - be[0] - be[1] / V - be[2] / V ** 2)
            res[K].append((V, y2, V * V * sb, y3, V ** 3 * sb))
            if K in (2, 512):
                line += f" | K={K}: {y2:+.4g}+-{V*V*sb:.2g} {be[2]:+.4g} {y3:+.4g}"
        print(line)
    for key in res:
        rows = np.array(res[key])
        want = al[2] if key == "a" else coef[key]['beta'][2]
        # V^2 (E - order 1) = c2 + c3/V + ...: two-width extrapolation in V removes c3/V
        V1, V2 = rows[-2], rows[-1]
        ext, se = 2 * V2[1] - V1[1], math.hypot(2 * V2[2], V1[2])
        scale = abs(want) + abs(rows[-1, 3]) / rows[-1, 0]
        check(f"[{key}] second coefficient (V=64,128 extrapolated)", abs(ext - want) < 4 * se + 0.02 * scale,
              f"{ext:+.5g}+-{se:.2g} vs {want:+.5g}")
        # V^3 remainder bounded: |V^3 resid| at V=32..128 within a factor 3 of each other or within noise
        r3 = rows[rows[:, 0] >= 32]
        spread = np.abs(r3[:, 3]).max()
        ok = spread < 3 * (np.abs(r3[:, 3]).min() + 4 * r3[:, 4].max()) + 1e-9
        check(f"[{key}] V^3 remainder bounded for V >= 32", ok, f"{r3[:, 3].round(4)} (se {r3[:, 4].round(4)})")
    # beta_j exactly affine in K, alpha_j K-free
    b = {K: np.array(coef[K]['beta']) for K in Ks}
    lin = (b[512] - b[2]) / 510
    check("beta_j affine in K (from K=2,512, predicts K=8,64)",
          np.allclose(b[8], b[2] + 6 * lin, rtol=1e-10, atol=1e-12) and np.allclose(b[64], b[2] + 62 * lin, rtol=1e-10))
    check("alpha_j independent of K", all(np.allclose(coef[K]['alpha'], coef[2]['alpha'], rtol=1e-12) for K in Ks))
    slope1 = lin[1]
    check("d beta1 / dK = E c^2 / (q t)", abs(slope1 - S.u2 / (S.qinf * S.tinf)) < 1e-10 * slope1,
          f"{slope1:.6f} vs {S.u2 / (S.qinf * S.tinf):.6f}")
    print(f"   relative first curvature correction beta1/(beta0) = {b[2][1]/b[2][0]:.3f} + K * {lin[1]/b[2][0]:.4f}"
          f"  (E c^2/mu^2 = {S.u2/S.mu**2:.4f}); second: beta2/beta0 = {b[2][2]/b[2][0]:.3f} + K * {lin[2]/b[2][0]:.4f}")
    return table


# ---------------------------------------------------------------- (E)
def partE(coef):
    print("== (E) unbiased estimators (54), variances (56)-(59), ratio bias (62), raw variance (68)")
    rng = np.random.default_rng(5)
    g = S.lam / math.sqrt(S.qinf * S.tinf)
    mu, nu = S.mu, S.nu
    for K in (8,):
        R = (K - 1) / K
        A, B, kap = coef[K]['A'][0], coef[K]['B'][0], coef[K]['kappa']
        check("(23) A, B from coefficients match closed form", abs(A - g * R * mu) < 1e-12 and abs(B - g * g * R * mu * mu / K) < 1e-12)
        check("(24) B = A^2/(K-1)", abs(B - A * A / (K - 1)) < 1e-14)
        for V in (2, 3, 4):
            n = 4_000_000
            u, v = S.particles(rng, (n, V))
            cc = (1 - u * u) * (1 - v * v)
            cbar = cc.mean(1)
            U = (cc.sum(1) ** 2 - (cc * cc).sum(1)) / (V * (V - 1))
            As, Bs, ks = g * R * cbar, g * g * R / K * U, g / K * cbar
            for nm, x, want, var in (("A*", As, A, g * g * R * R * nu / V),
                                     ("B*", Bs, B, g ** 4 * R * R / K ** 2 * (4 * mu * mu * nu / V + 2 * nu * nu / (V * (V - 1)))),
                                     ("kappa*", ks, kap, g * g * nu / (K * K * V))):
                se = x.std() / math.sqrt(n)
                check(f"V={V} E {nm} unbiased", abs(x.mean() - want) < 4 * se, f"{x.mean():.6g}+-{se:.2g} vs {want:.6g}")
                vr = x.var()
                # var of the sample variance ~ sqrt(2/n) relative for near-Gaussian; use the 4th moment
                sev = math.sqrt(((x - x.mean()) ** 4).mean() / n)
                check(f"V={V} Var {nm} formula", abs(vr - var) < 4 * sev, f"{vr:.5g} vs {var:.5g}")
            cov = np.cov(As, Bs)[0, 1]
            want = 2 * g ** 3 * R * R * mu * nu / (K * V)
            check(f"V={V} Cov(A*,B*) (59)", abs(cov / want - 1) < 0.01, f"{cov:.5g} vs {want:.5g}")
            ratio = Bs / As
            s2 = (cc * cc).mean(1) - cbar ** 2
            pred = -g / (K * (V - 1)) * (s2 / cbar)
            se = (ratio - kap - pred).std() / math.sqrt(n)
            check(f"V={V} (62) pointwise identity B*/A* = (g/K)(cbar - s^2/((V-1)cbar))",
                  np.abs(ratio - g / K * (cbar - s2 / ((V - 1) * cbar))).max() < 1e-12)
            check(f"V={V} B*/A* biased (control)", abs(ratio.mean() - kap) > 6 * ratio.std() / math.sqrt(n))
        # control: plugging the empirical normalisers in B* biases it
        V, n = 4, 4_000_000
        u, v = S.particles(rng, (n, V))
        cc = (1 - u * u) * (1 - v * v)
        U = (cc.sum(1) ** 2 - (cc * cc).sum(1)) / (V * (V - 1))
        qh, th = EPS + (u * u).mean(1), EPS + (v * v).mean(1)
        Bemp = S.lam ** 2 / (qh * th) * R / K * U
        se = Bemp.std() / math.sqrt(n)
        check("control: B* with empirical normalisers is biased at V=4", abs(Bemp.mean() - B) > 6 * se,
              f"rel bias {Bemp.mean() / B - 1:+.4f} (z={(Bemp.mean() - B) / se:.1f})")
    # raw U-statistics of readout particles (direct term, exact normalisers): (67)-(68)
    u2 = S.u2
    for K in (8, 64, 512):
        V = 16
        n = max(2000, 2_000_000 // K)
        R = (K - 1) / K
        H0 = np.eye(K) / K - np.ones((K, K)) / K ** 2
        r0 = np.full(K, 1 / K)
        r0[0] -= 1
        Ar, Br = [], []
        for _ in range(max(1, n // 2000)):
            u, v = S.particles(rng, (2000, V))
            cc = (1 - u * u) * (1 - v * v)
            rho = rng.standard_normal((2000, V, K))
            X = cc[..., None] * rho * (rho @ r0)[..., None]       # (n, V, K)
            Ar.append(g * (X.mean(1) @ r0))
            Y = X / K - X.sum(2, keepdims=True) / K ** 2           # H0 X
            tot = X.sum(1)
            full = (tot * (Y.sum(1))).sum(1) - (X * Y).sum((1, 2))
            Br.append(g * g * full / (V * (V - 1)))
        Ar, Br = np.concatenate(Ar), np.concatenate(Br)
        A, B = coef[K]['A'][0], coef[K]['B'][0]
        vA = g * g * R * R / V * (3 * u2 - mu * mu)
        vB = g ** 4 * R * R / K ** 2 * (4 * mu * mu * (3 * u2 - mu * mu) / V
                                       + 2 * ((3 * u2 - mu * mu) ** 2 + (K - 2) * u2 * u2) / (V * (V - 1)))
        for nm, x, want, var in (("A_raw", Ar, A, vA), ("B_raw", Br, B, vB)):
            se = x.std() / math.sqrt(len(x))
            check(f"K={K} V={V} E {nm} unbiased", abs(x.mean() - want) < 4 * se, f"{x.mean():.5g}+-{se:.2g} vs {want:.5g}")
            sev = math.sqrt(((x - x.mean()) ** 4).mean() / len(x))
            check(f"K={K} V={V} Var {nm} (67)-(68)", abs(x.var() - var) < 4 * sev + 1e-3 * var,
                  f"{x.var():.5g} vs {var:.5g}; relative sd {math.sqrt(var) / want:.3f}")


# ---------------------------------------------------------------- (F)
def partF(coef, table):
    print("== (F) Richardson (83)-(84) and the two-width criterion (85)-(86)")
    for K in (2, 64, 512):
        c = coef[K]
        R = (K - 1) / K
        kv = {}
        for V, row in table.items():
            Ea = S.lam * R * row["a"][0]
            Eb = S.lam ** 2 * R / K * row[K][0]
            # se of kappa_V by the delta method, independent a/b errors bound
            se = abs(Eb / Ea) * math.hypot(row["a"][1] / row["a"][0], row[K][1] / row[K][0])
            kv[V] = (Eb / Ea, se)
        kap, k1, k2 = c['kappa'], c['k1'], c['k2']
        print(f"   K={K}: kappa={kap:.6g}  kappa1/kappa={k1/kap:+.4f}  kappa2/kappa={k2/kap:+.4f}")
        x2, x3 = {}, {}
        for V in (8, 16, 32):
            two = 2 * kv[2 * V][0] - kv[V][0]
            se2 = math.hypot(2 * kv[2 * V][1], kv[V][1])
            three = (kv[V][0] - 6 * kv[2 * V][0] + 8 * kv[4 * V][0]) / 3
            se3 = math.sqrt(kv[V][1] ** 2 + 36 * kv[2 * V][1] ** 2 + 64 * kv[4 * V][1] ** 2) / 3
            x2[V] = (V * V * (two - kap), V * V * se2)
            x3[V] = (V ** 3 * (three - kap), V ** 3 * se3)
            ratio = abs(kv[V][0] - kv[2 * V][0]) / abs(kv[2 * V][0] - kap)
            print(f"     V={V:3d}: V^2(2k_2V - k_V - kappa)/kappa = {x2[V][0]/kap:+.4f}+-{x2[V][1]/kap:.4f}"
                  f" (-kappa2/(2 kappa) = {-k2/(2*kap):+.4f})   V^3(three-width - kappa)/kappa = {x3[V][0]/kap:+.3f}+-{x3[V][1]/kap:.3f}"
                  f"   |k_V-k_2V|/|k_2V-kappa| = {ratio:.3f}")
            d0 = k1 / (2 * V) + 3 * k2 / (4 * V * V)
            e0 = k1 / (2 * V) + k2 / (4 * V * V)
            check(f"K={K} V={V} (85): sign of |d0|-|e0| predicts whether |k_V-k_2V| >= |k_2V-kappa|",
                  (abs(d0) >= abs(e0)) == (ratio >= 1), f"|d0|-|e0| = {abs(d0)-abs(e0):+.2e}, ratio {ratio:.3f}")
        ext = 2 * x2[32][0] - x2[16][0]
        se = math.hypot(2 * x2[32][1], x2[16][1])
        check(f"K={K} (83): V^2 x two-width residual -> -kappa2/2 (V=16,32 extrapolated)",
              abs(ext + k2 / 2) < 4 * se + 0.05 * abs(k2), f"{ext/kap:+.4f}+-{se/kap:.4f} vs {-k2/(2*kap):+.4f}")
        check(f"K={K} (84): V^3 x three-width residual bounded (V=8,16,32)",
              abs(x3[32][0]) < 3 * abs(x3[8][0]) + 4 * x3[32][1], f"{[round(x3[V][0]/kap, 3) for V in (8, 16, 32)]}")
        check(f"K={K} control: V^2 x two-width residual nonzero", abs(x2[32][0]) > 4 * x2[32][1])


# ---------------------------------------------------------------- (G)
def partG():
    print("== (G) counterexample (89)-(90): K=2, d0=1, eps=1, x_T = x_H = sqrt(s)")
    vals = []
    for s in (1e-2, 3e-3, 1e-3, 3e-4):
        Ss = Setup([math.sqrt(s)], [math.sqrt(s)], 1.0, nq=120)
        c = coefficients(Ss, 2)
        k1p, k2p = 2 / Ss.lam * c['k1'], 2 / Ss.lam * c['k2']
        vals.append((s, k1p, k2p))
        print(f"   s={s:.0e}: kappa1' = {k1p:.6f} (2-20s..), kappa2' = {k2p:+.4e}, kappa2'/s = {k2p/s:+.4f}")
    s, k1p, k2p = vals[-1]
    check("kappa1' > 0 and -> 2", k1p > 0 and abs(k1p - 2) < 20 * s)
    check("kappa2'/s -> -4 (claimed |kappa2' + 4s| <= 704000 s^2)", abs(k2p / s + 4) < 0.05 and abs(k2p + 4 * s) <= 704000 * s * s,
          f"{k2p/s:+.4f}")
    # (88) failure threshold V > 5 C_kappa / (2 |kappa2|) with the answer's C_kappa: report the scale of V needed
    return vals


# ---------------------------------------------------------------- (H)
def partH():
    print("== (H) sign steps")
    rng = np.random.default_rng(8)
    # (95) with a skewed law: Y = mu + (Exp(1) - 1): exact E sign via the Gamma law of the sum
    worst = 0
    for V in (1, 2, 5, 20, 100):
        for mu in (-0.5, -0.1, 0.02, 0.1, 0.3, 1.0):
            # mean > 0 iff sum Exp > V (1 - mu)
            thr = V * (1 - mu)
            p_pos = gamma.sf(thr, V) if thr > 0 else 1.0
            Es = 2 * p_pos - 1
            bound = 2 / (1 + V * mu * mu)
            worst = max(worst, abs(Es - np.sign(mu)) / bound)
    check("(95) Cantelli bound, skewed exponential law (exact)", worst <= 1 + 1e-12, f"max ratio {worst:.3f}")
    # (97)-(98) Gaussian outer expansion
    worst = 0
    for t in (0.5, 1, 2, 4, 8):
        # 1 - (2 Phi(t) - 1) = 2 sf(t), evaluated without cancellation
        err = 2 * norm.sf(t) - math.sqrt(2 / math.pi) * math.exp(-t * t / 2) / t
        bound = math.sqrt(2 / math.pi) * math.exp(-t * t / 2) / t ** 3
        worst = max(worst, abs(err) / bound)
    check("(97)-(98) Gaussian remainder within bound", worst <= 1, f"max ratio {worst:.3f}")
    # (101)/(106): X = (Z^2 - 1 + Y)/sqrt 3; sum over V: chi2_V - V + N(0, V)
    gam = 8 / (3 * math.sqrt(3))
    m4 = 25 / 3
    al = 1 / 3
    print("      V      t   MC E sign            Edgeworth (101)   2Phi(t)-1    |err|/bound(102)")
    for V in (16, 64, 256, 1024):
        for t in (0.0, 0.7, 2.0):
            n = 20_000_000
            chi = rng.chisquare(V, n)
            yn = rng.standard_normal(n) * math.sqrt(V)
            xbar = (chi - V + yn) / (math.sqrt(3) * V)
            mu = t / math.sqrt(V)        # sigma = 1
            sgn = np.sign(mu + xbar)
            m, se = sgn.mean(), sgn.std() / math.sqrt(n)
            ed = 2 * norm.cdf(t) - 1 - gam / (3 * math.sqrt(V)) * (1 - t * t) * norm.pdf(t)
            bnd = 2 / math.pi * ((m4 + 3) / (3 * al ** 2 * V) + abs(gam) * math.sqrt(math.pi) / (al ** 2.5 * V ** 1.5)
                                 + 8 * gam ** 2 / (9 * al ** 3 * V ** 2) + gam ** 2 / (9 * V))
            print(f"   {V:5d} {t:5.1f}   {m:+.5f}+-{se:.5f}   {ed:+.5f}          {2*norm.cdf(t)-1:+.5f}   {abs(m-ed)/bnd:.4f}")
            check(f"V={V} t={t} Edgeworth error within (102)", abs(m - ed) <= bnd + 4 * se)
            if t == 0.0 and V >= 64:
                c12 = -8 / (9 * math.sqrt(6 * math.pi))
                check(f"V={V} sqrt(V) E sign -> -8/(9 sqrt(6 pi)) = {c12:.4f}", abs(math.sqrt(V) * m - c12) < 4 * math.sqrt(V) * se + 1.5 / math.sqrt(V),
                      f"{math.sqrt(V) * m:+.4f} +- {math.sqrt(V) * se:.4f}")
                check(f"V={V} control: E sign != 0 at t = 0", abs(m) > 4 * se)
    # (76) delete-one jackknife on T = Zbar^4
    for V in (5, 10):
        n = 400_000
        Z = rng.standard_normal((n, V))
        tot = Z.sum(1)
        T = (tot / V) ** 4
        loo = ((tot[:, None] - Z) / (V - 1)) ** 4
        jk = V * T - (V - 1) * loo.mean(1)
        se = jk.std() / math.sqrt(n)
        check(f"V={V} jackknife E = -3/(V(V-1))", abs(jk.mean() + 3 / (V * (V - 1))) < 4 * se,
              f"{jk.mean():+.5f}+-{se:.5f} vs {-3 / (V * (V - 1)):+.5f}")


partA()
partB()
coef = {K: coefficients(S, K) for K in (2, 8, 64, 512, 50304)}
for K in (2, 8, 64, 512, 50304):
    c = coef[K]
    print(f"   K={K:5d}: A={c['A'][0]:.6f} A1/A={c['A'][1]/c['A'][0]:+.4f} A2/A={c['A'][2]/c['A'][0]:+.4f} | "
          f"B1/B={c['B'][1]/c['B'][0]:+.4f} B2/B={c['B'][2]/c['B'][0]:+.4f} | kappa1/kappa={c['k1']/c['kappa']:+.4f} "
          f"kappa2/kappa={c['k2']/c['kappa']:+.4f}")
partC(coef)
table = partD(coef)
partE(coef)
partF(coef, table)
partG()
partH()
print(f"{len(FAILS)} FAIL", FAILS)
sys.exit(bool(FAILS))
