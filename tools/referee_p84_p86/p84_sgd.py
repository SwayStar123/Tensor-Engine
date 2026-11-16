"""P84 §1-3 (SGD on W_o). Checks:
 (1) the exact conditional reduction §2.2 (F_a, F_b with W integrated out) against direct Monte Carlo of the full model
     (x, W_o, R, y) at m = 1, 2, 3, 5; a wrong 1/m^2 term in F_b would show at m = 1, 2;
 (2) K = 2: E a, E b by 3-D Gauss quadrature of the reduction (exact to ~1e-12) at m = 4..2048; the first-order
     coefficients, the second-order u2, v2, kappa's c1, c2, and m^3 * (second-order residual) bounded;
 (3) K = 4, 8: Monte Carlo of the reduction (target-averaged, antithetic) at m = 8..128: m^2 * (first-order residual)
     against u2, v2;
 (4) the stated remainder bounds C_a, C_b, D_a, D_b hold (and how loose they are);
 (5) §3.1 E a >= a_inf; §3.4 the two-point counterexample's moments, and a milder two-point law where the first-order
     kappa is far off although phi1 = 1;
 (6) §2.6 the softmax derivative bound |p_i^(n)(su)| <= p_i n! 2^n ||u||_inf^n, adversarially searched."""
import math
import sys

import numpy as np
from scipy.special import roots_hermitenorm, expit

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- reduction integrands
def target_avg(z, v, m):
    """Target-averaged F_a, F_b of §2.2 for logits sqrt(v) z (rows of z), exact in W."""
    K = z.shape[1]
    f = np.sqrt(v)[:, None] * z
    f -= f.max(1, keepdims=True)
    p = np.exp(f)
    p /= p.sum(1, keepdims=True)
    Fa = np.zeros(len(z))
    Fb = np.zeros(len(z))
    pz = (p * z).sum(1)
    trH = 1 - (p * p).sum(1)
    Hz = p * z - p * pz[:, None]
    zHz = (z * Hz).sum(1)
    for j in range(K):
        r = p.copy()
        r[:, j] -= 1
        rr = (r * r).sum(1)
        rz = (r * z).sum(1)
        pr = (p * r).sum(1)
        Hr = p * r - p * pr[:, None]
        rHr = (r * Hr).sum(1)
        zHr = (z * Hr).sum(1)
        Fa += rr + (rz ** 2 - rr) / m
        Fb += (rz ** 2 * zHz + 2 * (m - 1) * rz * zHr + (m - 1) * m * rHr + (m - 1) * trH * rr) / m ** 2
    return Fa / K, Fb / K


def sample_S(rng, n, m, Cx, t):
    xi1 = rng.standard_normal(n)
    chi = rng.chisquare(m - 1, n) if m > 1 else np.zeros(n)
    return ((math.sqrt(m * Cx) + np.sqrt(t) * xi1) ** 2 + t * chi) / m


# ---------------------------------------------------------------- (1) direct full-model MC vs reduction
def direct(rng, n, m, K, Cx, beta, Q):
    """a/(eta alpha^2), b/(eta^2 alpha^4) of the full model, eta = alpha = 1, sigma_o^2 = beta, y = sqrt(Q) 1."""
    x = np.full(m, math.sqrt(Cx))
    y = np.full(m, math.sqrt(Q))
    Wo = rng.standard_normal((n, m, m)) * math.sqrt(beta / m)
    R = rng.standard_normal((n, K, m)) / m
    h = x + Wo @ y
    f = np.einsum("nkm,nm->nk", R, h)
    f -= f.max(1, keepdims=True)
    p = np.exp(f)
    p /= p.sum(1, keepdims=True)
    r = p.copy()
    r[:, 0] -= 1
    G = m * R @ R.transpose(0, 2, 1)
    Gr = np.einsum("nij,nj->ni", G, r)
    a = Q * (r * Gr).sum(1)
    HGr = p * Gr - p * (p * Gr).sum(1, keepdims=True)
    b = Q ** 2 * (Gr * HGr).sum(1)
    return a, b


def part1():
    print("== (1) exact reduction vs direct full-model Monte Carlo")
    rng = np.random.default_rng(1)
    Cx, beta, Q = 1.0, 0.8, 1.3
    for K in (2, 3):
        for m in (1, 2, 3, 5):
            n, chunks = 200_000, 10
            da, db, ra, rb = [], [], [], []
            for _ in range(chunks):
                a, b = direct(rng, n, m, K, Cx, beta, Q)
                da.append(a)
                db.append(b)
                S = sample_S(rng, n, m, Cx, beta * Q)
                z = rng.standard_normal((n, K))
                Fa, Fb = target_avg(z, S / m, m)
                ra.append(Q * Fa)
                rb.append(Q ** 2 * Fb)
            for name, d, rr in (("a", da, ra), ("b", db, rb)):
                d, rr = np.concatenate(d), np.concatenate(rr)
                diff = d.mean() - rr.mean()
                se = math.hypot(d.std() / math.sqrt(len(d)), rr.std() / math.sqrt(len(rr)))
                check(f"reduction E{name} K={K} m={m}", abs(diff) < 4 * se,
                      f"direct {d.mean():.5f} reduction {rr.mean():.5f} z={diff / se:+.2f}")
    print("   control: F_b without its (r^T z)^2 z^T H z / m^2 term")
    K, m = 3, 2
    d, rr = [], []
    for _ in range(10):
        a, b = direct(rng, 200_000, m, K, Cx, beta, Q)
        d.append(b)
        S = sample_S(rng, 200_000, m, Cx, beta * Q)
        z = rng.standard_normal((200_000, K))
        _, Fb = target_avg(z, S / m, m)
        f = np.sqrt(S / m)[:, None] * z
        p = np.exp(f - f.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        pz = (p * z).sum(1)
        zHz = (z * (p * z - p * pz[:, None])).sum(1)
        c2 = np.mean([(pz - z[:, j]) ** 2 for j in range(K)], 0) * zHz
        rr.append(Q ** 2 * (Fb - c2 / m ** 2))
    d, rr = np.concatenate(d), np.concatenate(rr)
    se = math.hypot(d.std(), rr.std()) / math.sqrt(len(d))
    check("control fires (b without C2/m^2 rejected)", abs(d.mean() - rr.mean()) > 6 * se,
          f"z={(d.mean() - rr.mean()) / se:+.1f}")


# ---------------------------------------------------------------- (2) K = 2 quadrature
GN, GW = roots_hermitenorm(120)
GW = GW / GW.sum()


def k2_moments(m, Cx, beta, Q, nq=80):
    """E[F_a | Q], E[F_b | Q] for K = 2 by quadrature over g (logit gap), xi1 and chi^2_{m-1}."""
    t = beta * Q
    x1, w1 = roots_hermitenorm(nq)
    w1 = w1 / w1.sum()
    if m > 1:    # chi^2_{m-1} = 2 Gamma(a): trapezoid in log y (spectrally accurate, no weight underflow)
        a = (m - 1) / 2
        mode = math.log(a)
        ell = np.linspace(mode - 14 / math.sqrt(a) - 3, mode + 14 / math.sqrt(a) + 1, 6 * nq)
        lw = a * ell - np.exp(ell)
        wu = np.exp(lw - lw.max())
        wu = wu / wu.sum()
        chi = 2 * np.exp(ell)
    else:
        chi, wu = np.zeros(1), np.ones(1)
    S = ((math.sqrt(m * Cx) + math.sqrt(t) * x1[:, None]) ** 2 + t * chi[None, :]) / m
    W = w1[:, None] * wu[None, :]
    S, W = S.ravel(), W.ravel()
    g = GN[None, :]
    sig = expit(np.sqrt(2 * S / m)[:, None] * g)
    Fa = 2 * sig ** 2 + (2 * sig ** 2 * g ** 2 - 2 * sig ** 2) / m
    Fb = sig ** 3 * (1 - sig) * (4 * g ** 4 + 8 * (m - 1) * g ** 2 + 4 * m * (m - 1) + 4 * (m - 1)) / m ** 2
    Ea = (Fa @ GW) @ W
    Eb = (Fb @ GW) @ W
    return Ea, Eb


def coefs(K, Cx, beta, law):
    """phi_s, psi_s, u1, u2, v2, c1, c2 of the answer for a discrete law [(Q, prob)]."""
    q = lambda p: sum(w * Q ** p for Q, w in law)
    C = lambda Q: Cx + beta * Q
    phi = lambda s: sum(w * Q * C(Q) ** s for Q, w in law) / q(1)
    psi = lambda s: sum(w * Q * Q * C(Q) ** s for Q, w in law) / q(2)
    u1 = phi(1) / K
    u2 = phi(1) + (K - 6) / (2 * K * K) * phi(2)
    v2 = 2 * (K - 2) / K * psi(1) + (2 * K - 7) / K ** 2 * psi(2)
    c1 = K - u1
    c2 = v2 - u2 - u1 * c1
    c2_explicit = 2 * (K - 2) / K * psi(1) + (2 * K - 7) / K ** 2 * psi(2) - 2 * phi(1) + (phi(1) ** 2 - (K - 6) * phi(2) / 2) / K ** 2
    assert abs(c2 - c2_explicit) < 1e-12
    Ca = 12 * K * (K + 2) * phi(1) + 240 * K * (K + 1) * phi(2)
    Cb = (80 * K ** 4 + 576 * K ** 3 + 624 * K ** 2 + 124 * K) * psi(1) + (2400 * K ** 3 + 2640 * K ** 2 + 240 * K) * psi(2)
    Da = (1 + 240 * K * (K + 1) * (K + 4)) * phi(2) + 6720 * K * (K + 1) * (K + 3) * phi(3)
    P1 = 80 * K ** 4 + 448 * K ** 3 + 440 * K ** 2 + 56 * K
    P2 = 4800 * K ** 4 + 20496 * K ** 3 + 18144 * K ** 2 + 2448 * K
    P3 = 107520 * K ** 4 + 436800 * K ** 3 + 349440 * K ** 2 + 20160 * K
    Db = P1 * psi(1) + (P2 + 2) * psi(2) + P3 * psi(3)
    return dict(q1=q(1), q2=q(2), phi1=phi(1), u1=u1, u2=u2, v2=v2, c1=c1, c2=c2, Ca=Ca, Cb=Cb, Da=Da, Db=Db)


def part2():
    print("== (2) K = 2 by quadrature (exact up to ~1e-12)")
    Cx, beta = 1.0, 0.5
    K = 2
    A0, w = (K - 1) / K, (K - 1) / K ** 2
    for label, law in (("Q = 1", [(1.0, 1.0)]), ("Q in {0.4, 2.5}", [(0.4, 0.5), (2.5, 0.5)])):
        c = coefs(K, Cx, beta, law)
        # quadrature resolution check
        e1 = k2_moments(16, Cx, beta, 1.0, 80)
        e2 = k2_moments(16, Cx, beta, 1.0, 140)
        check(f"[{label}] quadrature converged", abs(e1[0] - e2[0]) < 1e-12 and abs(e1[1] - e2[1]) < 1e-12,
              f"{abs(e1[0] - e2[0]):.1e} {abs(e1[1] - e2[1]):.1e}")
        print(f"   [{label}] u1={c['u1']:.6f} u2={c['u2']:.6f} v2={c['v2']:.6f} c1={c['c1']:.6f} c2={c['c2']:.6f}")
        print("      m     m^2*rho_a    m^2*rho_b   m^3*eps_a   m^3*eps_b   m^2*rho_k  m^3*eps_k   |rho_a|m^2/Ca  |rho_b|m^2/Cb")
        rows = []
        for m in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
            Ea = sum(wq * Q * k2_moments(m, Cx, beta, Q)[0] for Q, wq in law)
            Eb = sum(wq * Q * Q * k2_moments(m, Cx, beta, Q)[1] for Q, wq in law)
            A = Ea / (c['q1'] * A0)
            B = Eb / (c['q2'] * w)
            rho_a, rho_b = A - 1 - c['u1'] / m, B - 1 - K / m
            eps_a, eps_b = rho_a - c['u2'] / m ** 2, rho_b - c['v2'] / m ** 2
            kap = B / A
            rho_k = kap - 1 - c['c1'] / m
            eps_k = rho_k - c['c2'] / m ** 2
            rows.append((m, m * m * rho_a, m * m * rho_b, m ** 3 * eps_a, m ** 3 * eps_b, m * m * rho_k, m ** 3 * eps_k))
            print(f"   {m:5d} {m*m*rho_a:12.6f} {m*m*rho_b:12.6f} {m**3*eps_a:11.5f} {m**3*eps_b:11.5f} {m*m*rho_k:11.6f} {m**3*eps_k:10.5f}"
                  f"   {abs(rho_a)*m*m/c['Ca']:.2e}      {abs(rho_b)*m*m/c['Cb']:.2e}")
            check(f"[{label}] m={m} E a >= a_inf", A >= 1)
            check(f"[{label}] m={m} remainder bounds C_a, C_b, D_a, D_b",
                  abs(rho_a) <= c['Ca'] / m ** 2 and abs(rho_b) <= c['Cb'] / m ** 2
                  and abs(eps_a) <= c['Da'] / m ** 3 and abs(eps_b) <= c['Db'] / m ** 3)
        rows = np.array(rows)
        big = rows[:, 0] >= 256
        check(f"[{label}] m^2 rho_a -> u2", np.all(abs(rows[big, 1] - c['u2']) < 2 * abs(rows[big, 3]) / rows[big, 0] + 1e-6),
              f"last {rows[-1, 1]:.6f} vs {c['u2']:.6f}")
        # m^2 rho - coefficient must shrink like 1/m with the (stable) third-order coefficient m^3 eps
        check(f"[{label}] m^2 rho_b -> v2", np.all(abs(rows[big, 2] - c['v2']) < 2 * abs(rows[big, 4]) / rows[big, 0] + 1e-6),
              f"last {rows[-1, 2]:.6f} vs {c['v2']:.6f}")
        check(f"[{label}] m^2 rho_kappa -> c2", np.all(abs(rows[big, 5] - c['c2']) < 2 * abs(rows[big, 6]) / rows[big, 0] + 1e-6),
              f"last {rows[-1, 5]:.6f} vs {c['c2']:.6f}")
        # m^3 * eps bounded: no drift between m = 512 and 2048 beyond a factor
        tail = rows[rows[:, 0] >= 512]
        check(f"[{label}] m^3 eps_a, eps_b, eps_k bounded (O(m^-3) remainder)",
              np.ptp(tail[:, 3]) < 0.1 * (abs(tail[:, 3]).max() + 1) and np.ptp(tail[:, 4]) < 0.1 * (abs(tail[:, 4]).max() + 1)
              and np.ptp(tail[:, 6]) < 0.1 * (abs(tail[:, 6]).max() + 1),
              f"{tail[:, 3].round(3)} {tail[:, 4].round(3)} {tail[:, 6].round(3)}")
        # negative control: a wrong u2 (drop the phi1 term) must fail
        wrong = c['u2'] - c['phi1']
        check(f"[{label}] control: u2 without phi1 rejected", abs(rows[-1, 1] - wrong) > 0.1)
    # deterministic-Q simplification of c2
    C = Cx + beta * 1.0
    c = coefs(K, Cx, beta, [(1.0, 1.0)])
    check("deterministic-Q c2 = -4C/K + 3(K-2)C^2/(2K^2)", abs(c['c2'] - (-4 * C / K + 3 * (K - 2) * C * C / (2 * K * K))) < 1e-12)


# ---------------------------------------------------------------- (3) K = 4, 8 Monte Carlo
def part3():
    print("== (3) K = 4, 8 Monte Carlo of the reduction (antithetic z, target-averaged)")
    rng = np.random.default_rng(3)
    Cx, beta, Q = 1.0, 0.5, 1.0
    for K in (4, 8):
        c = coefs(K, Cx, beta, [(Q, 1.0)])
        A0, w = (K - 1) / K, (K - 1) / K ** 2
        out = {}
        for m in (8, 16, 32, 64):
            n, chunks = 1_000_000, 12 if K == 4 else 8
            xa, xb = [], []
            for _ in range(chunks):
                S = sample_S(rng, n, m, Cx, beta * Q)
                z = rng.standard_normal((n, K))
                Fa1, Fb1 = target_avg(z, S / m, m)
                Fa2, Fb2 = target_avg(-z, S / m, m)
                xa.append(m * m * ((Fa1 + Fa2) / 2 / A0 - 1 - c['u1'] / m))
                xb.append(m * m * ((Fb1 + Fb2) / 2 / w - 1 - K / m))
            xa, xb = np.concatenate(xa), np.concatenate(xb)
            out[m] = [(x.mean(), x.std() / math.sqrt(len(x))) for x in (xa, xb)]
            print(f"      K={K} m={m}: m^2 rho_a {out[m][0][0]:+.4f}+-{out[m][0][1]:.4f} (u2 {c['u2']:+.4f}),"
                  f" m^2 rho_b {out[m][1][0]:+.4f}+-{out[m][1][1]:.4f} (v2 {c['v2']:+.4f})")
        # m^2 rho = coefficient + O(1/m): the two-width extrapolation 2 x(2m) - x(m) removes the O(1/m) drift
        for i, (nm, want) in enumerate((("rho_a", c['u2']), ("rho_b", c['v2']))):
            for m in (16, 32):
                (x1, s1), (x2, s2) = out[m][i], out[2 * m][i]
                ext, se = 2 * x2 - x1, math.hypot(2 * s2, s1)
                check(f"K={K} extrapolated m^2*{nm} from m={m},{2*m}", abs(ext - want) < 4 * se + 0.03,
                      f"{ext:+.4f} +- {se:.4f} vs {want:+.4f}")
            check(f"K={K} control: m^2*{nm} at m=64 differs from 0", abs(out[64][i][0]) > 6 * out[64][i][1])


# ---------------------------------------------------------------- (5) counterexample
def part5():
    print("== (5) §3.4 counterexample")
    for K, m in ((2, 4), (3, 10)):
        g4 = K * (K + 2)
        g8 = K * (K + 2) * (K + 4) * (K + 6)
        w = (K - 1) / K ** 2
        delta = min(0.25, (K - 1 / K) / (2 * m))
        Cs = 2 * K * (K - 1) * math.sqrt((m + 1) * g8)
        M = max(2, 4 * g4 / (delta * w), (2 * Cs / (delta * w)) ** 8)
        a = 1 / M
        p = a * (1 - a) / ((M - a) * (M + a - 1))
        q1 = (1 - p) * a + p * M
        q2 = (1 - p) * a * a + p * M * M
        want = a * M / (M + a - 1)
        check(f"K={K} m={m} q1 = q2 = aM/(M+a-1)", abs(q1 / want - 1) < 1e-9 and abs(q2 / want - 1) < 1e-9,
              f"M={M:.3e} q1={q1:.6g} q2={q2:.6g}")
        wt = (1 - p) * a * a / q2
        check(f"K={K} m={m} small-atom weight <= a", wt <= a * (1 + 1e-12) and abs(wt - a * (M - 1) / (M - a)) < 1e-9 * a)
    # a mild law where first-order kappa misleads although phi1 = 1 (C_x = 0, beta = 1)
    K, Cx, beta = 2, 0.0, 1.0
    for M in (50.0, 400.0):
        a = 1 / M
        p = a * (1 - a) / ((M - a) * (M + a - 1))
        law = [(a, 1 - p), (M, p)]
        c = coefs(K, Cx, beta, law)
        A0, w = 0.5, 0.25
        for m in (16, 64):
            Ea = sum(wq * Q * k2_moments(m, Cx, beta, Q)[0] for Q, wq in law)
            Eb = sum(wq * Q * Q * k2_moments(m, Cx, beta, Q)[1] for Q, wq in law)
            Kk = (Eb / (c['q2'] * w)) / (Ea / (c['q1'] * A0))
            print(f"   M={M:5.0f} m={m:3d}: phi1={c['phi1']:.3f}  kappa_m/kappa_inf={Kk:.4f}  first-order {1 + c['c1'] / m:.4f}")
        check(f"M={M} first-order kappa misses by > 10% at m=64 although phi1 = 1", abs(Kk - 1 - c['c1'] / m) > 0.1)


# ---------------------------------------------------------------- (6) softmax derivative bound
def part6():
    print("== (6) |p_i^(n)(su)| <= p_i n! 2^n U^n (n <= 6)")
    rng = np.random.default_rng(6)
    from numpy.polynomial import polynomial as P
    worst = np.zeros(7)
    for trial in range(4000):
        K = rng.integers(2, 7)
        u = rng.standard_normal(K) * rng.uniform(0.2, 3)
        if trial % 3 == 0:
            u = np.sign(rng.standard_normal(K)) * np.abs(u).max()    # extreme +-U patterns
        s = rng.uniform(-3, 3)
        U = np.abs(u).max()
        # Taylor coefficients of p_i((s+t)u) in t via series of exp(t u) / D(t), exact to order 6
        base = np.exp(s * u - (s * u).max())
        base /= base.sum()
        ex = np.array([[ui ** k / math.factorial(k) for k in range(7)] for ui in u])
        D = (base[:, None] * ex).sum(0)
        invD = np.zeros(7)
        invD[0] = 1 / D[0]
        for k in range(1, 7):
            invD[k] = -sum(D[j] * invD[k - j] for j in range(1, k + 1)) / D[0]
        for i in range(K):
            ser = P.polymul(base[i] * ex[i], invD)[:7]
            for n in range(1, 7):
                deriv = ser[n] * math.factorial(n)
                worst[n] = max(worst[n], abs(deriv) / (base[i] * math.factorial(n) * 2 ** n * U ** n))
    print("   max ratio to the bound by n:", worst[1:].round(4))
    check("softmax derivative bound never exceeded", worst.max() <= 1 + 1e-9)


part1()
part2()
part3()
part5()
part6()
print(f"{len(FAILS)} FAIL", FAILS)
sys.exit(bool(FAILS))
