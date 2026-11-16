"""Referee checks for P90 (finite-width rates of the readout sign-atom correction).

Cases (readout-only first sign step, step factor lam/m, R = (lam_R/m) Z, lam = lam_R = 1):
  known    one token, K = 2, B = 2, q = 0.7 (the prompt's table), m = 64..16384: (8.1)-(8.4); full readout-matrix
           simulation (pathwise vs the exact reduction (8.5)) and the reduced exact sampler.
  k4       §6 counterexample (K = N = 4, V = (1,3,0,0), H = 1): (6.1)-(6.2) and exclusion of the prompt's a1 = alpha.
  partial  engine-shaped partial tie: one token, K = 4, training labels (1,1,2,3), held label law q; first-order gain
           coefficient vs alpha (the P80 engine rule's optional a1) and the referee's boundary formula.
  sec7     §7 law with eps = 0 (no oscillation), finite m: a1 = alpha + 2 c0 E X, b1 = -2 c0 E X, and the O(1/m) claim
           (2.7) |E a_m - A(m^-1/2)|; then the oscillating law at population level (7.7)-(7.8).
  sbfail   (SB) violated (P(0 < S <= s) = c0 sqrt(s)): E a_m - A0 ~ m^-1/4, so the m^-1/2 rate needs (SB).
Exit code 1 if any check fails. Usage: python referee/p90/rates_mc.py [--quick] [--only=<case>]
"""
from __future__ import annotations

import math
import sys

import numpy as np

QUICK = "--quick" in sys.argv
ONLY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
FAILS: list[str] = []
S_ABS = math.sqrt(2 / math.pi)


def check(name, ok, line):
    print(f"  {name}: {line}  {'PASS' if ok else 'FAIL'}")
    if not ok:
        FAILS.append(name)


def ms(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def chunks(N, per):
    step = max(1, int(per))
    return [min(step, N - i) for i in range(0, N, step)]


# ---------------------------------------------------------------- known example
def known(rng):
    q, tau = 0.7, 2 * 0.7 * 0.3
    a1 = tau * math.sqrt(2) / math.pi
    print(f"known: a1 = {a1:.6f}; E b_m = 2/pi + (1 - 3/pi)/m + R")
    # full simulation, antithetic Z -> -Z, held-label expectation taken exactly
    for m in ([64, 256] if QUICK else [64, 256, 1024, 4096]):
        n = 4000 if QUICK else 40000
        diffs, leads, red = [], [], []
        for k in chunks(n, 2e7 / m):
            H = rng.standard_normal((k, m))
            Z = rng.standard_normal((k, 2, m))
            labs = (rng.random((k, 2)) > q).astype(int)  # 0 = class 1
            n1 = (labs == 0).sum(1)
            nk = np.stack([n1, 2 - n1], 1)
            for sgn in (1, -1):
                f = sgn * np.einsum("nkm,nm->nk", Z, H) / m
                p = softmax(f)
                coef = 2 * p - nk  # g_kj = coef_k H_j
                fd = -(1 / m) * np.sign(coef)[:, :, None] * np.sign(H)[:, None, :] * H[:, None, :]
                fd = fd.sum(2)
                fl = -(1 / m) * np.sign(1 - nk)[:, :, None] * np.abs(H)[:, None, :]
                fl = fl.sum(2)
                r = p - np.array([q, 1 - q])
                aG, aL = -(r * fd).sum(1), -(r * fl).sum(1)
                diffs.append((aG - aL) / 2)
                leads.append(aL / 2)
            Sm, Qm = np.abs(H).mean(1), (H**2).mean(1)
            D = np.einsum("nkm,nm->n", Z[:, :1] - Z[:, 1:], H) / m
            red.append((n1 == 1) * Sm * np.abs(np.tanh(D / 2)))
        pair = np.concatenate([diffs[i] + diffs[i + 1] for i in range(0, len(diffs), 2)])  # antithetic halves
        lp = np.concatenate([leads[i] + leads[i + 1] for i in range(0, len(leads), 2)])
        red = np.concatenate(red)
        e, se = ms(pair)
        el, sel = ms(lp)
        A0 = S_ABS * (2 * q - 1) ** 2
        check(f"known full m={m}", abs(e - a1 / math.sqrt(m)) <= 4 * se + 0.3 / m and abs(el - A0) <= 4 * sel
              and abs(e - red.mean()) <= 4 * se + 1e-12,
              f"E[aG-aL] {e:.5f}±{se:.5f} (reduction (8.5) {red.mean():.5f}) vs a1/sqrt(m) {a1 / math.sqrt(m):.5f}; "
              f"E aL {el:.5f}±{sel:.5f} vs A0 {A0:.5f}")
    # reduced exact sampler with exact conditional integration over Z
    zg = np.linspace(0, 12, 6001)
    w = np.exp(-zg**2 / 2) * math.sqrt(2 / math.pi)
    w[0] /= 2
    w[-1] /= 2
    w *= zg[1] - zg[0]
    print("  m      E[aG-aL]            a1/sqrt(m)   diff          bound(8.2)   m(E b - 2/pi - (1-s^2)/m)  pred -s^2/2")
    for m in ([64, 256, 1024] if QUICK else [64, 256, 1024, 4096, 16384]):
        n = 20000 if QUICK else 200000
        ga, gb = [], []
        for k in chunks(n, min(3e7 / m, 1000)):
            H = rng.standard_normal((k, m))
            Sm, Qm = np.abs(H).mean(1), (H**2).mean(1)
            c = np.sqrt(Qm / (2 * m))
            ga.append(tau * Sm * (np.tanh(c[:, None] * zg) @ w))
            gb.append(Sm**2 * ((1 / np.cosh(c[:, None] * zg) ** 2) @ w - 1))
        ga, gb = np.concatenate(ga), np.concatenate(gb)
        e, se = ms(ga)
        eb, seb = ms(gb)
        bnd = tau / (math.sqrt(math.pi) * m**1.5) * (math.sqrt(2 * (1 - S_ABS**2)) + S_ABS + 1)
        Rb = (3 - S_ABS**2 + 15) / (2 * m * m)
        okb = abs(eb - (-S_ABS**2 / (2 * m))) <= Rb + 4 * seb
        check(f"known reduced m={m}", abs(e - a1 / math.sqrt(m)) <= bnd + 4 * se and okb,
              f"{e:.7f}±{se:.1e}  {a1 / math.sqrt(m):.7f}  {e - a1 / math.sqrt(m):+.2e}  {bnd:.2e}   "
              f"{m * eb:+.5f}±{m * seb:.5f}  {-S_ABS**2 / 2:+.5f}")


# ---------------------------------------------------------------- §6 K = 4 counterexample
def k4(rng):
    qs = math.sqrt(2 / (3 * math.pi))
    V = np.array([1.0, 3.0, 0.0, 0.0])
    Y = np.eye(4)
    print(f"k4: E a = 1/4 + (57/40) q* t (alpha-only {3 / 8 * qs:.4f}); E b = 7/8 + (1/20) q* t (beta-only {-qs / 8:.4f})")
    n = 2_000_000 if QUICK else 20_000_000
    for m in ([64, 1024, 16384] if QUICK else [64, 256, 1024, 4096, 16384, 65536]):
        t = m**-0.5
        sa, sb, se_ = [], [], []
        for k in chunks(n, 2e6):
            X = rng.standard_normal((k, 4))
            Xb = X.mean(1, keepdims=True)
            z = X[:, :1] - Xb
            Xr = X + 2 * z / 3  # reflection z -> -z keeping X-bar and Y_i = X_i - Xb + z/3 (i >= 2)
            Xr[:, :1] = Xb - z
            acc_a = acc_b = 0
            for XX in (X, Xr):
                g = sum(V[i] * (softmax(t * V[i] * XX) - Y[i]) for i in range(4))
                fd = -np.sign(g)
                p = softmax(t * XX)
                acc_a = acc_a - ((p - Y[0]) * fd).sum(1) / 2
                acc_b = acc_b + ((p * fd * fd).sum(1) - (p * fd).sum(1) ** 2) / 2
                s1 = (s1 if XX is Xr else 0) + np.sign(g[:, 0]) / 2
            sa.append(acc_a)
            sb.append(acc_b)
            se_.append(s1)
        a, b, s1 = (np.concatenate(x) for x in (sa, sb, se_))
        ea, sea = ms(a)
        eb, seb = ms(b)
        ca, cb = (ea - 0.25) / t, (eb - 7 / 8) / t
        oka = abs(ea - 0.25 - 57 / 40 * qs * t) <= 700 / m + 4 * sea
        okb = abs(eb - 7 / 8 - qs / 20 * t) <= 800 / m + 4 * seb
        sep = abs(ca - 3 / 8 * qs) > 0.3 if m >= 1024 else True  # half the gap between 57/40 q* and 3/8 q*
        check(f"k4 m={m}", oka and okb and sep,
              f"(E a - 1/4)/t {ca:.4f}±{sea / t:.4f} pred {57 / 40 * qs:.4f}; (E b - 7/8)/t {cb:.4f}±{seb / t:.4f} "
              f"pred {qs / 20:.4f}; E s1/t {s1.mean() / t:+.3f} pred {-7 / 5 * qs:+.3f}")
    # explicit (2.3) constant for this law (bounded H, deterministic features: v = 0, so (2.7) is exact)
    rho = math.sqrt(3 / 64)
    J = [2 * 1 * 10 * 4 / (math.sqrt(10) * rho), math.sqrt(10) / 2 * math.sqrt(40), math.sqrt(10) * math.sqrt(40),
         math.sqrt(10) * math.sqrt(40)]
    CA = 0.75 * J[0] + 0.25 * sum(J[1:]) + math.sqrt(2)
    print(f"    (2.4) C_A = {CA:.1f} (vs measured first-order coefficient {57 / 40 * qs:.3f}): valid, loose")


# ---------------------------------------------------------------- engine-shaped partial tie
def partial(rng):
    K, nk = 4, np.array([2, 1, 1, 0])
    q = np.array([0.1, 0.4, 0.4, 0.1])
    tied = nk * K == 4
    alpha_k = (1 / K) * math.sqrt((K - 1) / K) * S_ABS
    beta_k = -(K - 2) / math.sqrt(2 * math.pi * K * (K - 1))  # lim E sign(p_k(tF) - 1/K)/t: f_w(0) E[V_emp | w = 0]
    alpha = S_ABS * tied.sum() * alpha_k
    a1 = S_ABS * sum(alpha_k + (1 / K - q[k]) * beta_k for k in range(K) if tied[k])
    print(f"partial: training labels (1,1,2,3), held q = {q.tolist()}: alpha (prompt/P80 a1) = {alpha:.4f}, "
          f"referee a1 = alpha + boundary = {a1:.4f}")
    # population slope, antithetic F -> -F
    n = 2_000_000 if QUICK else 20_000_000
    for t in (0.02, 0.005):
        acc = []
        for k in chunks(n, 2e6):
            F = rng.standard_normal((k, K))
            v = 0
            for FF in (F, -F):
                p = softmax(t * FF)
                v = v + S_ABS * ((p - q)[:, tied] * np.sign(p - 1 / K)[:, tied]).sum(1) / 2
            acc.append(v)
        e, se = ms(np.concatenate(acc))
        check(f"partial population t={t}", abs(e / t - a1) <= 4 * se / t + 2 * t and abs(e / t - alpha) > 4 * se / t + 2 * t,
              f"(A(t) - A0)/t {e / t:.4f}±{se / t:.4f}: referee {a1:.4f}, alpha {alpha:.4f} excluded")
    # finite width, full readout matrix (one token, K = 4)
    for m in ([256] if QUICK else [256, 1024, 4096]):
        n = 4000 if QUICK else 40000
        acc = []
        for k in chunks(n, 1e7 / m):
            H = rng.standard_normal((k, m))
            Z = rng.standard_normal((k, K, m))
            v = 0
            for sg in (1, -1):
                f = sg * np.einsum("nkm,nm->nk", Z, H) / m
                p = softmax(f)
                fd = -(np.sign(4 * p - nk)[:, :, None] * np.abs(H)[:, None, :]).mean(2)
                fl = -(np.sign(1 - nk)[None, :, None] * np.abs(H)[:, None, :]).mean(2)
                v = v + (-((p - q) * fd).sum(1) + ((p - q) * fl).sum(1)) / 2
            acc.append(v)
        e, se = ms(np.concatenate(acc))
        t = m**-0.5
        check(f"partial finite m={m}", abs(e / t - a1) <= 4 * se / t + 3 * t,
              f"sqrt(m) E[aG - aL] {e / t:.4f}±{se / t:.4f}: referee {a1:.4f}, alpha {alpha:.4f}")


# ---------------------------------------------------------------- §7 laws
class Law:
    """V = (1, 1 + S), H = 1; S = 0 w.p. 1/4, else S ~ M_S on (0, 1]."""

    def __init__(self, kind, eps=0.0, om=0.1):
        self.kind, self.eps, self.om, self.c0, self.p = kind, eps, om, 0.75, 0.25

    def M(self, r):  # P(0 < S <= r)
        r = np.clip(r, 0, None)
        rr = np.minimum(r, 1.0)
        if self.kind == "sqrt":
            return self.c0 * np.sqrt(rr)
        with np.errstate(divide="ignore", invalid="ignore"):
            osc = np.where(rr > 0, np.sin(self.om * np.log(np.where(rr > 0, rr, 1))), 0)
        return self.c0 * rr * (1 + self.eps * osc)

    def sample(self, rng, shape):
        u = rng.random(shape)
        s = rng.random(shape)
        if self.kind == "sqrt":
            s = s**2
        elif self.eps:
            raise ValueError("finite-m sampling only for eps = 0")
        return np.where(u < self.p, 0.0, s)

    def moments(self):
        s = np.linspace(0, 1, 200001)[1:]
        dens = np.gradient(self.M(s), s)
        m1 = (s * dens).sum() * (s[1] - s[0])
        m2 = (s * s * dens).sum() * (s[1] - s[0])
        mu, M = 2 + m1, 4 + 4 * m1 + m2
        return mu, M


def pop_gain(law, t, n, rng, need_b=False):
    """(A(t) - A0)/t and (B(t) - B_inf)/t at population level, antithetic D -> -D (pairs sum u0 to -3/2 exactly)."""
    mu, M = law.moments()
    cov = 2 * np.array([[1, mu - 1], [mu - 1, M - 2 * mu + 1]])  # (D1, D2), V2 = 1 + S
    L = np.linalg.cholesky(cov)
    out_a, out_b = [], []
    for k in chunks(n, 2e6):
        D = rng.standard_normal((k, 2)) @ L.T
        va = vb = 0
        for sg in (1, -1):
            D1, D2 = sg * t * D[:, 0], sg * t * D[:, 1]
            at = (np.tanh(D1 / 2) + np.tanh(D2 / 2)) / 2
            bt = 0.5 * (1 + np.tanh(D2 / 2))
            Q = D1 + D2
            u0 = np.where(Q > 0, -1.0, -0.5)
            delta = 2 * law.M(-at / bt)
            th = np.tanh(D1 / 2)
            va = va + (delta - th * (u0 + delta)) / 2  # a = u (1 - tanh), minus A0 contribution of u0
            vb = vb + ((u0 + delta) ** 2 / np.cosh(D1 / 2) ** 2 - u0**2) / 2
        out_a.append(va)
        out_b.append(vb)
    ea, sea = ms(np.concatenate(out_a))
    eb, seb = ms(np.concatenate(out_b))
    return ea / t, sea / t, eb / t, seb / t


def finite_gain(law, m, n, rng):
    acc_a, acc_b = [], []
    for k in chunks(n, 1.2e7 / m):
        S = law.sample(rng, (k, m))
        Z = rng.standard_normal((k, 2, m))
        dZ = Z[:, 0] - Z[:, 1]
        va = vb = 0
        for sg in (1, -1):
            D1 = sg * dZ.sum(1) / m
            D2 = sg * (dZ * (1 + S)).sum(1) / m
            sig1, sig2 = 0.5 * (1 + np.tanh(D1 / 2)), 0.5 * (1 + np.tanh(D2 / 2))
            g1 = (sig1 - 1)[:, None] + sig2[:, None] * (1 + S)
            u = -np.sign(g1).mean(1)
            va = va + u * (1 - np.tanh(D1 / 2)) / 2
            vb = vb + u**2 / np.cosh(D1 / 2) ** 2 / 2
        acc_a.append(va)
        acc_b.append(vb)
    return ms(np.concatenate(acc_a)), ms(np.concatenate(acc_b))


def sec7(rng):
    law = Law("lin")
    mu, M = law.moments()
    EX = math.sqrt(M) / (2 * math.sqrt(math.pi))
    alpha = law.p * mu / math.sqrt(math.pi * M)
    a1, b1 = alpha + 2 * law.c0 * EX, -2 * law.c0 * EX
    print(f"sec7 (eps = 0): A0 = -3/4, B = 5/8; alpha = {alpha:.4f}, a1 = alpha + 2c0 E X = {a1:.4f}, b1 = {b1:.4f}")
    npop = 2_000_000 if QUICK else 20_000_000
    for m in ([64, 256, 1024] if QUICK else [64, 256, 1024, 4096]):
        t = m**-0.5
        pa, spa, pb, spb = pop_gain(law, t, npop, rng)
        (ea, sea), (eb, seb) = finite_gain(law, m, 4000 if QUICK else 40000, rng)
        fa, fb = (ea + 0.75) / t, (eb - 0.625) / t
        # population remainders 45 t^2, 138 t^2 ((7.4)-(7.5)); finite vs population: (2.7)-(2.8), D_q <= 3448
        check(f"sec7 m={m}", abs(pa - a1) <= 4 * spa + 45 * t and abs(pb - b1) <= 4 * spb + 138 * t
              and abs(fa - pa) <= 4 * sea / t + 6868 * t and abs(fb - pb) <= 4 * seb / t + 3449 * t
              and abs(fa - alpha) > 4 * sea / t,
              f"population (A-A0)/t {pa:.4f}±{spa:.4f} (B-B)/t {pb:.4f}±{spb:.4f}; finite sqrt(m)(E a - A0) "
              f"{fa:.4f}±{sea / t:.4f}, sqrt(m)(E b - B) {fb:.4f}±{seb / t:.4f}; "
              f"m(E a_m - A(t)) {m * (ea + 0.75 - pa * t):+.3f}±{m * sea:.3f}")
    lo = Law("lin", eps=0.25, om=0.1)
    mu, M = lo.moments()
    print("  oscillating law (eps 1/4, omega 1/10), population: (A(t)-A0)/t at omega log t = pi/2 and 3pi/2 mod 2pi")
    vals = {}
    for th, n_ in ((math.pi / 2, 1), (3 * math.pi / 2, 1), (math.pi / 2, 0)):
        t = math.exp((th - 2 * math.pi * n_) / 0.1)
        if t > 0.2:
            continue
        pa, spa, pb, spb = pop_gain(lo, t, npop, rng)
        vals[(th, n_)] = (pa, spa)
        print(f"    t = {t:.3e}: (A-A0)/t {pa:.4f}±{spa:.4f}; (B-B)/t {pb:.4f}±{spb:.4f}")
    (h, sh), (l_, sl) = vals[(math.pi / 2, 1)], vals[(3 * math.pi / 2, 1)]
    check("sec7 oscillation", (h - l_) > 3 / 16 and abs(h - l_) > 4 * math.hypot(sh, sl),
          f"difference {h - l_:.4f} > 3/16 (answer: 4 c0 eps A > 3/16)")


def sbfail(rng):
    law = Law("sqrt")
    mu, M = law.moments()
    EsX = 0.5 * M**0.25 * math.gamma(0.75) / math.sqrt(math.pi)  # E sqrt(X), X = (-Q/2)_+, Q ~ N(0, 2M)
    c = 2 * law.c0 * EsX
    print(f"sbfail: P(0<S<=s) = (3/4) sqrt(s); predicted E a_m - A0 ~ {c:.4f} m^-1/4")
    rows = []
    for m in ([64, 256, 1024] if QUICK else [64, 256, 1024, 4096, 16384]):
        (ea, sea), _ = finite_gain(law, m, 4000 if QUICK else 20000, rng)
        rows.append((m, ea + 0.75, sea))
        print(f"    m={m}: E a_m - A0 {ea + 0.75:.5f}±{sea:.5f}; m^(1/4)(E a - A0) {(ea + 0.75) * m**0.25:.4f}; "
              f"m^(1/2)(E a - A0) {(ea + 0.75) * m**0.5:.3f}")
    ms_ = np.log([r[0] for r in rows])
    ys = np.log([r[1] for r in rows])
    slope = np.polyfit(ms_, ys, 1)[0]
    check("sbfail rate", -0.33 < slope < -0.2, f"fitted exponent {slope:.3f} (m^-1/4 expected, m^-1/2 excluded)")


def main():
    rng = np.random.default_rng(90)
    for name, fn in (("known", known), ("k4", k4), ("partial", partial), ("sec7", sec7), ("sbfail", sbfail)):
        if ONLY and ONLY not in name:
            continue
        print(f"== {name}")
        fn(rng)
    print("FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
