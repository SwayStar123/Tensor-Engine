"""P84 §4-5 (sign descent on W_o). Checks:
 (1) §4.2 zero-logit exact E a_s, E b_s for K = 3, 5 against Monte Carlo;
 (2) §4.3 the conditional rule (Gaussian projection given Zu = z) against direct Monte Carlo over R at fixed h, K = 3;
 (3) §5.1 K = 2: exact gain, curvature through m^-2 and the D_s bound, with diffuse and concentrated x.
eta_s = eta / m, eta = alpha = 1."""
import math
import sys

import numpy as np

FAILS = []
c = 2 / math.pi
mu = math.sqrt(c)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def softmax(f):
    p = np.exp(f - f.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def sign_jets(R, h, y):
    """a_s, b_s for rows R (n, K, m), fixed h (m,), y (m,); target class 0, eta_s = 1/m."""
    m = R.shape[2]
    f = R @ h
    p = softmax(f)
    r = p.copy()
    r[:, 0] -= 1
    g = np.einsum("nkm,nk->nm", R, r)
    s = np.sign(g)
    l1 = np.abs(y).sum()
    a = l1 / m * np.abs(g).sum(1)
    fd = -(l1 / m) * np.einsum("nkm,nm->nk", R, s)
    Hf = p * fd - p * (p * fd).sum(1, keepdims=True)
    b = (fd * Hf).sum(1)
    return a, b


def mean_se(x):
    return x.mean(), x.std() / math.sqrt(len(x))


def part1():
    print("== (1) §4.2 zero logits")
    rng = np.random.default_rng(11)
    for K, m in ((3, 4), (5, 7)):
        y = rng.standard_normal(m)
        Sy = np.abs(y).sum() / m
        a, b = [], []
        for _ in range(20):
            R = rng.standard_normal((100_000, K, m)) / m
            ai, bi = sign_jets(R, np.zeros(m), y)
            a.append(ai)
            b.append(bi)
        (ma, sa), (mb, sb) = mean_se(np.concatenate(a)), mean_se(np.concatenate(b))
        t = math.sqrt((K - 1) / K)
        Ea = mu * t * Sy
        Eb = Sy ** 2 / K * (c + (K - 1 - c) / m)
        check(f"K={K} m={m} E a_s", abs(ma - Ea) < 4 * sa, f"{ma:.5f}+-{sa:.5f} vs {Ea:.5f}")
        check(f"K={K} m={m} E b_s", abs(mb - Eb) < 4 * sb, f"{mb:.5f}+-{sb:.5f} vs {Eb:.5f}")
        wrong = Sy ** 2 / K * c
        check(f"K={K} m={m} control: 1/m term needed", abs(mb - wrong) > 6 * sb, f"z={(mb - wrong) / sb:.1f}")


def part2():
    print("== (2) §4.3 conditional rule at fixed h, K = 3")
    rng = np.random.default_rng(12)
    K = 3
    for m in (4, 6):
        h = rng.standard_normal(m) * 1.5 + 0.5
        y = rng.standard_normal(m)
        l1 = np.abs(y).sum()
        a, b = [], []
        for _ in range(20):
            R = rng.standard_normal((100_000, K, m)) / m
            ai, bi = sign_jets(R, h, y)
            a.append(ai)
            b.append(bi)
        (ma, sa), (mb, sb) = mean_se(np.concatenate(a)), mean_se(np.concatenate(b))
        # rule: z = m f / ||h|| ~ N(0, I_K); xi ~ N(0, P_h)
        nh = np.linalg.norm(h)
        u = h / nh
        Ph = np.eye(m) - np.outer(u, u)
        n = 2_000_000
        z = rng.standard_normal((n, K))
        f = z * nh / m
        p = softmax(f)
        r = p.copy()
        r[:, 0] -= 1
        nr = np.linalg.norm(r, axis=1)
        e = r / nr[:, None]
        gam = (e * z).sum(1)
        zp = z - gam[:, None] * e
        xi = rng.standard_normal((n, m)) @ Ph
        zeta = gam[:, None] * u + xi
        s = np.sign(zeta)
        ell = s @ u
        N = np.abs(zeta).sum(1)
        ra = (1 / m) * l1 * nr / m * N
        v = zp * ell[:, None] + e * N[:, None]
        Hv = p * v - p * (p * v).sum(1, keepdims=True)
        He = p * e - p * (p * e).sum(1, keepdims=True)
        trH = 1 - (p * p).sum(1)
        rb = (l1 / m) ** 2 / m ** 2 * ((v * Hv).sum(1) + ((s * s).sum(1) - ell ** 2) * (trH - (e * He).sum(1)))
        (qa, qsa), (qb, qsb) = mean_se(ra), mean_se(rb)
        check(f"m={m} rule E a_s", abs(ma - qa) < 4 * math.hypot(sa, qsa), f"direct {ma:.6f}+-{sa:.6f} rule {qa:.6f}+-{qsa:.6f}")
        check(f"m={m} rule E b_s", abs(mb - qb) < 4 * math.hypot(sb, qsb), f"direct {mb:.6f}+-{sb:.6f} rule {qb:.6f}+-{qsb:.6f}")
        # control: dropping the Ts covariance term must be rejected
        rb2 = (l1 / m) ** 2 / m ** 2 * (v * Hv).sum(1)
        q2, qs2 = mean_se(rb2)
        check(f"m={m} control: rule without Cov(Ts) rejected", abs(mb - q2) > 6 * math.hypot(sb, qs2),
              f"z={(mb - q2) / math.hypot(sb, qs2):.1f}")


def part3():
    print("== (3) §5.1 K = 2 nonzero logits: exact gain, curvature through m^-2, D_s")
    rng = np.random.default_rng(13)
    Cx, sig2 = 1.0, 0.6
    for xkind in ("diffuse", "concentrated"):
        res = []
        for m in (4, 8, 16, 32):
            x = np.full(m, math.sqrt(Cx)) if xkind == "diffuse" else np.r_[math.sqrt(m * Cx), np.zeros(m - 1)]
            y = np.abs(rng.standard_normal(m)) + 0.3
            Q = (y @ y) / m
            Sy = np.abs(y).sum() / m
            C = Cx + sig2 * Q
            M0, M1, M2, M3 = Sy ** 2, Sy ** 2 * C, Sy ** 2 * C ** 2, Sy ** 2 * C ** 3
            a_all, b_all = [], []
            n = 400_000
            for _ in range(int(60 * (16 / m) ** 0.5) + 10):
                hh = x + rng.standard_normal((n, m)) * math.sqrt(sig2 * Q)
                Z = rng.standard_normal((n, m))
                A = np.abs(Z).mean(1)
                d = math.sqrt(2) / m * (hh * Z).sum(1)
                sd = 1 / (1 + np.exp(-d))
                a_all.append(Sy * math.sqrt(2) * A * sd)
                b_all.append(2 * Sy ** 2 * A ** 2 * sd * (1 - sd))
            (ma, sa), (mb, sb) = mean_se(np.concatenate(a_all)), mean_se(np.concatenate(b_all))
            Ea = Sy / math.sqrt(math.pi)
            Eb2 = c / 2 * M0 + ((1 - c) / 2 * M0 - c / 4 * M1) / m + (c / 4 * M2 - (1 + c) / 4 * M1) / m ** 2
            Eb1 = c / 2 * M0 + ((1 - c) / 2 * M0 - c / 4 * M1) / m
            Ds = (1 - c) / 2 * M1 + (15 + 5 * c) / 4 * M2 + 595 / 16 * M3
            check(f"{xkind} m={m} exact gain", abs(ma - Ea) < 4 * sa, f"{ma:.6f}+-{sa:.6f} vs {Ea:.6f}")
            check(f"{xkind} m={m} curvature within D_s/m^3 of the m^-2 expansion", abs(mb - Eb2) <= Ds / m ** 3 + 4 * sb,
                  f"m^3 (Eb - expansion) = {m**3*(mb-Eb2):+.3f} +- {m**3*sb:.3f}  (D_s = {Ds:.1f})")
            res.append((m, m ** 2 * (mb - Eb1) / M0, m ** 2 * sb / M0, (c / 4 * M2 - (1 + c) / 4 * M1) / M0))
        print("      m   m^2 (Eb - first order)/M0  vs  m^-2 coefficient/M0")
        for m, v, s, w in res:
            print(f"   {m:4d}   {v:+.4f} +- {s:.4f}    {w:+.4f}")
        m, v, s, w = res[-1]
        check(f"{xkind} m^-2 coefficient at m = 32", abs(v - w) < 4 * s + 3.0 / m, f"{v:+.4f}+-{s:.4f} vs {w:+.4f}")
        check(f"{xkind} control: m^-2 coefficient nonzero", abs(v) > 4 * s)


part1()
part2()
part3()
print(f"{len(FAILS)} FAIL", FAILS)
sys.exit(bool(FAILS))
