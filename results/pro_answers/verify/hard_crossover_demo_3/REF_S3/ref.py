"""Referee checks for S3: theorems on random H, and three power numbers by independent simulation."""
import numpy as np
from scipy import stats

rng = np.random.default_rng(31337)
h, TAU = 0.5, 1 / 12
X = np.array([0., 1., 2., 3.])
A = (X - X.mean()) / ((X - X.mean()) @ (X - X.mean()))   # (-.3,-.1,.1,.3)
print("a =", A)


def rand_H(C):
    M = rng.normal(size=(C, C))
    return M @ M.T + 0.1 * np.eye(C)


# ---- T1, T4/T5, T6 on random H
err1 = err4 = err5 = err6 = 0.0
for _ in range(500):
    C = rng.integers(2, 7)
    H = rand_H(C)
    one = np.ones(C)
    kap = one @ H @ one
    w = H @ one / kap
    d, phi1, l0 = rng.normal(size=C), rng.normal(size=C), rng.normal(size=C)
    lstar = lambda x: l0 - d * x - phi1 * x        # linear phi for the check
    L = lambda l, x: 0.5 * (l - lstar(x)) @ H @ (l - lstar(x))
    mstar = [one @ H @ lstar(x) / kap for x in X]  # base optimum, closed form
    # numerical argmin along base by dense search refinement
    for x, m in zip(X, mstar):
        eps = 1e-5
        gr = (L((m + eps) * one, x) - L((m - eps) * one, x)) / (2 * eps)
        err1 = max(err1, abs(gr))
    theta = A @ np.array(mstar)
    err1 = max(err1, abs(theta - (-w @ d - w @ phi1)))
    # T4: class gradient at m0*1, slope H(d+phi1)
    m0 = rng.normal()
    G = np.array([H @ (m0 * one - lstar(x)) for x in X])
    err4 = max(err4, np.abs(A @ G - H @ (d + phi1)).max())
    err4 = max(err4, abs(theta + (one @ (A @ G)) / kap))
    # T5: conditional class optimum slope
    cstar = -G / np.diag(H)
    dd = d + phi1
    pred = -dd - (H @ dd - np.diag(H) * dd) / np.diag(H)
    err5 = max(err5, np.abs(A @ cstar - pred).max())
    # T6: planted arm +-dd on class S at transferred point
    S = rng.integers(C)
    e = np.eye(C)[S]
    dp = rng.uniform(0.1, 0.5)
    for x, g in zip(X, G):
        Dp = L(m0 * one + dp * x * e, x) - L(m0 * one, x)
        Dm = L(m0 * one - dp * x * e, x) - L(m0 * one, x)
        err6 = max(err6, abs(Dp + Dm - (dp * x) ** 2 * H[S, S]), abs(Dp - Dm - 2 * dp * x * g[S]))
print(f"T1 err {err1:.2e}  T4 err {err4:.2e}  T5 err {err5:.2e}  T6 err {err6:.2e}")

# T2 counterexample and T3 example
H = np.array([[1., -2.], [-2., 5.]])
one = np.ones(2)
kap = one @ H @ one
w = H @ one / kap
print("T2: eig", np.linalg.eigvalsh(H), "w", w, "drift(1/4,0)", -w @ [.25, 0], "drift(0,1/4)", -w @ [0, .25])
dl = np.array([.75, .25])
print("T3: 1'H d", one @ H @ dl, "cost x=3 (proxy on base line)", 9 * dl @ H @ dl / 2, "Delta", kap * h * h / 8)
# T3 with proxy class offset e not on base line: cost increment vs retuned classes
P = H - np.outer(H @ one, H @ one) / kap
e = np.array([0.5, -0.5])
f = lambda x: 0.5 * (e + dl * x) @ P @ (e + dl * x)
print("T3 with e=(.5,-.5): increment at x=3", f(3) - f(0), "vs x^2 d'Hd/2 =", 9 * dl @ H @ dl / 2)
# T5 leak: class c reading of errors elsewhere; T7 per-class own regret
print("T5 leak: delta=(0,1/4) -> class-1 reading (H d)_1/H_11 =", (H @ [0, .25])[0] / H[0, 0])


# ---- (i) idealised current gate, 3-pt block, r=0.3, n=40
def gate_power(theta, r, n, reps, npts=3):
    kap = 4.0                                   # kappa h^2 = 1
    sig = r * kap * h * h
    u = h * np.arange(-(npts // 2), npts // 2 + 1)
    V = np.vstack([np.ones_like(u), u, u * u]).T   # LS quadratic
    Pm = np.linalg.pinv(V)                       # 3 x npts
    tq = stats.t.ppf(0.95, n - 1)
    passed = 0
    for _ in range(reps):
        q = rng.uniform(-h / 2, h / 2)
        verts = np.empty((n, 4))
        vbar = np.empty(4)
        for k, x in enumerate(X):
            m = q + theta * x
            Y = 0.5 * kap * (u - m) ** 2 + rng.normal(0, sig, (n, len(u))) + rng.normal(0, 1, (n, 1))
            cbar = Pm @ Y.mean(0)
            vbar[k] = -cbar[1] / (2 * cbar[2])
            # delta-method influence per seed: dv = -(db - 2 v dc)/(2c)
            cs = Y @ Pm.T                             # n x 3
            verts[:, k] = vbar[k] + (-(cs[:, 1] - cbar[1]) - 2 * vbar[k] * (cs[:, 2] - cbar[2])) / (2 * cbar[2])
        s = verts @ A
        th, se = A @ vbar, s.std(ddof=1) / np.sqrt(n)
        passed += (th - tq * se > -TAU) and (th + tq * se < TAU)
    return passed / reps


for th in (0.0, 0.0625, TAU):
    p = gate_power(th, 0.3, 40, 3000)
    print(f"(i) gate idealised 3-pt r=.3 n=40 theta={th:.4f}: pass {p:.3f} +- {np.sqrt(p*(1-p)/3000):.3f}")
p = gate_power(0.0625, 0.3, 40, 2000, npts=7)
print(f"(i') 7-pt theta=0.0625: pass {p:.3f}")


# ---- (ii),(iii) class scan
def scan(delta, wc, r, n, a, reps, curv_drift=0.0, e=0.0, nu=0.0):
    kap = 4.0
    sig = r * kap * h * h
    kc = wc * kap
    tq = stats.t.ppf(0.95, n - 1)
    tt = stats.t.ppf(1 - 0.025, n - 1)
    trend = within = 0
    dh = []
    for _ in range(reps):
        kcx = kc * 2.0 ** (curv_drift * X)                     # class curvature per width
        opt = e + (-delta) * X                                 # class optimum offset rel. to scan centre
        opt = opt + rng.normal(0, nu, (n, 1))
        Lp = 0.5 * kcx * (a - opt) ** 2 + rng.normal(0, sig, (n, 4))
        Lm = 0.5 * kcx * (-a - opt) ** 2 + rng.normal(0, sig, (n, 4))
        L0 = 0.5 * kcx * (0 - opt) ** 2 + rng.normal(0, sig, (n, 4))
        g = (Lp - Lm) / (2 * a)
        k = (Lp + Lm - 2 * L0) / a ** 2
        b = g @ A
        kb = k.mean(1)
        tb = b.mean() / (b.std(ddof=1) / np.sqrt(n))
        trend += abs(tb) > tt
        up, lo = b - TAU * kb, b + TAU * kb
        within += (up.mean() + tq * up.std(ddof=1) / np.sqrt(n) < 0) and (lo.mean() - tq * lo.std(ddof=1) / np.sqrt(n) > 0)
        dh.append(b.mean() / kb.mean())
    return trend / reps, within / reps, np.mean(dh), np.std(dh)


# sign: slope of g = kc*delta when optimum falls by delta per doubling (l* = l0 - delta x)
def closed_trend(delta, wc, r, n, a):
    kap = 4.0
    sd_b = np.sqrt(0.1) * r * kap * h * h / a
    ncp = wc * kap * delta / sd_b * np.sqrt(n)
    tt = stats.t.ppf(0.975, n - 1)
    return stats.nct.sf(tt, n - 1, ncp) + stats.nct.cdf(-tt, n - 1, ncp)


R = 4000
for n, wc in ((8, 0.1), (16, 0.1), (8, 0.2)):
    t, wi, m, s = scan(0.25, wc, 0.3, n, 1.0, R)
    print(f"(ii) trend power d=1/4 w={wc} r=.3 n={n} a=1: {t:.3f} [closed {closed_trend(0.25, wc, .3, n, 1):.3f}] "
          f"dhat {m:.3f} sd {s:.3f} [pred se {0.0791*0.3/(wc*np.sqrt(n)):.3f}]")
for n in (8, 16):
    t, _, _, _ = scan(0.0, 0.1, 0.3, n, 1.0, R)
    print(f"(ii) trend size n={n}: {t:.3f}")
for n, wc in ((8, 0.1), (8, 0.3), (16, 0.2), (16, 0.5), (8, 1.0)):
    for d in (TAU, -TAU):
        _, wi, _, _ = scan(d, wc, 0.3, n, 1.0, R)
        print(f"(iii) Fieller equiv size delta={d:+.4f} w={wc} n={n} r=.3: {wi:.3f}")

# ---- attack: T8 null with width-dependent class curvature and off-optimum centre (delta = 0)
for cd, e in ((-0.15, 0.5), (-0.15, 1.0), (-0.15, -1.0), (0.1, 1.0)):
    t, wi, m, s = scan(0.0, 0.3, 0.1, 16, 1.0, 2000, curv_drift=cd, e=e)
    print(f"attack T8: delta=0, curvature x2^({cd}x), centre offset e={e}: trend rej {t:.3f}, within {wi:.3f}, "
          f"dhat {m:+.3f}")
