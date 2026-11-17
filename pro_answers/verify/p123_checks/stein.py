"""Answer §2 (Stein coherence): exact divergence (2.1), radial split (2.4)-(2.5), the K = 1 counterexample (2.6)-(2.7)
to "the ratio of expectations is always finite", the NS5 linear-regime equivalent (2.9)-(2.12) against Monte Carlo of
the ratio of expectations (RoE), and the size of its certificate (2.13)-(2.20)."""
import math
import numpy as np
from scipy.special import gammaln
import ns

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def hill(v, k=500):
    s = np.sort(v)[::-1]
    return 1.0 / np.mean(np.log(s[:k] / s[k]))


a, b, c = 3.4445, 4.7750, 2.0315
A = a ** 5
C3 = b * a ** 4 * (a ** 10 - 1) / (a ** 2 - 1)
tt = np.linspace(0, 1, 200001)
pt, dpt = ns.p(tt), ns.dp(tt)
xs = np.linspace(1e-9, 1, 200001)
h = ns.p(np.sqrt(xs)) / np.sqrt(xs)
dh = np.gradient(h, xs)
L_p, L_h = np.abs(dpt).max(), np.abs(dh).max()
print(f"constants: A = {A:.7f}, C3 = {C3:.7e}, L_p = max|p'| = {L_p:.2f}, L_h = max|h'| = {L_h:.4e} "
      f"(h'(0) = -C3-ish: {dh[1]:.4e}), p(1) = {ns.p(1.0):.6f}, max p = {pt.max():.4f}, min h = {h.min():.4f}")

# (2.8)
qq = np.linspace(0, 1.25, 1000001)
check("(2.8) q([0,5/4]) in [0,5/4]", ns.q(qq).min() >= 0 and ns.q(qq).max() <= 1.25,
      f"range [{ns.q(qq).min():.4f}, {ns.q(qq).max():.6f}]")
gap = A * tt - pt
check("(2.8) 0 <= At - p(t) <= C3 t^3 on [0,1]", gap.min() >= -1e-9 and np.all(gap <= C3 * tt ** 3 + 1e-9),
      f"min {gap.min():.3g}; max ratio (At-p)/(C3 t^3) {np.max(gap[1:] / (C3 * tt[1:] ** 3)):.4f}")


def d_formula(g):
    """(2.1): D = V diag(D_j) V^T, all n right directions (zero eigenvalues included)."""
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=True)
    r = np.linalg.norm(s)
    lam = np.zeros(n)
    lam[:s.size] = (s / r) ** 2

    def hf(x):
        x = np.maximum(x, 1e-300)
        return np.where(x < 1e-14, A, ns.p(np.sqrt(x)) / np.sqrt(x))

    def dhf(x):
        st = np.sqrt(np.maximum(x, 1e-300))
        return np.where(x < 1e-12, -C3 * 0 + (A * 0) + np.nan, (ns.dp(st) * st - ns.p(st)) / (2 * st ** 3))
    hl = hf(lam)
    dhl = dhf(lam)
    # derivative at 0 by a one-sided difference of h
    dhl = np.where(np.isnan(dhl), (hf(np.full(n, 1e-8)) - A) / 1e-8, dhl)
    dj = np.zeros(n)
    for j in range(n):
        tot = (m - lam[j]) * hl[j] + 2 * lam[j] * (1 - lam[j]) * dhl[j]
        for i in range(n):
            if i == j:
                continue
            if abs(lam[i] - lam[j]) < 1e-12:
                tot += lam[i] * dhl[j]
            else:
                tot += lam[i] * (hl[i] - hl[j]) / (lam[i] - lam[j])
        dj[j] = tot / r
    return vt.T @ np.diag(dj) @ vt


rng = np.random.default_rng(7)
for (m, n, k) in [(6, 5, 7), (5, 7, 9), (8, 8, 3), (4, 6, 2)]:
    g = rng.standard_normal((m, k)) @ rng.standard_normal((k, n))
    dfd = ns.divergence_fd(g, fn=lambda x: ns.ns_matrix(x, eps=0.0))
    df = d_formula(g)
    err = np.abs(df - dfd).max() / np.abs(dfd).max()
    check(f"(2.1) divergence vs finite differences of the executed iteration at {m}x{n}, rank {min(m, n, k)}",
          err < 1e-5, f"rel err {err:.2e}")

# ---------- (2.6)-(2.7): K = 1 ----------
gam = float(ns.p(1.0))
for m, n in [(2, 3), (3, 4), (4, 4), (6, 5)]:
    # per-draw identity H = (m-1) gamma ||x|| / ||delta|| against the executed divergence
    errs = []
    for _ in range(20):
        dl, x = rng.standard_normal(m), rng.standard_normal(n)
        g = np.outer(dl, x)
        hh = x @ d_formula(g) @ x
        errs.append(abs(hh - (m - 1) * gam * np.linalg.norm(x) / np.linalg.norm(dl)) / hh)
    check(f"(2.6) K=1 m={m}: H = (m-1) p(1) ||x||/||delta|| per draw (formula (2.1) divergence)", max(errs) < 1e-8,
          f"max rel err {max(errs):.1e}")
g = np.outer(rng.standard_normal(3), rng.standard_normal(4))
x = g[0] / np.linalg.norm(g[0]) * 1.7
dfd = ns.divergence_fd(g, h=1e-7, fn=lambda z: ns.ns_matrix(z, eps=0.0))
print(f"     rank-one FD check at 3x4 (note: FD crosses rank, p'(0)=A): x^T D_fd x along v = "
      f"{(g[0] / np.linalg.norm(g[0])) @ dfd @ (g[0] / np.linalg.norm(g[0])):.6f} vs (m-1)p(1)/||G|| = "
      f"{2 * gam / np.linalg.norm(g):.6f}")
for m, n in [(2, 3), (2, 8), (3, 4), (4, 4), (8, 5)]:
    reps = 4_000_000
    dn = np.sqrt(rng.chisquare(m, reps))
    xn = np.sqrt(rng.chisquare(n, reps))
    H = (m - 1) * gam * xn / dn
    roe = (H ** 2).mean() / H.mean() ** 2
    if m == 2:
        run = [(H[:j] ** 2).mean() / H[:j].mean() ** 2 for j in (10 ** 4, 10 ** 5, 10 ** 6, 4 * 10 ** 6)]
        hh = hill(H ** 2, 2000)
        check(f"(2.6) m=2, K=1: E H^2 = inf (tail index of H^2 = 1, a log-divergent mean)", abs(hh - 1) < 0.15,
              f"Hill(H^2) {hh:.3f}; running RoE at 1e4..4e6: {np.round(run, 2)}")
    else:
        cf = n / ((m - 2) * math.exp(2 * (gammaln((n + 1) / 2) - gammaln(n / 2))) *
                  math.exp(2 * (gammaln((m - 1) / 2) - gammaln(m / 2))))
        se = (H ** 2).std() / math.sqrt(reps) / H.mean() ** 2
        check(f"(2.7) K=1 closed form C at m={m}, n={n}", abs(roe - cf) < 5 * se + 1e-3 * cf,
              f"MC {roe:.5f} vs {cf:.5f}")

# ---------- radial correction (2.4)-(2.5): its size ----------
print("radial factor c2/c1^2 of (2.5) (the only gain over mean-only):")
for (m, n, k) in [(4, 4, 4), (16, 16, 16), (64, 64, 16), (16, 8, 32)]:
    dD, dX = m * k, n * k
    c1 = math.exp(gammaln((dX + 1) / 2) - gammaln(dX / 2) + gammaln((dD - 1) / 2) - gammaln(dD / 2))
    c2 = dX / (dD - 2)
    print(f"   {m},{n},{k}: c2/c1^2 = {c2 / c1 ** 2:.5f}")


# ---------- (2.9)-(2.12): the linear-regime equivalent against MC of the RoE (flat R = C = Gamma = S = M = I) ----------
def roe_mc(m, n, k, reps, fn):
    hs, tr2 = [], []
    for _ in range(reps):
        dl, x = rng.standard_normal((m, k)), rng.standard_normal((n, k))
        g = dl @ x.T
        d = fn(g)
        H = x.T @ d @ x
        hs.append(H)
        tr2.append(np.trace(H @ H))
    hs = np.array(hs)
    eh = hs.mean(0)
    mu, nu = np.trace(eh), np.mean(tr2)
    tr = np.trace(hs, axis1=1, axis2=2)
    # delta-method SE of K nu / mu^2
    f = k * np.array(tr2) / mu ** 2 - 2 * k * nu / mu ** 3 * tr
    return k * nu / mu ** 2, f.std() / math.sqrt(reps), k * np.trace(eh @ eh) / mu ** 2


def d_ns(g):
    return ns.divergence(g)


def d_sgd(g):
    return g.shape[0] * np.eye(g.shape[1])


print("NS5 RoE vs the linear-regime equivalent C0 = 1 + (K+1)/n (flat), the mean-only value, and SGD (exact C0):")
for (m, n, k, reps) in [(16, 16, 16, 6000), (8, 8, 8, 8000), (64, 64, 16, 3000), (16, 8, 32, 6000),
                        (64, 64, 64, 1500), (128, 128, 32, 800), (256, 256, 64, 200)]:
    roe, se, mean_only = roe_mc(m, n, k, reps, d_ns)
    c0 = 1 + (k + 1) / n
    lam = ((math.sqrt(m) + math.sqrt(k)) * (math.sqrt(n) + math.sqrt(k))) ** 2 / (m * n * k)
    print(f"   {m},{n},{k}: RoE {roe:.4f} ± {se:.4f}, mean-only {mean_only:.4f}, C0 {c0:.4f} (C0/RoE - 1 = "
          f"{c0 / roe - 1:+.3f}); A*t_max = {A * math.sqrt(lam):.0f} (linear regime needs << 1)", flush=True)
for (m, n, k, reps) in [(16, 16, 16, 3000), (16, 8, 32, 3000)]:
    roe, se, _ = roe_mc(m, n, k, reps, d_sgd)
    c0 = 1 + (k + 1) / n
    check(f"(2.12) SGD (D = mI) RoE = 1 + (K+1)/n at {m},{n},{k} (the equivalent is exact for SGD)",
          abs(roe - c0) < 4 * se, f"MC {roe:.4f} ± {se:.4f} vs {c0:.4f}")

# ---------- the certificate (2.15): e_D >= L_h / (A m) at every shape, so (2.20) is vacuous for m <= 1e4 ----------
for m in (64, 1024, 10 ** 4):
    eD_floor = L_h / (A * m)
    print(f"   (2.15) e_D >= L_h/(A m) = {eD_floor:.3g} at m = {m} (eta term alone: m C3 eta/(A m) = C3 eta/A needs "
          f"eta < {A / C3:.1e}; flat square lambda_max ~ 6.75/m = {6.75 / m:.1e})")
check("(2.20) certificate vacuous at every m <= 1e4 (e_D >= 1 so epsilon_H >= sqrt(nu0), lower side 0)",
      L_h / (A * 1e4) >= 1, f"L_h/(A 1e4) = {L_h / (A * 1e4):.2f}")
print("FAILS:", fails)
