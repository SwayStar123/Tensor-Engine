"""Referee P452 T5: independent checks of Ex E3 (Adam window), CE-4a and a full CE-4b run (p's actual step 2), and the
Thm 6 bound on random / adversarial histories. Own implementation; seeds fixed."""
import numpy as np


def weights(beta, m):
    l = np.arange(1, m + 1)
    if beta == 0:
        return (l == m).astype(float)
    return (1 - beta) * beta ** (m - l) / (1 - beta ** m)


def Q(h, eps, b1, b2):
    h = np.asarray(h, float)
    a, b = weights(b1, len(h)), weights(b2, len(h))
    return a @ h / (np.sqrt(b @ (h * h)) + eps)


# ---------- E3: Model T, t = 0.7, eps between sigma and s; e_n = n^-0.375 converges faster than n^-1/4
def e3(n, opt, e, seed, t=0.7):
    rng = np.random.default_rng(seed)
    R0, u = rng.standard_normal(n), rng.random(n)
    R, c, al, hist = R0.copy(), np.zeros(n), 0.0, []
    for step in range(3):
        y = 1 + al * u + c
        chi = R @ y / n - 1
        hist.append(chi * (R @ u) / n)
        q = Q(hist, e, *opt)
        sy, sR = np.sign(y), np.sign(R)
        al, c, R = al - t * q, c - t * np.sign(chi) * sR, R - t * np.sign(chi) * sy
    return -t * q, hist, (R0 @ u) / np.sqrt(n)


print("E3 (t=0.7): Adam(0.9,0.999) dalpha3/t -> -0.5752 ; sign sqrt(n) e dalpha3/(t xi) -> 0.8786")
for n in (10 ** 5, 10 ** 6, 4 * 10 ** 6):
    e = n ** -0.375
    ad = [e3(n, (0.9, 0.999), e, 70 + s) for s in range(6)]
    sg = [e3(n, (0.0, 0.0), e, 70 + s) for s in range(6)]
    print(f"  n={n:>7d} e_n={e:.4f}: Adam dalpha3/t mean {np.mean([x[0] / 0.7 for x in ad]):.4f};"
          f" sqrt(n) g2/xi median {np.median([np.sqrt(n) * x[1][2] / x[2] for x in ad]):.4f};"
          f" sign ratio median {np.median([np.sqrt(n) * e * x[0] / (0.7 * x[2]) for x in sg]):.4f}")

# ---------- CE-4a: model F + q, u ~ U(-sqrt3, sqrt3)
t = 0.3
print("CE-4a: n^(1/8) dq2/xi -> 0.06846; fraction of seeds within 25% of the limit")
for n in (10 ** 4, 10 ** 5, 10 ** 6):
    vals = []
    for s in range(60):
        rng = np.random.default_rng(1000 + s)
        R, u = rng.standard_normal(n), np.sqrt(3) * (2 * rng.random(n) - 1)
        ub = u - u.mean()
        q, al, c = 0.0, 0.0, np.zeros(n)
        hq, ha = [], []
        for step in range(2):
            y = 1 + al * u + c
            f = R @ y / n + q * ((y - 1) @ ub) / n
            chi = f - 1
            ga = chi * (R @ u / n + q * (u @ ub) / n)
            gq = chi * ((y - 1) @ ub) / n
            gc = chi * (R + q * ub) / n
            ha.append(ga)
            hq.append(gq)
            dq = -t * Q(hq, n ** -0.125, 0, 0)
            al, c, q = al - t * Q(ha, n ** -0.25, 0, 0), c - t * np.sign(gc), q + dq
        vals.append(n ** 0.125 * dq / (R @ u / np.sqrt(n)))
    vals = np.array(vals)
    print(f"  n={n:>7d}: median {np.median(vals):.4f}, frac within 25% {np.mean(np.abs(vals / 0.06846 - 1) < .25):.2f}")

# ---------- CE-4b full run: loss (f-1)^2/2, w sign, p sign-with-eps, eps_p = n^-1/3
print("CE-4b: |dp2|/t (undamped -> 1) vs |dp1|/t (damped -> 0), eps_p = n^-1/3")
for n in (10 ** 4, 10 ** 5, 10 ** 6):
    r1, r2 = [], []
    for s in range(12):
        rng = np.random.default_rng(2000 + s)
        Z, R, v, R2, v2 = rng.standard_normal((5, n))
        Bn, Bp = R @ v / n, R2 @ v2 / n
        a = Z ** 3
        w, p, hp = np.zeros(n), 0.0, []
        for step in range(2):
            f = w @ a / n + Bn * w.mean() + p * (Bp + w.mean())
            chi = f - 1
            gw = chi * (a + Bn + p) / n
            gp = chi * (Bp + w.mean())
            hp.append(gp)
            dp = -t * Q(hp, n ** (-1 / 3), 0, 0)
            (r1 if step == 0 else r2).append(abs(dp) / t)
            w, p = w - t * np.sign(gw), p + dp
    print(f"  n={n:>7d}: median |dp1|/t {np.median(r1):.4f}, median |dp2|/t {np.median(r2):.4f}")

# ---------- Thm 6: |Q_eps(h)| <= min(C_m, max|h|/eps) on random and adversarial histories
rng = np.random.default_rng(3)
worst = 0.0
for trial in range(200_000):
    m = rng.integers(1, 8)
    b2 = rng.choice([rng.uniform(0.01, 0.999), 0.0])
    b1 = 0.0 if b2 == 0 else rng.choice([0.0, rng.uniform(0, 0.99)])
    a, b = weights(b1, m), weights(b2, m)
    mask = a > 0
    Cm = np.sqrt(np.sum(a[mask] ** 2 / b[mask]))
    h = rng.standard_normal(m) * 10.0 ** rng.uniform(-6, 3, m)
    if rng.random() < 0.3:
        h[mask] = a[mask] / b[mask] * 10.0 ** rng.uniform(-6, 3)
    eps = 10.0 ** rng.uniform(-8, 2)
    q = abs(Q(h, eps, b1, b2))
    worst = max(worst, q / min(Cm, np.max(np.abs(h)) / eps))
print(f"Thm 6: max over 2e5 histories of |Q| / min(C_m, max|h|/eps) = {worst:.6f} (must be <= 1)")
