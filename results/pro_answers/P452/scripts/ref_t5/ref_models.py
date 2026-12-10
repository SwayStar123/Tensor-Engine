"""Referee P452 T5: independent implementation of Models T and F (own training loop, own Adam weights) and per-seed
comparison with the limit formulas of Thm 2 / Thm 2' evaluated at the seed's own (xi_n, eta_n). Seeds fixed."""
import numpy as np

EU2, MU, VU = 1 / 3, 0.5, 1 / 12
SQ2PI = np.sqrt(2 / np.pi)
from scipy.stats import norm


def weights(beta, m):
    l = np.arange(1, m + 1)
    if beta == 0:
        return (l == m).astype(float)
    return (1 - beta) * beta ** (m - l) / (1 - beta ** m)


def Q(h, eps, b1, b2):
    m = len(h)
    a, b = weights(b1, m), weights(b2, m)
    h = np.array(h)
    return a @ h / (np.sqrt(b @ h * h) + eps) if False else a @ h / (np.sqrt(b @ (h * h)) + eps)


def train(n, trained_R, b1, b2, eps, K, t, seed):
    rng = np.random.default_rng(seed)
    R0 = rng.standard_normal(n)
    u = rng.random(n)
    R = R0.copy()
    c = np.zeros(n)
    al = 0.0
    hist, alphas, cs = [], [0.0], [c.copy()]
    for _ in range(K - 1):          # steps 1..K-1 produce theta_1..theta_{K-1}
        y = 1 + al * u + c
        chi = (R @ y) / n - 1
        hist.append(chi * (R @ u) / n)
        gR_sign = np.sign(chi) * np.sign(y)
        gc_sign = np.sign(chi) * np.sign(R)
        al = al - t * Q(hist, eps, b1, b2)
        c = c - t * gc_sign
        if trained_R:
            R = R - t * gR_sign
        alphas.append(al)
        cs.append(c.copy())
    ub = u - u.mean()
    rhos = {}
    S = {}
    for k in range(2, K + 1):
        dy = alphas[k - 1] * u + cs[k - 1]
        S[k] = dy @ ub
        rhos[k] = S[k] / (n * np.sqrt(np.mean(dy ** 2)) * np.sqrt(np.mean(ub ** 2)))
    xi = (R0 @ u) / np.sqrt(n)
    eta = (np.sign(R0) @ ub) / np.sqrt(n)
    return xi, eta, alphas, rhos, S


def rho3T(al, t):
    Ec2, Ec22 = t * (2 * norm.cdf(t) - 1), t ** 2 * (2 + 4 * norm.cdf(-t))
    return al * VU / (np.sqrt(al ** 2 * EU2 + 2 * al * MU * Ec2 + Ec22) * np.sqrt(VU))


t = 0.3
SIGN, ADAM = (0.0, 0.0), (0.9, 0.999)
kap = np.sqrt(1.999) / 1.9

print("== Model T regime (a), eps = 1/n, n = 2e5, 200 seeds: sign rho3 by sign(xi)")
for name, opt in (("sign", SIGN), ("adam", ADAM)):
    n = 200_000
    out = np.array([(lambda r: (np.sign(r[0]), r[3][3]))(train(n, True, *opt, 1 / n, 3, t, 10_000 + s))
                    for s in range(200)])
    for sg in (1, -1):
        r = out[out[:, 0] == sg, 1]
        print(f"  {name} xi{'>' if sg > 0 else '<'}0: {len(r)} seeds, rho3 in [{r.min():.4f}, {r.max():.4f}]")

print("== Model T regime (b), eps = n^-1/2 (eps~ = 1), n = 1e6, 100 seeds: rho3 vs rho3bar(t(X+kappa2)), X at seed's xi")
for name, opt, k2 in (("sign", SIGN, 1.0), ("adam", ADAM, kap)):
    n = 1_000_000
    d, mins, pred_min = [], [], []
    for s in range(100):
        xi, eta, al, rh, S = train(n, True, *opt, n ** -0.5, 3, t, 20_000 + s)
        X = xi / (abs(xi) + 1.0)
        p = rho3T(t * (X + k2), t)
        d.append(abs(rh[3] - p))
        mins.append(abs(rh[3]))
        pred_min.append(abs(p))
    print(f"  {name}: max|rho3 - pred| = {max(d):.4f}, median {np.median(d):.4f}; min|rho3| = {min(mins):.4f}"
          f" (pred min {min(pred_min):.4f})")

print("== Model T regime (c), eps = n^-1/4: per-seed sqrt(n) e rho2 - xi sqrt(v_u)  (expect O(e_n) error)")
for n in (10 ** 4, 10 ** 5, 10 ** 6):
    e = n ** -0.25
    diffs = []
    for s in range(60):
        xi, eta, al, rh, S = train(n, True, *ADAM, e, 2, t, 30_000 + s)
        diffs.append(np.sqrt(n) * e * rh[2] - xi * np.sqrt(VU))
    diffs = np.array(diffs)
    print(f"  n={n:>7d} e_n={e:.4f}: mean diff {diffs.mean():+.4f}, sd {diffs.std():.4f}")

print("== Model T regime (d), eps = 0.5, n = 1e6: rho3 (deterministic limits sign 0.0186, adam 0.0102)")
for name, opt in (("sign", SIGN), ("adam", ADAM)):
    r = [train(10 ** 6, True, *opt, 0.5, 3, t, 40_000 + s)[3][3] for s in range(20)]
    print(f"  {name}: rho3 mean {np.mean(r):.4f} sd {np.std(r):.4f}")

print("== Model T regime (e), eps = n^(1/4): S3 * e_n / n -> t a2 |gamma1| * v_u ; rho3 -> 0")
g10 = abs((t * (1 + SQ2PI) - 1) * t * MU)
for name, opt, a2 in (("sign", SIGN, 1.0), ("adam", ADAM, 1 / 1.9)):
    for n in (10 ** 4, 10 ** 6):
        e = n ** 0.25
        v = [train(n, True, *opt, e, 3, t, 50_000 + s) for s in range(20)]
        q = np.array([x[4][3] * e / n for x in v])
        print(f"  {name} n={n:>7d}: S3 e/n mean {q.mean():.5f} sd {q.std():.5f} (pred {t * a2 * g10 * VU:.5f});"
              f" median|rho3| {np.median([abs(x[3][3]) for x in v]):.4f}")

print("== Model F regime (c), eps = n^-1/4, K = 4: regress sqrt(n) e rho_k on (xi, e*eta) over seeds")
chis = [l * t * SQ2PI - 1 for l in range(4)]
for name, opt in (("sign", SIGN), ("adam", ADAM)):
    B = 0.0
    pred = {}
    for k in range(2, 5):
        m = k - 1
        B += abs(weights(opt[0], m) @ np.array(chis[:m]))
        pred[k] = B * np.sqrt(VU) / (k - 1)
    for n in (10 ** 5, 10 ** 6):
        e = n ** -0.25
        rows = [train(n, False, *opt, e, 4, t, 60_000 + s) for s in range(150)]
        xi = np.array([r[0] for r in rows])
        eta = np.array([r[1] for r in rows])
        msg = []
        for k in range(2, 5):
            yk = np.array([np.sqrt(n) * e * r[3][k] for r in rows])
            Xm = np.column_stack([xi, e * eta])
            coef, *_ = np.linalg.lstsq(Xm, yk, rcond=None)
            msg.append(f"k={k}: xi-coef {coef[0]:.4f} (pred {pred[k]:.4f}), eta-coef {coef[1]:.3f} (pred {1 / np.sqrt(VU):.3f})")
        print(f"  {name} n={n:>7d}: " + "; ".join(msg))
