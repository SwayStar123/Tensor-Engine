"""astra Theorem 2 in exact-ball arithmetic (python-flint arb, 320 bits).

Defaults follow the theorem: L = 64, c = 1/8, phi = sin(x^2) + (x_+)^4 e^{-x^2}, five inputs
H(k delta) = 1 cos(k delta) + v sin(k delta), cotangents lambda * (1,-4,6,-4,1)_k * p, one Adam step on every
gate (eta_a = c, eta_W = 0). Deviations: rho = 1 (theorem 1e9), delta = theta/n with theta = 1e-8 (theorem
2^-296/n), weights rounded to a 2^-50 grid, and Lemma 3's forward event imposed by exact conditional sampling
(row 0 of block 1 is the exceptional row; every other row is resampled until its sign is constant over the
five samples). Probes after the step run in float64 (no cancellation there).
"""
import argparse
import math
import numpy as np
from flint import arb, arb_mat, fmpz_mat, ctx
from common import block_probe

ctx.prec = 320
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, nargs="+", default=[64])
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--L", type=int, default=64)
ap.add_argument("--rho", type=float, default=1.0)
ap.add_argument("--theta", type=float, default=1e-8)
ap.add_argument("--c", type=float, default=1 / 8)
ap.add_argument("--grid", type=int, default=401)
args = ap.parse_args()
STENCIL = [1, -4, 6, -4, 1]
TWO50 = arb(2) ** -50


def grid(W):
    return np.rint(W * 2.0**50) / 2.0**50


def to_arb(W):
    return arb_mat(fmpz_mat(np.rint(W * 2.0**50).astype(np.int64).tolist())) * TWO50


def mm(A, X):
    n, k = X.shape
    return np.array([e.mid() for e in (A * arb_mat(n, k, list(X.ravel()))).entries()],
                    dtype=object).reshape(A.nrows(), k)


def amap(f, X):
    """Elementwise map that drops ball radii (midpoint arithmetic at 320 bits; radii otherwise blow up)."""
    return np.array([f(x).mid() for x in X.ravel()], dtype=object).reshape(X.shape)


def mid(X):
    return amap(lambda x: x, X)


def phi(z):
    s = (z * z).sin()
    return s + z**4 * (-z * z).exp() if z > 0 else s


def dphi(z):
    d = 2 * z * (z * z).cos()
    return d + (4 * z**3 - 2 * z**5) * (-z * z).exp() if z > 0 else d


def colsum(X):
    return X.sum(0)


def weights(seed, j, n):
    rng = np.random.default_rng([seed, j])
    return grid(rng.standard_normal((n, n)) / np.sqrt(n)), grid(rng.standard_normal((n, n)) / np.sqrt(n))


def tofloat(X):
    return np.array([float(x.mid()) for x in X.ravel()]).reshape(X.shape)


def trial(n, seed):
    L, rho = args.L, arb(args.rho)
    c = arb(args.c)
    r = arb(n).sqrt()
    delta = args.theta / n
    prng = np.random.default_rng([seed, 10**6])
    v = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    ks = [arb(k) * arb(args.theta) / n for k in range(5)]
    h = np.array([[ks[k].cos() + v[i] * ks[k].sin() for k in range(5)] for i in range(n)], dtype=object)
    patches, caches, Ws = {}, [], []
    for j in range(L):
        Wa, Wb = weights(seed, j, n)
        if j == 1:
            hf = tofloat(h)
            e1 = h[:, 0] / r
            e1f = hf[:, 0] / math.sqrt(n)
            while True:
                g = prng.standard_normal(n) / np.sqrt(n)
                rest = g - e1f * (e1f @ g)
                al = [float((h[:, k] * e1).sum().mid()) for k in range(5)]
                be = [float(hf[:, k] @ rest) for k in range(5)]
                lo = (delta / 4 - be[4]) / al[4]
                hi = min((2 * delta - be[4]) / al[4], *[-be[k] / al[k] for k in range(4)])
                if hi <= lo:
                    continue
                Phi = lambda x: 0.5 * (1 + math.erf(x * math.sqrt(n / 2)))
                K = math.sqrt(n / (2 * math.pi)) * 1.75 * delta / 0.99
                if prng.random() > (Phi(hi) - Phi(lo)) / K:
                    continue
                t1 = prng.uniform(lo, hi)
                if prng.random() > math.exp(-n * t1 * t1 / 2):
                    continue
                Wa[0] = grid(t1 * e1f + rest)
                z0 = mm(to_arb(Wa[:1]), h)[0]
                if all(z0[k] < 0 for k in range(4)) and arb(delta) / 4 <= z0[4] <= 2 * arb(delta):
                    break
        Aa = to_arb(Wa)
        z = mm(Aa, h)
        resampled = 0
        while True:
            bad = [i for i in range(n) if not (j == 1 and i == 0)
                   and not (all(z[i, k] > 0 for k in range(5)) or all(z[i, k] < 0 for k in range(5)))]
            if not bad:
                break
            resampled += len(bad)
            for i in bad:
                Wa[i] = grid(prng.standard_normal(n) / np.sqrt(n))
                z[i] = mm(to_arb(Wa[i:i + 1]), h)[0]
        if resampled:
            Aa = to_arb(Wa)
        patches[j] = Wa if resampled or j == 1 else None
        Ab = to_arb(Wb)
        F = mm(Ab, amap(phi, z))
        s = np.array([(rho * rho + (F[:, k] * F[:, k]).sum() / n).sqrt() for k in range(5)], dtype=object)
        B = mid(F / s)
        y = mid(h + c * (B - h))
        yn = np.array([(y[:, k] * y[:, k]).sum().sqrt() for k in range(5)], dtype=object)
        caches.append((h, z, F, s, B, y, yn))
        Ws.append(Wa if j < 2 else None)
        h = mid(r * y / yn)
    p = prng.standard_normal(n) / np.sqrt(n)
    pa = np.array([arb(x) for x in p], dtype=object)
    gout = np.array([[pa[i]] * 5 for i in range(n)], dtype=object)
    ga = [None] * L
    for j in reversed(range(L)):
        Wa, Wb = weights(seed, j, n)
        if patches[j] is not None:
            Wa = patches[j]
        hh, z, F, s, B, y, yn = caches[j]
        yh = y / yn
        gy = r / yn * (gout - yh * colsum(yh * gout))
        ga[j] = c * gy * (B - hh)  # per-sample gate gradients (n x 5), a = 1 at init
        gB = c * gy
        gF = mid(gB / s - F * colsum(F * gB) / (n * s**3))
        gz = amap(dphi, z) * mm(to_arb(Wb.T), gF)
        gout = mid(gy - gB + mm(to_arb(Wa.T), gz))
    sten = [tofloat(sum(STENCIL[k] * ga[j][:, k] for k in range(5))) for j in range(L)]
    flat = [tofloat(sum(ga[j][:, k] for k in range(5))) for j in range(L)]
    hL = tofloat(h)
    gaps = [np.linalg.norm(hL[:, i] - hL[:, k]) for i in range(5) for k in range(i)]
    h0, z0, F0, s0, B0, y0, yn0 = (tofloat(x) if isinstance(x, np.ndarray) and x.ndim == 2 else x for x in caches[0])
    Q4, Q0 = B0[:, 4] - h0[:, 4], B0[:, 0] - h0[:, 0]
    Wa1 = Ws[1]
    _, Wb1 = weights(seed, 1, n)
    w = Wa1[0]
    h14 = tofloat(caches[1][0])[:, 4]
    target = np.sign(Q4 * (w - h14 * (h14 @ w) / n))
    lam_lip = min(gaps) / np.linalg.norm(p)
    variants = {"literal(lam=n^10,eps=1)": (sten, float(n) ** 10, 1.0),
                "lam=1e60(eps=1)": (sten, 1e60, 1.0), "eps=0(any lam)": (sten, 1.0, 0.0),
                "lipschitz-1(eps=1)": (sten, lam_lip, 1.0), "flat-control(eps=1)": (flat, 1.0, 1.0)}
    out = []
    cf, rhof = args.c, args.rho
    for name, (gs, lam, eps) in variants.items():
        da = [-cf * lam * g / (np.abs(lam * g) + eps) for g in gs]
        agree = np.mean(np.sign(gs[0]) == target)
        steer = (w @ (Q0 * da[0] / cf)) / math.sqrt(n)
        rows = []
        for u in np.linspace(0, 1, args.grid):
            h1 = np.ones(n) + cf * (1 + u * da[0]) * (B0[:, 0] - 1)
            h1 = math.sqrt(n) * h1 / np.linalg.norm(h1)
            rows.append(block_probe(h1, 1 + u * da[1], Wa1, Wb1, cf, rhof, "astra", 0) + (u,))
        zmax = max(abs(x[0]) for x in rows)
        zr, xi, M, Z, u = max(rows, key=lambda x: x[1])
        out.append((name, max(agree, 1 - agree), steer, zmax, zr, u, xi, cf * xi, (1 + M) ** 2 / L, Z))
    return min(gaps), out


print(f"# astra arb check: L={args.L} c={args.c} rho={args.rho} delta={args.theta}/n prec={ctx.prec}")
print("n seed variant signagree w.d0/r max|z_exc| z_exc(u*) u* xi_lb S_lb=c*xi V_lb Z_lb xi/sqrt(n) zmax/sqrt(n)")
for n in args.n:
    for seed in args.seeds:
        gap, out = trial(n, seed)
        for name, ag, st, zmax, zr, u, xi, S, V, Z in out:
            print(f"{n} {seed} {name} {ag:.4f} {st:+.4f} {zmax:.3f} {zr:+.3f} {u:.3f} {xi:.4f} {S:.4f} {V:.4f} "
                  f"{Z:.4f} {xi/math.sqrt(n):.4f} {zmax/math.sqrt(n):.4f}", flush=True)
