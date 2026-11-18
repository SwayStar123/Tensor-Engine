"""Numerical check of astra's Theorem 2 (fourth-difference output-loss counterexample).

Deviations from the theorem, forced by floating point (reported in the verdict file):
rho = 1 (theorem: 1e9), delta = theta/n with theta = 0.5 (theorem: 2^-296/n), and the forward
event of Lemma 3 is imposed by exact conditional sampling (row-wise rejection) instead of waiting
for its ~1e-126 probability. Depth L = 64, c = 1/8, one Adam step, eta_W = 0, eta_a = c as in the theorem.
"""
import argparse
import numpy as np
from common import block_fwd, block_bwd, block_probe

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, nargs="+", default=[64, 256, 1024])
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--L", type=int, default=64)
ap.add_argument("--rho", type=float, default=1.0)
ap.add_argument("--theta", type=float, default=0.5)
ap.add_argument("--dtype", default="longdouble")
ap.add_argument("--grid", type=int, default=201)
args = ap.parse_args()
DT = np.dtype(args.dtype)
KIND = "astra"
STENCIL = np.array([1, -4, 6, -4, 1], dtype=float)


def weights(seed, j, n, patches):
    rng = np.random.default_rng([seed, j])
    Wa = rng.standard_normal((n, n)) / np.sqrt(n)
    Wb = rng.standard_normal((n, n)) / np.sqrt(n)
    for row, val in patches.get(j, {}).items():
        Wa[row] = val
    return Wa, Wb


def trial(n, seed):
    L, c, rho = args.L, 1 / 8, args.rho
    delta = args.theta / n
    v = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    ks = np.arange(5) * delta
    h = (np.outer(np.ones(n), np.cos(ks)) + np.outer(v, np.sin(ks))).astype(DT)
    ones = np.ones(n, dtype=DT)
    patches, caches, resampled = {}, [], 0
    prng = np.random.default_rng([seed, 10**6])
    for j in range(L):
        Wa, Wb = weights(seed, j, n, patches)
        patches[j] = {}
        if j == 1:  # exceptional row 0: negative on samples 0..3, z_4 in [delta/4, 2 delta]
            while True:
                C = prng.standard_normal((4096, n)) / np.sqrt(n)
                zc = (C.astype(DT) @ h)
                ok = np.all(zc[:, :4] < 0, 1) & (zc[:, 4] >= delta / 4) & (zc[:, 4] <= 2 * delta)
                if ok.any():
                    patches[j][0] = C[np.argmax(ok)]
                    Wa[0] = patches[j][0]
                    break
        while True:
            z = Wa.astype(DT) @ h
            bad = ~(np.all(z > 0, 1) | np.all(z < 0, 1))
            if j == 1:
                bad[0] = False
            idx = np.flatnonzero(bad)
            if idx.size == 0:
                break
            resampled += idx.size
            for i in idx:
                patches[j][i] = prng.standard_normal(n) / np.sqrt(n)
                Wa[i] = patches[j][i]
        h, cache = block_fwd(h, ones, Wa.astype(DT), Wb.astype(DT), DT.type(c), DT.type(rho), KIND)
        caches.append(cache)
    hL = h
    p = (np.random.default_rng([seed, 999]).standard_normal(n) / np.sqrt(n)).astype(DT)
    grads = {}
    for name, lam in (("stencil", STENCIL), ("flat", np.ones(5))):
        g = np.outer(p, lam.astype(DT))
        ga = [None] * L
        for j in reversed(range(L)):
            Wa, Wb = weights(seed, j, n, patches)
            g, ga[j] = block_bwd(g, ones, Wa.astype(DT), Wb.astype(DT), DT.type(c), DT.type(rho), KIND, caches[j])
        grads[name] = ga
    # geometry for diagnostics
    h0c, z0c, F0, s0, B0, y0, yn0 = caches[0]
    Q4 = (B0[:, 4] - h0c[:, 4]).astype(float)
    Q0 = (B0[:, 0] - h0c[:, 0]).astype(float)
    Wa1, Wb1 = weights(seed, 1, n, patches)
    w = Wa1[0]
    h14 = caches[1][0][:, 4].astype(float)
    pw = w - h14 * (h14 @ w) / n
    target = np.sign(Q4 * pw)
    gaps = [np.linalg.norm((hL[:, i] - hL[:, k]).astype(float)) for i in range(5) for k in range(i)]
    lam_lip = min(gaps) / float(np.linalg.norm(p.astype(float)))  # cotangent field 1-Lipschitz in h_L
    variants = {
        "astra(n^10,eps=1)": (grads["stencil"], float(n) ** 10, 1.0),
        "eps=0,any-scale": (grads["stencil"], 1.0, 0.0),
        "lipschitz-1(eps=1)": (grads["stencil"], lam_lip, 1.0),
        "flat-control(eps=1)": (grads["flat"], 1.0, 1.0),
    }
    H0 = np.ones(n)
    B00 = B0[:, 0].astype(float)
    out = []
    for vname, (ga, lam, eps) in variants.items():
        gs = [lam * gj.astype(float) for gj in ga]
        da = [-c * g / (np.abs(g) + eps) for g in gs]
        agree = np.mean(np.sign(gs[0]) == target)
        agree = max(agree, 1 - agree)
        d0 = Q0 * da[0] / c
        steer = (w @ d0) / np.sqrt(n)
        best = (-np.inf,)
        for u in np.linspace(0, 1, args.grid):
            h1 = H0 + c * (1 + u * da[0]) * (B00 - H0)
            h1 = np.sqrt(n) * h1 / np.linalg.norm(h1)
            zr, xi, M, Z = block_probe(h1, 1 + u * da[1], Wa1, Wb1, c, rho, KIND, 0)
            if xi > best[0]:
                best = (xi, M, Z, zr, u)
        xi, M, Z, zr, u = best
        out.append((vname, agree, steer, np.max(np.abs(da[0])), zr, u, xi, c * xi, (1 + M) ** 2 / L, Z))
    return resampled, out


print(f"# astra check: L={args.L} c=1/8 rho={args.rho} delta={args.theta}/n dtype={args.dtype}")
print("n seed variant signagree w.d0/r max|da0| z_exc u* xi_lb S_lb=c*xi V_lb Z_lb xi/sqrt(n)")
for n in args.n:
    for seed in range(args.trials):
        resampled, out = trial(n, seed)
        for vname, agree, steer, dmax, zr, u, xi, S, V, Z in out:
            print(f"{n} {seed} {vname} {agree:.4f} {steer:+.4f} {dmax:.3e} {zr:+.3f} {u:.3f} "
                  f"{xi:.4f} {S:.4f} {V:.4f} {Z:.4f} {xi/np.sqrt(n):.4f}", flush=True)
