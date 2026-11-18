"""Numerical check of sol's Theorem 2 (initialisation-dependent frozen readout, phi = sin(x^2)).

Single input h_0 = 1, one Adam step (eps_A = 1, eta_a = c, eta_W = 0), readout f(y) = <g, y - h_L^0> with
g = -(r/(c sigma_0)) (A^*)^{-1} P_* W_{a,1}^* e_1 built from the initialisation, loss 2 + arctan. The suffix
transport A is formed explicitly, so depth is kept small (L blocks, c given separately; theorem: c = L^{-1/2}
below an n-independent but tiny threshold). rho = 1. Float64 (no cancellation is involved).
"""
import argparse
import numpy as np
from common import block_fwd, block_bwd, block_probe, dact

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, nargs="+", default=[64, 256, 1024, 2048])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--L", type=int, default=4)
ap.add_argument("--c", type=float, default=1 / 8)
ap.add_argument("--grid", type=int, default=401)
args = ap.parse_args()
KIND, RHO = "sin", 1.0


def jac(h, Wa, Wb, c):
    n = h.size
    z = Wa @ h
    F = Wb @ np.sin(z * z)
    s = np.sqrt(RHO**2 + F @ F / n)
    JB = (Wb * dact(z, KIND)) @ Wa / s
    JB -= np.outer(F, F @ JB) / (n * s * s)
    y = h + c * (F / s - h)
    yn = np.linalg.norm(y)
    yh = y / yn
    M = (1 - c) * np.eye(n) + c * JB
    return np.sqrt(n) / yn * (M - np.outer(yh, yh @ M))


def trial(n, seed):
    L, c = args.L, args.c
    r = np.sqrt(n)
    rng = np.random.default_rng([seed, n])
    Ws = [(rng.standard_normal((n, n)) / r, rng.standard_normal((n, n)) / r) for _ in range(L)]
    h, caches = np.ones((n, 1)), []
    for Wa, Wb in Ws:
        h, cache = block_fwd(h, np.ones(n), Wa, Wb, c, RHO, KIND)
        caches.append(cache)
    hL = h[:, 0]
    h1 = caches[1][0][:, 0]
    A = np.eye(n)
    for j in range(1, L):
        A = jac(caches[j][0][:, 0], *Ws[j], c) @ A
    q1, qL = h1 / r, hL / r
    A_ext = A @ (np.eye(n) - np.outer(q1, q1)) + np.outer(qL, q1)
    _, _, _, _, B0, y0, yn0 = caches[0]
    Q, X = B0[:, 0] - 1, y0[:, 0]
    sigma0 = r / np.linalg.norm(X)
    w = Ws[1][0][0]
    Pw = w - q1 * (q1 @ w)
    g = np.linalg.solve(A_ext.T, -(r / (c * sigma0)) * Pw)
    gout, ga = g[:, None], [None] * L
    for j in reversed(range(L)):
        gout, ga[j] = block_bwd(gout, np.ones(n), *Ws[j], c, RHO, KIND, caches[j])
    err = np.linalg.norm(ga[0] + r * Q * Pw) / np.linalg.norm(r * Q * Pw)
    da = [-c * gj / (np.abs(gj) + 1.0) for gj in ga]
    steer = w @ (Q * da[0] / c) / r
    rows = []
    for u in np.linspace(0, 1, args.grid):
        hu = 1 + c * (1 + u * da[0]) * Q
        hu = r * hu / np.linalg.norm(hu)
        rows.append(block_probe(hu, 1 + u * da[1], *Ws[1], c, RHO, KIND, 0) + (u,))
    zmax = max(abs(x[0]) for x in rows)
    zr, xi, M, Z, u = max(rows, key=lambda x: x[1])
    base = block_probe(h1, np.ones(n), *Ws[1], c, RHO, KIND, 0)
    return err, steer, zmax, zr, u, xi, c * xi, (1 + M) ** 2 / L, Z, base[1], np.linalg.norm(g)


print(f"# sol check: L={args.L} c={args.c} rho={RHO} eps_A=1 phi=sin(x^2) input=1 (gamma=p/24=0.0132)")
print("n seed relerr(eq.3) w.d/r max|z| z(u*) u* xi_lb S_lb V_lb Z_lb xi_init |g_readout| xi/sqrt(n) zmax/sqrt(n)")
for n in args.n:
    for seed in args.seeds:
        err, st, zmax, zr, u, xi, S, V, Z, xi0, gn = trial(n, seed)
        print(f"{n} {seed} {err:.1e} {st:+.4f} {zmax:.3f} {zr:+.3f} {u:.3f} {xi:.4f} {S:.4f} {V:.4f} {Z:.4f} "
              f"{xi0:.4f} {gn:.3e} {xi/np.sqrt(n):.4f} {zmax/np.sqrt(n):.4f}", flush=True)
