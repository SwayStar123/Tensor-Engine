"""Low-rank laws without Monte Carlo. At eps = 0, for vec G = F w, w ~ N(0, I_k): G = |w| F w_hat with |w| independent
of w_hat, and D Phi(c G) = D Phi(G) / c, so J = nu_k E_{w_hat}[D Phi(F w_hat)], nu_k = E[1/chi_k]. For k = 2 the
average is a periodic 1-D integral (trapezoid, exponentially convergent; two grids must agree). For k = 1, J on the
complement of A = F diverges like log(1/delta) times sym D Phi(A_hat) restricted to A-perp: its least eigenvalue at
random A_hat (full rank) is printed; negative means every near-rank-one law along A is indefinite at small delta.
Also re-reads the k = 2 law at delta > 0 (F F^T + delta I, Stein Monte Carlo, small shape) to show the sign survives."""
import numpy as np
from math import gamma, sqrt, pi
from ns import phi, stein_j

rng = np.random.default_rng(12)


def dphi_sym(points, shape, h=1e-6):
    """sym D Phi at each point (P, m, n): (P, d, d)."""
    P = len(points)
    d = shape[0] * shape[1]
    J = np.empty((P, d, d))
    for k in range(d):
        e = np.zeros(d)
        e[k] = h
        e = e.reshape(shape)
        J[:, :, k] = ((phi(points + e) - phi(points - e)) / (2 * h)).reshape(P, d)
    return (J + np.swapaxes(J, 1, 2)) / 2


def rank2(F, shape, grid):
    th = 2 * pi * np.arange(grid) / grid
    pts = (np.stack([np.cos(th), np.sin(th)], 1) @ F.T).reshape(grid, *shape)
    nu2 = sqrt(pi / 2)
    out = np.zeros((F.shape[0],) * 2)
    for chunk in np.array_split(np.arange(grid), max(1, grid // 256)):
        out += dphi_sym(pts[chunk], shape).sum(0)
    return nu2 * out / grid


for shape in ((2, 2), (4, 4), (8, 8), (16, 16)):
    d = shape[0] * shape[1]
    lows = []
    for trial in range(4):
        F = rng.standard_normal((d, 2)) / sqrt(2)
        S = (F ** 2).sum()
        l1, l2 = (np.linalg.eigvalsh(rank2(F, shape, n))[0] * sqrt(S) for n in (4096, 8192))
        assert abs(l1 - l2) < 1e-3 * max(1, abs(l2)), f"quadrature not converged: {l1} vs {l2}"
        lows.append(l2)
    print(f"rank-2 random F at {shape}, eps=0: least eig*rms per trial {np.round(lows, 3)}", flush=True)

for shape in ((2, 2), (4, 4), (8, 8), (16, 16)):
    d = shape[0] * shape[1]
    lows = []
    for trial in range(6):
        a = rng.standard_normal(shape)
        a /= np.linalg.norm(a)
        Js = dphi_sym(a[None], shape)[0]
        Q, _ = np.linalg.qr(np.column_stack([a.ravel(), np.eye(d)[:, :d - 1]]))
        lows.append(np.linalg.eigvalsh(Q[:, 1:].T @ Js @ Q[:, 1:])[0])
    print(f"rank-1 direction A random at {shape}: least eig of sym D Phi(A_hat) on A-perp {np.round(lows, 2)}",
          flush=True)

F = rng.standard_normal((4, 2)) / sqrt(2)
J0 = rank2(F, (2, 2), 8192)
v = np.linalg.eigh(J0)[1][:, 0]
for delta in (1e-2, 1e-3, 1e-4):
    Sig = F @ F.T + delta * np.eye(4)
    J, se = stein_j(np.linalg.cholesky(Sig), (2, 2), 1_000_000, rng=rng)
    print(f"2x2 rank-2 + {delta:g} I: <v, J v>*rms = {v @ J @ v * sqrt(np.trace(Sig)):+.3f} (limit "
          f"{v @ J0 @ v * sqrt(np.trace(Sig)):+.3f}); least eig {np.linalg.eigvalsh(J)[0] * sqrt(np.trace(Sig)):+.3f}",
          flush=True)
