"""Rank-deficient laws (the engine's surrogate: `mean_susceptibility` reads J under the sample covariance of B = 32
minibatch gradients, rank <= 31). J = E D Phi(G) on every direction (central differences on the E_ij basis,
symmetrised), least eigenvalue in rms units with a split-half spread.
(a) random rank-k factors (columns iid Gaussian matrices), k in {2, 8, 31}, at 8x8 and 16x16 (the surrogate's case);
(b) structured: the identity line at 16x16 (q'(1/4) < 0) and the 4-dim quaternion subspace at 4x4 (every nonzero element
    a scaled orthogonal matrix, q'(1/2) < 0), each + delta I: the Theorem 9 mechanism at other shapes. Predicted limit
    on the complement: E[1/R] times the ray average of D Phi(A_hat); negative here."""
import numpy as np
from ns import phi, dq

rng = np.random.default_rng(10)


def sym_j(factor, shape, eps0, N=4000):
    d = factor.shape[0]
    S = (factor ** 2).sum()
    eps = eps0 * np.sqrt(S)
    g = (rng.standard_normal((N, factor.shape[1])) @ factor.T).reshape(N, *shape)
    h = 1e-6 * np.linalg.norm(g, axis=(1, 2))[:, None, None]
    J = np.empty((2, d, d))
    for k in range(d):
        e = np.zeros(d)
        e[k] = 1
        e = e.reshape(shape)
        col = ((phi(g + h * e, eps) - phi(g - h * e, eps)) / (2 * h)).reshape(N, d)
        J[0, :, k], J[1, :, k] = col[: N // 2].mean(0), col[N // 2:].mean(0)
    J *= np.sqrt(S)
    lo = [np.linalg.eigvalsh((x + x.T) / 2)[0] for x in (J.mean(0), J[0], J[1])]
    return lo


print("(a) random rank-k laws")
for shape in ((8, 8), (16, 16)):
    d = shape[0] * shape[1]
    for k in (2, 8, 31):
        for eps0 in (0.0, 1e-7):
            lo = sym_j(rng.standard_normal((d, k)) / np.sqrt(k), shape, eps0)
            print(f"  {shape} rank {k} eps0={eps0:g}: least eig*rms {lo[0]:+.3f} (halves {lo[1]:+.3f}, {lo[2]:+.3f})",
                  flush=True)

print("(b) structured near-degenerate laws")
I16 = np.eye(16).ravel() / 4
for delta in (1e-2, 1e-4):
    Sig = np.outer(I16, I16) + delta * np.eye(256)
    lo = sym_j(np.linalg.cholesky(Sig), (16, 16), 0.0)
    print(f"  16x16 identity line + {delta:g} I: least eig*rms {lo[0]:+.3f} (halves {lo[1]:+.3f}, {lo[2]:+.3f}); "
          f"q'(1/4) = {dq(np.array(0.25)):.3f}", flush=True)
one, i, j, k = np.eye(4)


def left(x):          # matrix of y -> x y on quaternions (1, i, j, k)
    a, b, c, d = x
    return np.array([[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]])


Lq = np.stack([left(x).ravel() / 2 for x in (one, i, j, k)])      # orthonormal in Frobenius
X = rng.standard_normal(4)
assert np.allclose(left(X).T @ left(X), (X @ X) * np.eye(4))
for delta in (1e-1, 1e-2, 1e-3):
    Sig = Lq.T @ Lq + delta * np.eye(16)
    lo = sym_j(np.linalg.cholesky(Sig), (4, 4), 0.0, N=40000)
    print(f"  4x4 quaternion subspace + {delta:g} I (kappa {(1 + delta) / delta:.0f}): least eig*rms {lo[0]:+.3f} "
          f"(halves {lo[1]:+.3f}, {lo[2]:+.3f}); q'(1/2) = {dq(np.array(0.5)):.3f}", flush=True)
