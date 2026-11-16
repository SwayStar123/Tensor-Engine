"""Target 1: search for a negative j_ij = E[D Phi(G)]_{ij,ij} under independent entries (random variance arrays) and
Kronecker laws (V = a c^T), log10 V uniform over 12 decades, eps0 in {0, 1e-7, 1e-3} (eps = eps0 sqrt(tr Sigma)).
Pathwise estimator (J = E D Phi, valid for eps > 0 or d >= 2): central difference along E_ij, h = 1e-6 |G|. It keeps
resolution on tiny-variance entries, where the Stein score estimator does not. Prints the most negative z found; a
z < -5 confirmed by a rerun at 10x draws would refute target 1."""
import sys
import numpy as np
from ns import phi

rng = np.random.default_rng(2)


def j_entries(V, eps0, n, rng):
    m, k = V.shape
    eps = eps0 * np.sqrt(V.sum())
    g = rng.standard_normal((n, m, k)) * np.sqrt(V)
    h = 1e-6 * np.linalg.norm(g, axis=(1, 2))[:, None, None]
    out = np.empty((n, m, k))
    for i in range(m):
        for j in range(k):
            e = np.zeros((m, k))
            e[i, j] = 1
            out[:, i, j] = (phi(g + h * e, eps)[:, i, j] - phi(g - h * e, eps)[:, i, j]) / (2 * h[:, 0, 0])
    out *= np.sqrt(V.sum())                     # rms units
    return out.mean(0), out.std(0) / np.sqrt(n)


worst = []
for shape in ((2, 2), (2, 3), (3, 3), (2, 5), (4, 4), (3, 6), (6, 6)):
    for kind in ("indep", "kron"):
        trials = 60 if shape[0] * shape[1] <= 16 else 20
        for _ in range(trials):
            if kind == "indep":
                V = 10 ** rng.uniform(-12, 0, shape)
            else:
                V = np.outer(10 ** rng.uniform(-6, 0, shape[0]), 10 ** rng.uniform(-6, 0, shape[1]))
            for eps0 in (0.0, 1e-7, 1e-3):
                mean, se = j_entries(V, eps0, 4000, rng)
                z = mean / se
                i = np.unravel_index(z.argmin(), z.shape)
                worst.append((z[i], mean[i], se[i], shape, kind, eps0, V))
        best = min((w for w in worst if w[3] == shape and w[4] == kind), key=lambda w: w[0])
        print(f"{shape} {kind}: least z = {best[0]:+.1f} (j*rms = {best[1]:.4g} +- {best[2]:.2g}, eps0 = {best[5]:g}); "
              f"least j*rms over trials = {min(w[1] for w in worst if w[3] == shape and w[4] == kind):.4g}")
        sys.stdout.flush()
worst.sort(key=lambda w: w[0])
print("five least z:")
for z, m, s, shape, kind, eps0, V in worst[:5]:
    mean, se = j_entries(V, eps0, 40000, np.random.default_rng(99))
    print(f"  z={z:+.1f} {shape} {kind} eps0={eps0:g} -> rerun 10x: least j*rms {mean.min():.4g} (z {(mean / se).min():+.1f});"
          f" log10 V =\n{np.round(np.log10(V), 1)}")
