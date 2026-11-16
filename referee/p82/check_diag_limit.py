"""Target 1 probe: the independent-entry law V_ii = 1, V_ij = delta (i != j) on n x n, delta -> 0. The law tends to
G = diag(z), z ~ N(0, I_n), and the off-diagonal susceptibility j_12 = E[D Phi(G)]_{12,12} tends to
E[(x1 q(x1) - x2 q(x2)) / ((x1^2 - x2^2) (R + eps))], x_i = |z_i| / (R + eps), R = |z| (odd spectral map on a diagonal
matrix; the normalisation's derivative has no off-diagonal part). Printed in rms units (times sqrt(tr Sigma) = sqrt n).
A negative value refutes target 1 for independent entries (and is confirmed at finite delta by check_indep_finite.py)."""
import sys
import numpy as np
from ns import q, dq

rng = np.random.default_rng(1)
N = 400_000
rows = []
for n in (2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
    for eps0 in (0.0, 1e-7, 1e-3):
        vals = []
        for _ in range(max(1, N * 2 // max(n, 2) // 50_000 + 1) if n > 64 else 8):
            k = 50_000 if n <= 1024 else 5_000
            z = rng.standard_normal((k, n))
            r = np.linalg.norm(z, axis=1)
            L = r + eps0 * np.sqrt(n)
            x1, x2 = abs(z[:, 0]) / L, abs(z[:, 1]) / L
            num = x1 * q(x1) - x2 * q(x2)
            den = x1 ** 2 - x2 ** 2
            close = abs(den) < 1e-12
            dd = np.where(close, (q(x1) + x1 * dq(x1)) / (2 * np.maximum(x1, 1e-300)), num / np.where(close, 1, den))
            vals.append(dd / L * np.sqrt(n))
        v = np.concatenate(vals)
        m, se = v.mean(), v.std() / np.sqrt(len(v))
        rows.append((n, eps0, m, se))
        print(f"n={n:5d} eps0={eps0:g}: j12*rms = {m:+.4f} +- {se:.4f} (z = {m / se:+.1f}, {len(v)} draws)")
        sys.stdout.flush()
