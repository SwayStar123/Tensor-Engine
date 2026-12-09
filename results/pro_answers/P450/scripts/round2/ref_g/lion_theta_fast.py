"""theta_n at large n via G's exact formula (a) (verified to 1e-15 against the dense run in lion_check.py brute):
sqrt(n) g2_a = -eta_V s_a H_n(rho_{n,a}); all finite-n scalars (chi0, chi1, c_n) exact. Usage: lion_theta_fast.py n seeds base"""
import sys, numpy as np
gam, lam, eta_V, eta_v, y, b1, b2 = 0.5, 0.2, 1.0, 0.5, 1.0, 0.9, 0.99
psi = lambda z: np.where(z > 0, z, lam * z); dpsi = lambda z: np.where(z > 0, 1.0, lam)
n, seeds, base = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
th = []
for sd in range(seeds):
    rng = np.random.default_rng(base + sd); z = rng.standard_normal((3, n))
    x1, x2, x3 = z[0], gam * z[0] + np.sqrt(1 - gam**2) * z[1], z[2]; v0 = rng.standard_normal(n)
    chi0 = v0 @ x1 / n - y; v1 = v0 - eta_v * np.sign(chi0 * x1 / n)
    g1 = -eta_V / n * np.sign(chi0 * v0) * (np.sign(x1) @ x2); chi1 = v1 @ (x2 + psi(g1)) / n - y
    gv0 = chi0 * x1 / n; gv1 = chi1 * (x2 + psi(g1)) / n
    v2 = v1 - eta_v * np.sign(b1 * (1 - b2) * gv0 + (1 - b1) * gv1)
    rho = (1 - b1) * chi1 * v1 * dpsi(g1) / (b1 * (1 - b2) * chi0 * lam * v0)
    s = np.sign(chi0 * v0); H = np.empty(n); base1 = np.sign(x1) @ x3
    for a0 in range(0, n, 1024):
        r = rho[a0:a0 + 1024, None]
        H[a0:a0 + 1024] = (base1 + np.sign(x1[None] + r * x2[None]) @ x3) / np.sqrt(n)
    g2 = -eta_V * s * H / np.sqrt(n)
    th.append(np.mean((v2 * dpsi(g2))**2))
th = np.array(th)
q = np.percentile(th, [5, 25, 50, 75, 95]); np.save(f"theta_n{n}_b{base}.npy", th)
print(f"n={n} seeds={seeds} base={base}: theta mean {th.mean():.4f} sd {th.std(ddof=1):.4f} q5/25/50/75/95 {np.round(q, 4)}", flush=True)
