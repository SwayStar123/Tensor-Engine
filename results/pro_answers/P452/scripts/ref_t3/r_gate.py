"""Referee check of the FB-gate (T3 Ex 6.3) and Sheppard's orthant formula.

Own simulation (fresh seeds, different read input, two input pairs): P(alpha_2 = 0) vs arccos(r12)/pi.
"""
import numpy as np

rng = np.random.default_rng(11)
X = rng.standard_normal((2_000_000, 2))
for r in [1 / np.pi, 0.5, -0.3]:
    Y = r * X[:, 0] + np.sqrt(1 - r * r) * X[:, 1]
    print(f"Sheppard r={r:+.4f}: MC P(XY<0) = {np.mean(X[:, 0] * Y < 0):.4f}, arccos(r)/pi = {np.arccos(r) / np.pi:.4f}")


def run(n, xis, xr, t, seed):
    rng = np.random.default_rng(seed)
    d = len(xr)
    U, Vf, R = rng.standard_normal((n, d)), rng.standard_normal((n, d)), rng.standard_normal(n)
    al, c = 0.0, np.zeros(n)
    for xi in xis:
        u = np.maximum(Vf @ xi, 0)
        chi = R @ (U @ xi + al * u + c) / n - 1.0
        al, c = al - t * np.sign(chi * (R @ u) / n), c - t * np.sign(chi * R)
    u3 = np.maximum(Vf @ xr, 0)
    D = al * u3 + c
    a = u3 - u3.mean()
    return al, (D @ a / n) / (np.sqrt(np.mean(D ** 2)) * np.sqrt(np.mean(a ** 2)))


def relu_kernel(x, y):
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    th = np.arccos(np.clip(x @ y / (nx * ny), -1, 1))
    return nx * ny * (np.sin(th) + (np.pi - th) * np.cos(th)) / (2 * np.pi)


e = np.eye(3)
xr = np.array([0.2, -0.7, 0.4])
for xis in [[e[0], e[1]], [e[0], np.array([0.6, 0.8, 0.0])], [e[0], np.array([-0.8, 0.6, 0.0])]]:
    r12 = relu_kernel(*xis) / np.sqrt(relu_kernel(xis[0], xis[0]) * relu_kernel(xis[1], xis[1]))
    res = [run(10_000, xis, xr, 0.3, 9000 + s) for s in range(1000)]
    z = np.array([abs(a) < 1e-12 for a, _ in res])
    rho = np.array([r for _, r in res])
    print(f"xi2={xis[1]}: r12={r12:.4f}, pred {np.arccos(r12) / np.pi:.4f}, observed {z.mean():.4f} "
          f"(+-{np.sqrt(z.mean() * (1 - z.mean()) / 1000):.4f}); max|rho3| on = {np.abs(rho[z]).max():.4f}, min off = {np.abs(rho[~z]).min():.4f}")
