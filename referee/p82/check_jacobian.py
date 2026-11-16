"""Target 4 / Theorem 3 and (3.3): the symmetric Jacobian of Phi_eps in singular coordinates against central
differences through the executed iteration; the positive-damping PSD criterion alpha (1 + sqrt(mu nu)) <= 2; D Phi_eps(0)
= a^5 / eps; the rank-one PSD claim at eps = 0; and the f = t^3, G = diag(1, 0) correction."""
import numpy as np
from ns import A, q, dq, phi

rng = np.random.default_rng(4)


def fd_jacobian(g, eps, fn=lambda x, e: phi(x[None], e)[0], h=1e-6):
    m, n = g.shape
    J = np.zeros((m * n, m * n))
    for k in range(m * n):
        e = np.zeros(m * n)
        e[k] = h
        e = e.reshape(m, n)
        J[:, k] = ((fn(g + e, eps) - fn(g - e, eps)) / (2 * h)).ravel()
    return J


def predicted(g, eps, f=q, df=dq):
    """The answer's table, assembled in physical coordinates (m <= n)."""
    m, n = g.shape
    U, s, Vt = np.linalg.svd(g)
    R = np.linalg.norm(s)
    L = R + eps
    alpha, u = R / L, s / R
    t = s / L
    D = np.diag(df(t))
    blocks = {}
    diag = (D - alpha / 2 * (D @ np.outer(u, u) + np.outer(u, u) @ D)) / L
    M = np.zeros((m * n, m * n))
    E = lambda i, j: np.outer(U[:, i], Vt[j])          # U E_ij V^T

    def add(c, X):
        x = X.ravel() / np.linalg.norm(X)
        M[:] += c * np.outer(x, x)
    w, Q = np.linalg.eigh(diag)
    for k in range(m):
        add(w[k], sum(Q[i, k] * E(i, i) for i in range(m)))
    for i in range(m):
        for j in range(i + 1, m):
            dm = (f(t[i]) - f(t[j])) / (t[i] - t[j])
            dp = (f(t[i]) + f(t[j])) / (t[i] + t[j])
            add(dm / L, E(i, j) + E(j, i))
            add(dp / L, E(i, j) - E(j, i))
        for j in range(m, n):
            add(f(t[i]) / t[i] / L, E(i, j))
    return M


for shape in ((2, 2), (3, 3), (3, 5)):
    for eps in (0.0, 0.3):
        g = rng.standard_normal(shape)
        Jfd = fd_jacobian(g, eps)
        S = (Jfd + Jfd.T) / 2
        P = predicted(g, eps)
        err = abs(S - P).max() / abs(P).max()
        print(f"Theorem 3 at {shape}, eps={eps}: max rel. deviation {err:.1e}; eig(sym DPhi) "
              f"{np.round(np.linalg.eigvalsh(S), 3)}")
        assert err < 1e-5
# (3.3): diagonal block PSD iff alpha (1 + sqrt(mu nu)) <= 2, positive d_i
agree = 0
for _ in range(20000):
    h = rng.integers(2, 6)
    u = abs(rng.standard_normal(h))
    u /= np.linalg.norm(u)
    d = np.exp(rng.normal(0, 1.5, h))
    alpha = rng.uniform(0, 1)
    blk = np.diag(d) - alpha / 2 * (np.outer(d * u, u) + np.outer(u, d * u))
    psd = np.linalg.eigvalsh(blk)[0] >= -1e-12
    crit = alpha * (1 + np.sqrt((u ** 2 * d).sum() * (u ** 2 / d).sum())) <= 2
    agree += psd == crit
print(f"(3.3) criterion agrees with eigvalsh on {agree}/20000 random cases")
assert agree == 20000
eps = 0.5
J0 = fd_jacobian(np.zeros((2, 3)), eps, h=1e-7)
print(f"D Phi_eps(0) = a^5/eps I: max deviation {abs(J0 - A ** 5 / eps * np.eye(6)).max():.2e}")
assert abs(J0 - A ** 5 / eps * np.eye(6)).max() < 1e-3
for shape in ((2, 2), (3, 4)):
    g = np.outer(rng.standard_normal(shape[0]), rng.standard_normal(shape[1]))
    Jfd = fd_jacobian(g, 0.0)
    lo = np.linalg.eigvalsh((Jfd + Jfd.T) / 2)[0] * np.linalg.norm(g)
    print(f"rank-one {shape} at eps=0: least eig of sym DPhi (times R) = {lo:.2e}")
    assert lo > -1e-5
cube = lambda x, e: (lambda U, s, Vt: U @ np.diag(s ** 3) @ Vt)(*np.linalg.svd(x / np.linalg.norm(x)))
Jc = fd_jacobian(np.diag([1.0, 0.0]), 0.0, cube)
print("f = t^3 at diag(1, 0): eig sym J =", np.round(np.linalg.eigvalsh((Jc + Jc.T) / 2), 6))
assert np.linalg.eigvalsh((Jc + Jc.T) / 2)[0] > -1e-6
print("jacobian checks: all passed")
