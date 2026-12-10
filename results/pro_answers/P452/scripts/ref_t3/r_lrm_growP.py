"""Referee check of T3 Thm 5.2 (LRM, one sign step on P positions, read at fresh xi').
Explicit W0 (n x n), explicit n x n sign update (no rank-one shortcut).  Incoherent labels y = s * xi_1 (s Rademacher):
mu = 0, Sigma_y = diag(3,1,1), Sigma_xi = I.  Read xi' = e1.  Theorem: rho_2 - sqrt(2/pi)|cos(m_P, xi')| -> 0, and
m_P / sqrt(P) ~ -Z + sqrt(P/n) zeta, Z ~ N(0, Sigma_y), zeta ~ N(0, I): crossover at P ~ n.
Also the coherent case y = xi_1 + noise (mu = e1): rho_2 -> sqrt(2/pi)|cos(mu, xi')| for read xi' = (e1+e2)/sqrt2.
"""
import numpy as np

c = np.sqrt(2 / np.pi)


def step(n, P, xr, coherent, rng):
    d = 3
    U = rng.standard_normal((n, d))
    W0 = rng.standard_normal((n, n)) / np.sqrt(n)
    v = rng.standard_normal(n)
    xi = rng.standard_normal((P, d))
    if coherent:
        y = xi[:, 0] + 0.5 * rng.standard_normal(P)
    else:
        y = rng.choice([-1.0, 1.0], P) * xi[:, 0]
    g = W0.T @ v
    f0 = (xi @ (U.T @ g)) / n
    chi = f0 - y
    mP = chi @ xi
    G = np.outer(v, U @ mP)                     # sum_u chi_u v_i x_j(xi_u)
    D = -np.sign(G) / n                          # t = 1 (rho is t-free)
    x = U @ xr
    rho = np.sqrt(np.mean((D @ x) ** 2)) / (n * np.sqrt(np.mean(D ** 2)) * np.sqrt(np.mean(x ** 2)))
    pred = c * abs(mP @ xr) / (np.linalg.norm(mP) * np.linalg.norm(xr))
    return rho, pred


def law(kappa, xr, N=400_000, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, 3)) * np.sqrt([3, 1, 1])
    zeta = rng.standard_normal((N, 3))
    W = -Z + kappa * zeta
    return c * np.abs(W @ xr) / (np.linalg.norm(W, axis=1) * np.linalg.norm(xr))


rng = np.random.default_rng(5)
n = 2000
e = np.eye(3)
for P in [20, 2000, 200_000]:
    r = np.array([step(n, P, e[0], False, rng) for _ in range(60)])
    L = law(np.sqrt(P / n), e[0])
    print(f"incoherent n={n} P={P}: max|rho - pred(m_P)| = {np.max(np.abs(r[:, 0] - r[:, 1])):.4f}; "
          f"mean rho = {r[:, 0].mean():.4f} +- {r[:, 0].std(ddof=1) / np.sqrt(60):.4f}; law(kappa=sqrt(P/n)) mean = {L.mean():.4f}; "
          f"c<1 law mean {law(0, e[0]).mean():.4f}, c>1 law mean {law(1e6, e[0]).mean():.4f}")
xr = (e[0] + e[1]) / np.sqrt(2)
for P in [2000, 200_000]:
    r = np.array([step(n, P, xr, True, rng) for _ in range(20)])
    print(f"coherent n={n} P={P}: mean rho = {r[:, 0].mean():.4f}, sd {r[:, 0].std(ddof=1):.4f}; "
          f"limit sqrt(2/pi)|cos(mu,xi')| = {c / np.sqrt(2):.4f}")
