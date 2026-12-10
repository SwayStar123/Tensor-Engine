"""T4a numerical check: trained CLT after one entrywise (Adam step-1 / sign) update of a hidden matrix.

Model: frozen Gaussian features x_1, x_2 in R^n (rows ~ N(0, C), C = [[1, c], [c, 1]]), hidden W iid N(0, 1/n),
frozen readout v ~ N(0, 1), f_u = (1/n) <v, tanh(W x_u)>, loss sum_u (f_u - y_u)^2 / 2, B = 2.
One entrywise step W1 = W - (eta/n) Q(G), G_ij = sum_u chi_u v_i tanh'(h_ui) x_uj, Q(g) = g/(|g| + eps)
(bias-corrected Adam at step 1 with relative eps; eps = 0 is sign). Statistic f1 = (1/n) <v, tanh(W1 x_1)>.
Theory: Var sqrt(n)(f1 - f1_lim) = Var IF (Theorem A for eps > 0, Theorem B for eps = 0), IF from the influence
recursion with the two-point (Outer) term k1. Also prints the variance with k1 dropped.
Usage: python3 clt_outer.py [n ...]   (seeds fixed below)
"""
import sys
import numpy as np

C12, Y, ETA = 0.5, np.array([1.0, -0.5]), 1.0
CM = np.array([[1.0, C12], [C12, 1.0]])
EPS_LIST = [0.5, 0.0]


def dtanh(h):
    return 1.0 - np.tanh(h) ** 2


def m_tau(tau, eps):
    """E[g Q(g)] for g ~ N(0, tau^2)."""
    if eps == 0.0:
        return tau * np.sqrt(2 / np.pi)
    z, w = np.polynomial.legendre.leggauss(400)
    z = 6.0 * (z + 1) + 0.0  # [0, 12]
    w = 6.0 * w * np.exp(-z ** 2 / 2) * 2 / np.sqrt(2 * np.pi)
    out = np.empty_like(tau)
    for s in range(0, tau.size, 20000):
        t = tau[s:s + 20000, None]
        out[s:s + 20000] = ((t * z) ** 2 / (t * z + eps) * w).sum(1)
    return out


def psi_pop(rho, eps):
    """Psi(rho) = E_sigma[Q(<rho, sigma>) sigma_1], sigma ~ N(0, CM)."""
    crho = rho @ CM
    tau = np.sqrt((crho * rho).sum(1))
    return crho[:, 0] * m_tau(tau, eps) / tau ** 2


def rows(e1, e2, v, th):
    q11, q12, q22, f01, f02 = th
    h1 = np.sqrt(q11) * e1
    h2 = q12 / np.sqrt(q11) * e1 + np.sqrt(q22 - q12 ** 2 / q11) * e2
    chi = np.array([f01, f02]) - Y
    rho = np.stack([chi[0] * v * dtanh(h1), chi[1] * v * dtanh(h2)], 1)
    return h1, h2, rho


TH0 = np.array([1.0, C12, 1.0, 0.0, 0.0])


def pop_H(th, eps, e1, e2, v):
    h1, _, rho = rows(e1, e2, v, th)
    return v * np.tanh(h1 - ETA * psi_pop(rho, eps))


def theory(eps, rng, N=4000):
    M = 2_000_000
    e1, e2, v = rng.standard_normal((3, M))
    H0 = pop_H(TH0, eps, e1, e2, v)
    f1lim = H0.mean()
    J = np.zeros(5)
    for l in range(5):
        d = np.zeros(5)
        d[l] = 1e-3
        J[l] = (pop_H(TH0 + d, eps, e1, e2, v).mean() - pop_H(TH0 - d, eps, e1, e2, v).mean()) / 2e-3
    # outer sample omega_0 = (x1, x2, v, e1, e2); IF on it
    L = np.linalg.cholesky(CM)
    x0 = rng.standard_normal((N, 2)) @ L.T
    v0, a0, b0 = rng.standard_normal((3, N))
    h10, h20, rho0 = rows(a0, b0, v0, TH0)
    H_0 = v0 * np.tanh(h10 - ETA * psi_pop(rho0, eps))
    IFth = np.stack([x0[:, 0] ** 2 - 1, x0[:, 0] * x0[:, 1] - C12, x0[:, 1] ** 2 - 1,
                     v0 * np.tanh(h10), v0 * np.tanh(h20)], 1)
    # k1(omega_0) = E_omega[ -eta v tanh'(h1 - eta Psi) (Q(<rho, x0>) x0_1 - Psi(rho)) ]
    Mi = 200_000
    e1i, e2i, vi = rng.standard_normal((3, Mi))
    h1i, _, rhoi = rows(e1i, e2i, vi, TH0)
    psii = psi_pop(rhoi, eps)
    ai = -ETA * vi * dtanh(h1i - ETA * psii)
    k1 = np.empty(N)
    for s in range(N):
        g = rhoi @ x0[s]
        q = np.sign(g) if eps == 0 else g / (np.abs(g) + eps)
        k1[s] = np.mean(ai * (q * x0[s, 0] - psii))
    IF0 = H_0 - f1lim + IFth @ J
    return f1lim, J, (IF0 + k1).var(), IF0.var(), k1.var()


def executed(n, reps, rng):
    L = np.linalg.cholesky(CM)
    out = {eps: np.empty(reps) for eps in EPS_LIST}
    for r in range(reps):
        x = rng.standard_normal((n, 2)) @ L.T
        v = rng.standard_normal(n)
        W = rng.standard_normal((n, n)) / np.sqrt(n)
        h = W @ x
        f0 = (v[:, None] * np.tanh(h)).mean(0)
        chi = f0 - Y
        R = chi[None, :] * v[:, None] * dtanh(h)
        G = R @ x.T
        for eps in EPS_LIST:
            Q = np.sign(G) if eps == 0 else G / (np.abs(G) + eps)
            h1 = h[:, 0] - ETA * (Q @ x[:, 0]) / n
            out[eps][r] = np.mean(v * np.tanh(h1))
    return out


if __name__ == "__main__":
    import os
    N = int(os.environ.get("T4A_N", "4000"))
    reps_env = os.environ.get("T4A_REPS")
    rng = np.random.default_rng(int(os.environ.get("T4A_SEED", "20261210")))
    th = {eps: theory(eps, rng, N) for eps in EPS_LIST}
    for eps in EPS_LIST:
        f1lim, J, var, var_nok1, vk1 = th[eps]
        print(f"eps={eps}: f1_lim={f1lim:.5f} J={np.round(J, 4)} Var IF={var:.4f} "
              f"(without k1: {var_nok1:.4f}; Var k1 alone {vk1:.4f})")
    for n, reps in [(int(a), int(reps_env) if reps_env else (2000 if int(a) <= 500 else 1000))
                    for a in (sys.argv[1:] or ["300", "800"])]:
        res = executed(n, reps, np.random.default_rng(1000 + n))
        for eps in EPS_LIST:
            z = np.sqrt(n) * (res[eps] - th[eps][0])
            print(f"n={n} reps={reps} eps={eps}: mean={z.mean():+.4f} (se {z.std() / np.sqrt(reps):.4f}) "
                  f"var={z.var():.4f} (se {z.var() * np.sqrt(2 / reps):.4f})")
