"""T3 item 6: H_sym scalar gate under fresh batches (in-law cell whose atom is created by fresh data).

Frozen: U, Vf (n x d, iid N(0,1)), R (n, N(0,1), H_sym readout).  x(xi) = U xi, u(xi) = relu(Vf xi).
Trained by sign descent (lr t): alpha (scalar, 0), c (vector, 0).  y = x + alpha u + c, f = <R, y>/n, labels 1.
g_alpha = chi <R, u(xi)>/n (CLT scale), g_c = chi R.  Statistic at step 3, read on xi3:
S = <D3y(xi3), u(xi3) - mean>, D3y = alpha_2 u(xi3) + c_2.
Prediction (t < 1.25, both chi < 0): alpha_2 = -t(s1 + s2), s_m = -sign zeta_m, zeta_m = <R, u(xi_m)>/sqrt n;
(zeta_1, zeta_2) -> N(0, K_u); P(alpha_2 = 0) -> arccos(r12)/pi, r12 = K_u(xi1,xi2)/sqrt(K_u(xi1,xi1)K_u(xi2,xi2));
rho_3 -> 0 on {alpha_2 = 0}, nonzero off it.  xi1 = e1, xi2 = e2: r12 = 1/pi, P = 0.39688.  Fixed batch: P = 0.
"""
import numpy as np


def run(n, xis, xr, t, seed):
    rng = np.random.default_rng(seed)
    d = len(xr)
    U, Vf, R = rng.standard_normal((n, d)), rng.standard_normal((n, d)), rng.standard_normal(n)
    alpha, c = 0.0, np.zeros(n)
    for xi in xis:
        u = np.maximum(Vf @ xi, 0)
        y = U @ xi + alpha * u + c
        chi = R @ y / n - 1.0
        alpha, c = alpha - t * np.sign(chi * (R @ u) / n), c - t * np.sign(chi * R)
    u3 = np.maximum(Vf @ xr, 0)
    D = alpha * u3 + c
    a = u3 - u3.mean()
    return alpha, (D @ a / n) / (np.sqrt((D ** 2).mean()) * np.sqrt((a ** 2).mean()))


if __name__ == "__main__":
    e = np.eye(3)
    xr = np.array([0.6, 0.6, 0.53])
    r12 = 1 / np.pi
    print(f"prediction P(alpha_2 = 0) = arccos(r12)/pi = {np.arccos(r12) / np.pi:.5f}")
    for mode, xis in [("FB", [e[0], e[1]]), ("fixed", [e[0], e[0]])]:
        res = [run(20_000, xis, xr, 0.3, s) for s in range(400)]
        z = np.array([abs(a) < 1e-12 for a, _ in res])
        rho = np.array([r for _, r in res])
        print(f"{mode:5s}: P(alpha_2 = 0) = {z.mean():.4f} (400 seeds, n = 2e4, t = 0.3); "
              f"max|rho_3| on it = {np.abs(rho[z]).max() if z.any() else float('nan'):.4f}; "
              f"min|rho_3| off it = {np.abs(rho[~z]).min():.4f}")
