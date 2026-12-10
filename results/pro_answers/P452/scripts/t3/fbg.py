"""T3 items 2/6: Program FB-G (continuous data; sign-arithmetic atom created by fresh batches).

Frozen: U (n x d, iid N(0,1)), w (n, iid N(0,1)), u := R0 + w.  Trained by sign descent, lr t, eta_hat = 1:
R (readout, init N(0,1)), alpha (scalar, init 0), c (vector bias, init 0).
y(xi) = U xi + alpha u + c,  f = <R, y>/n,  loss (f - lab)^2/2, chi = f - lab.
Normalised gradients: g_R = chi y, g_c = chi R, g_alpha = chi <R, u>/n.
Statistic at step 3 (reads theta_2): S = <D3y, w - wbar>, D3y = alpha_2 u + c_2 (input-free).
Data: xi ~ N(0, I_d), lab ~ N(0, 1) independent.  FB: fresh (xi, lab) each step; FBX: one batch reused.
Prediction: rho_3 -> 0 on E = {sigma_2 = -sigma_1} (sigma_m = sign chi_m), P(E) -> 1/2 under FB as t -> 0,
P(E) = P(|lab| < t A) = O(t) under fixed batch; rho_3 -> -2 t sigma_1 / rms(D3y) != 0 off E.
"""
import numpy as np


def run(n, d, t, data, seed):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, d))
    w = rng.standard_normal(n)
    R = rng.standard_normal(n)
    u = R + w
    alpha, c = 0.0, np.zeros(n)
    sig = []
    for xi, lab in data[:2]:
        y = U @ xi + alpha * u + c
        chi = R @ y / n - lab
        gR, gc, ga = chi * y, chi * R, chi * (R @ u) / n
        R, c, alpha = R - t * np.sign(gR), c - t * np.sign(gc), alpha - t * np.sign(ga)
        sig.append(np.sign(chi))
    D = alpha * u + c
    a = w - w.mean()
    rho = (D @ a / n) / (np.sqrt((D ** 2).mean()) * np.sqrt((a ** 2).mean()))
    return rho, sig, alpha


if __name__ == "__main__":
    n, d = 200_000, 3
    for t in [0.05, 0.2]:
        for mode in ["FB", "fixed"]:
            rng = np.random.default_rng(1000)
            rows = []
            for s in range(40):
                xi1, xi2 = rng.standard_normal(d), rng.standard_normal(d)
                l1, l2 = rng.standard_normal(), rng.standard_normal()
                data = [(xi1, l1), (xi2, l2)] if mode == "FB" else [(xi1, l1), (xi1, l1)]
                rho, sig, alpha = run(n, d, t, data, s)
                rows.append((sig[0] != sig[1], rho, alpha))
            E = np.array([r[0] for r in rows])
            rho = np.array([r[1] for r in rows])
            print(f"t={t} {mode:5s}: P(E) = {E.mean():.3f} (40 data draws); "
                  f"max|rho_3| on E = {np.abs(rho[E]).max() if E.any() else float('nan'):.4f}; "
                  f"min|rho_3| off E = {np.abs(rho[~E]).min():.4f}; alpha_2/t on E: "
                  f"{np.unique(np.round([r[2] / t for r in rows if r[0]], 6))}")
    # n-scaling of |rho_3| on E at one data draw on the event
    xi1, xi2 = np.array([1.0, 0.3, -0.5]), np.array([-0.2, 0.8, 0.4])
    data = [(xi1, 1.0), (xi2, -0.7)]
    for nn in [10_000, 100_000, 1_000_000]:
        r = [run(nn, d, 0.2, data, s) for s in range(3)]
        print(f"n={nn}: rho_3 on E (labels +1.0, -0.7), 3 seeds: {[round(x[0], 5) for x in r]}, "
              f"sqrt(n)*max|rho| = {np.sqrt(nn) * max(abs(x[0]) for x in r):.2f}")
