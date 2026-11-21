"""alpha = 1 (c = c0/L, lr O(1)), T = 1, B = 1, probe = train: ODE-limit of rho_1 vs the exact fixed-L limit recursion."""
import numpy as np
from limit_t1 import particles, rho

relu = lambda x: np.maximum(x, 0)


def rho_ode(c0, s1, s2, e1, e2, q0, m=400, M=400_000, seed=0):
    g = np.random.default_rng(seed)
    x, y = g.standard_normal(M), g.standard_normal(M)
    p = 1.0 / q0                                   # R = 1
    Nn = K = 0.0
    num_diag = 0.0
    for i in range(m):
        S2 = q0 + c0 ** 2 * (Nn ** 2 * p - 2 * e2 * Nn * K * np.sqrt(2 * p / np.pi) + e2 ** 2 * K ** 2)
        om = np.sqrt(q0 / S2)
        zeta, zh = s1 * x, s1 * (om * x + np.sqrt(1 - om ** 2) * y)
        a = e1 * np.sqrt(2 / np.pi) * om
        lo, hi = relu(zh - a), relu(zh + a)
        on = zeta > 0
        nu = s2 * np.sqrt(2 / np.pi) * np.mean(on * (lo - hi)) / 2 / np.sqrt(p)
        kap = np.mean(on * (lo + hi)) / 2
        hat = s2 ** 2 * (np.mean(on * (lo ** 2 + hi ** 2)) / 2 + np.mean(~on * relu(zh) ** 2))
        num_diag += (hat + nu ** 2 * p - 2 * e2 * nu * kap * np.sqrt(2 * p / np.pi) + e2 ** 2 * kap ** 2) / m
        Nn += nu / m
        K += kap / m
    return (Nn ** 2 * p - 2 * e2 * Nn * K * np.sqrt(2 * p / np.pi) + e2 ** 2 * K ** 2) / num_diag


if __name__ == "__main__":
    s1, s2, e1, e2, q0, c0 = 1.2, 1.3, 0.5, 0.7, 1.0, 2.0
    print("ODE limit rho_1 =", rho_ode(c0, s1, s2, e1, e2, q0))
    for L in (16, 64, 256):
        print("L", L, "recursion rho_1 =", rho(particles(200_000 if L < 200 else 60_000, L, c0 / L, s1, s2, e1, e2, q0, 1)["G"]))
