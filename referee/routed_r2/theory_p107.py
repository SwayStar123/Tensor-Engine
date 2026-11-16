"""P107 Section 8.3/9: the closed form C (8.7) at P = F = 1, phi = id, a fixed stream x, and zeta_{D,3} (9.1)/(9.2)."""
import math
import numpy as np
from scipy import integrate, special

rng = np.random.default_rng(0)
silu = lambda q: q / (1 + np.exp(-q))
dsilu = lambda q: (1 / (1 + np.exp(-q))) * (1 + q * (1 - 1 / (1 + np.exp(-q))))
g0 = math.sqrt(2 / math.pi)


def zeta_closed(D):
    return 3 * (D - 1) / (2 * math.pi) * integrate.quad(lambda s: s ** (D / 2) / ((s + 3) * math.sqrt(s + 2)), 0, 1)[0]


def zeta_mc(D, m, n=20_000_000):
    M = rng.standard_normal((n, m)).max(1)
    T = M - rng.standard_normal(n)
    Q = rng.chisquare(D - 1, n)
    r = D * T ** 2 / (T ** 2 + 2 * Q)
    return r.mean() - 1, r.std() / math.sqrt(n)


def C_closed(x, V, kappa, n=20_000_000):
    D = len(x)
    s, sx = np.abs(x).sum(), math.sqrt((x ** 2).sum() / D)
    thr = sx * special.ndtri(1 - kappa)
    z = sx * rng.standard_normal(4 * n)
    z = z[z > thr][:n]
    n = len(z)
    q, u = sx * rng.standard_normal(n), sx * rng.standard_normal(n)
    h = silu(q) * u
    a = s ** 2 * (np.abs(u * dsilu(q)) + np.abs(silu(q)))
    b = s * np.abs(h)
    t = np.abs(z * h)
    lD = D * special.gamma(D / 2) / (math.sqrt(math.pi) * special.gamma((D + 1) / 2))
    tau2, mua, mub = (t * t).mean(), (t * a).mean(), (t * b).mean()
    dstar = D * (a * a + b * b).mean() + 2 * g0 * lD * (a * b).mean()
    zeta = zeta_mc(D, V - 1)[0] if not (D == 2 and V == 4) else zeta_closed(2)
    return (2 * g0 * lD * mua * mub + D * g0 ** 2 * mub ** 2) / (tau2 * dstar) * zeta, zeta


if __name__ == "__main__":
    z22 = 3 / math.pi * (math.sqrt(3) - math.sqrt(2)) + 9 / math.pi * math.atan(math.sqrt(2)) - 3
    print(f"zeta_2,3: (9.2) {z22:.8f}  (9.1) {zeta_closed(2):.8f}  MC {zeta_mc(2, 3)}")
    for D in (3, 5):
        print(f"zeta_{D},3: (9.1) {zeta_closed(D):.6f}  MC {zeta_mc(D, 3)}")
    print("zeta_2,2 (m=2 should be 0):", zeta_mc(2, 2), " zeta_2,5:", zeta_mc(2, 5))
    x = np.array([1.0, 0.5])
    for kappa in (0.5, 1.0):
        print(f"C (8.7) x={x} V=4 kappa={kappa}: {C_closed(x, 4, kappa)[0]:.5f}  bound (2/pi)zeta={2 / math.pi * z22:.5f}")
