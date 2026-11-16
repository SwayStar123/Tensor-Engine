"""P79 target (iii) exact checks: the RMS-energy 1/V^2 example (3.13)-(3.14), the gain-group counterexample (3.21),
the ratio expansion (3.15)-(3.16) and the chi-square ratio (3.19).

Run: python -m tools.referee_p79.particle.
"""
import math

import mpmath
import numpy as np
from scipy import integrate, stats

FAILS = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILS.append(name)


def rms_energy(V, eps=1.0):
    """E[S/(eps + S)], S = chi2_V / V, by 40-digit quadrature over the chi-square density."""
    with mpmath.workdps(40):
        k = mpmath.mpf(V) / 2
        dens = lambda x: x ** (k - 1) * mpmath.exp(-x / 2) / (2 ** k * mpmath.gamma(k))
        f = lambda x: (x / V) / (eps + x / V) * dens(x)
        return mpmath.quad(f, [0, V / 2, V, 2 * V, mpmath.inf])


def rms():
    for eps in (1.0, 0.25, 2.0):
        c1 = -2 * eps / (1 + eps) ** 3
        c2 = 4 * eps * (2 * eps - 1) / (1 + eps) ** 5
        Vs = [400, 800, 1600, 3200]
        resid = [(rms_energy(V, eps) - 1 / (1 + eps) - c1 / V) * V ** 2 for V in Vs]
        check(f"(3.13)-(3.14) RMS energy eps={eps}: V^2 (E F - F(1) - c1/V) -> c2 = {c2:.5f}",
              abs(resid[-1] - c2) < 3 * abs(resid[-2] - resid[-1]) + 1e-5, f"{[round(float(r), 5) for r in resid]}")
    for V in (4, 16, 64):
        e = rms_energy(V)
        check(f"(3.13) remainder bound V={V}", abs(e - (0.5 - 1 / (4 * V) + 1 / (8 * V * V))) <= 18088 / V ** 3,
              f"|rho| {abs(e - (0.5 - 1 / (4 * V) + 1 / (8 * V * V))):.2e}")


def gain_group():
    """(3.21): f = R diag(gamma) h, h_i = a, SGD with frozen r0: T_i = -c Z_i (Z_i . r0); kappa_V = c/K + c/V exactly."""
    rng = np.random.default_rng(321)
    K, c = 3, 0.7
    r0 = np.full(K, 1 / K)
    r0[0] -= 1
    H0 = np.eye(K) / K - 1 / K ** 2
    for V in (2, 4, 8):
        reps = 2_000_000
        Z = rng.standard_normal((reps, V, K))
        T = (-c * Z * (Z @ r0)[..., None]).mean(1)
        a = -(T @ r0)
        b = np.einsum("rk,kl,rl->r", T, H0, T)
        kap = b.mean() / a.mean()
        g = np.array([-b.mean() / a.mean() ** 2, 1 / a.mean()])
        se = math.sqrt(g @ np.cov(np.stack([a, b])) @ g / reps)
        check(f"(3.21) kappa_V = c/K + c/V, V={V} (f''=0 identically)", abs(kap - (c / K + c / V)) < 4 * se,
              f"MC {kap:.5f} +- {se:.5f} vs {c / K + c / V:.5f}")


def ratio():
    """(3.15)-(3.16) on random coefficients: the remainder after k1/V + k2/V^2 obeys the bound."""
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(2000):
        A, B, a1, a2, b1, b2 = rng.uniform(0.2, 2), *rng.uniform(-2, 2, 5)
        CA, CB = rng.uniform(0, 1, 2)
        kap = B / A
        k1 = (b1 - kap * a1) / A
        k2 = (b2 - kap * a2 - k1 * a1) / A
        Vmin = max(1, 2 * (abs(a1) + abs(a2) + CA) / A)
        for V in (Vmin, 2 * Vmin, 10 * Vmin):
            for sA, sB in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                AV = A + a1 / V + a2 / V ** 2 + sA * CA / V ** 3
                BV = B + b1 / V + b2 / V ** 2 + sB * CB / V ** 3
                r = BV / AV - kap - k1 / V - k2 / V ** 2
                bound = 2 / (A * V ** 3) * (abs(a1 * k2) + abs(a2 * k1) + abs(a2 * k2) + CA * (abs(kap) + abs(k1) + abs(k2)) + CB)
                worst = max(worst, abs(r) / bound)
    check("(3.15)-(3.16) ratio remainder within bound (2000 random instances)", worst <= 1, f"max |r|/bound {worst:.3f}")
    for V in (3, 5, 10):
        val = integrate.quad(lambda x: V / x * stats.chi2.pdf(x, V), 0, np.inf, limit=400)[0]
        check(f"(3.19) E[1/mean(Z^2)] = V/(V-2), V={V}", abs(val - V / (V - 2)) < 1e-6, f"{val:.6f}")


if __name__ == "__main__":
    rms()
    gain_group()
    ratio()
    print(f"\n{len(FAILS)} FAIL: {FAILS}")
