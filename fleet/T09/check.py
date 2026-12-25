"""F200-T09 check: lr batch exponent in the SNR crossover window, and Adam's eps comparable to sqrt(v).

Per-entry model: g_k = A + s xi_k, s = sigma / sqrt(B), theta = A / s, u_k the optimizer's step per unit lr.
J = E u (mean response), Gamma = lim Var(sum_k u_k) / n (integrated covariance), both functions of theta (and e = eps/s).
Matching drift and diffusion per token under B -> kappa B has one lr iff R(theta) = J^2 / (Gamma theta^2) is constant
along the move. Numpy only; every claim has a negative control. Run: python fleet/T09/check.py
"""
import math

import numpy as np

CHAINS, STEPS, BURN = 20000, 1500, 300


def adam_stats(theta, eps, betas, noise, scale=1.0, frozen_v=False):
    """(J, Gamma, steps) of Adam's step on g = scale * (theta + xi); eps in absolute units."""
    b1, b2 = betas
    m = np.full(noise.shape[1], scale * theta)
    v = np.full(noise.shape[1], scale ** 2 * (theta ** 2 + 1))
    total = np.zeros(noise.shape[1])
    mean = 0.0
    last = None
    for k, xi in enumerate(noise):
        g = scale * (theta + xi)
        m = b1 * m + (1 - b1) * g
        if not frozen_v:
            v = b2 * v + (1 - b2) * g * g
        last = m / (np.sqrt(v) + eps)
        if k >= BURN:
            total += last
            mean += last.mean()
    n = len(noise) - BURN
    return mean / n, total.var() / n, last


def ratio(theta, eps, betas, noise, **kw):
    j, gamma, _ = adam_stats(theta, eps, betas, noise, **kw)
    return j * j / (gamma * theta * theta), j, gamma


def slow_lr(batch, a, sigma, eps):
    """The slow-memory joint match: lr proportional to B (sqrt(v) + eps), v = A^2 + sigma^2 / B."""
    return batch * (math.sqrt(a * a + sigma * sigma / batch) + eps)


def per_token(lr, batch, a, sigma, eps):
    pre = math.sqrt(a * a + sigma * sigma / batch) + eps
    return lr * a / (batch * pre), lr * lr * sigma * sigma / (batch * batch * pre * pre)


def exponent(theta0, kappa, e0=0.0, a_power=0.0):
    """Realised lr batch exponent from B = 1 to kappa, sigma = 1, A = theta0 B^a_power, eps = e0 (fixed)."""
    return math.log(slow_lr(kappa, theta0 * kappa ** a_power, 1, e0) / slow_lr(1, theta0, 1, e0)) / math.log(kappa)


def main():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((STEPS, CHAINS))
    report = []

    # 1. Slow memory (deterministic preconditioner): the match is exact for every theta and eps.
    for theta0 in (0.1, 1.0, 3.0):
        for eps in (0.0, 0.7):
            base = per_token(slow_lr(1, theta0, 1, eps), 1, theta0, 1, eps)
            for kappa in (2.0, 16.0):
                moved = per_token(slow_lr(kappa, theta0, 1, eps), kappa, theta0, 1, eps)
                assert np.allclose(moved, base, rtol=1e-12), (theta0, eps, kappa)
                wrong = per_token(slow_lr(1, theta0, 1, eps) * kappa ** 0.5, kappa, theta0, 1, eps)
                if theta0 >= 1 or eps > 0:   # control: the noise-dominated sqrt(B) rule fails in the window
                    assert abs(wrong[0] / base[0] - 1) > 0.05, (theta0, eps, kappa)
    # Monte Carlo of the same statement on the shipped-shape recursion with v frozen: R = 1.
    for theta in (0.1, 1.0, 2.0):
        r, _, _ = ratio(theta, 0.5, (0.9, 0.999), noise, frozen_v=True)
        assert abs(r - 1) < 0.04, (theta, r)
        report.append(f"frozen-v Adam   theta={theta:<4} R={r:.3f}")

    # 2. Two-model witness: same exponents (A ~ B^0, sigma ~ B^0), different undeclared theta0.
    low, high = exponent(0.1, 4.0), exponent(3.0, 4.0)
    assert 0.5 < low < 0.52 and 0.97 < high < 1.0
    report.append(f"witness (eps=0) theta0=0.1 -> p={low:.4f}; theta0=3 -> p={high:.4f}")
    # Not a power law even with theta0 declared: the local exponent moves across the window.
    assert abs(exponent(1.0, 2.0) - exponent(1.0, 64.0)) > 0.1
    # Control: on a theta-invariant ray (A ~ B^-1/2) both models share p = 1/2 exactly.
    for theta0 in (0.1, 1.0, 3.0):
        assert abs(exponent(theta0, 4.0, a_power=-0.5) - 0.5) < 1e-12

    # 3. Fixed memory: R is constant in the noise-dominated limit and moves at theta ~ 1, so no lr matches both.
    for betas in ((0.0, 0.0), (0.9, 0.5), (0.9, 0.999)):
        rs = {theta: ratio(theta, 0.0, betas, noise)[0] for theta in (0.05, 0.1, 1.0, 2.0)}
        report.append(f"fixed betas {betas}: R(theta) = " + ", ".join(f"{t}: {r:.3f}" for t, r in rs.items()))
        assert abs(rs[0.1] / rs[0.05] - 1) < 0.05, (betas, rs)          # control: one rule below the window
        if betas[1] <= 0.5:
            assert abs(rs[2.0] / rs[0.05] - 1) > 0.25, (betas, rs)      # refused in the window
    # Sign step (betas 0, 0) in closed form: R = erf^2 / ((1 - erf^2) theta^2), 2/pi at 0.
    closed = lambda t: math.erf(t / math.sqrt(2)) ** 2 / ((1 - math.erf(t / math.sqrt(2)) ** 2) * t * t)
    assert abs(closed(1e-4) - 2 / math.pi) < 1e-6 and closed(2.0) / closed(1e-4) > 3
    assert abs(ratio(1.0, 0.0, (0.0, 0.0), noise)[0] / closed(1.0) - 1) < 0.04

    # 4. eps comparable to sqrt(v). Co-scaled eps: the step is exactly invariant under g -> c g, eps -> c eps.
    betas = (0.9, 0.5)
    _, _, base = adam_stats(0.1, 1.0, betas, noise)
    _, _, same = adam_stats(0.1, 0.25, betas, noise, scale=0.25)
    _, _, fixed = adam_stats(0.1, 1.0, betas, noise, scale=0.25)
    assert np.allclose(same, base, rtol=1e-10)
    assert np.abs(fixed - base).max() > 0.1                             # control: eps held fixed
    # Along batch below the window (B x4: s halves, theta doubles) with e = eps/s = 1 held: J/theta, Gamma fixed.
    _, j1, g1 = ratio(0.05, 1.0, betas, noise)
    _, j2, g2 = ratio(0.1, 1.0, betas, noise)
    assert abs(j2 / (2 * j1) - 1) < 0.03 and abs(g2 / g1 - 1) < 0.03
    # Control: absolute eps held while s halves (e: 1 -> 2): the response constants move, no exponent-only rule.
    _, j3, g3 = ratio(0.1, 2.0, betas, noise)
    assert abs(j3 / (2 * j1) - 1) > 0.2 and abs(g3 / g1 - 1) > 0.2
    report.append(f"eps comparable: co-scaled J ratio {j2 / (2 * j1):.3f}, Gamma ratio {g2 / g1:.3f}; "
                  f"fixed eps J ratio {j3 / (2 * j1):.3f}, Gamma ratio {g3 / g1:.3f}")
    # Fixed-eps two-model witness (noise-dominated, slow memory): the exponent reads the undeclared e0 = eps/s0.
    small, large = exponent(0.0, 4.0, e0=0.1), exponent(0.0, 4.0, e0=10.0)
    assert 0.5 < small < 0.6 and 0.94 < large < 1.0
    report.append(f"witness (fixed eps) e0=0.1 -> p={small:.4f}; e0=10 -> p={large:.4f}")
    assert abs(exponent(0.0, 4.0, e0=0.0) - 0.5) < 1e-12                # control: negligible eps

    print("\n".join(report))
    print("F200-T09 check: all assertions passed")


if __name__ == "__main__":
    main()
