"""Referee check of Lemma E (F_rates §2): adversarial multipliers |m_t| = r -/+ (a + b*sum_{s<=t}|x_s|) (random sign
choices, extremes), check tau < inf and |tau - ln(eps/|x0|)/ln r| <= 1 + (tau a + b rho^2 eps/(rho-1)^2)/(rho ln r)."""
import numpy as np
rng = np.random.default_rng(5)
worst = -1e9
viol = 0
for trial in range(200000):
    r = 1 + rng.uniform(0.05, 3)
    rho = (1 + r) / 2
    b = 10 ** rng.uniform(-2, 2)
    d0 = 10 ** rng.uniform(-3, 0)
    a = rng.uniform(0, (r - 1) / 4)
    e1 = min(d0, (r - 1) / (4 * b)) * (rho - 1) / rho
    eps = e1 * rng.uniform(0.01, 1)
    x = eps * 10 ** rng.uniform(-12, -0.001)
    x0, S, t, mode = x, 0.0, 0, rng.integers(3)
    while abs(x) < eps:
        S += abs(x)
        dev = a + b * S
        s = {0: -1, 1: 1, 2: rng.choice([-1, 1])}[mode] * rng.uniform(0, 1) ** (mode == 2)
        x = (r + s * dev) * x * rng.choice([-1, 1])
        t += 1
        if t > 10 ** 5:
            viol += 1
            break
    tau = t
    lhs = abs(tau - np.log(eps / abs(x0)) / np.log(r))
    rhs = 1 + (tau * a + b * rho ** 2 * eps / (rho - 1) ** 2) / (rho * np.log(r))
    worst = max(worst, lhs - rhs)
    if lhs > rhs + 1e-9:
        viol += 1
print(f"trials 200000, violations {viol}, max(lhs - rhs) = {worst:.4f}")
