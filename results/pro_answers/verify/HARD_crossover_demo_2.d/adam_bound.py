"""Focus 2: the per-entry Adam step bound c_A (answer T2.1). sup_g |mhat_t| / sqrt(vhat_t) at step t, bias-corrected, by
Cauchy-Schwarz (attained at g_k proportional to (beta1 / beta2)^k), checked against a direct maximisation."""
import numpy as np
from scipy.optimize import minimize


def bound(t, b1, b2):
    r = b1 * b1 / b2
    series = t if abs(r - 1) < 1e-15 else (1 - r**t) / (1 - r)
    return (1 - b1) / (1 - b1**t) * np.sqrt((1 - b2**t) / (1 - b2) * series)


def ratio(g, b1, b2):
    m = v = 0.0
    for t, x in enumerate(g, 1):
        m = b1 * m + (1 - b1) * x
        v = b2 * v + (1 - b2) * x * x
    return abs(m / (1 - b1**t)) / np.sqrt(v / (1 - b2**t))


def searched(t, b1, b2, rng):
    best = 0.0
    for _ in range(8):
        best = max(best, -minimize(lambda g: -ratio(g, b1, b2), rng.standard_normal(t), method="Nelder-Mead",
                                   options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-12}).fun)
    return best


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for b1, b2, label in ((0.9, 0.95, "demo betas"), (0.9, 0.999, "control: torch defaults"), (0.9, 0.99, "control: README")):
        steps = np.arange(1, 4001)
        c = np.array([bound(t, b1, b2) for t in steps])
        limit = (1 - b1) / np.sqrt((1 - b2) * (1 - b1 * b1 / b2))
        print(f"{label}: betas ({b1}, {b2})  limit {limit:.4f}  sup_t c_A(t) {c.max():.4f} at t={steps[c.argmax()]}  "
              f"c_A(1..8) {np.round(c[:8], 4).tolist()}  monotone {bool((np.diff(c) >= -1e-12).all())}")
        for t in (2, 4, 8):
            print(f"    t={t}: Cauchy-Schwarz {bound(t, b1, b2):.5f}  direct maximisation {searched(t, b1, b2, rng):.5f}")
