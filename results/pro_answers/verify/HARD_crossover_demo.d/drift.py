"""Focus 2: the arithmetic of the predicted drift, and what the demo's gate actually reads.

Own-output change of a sign step under lr ~ 1/n: step(n) ~ sqrt(1 + h/n).  F: optimum base lr ~ step^-1.
Q: the one-window quadratic  L(eta0) = -g eta0 + (kappa/2) eta0^2 (1 + h/n)  (aligned gain width-flat, T3.0; curvature
cost ~ A^2), whose optimum is ~ (1 + h/n)^-1: twice F in log. Checked here by minimising it numerically.
The gate (experiments/verdicts.optimum_drift) reads the OLS slope of the optimum over the four widths, not a pair.
"""
import math

import numpy as np

WIDTHS = np.array([256.0, 512.0, 1024.0, 2048.0])
TAU = 0.5 / (2 * 3)    # verdicts.drift_tolerance(3): STEP / (2 D)


def optimum(h, n, power):
    return -power * 0.5 * np.log2(1 + h / n)    # log2 of the optimum base lr, F: power 1, Q: power 2


def readings(h, power=1):
    y = optimum(h, WIDTHS, power)
    x = np.log2(WIDTHS)
    z = x - x.mean()
    return {"secant": (y[-1] - y[0]) / 3, "ols": float(z @ y / (z @ z)), "doublings": np.diff(y),
            "local": power * h / (2 * (WIDTHS[0] + h)), "step": math.sqrt((1 + h / 2048) / (1 + h / 256))}


def threshold(reading, power, target=TAU):
    low, high = 1e-6, 1e7
    for _ in range(200):
        mid = math.sqrt(low * high)
        value = readings(mid, power)[reading] if reading != "first" else readings(mid, power)["doublings"][0]
        low, high = (mid, high) if value < target else (low, mid)
    return low


print(f"tau = {TAU:.4f} octaves per doubling (total 256 -> 2048 offset {3 * TAU:.3f})")
print("h        F: secant  OLS    doublings              local@256  step2048/256 | Q: secant OLS")
for h in (12, 20, 24, 35, 51, 55.2, 56.6, 62, 72, 74, 84, 90, 116, 128.2, 129.5, 185, 211, 344, 860, 66295):
    f, q = readings(h, 1), readings(h, 2)
    print(f"{h:8.1f}  {f['secant']:+.3f}  {f['ols']:+.3f}  " + " ".join(f"{d:.3f}" for d in f["doublings"])
          + f"   {f['local']:.3f}   {f['step']:.3f}   |  {q['secant']:+.3f} {q['ols']:+.3f}")
print("fan h at which each reading equals tau:")
for power, name in ((1, "F"), (2, "Q")):
    print(name, {r: round(threshold(r, power), 1) for r in ("secant", "ols", "first", "local")})

# Q by direct minimisation of the one-window quadratic (g = kappa = 1), against (1 + h/n)^-1; control: F's power
eta = np.exp(np.linspace(-12, 6, 400001))
for h in (60.0, 129.5):
    numeric = [math.log2(eta[np.argmin(-eta + 0.5 * eta ** 2 * (1 + h / n))]) for n in WIDTHS]
    print(f"h {h}: quadratic optimum log2 {np.round(numeric, 4)}  Q {np.round(optimum(h, WIDTHS, 2), 4)}"
          f"  F (control, must differ) {np.round(optimum(h, WIDTHS, 1), 4)}")
