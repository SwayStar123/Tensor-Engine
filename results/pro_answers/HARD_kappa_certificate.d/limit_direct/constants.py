"""Closed-form first-order constants of limit_direct.md (section 2). Floating-point evaluation of closed forms."""
import math
import sys

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln

sys.path.insert(0, "/home/user/Tensor-Engine")
import ld

a2 = ld.A2
print(f"Mehler: a_0^2..a_4^2 = {a2[:5]}, sum (80 terms) = {a2.sum():.12f}, E silu^2 = {ld.SILU2:.12f}, tail = {ld.TAIL:.2e}")
gp = lambda c: sum((k + 1) * a2[k] * c ** k for k in range(len(a2)))
print(f"g'(1) = sum (k+1) a_k^2 = {gp(1.0):.6f} (= E silu^2 + E silu'^2)")
for c in (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8):
    print(f"  g'({c}) = {gp(c):.5f}")
root = optimize.brentq(gp, -0.5, 0.0)
print(f"g' changes sign at c* = {root:.5f}: g is increasing on [c*, 1]; g'(-1) = {gp(-1.0):.5f}")

# inverse chi-square moments: X = 64 / chi2_64
inv = lambda p: math.exp(p * math.log(64 / 2) + gammaln(32 - p) - gammaln(32))
print(f"E[64 / chi2_64] = {inv(1):.6f} (= 64/62)")
best = min(((32 * inv(p)) ** (1 / p), p) for p in np.arange(1, 31, 0.25))
print(f"E max over 32 keys of 64/|k|^2 <= min_p (32 E X^p)^(1/p) = {best[0]:.4f} at p = {best[1]}")
cmax = best[0]
print("crude global Price constants of the attention kernel (max -> max, unit of max|M|):")
print(f"  cross block (a in H, b in S): explicit 1 + M_max ({inv(1):.3f} [q] + 2 x {cmax:.3f} [k]) = 1 + {inv(1) + 2 * cmax:.3f} M_max")
print(f"  within block: 1 + {inv(1):.3f} + 4 x {cmax:.3f} + 2 x 2 x {cmax:.3f} = {1 + inv(1) + 8 * cmax:.3f}")
print(f"P(chi2_64 < 16) = {stats.chi2.cdf(16, 64):.3e}; P(chi2_64 < 24) = {stats.chi2.cdf(24, 64):.3e}")
# total-variation / chi-square coupling constants
for name, rows in (("dense KV group (4 q heads + k) x 64 channels", 320), ("delta-mixer head", 258)):
    print(f"{name}: R = {rows}; sqrt(chi2) <= sqrt(R/2) |A|_F = {math.sqrt(rows / 2):.3f} |dC|_F / lambda_min;"
          f" TV <= sqrt(R/8) |A|_F = {math.sqrt(rows / 8):.3f} |dC|_F / lambda_min;"
          f" all-entry max-norm factor 64: {64 * math.sqrt(rows / 8):.1f} / lambda_min")
