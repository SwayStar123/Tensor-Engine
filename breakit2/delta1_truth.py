"""Target 5: Delta_1 (`response_correction`, P99 (29) first order) at the 0.95 setup's K0 = 2048 corner, recomputed
with independently computed ingredients: z0 from this directory's hand-written 2-state recursion (`lag_truth`), kappa
from the Hermite Monte Carlo (`cubic_truth`: rank one -0.04223 +- 0.00063; flat -0.00211 +- 0.00078; affine in tau),
nu = j^2 / S from a fresh Monte Carlo of the NS readout on iid 8x8 G, and the formula and its exponent fit transcribed
from the module docstring (not calling `first_order` / `exponent_shift`). Compared with the engine's numbers at ratio
0.025 (the SETUPS[0.95] harness) and 0.1, at the rank-one extreme and the offset's purity 0.2528."""
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from lag_truth import loss, optimum  # noqa: E402
from tensor_engine.calculus import MUON  # noqa: E402
from tensor_engine.cubic_response import cubic_response  # noqa: E402
from tensor_engine.linear_lag import contraction  # noqa: E402
from tensor_engine.newton_schulz import newton_schulz_polynomial  # noqa: E402
from tensor_engine.response_correction import exponent_shift, first_order  # noqa: E402

MU, D_SIZE = 0.95, 64
K_RANK_ONE, K_FLAT = -0.04223, -0.00211


def kappa(tau):
    return -(K_FLAT + (K_RANK_ONE - K_FLAT) * (tau - 1 / 8) / (1 - 1 / 8))


def mean_ratio(y0, steps, log2_eta):
    """E y_K / y_0 from the 2-state recursion (mean only)."""
    eta, h = 2.0 ** log2_eta, np.r_[1 + MU, MU ** (np.arange(1, steps) + 1.0)]
    v = np.cumsum(h ** 2)
    mean = np.array([y0, 0.0])
    for t in range(steps):
        c = eta / math.sqrt(v[t])
        mean = np.array([[1 - c * (1 + MU), -c * MU * MU], [1.0, MU]]) @ mean
    return mean[0] / y0


def formula(a, z0, k, nu, d):
    r, e = math.exp(z0) + z0 - 1, math.exp(-z0)
    h = -2 * z0 ** 2 + 8 * z0 - 2 + e * (2 * z0 ** 2 - 12 * z0 + 4) - 2 * (z0 - 1) ** 2 * e ** 2
    return a * (k * r * e * (1 - 2 * e) / (z0 * (1 + e)) - h / (2 * d * r * z0 * (1 + e))
                + nu * (4 - z0) * math.tanh(z0 / 2) / r)


def shift(d1, factors=(1, 2, 4)):
    x, y = np.log2(factors), [math.log2(1 + d1 * f) for f in factors]
    return float(np.polyfit(x, y, 1)[0])


rng = np.random.default_rng(99)
g = rng.standard_normal((400_000, 8, 8))
u, s, vt = np.linalg.svd(g)
t = s / np.linalg.norm(s, axis=1, keepdims=True)
phi = (u * newton_schulz_polynomial(t)[:, None, :]) @ vt
j_samples = (phi * g).sum((1, 2)) / D_SIZE
noise = (phi ** 2).sum((1, 2))
nu = j_samples.mean() ** 2 / noise.mean()
engine = cubic_response(newton_schulz_polynomial, 8, 8)
print(f"nu: independent {nu:.5f} (j {j_samples.mean():.5f}, S {noise.mean():.4f}); engine {engine.nu:.5f}")
filt = MUON.transform.momentum_filter(None)
amp = filt.amplification
for ratio in (0.025, 0.1):
    top, steps = 4.0, 2048
    y0 = ratio * math.sqrt(top)
    x = optimum("nesterov", MU, y0, steps)
    z0 = -2 * math.log(abs(mean_ratio(y0, steps, x)))
    z0_engine = contraction(filt, y0, steps)
    amplitude = amp ** 2 * D_SIZE * ratio ** 2 * top
    for name, tau in (("rank one", 1.0), ("offset tau 0.2528", 0.25279305512800865)):
        mine = shift(formula(amplitude / 4, z0, kappa(tau), nu, D_SIZE))
        theirs = exponent_shift(first_order(amplitude / 4, z0_engine, engine.kappa(tau), engine.nu, D_SIZE))
        print(f"ratio {ratio} K0 2048 {name}: A_max {amplitude:.3f}, z0 independent {z0:.4f} / engine {z0_engine:.4f}; "
              f"Delta_1 independent {mine:+.4f}, engine {theirs:+.4f}", flush=True)
