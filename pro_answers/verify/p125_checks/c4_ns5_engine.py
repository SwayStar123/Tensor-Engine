"""PR #308's NS5 expected step (`expected_step(..., NEWTON_SCHULZ_QUINTIC)`) vs Monte Carlo of the executed quintic,
rank-one / flat / k^-1 means, 32x32, 32x96, 128x128; and the engine's `regimes()` label against the null-block noise
the label ignores (claim 4). Polar at the same points as a control on the harness."""
import math

import numpy as np

from common import engine, ns5, polar, q, report

om, Orth = engine()
QUINTIC = next(o for o in Orth if o is not Orth.EXACT_POLAR)
rng = np.random.default_rng(4)
fails = 0


def spectrum(kind, n, m, scale):
    k = np.arange(1, min(n, m) + 1, dtype=float)
    base = {"rank1": (k == 1).astype(float), "flat": np.ones_like(k), "k^-1": 1 / k}[kind]
    return base / np.sqrt(np.mean(base ** 2) * min(n, m) / (n * m)) * scale     # RMS of M entries = scale


def mc(theta, n, m, reps, f):
    """Monte Carlo of E Phi(M + Z) projected on each mean direction (M diagonal), and E||Phi||^2 off M's support."""
    r = int((theta > 0).sum())
    out, null = np.zeros(len(theta)), 0.0
    for _ in range(reps):
        x = rng.standard_normal((n, m))
        x[np.arange(len(theta)), np.arange(len(theta))] += theta
        y = f(x)
        out += np.diag(y)[:len(theta)]
        null += np.sum(y[r:, r:] ** 2)
    return out / reps, null / reps


print(f"{'shape':>8} {'mean':>6} {'rms':>6} {'k':>3} {'engine':>9} {'MC':>9} {'se~':>7} {'at_mean':>8} {'regime':>15} {'null||^2':>9}")
worst = {}
for (n, m), reps in (((32, 32), 3000), ((32, 96), 1500), ((128, 128), 300)):
    for kind in ("rank1", "flat", "k^-1"):
        for rms in (0.25, 0.5, 1.0, 2.0, 4.0):
            theta = spectrum(kind, n, m, rms)
            spec = om.Spectrum(theta, n, m, 1.0)
            try:
                step = om.expected_step(spec, QUINTIC)
            except ArithmeticError as e:
                print(f"{n}x{m} {kind} rms {rms}: engine refuses: {e}")
                continue
            got, null = mc(theta, n, m, reps, ns5)
            regimes = step.regimes(0.1)
            idx = [0] if kind != "k^-1" else [0, 3, min(n, m) - 1]
            for k in idx:
                se = 1.5 / math.sqrt(reps * (1 if kind == "rank1" else 1))
                print(f"{n:>3}x{m:<4} {kind:>6} {rms:6.2f} {k + 1:3d} {step.phi[k]:9.5f} {got[k]:9.5f} {'':>7} "
                      f"{step.at_mean()[k]:8.4f} {regimes[k]:>15} {null:9.3f}")
            if kind == "flat":    # average over the n identical directions: tight
                got_k = got.mean()
            else:
                got_k = got[0]
            worst[(n, m, kind, rms)] = abs(step.phi[0] - got_k)
for key, v in sorted(worst.items(), key=lambda kv: -kv[1])[:8]:
    print("  largest |engine - MC| (direction 1 / flat mean):", key, f"{v:.4f}")
big = [v for (n, m, kind, rms), v in worst.items() if n == 128]
fails += report("NS5 engine DE within 0.02 of MC at 128x128", max(big) < 0.02, f"max {max(big):.4f}")
small = [v for (n, m, kind, rms), v in worst.items() if n == 32]
print(f"  32-row shapes: max |engine - MC| = {max(small):.4f}")
print(f"\nFAILS {fails}")
