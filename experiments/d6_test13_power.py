"""Test 13's planning power (normal model of `separation`'s two-stage reading at L = 64 / 27000).

The shift's draws ~ N(truth, SE(n)), SE(n)^2 = SD_4^2 / (2n) + SD_64^2 / n (L = 4 at twice the deep seeds); a value is
held by the 95 % interval and excluded by the look's O'Brien-Fleming one. Usage:
python -m experiments.d6_test13_power SD64 SD4 [N1 N2 GAP]."""
import math
import sys

import numpy as np
from scipy.stats import multivariate_normal, norm


def obf(t1: float, alpha: float = 0.05) -> tuple[float, float]:
    """Lan-DeMets O'Brien-Fleming boundaries at information fraction t1 and 1 (two-sided)."""
    z1 = norm.ppf(1 - alpha / 2) / math.sqrt(t1)
    mvn = multivariate_normal([0, 0], [[1, math.sqrt(t1)], [math.sqrt(t1), 1]])

    def spent(z2):
        inner = mvn.cdf([z1, z2]) - mvn.cdf([-z1, z2]) - mvn.cdf([z1, -z2]) + mvn.cdf([-z1, -z2])
        return 2 * norm.cdf(z1) - 1 - inner
    lo, hi = 1.5, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if spent(mid) > alpha - 2 * (1 - norm.cdf(z1)) else (lo, mid)
    return z1, (lo + hi) / 2


def power(sd64: float, sd4: float, n1: int, n2: int, gap: float, reps: int = 200_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    z1, z2 = obf(n1 / n2)
    se = lambda n: math.sqrt(sd4 ** 2 / (2 * n) + sd64 ** 2 / n)
    out = {"z": (round(z1, 3), round(z2, 3)), "SE final": round(se(n2), 3)}
    for truth, mu in (("d6", 0.0), ("rho0", gap)):
        e1 = rng.normal(0, se(n1), reps)
        e2 = n1 / n2 * e1 + (1 - n1 / n2) * rng.normal(0, se(n2 - n1), reps)

        def verdict(e, s, z):
            res, off = mu + e, mu + e - gap            # shift - d6, shift - (rho = 0 end)
            held, out_ = (lambda x: np.abs(x) <= 1.96 * s), (lambda x: np.abs(x) > z * s)
            return np.where(held(res) & out_(off), "d6", np.where(out_(res) & held(off), "rho0",
                            np.where(out_(res) & out_(off), "both", "none")))
        first = verdict(e1, se(n1), z1)
        futile = (first == "none") & (gap / (se(n1) * math.sqrt(n1 / n2)) < z2)
        final = np.where(first != "none", first, np.where(futile, "futile", verdict(e2, se(n2), z2)))
        out[truth] = {k: round(float(np.mean(final == k)), 3) for k in ("d6", "rho0", "both", "none", "futile")}
    return out


if __name__ == "__main__":
    sd64, sd4 = map(float, sys.argv[1:3])
    n1, n2, gap = (int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 3 else (32, 60, 0.918)
    print(power(sd64, sd4, n1, n2, gap))
