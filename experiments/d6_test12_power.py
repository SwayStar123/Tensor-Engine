"""Test 12's planning power: simulated experiments through `local_slope` (stage 1 with futility, then stage 2).

Per seed F(k) = cubic curve + seed offset + u k + e_k: a per-seed random slope u and independent point noise e reproduce
the measured sigma_D(s)^2 = 2 sigma_e^2 + s^2 sigma_u^2 (spacing s; L = 64: 0.019 at 2 bits, 0.037 at 4; L = 4: 0.012,
0.014), inflated 1.25x; ``iid``: point noise only, R_1 SD 0.012 / 0.0075 (R_2 half of R_1). Usage:
python -m experiments.d6_test12_power C64 {d6,rho0} [REPS] [SEED] [iid]."""
import collections
import sys

import numpy as np

from experiments import d6_makeup as d6

P4, P_D6, P_RHO0 = -0.14, 1.55, 1.86
MID = (P_D6 + P_RHO0) / 2
KS = {4: [P4 + d for d in (-2, -1, 1, 2)], 64: [P_D6 - 1, P_D6 + 1, P_RHO0 - 1, P_RHO0 + 1, MID - 2, MID + 2]}


def noise(s2: float, s4: float, lo: float = 2.0, hi: float = 4.0) -> tuple[float, float]:
    """(sigma_e, sigma_u) from sigma_D at spacings ``lo`` and ``hi``, times 1.25."""
    su2 = (s4 ** 2 - s2 ** 2) / (hi ** 2 - lo ** 2)
    return 1.25 * np.sqrt((s2 ** 2 - lo ** 2 * su2) / 2), 1.25 * np.sqrt(su2)


NOISE = {64: noise(0.019, 0.037), 4: noise(0.012, 0.014)}
NOISE_IID = {64: (0.012 * np.sqrt(2), 0.0), 4: (0.0075 * np.sqrt(2), 0.0)}
CURVE = {64: (None, -6e-4), 4: (0.0135, 4e-4)}       # (curvature, cubic coefficient); L = 64's curvature is the input


def rows(rng, shift: float, c64: float, seeds: dict, model: dict) -> list[dict]:
    out = []
    for L, ss in seeds.items():
        c, a3 = (c64 if L == 64 else CURVE[4][0]), CURVE[L][1]
        opt, (se, su) = P4 + (shift if L == 64 else 0.0), model[L]
        for seed in ss:
            base, u = rng.normal(0, 0.02), rng.normal(0, su)
            out += [{"depth": L, "k": k, "seed": seed, "steps": 9000, "log2_lr": -7, "width": 64, "corpus": d6.PINNED,
                     "status": "complete", "val": 1.3 + base + u * k + c / 2 * (k - opt) ** 2 + a3 * (k - opt) ** 3
                     + rng.normal(0, se)} for k in KS[L]]
    return out


def experiment(rng, shift: float, c64: float, model: dict) -> str:
    first = rows(rng, shift, c64, {64: range(24), 4: range(96)}, model)
    look = d6.local_slope(first, P4, P_D6, P_RHO0, z=2.829, draws=300, n_final=50, z_final=1.976)
    if look["corrected"]["verdict"] in set(d6.SLOPE_VERDICTS.values()):
        return look["corrected"]["verdict"]
    if look["futility"]["futile"]:
        return "underpowered (futility)"
    rest = rows(rng, shift, c64, {64: range(24, 50), 4: range(96, 200)}, model)
    return d6.local_slope(first + rest, P4, P_D6, P_RHO0, z=1.976, draws=300)["corrected"]["verdict"]


if __name__ == "__main__":
    c64, truth = float(sys.argv[1]), sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    shift = (P_D6 if truth == "d6" else P_RHO0) - P4
    model = NOISE_IID if sys.argv[5:] == ["iid"] else NOISE
    tally = collections.Counter(experiment(rng, shift, c64, model) for _ in range(reps))
    print(c64, truth, {k: round(v / reps, 3) for k, v in tally.most_common()})
