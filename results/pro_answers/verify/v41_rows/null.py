"""The per-block law's own model through the pooled param row's estimators: each live block's scalar gradient Gaussian
with variance L^(2 e) (e the per-block RMS exponent), the zero blocks (block 0 of a stack starting as exact copies,
`onset.block_null`) exactly zero, independent across blocks and seeds; per seed the mean square over all L blocks, as
`_module_measure` pools it. Read by the checker's `validate.fit` (mean of per-seed log-slopes) and by the log of the
seed-mean with a jackknife se, at the release ratios (2, 4, 8) and 48 seeds.

    python null.py [REPS]
"""
import sys

import numpy as np

from tensor_engine.validate import SMALL_SIZES, Check, fit

DEPTHS = (2, 4, 8)
SEEDS = 48
LEVEL = 0.05 / 400          # Bonferroni over a release model's few hundred checks, as `_missed`
x = np.log(np.array(DEPTHS, dtype=float))


def draw(rng, e, first, dof, tails):
    """depths x seeds pooled mean squares; ``dof`` entries per block (a scalar gate 1), Gaussian or (``tails``)
    Student-t with 10 df (kurtosis 4, as measured); block 0 ``first``: "zero", "live" or "out" (left out of the pool)."""
    out = []
    for L in DEPTHS:
        g = (rng.standard_t(10, (SEEDS, L, dof)) / np.sqrt(10 / 8) if tails
             else rng.standard_normal((SEEDS, L, dof))) * L ** e
        if first == "zero":
            g[:, 0] = 0
        out.append(((g[:, 1:] if first == "out" else g) ** 2).mean((1, 2)))
    return out


def log_mean(y):
    y = np.asarray(y)
    s = np.polyfit(x, np.log(y.mean(1)) / 2, 1)[0]
    jack = np.array([np.polyfit(x, np.log(np.delete(y, i, 1).mean(1)) / 2, 1)[0] for i in range(y.shape[1])])
    n = y.shape[1]
    return s, np.sqrt((n - 1) / n * ((jack - jack.mean()) ** 2).sum())


def fails(slope, se, engine):
    return Check("param", "x", engine, slope, se, SEEDS).failure(SMALL_SIZES, LEVEL) is not None


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    rng = np.random.default_rng(0)
    print(f"{reps} replications, {SEEDS} seeds, depths {DEPTHS}, gate: allowance {SMALL_SIZES} + t margin at {LEVEL:.1e}")
    print("| law e | block 0 | dof | tails | checker mean [2.5%, 97.5%] | fails vs -2 | log seed-mean mean "
          "[2.5%, 97.5%] | fails vs -2 |")
    print("|---|---|---|---|---|---|---|---|")
    for e, first, dof, tails in ((-2, "zero", 1, False), (-2, "zero", 1, True), (-2, "out", 1, False),
                                 (-2, "out", 1, True), (-2, "live", 1, False), (-2, "zero", 3, False),
                                 (-2, "out", 3, False), (-1.8, "zero", 1, True), (-1.5, "out", 1, False),
                                 (-1.5, "live", 1, False), (-1, "out", 1, False)):
        a, b, fa, fb = [], [], 0, 0
        for _ in range(reps):
            y = draw(rng, e, first, dof, tails)
            f = fit(x, y, 2)
            s, se = log_mean(y)
            a.append(f.slope)
            b.append(s)
            fa += fails(f.slope, f.se, -2.0)
            fb += fails(s, se, -2.0)
        q = lambda v: f"{np.mean(v):+.3f} [{np.quantile(v, .025):+.3f}, {np.quantile(v, .975):+.3f}]"  # noqa: E731
        print(f"| {e} | {first} | {dof} | {'t10' if tails else 'normal'} | {q(a)} | {fa / reps:.3f} | {q(b)} | "
              f"{fb / reps:.3f} |")
