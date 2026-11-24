"""Per-block laws and pooled rows of the pre-gate gradients from `blocks.py`'s data, the pooled row read by the
checker's estimator (`validate.fit`: mean of per-seed log-slopes) and by the log of the seed-mean mean square.

    python analyze.py DATA.pkl [DEPTH ...]      (the depths the pooled rows fit; default 2 4 8)
"""
import pickle
import sys

import numpy as np
from scipy import special

from tensor_engine.validate import SMALL_SIZES, Check, fit

data = pickle.load(open(sys.argv[1], "rb"))
fit_depths = [int(x) for x in sys.argv[2:]] or [2, 4, 8]
SUB = [(s, k) for s in ("enc", "dec") for k in ("attn", "moe")]
FIELDS = ("alpha_pre", "base_pre", "fn_pre")
NULL_FIRST = {("enc", "attn")}      # block 0 reads the embedding's exact copies (`onset.block_null`)
LEVEL = 0.05 / 400                  # Bonferroni over a release model's few hundred checks, as `_missed`


def gate(slope, se, seeds):
    return Check("param", "x", -2.0, slope, se, seeds).failure(SMALL_SIZES, LEVEL) is not None


def ms(depth, sub, field):
    """seeds x blocks array of the field's mean square."""
    return np.array([[run[(*sub, i)][field] ** (2 if field == "alpha_pre" else 1) for i in range(depth)]
                     for run in data[depth]])


def log_mean_slope(depths, per_seed):
    """Slope of log(seed-mean) / 2 over log depth, with a jackknife se over the (paired) seeds."""
    x = np.log(depths)
    y = np.array(per_seed)                    # depths x seeds
    full = np.polyfit(x, np.log(y.mean(1)) / 2, 1)[0]
    n = y.shape[1]
    jack = np.array([np.polyfit(x, np.log(np.delete(y, i, 1).mean(1)) / 2, 1)[0] for i in range(n)])
    return full, np.sqrt((n - 1) / n * ((jack - jack.mean()) ** 2).sum())


def jensen(k):
    """E log(chi2_k / k) / 2: the per-seed log bias of a k-dof Gaussian mean square, read as an RMS."""
    return (special.digamma(k / 2) - np.log(k / 2)) / 2


if __name__ == "__main__":
    depths = sorted(data)
    seeds = len(data[depths[0]])
    print(f"seeds {seeds}, depths {depths}; pooled rows over depths {fit_depths}")
    print("\n## per-block profile: seed-mean RMS per block, relative to the bulk (median over blocks 1..L-2)")
    for sub in SUB:
        for field in FIELDS:
            row = []
            for depth in depths:
                m = np.sqrt(ms(depth, sub, field).mean(0))
                bulk = np.median(m[1:-1]) if depth > 2 else m[-1]
                row.append(f"L{depth}: first {m[0] / bulk:.2g} last {m[-1] / bulk:.2g} bulk {bulk:.3g}")
            print(".".join(sub), field, " | ".join(row))
    print("\n## per-block law: slope of the seed-mean RMS of blocks 1..L-1 (block 0 left out) between successive depths")
    for sub in SUB:
        for field in FIELDS:
            live = [np.sqrt(ms(d, sub, field)[:, 1:].mean()) for d in depths if d > 1]
            ds = [d for d in depths if d > 1]
            steps = [np.log(live[i + 1] / live[i]) / np.log(ds[i + 1] / ds[i]) for i in range(len(ds) - 1)]
            print(".".join(sub), field, "  ".join(f"{a}->{b}: {s:+.2f}" for a, b, s in zip(ds, ds[1:], steps)))
    print("\n## kurtosis of alpha_pre per live block (seeds pooled, each block standardised): Gaussian 3")
    for sub in SUB:
        z = np.concatenate([(lambda g: g / g.std())(np.array([run[(*sub, i)]["alpha_pre"] for run in data[d]]))
                            for d in depths for i in range(1, d)])
        print(".".join(sub), f"{np.mean(z ** 4):.2f} over {len(z)}")
    print("\n## pooled row (the checker's param row: per seed, the mean square over the blocks), engine -2.00; gate: "
          f"allowance {SMALL_SIZES} + t margin at {LEVEL:.1e}; 'planted': each depth's gradients times L^(1/2)")
    x = np.log(np.array(fit_depths, dtype=float))
    print("| row | checker (all blocks) | log seed-mean (all blocks) | log seed-mean (null blocks out) | planted |")
    print("|---|---|---|---|---|")
    for sub in SUB:
        for field in FIELDS:
            first = 1 if sub in NULL_FIRST else 0
            pooled = [ms(d, sub, field).mean(1) for d in fit_depths]
            live = [ms(d, sub, field)[:, first:].mean(1) for d in fit_depths]
            planted = [y * d for y, d in zip(live, fit_depths)]
            cells = []
            for kind, y in (("checker", pooled), ("mean", pooled), ("mean", live), ("mean", planted)):
                s, se = (fit(x, y, 2, varying=False)[:2] if kind == "checker" else log_mean_slope(fit_depths, y))
                cells.append(f"{s:+.2f} se {se:.3f} {'FAIL' if gate(s, se, len(y[0])) else 'pass'}")
            print(f"| {'.'.join(sub)} {field} | " + " | ".join(cells) + " |")
