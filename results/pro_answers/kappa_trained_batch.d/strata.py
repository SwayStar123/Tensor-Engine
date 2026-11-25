"""Exact stratum weights of a held-out token by the count n of its id among the step batch's N positions, under the
engine's data law (`assumptions.DataLaw`: ids i.i.d. from the unigram law p, here FineWeb-Edu's measured counts):

    P(n) = sum_i p_i Binom(N, p_i)(n)     (finite enumeration over the 50304 ids, float64 log-space pmf)

Sampling error of the plug-in law: delete-one-file jackknife over the 8 parquet shards (documents cluster within a
shard; tokens within a document are not independent, so a multinomial se would understate it).

    python strata.py      -> strata.json, strata.log
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
VOCAB = 50304
BINS = [0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 10 ** 9]     # stratum j: BINS[j] <= n < BINS[j + 1]


def weights(p: np.ndarray, n: int) -> np.ndarray:
    """P(stratum j) for N = n step positions."""
    keep = p > 0
    p = p[keep]
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        hi = min(hi, n + 1)
        out.append(float((p * (stats.binom.cdf(hi - 1, n, p) - stats.binom.cdf(lo - 1, n, p))).sum()))
    return np.array(out)


def file_bounds() -> list[int]:
    """Cumulative token counts at the end of each shard, read from fetch_tokens.log."""
    ends = {}
    for line in (HERE / "fetch_tokens.log").read_text().splitlines():
        m = re.match(r".*000_(\d+)\.parquet \d+ \d+ (\d+)", line)
        if m:
            ends[int(m.group(1))] = int(m.group(2))
    return [0] + [ends[i] for i in sorted(ends)]


def main():
    stream = np.load(HERE / "data" / "stream.npy")
    bounds = file_bounds()
    counts = [np.bincount(stream[a:b], minlength=VOCAB) for a, b in zip(bounds[:-1], bounds[1:])]
    total = sum(counts)
    out = {"tokens": int(total.sum()), "files": len(counts), "bins": BINS[:-1]}
    for n in (8192, 262144, 32, 64, 128):
        w = weights(total / total.sum(), n)
        jack = np.array([weights((total - c) / (total - c).sum(), n) for c in counts])
        f = len(counts)
        se = np.sqrt((f - 1) / f * ((jack - jack.mean(0)) ** 2).sum(0))
        out[str(n)] = {"P": w.tolist(), "jackknife_se": se.tolist()}
        print(f"N = {n}: " + "  ".join(f"[{lo},{hi}) {x:.5f}±{s:.1e}" for lo, hi, x, s in
                                       zip(BINS[:-1], BINS[1:], w, se)), flush=True)
    p = total / total.sum()
    out["sum_p2"] = float((p * p).sum())
    (HERE / "strata.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
