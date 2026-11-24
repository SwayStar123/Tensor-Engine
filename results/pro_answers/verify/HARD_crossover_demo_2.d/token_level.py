"""Focus 3, part C: the Gaussian-row token-level count at the demo batch (256 x 1024 uses) on real text.
Per batch the estimand is exact given the (input, target) counts N (answer T3.2): for a Gaussian readout row w at the
uniform softmax the summed cotangent of input id u is D_u = c_u mean(w) - (N w)_u and 1/P_eff = E[sum c_u D_u^2 / sum D_u^2] / T.
Laws: windows (real), pairs (i.i.d. (input, next) pairs: the declared bigram law, no context), independent (i.i.d.
inputs and i.i.d. targets from the unigram: what PR #418's `collisions(..., targets=)` states), uniform targets.
Usage: token_level.py   (REF_TOKENS, PR418)"""
import os
import sys

import numpy as np
from scipy import sparse

VOCAB, BATCH, SEQ, ROWS = 50304, 256, 1024, 512
data = np.load(os.environ["REF_TOKENS"], mmap_mode="r")
total = BATCH * SEQ


def draw(law, rng):
    if law == "windows":
        w = np.stack([np.asarray(data[o:o + SEQ + 1], dtype=np.int64) for o in rng.integers(0, len(data) - SEQ - 2, BATCH)])
        return w[:, :-1].ravel(), w[:, 1:].ravel()
    at = rng.integers(0, len(data) - 1, total)
    x = np.asarray(data[np.sort(at)], dtype=np.int64)
    if law == "pairs":
        return x, np.asarray(data[np.sort(at) + 1], dtype=np.int64)
    if law == "independent":
        return x, np.asarray(data[np.sort(rng.integers(1, len(data), total))], dtype=np.int64)
    return x, rng.integers(0, VOCAB, total)


def inverse(x, y, rng):
    ids, ix = np.unique(x, return_inverse=True)
    n = sparse.csr_matrix((np.ones(total), (ix, y)), shape=(len(ids), VOCAB))
    c = np.asarray(n.sum(1)).ravel()
    w = rng.standard_normal((VOCAB, ROWS))
    d = c[:, None] * w.mean(0) - n @ w
    return float(((c[:, None] * d * d).sum(0) / (d * d).sum(0)).mean() / total)


if __name__ == "__main__":
    for law in ("windows", "pairs", "independent", "uniform"):
        vals = [1 / inverse(*draw(law, np.random.default_rng(100 * seed + 1)), np.random.default_rng(seed)) for seed in range(8)]
        print(f"{law:12s} P_eff {np.mean(vals):6.2f} +- {np.std(vals, ddof=1) / np.sqrt(len(vals)):.2f} (8 batches)  "
              f"h {np.pi * np.mean(vals) / 2 - 1:.1f}", flush=True)
    sys.path.insert(0, os.environ["PR418"])
    from tensor_engine import effective_positions
    counts = np.bincount(np.asarray(data, dtype=np.int64), minlength=VOCAB).astype(float)
    p = counts / counts.sum()
    print(f"unigram: pi_2 {float(p @ p):.6f}  1/pi_2 {1 / float(p @ p):.1f}  p_max {p.max():.5f}")
    for label, kwargs in (("PR #418 collisions, targets = unigram", {"targets": p}), ("PR #418 collisions, no targets", {})):
        e = effective_positions.collisions(BATCH, SEQ, tokens=p, **kwargs)
        print(f"{label}: P_eff {1 / e.inverse:.2f}  (error {e.error:.2g} on 1/P_eff, bracket {e.bracket})", flush=True)
