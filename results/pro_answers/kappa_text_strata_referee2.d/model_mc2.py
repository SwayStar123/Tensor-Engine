"""Claim 1: a second, longer model-only Monte Carlo (fresh seed) against the enumerated w2, full-covariance chi2."""
import json
import sys

import numpy as np

from model_mc import D, K, N, tally


def main(batches):
    w2 = np.asarray(json.loads((D / "text_strata.json").read_text())["w2"]).ravel()
    stream = np.load(D / "data" / "stream.npy").astype(np.int64)
    pairs, cnt = np.unique(stream[:-1] * K + stream[1:], return_counts=True)
    cdf = np.cumsum(cnt / cnt.sum())
    rng = np.random.default_rng(777)
    mc = np.zeros((batches, 36))
    for b in range(batches):
        draw = pairs[np.minimum(np.searchsorted(cdf, rng.random(2 * N)), len(pairs) - 1)]
        mc[b] = tally(draw[:N] // K, draw[:N] % K, draw[N:] // K, draw[N:] % K)
    mc = np.concatenate([mc, np.load("model_mc.npz")["mc"]])
    m = mc.mean(0)
    live = np.flatnonzero(mc.std(0) > 0)[1:]
    cov = np.cov(mc[:, live].T) / len(mc)
    d = (m - w2)[live]
    z = d / np.sqrt(np.diag(cov))
    print(f"model MC {len(mc)} batches (incl. the first 1500): full-cov chi2 {d @ np.linalg.solve(cov, d):.1f} on "
          f"{len(live)} dof; max|z| {np.abs(z).max():.2f}; max|diff| {np.abs(d).max():.2e}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
