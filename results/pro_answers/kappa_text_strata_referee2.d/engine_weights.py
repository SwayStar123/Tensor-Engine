"""Claim 7 (weights): the engine's strata.weights on a stream prefix against text_strata.model (circularised, its N
patched), and the time of one k-iteration of the engine's loop on the full stream (it loops over all 8193 k)."""
import sys
import time

import numpy as np

sys.path.insert(0, "/home/user/wt-stream")
sys.path.insert(0, "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d")
import text_strata  # noqa: E402
from scipy import stats  # noqa: E402
from tensor_engine.assumptions import DataLaw  # noqa: E402
from tensor_engine.tp import strata  # noqa: E402

stream = np.load(text_strata.HERE / "data" / "stream.npy").astype(np.int64)
for length, n in ((20000, 64), (200000, 256)):
    ids = stream[:length]
    t = time.time()
    eng = strata.weights(DataLaw(stream=tuple(ids.tolist()), vocab=50304), n)
    te = time.time() - t
    text_strata.N = n
    ref = text_strata.model(np.append(ids, ids[0]))[0]
    print(f"prefix {length}, N {n}: max|engine - text_strata| {np.abs(eng - ref).max():.2e}, sum {eng.sum():.12f}, "
          f"engine {te:.0f} s")
pairs, counts = np.unique(stream * 50304 + np.roll(stream, -1), return_counts=True)
p = counts / len(stream)
t = time.time()
stats.binom.pmf(5000, 8192, p)
for _ in range(12):
    stats.binom.cdf(3, 8192 - 5000, p)
print(f"full stream: one k of the engine loop ~{time.time() - t:.1f} s; x 8193 k ~{(time.time() - t) * 8193 / 3600:.1f} h")
