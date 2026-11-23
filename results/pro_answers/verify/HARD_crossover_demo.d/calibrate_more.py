"""calibrate.py's null at n = 256 on 32 seeds: is the +0.1 a bias of the detector or noise? Compares the mean of
the coherent excess (the law is exact for its expectation over the embedding) and the mean log ratio."""
import math
import numpy as np
import calibrate as c

for n in (64, 256, 1024):
    rows = np.array([c.draw(100 + seed, n, 0.5) for seed in range(32)])
    law, detector = rows[:, 0], rows[:, 1]
    excess_ratio = (1 / detector).mean() / (1 / law).mean()
    log_ratio = np.log(detector / law)
    print(f"n {n}: mean 1/P_eff detector over law {excess_ratio:.3f}; mean log(detector/law) {log_ratio.mean():+.3f}"
          f" +- {log_ratio.std(ddof=1) / math.sqrt(32):.3f}; per-seed sd {log_ratio.std(ddof=1):.3f}")
