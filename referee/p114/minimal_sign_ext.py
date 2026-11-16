"""Extension of minimal_sign.py to larger m for one (K, m): prints m(A/Ainf-1), m(B/Binf-1) with standard errors."""
import sys
import numpy as np
import minimal_sign as ms

K, m, N, seed = (int(a) for a in sys.argv[1:5])
ms.rng = np.random.default_rng(seed)
d = ms.draws(K, m, N)
A0m, B0m = ms.zero_logit(K, m)
Ainf, Binf = ms.GAM * np.sqrt((K - 1) / K), ms.GAM ** 2 / K
ya, yb = d[:, 0] - d[:, 2] + A0m, d[:, 1] - d[:, 3] + B0m
print(f"K={K} m={m} N={N} seed={seed}: mA {m * (ya.mean() / Ainf - 1):.5f} {m * ya.std() / np.sqrt(N) / Ainf:.5f} "
      f"mB {m * (yb.mean() / Binf - 1):.5f} {m * yb.std() / np.sqrt(N) / Binf:.5f}", flush=True)
