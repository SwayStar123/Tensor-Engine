"""P93 §12 at m = n = 1000, k = 31: time of one SVD and of one matrix-free H_0 application on this machine (4 cores),
the flop count (65), and the Lanczos step table (44)."""
import time
import numpy as np
from cert93 import Sample, lanczos_steps

rng = np.random.default_rng(933)
n = 1000
G = rng.standard_normal((n, n))
t0 = time.time()
smp = Sample(G)
t_svd = time.time() - t0
H = rng.standard_normal((n, n))
t0 = time.time()
for _ in range(5):
    smp(H)
t_app = (time.time() - t0) / 5
print(f"1000x1000: Sample (SVD + tables) {t_svd:.2f} s, one H_0 application {t_app:.3f} s")
assert 8e9 * 1000 * 231 == 1.848e15
for N, t in ((1000, 200),):
    print(f"(65) N={N}, t={t}: {8e9 * N * (31 + t):.4g} flops; measured-time estimate {N * t_svd + N * (31 + t) * t_app:.3g} s")
for r, claim in ((1e-1, 109), (1e-2, 357), (1e-3, 1176)):
    s = lanczos_steps(1.0, r, 999969, 1e-6)
    print(f"(44) e/M0={r:g}: {s} steps (claim {claim})")
    assert s == claim
