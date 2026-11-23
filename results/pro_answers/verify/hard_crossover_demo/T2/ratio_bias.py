"""Step-1 check: the T=1 gap in mc_*.out is the ratio-of-expectations bias (P161 row 6), not a law failure."""
import numpy as np
from mc import zipf, kernel
rng = np.random.default_rng(0)
p = zipf(2048); P = 1024
for name, lam in [("B_zipf_noise", 0.0), ("E_shared_dir (noise part only)", 0.1)]:
    cnt = rng.multinomial(P, p, size=20000).astype(float)
    b = np.sqrt(cnt) * rng.standard_normal(cnt.shape)
    w = (1 - lam) * np.sum(b * b, 1) + lam * b.sum(1) ** 2
    k2 = ((1 - lam) * b + lam * b.sum(1, keepdims=True)) ** 2 @ p      # fresh token ~ p
    er = np.mean(k2 / w); re = np.mean(k2) / np.mean(w)
    se = np.std(k2 / w) / np.sqrt(len(w))
    print(f"{name}: fresh 1/P_x  expectation of ratio {er:.6f} (se {se:.6f})  ratio of expectations {re:.6f}  kernel() {kernel(p, 0*p, 1+0*p, lam, P)['inv_px']:.6f}  -> coherent term x{er/re:.3f}")
