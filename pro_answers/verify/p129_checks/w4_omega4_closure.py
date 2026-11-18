"""(vi) closure defect with and without the theta^4 term; (vii) cost of omega4."""
import sys, time
import numpy as np
from common import check, summary, R_of
from headlaw import cov_C, causal_a, omega0, omega2, mc_truth, EPS
from w4_omega4 import omega4

mode = sys.argv[1]
if mode == "closure":
    for T, N, ths in ((8, 1_000_000, (1.0,)), (32, 200_000, (1.0,)), (8, 300_000, (0.5, 1.5, 2.0))):
        C = cov_C(T); R = R_of(C, EPS); a = causal_a(T)
        O0, O2, O4 = omega0(a, R), omega2(a, R), omega4(R)
        for th in ths:
            t0 = time.time()
            tr, se = mc_truth(C, th, N, 11 + T)
            c2 = O0 + th ** 2 * O2
            c4 = c2 + th ** 4 * O4
            e2, e4 = np.abs(tr - c2), np.abs(tr - c4)
            i2 = np.unravel_index(e2.argmax(), e2.shape)
            print(f"T={T} th={th} N={N} ({time.time()-t0:.0f}s): max|O|={np.abs(tr).max():.4f} max|th^2 O2|={np.abs(th**2*O2).max():.3e} max|th^4 O4|={np.abs(th**4*O4).max():.3e}; "
                  f"closure err (O0+O2) max={e2.max():.3e} at {i2}; with O4 max={e4.max():.3e}; max SE={se.max():.1e}; "
                  f"ratio {e4.max()/e2.max():.3f}; mean |err| {e2.mean():.3e} -> {e4.mean():.3e}", flush=True)
            # error at the worst O2-closure entry and the signed residual vs th^4 O4 (noise-aware)
            res = tr - c2
            corr = (res * th ** 4 * O4).sum() / (th ** 4 * O4 * th ** 4 * O4).sum()
            print(f"   regression of (truth-closure2) on th^4 O4: slope {corr:.3f}; remainder after O4 (max) {e4.max():.3e}; remainder/err2 {e4.max()/e2.max():.3f}; (SE-limited floor {3*se.max():.1e})", flush=True)
            check(f"(vi) O4 reduces the closure defect T={T} th={th}", e4.max() < e2.max(), f"{e2.max():.3e} -> {e4.max():.3e}")
    summary()
else:
    for T in (32, 64, 128, 256):
        R = R_of(cov_C(T), EPS)
        t0 = time.time(); omega4(R); dt = time.time() - t0
        print(f"T={T}: omega4 {dt:.2f}s", flush=True)
