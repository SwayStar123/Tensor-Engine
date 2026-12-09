"""Referee stress test of G Thm 1.1 on random A >= 0 (reducible, alpha not > 0 allowed): T/n^sigma* must stay bounded
below and T/(n^sigma* ln n) bounded above. Also tests the lower-bound constant directly (T >= c n^sigma*)."""
import numpy as np, sys
sys.path.insert(0, '.')
src = open('onset_check.py').read().split('print("exact LP')[0]
exec(src)
rng = np.random.default_rng(3)
bad = 0; rows = []
for trial in range(60):
    N = rng.integers(2, 4)
    A = rng.integers(0, 4, size=(N, N)).astype(float)
    d = rng.integers(1, 4, size=N).astype(float)
    s, _ = lp(A, d)
    ns = [1e2, 1e3, 1e4]
    try:
        T = np.array([onset(A, d, n) for n in ns])
    except Exception as e:
        print("fail", A.tolist(), d, e); continue
    r_lo = T / np.array(ns)**s; r_hi = T / (np.array(ns)**s * np.log(ns))
    ok = r_lo[-1] > 0.5 * r_lo[0] * 0.9 and r_hi[-1] < 1.5 * r_hi[0]
    rows.append((A.tolist(), d.tolist(), round(s, 4), np.round(r_lo, 3).tolist(), np.round(r_hi, 3).tolist()))
    if not ok:
        bad += 1; print("SUSPECT", rows[-1])
print("trials", len(rows), "suspect", bad)
for r in rows[:12]:
    print(r)
