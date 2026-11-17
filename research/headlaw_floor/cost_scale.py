"""Cost of the exact lognormal-moment contractions vs T, and the idea 1 / idea 2 brackets at T = 128, 256 on selected
rows and pairs (all T^2/2 entries are out of reach on this CPU; the measured exponents give the full-matrix cost)."""
import os
import time
import numpy as np
from hl_common import D, check, summary, cov_C, R_of, centering, batch_moments, bracket_same, chi_nodes
from floor import cross_row, same_row
from stieltjes import brackets_from_moments

QUICK = os.environ.get("QUICK") == "1"
T0 = time.time()


def tprint(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def time_moment(p, degs, rows=1, reps=2):
    R = R_of(cov_C(max(p, 2)))
    sizes = [p] * rows
    bl = centering(R, sizes)
    Sig = np.block([[0.1 * bl[i][j] for j in range(rows)] for i in range(rows)])[None]
    best = 1e9
    for _ in range(reps):
        t1 = time.perf_counter()
        batch_moments(Sig, sizes, 0, rows - 1, R[:p, :p], [degs])
        best = min(best, time.perf_counter() - t1)
    return best


def fit(ps, ts):
    lp, lt = np.log(ps), np.log(ts)
    return np.polyfit(lp[-3:], lt[-3:], 1)[0]


print("=== Part 1: time per outer node of one exact moment E[num Z^k] (single row) / E[num Z_t^i Z_s^j] (pair) ===")
grid = {(1, (1,)): (16, 32, 64, 128, 256), (1, (2,)): (16, 32, 64, 128, 256), (1, (3,)): (8, 16, 32, 48, 64),
        (1, (4,)): (8, 16, 24, 32, 40), (2, (1, 1)): (16, 32, 64, 128, 256), (2, (2, 0)): (16, 32, 64, 128)}
if QUICK:
    grid = {k: v[:3] for k, v in grid.items()}
EXP = {}
for (rows, degs), ps in grid.items():
    ts = [time_moment(p, degs, rows) for p in ps]
    e = fit(np.array(ps, float), np.array(ts))
    EXP[(rows, degs)] = (e, ps[-1], ts[-1])
    print(f"   rows={rows} degs={degs}: " + ", ".join(f"p={p}: {t * 1e3:.2f} ms" for p, t in zip(ps, ts)) + f"  -> exponent {e:.2f} (last 3)")
print("   predicted clique exponent: k + 2 for one row (k Z-indices + 2 numerator indices), i + j + 2 for a pair")

print("\n=== Part 2: brackets at T = 128, 256 on selected rows (theta = 1) ===")
for T in ((128, 256) if not QUICK else (64,)):
    R = R_of(cov_C(T))
    for t in (3, 15, T // 2 - 1, T - 1):
        p = t + 1
        t1 = time.time()
        K_ = centering(R, [p])[0][0]
        u, w, tail = chi_nodes(24, 9.0)
        s = R[t, t] * u ** 2 / D ** 2
        Sig = s[:, None, None] * K_[None]
        kmax = 3 if p <= 128 else 2
        mom = batch_moments(Sig, [p], 0, 0, R[:p, :p], [(k,) for k in range(kmax + 1)], chunk=4 if p > 64 else 64)
        m = (np.exp(np.diagonal(Sig, axis1=1, axis2=2) / 2) / p).sum(1)
        lo, up = bracket_same(mom, m, 2, 2)
        F2 = (w @ np.clip(lo, 0, 1), w @ np.clip(up, 0, 1) + tail)
        line = f"   T={T} t={t}: idea1 n=2 [{F2[0]:.8f}, {F2[1]:.8f}] width/entry {(F2[1] - F2[0]) / F2[0]:.2e}"
        for K in range(2, kmax + 1):
            lt, ut_ = bracket_same(mom, m, 2, K - K % 2)
            br = np.array([brackets_from_moments([mom[(k,)][i] for k in range(K + 1)], m[i], K) or (lt[i], ut_[i]) for i in range(len(u))])
            S = (w @ np.clip(br[:, 0], 0, 1), w @ np.clip(br[:, 1], 0, 1) + tail)
            line += f"; Stieltjes K={K} width/entry {(S[1] - S[0]) / S[0]:.2e}"
        tprint(line + f"  ({time.time() - t1:.1f}s)")
    for t, s_ in ((T - 1, T - 2), (T - 1, T // 2), (T // 2, T // 2 - 1)):
        if T == 256:   # one pair needs a (64 nodes x 65536 tuples x 512) array per chunk (~17 GB): killed; cost from Part 1 instead
            break
        t1 = time.time()
        nq, nr = (10, 6) if T == 256 else (12, 6)
        br, mn = cross_row(R, t, s_, 1.0, nq=nq, nr=nr, lowers=("tangent",))
        lo, up = br["tangent"]
        tprint(f"   T={T} pair ({t},{s_}): idea1 n=2 tangent [{lo:.8f}, {up:.8f}] half-width/entry {(up - lo) / (up + lo):.2e} "
               f"({time.time() - t1:.1f}s, {nq}x{nq}x{nr} nodes)")

print("\n=== Part 3: full-matrix cost extrapolation (flop-model from the measured per-node times) ===")
for T in (32, 128, 256):
    e1, p1, t1 = EXP[(1, (2,))]
    e2, p2, t2 = EXP[(2, (1, 1))]
    diag = sum(t1 * ((t + 1) / p1) ** e1 for t in range(T)) * 24 * 3            # 3 moments k <= 2, 24 chi nodes
    cross = sum(t2 * ((max(t, s) + 1) / p2) ** e2 for t in range(T) for s in range(t)) * 1024 * 5   # ~5 moments, 16x16x4-ish nodes
    print(f"   T={T}: same-row n=2 (all rows) ~{diag:.1e} s; cross n=2 (all pairs, 1024 nodes) ~{cross:.1e} s")
summary()
