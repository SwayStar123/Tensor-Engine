"""Cost of one conditional r=4 moment (one query node): multiset enumeration vs exact BLAS O(T^4) vs 5-contraction O(T^3).
Single thread, best of 3. Cross-row-like generic roles (t,s,t,s) with row sizes (T, T-1) from the toy R; r=3 (E[N Z]) too."""
import itertools
import math
import time
import tracemalloc
import numpy as np
import headlaw as hl
import k4_lib as L
from common import check, summary

D, TH = 8, 1.0
TS = (32, 64, 128, 256)


def best(f, n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return min(ts), out


def setup(T):
    R = hl.R_of(hl.cov_C(T), hl.EPS)
    nt, ns = T, T - 1
    Ht, Hs = np.eye(nt) - 1.0 / nt, np.eye(ns) - 1.0 / ns
    A = (Ht @ R[:nt, :nt] @ Ht.T, Ht @ R[:nt, :ns] @ Hs.T, Hs @ R[:ns, :ns] @ Hs.T)
    return R, nt, ns, A


def clique(R, nt, ns, A, g, cols):
    c = TH ** 2 / D ** 2
    S = c * np.block([[g[0] * A[0], g[1] * A[1]], [g[1] * A[1].T, g[2] * A[2]]])
    return L.Clique(S, [nt, ns], cols, R[:nt, :ns])


def r3(c):
    """Exact r=3: sum_{a,b} u_a u_b B_ab (K_ac diag(u_c) K_bc^T)_{ab}; vertices (t, s, t)."""
    P = (c.K[(0, 2)] * c.u[2]) @ c.K[(1, 2)].T
    return np.sum(np.outer(c.u[0], c.u[1]) * c.B * P)


# ---- multiset enumeration (same-row-style table: per-node cost is exp + dot over all multisets), float64
def tuples(n):
    S = math.comb(n + 3, 4)
    it = itertools.chain.from_iterable(itertools.combinations(range(n + 3), 4))
    idx = np.fromiter(it, np.int16, 4 * S).reshape(S, 4) - np.arange(4, dtype=np.int16)
    return idx


def mtable(Rt, A, idx, chunk=2_000_000):
    n = Rt.shape[0]
    S = len(idx)
    qf, cnt = np.empty(S), np.empty(S)
    for c0 in range(0, S, chunk):
        ii = idx[c0:c0 + chunk].astype(np.int64)
        q = np.zeros(len(ii))
        k = np.zeros(len(ii))
        for a in range(4):
            for b in range(4):
                q += A[ii[:, a], ii[:, b]]
                if a != b:
                    k += Rt[ii[:, a], ii[:, b]]
        qf[c0:c0 + chunk], cnt[c0:c0 + chunk] = q, k
    # log(a^r / r!) * 2! with a = 1/n
    ii = idx.astype(np.int64)
    mult = np.ones(S)
    cur = np.ones(S)
    for a in range(1, 4):
        cur = np.where(ii[:, a] == ii[:, a - 1], cur + 1, 1)
        mult *= cur            # product of run lengths gives prod r_x! for sorted tuples
    lc = -4 * math.log(n) - np.log(mult) + math.log(2)
    return lc, qf, cnt


def mnode(tab, c):
    lc, qf, cnt = tab
    return np.sum(np.exp(lc + c * qf) * cnt)


def main():
    # correctness: same-row T=32 table vs oracle
    R = hl.R_of(hl.cov_C(32), hl.EPS)
    t = 31
    H = np.eye(32) - 1.0 / 32
    A = H @ R @ H.T
    tab = mtable(R, A, tuples(32))
    rho2 = 8.0
    M = mnode(tab, TH ** 2 * rho2 / (2 * D ** 2))
    Mo = float(hl.SameRow(R, t, 2).moments(rho2)[0][2])
    check("multiset table (own, float64) == hl.SameRow", abs(M - Mo) < 1e-10 * Mo, f"{M:.12e} vs {Mo:.12e}")

    rows = {}
    for T in TS:
        R, nt, ns, A = setup(T)
        g = (8.0, 2.8, 8.0)
        cols = [0, 1, 0, 1]
        c = clique(R, nt, ns, A, g, cols)
        tp, _ = best(lambda: clique(R, nt, ns, A, g, cols))
        t5, M5 = best(lambda: (L.telescope(c), L.cs_bounds(c)[0]))
        tb, Mb = best(lambda: L.exact_M(c), 3 if T < 256 else 3)
        t3, _ = best(lambda: r3(c))
        # r=3 prep ~ 3 exps; included separately
        trace_peak = {}
        for name, f in (("5c", lambda: (L.telescope(c), L.cs_bounds(c)[0])), ("blas", lambda: L.exact_M(c))):
            tracemalloc.start()
            f()
            trace_peak[name] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        check(f"M-Mhat resid T={T}", abs(Mb - M5[0] - L.omitted(c)[0]) < 1e-11 * Mb, f"rel omitted {abs(Mb-M5[0])/Mb:.2e}")
        # multiset (same-row table at prefix T)
        Rt = R[:T, :T]
        Ht = np.eye(T) - 1.0 / T
        At = Ht @ Rt @ Ht.T
        S = math.comb(T + 3, 4)
        if T <= 128:
            t0 = time.perf_counter()
            tab = mtable(Rt, At, tuples(T))
            tbuild = time.perf_counter() - t0
            tm, _ = best(lambda: mnode(tab, 8.0 * TH ** 2 / (2 * D ** 2)))
            mem = sum(x.nbytes for x in tab)
            note = f"measured (table build {tbuild:.0f}s, excluded)"
            per_state = tm / S
        else:
            tm = per_state * S
            mem = 3 * 8 * S
            note = "extrapolated: per-state cost x C(T+3,4) (arrays not materialised)"
        rows[T] = dict(prep=tp, five=t5, blas=tb, r3=t3, multi=tm, mem_m=mem, mem5=trace_peak["5c"], memb=trace_peak["blas"], S=S)
        print(f"T={T}: states C(T+3,4)={S:,}; multiset {tm:.4g}s [{note}]; BLAS {tb:.4g}s; 5-contraction+bound {t5:.4g}s; "
              f"kernel prep (6 exp) {tp:.4g}s; r=3 exact {t3:.4g}s; mem multiset {mem/1e6:.0f}MB, BLAS {trace_peak['blas']/1e6:.1f}MB, 5c {trace_peak['5c']/1e6:.1f}MB", flush=True)
    Ts = np.array(TS, float)
    for k, lab in (("multi", "multiset"), ("blas", "exact BLAS"), ("five", "5-contraction"), ("r3", "r=3 exact")):
        y = np.array([rows[T][k] for T in TS])
        sl = np.polyfit(np.log(Ts), np.log(y), 1)[0]
        sl2 = np.polyfit(np.log(Ts[1:]), np.log(y[1:]), 1)[0]
        print(f"fitted exponent {lab}: {sl:.2f} (T=32..256), {sl2:.2f} (T=64..256)")
    # per-multiset-state cost
    print(f"multiset per-state cost (T=128 measured): {per_state*1e9:.1f} ns")

    # ---- extrapolation
    T = 256
    t4_5, t4_b, t3_, tm256 = rows[T]["five"], rows[T]["blas"], rows[T]["r3"], rows[T]["multi"]
    nodes = 12 * 8 * 12
    n4, n3, n2 = 9, 6, 3
    pairs = [(nt, ns) for nt in range(1, T + 1) for ns in range(1, nt)]
    print(f"\npairs (t>s): {len(pairs)} ; moments per Wishart node of one pair's n=2 two-floor bracket (mixed N/Qt/Qs x (i,j), i+j<=2): r=4: {n4}, r=3: {n3}, r=2: {n2}")
    fac = np.mean([((a + b) / 2 / T) ** 3 for a, b in pairs])
    fac4 = np.mean([(a * b * (a + b) / 2 / T ** 3) for a, b in pairs])
    print(f"mean prefix cubic factor over pairs <((nt+ns)/2T)^3> = {fac:.3f}")
    for lab, c4, c3 in (("5-contraction", t4_5, t3_), ("exact BLAS", t4_b, t3_)):
        one_full = nodes * (n4 * c4 + n3 * c3)
        print(f"{lab}: one pair, full prefix: {one_full:,.0f} s; all {len(pairs)} pairs, full-prefix upper bound {one_full*len(pairs):.3e} s; prefix-averaged {one_full*len(pairs)*fac:.3e} s")
    # multiset all-pairs: states per node = sum over the 18 moments
    def states(nt, ns):
        mc = lambda n, b: math.comb(n + b - 1, b)
        tot = 0
        for i in range(3):
            for j in range(3 - i):
                tot += mc(nt, i + 1) * mc(ns, j + 1) + mc(nt, i + 2) * mc(ns, j) + mc(nt, i) * mc(ns, j + 2)
        return tot
    stot = sum(states(a, b) for a, b in pairs)
    print(f"multiset: states per Wishart node summed over all pairs: {stot:.3e}; x {nodes} nodes x per-state cost {per_state*1e9:.1f} ns (x~2 for 3 qf terms) -> {stot*nodes*per_state:.3e} s (x2: {2*stot*nodes*per_state:.3e} s)")
    print(f"states for one pair (T=256,255): {states(256,255):.3e} -> {states(256,255)*nodes*per_state:.3e} s per pair")
    # same-row: 40 chi nodes, one r=4 + one r=3 per row
    sr = sum(((t + 1) / T) ** 3 for t in range(T))
    print(f"same-row, 40 chi nodes: rows' cubic sum {sr:.1f} full-T equivalents; 5-contraction {40*sr*(t4_5+t3_):,.0f} s; BLAS O(T^4) {40*sum(((t+1)/T)**4 for t in range(T))*t4_b + 40*sr*t3_:,.0f} s; multiset {40*sum(math.comb(t+4,4) for t in range(T))*per_state:,.3e} s")
    print("floor report all-pairs cost: 2.6e7 s")
    summary()


main()
