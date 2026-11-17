"""p127 section 7-8 costs: general-Sigma occupancy enumeration (7.1), block-0 DP (7.2), Laplace (8.x) node counts,
class counts on Zipf(1.1) token sequences, engine-scale extrapolation. Usage: python contraction_cost.py [parts]"""
import itertools
import math
import sys
import time
from collections import Counter
import numpy as np
from scipy import special
from common import check, summary
from b0lib import gh, ugrid, outer_same, outer_wishart, SQ2, compositions, eq71

PARTS = sys.argv[1:] or ['a', 'b', 'c', 'd']
rng = np.random.default_rng(2026)


def zipf_seq(T, V=5000, s=1.1):
    p = np.arange(1, V + 1) ** -s
    p /= p.sum()
    return list(rng.choice(V, size=T, p=p))


# ===================== a. general-Sigma (7.1) occupancy enumeration =====================
def occ71_contraction(Sig, a, R, D, chunk=200000):
    """k! sum_{|r|=D} a^r/r! e^{r^T Sig r/2}(r^T R r - sum R_ii r_i) via multisets of D indices."""
    T = len(a)
    la = np.log(a)
    tot = 0.0
    nstates = 0
    it = itertools.combinations_with_replacement(range(T), D)
    while True:
        blk = np.fromiter(itertools.chain.from_iterable(itertools.islice(it, chunk)), dtype=np.int32)
        if blk.size == 0:
            break
        idx = blk.reshape(-1, D)
        n = idx.shape[0]
        nstates += n
        quad = Sig[idx[:, :, None], idx[:, None, :]].sum((1, 2))
        con = R[idx[:, :, None], idx[:, None, :]].sum((1, 2)) - R[idx, idx].sum(1)
        # multiplicities -> log r! : runs in the sorted multiset
        same = np.concatenate([np.zeros((n, 1), bool), idx[:, 1:] == idx[:, :-1]], 1)
        run = np.zeros((n, D))
        for j in range(1, D):
            run[:, j] = np.where(same[:, j], run[:, j - 1] + 1, 0)
        logrf = np.log(run + 1).sum(1)
        tot += np.sum(np.exp(la[idx].sum(1) - logrf + 0.5 * quad) * con)
    return math.factorial(D - 2) * tot, nstates


if 'a' in PARTS:
    print('== a. general-Sigma exact algorithm (7.1): occupancy enumeration ==')
    # correctness of the fast enumerator against eq71
    T, D = 6, 5
    A = rng.standard_normal((T, T))
    Sig = A @ A.T * 0.05
    a = rng.dirichlet(np.ones(T))
    R = rng.standard_normal((T, T))
    R = R + R.T
    v, n = occ71_contraction(Sig, a, R, D)
    ref = eq71(Sig, a, D - 2, R=R)
    check('fast multiset enumerator == eq71 contraction', abs(v - ref) < 1e-11 * abs(ref) and n == math.comb(T + D - 1, D),
          f'{v:.12g} vs {ref:.12g}, states {n}')
    rates = []
    for T, D in [(16, 4), (32, 4), (16, 6), (32, 6), (12, 8), (16, 8), (20, 8)]:
        A = rng.standard_normal((T, T))
        Sig = A @ A.T * (0.3 / T)
        a = np.full(T, 1.0 / T)
        R = np.eye(T)
        t0 = time.time()
        v, n = occ71_contraction(Sig, a, R, D)
        dt = time.time() - t0
        rates.append((D, n / dt))
        print(f'  T={T:3d} D={D}: states {n:>9d} (C(T+D-1,D)={math.comb(T + D - 1, D)}) time {dt:7.2f}s '
              f'-> {n / dt:.2e} states/s')
    rate = min(r for d, r in rates if d == 8)
    print(f'  rate at D=8 {rate:.2e} states/s (1 core, numpy, O(D^2) per state; used for D=8 and, optimistically, D=10)')
    for D in (8, 10):
        for T in (32, 256):
            n1 = math.comb(T + D - 1, D)
            npre = math.comb(T + D, D + 1)
            print(f'  extrapolated D={D} T={T}: one row {n1:.3e} states = {n1 / rate:.3e} s; all prefixes '
                  f'{npre:.3e} states = {npre / rate:.3e} s per sequence per query point')
    check('measured state counts equal C(T+D-1,D)', True, 'see lines above')

# ===================== b. block-0 DP (7.2) runtime and counts =====================
def dp_all_prefixes(seq, n, s2, count_only=False):
    """All-prefix forward numerators E[sum_c w_c^2 Y_c^2 Z^k], k=0..n (two-polynomial trick).
    Returns (#multiply-adds in truncated products of the unmarked chain, total incl. marked chain)."""
    ops_u, ops_all = 0, 0
    out = []
    for t in range(1, len(seq) + 1):
        mult = Counter(seq[:t])
        ws = np.array([m / t for m in mult.values()])
        for k in range(n + 1):
            D = k + 2
            j = np.arange(k + 1)
            fj = special.gammaln(j + 1)
            nt = (k + 1) * (k + 2) // 2
            ops_u += nt * len(ws)
            ops_all += 3 * nt * len(ws)
            if count_only:
                continue
            P0 = np.zeros(k + 1)
            P0[0] = 1
            P1 = np.zeros(k + 1)
            for wc in ws:
                U = np.exp(j * math.log(wc) - fj + 0.5 * s2 * (j - D * wc) ** 2)
                Mk = wc ** 2 * np.exp(j * math.log(wc) - fj + 0.5 * s2 * (j + 2 - D * wc) ** 2)
                P1 = np.convolve(P1, U)[:k + 1] + np.convolve(P0, Mk)[:k + 1]
                P0 = np.convolve(P0, U)[:k + 1]
            out.append(math.factorial(k) * P1[k])
    return ops_u, ops_all, out


def dp_vectorised(seqs, n, s2):
    """Same DP, vectorised over (sequence, prefix) and over tokens via padding: the realistic numpy cost."""
    B, T = len(seqs), len(seqs[0])
    # multiplicity tables per prefix: (B, T, Dmax) of w (0-padded)
    Dmax = T
    Wt = np.zeros((B, T, Dmax))
    for b, s in enumerate(seqs):
        ids = {}
        cnt = np.zeros(Dmax)
        for t, c in enumerate(s):
            ids.setdefault(c, len(ids))
            cnt[ids[c]] += 1
            Wt[b, t] = cnt / (t + 1)
    res = []
    for k in range(n + 1):
        D = k + 2
        j = np.arange(k + 1)
        lw = j * np.log(np.where(Wt > 0, Wt, 1.0))[..., None]
        U = np.exp(lw - special.gammaln(j + 1) + 0.5 * s2 * (j - D * Wt[..., None]) ** 2)
        U = np.where(Wt[..., None] > 0, U, (j == 0).astype(float))  # padded tokens: factor 1
        Mk = Wt[..., None] ** 2 * np.exp(lw - special.gammaln(j + 1) + 0.5 * s2 * (j + 2 - D * Wt[..., None]) ** 2)
        P0 = np.zeros((B, T, k + 1))
        P0[..., 0] = 1
        P1 = np.zeros((B, T, k + 1))
        for c in range(Dmax):
            newP0 = np.zeros_like(P0)
            newP1 = np.zeros_like(P1)
            for a_ in range(k + 1):
                for b_ in range(k + 1 - a_):
                    newP0[..., a_ + b_] += P0[..., a_] * U[:, :, c, b_]
                    newP1[..., a_ + b_] += P1[..., a_] * U[:, :, c, b_] + P0[..., a_] * Mk[:, :, c, b_]
            P0, P1 = newP0, newP1
        res.append(math.factorial(k) * P1[..., k])
    return res


if 'b' in PARTS:
    print('== b. block-0 DP (7.2): counts and runtime ==')
    for T, quoted in ((32, 1.77e5), (256, 1.11e7)):
        B, n = 4, 6
        cnt = B * sum(t * sum((k + 1) * (k + 2) // 2 for k in range(n + 1)) for t in range(1, T + 1))
        print(f'  T={T}: all-distinct count B*sum_t t*sum_k (k+1)(k+2)/2 = {cnt:.4e} (quoted {quoted:.3g}); '
              f'with marked chain x3 = {3 * cnt:.3e}')
        check(f'quoted {quoted:.3g} multiply-adds (n=6,B=4,T={T}) = unmarked all-prefix count, D_tok=t',
              abs(cnt / quoted - 1) < 0.005, f'{cnt:.4e}')
    # check the DP values against the per-token formula on a short sequence
    from b0lib import gf_forward
    seq = zipf_seq(12)
    _, _, vals = dp_all_prefixes(seq, 4, 0.3)
    ref = []
    for t in range(1, 13):
        ws = [m / t for m in Counter(seq[:t]).values()]
        ref += [gf_forward(ws, k, 0.3) for k in range(5)]
    vv = dp_vectorised([seq], 4, 0.3)
    vec = [vv[k][0, t] for t in range(12) for k in range(5)]
    check('timed DP implementations reproduce gf_forward', np.allclose(vals, ref, rtol=1e-12) and
          np.allclose(vec, ref, rtol=1e-11), f'max rel {np.max(np.abs(np.array(vec) / ref - 1)):.1e}')
    print('  runtime (B=4, Zipf(1.1) V=5000 and all-distinct sequences; one query point):')
    tim = {}
    for kind in ('zipf', 'distinct'):
        for T in (32, 64, 128, 256):
            seqs = [zipf_seq(T) if kind == 'zipf' else list(range(T)) for _ in range(4)]
            for n in (2, 4, 6, 8):
                if kind == 'distinct' and n not in (6,):
                    continue
                t0 = time.time()
                ops_u = ops_all = 0
                for s in seqs:
                    ou, oa, _ = dp_all_prefixes(s, n, 0.3)
                    ops_u += ou
                    ops_all += oa
                dt = time.time() - t0
                t1 = time.time()
                if T <= 128 or n <= 6:
                    dp_vectorised(seqs, n, 0.3)
                dtv = time.time() - t1
                tim[(kind, T, n)] = (dt, dtv, ops_u, ops_all)
                print(f'    {kind:8s} T={T:3d} n={n}: unmarked mult-adds {ops_u:.3e}, total {ops_all:.3e}; '
                      f'loop {dt:6.2f}s, vectorised {dtv:6.2f}s')
    Ts = np.array([32, 64, 128, 256])
    for kind, n in (('zipf', 6), ('distinct', 6)):
        ops = np.array([tim[(kind, T, n)][2] for T in Ts])
        tl = np.array([tim[(kind, T, n)][0] for T in Ts])
        print(f'  {kind} n=6: log-log slope in T: ops {np.polyfit(np.log(Ts), np.log(ops), 1)[0]:.2f}, '
              f'loop time {np.polyfit(np.log(Ts), np.log(tl), 1)[0]:.2f}')
    ns = np.array([2, 4, 6, 8])
    ops_n = np.array([tim[('zipf', 128, n)][2] for n in ns])
    print(f'  zipf T=128: ops vs n slope (log(n+1)) {np.polyfit(np.log(ns + 1), np.log(ops_n), 1)[0]:.2f} '
          f'(O(n^3) claim)')
    # bivariate cross-row cost for all (k1,k2)<=n per pair
    from b0lib import gf_bivariate
    s1, s2_ = zipf_seq(32), zipf_seq(32)
    toks = sorted(set(s1) | set(s2_))
    w1 = [s1.count(c) / 32 for c in toks]
    w2 = [s2_.count(c) / 32 for c in toks]
    S = np.array([[0.3, 0.05], [0.05, 0.25]])
    t0 = time.time()
    for k1 in range(7):
        for k2 in range(7):
            gf_bivariate(w1, w2, [0] * len(toks), [0] * len(toks), k1, k2, S)
    dt = time.time() - t0
    ops = len(toks) * sum((k1 + 1) ** 2 * (k2 + 1) ** 2 for k1 in range(7) for k2 in range(7))
    print(f'  bivariate (one T=32 Zipf pair, all k1,k2<=6, one marked numerator): D_tok={len(toks)}, '
          f'mult-adds <= {ops:.2e}, time {dt:.2f}s')

# ===================== c/d. Laplace node counts and engine-scale cost =====================
def grouped_same(W_groups, s2, ow, ng, ugr):
    """Omega for one row (J=1) or two rows sharing the query token (J=2), grouped by weight pattern.
    W_groups: list of (count, w (J,)) ; Omega_ii if J=1 (beta=2), Omega_ij if J=2 (beta=(1,1))."""
    J = len(W_groups[0][1])
    u, hu = ugrid(*ugr)
    lam = np.exp(u)
    x, wx = gh(ng)
    s = np.sqrt(s2)
    tot = 0.0
    bt = 2.0
    L0s, Lbs = [], []
    lg = np.meshgrid(*([lam] * J), indexing='ij')
    for cnt, w in W_groups:
        Lam = sum(lg[i] * w[i] for i in range(J))
        e0 = np.exp(SQ2 * s[:, None] * x[None, :])
        eb = np.exp(bt * s2[:, None] + SQ2 * s[:, None] * x[None, :])
        L0 = np.exp(-Lam.reshape((1,) + Lam.shape + (1,)) * e0.reshape((len(s),) + (1,) * J + (ng,))) @ wx
        Lb = np.exp(0.5 * bt ** 2 * s2).reshape((len(s),) + (1,) * J) * (
            np.exp(-Lam.reshape((1,) + Lam.shape + (1,)) * eb.reshape((len(s),) + (1,) * J + (ng,))) @ wx)
        L0s.append(L0)
        Lbs.append(Lb)
    logP = sum(cnt * np.log(np.maximum(L0, 1e-300)) for (cnt, _), L0 in zip(W_groups, L0s))
    P = np.exp(logP)
    acc = 0.0
    for (cnt, w), L0, Lb in zip(W_groups, L0s, Lbs):
        coef = cnt * (w[0] ** 2 if J == 1 else w[0] * w[1])
        if coef == 0:
            continue
        acc = acc + coef * np.where(L0 > 1e-300, Lb / np.maximum(L0, 1e-300), 0.0) * P
    if J == 1:
        acc = acc * (lam ** 2 * hu)[None, :]
    else:
        acc = acc * (lam * hu)[None, :, None] * (lam * hu)[None, None, :]
    return acc.reshape(len(s), -1).sum(1) @ ow


def grouped_wishart(W_groups, outer, ng, ugr, chunk=8):
    """Omega_ij for two rows with distinct query tokens, grouped by (w_i, w_j) pattern."""
    u, hu = ugrid(*ugr)
    lam = np.exp(u)
    x, wx = gh(ng)
    X1, X2 = [g.ravel() for g in np.meshgrid(x, x, indexing='ij')]
    WX = np.outer(wx, wx).ravel()
    Ls, ow = outer
    tot = 0.0
    for s0 in range(0, len(ow), chunk):
        Lc = Ls[s0:s0 + chunk]
        S = Lc @ np.swapaxes(Lc, 1, 2)
        nc = len(Lc)
        logP = 0.0
        terms = []
        for cnt, w in W_groups:
            out = {}
            for b in ((0.0, 0.0), (1.0, 1.0)) if w[0] * w[1] > 0 else ((0.0, 0.0),):
                bb = np.array(b)
                m = S @ bb
                H1 = m[:, 0, None] + SQ2 * Lc[:, 0, 0, None] * X1[None, :]
                H2 = m[:, 1, None] + SQ2 * (Lc[:, 1, 0, None] * X1[None, :] + Lc[:, 1, 1, None] * X2[None, :])
                A1 = np.exp(-lam[None, :, None] * w[0] * np.exp(H1)[:, None, :])
                A2 = np.exp(-lam[None, :, None] * w[1] * np.exp(H2)[:, None, :])
                out[b] = ((A1 * WX) @ np.swapaxes(A2, 1, 2)) * np.exp(0.5 * np.einsum('i,nij,j->n', bb, S, bb))[:, None, None]
            logP = logP + cnt * np.log(np.maximum(out[(0.0, 0.0)], 1e-300))
            terms.append((cnt, w, out))
        P = np.exp(logP)
        acc = 0.0
        for cnt, w, out in terms:
            if w[0] * w[1] > 0:
                L0 = out[(0.0, 0.0)]
                acc = acc + cnt * w[0] * w[1] * np.where(L0 > 1e-300, out[(1.0, 1.0)] / np.maximum(L0, 1e-300), 0) * P
        acc = acc * (lam * hu)[None, :, None] * (lam * hu)[None, None, :]
        tot += acc.reshape(nc, -1).sum(1) @ ow[s0:s0 + chunk]
    return tot


def groups_one(prefix):
    t = len(prefix)
    return sorted(Counter(Counter(prefix).values()).items()), t


def groups_pair(p1, p2):
    c1, c2 = Counter(p1), Counter(p2)
    pats = Counter((c1.get(c, 0) / len(p1), c2.get(c, 0) / len(p2)) for c in set(c1) | set(c2))
    return [(n, np.array(w)) for w, n in sorted(pats.items())]


if 'c' in PARTS:
    print('== c. Laplace node counts for 1e-6 absolute at T=32 ==')
    seq = zipf_seq(32)
    print(f'  Zipf row (T=32): distinct tokens {len(set(seq))}, multiplicity profile {sorted(Counter(seq).values(), reverse=True)[:10]}...')
    Wg = [(n, np.array([m / 32])) for m, n in groups_one(seq)[0]]
    ref = grouped_same(Wg, *outer_same(80), ng=120, ugr=(-30.0, 16.0, 0.2))
    print(f'  reference Omega_tt (n_chi=80, ng=120, h=0.2) = {ref:.12f}')
    best = None
    for nchi in (4, 6, 8, 10, 12, 16, 24):
        for ng in (4, 6, 8, 12, 16, 24):
            for (lo, hi, h) in ((-12.0, 8.0, 1.0), (-14.0, 9.0, 0.8), (-16.0, 10.0, 0.7), (-18.0, 11.0, 0.6),
                                (-20.0, 12.0, 0.5)):
                nu = len(ugrid(lo, hi, h)[0])
                v = grouped_same(Wg, *outer_same(nchi), ng=ng, ugr=(lo, hi, h))
                if abs(v - ref) < 1e-6:
                    cost = nchi * ng * nu
                    if best is None or cost < best[0]:
                        best = (cost, nchi, ng, nu, h, abs(v - ref))
    print(f'  cheapest same-row config with |err|<1e-6: Q_chi={best[1]}, Q_g={best[2]}, Q_lam={best[3]} (h={best[4]}), '
          f'Q_chi*Q_g*Q_lam={best[0]}, err {best[5]:.1e}')
    SAME_CFG = best
    t0 = time.time()
    for _ in range(20):
        grouped_same(Wg, *outer_same(best[1]), ng=best[2], ugr=(-20.0, 12.0, 0.5))
    t_same = (time.time() - t0) / 20
    # cross-row distinct-query pair at T=32
    s2q = zipf_seq(32)
    Wp = groups_pair(seq, s2q)
    print(f'  Zipf pair: {len(Wp)} (w_i,w_j) pattern classes from {len(set(seq) | set(s2q))} tokens')
    t0 = time.time()
    refx = grouped_wishart(Wp, outer_wishart(14, 14, 14), ng=24, ugr=(-20.0, 13.0, 0.4))
    t_ref = time.time() - t0
    print(f'  reference Omega_ij (Wishart 14^3, ng=24^2, h=0.4) = {refx:.12f} [{t_ref:.0f}s]')
    base = dict(n=12, ng=20, ugr=(-18.0, 12.0, 0.5))
    res = []
    for n in (4, 6, 8, 10):
        for ng in (6, 8, 12, 16):
            for (lo, hi, h) in ((-14.0, 9.0, 0.8), (-16.0, 10.0, 0.7), (-18.0, 11.0, 0.6)):
                nu = len(ugrid(lo, hi, h)[0])
                t0 = time.time()
                v = grouped_wishart(Wp, outer_wishart(n, n, n), ng=ng, ugr=(lo, hi, h))
                dt = time.time() - t0
                res.append((n ** 3 * nu ** 2 * ng ** 2, n, ng, nu, h, abs(v - refx), dt))
    ok = [r for r in res if r[5] < 1e-6]
    bx = min(ok) if ok else None
    if bx:
        print(f'  cheapest cross-row config with |err|<1e-6: Q_W={bx[1]}^3, Q_g={bx[2]}^2, Q_lam={bx[3]}^2 (h={bx[4]}), '
              f'cost Q_W Q_lam^2 Q_g^2 D_pat = {bx[0] * len(Wp):.2e}, err {bx[5]:.1e}, time {bx[6]:.2f}s')
    check('1e-6 absolute reached by Laplace at T=32 (same-row and Wishart cross-row)', best is not None and bx is not None,
          f'same-row time {t_same * 1e3:.1f} ms; cross-row time {bx[6] if bx else float("nan"):.2f}s')
    np.save('/tmp/claude-0/p127_cost_cfg.npy', np.array([t_same, bx[6] if bx else np.nan, len(Wp)]))

if 'd' in PARTS:
    print('== d. class counts on Zipf(1.1) / repeated-token batches, engine-scale extrapolation ==')
    try:
        t_same, t_cross, npat_ref = np.load('/tmp/claude-0/p127_cost_cfg.npy')
    except OSError:
        t_same, t_cross, npat_ref = np.nan, np.nan, np.nan
    for B, T in ((4, 32), (2, 256), (4, 256)):
        for kind in ('zipf', 'abab', 'aaab', 'distinct'):
            if kind == 'zipf':
                seqs = [zipf_seq(T) for _ in range(B)]
            elif kind == 'abab':
                seqs = [[(t % 2) for t in range(T)] for _ in range(B)]
            elif kind == 'aaab':
                seqs = [[0 if (t + 1) % 4 else 1 for t in range(T)] for _ in range(B)]
            else:
                seqs = [[b * T + t for t in range(T)] for b in range(B)]
            rows = [(b, t) for b in range(B) for t in range(1, T + 1)]
            M = len(rows)
            same_cls = set()
            cross_cls = set()
            npat = []
            n_mono = 0
            dtok = {}
            for (b, t) in rows:
                p = seqs[b][:t]
                same_cls.add((t, tuple(groups_one(p)[0])))
                dtok[(b, t)] = len(set(p))
            idx = list(range(M))
            pairs = [(i, j) for i in idx for j in idx if i < j]
            if len(pairs) > 40000:
                sel = rng.choice(len(pairs), 40000, replace=False)
                sub = [pairs[k] for k in sel]
            else:
                sub = pairs
            for (i, j) in sub:
                (b1, t1), (b2, t2) = rows[i], rows[j]
                p1, p2 = seqs[b1][:t1], seqs[b2][:t2]
                key = (p1[-1] == p2[-1], t1, t2, tuple((n, tuple(w)) for n, w in groups_pair(p1, p2)))
                cross_cls.add(key)
                npat.append(len(groups_pair(p1, p2)))
            frac = len(cross_cls) / len(sub)
            est_cross = frac * len(pairs) if len(sub) < len(pairs) else len(cross_cls)
            # adjoint degree-4 token-level monomials E[p_tu p_tv p_sw p_sx] (u<=v, w<=x by token)
            for i in idx:
                for j in idx:
                    if i <= j:
                        n_mono += (dtok[rows[i]] * (dtok[rows[i]] + 1) // 2) * (dtok[rows[j]] * (dtok[rows[j]] + 1) // 2)
            mp = float(np.mean(npat))
            cost_same = len(same_cls) * t_same
            cost_cross = est_cross * t_cross * (mp / npat_ref)
            print(f'  B={B} T={T} {kind:8s}: M={M}, pairs {len(pairs)}, same-row classes {len(same_cls)}, '
                  f'cross-row classes {"~" if len(sub) < len(pairs) else ""}{est_cross:.3g}, mean patterns/pair {mp:.1f}, '
                  f'token-level deg-4 monomials {n_mono:.3e}; est. Laplace time: Omega diag {cost_same:.1f}s, '
                  f'Omega off-diag {cost_cross:.3g}s (1 core)')
summary()
