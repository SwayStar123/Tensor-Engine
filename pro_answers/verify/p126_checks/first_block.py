"""Adversarial numerical referee for p126 section 5 (singular input covariance), eqs (52)-(66).

Model: first attention block on token inputs, C0_tu = 1{token_t == token_u}, causal softmax per sequence of <q_t,k_u>/d,
q,k,v = A_of(C0, eps) Z (one head), h = O O^T / d, C1_N = C0 + alpha^2 mean_i h_i.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import math
import sys
import re
import multiprocessing as mp
import time
from math import gcd

import numpy as np
from scipy import special, stats, optimize, integrate

from common import check, summary, A_of, R_of, causal_mask

D = 8
EPS = 1e-6
ALPHA2 = 0.5
GAM = 1 / (1 + EPS)  # value variance after RMSNorm with eps (C0_tt = 1)
T0 = time.time()
QUICK = os.environ.get("QUICK") == "1"  # debugging only: tiny draw counts


def tprint(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- model
def heads(A, mask, n, rng):
    """n independent heads: returns h (n,M,M) = O O^T / D."""
    M = A.shape[0]
    Y = (A @ rng.standard_normal((M, 3 * n * D))).reshape(M, 3, n, D)
    Q, K, V = (np.ascontiguousarray(Y[:, i].transpose(1, 0, 2)) for i in range(3))
    E = (Q @ K.transpose(0, 2, 1)) / D
    E = np.where(mask, E, -np.inf)
    E -= E.max(-1, keepdims=True)
    P = np.exp(E)
    P /= P.sum(-1, keepdims=True)
    O = P @ V
    return O @ O.transpose(0, 2, 1) / D


def chunk_of(M):
    return int(max(2, min(512, 3e7 // (M * M))))


def mean_h(C, B, T, n, rng):
    A = A_of(C, EPS)
    mask = causal_mask(B, T)
    M = C.shape[0]
    tot = np.zeros((M, M))
    ch = chunk_of(M)
    done = 0
    while done < n:
        m = min(ch, n - done)
        tot += heads(A, mask, m, rng).sum(0)
        done += m
    return tot / n


def C0_of(tok):
    f = tok.reshape(-1)
    return (f[:, None] == f[None, :]).astype(float)


def classes_52(tok):
    """labels of the (52) equivalence: same current token, count vectors proportional (per sequence prefix, inclusive)."""
    keys = {}
    lab = []
    for row in tok:
        cnt = {}
        for a in row:
            cnt[a] = cnt.get(a, 0) + 1
            g = 0
            for v in cnt.values():
                g = gcd(g, v)
            lab.append(keys.setdefault((int(a), tuple(sorted((int(k), v // g) for k, v in cnt.items()))), len(keys)))
    return np.array(lab)


def classes_prefix(tok):
    keys = {}
    lab = []
    for row in tok:
        for t in range(len(row)):
            lab.append(keys.setdefault(tuple(int(x) for x in row[:t + 1]), len(keys)))
    return np.array(lab)


def reps_of(lab):
    _, idx = np.unique(lab, return_index=True)
    return np.sort(idx)


def hill(x, m):
    """Hill-type MLE of a in P(X<=t) ~ A t^a from the m smallest order statistics."""
    xs = np.sort(x)[:m]
    return (m - 1) / np.sum(np.log(xs[-1] / xs[:-1]))


# ================================================================= CHECK 1
tprint("CHECK 1: a,b,a,b counterexample")
rng = np.random.default_rng(1)
tok = np.array([[0, 1, 0, 1]])
C0 = C0_of(tok)
lab52, labp = classes_52(tok), classes_prefix(tok)
reps = reps_of(lab52)
tprint("classes (52):", lab52, "prefix classes:", labp, "reps", reps)
check("1.pred (52) classes = 3, prefix classes = 4", lab52.max() + 1 == 3 and labp.max() + 1 == 4,
      f"52:{lab52.max() + 1} prefix:{labp.max() + 1}")
worst_diff, worst_lam, min_lam_q = 0.0, 0.0, 1e9
print("   N   max|row2-row4|   lam_min(C1_N, prefix quotient = full 4x4)   lam_min on (52) reps")
for N in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    dd, ll, lq = [], [], []
    for _ in range(20):
        C = C0 + ALPHA2 * mean_h(C0, 1, 4, N, rng)
        dd.append(np.abs(C[1] - C[3]).max())
        ll.append(np.linalg.eigvalsh(C)[0])
        lq.append(np.linalg.eigvalsh(C[np.ix_(reps, reps)])[0])
    print(f"  {N:4d}   {max(dd):.2e}        max over 20 draws {max(ll):.2e} (|min| {min(np.abs(ll)):.1e})      {min(lq):.3e}..{np.median(lq):.3e}")
    worst_diff, worst_lam, min_lam_q = max(worst_diff, max(dd)), max(worst_lam, max(ll)), min(min_lam_q, min(lq))
check("1.a rows 2,4 of C1_N identical for all N", worst_diff < 1e-12, f"max|row2-row4|={worst_diff:.2e}")
check("1.b lam_min(C1_N) = 0 on prefix quotient (identity here)", worst_lam < 1e-12, f"max lam_min over all N,draws={worst_lam:.2e}")
check("1.c lam_min on (52) quotient > 0 for every N, draw", min_lam_q > 1e-6, f"min={min_lam_q:.3e}")
# control: if rows were distinguishable the two would not be equal; use a different pair (1 vs 3) that must differ
Cx = C0 + ALPHA2 * mean_h(C0, 1, 4, 4096, rng)
check("1.ctrl rows 1,3 (counts (1,0) vs (2,1)) do differ", np.abs(Cx[0] - Cx[2]).max() > 1e-2, f"max|row1-row3|={np.abs(Cx[0] - Cx[2]).max():.3e}")
# depth 2 and 3 population by MC
for rep in range(2):
    Cl = C0 + ALPHA2 * mean_h(C0, 1, 4, 400000, np.random.default_rng(10 + rep))
    out = [f"C1: |row2-row4|={np.abs(Cl[1] - Cl[3]).max():.1e} lam_min={np.linalg.eigvalsh(Cl)[0]:.2e}"]
    for lvl in (2, 3):
        Cl = Cl + ALPHA2 * mean_h(Cl, 1, 4, 400000, np.random.default_rng(100 * lvl + rep))
        w = np.linalg.eigvalsh(Cl)
        out.append(f"C{lvl}: |row2-row4|={np.abs(Cl[1] - Cl[3]).max():.2e} lam_min={w[0]:.3e} (eigs {np.array2string(w, precision=3)})")
    tprint(f"MC seed {rep}: " + "; ".join(out))
    check(f"1.d seed{rep}: lam_min(C2), lam_min(C3) > 0 (later blocks separate positions 2,4)",
          np.linalg.eigvalsh(Cl)[0] > 1e-6 and w[0] > 1e-6, f"lam_min(C3)={w[0]:.3e}")

# ================================================================= CHECK 2
tprint("CHECK 2: (52)/(53) rank theorem")


def pattern_cases():
    out = [("abab", [[0, 1, 0, 1]]), ("aabb", [[0, 0, 1, 1]]), ("abcabc", [[0, 1, 2, 0, 1, 2]]),
           ("aabbaabb", [[0, 0, 1, 1, 0, 0, 1, 1]]), ("abababab", [[0, 1] * 4]), ("aababb", [[0, 0, 1, 0, 1, 1]]),
           ("abcabcabc", [[0, 1, 2] * 3]), ("abbabbabb", [[0, 1, 1] * 3])]
    r = np.random.default_rng(7)
    for i in range(6):
        T, V = int(r.integers(5, 11)), int(r.integers(2, 5))
        out.append((f"rand{i}(T={T},V={V})", [r.integers(0, V, T).tolist()]))
    bos = 9
    for i in range(3):
        out.append((f"BOS-batch{i}(B=3,T=6)", [[bos] + r.integers(0, 3, 5).tolist() for _ in range(3)]))
    out.append(("BOS-batch abab x2 (B=2,T=5)", [[bos, 0, 1, 0, 1], [bos, 0, 1, 0, 1]]))
    out.append(("BOS-batch abab/aabb", [[bos, 0, 1, 0, 1], [bos, 0, 0, 1, 1]]))
    return out


RANK_THR = 1e-13  # exact-null eigenvalues are ~1e-15 (identical rows); genuine but tiny positive eigenvalues reach 1e-11
for name, rows in pattern_cases():
    tok = np.array(rows)
    B, T = tok.shape
    C0 = C0_of(tok)
    lab52, labp = classes_52(tok), classes_prefix(tok)
    p52, pp = lab52.max() + 1, labp.max() + 1
    Ch = C0 + ALPHA2 * mean_h(C0, B, T, 100000, np.random.default_rng(abs(hash(name)) % 2**31))
    w, V = np.linalg.eigh(Ch)
    rank = int((w > RANK_THR).sum())
    nz = M0 = len(w) - rank
    big0 = w[:nz].max() if nz else 0.0
    small1 = w[nz] if nz < len(w) else np.nan
    # kernel = class-sum-zero: class indicators orthogonal to kernel basis
    ind = np.stack([(lab52 == g).astype(float) for g in range(p52)])
    kerr = np.abs(ind @ V[:, :nz]).max() if nz else 0.0
    ok = rank == p52
    extra = ""
    if not ok and rank < p52 and (w[nz - (p52 - rank):nz] > 1e-16).all() if nz else False:
        extra = f" [numeric rank is below prediction because {p52 - rank} genuinely positive eigenvalue(s) {np.array2string(w[nz - (p52 - rank):nz], precision=2)} lie under the {RANK_THR:g} float64 floor: resolution limit, not a kernel]"
    check(f"2 {name}: rank(C1) = #(52)-classes", ok,
          f"M={len(w)} pred52={p52} prefix-only={pp} numeric rank={rank} (largest 'zero' eig {big0:.1e}, smallest nonzero {small1:.2e}); kernel⊥class-indicators err={kerr:.1e}" + extra)
    if name == "abab":
        check("2.ctrl identical-prefix-only prediction disagrees on abab", pp != rank, f"prefix-pred {pp} vs numeric {rank}")
    elif pp != p52:
        tprint(f"   note: prefix-only prediction {pp} != (52) {p52} for {name}; numeric rank {rank}")

# ================================================================= CHECK 3
tprint("CHECK 3: (55) alternating contrast")


def quad_nodes(ns, nr):
    xs, ws = special.roots_hermitenorm(ns)
    ws = ws / ws.sum()
    ys, wy = special.roots_genlaguerre(nr, D / 2 - 1)
    wy = wy / wy.sum()
    return xs, ws, 2 * GAM * ys, wy  # |q|^2 = GAM*chi2_D = 2*GAM*Gamma(D/2)


def p_funcs(ks, ns=160, nr=80):
    """probability on token a (value at nodes) for a-queries with counts (k,k-1); k=1: (1,0)."""
    xs, ws, rr, wr = quad_nodes(ns, nr)
    sd = np.sqrt(2 * GAM * rr) / D  # s | r ~ N(0, 2 GAM r / D^2)
    s = sd[:, None] * xs[None, :]
    W = wr[:, None] * ws[None, :]
    return s, W


def contrast(k, ns=160, nr=80):
    s, W = p_funcs(None, ns, nr)
    c1, c2 = math.log(k / (k - 1)), math.log((k + 1) / k)
    dp = special.expit(s + c1) - special.expit(s + c2)
    return float((W * dp ** 2).sum())  # = z^T C1 z / (alpha^2 gamma)


def delta_k(k):
    return math.log(k * k / (k * k - 1))


print("   k   contrast/(a^2 g)   bound delta^2/16   ratio     twin /64 holds?   conv(160x80 vs 300x150)")
ok_all = True
twin_fail = True
for k in (2, 3, 4, 8, 16, 32, 64, 127):
    c = contrast(k)
    c2 = contrast(k, 300, 150)
    bd = delta_k(k) ** 2 / 16
    ok_all &= c <= bd
    twin_fail &= not (c <= bd / 4)
    print(f"  {k:4d}   {c:.4e}       {bd:.4e}   {c / bd:.4f}   {c <= bd / 4}    {abs(c - c2) / c:.1e}")
    assert abs(c - c2) / c < 1e-8
check("3.a contrast <= alpha^2 gamma delta_k^2/16 for all k", ok_all, "see table")
check("3.b value at k=127 = 2.4e-10", abs(delta_k(127) ** 2 / 16 / 2.4e-10 - 1) < 0.02, f"{delta_k(127) ** 2 / 16:.4e}")
check("3.ctrl twin bound with /64 fails (so /16 is nearly sharp)", twin_fail, "contrast > delta^2/64 at every k")
# MC through the model code
tok = np.array([[0, 1] * 4])
C0 = C0_of(tok)
A = A_of(C0, EPS)
mask = causal_mask(1, 8)
rng = np.random.default_rng(3)
acc = []
for _ in range(100):
    h = heads(A, mask, 4000, rng)
    acc.append(np.stack([0.5 * (h[:, 2, 2] + h[:, 4, 4] - 2 * h[:, 2, 4]), 0.5 * (h[:, 4, 4] + h[:, 6, 6] - 2 * h[:, 4, 6])]))
acc = np.concatenate(acc, axis=1)  # (2, n)
for j, k in enumerate((2, 3)):
    m, se = acc[j].mean(), acc[j].std() / math.sqrt(acc.shape[1])
    q = contrast(k) * GAM
    check(f"3.c model MC vs quadrature k={k}", abs(m - q) < 4 * se, f"MC {m:.5f}±{se:.5f} quad {q:.5f}")
# lam_min on (52)-quotient of a-block, via quadrature (a-classes only; adding the b class can only lower it)
s, W = p_funcs(None, 200, 100)
print("   K   lam_min(a-block, k=1..K)/(a^2 g)-units: matrix = 11^T + a^2 g E[p_k p_l + (1-p_k)(1-p_l)]")
for K in (2, 3, 4, 5, 6, 8):
    pk = [np.ones_like(s)] + [special.expit(s + math.log(k / (k - 1))) for k in range(2, K + 1)]
    G = np.array([[1 + ALPHA2 * GAM * (W * (a * b + (1 - a) * (1 - b))).sum() for b in pk] for a in pk])
    lam = np.linalg.eigvalsh(G)[0]
    bd = ALPHA2 * GAM * delta_k(K - 1) ** 2 / 16 if K > 2 else np.inf
    if K > 2:
        resolved = lam > 1e-12
        check(f"3.d K={K}: lam_min <= alpha^2 gamma delta_(K-1)^2/16", lam <= bd,
              f"lam_min={lam:.3e} bound={bd:.3e} ({'resolved' if resolved else 'below ~1e-12 float64 resolution'})")
    else:
        print(f"   K=2 lam_min={lam:.3e}")

# ================================================================= datasets
text = open("/usr/share/common-licenses/GPL-3").read().lower()
words = re.findall(r"\w+|[^\w\s]", text)
vocab = {}
wid = np.array([vocab.setdefault(w, len(vocab) + 1) for w in words])  # 0 = BOS
BOS = 0


def real_tokens(B, T, off=300):
    return np.array([[BOS] + wid[off + b * (T - 1): off + (b + 1) * (T - 1)].tolist() for b in range(B)])


def zipf_tokens(B, T, seed):
    r = np.random.default_rng(seed)
    p = np.arange(1, 50304) ** -1.1
    p /= p.sum()
    return np.array([[BOS] + (1 + r.choice(len(p), T - 1, p=p)).tolist() for _ in range(B)])


NL = (1, 2, 4, 5, 6, 7, 8, 16, 24, 28, 30, 32, 36, 40, 48, 64)
NB = (2, 4, 8, 16, 32)  # block sizes N0 for the (59)/(66) per-draw checks


CTX = {}
POOL = mp.get_context("fork").Pool


def w_pop(args):
    sd, n = args
    c = CTX
    return mean_h(c["C0"], c["B"], c["T"], n, np.random.default_rng(sd))[np.ix_(c["reps"], c["reps"])]


def w_draw(sd):
    c = CTX
    R = c["R"]
    rng = np.random.default_rng(sd)
    h = heads(c["A"], c["mask"], 64, rng)[:, c["reps"]][:, :, c["reps"]]
    cs = np.cumsum(h, 0)
    C0r = c["C0r"]
    lam = np.linalg.eigvalsh(np.stack([C0r + ALPHA2 * cs[N - 1] / N for N in NL]))[:, 0]
    if not c["second_block"]:
        return lam, None, None
    Ns = list(NB)
    lb = np.linalg.eigvalsh(np.stack([C0r + ALPHA2 * (cs[2 * N - 1] - cs[N - 1]) / N for N in Ns]))[:, 0]
    lf = np.linalg.eigvalsh(np.stack([C0r + ALPHA2 * cs[2 * N - 1] / (2 * N) for N in Ns]))[:, 0]
    return lam, lb, lf


def w_cov(sd):
    c = CTX
    rng = np.random.default_rng(sd)
    hh = heads(c["A"], c["mask"], c["rmax"], rng)[:, c["reps"]][:, :, c["reps"]]
    Y = c["Sm"] @ (c["C0r"] + ALPHA2 * hh) @ c["Sm"]
    nn = np.linalg.eigvalsh(Y)[:, -1]
    cz = np.cumsum(Y * np.minimum(1, c["K0"] / nn)[:, None, None], 0)
    out = []
    for r in (16, 64, 256, 1024):
        z = np.linalg.eigvalsh(cz[r - 1] / r)[0]
        a = c["K0"] * math.log(1 / c["delta"]) / r
        out.append(max(0, math.sqrt(max(0, z - a / 6)) - math.sqrt(a / 2)) ** 2)
    return out


def run_dataset(name, tok, ndraw, pop_heads, seed, second_block=True):
    B, T = tok.shape
    M = B * T
    C0 = C0_of(tok)
    A = A_of(C0, EPS)
    mask = causal_mask(B, T)
    lab52, labp = classes_52(tok), classes_prefix(tok)
    reps = reps_of(lab52)
    U = len(np.unique(tok))
    R, Rp = len(reps), labp.max() + 1
    C0r = C0[np.ix_(reps, reps)]
    rng = np.random.default_rng(seed)
    tprint(f"--- {name}: B={B} T={T} M={M} distinct tokens U={U}; identical-prefix classes={Rp}; (52) classes R={R}; "
           f"extra coincidences (prefix classes - (52) classes)={Rp - R}; R-U={R - U}")
    # one-head rank
    hh = heads(A, mask, 30, rng)
    ranks = [int((np.linalg.eigvalsh(x) > 1e-9 * np.linalg.eigvalsh(x)[-1]).sum()) for x in hh]
    tprint(f"   rank of one head h: min {min(ranks)} max {max(ranks)}  (d={D}, U={U}, min(d,U)={min(D, U)})")
    check(f"4.rank {name}: rank(h) = min(d, U)", set(ranks) == {min(D, U)}, f"ranks {sorted(set(ranks))}")
    # population lambda_min
    g = 4
    CTX.update(A=A, mask=mask, reps=reps, C0r=C0r, R=R, M=M, second_block=second_block, C0=C0, B=B, T=T)
    with POOL(g) as pool:
        hs = pool.map(w_pop, [(seed * 1000 + i, pop_heads // g) for i in range(g)])
    Cs = [C0r + ALPHA2 * h for h in hs]
    full = C0r + ALPHA2 * np.mean(hs, 0)
    lam_full = np.linalg.eigvalsh(full)[0]
    loo = [np.linalg.eigvalsh(C0r + ALPHA2 * np.mean(hs[:i] + hs[i + 1:], 0))[0] for i in range(g)]
    jse = math.sqrt((g - 1) / g * np.sum((np.array(loo) - np.mean(loo)) ** 2))
    quarters = [np.linalg.eigvalsh(c)[0] for c in Cs]
    tprint(f"   population lam_min(C1) on (52)-quotient: {lam_full:.4e} (jackknife se {jse:.1e}; H={pop_heads}; "
           f"quarter-sample values {np.array2string(np.array(quarters), precision=3)}; MC lam_min is biased LOW for finite H)")
    # nested draws
    lams = {N: [] for N in NL}
    lam2 = {N: [] for N in NB}
    lam_f = {N: [] for N in NB}
    t1 = time.time()
    with POOL(4) as pool:
        outs = pool.map(w_draw, [seed * 100000 + i for i in range(ndraw)], chunksize=4)
    tprint(f"   {ndraw} draws in {time.time() - t1:.0f}s")
    for o in outs:
        for N, w in zip(NL, o[0]):
            lams[N].append(w)
        if second_block:
            for N, w2, wf in zip(NB, o[1], o[2]):
                lam2[N].append(w2)
                lam_f[N].append(wf)
    lams = {N: np.array(v) for N, v in lams.items()}
    print(f"   N  d*N-(R-U)+1  singular-frac  quantiles(1%,5%,25%,50%,95%)            Hill a (+-)   E L^-1      E L^-2      E L^-4     finite? (a>p)")
    res = {}
    for N in NL:
        x = lams[N]
        sing = float((x < 1e-10).mean())
        nu = N * min(D, U) - (R - U) + 1
        q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.95])
        if sing > 0.5:
            print(f"  {N:3d}  {nu:5d}      {sing:6.3f}      numerically singular (<1e-10; |lam_min| median) ~ {np.median(x):.1e}")
            res[N] = dict(sing=sing, a=None, nu=nu)
            continue
        m = max(60, int(0.05 * len(x)))
        a = hill(x, m)
        se = a / math.sqrt(m)
        mom = [np.mean(x ** -p) for p in (1, 2, 4)]
        fin = ["Y" if a - 2 * se > p else ("N" if a + 2 * se < p else "?") for p in (1, 2, 4)]
        res[N] = dict(sing=sing, a=a, se=se, nu=nu, q=q, mom=mom)
        print(f"  {N:3d}  {nu:5d}      {sing:6.3f}      {np.array2string(q, precision=3, formatter={'float_kind': lambda v: f'{v:.2e}'})}   {a:6.2f}({se:.2f})  "
              f"{mom[0]:.2e}  {mom[1]:.2e}  {mom[2]:.2e}   p=1,2,4: {','.join(fin)}")
    Nstar_emp = min([N for N in NL if lams[N].min() > 1e-10], default=None)
    Nstar_pred = math.ceil((R - U) / min(D, U))
    tprint(f"   N* (a.s. nonsingular on quotient): empirical (grid) {Nstar_emp}, rank-count prediction ceil((R-U)/min(d,U)) = {Nstar_pred}; "
           f"prompt's rule N*d >= M+2p -> N >= {math.ceil((M + 2) / D)} (p=1), {math.ceil((M + 8) / D)} (p=4)")
    return dict(lams=lams, lam2=lam2, lamf=lam_f, res=res, C0r=C0r, reps=reps, R=R, U=U, M=M, C0=C0, A=A, mask=mask, B=B, T=T,
                lam_pop=lam_full, Cpop=full, lam_pop_se=jse, rng=rng)


tprint("CHECK 4: engine-scale inputs")
data = {}
data["tiny-real"] = run_dataset("tiny real text (B=4,T=32)", real_tokens(4, 32), 2000 if not QUICK else 48, 40000 if not QUICK else 800, 41)
data["tiny-zipf"] = run_dataset("tiny Zipf(1.1) V=50304 (B=4,T=32)", zipf_tokens(4, 32, 5), 2000 if not QUICK else 48, 40000 if not QUICK else 800, 42)
data["demo-real"] = run_dataset("demo real text (B=2,T=256)", real_tokens(2, 256), 80 if not QUICK else 8, 3000 if not QUICK else 100, 43, second_block=False)
data["demo-zipf"] = run_dataset("demo Zipf(1.1) V=50304 (B=2,T=256)", zipf_tokens(2, 256, 6), 80 if not QUICK else 8, 3000 if not QUICK else 100, 44, second_block=False)

# ================================================================= CHECK 5
tprint("CHECK 5: (57)-(66)")
# (57) on synthetic and empirical
for a in (0.7, 2.5):
    for p in (0.3, 0.6):
        if p < a:
            f = lambda t: p * t ** (-p - 1) * t ** a
            I = integrate.quad(f, 0, 1)[0] + 1.0  # Pr<=t = 1 for t>=1: p int_1^inf t^{-p-1} = 1
            check(f"5.(57) identity for P(X<=t)=t^a, a={a}, p={p}", abs(I - a / (a - p)) < 1e-8, f"{I:.8f} vs E X^-p = a/(a-p) = {a / (a - p):.8f}")
x = data["tiny-real"]["lams"][64]
for p in (1, 2):
    xs = np.sort(x)
    n = len(xs)
    # empirical CDF is a step function: p * int t^{-p-1} F(t) dt = mean x^-p exactly
    I = sum((i / n) * (xs[i - 1] ** -p - (xs[i] ** -p if i < n else 0.0)) for i in range(1, n + 1))
    check(f"5.(57) empirical identity (tiny-real N=64, p={p})", abs(I - np.mean(x ** -p)) < 1e-9 * np.mean(x ** -p), f"{I:.6e} vs {np.mean(x ** -p):.6e}")
# (58) convolution inequality with exact extremal distribution and the 'amplification' formula
for aa, q in ((0.7, 3), (1.5, 2), (0.5, 4)):
    r = np.random.default_rng(1)
    Y = (r.random((400000, q)) / 1.0) ** (1 / aa)  # P(Y<=t)=t^a, A=1
    S = Y.sum(1)
    Bq = special.gamma(aa + 1) ** q * q ** (aa * q) / special.gamma(aa * q + 1)
    ts = np.quantile(S / q, [0.001, 0.01, 0.1])
    ok = all((S / q <= t).mean() <= Bq * t ** (aa * q) * 1.01 + 3 / math.sqrt(len(S)) for t in ts)
    ps = [(S / q <= t).mean() for t in ts]
    check(f"5.(58) tail bound, extremal Y=U^(1/a), a={aa}, q={q}", ok,
          f"P(mean<=t) at t={np.array2string(ts, precision=3)} -> {np.array2string(np.array(ps), precision=4)} vs bound {np.array2string(Bq * ts ** (aa * q), precision=4)}")
    for p in (0.3,):
        if aa * q > p:
            val = np.mean((S / q) ** -p)
            bnd = Bq ** (p / (aa * q)) * aa * q / (aa * q - p)
            check(f"5.(58) E L^-p bound, same (p={p})", val <= bnd, f"MC E (mean Y)^-p = {val:.4f} <= bound {bnd:.4f}")

# (58) on the measured block CDF (tiny real text and tiny zipf)
for name in ("tiny-real", "tiny-zipf"):
    dd = data[name]
    lams = dd["lams"]
    cand = [N for N in (8,) if dd["res"][N]["a"] is not None]
    if not cand:
        tprint(f"5.(58) {name}: no non-singular block size <= 8 (singular up to N=8) -> using smallest nonsingular")
        cand = [N for N in NL if dd["res"][N]["a"] is not None]
    b = cand[0]
    xb = np.sort(lams[b])
    n = len(xb)
    m = max(60, int(0.05 * n))
    a_fit = hill(xb, m)
    ratio = np.arange(1, n + 1)[4:] / n / xb[4:] ** a_fit
    A_fit = ratio.max()
    tprint(f"   {name}: block b={b}: Hill a={a_fit:.3f}, A=max_i (i/n)/t_i^a = {A_fit:.4g}")
    for q in (2, 4, 8, 16, 32):
        N = b * q
        if N > 64 or N not in lams:
            continue
        Bq = A_fit ** q * special.gamma(a_fit + 1) ** q * q ** (a_fit * q) / special.gamma(a_fit * q + 1)
        xN = np.sort(lams[N])
        nN = len(xN)
        idx = np.arange(1, nN + 1) / nN
        bound = np.minimum(1, Bq * xN ** (a_fit * q))
        sel = idx >= 0.01
        viol = int((idx[sel] > bound[sel] + 2 * np.sqrt(idx[sel] * (1 - idx[sel]) / nN)).sum())
        aN = hill(xN, max(60, int(0.05 * nN)))
        check(f"5.(58) {name} b={b} -> N={N} (q={q}): CDF bound holds (levels>=1%)", viol == 0,
              f"violations beyond 2se: {viol}; measured Hill a_N={aN:.2f} vs predicted exponent a*q={a_fit * q:.2f}; bound/measured at P=1%,10%,50%: "
              + ", ".join(f"{bound[np.searchsorted(idx, lv)] / lv:.2f}" for lv in (0.01, 0.1, 0.5)))
        for p in (1, 2, 4):
            if a_fit * q > p:
                bnd = Bq ** (p / (a_fit * q)) * a_fit * q / (a_fit * q - p)
                emp = np.mean(xN ** -p)
                aN_ok = aN > p
                check(f"5.(58) {name} N={N}: E L^-{p} bound >= sample mean", emp <= bnd,
                      f"sample {emp:.3e} ({'finite per tail' if aN_ok else 'tail exponent too small: sample mean unreliable'}) bound {bnd:.3e}")
            else:
                print(f"      (58) vacuous at N={N}, p={p}: a*q={a_fit * q:.2f} <= p; measured a_N={aN:.2f}")
# (59) monotonicity per draw (block averaging + convexity)  and (66)
for name in ("tiny-real", "tiny-zipf"):
    dd = data[name]
    for N in NB:
        l1, l2, lf = dd["lams"][N], np.array(dd["lam2"][N]), np.array(dd["lamf"][N])
        if (l1 < 1e-10).mean() > 0.5:
            continue
        mn = np.minimum(l1, l2)
        conc = bool((lf >= mn * (1 - 1e-9)).all())
        for p in (0.5, 1):
            e_b = np.mean(l1 ** -p)
            e_f = np.mean(lf ** -p)
            e_min = np.mean(mn ** -p)
            ok59 = (lf ** -float(p) <= 0.5 * (l1 ** -float(p) + l2 ** -float(p)) * (1 + 1e-9)).all()
            check(f"5.(59)/(66) {name} N0={N} p={p}: per-draw fine<=avg of blocks; E min^-p <= 2 E L_N0^-p", ok59 and conc and e_min <= 2 * e_b * (1 + 1e-12) and e_f <= e_b * (1.3),
                  f"E L_2N0^-p={e_f:.3e} <= E L_N0^-p={e_b:.3e}; E Lambda^-p={e_min:.3e} <= 2*{e_b:.3e}; fine>=min(blocks) always: {conc}")

# (60) Wishart exponent and finiteness
print("   (60) plain Gaussian r x K: measured tail exponent of lam_min(GG^T) vs (K-r+1)/2")
rng = np.random.default_rng(11)
for r, K in ((1, 3), (2, 3), (3, 3), (3, 5), (4, 4), (4, 6), (5, 8), (6, 6)):
    n = 600000
    G = rng.standard_normal((n, r, K))
    lam = np.linalg.eigvalsh(G @ G.transpose(0, 2, 1))[:, 0]
    nu = K - r + 1
    a = hill(lam, 3000)
    se = a / math.sqrt(3000)
    check(f"5.(60) r={r},K={K}: Hill a vs nu/2 = {nu / 2}", abs(a - nu / 2) < 3 * se + 0.02, f"a_hat={a:.3f}±{se:.3f} (finite iff K-r+1>2p: p<{nu / 2})")
for K, p in ((5, 2.4), (5, 2.6), (4, 1.9), (4, 2.1)):
    # r=1: lam = chi2_K, E lam^-p = 2^-p Gamma(K/2-p)/Gamma(K/2) finite iff K/2>p (same as K-r+1>2p)
    val = 2 ** -p * special.gamma(K / 2 - p) / special.gamma(K / 2) if K / 2 > p else np.inf
    check(f"5.(60) r=1 closed form K={K}, p={p}: finite iff K>2p", np.isfinite(val) == (K > 2 * p), f"E chi2^-p = {val}")

# (61)
print("   (61) mean-shifted / anisotropic Gaussian")
rng = np.random.default_rng(12)
for r, K, sig, L0, shift in ((3, 5, 1.0, 1.0, 0.0), (3, 5, 1.0, 1.0, 2.0), (4, 4, 0.7, 1.5, 1.0), (3, 6, 0.5, 2.0, 3.0), (2, 2, 1.0, 1.0, 0.5)):
    nv = r * K
    ev = rng.uniform(sig ** 2, L0 ** 2, nv)
    ev[0], ev[-1] = sig ** 2, L0 ** 2
    Qm, _ = np.linalg.qr(rng.standard_normal((nv, nv)))
    Sh = (Qm * np.sqrt(ev)) @ Qm.T
    mu = shift * rng.standard_normal(nv)
    n = 300000
    X = (mu + rng.standard_normal((n, nv)) @ Sh).reshape(n, r, K)
    lam = np.linalg.eigvalsh(X @ X.transpose(0, 2, 1))[:, 0]
    nu = K - r + 1
    worst, tight = True, []
    for lv in (1e-3, 1e-2, 0.1, 0.5):
        x = np.quantile(lam, lv)
        meas = (lam <= x).mean()
        bnd = min(1.0, r * special.gammainc(nu / 2, r * x / sig ** 2 / 2))
        loose = r / special.gamma(nu / 2 + 1) * (r * x / (2 * sig ** 2)) ** (nu / 2)
        worst &= meas <= bnd + 3 * math.sqrt(meas / n) and bnd <= max(loose, 1.0) + 1e-12
        tight.append(bnd / meas)
    check(f"5.(61) r={r},K={K},sigma={sig},L0={L0},mean-shift={shift}", worst, f"bound/measured at P=.1%,1%,10%,50%: {np.array2string(np.array(tight), precision=1)}")

# (63)
print("   (63) derivative bounds of sqrt(C)")
SG = np.exp(np.linspace(-45, 70, 1151))
UW = SG ** 1.5 * (115 / 1150)


def Dk_sqrt(C, Hs):
    w, Q = np.linalg.eigh(C)
    Ht = [Q.T @ H @ Q for H in Hs]
    r = 1 / (w[None, :] + SG[:, None])  # (S,n)
    import itertools
    tot = 0
    k = len(Hs)
    for perm in itertools.permutations(range(k)):
        X = r[:, :, None] * Ht[perm[0]][None]
        X = X * r[:, None, :]
        for j in perm[1:]:
            X = X @ Ht[j]
            X = X * r[:, None, :]
        tot = tot + np.einsum("s,sij->ij", UW, X)
    return Q @ (-(1 / math.pi) * (-1) ** k * tot) @ Q.T


def unit_sym(v, n):
    S = np.zeros((n, n))
    S[np.triu_indices(n)] = v
    S = S + S.T - np.diag(np.diag(S))
    return S / np.linalg.norm(S, 2)


bound_k = {1: 0.5, 2: 0.25, 3: 3 / 8}
for k in (1, 2, 3):
    # exact: C=I: D^k sqrt[I,..] = f^(k)(1) I
    val = np.linalg.norm(Dk_sqrt(np.eye(3), [np.eye(3)] * k), 2)
    check(f"5.(63) quadrature sanity C=I,k={k}", abs(val - bound_k[k]) < 1e-6, f"{val:.8f} vs |f^({k})(1)| {bound_k[k]}")
# FD cross check
C = np.diag([1.0, 1.7, 4.0]) + 0.1
C = (C + C.T) / 2
H = unit_sym(np.array([0.3, -0.5, 0.8, 0.2, -0.1, 0.6]), 3)
sq = lambda t: (lambda w, Q: (Q * np.sqrt(w)) @ Q.T)(*np.linalg.eigh(C + t * H))
h = 0.03
fd = {1: (sq(h) - sq(-h)) / (2 * h), 2: (sq(h) - 2 * sq(0) + sq(-h)) / h ** 2,
      3: (sq(2 * h) - 2 * sq(h) + 2 * sq(-h) - sq(-2 * h)) / (2 * h ** 3)}
for k in (1, 2, 3):
    q = Dk_sqrt(C, [H] * k)
    check(f"5.(63) quadrature vs finite differences k={k}", np.abs(q - fd[k]).max() < 2e-3 * max(1, np.abs(fd[k]).max()), f"max diff {np.abs(q - fd[k]).max():.2e} (norm {np.linalg.norm(q, 2):.4f})")
rng = np.random.default_rng(5)
n = 3
worst = {1: 0, 2: 0, 3: 0}
for spec in ([1, 1, 1], [1, 1.1, 1.3], [1, 2, 5], [1, 10, 100], [1, 1.02, 50]):
    Cs = np.diag(spec).astype(float)
    Qr, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Cs = Qr @ Cs @ Qr.T
    lmin = min(spec)
    for k in (1, 2, 3):
        npar = 6 * k
        fobj = lambda v: -np.linalg.norm(Dk_sqrt(Cs, [unit_sym(v[6 * i:6 * i + 6], n) for i in range(k)]), 2)
        best = 0
        for st in range(3):
            res = optimize.minimize(fobj, rng.standard_normal(npar), method="Nelder-Mead", options=dict(maxiter=500 * k, xatol=1e-4, fatol=1e-9))
            best = max(best, -res.fun)
        rat = best / (bound_k[k] * lmin ** (0.5 - k))
        worst[k] = max(worst[k], rat)
        print(f"     spec={spec} k={k}: sup ||D^k sqrt C[H..]|| found {best:.5f}; bound {bound_k[k] * lmin ** (0.5 - k):.5f}; ratio {rat:.4f}")
for k in (1, 2, 3):
    check(f"5.(63) k={k}: bound (2k-3)!!/2^k lam_min^(1/2-k) never exceeded (max ratio over search)", worst[k] <= 1 + 1e-9, f"max ratio {worst[k]:.5f}")

# ================================================================= CHECK 6
tprint("CHECK 6: (56) Bernstein coverage on tiny real-like input")
dd = data["tiny-real"]
C0r, reps = dd["C0r"], dd["reps"]
A, mask, B, T = dd["A"], dd["mask"], dd["B"], dd["T"]
rng = np.random.default_rng(66)
R = len(reps)
pilot = np.stack([heads(A, mask, 256, rng)[:, reps][:, :, reps] for _ in range(4)]).reshape(-1, R, R)
Spil = C0r + ALPHA2 * pilot.mean(0)
C1pop = dd["Cpop"]
wS, QS = np.linalg.eigh(Spil)
Sinv = (QS / np.sqrt(wS)) @ QS.T
precs = {"S=I": np.eye(R), "S=pilot mean": Sinv}
delta = 0.05
nrep, rmax = (60 if not QUICK else 4), 1024
for sname, Sm in precs.items():
    Y0 = lambda Cm: Sm @ Cm @ Sm
    lam_pop = np.linalg.eigvalsh(Y0(C1pop))[0]
    nrm_pilot = np.linalg.eigvalsh(Sm @ (C0r + ALPHA2 * pilot) @ Sm)[:, -1]
    K0 = float(np.quantile(nrm_pilot, 0.999)) * 1.0
    cover = {r: 0 for r in (16, 64, 256, 1024)}
    ells = {r: [] for r in cover}
    CTX.update(Sm=Sm, K0=K0, rmax=rmax, delta=delta, A=A, mask=mask, reps=reps, C0r=C0r)
    with POOL(4) as pool:
        outs = pool.map(w_cov, [6600 + i for i in range(nrep)])
    for o in outs:
        for r, ell in zip(cover, o):
            ells[r].append(ell)
            cover[r] += ell <= lam_pop
    for r in cover:
        e = np.array(ells[r])
        print(f"     {sname}: r={r}: K0={K0:.3g} coverage(ell <= lam_min(S^-1/2 C1 S^-1/2)={lam_pop:.4g}) = {cover[r] / nrep:.3f}; ell median {np.median(e):.3g}, max {e.max():.3g}; tightness median ell/lam = {np.median(e) / lam_pop:.3g}")
        check(f"6 {sname} r={r}: coverage >= 1-delta", cover[r] / nrep >= 1 - delta, f"{cover[r] / nrep:.3f} over {nrep} reps (reference lam from 60000 heads, biased low)")
summary()
tprint("done")
