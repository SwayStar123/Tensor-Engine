"""Exact first-block Omega = E[P R P^T] (one head, token inputs) by Gamma-Laplace quadrature (P120 sec 1.2/1.5),
checked entrywise against a 1e6-head value-integrated MC, with wrong-variant controls and a RoPE same-row variant.

Structure used: A(C0) Z gives one N(0,I_d)/sqrt(1+eps) query / key vector per DISTINCT token (shared across the batch),
so g_tu = Q_tok(t) . K_tok(u) * SC with SC = 1/(d(1+eps)), and R = S S^T/(1+eps) (S = token indicator), hence
Omega_ts = sum_c w_t(c) w_s(c)/(1+eps), w_t(c) = m_t(c) e^{g_t,c}/Z_t (token-level softmax weights).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import re
import sys
import time
import itertools
import multiprocessing as mp
from collections import Counter

import numpy as np
from scipy import special

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from common import A_of, R_of  # noqa: E402

D = 8
EPS = 1e-6
SC = 1 / (D * (1 + EPS))
BOS = 0
OMEGA = 10000.0 ** (-2 * np.arange(4) / 8)
QUICK = os.environ.get("QUICK") == "1"  # debugging only
NMC = 20_000 if QUICK else 1_000_000
NTASK = 40 if QUICK else 400  # batch means for the MC standard errors
ZTHR = 5.0  # PASS if max|z| < ZTHR (entries ~1e4, so a null max|z| ~ 4.5)
FIRE = 20.0  # a control FIRES if max|z| > FIRE
T0 = time.time()
NPASS = [0]
FAILS = []
COST = {}


def tprint(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)
    if ok:
        NPASS[0] += 1
    else:
        FAILS.append(name)


# ----------------------------------------------------------------- inputs
text = open("/usr/share/common-licenses/GPL-3").read().lower()
words = re.findall(r"\w+|[^\w\s]", text)
vocab = {}
wid = np.array([vocab.setdefault(w, len(vocab) + 1) for w in words])  # 0 = BOS (as in ref/first_block.py)


def real_tokens(B, T, off=300):
    return np.array([[BOS] + wid[off + b * (T - 1): off + (b + 1) * (T - 1)].tolist() for b in range(B)])


TOK_REAL = real_tokens(4, 32)
TOK_CONS = np.array([[0, 5, 6, 5, 7, 5, 6, 8, 5, 6, 9, 5],
                     [0, 5, 6, 5, 7, 5, 10, 10, 10, 6, 11, 5],  # shares the first 6 tokens with sequence 0
                     [0, 7, 7, 7, 12, 7, 13, 7, 12, 5, 7, 7]])
TOK_R4 = np.array([[0, 5, 6, 5, 7, 5, 8, 5, 9, 10, 11, 12],  # RoPE stress batch: one token at 4 positions
                   [0, 5, 5, 6, 6, 5, 7, 7, 8, 6, 9, 10]])


def mults(tok):
    B, T = tok.shape
    return [Counter(tok[b, :i + 1].tolist()) for b in range(B) for i in range(T)]


def entry_key(tok, mu, t, s):
    """Canonical class: Omega_ts depends only on (same query token?, multiset of (m_t(c), m_s(c)))."""
    f = tok.reshape(-1)
    if t == s:
        return ("diag", tuple(sorted(mu[t].values())))
    U = set(mu[t]) | set(mu[s])
    p1 = tuple(sorted((mu[t].get(c, 0), mu[s].get(c, 0)) for c in U))
    p2 = tuple(sorted((b, a) for a, b in p1))
    return (bool(f[t] == f[s]), min(p1, p2))


def deterministic(key):
    if key[0] == "diag":
        return key[1] == (1,)
    return all(a * b == 0 for a, b in key[1]) or key == (True, ((1, 1),))


# ----------------------------------------------------------------- quadrature
def logsumexp(a, axis):
    m = a.max(axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.log(np.exp(a - m).sum(axis)) + np.squeeze(m, axis)


def gh(n):
    z, w = special.roots_hermitenorm(n)
    return z, np.log(w / np.sqrt(2 * np.pi))


def glag(n, a):
    x, w = special.roots_genlaguerre(n, a)
    return x, w / special.gamma(a + 1)


BASE = dict(ni=32, no=40, n3=8, h=0.25, u0=-26.0, u1=8.0, n4=6, nir=16)
FINE = dict(ni=64, no=80, n3=16, h=0.125, u0=-33.0, u1=12.0, n4=12, nir=32)


def ugrid(q):
    return np.arange(q["u0"], q["u1"] + q["h"] / 2, q["h"])


def logF(sig, a, tl, q):
    """log E exp(a sig Z - e^{tl + sig Z}); sig and tl broadcast, nodes on a new last axis."""
    z, lw = gh(q["ni"])
    X = np.asarray(sig)[..., None] * z
    return logsumexp(lw + a * X - np.exp(np.asarray(tl)[..., None] + X), axis=-1)


# ----------------------------------------------------------------- exact NoPE
def same_row(classes, q, variant="exact"):
    """classes: list of sorted multiplicity tuples. variant: exact | iid (control a) | meanfield (control c)."""
    u = ugrid(q)
    if variant == "meanfield":
        sig, wo = np.array([np.sqrt(D) * SC]), np.array([1.0])
    else:
        x, wo = glag(q["no"], D / 2 - 1)
        sig = np.sqrt(2 * x) * SC
    S = sig[:, None]
    ms = sorted({m for c in classes for m in c} | {1})
    lf = {(m, a): logF(S, a, np.log(m) + u, q) for m in ms for a in (0, 1, 2)}
    out = []
    for cl in classes:
        if variant == "iid":
            n = sum(cl)
            k2 = sum(m * (m - 1) for m in cl)
            l0 = lf[1, 0]
            I = np.exp(2 * u + (n - 1) * l0 + lf[1, 2]) * n
            if k2:
                I = I + k2 * np.exp(2 * u + (n - 2) * l0 + 2 * lf[1, 1])
        else:
            cnt = Counter(cl)
            L = 2 * u + sum(k * lf[m, 0] for m, k in cnt.items())
            I = np.exp(L) * sum(k * m * m * np.exp(lf[m, 2] - lf[m, 0]) for m, k in cnt.items())
        out.append(wo @ I.sum(-1) * q["h"] / (1 + EPS))
    return np.array(out)


def cross_sameq(classes, q):
    """t != s with tok(t) == tok(s): identical query vector; 1-D outer (chi_d), 2-D Laplace."""
    u = ugrid(q)
    U, V = u[:, None], u[None, :]
    x, wo = glag(q["no"], D / 2 - 1)
    combos = sorted({p for c in classes for p in c})
    tl = {p: np.log(p[0] * np.exp(U) + p[1] * np.exp(V)) for p in combos}
    acc = np.zeros(len(classes))
    for xo, w in zip(x, wo):
        sig = np.sqrt(2 * xo) * SC
        l0 = {p: logF(sig, 0, tl[p], q) for p in combos}
        r2 = {p: np.exp(logF(sig, 2, tl[p], q) - l0[p]) for p in combos if p[0] * p[1]}
        for i, cl in enumerate(classes):
            cnt = Counter(cl)
            L = U + V + sum(k * l0[p] for p, k in cnt.items())
            num = sum(k * p[0] * p[1] * r2[p] for p, k in cnt.items() if p[0] * p[1])
            acc[i] += w * (np.exp(L) * num).sum()
    return acc * q["h"] ** 2 / (1 + EPS)


def outer3(q):
    """Gram outer for independent queries: |q_t|^2/2 ~ Gamma(d/2), alpha ~ N(0,1), |beta|^2/2 ~ Gamma((d-1)/2)."""
    x1, w1 = glag(q["n3"], D / 2 - 1)
    za, lwa = gh(q["n3"])
    x2, w2 = glag(q["n3"], (D - 1) / 2 - 1)
    nodes = [(np.sqrt(2 * a), al, np.sqrt(2 * b), wa * np.exp(wl) * wb)
             for (a, wa), (al, wl), (b, wb) in itertools.product(zip(x1, w1), zip(za, lwa), zip(x2, w2))]
    return nodes


def cross_diffq(classes, q, nodes=None):
    """tok(t) != tok(s): independent queries; 3-D Gram outer; X = SC r xi1, Y = SC (alpha xi1 + beta xi2)."""
    u = ugrid(q)
    nu = len(u)
    z, lw = gh(q["ni"])
    combos = sorted({p for c in classes for p in c})
    acc = np.zeros(len(classes))
    for r, al, be, w in (outer3(q) if nodes is None else nodes):
        X = SC * r * z
        Y = SC * (al * z[:, None] + be * z[None, :])  # (i, j)
        sy = SC * np.hypot(al, be)
        k0, k1 = {}, {}
        for p in combos:
            m1, m2 = p
            if m2 == 0:
                k0[p] = logF(SC * r, 0, np.log(m1) + u, q)[:, None]
            elif m1 == 0:
                k0[p] = logF(sy, 0, np.log(m2) + u, q)[None, :]
            else:
                for a, kk in ((0, k0), (1, k1)):
                    A = lw[:, None] + a * X[:, None] - m1 * np.exp(u[None, :] + X[:, None])  # (i, u)
                    Bv = logsumexp(lw[None, :, None] + a * Y[:, :, None]
                                   - m2 * np.exp(u[None, None, :] + Y[:, :, None]), axis=1)  # (i, v)
                    am, bm = A.max(0), Bv.max(0)
                    with np.errstate(divide="ignore"):  # sum_i e^{A_i(u)+B_i(v)} as a stabilised matmul
                        kk[p] = am[:, None] + bm[None, :] + np.log(np.exp(A - am).T @ np.exp(Bv - bm))
        for i, cl in enumerate(classes):
            cnt = Counter(cl)
            L = u[:, None] + u[None, :] + sum(k * k0[p] for p, k in cnt.items())
            with np.errstate(invalid="ignore", over="ignore"):  # k0 = -inf only where the matmul underflowed
                num = sum(k * p[0] * p[1] * np.where(np.isfinite(k0[p]), np.exp(k1[p] - k0[p]), 0.0)
                          for p, k in cnt.items() if p[0] * p[1])
            acc[i] += w * (np.exp(L) * num).sum()
    assert all(k0[p].shape in ((nu, 1), (1, nu), (nu, nu)) for p in k0)
    return acc * q["h"] ** 2 / (1 + EPS)


def first_moment(mult_row, q):
    """E w_t(c)(1+eps)^0 for each token c of a row: m_c E[e^{X_c}/Z] (for control d)."""
    u = ugrid(q)
    x, wo = glag(q["no"], D / 2 - 1)
    S = (np.sqrt(2 * x) * SC)[:, None]
    l0 = {c: logF(S, 0, np.log(m) + u, q) for c, m in mult_row.items()}
    L0 = sum(l0.values())
    return {c: m * (wo @ np.exp(u + L0 + logF(S, 1, np.log(m) + u, q) - l0[c]).sum(-1)) * q["h"]
            for c, m in mult_row.items()}


# ----------------------------------------------------------------- exact RoPE same-row
def rope_keys(tok):
    """Per row: list of kernel keys = relative positions of the visible occurrences of each prefix token."""
    B, T = tok.shape
    rows = []
    for b in range(B):
        for i in range(T):
            ks = []
            for c in set(tok[b, :i + 1].tolist()):
                occ = [p for p in range(i + 1) if tok[b, p] == c]
                ks.append(tuple(p - occ[0] for p in occ))
            rows.append(sorted(ks))
    return rows


def tensor_gh(n, r):
    z, lw = gh(n)
    Zs = np.array(list(itertools.product(z, repeat=r)))
    L = np.array(list(itertools.product(lw, repeat=r))).sum(1)
    keep = L > L.max() + np.log(1e-17)
    return Zs[keep], L[keep]


def rope_same_row(rows, q, outer="planes", omega=OMEGA, stats=None):
    """outer: planes (4 plane norms^2/2 ~ Exp(1), tensor Laguerre) | total (one chi_d norm split equally: control)."""
    u = ugrid(q)
    if outer == "planes":
        x, w = glag(q["n4"], 0.0)
        X4 = np.array(list(itertools.product(x, repeat=4)))
        W4 = np.prod(np.array(list(itertools.product(w, repeat=4))), 1)
        rho2 = 2 * X4
    else:
        x, W4 = glag(q["no"], D / 2 - 1)
        rho2 = np.repeat((2 * x / 4)[:, None], 4, 1)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (len(k), k))
    lf0, lr = {}, {}
    for k in keys:
        m = len(k)
        p = np.array(k, float)
        ang = p[:, None] * omega[None, :]  # (m, 4)
        cs = np.stack([np.cos(ang), np.sin(ang)], -1)[None]  # X_u = SC sum_j rho_j (cos, sin)(p_u w_j) . (xi_j, zeta_j)
        Zs, lw = tensor_gh(q["nir"] if m > 1 else q["ni"], m)
        f0 = np.empty((len(rho2), len(u)))
        fn = np.empty_like(f0)
        ch = max(1, int(4e6 // (len(Zs) * max(m, len(u)))))
        for a in range(0, len(rho2), ch):
            Lf = (SC * np.sqrt(rho2[a:a + ch])[:, None, :, None] * cs).reshape(-1, m, 8)
            lam, Vv = np.linalg.eigh(Lf @ Lf.transpose(0, 2, 1))
            lam = np.clip(lam, 0, None)
            if stats is not None and m > 1:
                stats.setdefault(m, []).append(float((lam[:, 0] / lam[:, -1]).min()))
            lS = logsumexp((Vv * np.sqrt(lam)[:, None, :]) @ Zs.T, axis=1)  # log sum_occ e^X, (chunk, ni)
            e = lw[None, :, None] - np.exp(u[None, None, :] + lS[:, :, None])
            f0[a:a + ch] = logsumexp(e, axis=1)
            fn[a:a + ch] = logsumexp(e + 2 * lS[:, :, None], axis=1)
        lf0[k], lr[k] = f0, np.exp(fn - f0)
    out = []
    for r in rows:
        I = np.exp(2 * u + sum(lf0[k] for k in r)) * sum(lr[k] for k in r)
        out.append(W4 @ I.sum(-1) * q["h"] / (1 + EPS))
    return np.array(out)


# ----------------------------------------------------------------- MC (value-integrated: accumulate P R P^T)
CTX = {}


def rope_rot(X, T):
    """Rotate planes (2j, 2j+1) of X (..., T, d) by angle p*omega_j at position p."""
    ang = np.arange(T)[:, None] * OMEGA[None, :]
    c, s = np.cos(ang), np.sin(ang)
    x0, x1 = X[..., 0::2], X[..., 1::2]
    out = np.empty_like(X)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def mc_task(args):
    name, n, seed, rope = args
    A, S, B, T = CTX[name]
    M = B * T
    rng = np.random.default_rng(seed)
    Y = (A @ rng.standard_normal((M, 2 * n * D))).reshape(B, T, 2, n, D)
    Q, K = (np.ascontiguousarray(Y[:, :, i].transpose(2, 0, 1, 3)) for i in range(2))  # (n, B, T, D)
    if rope:
        Q, K = rope_rot(Q, T), rope_rot(K, T)
    E = (Q @ K.transpose(0, 1, 3, 2)) / D
    E = np.where(np.tril(np.ones((T, T), bool)), E, -np.inf)
    E -= E.max(-1, keepdims=True)
    P = np.exp(E)
    P /= P.sum(-1, keepdims=True)
    W = (P @ S.reshape(B, T, -1)).reshape(n, M, -1)  # (n, M, ntok): P S, and P R P^T = W W^T/(1+eps)
    if rope:
        return (W ** 2).sum(-1).mean(0) / (1 + EPS)
    G = W.transpose(1, 0, 2).reshape(M, -1)
    return G @ G.T / (n * (1 + EPS))


def setup_ctx(name, tok):
    B, T = tok.shape
    f = tok.reshape(-1)
    C0 = (f[:, None] == f[None, :]).astype(float)
    labs = sorted(set(f.tolist()))
    S = (f[:, None] == np.array(labs)[None, :]).astype(float)
    assert np.allclose(R_of(C0, EPS), S @ S.T / (1 + EPS), atol=1e-15)
    CTX[name] = (A_of(C0, EPS), S, B, T)


def run_mc(pool, name, rope, seed0):
    t = time.time()
    n = NMC // NTASK
    res = np.array(pool.map(mc_task, [(name, n, seed0 + i, rope) for i in range(NTASK)]))
    COST[f"MC {name} rope={rope}"] = time.time() - t
    return res.mean(0), res.std(0, ddof=1) / np.sqrt(NTASK)


def compare(label, ex, mc, se, idx, det, fire=False):
    """ex, mc, se over the same flattened entries; det marks deterministic entries (se = 0, checked by |diff|)."""
    d = ex - mc
    nd = ~det
    z = np.abs(d[nd]) / se[nd]
    zmax = z.max() if nd.any() else 0.0
    dmax = np.abs(d[det]).max() if det.any() else 0.0
    j = idx[nd][np.argmax(z)] if nd.any() else None
    info = f"n={len(ex)} (det {det.sum()}), max|z|={zmax:.2f} at {j}, max|diff|={np.abs(d).max():.3e}, det max|diff|={dmax:.1e}"
    if fire:
        check(label + " FIRES", zmax > FIRE, info)
    else:
        check(label, zmax < ZTHR and dmax < 1e-8 and (se[det] < 1e-13).all(), info)
    return zmax


# ----------------------------------------------------------------- driver
def classes_of(tok):
    B, T = tok.shape
    M = B * T
    mu = mults(tok)
    keys = {}
    for t in range(M):
        for s in range(t, M):
            keys[t, s] = entry_key(tok, mu, t, s)
    return mu, keys


def solve_classes(cls, q):
    """cls: list of keys -> exact values (dict)."""
    out = {}
    dg = [k for k in cls if k[0] == "diag"]
    sq = [k for k in cls if k[0] is True and not deterministic(k)]
    dq = [k for k in cls if k[0] is False and not deterministic(k)]
    t = time.time()
    if dg:
        out.update(zip(dg, same_row([k[1] for k in dg], q)))
    COST.setdefault("diag", 0)
    COST["diag"] += time.time() - t
    t = time.time()
    if sq:
        out.update(zip(sq, cross_sameq([k[1] for k in sq], q)))
    COST.setdefault("sameq", 0)
    COST["sameq"] += time.time() - t
    t = time.time()
    if dq:
        out.update(zip(dq, cross_diffq([k[1] for k in dq], q)))
    COST.setdefault("diffq", 0)
    COST["diffq"] += time.time() - t
    for k in cls:
        if deterministic(k) and k[0] != "diag":
            out[k] = 1 / (1 + EPS) if k == (True, ((1, 1),)) else 0.0
    return out


def main():
    tprint(f"QUICK={QUICK} NMC={NMC} NTASK={NTASK} BASE={BASE} FINE={FINE}")
    setup_ctx("real", TOK_REAL)
    setup_ctx("cons", TOK_CONS)
    setup_ctx("rope4", TOK_R4)
    pool = mp.get_context("fork").Pool(2)

    # ---- MC first (2 workers)
    mc = {}
    for name, rope, seed in (("real", False, 10_000), ("cons", False, 20_000), ("real", True, 30_000), ("rope4", True, 40_000)):
        mc[name, rope] = run_mc(pool, name, rope, seed)
        tprint(f"MC {name} rope={rope} done ({COST[f'MC {name} rope={rope}']:.0f}s)")
    pool.close()

    # ---- class structure
    for name, tok in (("real", TOK_REAL), ("cons", TOK_CONS)):
        mu, keys = classes_of(tok)
        M = tok.size
        ncl = len(set(keys.values()))
        nz = sum(1 for k in keys.values() if k[0] != "diag" and all(a * b == 0 for a, b in k[1]))
        tprint(f"[{name}] B,T={tok.shape} M={M} distinct tokens={len(set(tok.ravel()))}: upper-tri entries "
               f"{len(keys)}, distinct classes {ncl} ({ncl / len(keys):.3f}; of the full M^2={M * M}: "
               f"{ncl / M / M:.3f}); exact-zero entries (no shared token) {nz}; diag classes "
               f"{len({k for k in keys.values() if k[0] == 'diag'})}/{M}; sameq off-diag pairs "
               f"{sum(1 for (t, s), k in keys.items() if t != s and k[0] is True)}")

    # ---- constructed batch: full matrix
    mu, keys = classes_of(TOK_CONS)
    cls = sorted(set(keys.values()), key=str)
    ex = solve_classes(cls, BASE)
    tprint(f"[cons] exact full matrix: {len(cls)} classes; cost diag {COST['diag']:.1f}s sameq {COST['sameq']:.1f}s "
           f"diffq {COST['diffq']:.1f}s")
    m, se = mc["cons", False]
    ts = list(keys)
    ev = np.array([ex[keys[p]] for p in ts])
    mv = np.array([m[p] for p in ts])
    sv = np.array([se[p] for p in ts])
    det = np.array([deterministic(keys[p]) for p in ts])
    compare("cons: exact Omega (all entries) vs MC", ev, mv, sv, np.array(ts, dtype=object), det)
    for lab, sel in (("diag", lambda p: p[0] == p[1]), ("sameq", lambda p: p[0] != p[1] and keys[p][0] is True),
                     ("diffq", lambda p: keys[p][0] is False)):
        k = np.array([sel(p) for p in ts])
        compare(f"cons: exact vs MC [{lab}]", ev[k], mv[k], sv[k], np.array(ts, dtype=object)[k], det[k])

    # ---- real batch
    mu, keys = classes_of(TOK_REAL)
    f = TOK_REAL.reshape(-1)
    T = TOK_REAL.shape[1]
    M = f.size
    m, se = mc["real", False]
    rng = np.random.default_rng(7)
    diag = [(t, t) for t in range(M)]
    sameq = [p for p, k in keys.items() if p[0] != p[1] and k[0] is True]
    dq_all = [p for p, k in keys.items() if k[0] is False and not deterministic(k)]
    dq_same = [p for p in dq_all if p[0] // T == p[1] // T]
    dq_diff = [p for p in dq_all if p[0] // T != p[1] // T]
    pick = lambda L, n: [L[i] for i in rng.choice(len(L), min(n, len(L)), replace=False)]
    nsub = 6 if QUICK else 40
    sub = diag + sameq + pick(dq_same, nsub) + pick(dq_diff, nsub)
    zero = [p for p, k in keys.items() if k[0] != "diag" and deterministic(k)]
    sub += zero
    zero_set = set(zero)
    cls = sorted({keys[p] for p in sub}, key=str)
    c0 = dict(COST)
    ex = solve_classes(cls, BASE)
    ndq = len({keys[p] for p in sub if keys[p][0] is False and not deterministic(keys[p])})
    per_dq = (COST["diffq"] - c0["diffq"]) / max(ndq, 1)
    ndq_full = len({k for k in keys.values() if k[0] is False and not deterministic(k)})
    tprint(f"[real] subset: {len(sub)} entries ({len(diag)} diag, {len(sameq)} sameq (all), {len(zero)} exact-zero, "
           f"{2 * nsub} sampled diffq) in {len(cls)} classes; cost diag {COST['diag'] - c0['diag']:.1f}s, sameq "
           f"{COST['sameq'] - c0['sameq']:.1f}s, diffq {COST['diffq'] - c0['diffq']:.1f}s ({per_dq:.2f}s/class); "
           f"full matrix needs {ndq_full} diffq classes -> ~{ndq_full * per_dq / 60:.0f} min at BASE")
    ts = sub
    ev = np.array([ex[keys[p]] for p in ts])
    mv = np.array([m[p] for p in ts])
    sv = np.array([se[p] for p in ts])
    det = np.array([deterministic(keys[p]) for p in ts])
    ia = np.array(ts, dtype=object)
    compare("real: exact Omega (subset) vs MC", ev, mv, sv, ia, det)
    groups = (("diag", lambda p: p[0] == p[1]), ("sameq same-seq", lambda p: p[0] != p[1] and keys[p][0] is True and p[0] // T == p[1] // T),
              ("sameq cross-seq", lambda p: p[0] != p[1] and keys[p][0] is True and p[0] // T != p[1] // T),
              ("diffq same-seq", lambda p: keys[p][0] is False and p[0] // T == p[1] // T and not deterministic(keys[p])),
              ("diffq cross-seq", lambda p: keys[p][0] is False and p[0] // T != p[1] // T and not deterministic(keys[p])),
              ("deterministic off-diag", lambda p: p in zero_set))
    for lab, sel in groups:
        k = np.array([sel(p) for p in ts])
        compare(f"real: exact vs MC [{lab}]", ev[k], mv[k], sv[k], ia[k], det[k])

    # ---- quadrature convergence: doubling the outer nodes, and separately the inner GH nodes with h/2 + wider u range
    t = time.time()
    dgc = sorted({keys[p] for p in diag if not deterministic(keys[p])}, key=str)
    r3 = np.random.default_rng(3)
    sqc = sorted({keys[p] for p in sameq}, key=str)
    sqc = [sqc[i] for i in r3.choice(len(sqc), min(8, len(sqc)), replace=False)]
    dqc = sorted({keys[p] for p in sub if keys[p][0] is False and not deterministic(keys[p])}, key=str)
    dqc = [dqc[i] for i in r3.choice(len(dqc), min(4, len(dqc)), replace=False)]
    inner = {k: FINE[k] for k in ("ni", "h", "u0", "u1")}
    cs = dict(COST)
    for lab, cl in (("diag", dgc), ("sameq", sqc), ("diffq", dqc)):
        for how, qq in (("outer x2", dict(BASE, no=FINE["no"], n3=FINE["n3"])), ("inner x2, h/2, wider u", dict(BASE, **inner))):
            t1 = time.time()
            fine = solve_classes(cl, qq)
            rel = max(abs(fine[k] / ex[k] - 1) for k in cl)
            check(f"real: quadrature convergence [{lab}] {how}", rel < 1e-6,
                  f"{len(cl)} classes, max rel change {rel:.2e} ({time.time() - t1:.0f}s)")
    COST.update({k: cs[k] for k in ("diag", "sameq", "diffq")})
    COST["convergence"] = time.time() - t

    # ---- controls (must fire)
    k = np.array([p[0] == p[1] and not deterministic(keys[p]) for p in ts])
    dcl = [keys[p][1] for p, kk in zip(ts, k) if kk]
    for lab, var in (("(a) repeats as independent tokens", "iid"), ("(c) mean-field |q| (no chi_d outer)", "meanfield")):
        w = same_row(dcl, BASE, var)
        compare(f"control {lab} [real diag]", w, mv[k], sv[k], ia[k], det[k], fire=True)
    sqk = sorted({keys[p] for p in sameq}, key=str)
    sqk = [sqk[i] for i in np.random.default_rng(5).choice(len(sqk), min(6 if QUICK else 25, len(sqk)), replace=False)]
    wv = dict(zip(sqk, cross_diffq([kk[1] for kk in sqk], BASE)))
    k = np.array([p in sameq and keys[p] in wv for p in ts])
    compare("control (b) shared query ignored (independent queries) [real sameq]",
            np.array([wv[keys[p]] for p, kk in zip(ts, k) if kk]), mv[k], sv[k], ia[k], det[k], fire=True)
    fm = [first_moment(mu[t], BASE) for t in range(M)]
    k = np.array([p[0] // T != p[1] // T and not deterministic(keys[p]) for p in ts])
    wd = np.array([sum(fm[a][c] * fm[b].get(c, 0) for c in fm[a]) / (1 + EPS) for (a, b), kk in zip(ts, k) if kk])
    compare("control (d) keys independent across sequences [real cross-seq]", wd, mv[k], sv[k], ia[k], det[k], fire=True)

    # ---- RoPE same-row
    rows = rope_keys(TOK_REAL)
    mr, ser = mc["real", True]
    detr = np.array([r == [(0,)] for r in rows])
    st = {}
    t = time.time()
    rex = rope_same_row(rows, BASE, stats=st)
    COST["rope same-row exact"] = time.time() - t
    dims = Counter(len(k) for r in rows for k in r)
    tprint(f"[RoPE] inner dims over (row, token) factors: {dict(sorted(dims.items()))}; distinct multi-occurrence "
           f"kernels {len({k for r in rows for k in r if len(k) > 1})}; min eigen-ratio by dim "
           f"{ {m: f'{min(v):.2e}' for m, v in st.items()} }; cost {COST['rope same-row exact']:.0f}s")
    idx = np.arange(M)
    compare("RoPE: exact same-row (4 plane norms, rank-m GH) vs RoPE MC", rex, mr, ser, idx, detr)
    rep = np.array([any(len(k) > 1 for k in r) for r in rows])
    compare("RoPE: exact vs MC [rows with repeats]", rex[rep], mr[rep], ser[rep], idx[rep], detr[rep])
    nope = np.array([ex[keys[t, t]] for t in range(M)])
    check("RoPE == NoPE on rows without repeats (two different outer quadratures)", np.abs(rex - nope)[~rep].max() < 1e-9,
          f"max diff {np.abs(rex - nope)[~rep].max():.1e}")
    t = time.time()
    r0 = rope_same_row(rows, dict(BASE, ni=16, n4=3), omega=np.zeros(4))
    check("RoPE code at omega=0 reproduces NoPE same-row", np.abs(r0 / nope - 1).max() < 1e-6,
          f"max rel diff {np.abs(r0 / nope - 1).max():.2e} ({time.time() - t:.0f}s)")
    compare("control RoPE (e) NoPE identical-repeat formula", nope[rep], mr[rep], ser[rep], idx[rep], detr[rep], fire=True)
    tot = rope_same_row(rows, BASE, outer="total")
    tprint(f"[RoPE] exact - total-norm twin on repeat rows: max|diff|={np.abs(rex - tot)[rep].max():.2e}, max "
           f"|diff|/se={(np.abs(rex - tot) / np.where(ser > 0, ser, np.inf))[rep].max():.2f}; exact - NoPE twin: "
           f"max|diff|={np.abs(rex - nope)[rep].max():.2e}")
    compare("control RoPE (f) one total norm split equally over planes", tot[rep], mr[rep], ser[rep], idx[rep],
            detr[rep], fire=True)
    t = time.time()
    rows4 = rope_keys(TOK_R4)
    mr4, ser4 = mc["rope4", True]
    t1 = time.time()
    r4 = rope_same_row(rows4, BASE)
    COST["rope stress batch exact"] = time.time() - t1
    rep4 = np.array([any(len(k) > 1 for k in r) for r in rows4])
    det4 = np.array([r == [(0,)] for r in rows4])
    i4 = np.arange(len(rows4))
    tprint(f"[RoPE stress] inner dims {dict(sorted(Counter(len(k) for r in rows4 for k in r).items()))}; cost "
           f"{COST['rope stress batch exact']:.0f}s")
    compare("RoPE stress batch: exact same-row vs MC", r4, mr4, ser4, i4, det4)
    n4 = same_row([tuple(sorted(Counter(TOK_R4[b, :i + 1].tolist()).values())) for b in range(2) for i in range(12)], BASE)
    t4 = rope_same_row(rows4, BASE, outer="total")
    tprint(f"[RoPE stress] exact - total-norm twin: max|diff|={np.abs(r4 - t4).max():.2e}")
    compare("control RoPE stress (e) NoPE formula", n4[rep4], mr4[rep4], ser4[rep4], i4[rep4], det4[rep4], fire=True)
    compare("control RoPE stress (f) one total norm", t4[rep4], mr4[rep4], ser4[rep4], i4[rep4], det4[rep4], fire=True)
    rsel = [T - 1]  # last row of sequence 0: one 3-occurrence and four 2-occurrence tokens
    for lab, qq in (("outer 6->12 per plane", dict(BASE, n4=12)), ("inner GH 16->32 per occurrence dim", dict(BASE, nir=32)),
                    ("Laplace h/2 + wider u range, 1-D GH 32->64", dict(BASE, h=0.125, u0=-33.0, u1=12.0, ni=64))):
        t1 = time.time()
        rel = np.abs(rope_same_row([rows[i] for i in rsel], qq) / rex[rsel] - 1).max()
        check(f"RoPE quadrature convergence ({lab})", rel < 1e-6, f"row {rsel}, max rel change {rel:.2e} ({time.time() - t1:.0f}s)")
    COST["rope convergence"] = time.time() - t

    tprint("costs (s): " + ", ".join(f"{k}={v:.1f}" for k, v in COST.items()))
    print(f"SUMMARY: {NPASS[0]} PASS, {len(FAILS)} FAIL" + (": " + "; ".join(FAILS) if FAILS else ""))


if __name__ == "__main__":
    main()
