"""Answer 3.3 applied to the toy binding moments E[N Z_t^i Z_s^j | q], i+j=2 (r=4), T=32."""
import math
import numpy as np
from common import check, summary
import headlaw as hl
import k4_lib as L

D, TH, T = 8, 1.0, 32
R = hl.R_of(hl.cov_C(T), hl.EPS)


def centred(R, n):
    Hm = np.eye(n) - np.full((n, n), 1.0 / n)
    return Hm


def blocks(t, s):
    nt, ns = t + 1, s + 1
    Ht, Hs = centred(R, nt), centred(R, ns)
    return nt, ns, Ht @ R[:nt, :nt] @ Ht.T, Ht @ R[:nt, :ns] @ Hs.T, Hs @ R[:ns, :ns] @ Hs.T


def clique(t, s, g, cols):
    """g = (g_tt, g_ts, g_ss); same row (t == s): single colour."""
    c = TH ** 2 / D ** 2
    nt, ns, Att, Ats, Ass = blocks(t, s)
    if t == s:
        return L.Clique(c * g[0] * Att, [nt], cols, R[:nt, :nt])
    S = c * np.block([[g[0] * Att, g[1] * Ats], [g[1] * Ats.T, g[2] * Ass]])
    return L.Clique(S, [nt, ns], cols, R[:nt, :ns])


COLS = {(2, 0): [0, 1, 0, 0], (1, 1): [0, 1, 0, 1], (0, 2): [0, 1, 1, 1]}


def mom(t, s, g, ij):
    cols = [0, 0, 0, 0] if t == s else COLS[ij]
    c = clique(t, s, g, cols)
    M = L.exact_M(c)
    Mh = L.telescope(c)
    return M, Mh, L.cs_bounds(c)[0], L.cs_bounds(c)[1], c


# ---- oracle check against the multiset enumeration at one node
rho2 = 8.0
M, Mh, b1, b2, c = mom(31, 31, (rho2,) * 3, None)
Mo = hl.SameRow(R, 31, 2).moments(rho2)[0][2]
check("same-row E[N Z^2] exact BLAS == multiset oracle", abs(M - float(Mo)) < 1e-11 * M, f"{M:.12e} vs {float(Mo):.12e}")
g = (8.0, 0.35 * 8, 8.0)
cr = hl.CrossRow(R, 31, 16, 2).moments(g)[0]
for ij in COLS:
    M = mom(31, 16, g, ij)[0]
    check(f"cross-row E[N Z_t^{ij[0]} Z_s^{ij[1]}] == multiset oracle", abs(M - float(cr[("N", *ij)])) < 1e-11 * M, f"{M:.12e} vs {float(cr[('N', *ij)]):.12e}")

PAIRS = [(31, 30), (31, 16), (16, 15), (3, 1), (2, 0)]
Q2 = [2, 8, 16, 26, 40]
print("\n== conditional table: relative omitted error |M-Mhat|/M for (i,j)=(2,0),(1,1),(0,2); CS bound/M; sharper bound/M")
for (t, s) in PAIRS + [(31, 31), (15, 15), (3, 3)]:
    print(f"pair t={t} s={s} (prefixes {t+1},{s+1})")
    for q2 in Q2:
        g = (q2, 0.35 * q2, q2)
        rows = [mom(t, s, g, ij) for ij in COLS] if t != s else [mom(t, s, g, None)]
        rel = [abs(M - Mh) / M for M, Mh, *_ in rows]
        cs = [b1 / M for M, Mh, b1, b2, _ in rows]
        sh = [b2 / M for M, Mh, b1, b2, _ in rows]
        print(f"  |q|^2={q2:3d} rel_omit {['%.2e' % x for x in rel]} CS/M {['%.2e' % x for x in cs]} sharper/M {['%.2e' % x for x in sh]}")
        nbad = sum(not (b1 >= abs(M - Mh) - 1e-14 * M and b2 >= abs(M - Mh) - 1e-14 * M) for M, Mh, b1, b2, _ in rows)
        check(f"CS bound valid t={t} s={s} q2={q2}", nbad == 0, f"{nbad} violations")

# ---- integrated same-row: chi_8 law, floor bracket endpoint (n=2)
print("\n== same-row chi_8 integration, n=2 floor bracket")
for t in (31, 15, 3):
    nt = t + 1
    x, w = hl.chi8_nodes(24, R[t, t])
    A = blocks(t, t)[2]
    sM = sMh = sAbs = 0.0
    eU = eUerr = eW = eBound = 0.0
    worst = (0, 0)
    for q2, wq in zip(x, w):
        c = clique(t, t, (q2,) * 3, [0, 0, 0, 0])
        M2, M2h = L.exact_M(c), L.telescope(c)
        u = c.u[0]
        B2 = c.B
        M0 = u @ B2 @ u
        M1 = np.sum(np.outer(u, u) * B2 * ((c.K[(0, 2)] * u) @ c.K[(0, 2)].T))
        m = u.sum()
        e = lambda M2_: (M0, M0 - M1 / m, M0 - 2 * M1 / m + M2_ / m ** 2)
        e0, e1, e2 = e(M2)
        main = (e0 + 2 * e1) / m ** 2
        K_ = 1 + 2 / m
        rem = K_ * e2
        err = K_ / m ** 2 * (M2h - M2)
        sM += wq * M2
        sMh += wq * M2h
        sAbs += wq * abs(M2h - M2)
        eU += wq * (main + rem)
        eW += wq * rem
        eUerr += wq * err
        eBound += wq * abs(K_ / m ** 2) * abs(M2h - M2)
        rr = abs(M2h - M2) / M2
        if rr > worst[0]:
            worst = (rr, q2)
    print(f"t={t} (prefix {nt}): int rel err of M2 {abs(sMh-sM)/sM:.3e} (abs-version {sAbs/sM:.3e}); worst node rel {worst[0]:.2e} at |q|^2={worst[1]:.1f}")
    print(f"   upper endpoint int={eU:.6e}, bracket width int={eW:.3e}; endpoint err {abs(eUerr):.3e} (rel to endpoint {abs(eUerr)/eU:.2e}, to width {abs(eUerr)/eW:.2e}); abs-coeff bound {eBound:.3e}")
    check(f"abs-coefficient accounting valid t={t}", eBound >= abs(eUerr) - 1e-18, f"bound {eBound:.2e} >= actual {abs(eUerr):.2e}")

# ---- Wishart grid, one pair
print("\n== Wishart 12x8x12 grid, pairs")
for (t, s) in ((31, 30), (31, 16), (16, 15)):
    Rq = np.array([[R[t, t], R[t, s]], [R[t, s], R[s, s]]])
    gs, ws = hl.wishart_nodes(Rq, 12, 8, 12)
    print(f"pair ({t},{s}): nodes {len(ws)}, weight sum {ws.sum():.6f}")
    for ij in COLS:
        sM = sMh = sAbs = 0.0
        worst = (0, None)
        for g, wq in zip(gs, ws):
            M, Mh, *_ = mom(t, s, tuple(g), ij)
            sM += wq * M
            sMh += wq * Mh
            sAbs += wq * abs(M - Mh)
            rr = abs(M - Mh) / M
            if rr > worst[0]:
                worst = (rr, g)
        print(f"   (i,j)={ij}: int rel err {abs(sMh-sM)/sM:.3e}, abs-version {sAbs/sM:.3e}, worst node {worst[0]:.2e} at g={np.round(worst[1],1)}")
summary()
