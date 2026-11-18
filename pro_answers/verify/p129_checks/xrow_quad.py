"""A_ts of answer 5.1 by the deterministic route (exact conditional mixed moments x Wishart quadrature, headlaw.CrossRow)
against the MC of xrow_mc.py, for n = 1, 2; and the per-pair cost (states x nodes, seconds)."""
import time
import numpy as np
from common import check, summary, R_of
from headlaw import EPS, cov_C, CrossRow, wishart_nodes

z = np.load("xrow_mc_T32.npz")
R = R_of(cov_C(32), EPS)
for (t, s) in ((1, 0), (3, 1), (7, 6), (12, 3), (15, 14)):
    t0 = time.time()
    cr = CrossRow(R, t, s, kmax=2)
    nst = sum(len(v[0]) for k, v in cr.tab.items() if k[0] == "N")
    for nodes in ((12, 8, 12), (16, 10, 16)):
        G, W = wishart_nodes(R[np.ix_([t, s], [t, s])], *nodes)
        A1 = A2 = 0.0
        for g, w in zip(G, W):
            mom, mt, ms = cr.moments(g)
            EN, ENt, ENs, ENts = (float(mom[("N", i, j)]) for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)))
            A1 += w * EN / (mt * ms)
            A2 += w * (4 * EN - 2 * ENt / mt - 2 * ENs / ms + ENts / (mt * ms)) / (mt * ms)
        el = time.time() - t0
        for n, Aq in ((1, A1), (2, A2)):
            mc, se = z[f"m_A1_{n}"][t, s], z[f"s_A1_{n}"][t, s]
            print(f"  ({t},{s}) nodes {nodes}: A(n={n}) quad {Aq:.8f}  MC {mc:.8f} +- {se:.1e}  z {(Aq - mc) / se:+.2f}")
        print(f"    N-states (i+j<=2) {nst}, {len(W)} nodes, {el:.1f}s")
    check(f"({t},{s}): quadrature A_ts (n=1,2) agrees with MC within 4 se",
          all(abs(Aq - z[f"m_A1_{n}"][t, s]) < 4 * z[f"s_A1_{n}"][t, s] for n, Aq in ((1, A1), (2, A2))), "see lines above")
# control: independent queries (Gram correlation dropped) must miss the MC
t, s = 7, 6
cr = CrossRow(R, t, s, kmax=2)
Rq = R[np.ix_([t, s], [t, s])]
G, W = wishart_nodes(np.diag(np.diag(Rq)), 12, 8, 12)
A1 = sum(w * float(cr.moments(g)[0][("N", 0, 0)]) / (cr.moments(g)[1] * cr.moments(g)[2]) for g, w in zip(G, W))
zc = (A1 - z["m_A1_1"][t, s]) / z["s_A1_1"][t, s]
check("control: independent-query Gram misses A_76 (|z| > 5)", abs(zc) > 5, f"z {zc:+.1f}")
summary()
