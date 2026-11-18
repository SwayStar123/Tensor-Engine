"""Where does the integrated omitted error of the same-row E[N Z^2] come from (chi_8 nodes)?"""
import numpy as np
import headlaw as hl
import k4_lib as L

D, T = 8, 32
R = hl.R_of(hl.cov_C(T), hl.EPS)
for t in (31, 3):
    n = t + 1
    H = np.eye(n) - 1.0 / n
    A = H @ R[:n, :n] @ H.T
    x, w = hl.chi8_nodes(24, R[t, t])
    tot = totM = 0.0
    parts = []
    for q2, wq in zip(x, w):
        c = L.Clique(q2 / D ** 2 * A, [n], [0] * 4, R[:n, :n])
        M, Mh = L.exact_M(c), L.telescope(c)
        parts.append((q2, wq * M, wq * (M - Mh)))
        tot += wq * (M - Mh)
        totM += wq * M
    print(f"t={t}: integral M={totM:.6e}, integral omitted={tot:.3e}")
    for lo, hi in ((0, 26), (26, 60), (60, 1e9)):
        sM = sum(p[1] for p in parts if lo <= p[0] < hi)
        sE = sum(p[2] for p in parts if lo <= p[0] < hi)
        print(f"   |q|^2 in [{lo},{hi}): share of integral M {sM/totM:.3e}, omitted {sE:.3e} ({sE/tot:.2%} of total omitted)")
