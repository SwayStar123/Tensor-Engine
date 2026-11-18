"""Moment brackets (both answers), sol's (9) and both cubatures vs. high-accuracy truth at (t, s) = (7, 6)."""
import sys, time
from fractions import Fraction as Fr
import numpy as np
from common import *
from brackets import *
from cubature import *

t, s = 7, 6
KS = [("tok2", token_gram([0, 1, 0, 0, 1, 1, 0, 1])), ("tok3", token_gram([0, 1, 0, 2, 1, 0, 2, 1])),
      ("rand", random_gram(8, 1))]
RHOS = [Fr(1, 2), Fr(-1, 4), Fr(1, 100)]
IDX = [(6, 6, 5, 5), (0, 1, 2, 3)]


def rel(lo, hi):
    return (float(hi) - float(lo)) / float(lo)


def sol_eq9_b(Gf):
    B = Gf[:t, t:]
    dd = B[:, None, :, None] - B[:, None, None, :] - B[None, :, :, None] + B[None, :, None, :]
    return 4 * np.abs(dd).max()


for name, K in KS:
    for qq in (8, 26):
        for rho in RHOS:
            G = gamma(K, t, s, Fr(qq), Fr(qq), rho * qq)
            A, Gf = factor(G)
            r = A.shape[1]
            b = sol_eq9_b(Gf)
            for idx in IDX:
                m = Moments(G, t, s, idx).all()
                t0 = time.time()
                if r <= 4:
                    tru = truth_gh(A, t, s, idx, 40 if r == 4 else 120)
                    tru2 = truth_gh(A, t, s, idx, 50 if r == 4 else 160)
                    err = abs(tru - tru2)
                    how = "GH"
                else:
                    tru, err = truth_rqmc(A, t, s, idx, 20, 16)
                    how = "RQMC"
                sl, sh, _ = sol_best(m)
                al1, ah1 = astra_bracket(m, 1)
                al8, ah8 = astra_bracket(m, 8)
                tay = astra_taylor_test(m)
                ok = lambda lo, hi: "in" if float(lo) <= tru + 3 * err and float(hi) >= tru - 3 * err else "OUT"
                print(f"{name} |q|2={qq} rho={str(rho):5s} idx={idx} r={r} I={tru:.10e} +-{err:.1e}({how}) | "
                      f"sol[{float(sl):.6e},{float(sh):.6e}] {ok(sl, sh)} w={float(rel(sl, sh)):.2e} | "
                      f"astra1[{float(al1):.6e},{float(ah1):.6e}] {ok(al1, ah1)} w={float(rel(al1, ah1)):.2e} | "
                      f"astra8 {ok(al8, ah8)} w={float(rel(al8, ah8)):.2e} | astraTaylorTest={tay:.2e} | "
                      f"sol(9) b={b:.3g} e^2b-1={np.expm1(2 * b):.2e}", flush=True)
