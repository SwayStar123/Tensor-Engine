"""Run both certified cubatures where the node count is feasible; print parameters and node counts otherwise."""
import math, time
from fractions import Fraction as Fr
import numpy as np
from common import *
from cubature import *

t, s = 7, 6
KS = [("tok2", token_gram([0, 1, 0, 0, 1, 1, 0, 1])), ("tok3", token_gram([0, 1, 0, 2, 1, 0, 2, 1])),
      ("rand", random_gram(8, 1))]
for name, K in KS:
    for qq in (8, 26):
        rho = Fr(1, 2)
        G = gamma(K, t, s, Fr(qq), Fr(qq), rho * qq)
        A, Gf = factor(G)
        r = A.shape[1]
        for idx in [(6, 6, 5, 5), (0, 1, 2, 3)]:
            tru = truth_gh(A, t, s, idx, 50 if r == 4 else 160) if r <= 4 else truth_rqmc(A, t, s, idx)[0]
            for who, run in (("sol", lambda: sol_run(A, Gf, t, s, idx, 3e8)), ("astra", lambda: astra_run(A, t, s, idx, 3e8))):
                p, br = run()
                head = f"{name} |q|2={qq} rho=1/2 idx={idx} r={r} {who}: nodes={p['nodes']:.3e}"
                if br is None:
                    print(head, "(not run)", {k: v for k, v in p.items() if k in ("kappa", "L", "h", "J", "V")}, flush=True)
                    continue
                lo, hi = br
                print(head, f"secs={p['seconds']:.1f} [{lo:.10e},{hi:.10e}] truth={tru:.10e} "
                      f"{'in' if lo <= tru <= hi else 'OUT'} relwidth={(hi - lo) / lo:.2e} "
                      f"rel.err(sum vs truth)={(lo * ((1 + 1e-7) ** r if who == 'astra' else 1 + 1 / 8192) - tru) / tru:+.1e}", flush=True)
