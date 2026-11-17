"""Second independent head MC of Omega_77 (toy T=8), to adjudicate the 2.9-sigma gap in query_tail.log Part D."""
import math
import numpy as np
from brk_lib import toy_R, D_H
from common import check, summary
R = toy_R(8)
t = 7
Lr = np.linalg.cholesky(R + 1e-15 * np.eye(8))
rng = np.random.default_rng(2027)
N, s, s2 = 0, 0.0, 0.0
while N < 60_000_000:
    B = 250_000
    q = rng.standard_normal((B, D_H)) * math.sqrt(R[t, t])
    Kk = Lr @ rng.standard_normal((B, 8, D_H))
    g = np.einsum("bc,btc->bt", q, Kk) / D_H
    vals = []
    for sg in (1, -1):
        e = np.exp(sg * g - (sg * g).max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        vals.append(np.einsum("bi,ij,bj->b", p, R, p))
    v = (vals[0] + vals[1]) / 2
    s += v.sum()
    s2 += (v * v).sum()
    N += B
mc = s / N
se = math.sqrt((s2 / N - mc * mc) / N)
lo, hi = 0.3205825592, 0.3205826436
print(f"head MC 6e7 (seed 2027): {mc:.10f} +- {se:.1e}")
check("second MC consistent with certified [0.3205825592, 0.3205826436]", lo - 4 * se <= mc <= hi + 4 * se, f"z to interval {(mc - min(max(mc, lo), hi)) / se:.2f}")
summary()
