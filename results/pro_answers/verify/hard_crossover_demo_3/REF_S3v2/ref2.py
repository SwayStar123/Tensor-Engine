"""Extra beyond-cubic cells: d = 2 (scan +-4) with an exp wall, and s = 0.05 (Q0-like)."""
import math, numpy as np
from ref import run
from scipy import stats
rng = np.random.default_rng(7)
K = 4.0
for s, r, n in ((0.3, 0.1, 16), (0.05, 0.1, 16), (0.05, 0.3, 24)):
    kc = K * s
    for d, t0, lam in ((1.0, 2.0, 2.0), (2.0, 4.0, 1.0)):
        for g in (0.5, 1.0):
            w0 = 0.5 * kc * (2 * d)**2 * 0.4   # wall = 40% of the quadratic at the top point, at the proxy
            wk = lambda k, g=g, w0=w0: w0 * 2**(g * k)
            run(f'wall s={s} d={d} g={g} w0={w0:.2f}', rng, n, r, d,
                lambda k, t, wk=wk, kc=kc, lam=lam, t0=t0: 0.5 * kc * (t - wk(k) * lam * math.exp(-lam * t0) / kc)**2
                + wk(k) * math.exp(lam * (t - t0)))
# Fisher one-sided 0.005 power: divergences at top two points, 2n trials per width
for n in (8, 16, 24, 40):
    for p256, p2048 in ((0.0, 0.25), (0.0, 0.5), (0.25, 0.5)):
        rr = np.random.default_rng(1)
        a = rr.binomial(2 * n, p256, 2000); b = rr.binomial(2 * n, p2048, 2000)
        rej = np.mean([stats.fisher_exact([[bi, 2 * n - bi], [ai, 2 * n - ai]], 'greater')[1] < 0.005 for ai, bi in zip(a, b)])
        print(f'Fisher n={n} p256={p256} p2048={p2048}: reject {rej:.3f}')
