"""PR #295 overlap at exact special values (eqs. 15, 52): H_n(0) = 1/n, H_n(1) = Q_n = sum_p2, H_2(1) + H_2(-1) = 1, and
H_2(-1) against a 1-D mpmath integral (n = 2, rho = -1: p_1 p'_1 = q(1 - q)... = 1/4 sech^2(sigma Z)); with timings."""
import sys
import time

import mpmath as mp

sys.path.insert(0, "/home/user/pr295")
from tensor_engine import softmax_moments as sm  # noqa: E402

mp.mp.dps = 30
for n, sigma in ((2, 3.0), (2, 10.0), (8, 10.0), (1000, 10.0)):
    for rho in (0.0, 1.0, -1.0, 0.3):
        t = time.time()
        c = sm.overlap(n, sigma, rho)
        line = f"n={n} sigma={sigma} rho={rho}: overlap={c.value:.16e} bound/value={c.bound / c.value:.2e} ({time.time() - t:.1f}s)"
        if rho == 0:
            line += f" | 1/n rel err {abs(c.value * n - 1):.1e}"
        if rho == 1:
            q = sm.sum_p2(n, sigma)
            line += f" | sum_p2={q.value:.16e} rel diff {abs(c.value / q.value - 1):.1e}"
        if rho == -1 and n == 2:
            # x' = -x per key: p_1 p'_1 with p_1 = 1/(1+e^{x2-x1}), p'_1 = 1/(1+e^{x1-x2}); d = x1 - x2 ~ N(0, 2 sigma^2)
            exact = 2 * mp.quad(lambda z: mp.npdf(z) / (4 * mp.cosh(sigma * mp.sqrt(2) * z / 2) ** 2), [-mp.inf, 0, mp.inf])
            line += f" | mpmath {mp.nstr(exact, 16)} rel err {mp.nstr(abs(c.value / exact - 1), 2)}"
        print(line, flush=True)
