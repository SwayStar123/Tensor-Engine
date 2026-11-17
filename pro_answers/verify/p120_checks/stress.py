"""PR #295 row_moments / sum_p2 at stress points against the mpmath reference: value error, PR bound, bound/value.
Usage: python stress.py [index ...] (default all); one line per moment."""
import sys
import time

import mpmath as mp

import ref

sys.path.insert(0, "/home/user/pr295")
from tensor_engine import softmax_moments as sm  # noqa: E402

KEYS = [((4,), 0), ((), 4), ((2, 2), 0), ((1, 1, 1, 1), 0), ((2,), 2), ((2,), 0), ((), 1)]
POINTS = [  # (n, C, sink logit or None, sigma)
    (8, 1, None, 3.0), (8, 1, None, 10.0), (8, 1, None, 30.0),
    (10000, 1, None, 3.0), (10000, 1, None, 10.0), (10000, 1, None, 30.0),
    (8, 1000, 5.0, 10.0), (64, 16, -3.0, 3.0), (10000, 10000, 5.0, 30.0),
    (1000000, 1, None, 10.0), (1000000, 0, None, 3.0), (1000000, 0, None, 0.5),
]

if __name__ == "__main__":
    pick = [int(a) for a in sys.argv[1:]] or range(len(POINTS))
    for i in pick:
        n, C, beta, sigma = POINTS[i]
        keys = [k for k in KEYS if not (k[1] and not C) and len(k[0]) <= n]
        t = time.time()
        pr = sm.row_moments(n, C, sigma, 4, beta)
        t_pr = time.time() - t
        t = time.time()
        B = 0 if beta is None else mp.exp(beta)
        exact = ref.moments(n, C, B, sigma, keys)
        t_ref = time.time() - t
        for k in keys:
            c, x = pr[k], exact[k]
            err = abs(mp.mpf(c.value) - x)
            print(f"n={n} C={C} sink={beta} sigma={sigma} {k}: ref={mp.nstr(x, 16)} pr={c.value:.16e} "
                  f"|err|/ref={mp.nstr(err / x, 3)} bound/ref={mp.nstr(mp.mpf(c.bound) / x, 3)} "
                  f"bound>=err={c.bound >= err}", flush=True)
        print(f"  time pr={t_pr:.2f}s ref={t_ref:.0f}s", flush=True)
