"""More precise Var sqrt(n)(f1 - lim) for the sign-trained Model A (row system), argv: n reps seed."""
import sys
import numpy as np
from rowsys import chunked
from sign_ref import rowsS
n, reps, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
f0, f1 = chunked(rowsS, n, reps, max(1, 2_000_000 // n), rng)
v = n * f1.var()
print('n=%d reps=%d Var sqrt n f1 = %.4f (se %.4f)  Var f0 %.4f  mean sqrt n (f1-0.62000) %.4f' % (
    n, reps, v, v * np.sqrt(2 / reps), n * f0.var(), np.sqrt(n) * (f1.mean() - 0.62000)), flush=True)
