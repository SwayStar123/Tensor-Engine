"""#297's Stein refusal on the square cases of correction (2), and on rows = uses < cols (conditionally square: G | X is
m x rank(A) = m x m). argv[1]: a #297 checkout."""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from tensor_engine.equivalents import Profile, Separable, inverse_power_limit
from tensor_engine.step_constants import stein_refusal


def law(m, n, k):
    return Separable(Profile(np.ones(1), np.full(1, float(m))), Profile(np.ones(1), np.full(1, float(n))),
                     Profile(np.ones(1), np.full(1, float(k))), np.full(1, float(k)))


for (m, n, k) in [(16, 16, 32), (16, 32, 16), (32, 16, 16), (16, 32, 64), (17, 16, 32)]:
    for p in [0.0, -0.25, -0.5, -1.0]:
        sep = law(m, n, k)
        print(f"rows {m} cols {n} uses {k} p {p:+.2f}: size limit 2|p| < {inverse_power_limit(sep):.3g}; "
              f"stein_refusal: {stein_refusal(sep, p) or '(none)'}")
