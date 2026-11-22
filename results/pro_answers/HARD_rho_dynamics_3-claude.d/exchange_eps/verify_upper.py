import numpy as np, itertools
from math import sqrt, pi, exp
from rec_eps import recursion
w = np.inf; cnt = 0
for (s1, s2), (h1, h2), c, L, (ea, eb), (q0, R) in itertools.product(((1, 1), (1.2, 1.3), (0.5, 2.0)), ((0, .7), (.5, .7), (3, 3)),
        (0.05, 0.5, 1.0), (4, 16), ((1, 1), (10, 10), (.3, 30), (30, .3), (100, 100)), ((1, 1), (2, .5))):
    o = recursion(L, c, h1, h2, ea, eb, s1, s2, q0, R); cnt += 1
    a = c * c * L * s1**2 * s2**2 / 2 / q0
    M = s1 * sqrt(1 + (1 + h1 / s1 / sqrt(pi))**2)
    E1 = ea * sqrt(q0) / (s2 * sqrt(R)); E2 = eb * sqrt(q0) / (s1 * sqrt(R))
    KD = exp(2 * a) * (s2 * h1 / E1 + h2 * M / (sqrt(2) * E2))
    w = min(w, (KD / np.sqrt(o["ED2"])).min())
print(cnt, "configs; min K_D/||D_l|| (must be >= 1):", w)
