"""(a) Counterexample to Thm 2.2's (S) sentence: x1' = x2, x2' = 1 (both P), d = (1,1), x(0) = (1/n, 1/n), eps0 = 1/2.
y = e_1 is P-dual-feasible with value 1, (s_bar, w) = (2, (0,0)) is an envelope, no U-terms. In (S), after T_2 the
capped x2 may be any function with |x2| <= K; take x2 := 0. Then x1 is frozen below eps0: T_1 = inf.
(b) Thm 2.6.1 with an F-term of the wrong sign: x1' = s n^-2 (F), x2' = |x1| x2 (P), d = (1, 1). For s = -1, x1 crosses
0 at t = n (the lower bound x1 >= (a/2) n^-1 used in Thm 2.2's proof fails), yet T_2 has the same order as for s = +1."""
import math
from fractions import Fraction as Fr

for n in [10, 100, 1000]:
    eps0 = Fr(1, 2)
    T2 = eps0 - Fr(1, n)
    x1_T2 = Fr(1, n) + T2 * Fr(1, n) + T2 * T2 / 2
    print(f"(a) n={n}: T2={float(T2):.4f}, x1(T2)={float(x1_T2):.6f} < eps0; with x2 := 0 afterwards x1 is constant: T1 = inf")

for n in [1e3, 1e5, 1e7, 1e9]:
    out = []
    for s in [1, -1]:
        # x1(t) = 1/n + s t/n^2; ln x2 grows by int_0^t |x1|; T2 solves int_0^T |x1| = ln(eps0 n)
        target = math.log(0.5 * n)
        def I(t):
            if s == 1:
                return t / n + t * t / (2 * n * n)
            tc = n  # crossing time
            if t <= tc:
                return t / n - t * t / (2 * n * n)
            return 0.5 + (t - tc) ** 2 / (2 * n * n)
        lo, hi = 0.0, 1e3 * n
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if I(mid) < target else (lo, mid)
        out.append(lo)
    print(f"(b) n={n:.0e}: T2(s=+1)={out[0]:.4e}, T2(s=-1)={out[1]:.4e}, ratio={out[1] / out[0]:.4f}, T2/(n sqrt(2 ln n))={out[0] / (n * math.sqrt(2 * math.log(n))):.4f}")
