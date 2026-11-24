"""Exact id-pattern strata of the probe (2 rows of 32 ids, i.i.d. uniform over 50304) and the target-law constants.
Exact rational arithmetic; printed as floats."""
from fractions import Fraction
from functools import lru_cache
import math

K, P = 50304, 32


@lru_cache(None)
def stirling(n, k):
    if n == k:
        return 1
    if k == 0 or k > n:
        return 0
    return k * stirling(n - 1, k) + stirling(n - 1, k - 1)


def falling(x, d):
    out = 1
    for i in range(d):
        out *= x - i
    return out


def row(d, free):
    """P(a row of 32 ids has exactly d distinct values, all inside a given set of `free` ids)."""
    return Fraction(stirling(P, d) * falling(free, d), K ** P)


# joint law of (excess j = 64 - #distinct ids, cross-row coincidence or not)
distinct_all = {d: Fraction(stirling(2 * P, d) * falling(K, d), K ** (2 * P)) for d in range(2 * P - 8, 2 * P + 1)}
no_cross = {}
for j in range(0, 9):
    tot = Fraction(0)
    for j1 in range(0, j + 1):
        d1, d2 = P - j1, P - (j - j1)
        tot += row(d1, K) * row(d2, K - d1)
    no_cross[j] = tot
p_no_cross = sum(row(d1, K) * sum(row(d2, K - d1) for d2 in range(1, P + 1)) for d1 in range(1, P + 1))
p_c = 1 - p_no_cross
print(f"P_c = P(rows share an id) = {float(p_c):.9f}")
print(f"P(all 64 distinct) = {float(distinct_all[64]):.9f}")
print("excess j | P(j excess) | P(j excess, cross-row coincidence) | share of P_c | cumulative tail share beyond j")
cross = {j: distinct_all[2 * P - j] - no_cross[j] for j in range(0, 9)}
tail = p_c
for j in range(0, 9):
    tail -= cross[j]
    print(f"  {j} | {float(distinct_all[2 * P - j]):.6e} | {float(cross[j]):.6e} | {float(cross[j] / p_c):.6e} | {float(tail / p_c):.3e}")
clean = Fraction(P * P, K) * Fraction(falling(K, 2 * P - 1), K ** (2 * P - 1))
print(f"clean single cross coincidence (1024 patterns (p, q), all other ids distinct): {float(clean):.9f}"
      f" = {float(clean / p_c):.6f} of P_c; each pattern {float(clean / 1024):.6e}")
print(f"  check: equals the j = 1 cross stratum: {clean == cross[1]}")

# targets: Zipf over K
h = sum(Fraction(1, i) for i in range(1, K + 1))
pi = [1 / (i * float(h)) for i in range(1, K + 1)]
ed = sum(1 - (1 - p) ** P for p in pi)
mass = sum(p * (1 - (1 - p) ** P) for p in pi)
single = sum(p * P * p * (1 - p) ** (P - 1) for p in pi)
print(f"H_K = {float(h):.6f}; E D = {ed:.4f}; E sum_(c in C) pi_c = {mass:.6f}; of which classes hit once: {single:.6f}")
bound_a = math.sqrt(2 / math.pi) * 2 * (mass + ed / K)
print(f"a-priori |E_targets a_out| <= sqrt(2/pi) 2 E sum_C |pi_c - 1/K| <= {bound_a:.5f} Lambda")
print(f"a-priori K b_out <= (2/pi) 4 E D = {(2 / math.pi) * 4 * ed:.3f}")

# exact target integration: E_targets a = sum_m omega_m sum_{|I| = m} f(I), omega_m = sum_c (pi_c - 1/K) pi_c^m (1 - pi_c)^(32 - m)
print("m | omega_m C(32, m) (mass of classes hit m times, weighted by pi_c - 1/K)")
tot = 0.0
for m in range(1, 13):
    w = sum((p - 1 / K) * p ** m * (1 - p) ** (P - m) for p in pi) * math.comb(P, m)
    tot += w
    print(f"  {m} | {w:.6e} | cumulative {tot:.6f}")
