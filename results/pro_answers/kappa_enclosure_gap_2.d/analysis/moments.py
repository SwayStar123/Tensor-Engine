"""Closed-form moment constants for analysis.md Part D (mpmath, 40 digits; printed values rounded UP at 7 digits).

y = 64/chi^2_64: E y^s = 32^s Gamma(32 - s)/Gamma(32), s < 32.
m(n, d) := (E y^(n d/2))^(1/n) bounds ||prod of query factors p^i p'^j||_n with i + j = d, uniformly in C (Lemma D1).
r(n, k, N) := min_{p in [n k/2, 32)} (N E y^p)^(k/(2p)) bounds ||R*^k||_n, R* = max of N factors 8/|k_a| (Lemma D2).
Every p on the grid gives a valid bound, so the grid minimum is a valid bound.
"""
from mpmath import mp, mpf, gamma, ceil, log10, floor

mp.dps = 40


def ey(s):
    s = mpf(s)
    return mpf(32) ** s * gamma(32 - s) / gamma(32)


def up(x, digits=7):
    e = floor(log10(x)) - digits + 1
    return ceil(x / mpf(10) ** e) * mpf(10) ** e


def m(n, d):
    return ey(mpf(n * d) / 2) ** (mpf(1) / n)


def r(n, k, big_n):
    lo = mpf(n * k) / 2
    best, arg = None, None
    for i in range(0, 4000):
        p = lo + (32 - lo) * mpf(i) / 4000
        val = (big_n * ey(p)) ** (mpf(k) / (2 * p))
        if best is None or val < best:
            best, arg = val, p
    return best, arg


print('E y^s (rational for integer s):')
for s in (mpf(1) / 2, 1, mpf(3) / 2, 2, 3, 4, 8, 15, 16, 31):
    print(f'  s = {float(s):5.1f}: {mp.nstr(ey(s), 12)}')
print('m(n, d) = ||query monomial of degree d||_n (uniform over correlation matrices):')
for n in (1, 2):
    print('  n = %d: ' % n + '  '.join(f'd={d}: {mp.nstr(up(m(n, d)), 7)}' for d in range(0, 5)))
for big_n in (32, 64):
    print(f'r(n, k, N={big_n}) = bound on ||R*^k||_n, with the optimal p:')
    for n in (1, 2):
        row = []
        for k in range(1, 5):
            val, p = r(n, k, big_n)
            row.append(f'k={k}: {mp.nstr(up(val), 7)} (p={mp.nstr(p, 5)})')
        print(f'  n = {n}: ' + '  '.join(row))
print('Order-16 failure: E R*^64 >= E (8/|k_a|)^64 = E y^32 = infinity (Gamma(0)); order 15.99 finite.')
print('Uniform per-role check: sup_C E_C[y_a y_b]^n = E y^(2n), finite iff n < 16:')
for n in (8, 15, mpf('15.9')):
    print(f'  n = {float(n)}: E y^(2n) = {mp.nstr(ey(2 * n), 8)}')
