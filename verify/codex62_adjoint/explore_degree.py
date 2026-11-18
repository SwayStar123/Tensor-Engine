"""Exploratory (not outward-rounded): astra's scalar-Y Gauss / Radau bracket with more mixed moments (degree 2k)."""
from fractions import Fraction as Fr
from itertools import combinations_with_replacement as cwr
from math import comb, factorial
from collections import Counter
import mpmath
from mpmath import mp, mpf
from common import *

mp.dps = 50
t, s = 7, 6


def moments(G, idx, deg):
    Gm = [[mpf(g.numerator) / g.denominator for g in row] for row in G]
    u, v, w, x = idx
    base = Counter([u, v, t + w, t + x])
    out = {}
    for a in range(deg + 1):
        for b in range(deg + 1 - a):
            acc = mpf(0)
            for I in cwr(range(t), a):
                ci = Counter(I)
                mi = factorial(a)
                for c in ci.values():
                    mi //= factorial(c)
                for J in cwr(range(s), b):
                    cj = Counter(J)
                    mj = factorial(b)
                    for c in cj.values():
                        mj //= factorial(c)
                    n = base + ci + Counter({t + k: c for k, c in cj.items()})
                    q = sum(Gm[i][j] * ni * nj for i, ni in n.items() for j, nj in n.items()) / 2
                    acc += mi * mj * mpmath.exp(q)
            out[(a, b)] = acc / (mpf(t) ** (2 + a) * mpf(s) ** (2 + b))
    return out


def ymom(m, deg):
    return [sum(comb(j, a) * mpf(6) * factorial(a + 1) * factorial(j - a + 1) / factorial(j + 3) * m[(a, j - a)]
                for a in range(j + 1)) for j in range(deg + 1)]


def gauss_rule(mom, k):
    """k-node Gauss rule from moments mom[0..2k-1] via Hankel / Cholesky (Golub-Welsch)."""
    H = mpmath.matrix(k + 1, k + 1)
    for i in range(k + 1):
        for j in range(k + 1):
            H[i, j] = mom[i + j]
    R = mpmath.cholesky(H).T
    alpha = [R[j, j + 1] / R[j, j] - (R[j - 1, j] / R[j - 1, j - 1] if j else 0) for j in range(k)]
    beta = [R[j + 1, j + 1] / R[j, j] for j in range(k - 1)]
    Jm = mpmath.matrix(k, k)
    for j in range(k):
        Jm[j, j] = alpha[j]
        if j < k - 1:
            Jm[j, j + 1] = Jm[j + 1, j] = beta[j]
    E, Q = mpmath.eighe(Jm)
    return [E[i] for i in range(k)], [mom[0] * Q[0, i] ** 2 for i in range(k)]


f = lambda y: y ** -4


def bracket(M, k):
    """Gauss k nodes (moments <= 2k-1) and Radau node 1 + k nodes (moments <= 2k); top Hankel entry padded."""
    pad = lambda mom: list(mom[:2 * k]) + [mom[2 * k - 1] * 10**6]
    xs, ws = gauss_rule(pad(M), k)
    lo = sum(w * f(x) for x, w in zip(xs, ws))
    Mc = [M[j + 1] - M[j] for j in range(2 * k)]
    xr, wr = gauss_rule(pad(Mc), k)
    wr = [w / (x - 1) for x, w in zip(xr, wr)]
    up = (M[0] - sum(wr)) * f(mpf(1)) + sum(w * f(x) for x, w in zip(xr, wr))
    return lo, up


for name, K in (("tok3", token_gram([0, 1, 0, 2, 1, 0, 2, 1])), ("rand", random_gram(8, 1))):
    for qq in (8, 26):
        G = gamma(K, t, s, Fr(qq), Fr(qq), Fr(qq, 2))
        for idx in [(6, 6, 5, 5), (0, 1, 2, 3)]:
            m = moments(G, idx, 8)
            out = []
            for deg in (4, 6, 8):
                lo, up = bracket(ymom(m, deg), deg // 2)
                out.append(f"deg{deg}({4 + deg}v) w={float((up - lo) / lo):.2e}")
            print(f"{name} |q|2={qq} rho=1/2 idx={idx}: " + "  ".join(out), flush=True)
