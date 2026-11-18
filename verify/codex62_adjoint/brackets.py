"""The 15-moment brackets of both answers, outward-rounded (mpmath iv) with exact rational dual polynomials."""
from fractions import Fraction as Fr
from math import comb
import numpy as np
from mpmath import iv
from common import ivfr


def rat(x, den=10**6):
    return Fr(x).limit_denominator(den)


def mid(v):
    return float(v.mid)


# ---------- sol section 1: bivariate Taylor bracket, eq. (1)-(4) ----------
def sol_taylor(m, c, d, lam=None, eta=None):
    """Returns (lower, upper) intervals. lam=None means the floor certificate (eq. 1 polynomial, needs c=d=1)."""
    # polynomial in x=z-c, y=w-d: coefficients dict (a,b)->Fr
    T3 = {(a, b): Fr((-1) ** (a + b) * (a + 1) * (b + 1)) / (c ** (a + 2) * d ** (b + 2))
          for a in range(4) for b in range(4 - a)}
    if lam is None:
        assert c == 1 and d == 1
        Q = {(4, 0): Fr(5), (3, 1): Fr(8), (2, 2): Fr(9), (1, 3): Fr(8), (0, 4): Fr(5)}
    else:
        Q = {(4, 0): 5 + 4 * lam, (2, 2): 9 + 4 / lam + 4 / eta, (0, 4): 5 + 4 * eta}
    def integ(P):
        # expand (z-c)^a (w-d)^b in monomials z^i w^j
        acc = iv.mpf(0)
        for (a, b), co in P.items():
            for i in range(a + 1):
                for j in range(b + 1):
                    k = co * comb(a, i) * comb(b, j) * (-c) ** (a - i) * (-d) ** (b - j)
                    acc += ivfr(Fr(k)) * m[(i, j)]
        return acc
    lo_t = integ(T3)
    up = integ({k: T3.get(k, 0) + Q.get(k, 0) for k in set(T3) | set(Q)})
    jen = m[(0, 0)] / ((m[(1, 0)] / m[(0, 0)]) ** 2 * (m[(0, 1)] / m[(0, 0)]) ** 2)
    return lo_t, jen, up


def sol_best(m):
    """Intersect the floor certificate with the mean-anchored one (lam, eta at rational optimum)."""
    lo1, jen, up1 = sol_taylor(m, Fr(1), Fr(1))
    c, d = rat(mid(m[(1, 0)] / m[(0, 0)])), rat(mid(m[(0, 1)] / m[(0, 0)]))
    # central moments for lam, eta
    def M(a, b):
        acc = 0.0
        for i in range(a + 1):
            for j in range(b + 1):
                acc += comb(a, i) * comb(b, j) * float(-c) ** (a - i) * float(-d) ** (b - j) * mid(m[(i, j)])
        return acc
    lam = rat(np.sqrt(max(M(2, 2), 1e-300) / max(M(4, 0), 1e-300)), 10**4) or Fr(1)
    eta = rat(np.sqrt(max(M(2, 2), 1e-300) / max(M(0, 4), 1e-300)), 10**4) or Fr(1)
    lo2, _, up2 = sol_taylor(m, c, d, lam, eta)
    lo = max(lo1.a, lo2.a, jen.a)
    hi = min(up1.b, up2.b)
    return lo, hi, dict(floor=(lo1, up1), anchored=(lo2, up2, c, d, lam, eta), jensen=jen)


# ---------- astra section 1: scalar Y = lam z + (1-lam) w, Hermite / Radau ----------
def beta_poly_int(a, b, l0, l1):
    """int_{l0}^{l1} 6 lam^{a+1} (1-lam)^{b+1} dlam, exact."""
    acc = Fr(0)
    for k in range(b + 2):
        p = a + 1 + k
        acc += comb(b + 1, k) * (-1) ** k * (l1 ** (p + 1) - l0 ** (p + 1)) / (p + 1)
    return 6 * acc


def y_moments(m, l0, l1):
    return [sum((ivfr(Fr(comb(j, a)) * beta_poly_int(a, j - a, l0, l1)) * m[(a, j - a)] for a in range(j + 1)),
                iv.mpf(0)) for j in range(5)]


def hermite(nodes, f, df):
    """Exact rational Hermite interpolant: nodes list of (x, need_derivative). Returns coefficient list."""
    rows, rhs = [], []
    n = sum(1 + dv for _, dv in nodes)
    for x, dv in nodes:
        rows.append([x ** k for k in range(n)])
        rhs.append(f(x))
        if dv:
            rows.append([k * x ** (k - 1) if k else Fr(0) for k in range(n)])
            rhs.append(df(x))
    # Gauss elimination over Fractions
    A = [r + [b] for r, b in zip(rows, rhs)]
    for i in range(n):
        p = next(k for k in range(i, n) if A[k][i] != 0)
        A[i], A[p] = A[p], A[i]
        for k in range(n):
            if k != i and A[k][i] != 0:
                fac = A[k][i] / A[i][i]
                A[k] = [a - fac * b for a, b in zip(A[k], A[i])]
    return [A[i][n] / A[i][i] for i in range(n)]


f4 = lambda y: 1 / y ** 4
df4 = lambda y: -4 / y ** 5


def quad_roots(mom):
    """Roots of the monic quadratic orthogonal to 1, y under a measure with moments mom[0..3] (floats)."""
    M = np.array([[mom[0], mom[1]], [mom[1], mom[2]]])
    c0, c1 = np.linalg.solve(M, -np.array([mom[2], mom[3]]))
    return np.roots([1, c1, c0])


def astra_piece(M):
    mf = [mid(x) for x in M]
    if mf[0] == 0:
        return iv.mpf(0), iv.mpf(0)
    def nodes(mom, floor):
        r = np.real(quad_roots(mom))
        r = sorted(max(x, floor) for x in r)
        a, b = rat(r[0]), rat(r[1])
        if b <= a:
            b = a + Fr(1, 10**6)
        if a <= 1:
            a, b = Fr(1) + Fr(1, 10**6), max(b, Fr(1) + Fr(2, 10**6))
        return a, b
    a, b = nodes(mf[:4], 1.0)
    P3 = hermite([(a, 1), (b, 1)], f4, df4)
    mc = [mf[k + 1] - mf[k] for k in range(4)]  # moments of (Y-1) dnu
    c, d = nodes(mc, 1.0)
    P4 = hermite([(Fr(1), 0), (c, 1), (d, 1)], f4, df4)
    lo = sum((ivfr(p) * M[k] for k, p in enumerate(P3)), iv.mpf(0))
    up = sum((ivfr(p) * M[k] for k, p in enumerate(P4)), iv.mpf(0))
    jen = M[0] * (M[0] / M[1]) ** 4
    return iv.mpf([max(lo.a, jen.a), max(lo.a, jen.a)]), iv.mpf([min(up.b, M[0].b), min(up.b, M[0].b)])


def astra_bracket(m, pieces=1):
    lo = hi = iv.mpf(0)
    for k in range(pieces):
        a, b = astra_piece(y_moments(m, Fr(k, pieces), Fr(k + 1, pieces)))
        lo += a
        hi += b
    return lo.a, hi.b


def astra_taylor_test(m):
    M = y_moments(m, Fr(0), Fr(1))
    return mid(35 * (M[4] - 4 * M[3] + 6 * M[2] - 4 * M[1] + M[0]) / M[0] * (M[1] / M[0]) ** 4)
