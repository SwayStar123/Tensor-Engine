"""Referee library (independent of the author's onsetlib): exact pair LP by vertex enumeration in Fractions,
exact dual by vertex enumeration, L_i, and a log-time ODE integrator with an optional (S) cap.

System: d (list), terms = [(row, A_row, e, c)] meaning  xdot_row += c * n^-e * prod_j x_j^A_row[j]."""
import itertools, math
from fractions import Fraction as Fr

import numpy as np


def _solve(Mat, rhs):
    """Exact Gaussian elimination; returns None if singular."""
    n = len(Mat)
    M = [list(map(Fr, r)) + [Fr(b)] for r, b in zip(Mat, rhs)]
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def sigma_exact(d, terms, Z=frozenset()):
    """max sigma s.t. e_p + M_p delta >= sigma (rows not in Z), 0 <= delta <= d, delta_Z = 0. Vertex enumeration.
    Variables: delta_j (j not in Z), sigma. Returns (sigma, delta) or (inf, None) if no constrained pair."""
    N = len(d)
    free = [j for j in range(N) if j not in Z]
    pairs = [(i, A, Fr(e)) for (i, A, e, c) in terms if i not in Z]
    if not pairs:
        return math.inf, None
    # constraints a.x <= b with x = (delta_free..., sigma)
    cons = []
    for (i, A, e) in pairs:
        Mp = [Fr(A[j]) - (1 if j == i else 0) for j in range(N)]
        cons.append(([-Mp[j] for j in free] + [Fr(1)], e))  # sigma - M delta <= e
    for k, j in enumerate(free):
        row = [Fr(0)] * (len(free) + 1)
        row[k] = Fr(1)
        cons.append((row, Fr(d[j])))
        row2 = [Fr(0)] * (len(free) + 1)
        row2[k] = Fr(-1)
        cons.append((row2, Fr(0)))
    dim = len(free) + 1
    best, arg = None, None
    for S in itertools.combinations(range(len(cons)), dim):
        x = _solve([cons[s][0] for s in S], [cons[s][1] for s in S])
        if x is None:
            continue
        if all(sum(a * xi for a, xi in zip(row, x)) <= b for row, b in cons):
            if best is None or x[-1] > best:
                best, arg = x[-1], x
    delta = [Fr(0)] * N
    for k, j in enumerate(free):
        delta[j] = arg[k]
    return best, delta


def dual_exact(d, terms, Z=frozenset()):
    """min over y in simplex(pairs not in Z) of y.e + sum_{j not in Z} d_j w_j^+ : piecewise-linear convex;
    enumerate vertices of the epigraph LP in (y, mu): min y.e + d.mu, mu >= w(y), mu >= 0, sum y = 1, y >= 0."""
    N = len(d)
    free = [j for j in range(N) if j not in Z]
    pairs = [(i, A, Fr(e)) for (i, A, e, c) in terms if i not in Z]
    P = len(pairs)
    Ms = [[Fr(A[j]) - (1 if j == i else 0) for j in range(N)] for (i, A, e) in pairs]
    nv = P + len(free)
    # inequalities g.x <= h ; equality sum y = 1
    ineq = []
    for p in range(P):
        g = [Fr(0)] * nv
        g[p] = Fr(-1)
        ineq.append((g, Fr(0)))
    for k, j in enumerate(free):
        g = [Fr(0)] * nv
        g[P + k] = Fr(-1)
        ineq.append((g, Fr(0)))
        g2 = [Fr(0)] * nv
        for p in range(P):
            g2[p] = Ms[p][j]
        g2[P + k] = Fr(-1)
        ineq.append((g2, Fr(0)))  # w_j - mu_j <= 0
    eq = ([Fr(1)] * P + [Fr(0)] * len(free), Fr(1))
    obj = [e for (_, _, e) in pairs] + [Fr(d[j]) for j in free]
    best, arg = None, None
    for S in itertools.combinations(range(len(ineq)), nv - 1):
        x = _solve([eq[0]] + [ineq[s][0] for s in S], [eq[1]] + [ineq[s][1] for s in S])
        if x is None:
            continue
        if all(sum(a * xi for a, xi in zip(g, x)) <= h for g, h in ineq):
            v = sum(o * xi for o, xi in zip(obj, x))
            if best is None or v < best:
                best, arg = v, x
    return best, arg[:P]


def L_exact(d, terms):
    N = len(d)
    sig = {}
    for r in range(N):
        for Z in itertools.combinations(range(N), r):
            sig[frozenset(Z)] = sigma_exact(d, terms, frozenset(Z))[0]
    return [max(v for Z, v in sig.items() if i not in Z) for i in range(N)], sig


def onset_times(d, terms, n, eps0=0.5, x0scale=None, cap=None, cfun=None, smax=None):
    """Integrate in s = ln t and u = ln x (RK4, step so that max |du| <= 0.02). cap(j, t) -> value of x_j after its onset (in [eps0, K]);
    cap=None means uncapped (stop at first onset). cfun(p, t) -> coefficient multiplier (default: constant c_p).
    Returns list of onset times T_i (inf if none by smax)."""
    N = len(d)
    ln_n = math.log(n)
    x0scale = x0scale or [1.0] * N
    u0 = np.array([math.log(x0scale[j]) - float(d[j]) * ln_n for j in range(N)])
    Mt = np.array([[float(a) for a in A] for (_, A, _, _) in terms])
    rows = [t[0] for t in terms]
    lc = np.array([math.log(t[3]) - float(t[2]) * ln_n for t in terms])
    lE = math.log(eps0)
    T = [math.inf] * N
    done = [False] * N
    s0 = math.log(1e-9)
    smax = smax or (60.0 + 12 * ln_n)
    state = u0.copy()

    def rhs(s, u):
        t = math.exp(s)
        uu = u.copy()
        for j in range(N):
            if done[j]:
                uu[j] = math.log(cap(j, t))
        z = s + lc + Mt @ uu - np.array([uu[r] for r in rows])
        z = np.minimum(z, 600.0)
        out = np.zeros(N)
        for p, r in enumerate(rows):
            mult = cfun(p, t) if cfun else 1.0
            out[r] += mult * math.exp(z[p])
        for j in range(N):
            if done[j]:
                out[j] = 0.0
        return out

    s = s0
    u = state
    while not all(done) and s < smax:
        k1 = rhs(s, u)
        h = min(0.05, 0.02 / max(k1.max(), 1e-300))
        k2 = rhs(s + h / 2, u + h / 2 * k1)
        k3 = rhs(s + h / 2, u + h / 2 * k2)
        k4 = rhs(s + h, u + h * k3)
        un = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        for j in range(N):
            if not done[j] and un[j] >= lE:
                T[j] = math.exp(s + h * (lE - u[j]) / (un[j] - u[j]))
                done[j] = True
                if cap is None:
                    return T
        u, s = un, s + h
    return T
