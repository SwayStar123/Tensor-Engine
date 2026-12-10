"""Sums-of-monomials onset: pair LP (exact certificates), per-quantity exponents L_i, capped ODE / Euler solvers.

System: N quantities; terms (i, A_row, e, c): rate_i += c * n^-e * prod_j x_j^A_row[j];  x_i(0) = n^-d_i.
"""
import ctypes, itertools, math, os, subprocess
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))


class System:
    def __init__(self, d, terms):
        self.d = [Fr(x) for x in d]
        self.N = len(d)
        self.terms = [(i, [Fr(a) for a in A], Fr(e), float(c)) for (i, A, e, c) in terms]

    def M(self, p):
        i, A, _, _ = self.terms[p]
        m = list(A)
        m[i] -= 1
        return m


def _mask(sys_, Z):
    rows = [p for p, t in enumerate(sys_.terms) if t[0] not in Z]
    dm = [Fr(0) if j in Z else sys_.d[j] for j in range(sys_.N)]
    return rows, dm


def sigma_float(sys_, Z=frozenset()):
    """LP value sigma(Z): rows not in Z constrained, delta_Z = 0."""
    rows, dm = _mask(sys_, Z)
    N = sys_.N
    c = np.zeros(N + 1); c[-1] = -1
    Aub = np.array([[-float(x) for x in sys_.M(p)] + [1.0] for p in rows])
    bub = np.array([float(sys_.terms[p][2]) for p in rows])
    res = linprog(c, A_ub=Aub, b_ub=bub, bounds=[(0, float(x)) for x in dm] + [(None, None)], method="highs")
    return -res.fun, res.x[:N]


def dual_float(sys_, Z=frozenset()):
    rows, dm = _mask(sys_, Z)
    N, P = sys_.N, len(rows)
    # variables y_p (P), mu_j (N): min sum y e + sum dm mu ; mu_j >= w_j(y); sum y = 1
    c = np.array([float(sys_.terms[p][2]) for p in rows] + [float(x) for x in dm])
    Aub = np.zeros((N, P + N))
    for k, p in enumerate(rows):
        Aub[:, k] = [float(x) for x in sys_.M(p)]
    Aub[:, P:] = -np.eye(N)
    Aeq = np.concatenate([np.ones(P), np.zeros(N)])[None]
    res = linprog(c, A_ub=Aub, b_ub=np.zeros(N), A_eq=Aeq, b_eq=[1], bounds=[(0, None)] * (P + N), method="highs")
    return res.fun, res.x[:P], rows


def check_primal(sys_, Z, delta):
    """Exact: returns sigma_primal = min over constrained pairs of e + M delta, after checking 0<=delta<=d, delta_Z=0."""
    rows, dm = _mask(sys_, Z)
    assert all(0 <= delta[j] <= dm[j] for j in range(sys_.N)), "delta outside box"
    return min(sys_.terms[p][2] + sum(m * x for m, x in zip(sys_.M(p), delta)) for p in rows)


def check_dual(sys_, Z, y, rows):
    """Exact: y >= 0 on pairs `rows`, sum y = 1; returns y.e + sum_j d_j w_j^+ (an upper bound on sigma(Z))."""
    assert all(v >= 0 for v in y) and sum(y) == 1, "y not in simplex"
    N = sys_.N
    _, dm = _mask(sys_, Z)
    w = [sum(y[k] * sys_.M(p)[j] for k, p in enumerate(rows)) for j in range(N)]
    return sum(y[k] * sys_.terms[p][2] for k, p in enumerate(rows)) + sum(dm[j] * max(w[j], 0) for j in range(N)), w


def exact_certificate(sys_, Z=frozenset()):
    """(sigma, delta, y, rows, w) all exact Fractions with primal value == dual value; raises if rationalisation fails."""
    sf, dl = sigma_float(sys_, Z)
    _, yf, rows = dual_float(sys_, Z)
    for den in (10, 100, 1000, 10**4, 10**5, 10**6):
        delta = [Fr(float(x)).limit_denominator(den) for x in dl]
        rows_, dm = _mask(sys_, Z)
        delta = [min(max(x, Fr(0)), dm[j]) for j, x in enumerate(delta)]
        y = [Fr(float(v)).limit_denominator(den) for v in yf]
        s = sum(y)
        y = [v / s for v in y]
        sp = check_primal(sys_, Z, delta)
        sd, w = check_dual(sys_, Z, y, rows)
        if sp == sd:
            return sp, delta, y, rows, w
    raise RuntimeError(f"no exact certificate found: float sigma={sf}, primal {sp}, dual {sd}")


def subsets(N, excl=None):
    idx = [j for j in range(N) if j != excl]
    for r in range(len(idx) + 1):
        for Z in itertools.combinations(idx, r):
            yield frozenset(Z)


def L_exponents(sys_):
    """L_i = max over Z not containing i of sigma(Z) (exact on the float LP; rationalised by caller if wanted)."""
    N = sys_.N
    cache = {}
    for Z in subsets(N):
        if len(Z) < N:
            cache[Z] = sigma_float(sys_, Z)[0]
    L = [max(v for Z, v in cache.items() if i not in Z) for i in range(N)]
    return L, cache


def gfp(sys_, tau, iters=4000):
    """Kleene iteration from d of G_tau(b)_i = max(0, min(d_i, min_m (e + A b)_i - tau))."""
    N = sys_.N
    b = np.array([float(x) for x in sys_.d])
    d = b.copy()
    for _ in range(iters):
        r = np.full(N, np.inf)
        for (i, A, e, c) in sys_.terms:
            r[i] = min(r[i], float(e) + float(sum(a * bj for a, bj in zip(A, b))))
        nb = np.maximum(0.0, np.minimum(d, r - tau))
        if np.max(np.abs(nb - b)) < 1e-13:
            return nb
        b = nb
    return b


def tau_from_gfp(sys_, hi=60.0):
    """tau_i = inf{tau : gfp_i(tau) = 0}, by bisection on tau (gfp is non-increasing in tau)."""
    out = []
    for i in range(sys_.N):
        lo, h = 0.0, hi
        for _ in range(50):
            m = (lo + h) / 2
            if gfp(sys_, m)[i] > 1e-9:
                lo = m
            else:
                h = m
        out.append(h)
    return out


# ---------------- ODE in (s = ln t, u = ln x), RK4, optional cap ------------------
def ode_times(sys_, n, eps0=0.5, capped=True, du=0.01, hmax=0.05, smax=400.0):
    N = sys_.N
    ln_n = math.log(n)
    u = -np.array([float(x) for x in sys_.d]) * ln_n
    lE = math.log(eps0)
    Aall = np.array([[float(a) for a in t[1]] for t in sys_.terms])
    off = np.array([float(t[3]) and (math.log(t[3]) - float(t[2]) * ln_n - float(t[1][t[0]]) * 0) for t in sys_.terms])
    row = np.array([t[0] for t in sys_.terms])
    # d u_i / ds = sum_m c n^-e exp(s + (A_m - e_i).u)
    Mall = Aall.copy()
    for p, t in enumerate(sys_.terms):
        Mall[p, t[0]] -= 1.0
    done = np.zeros(N, bool)
    T = [math.inf] * N
    s = math.log(1e-12)

    def f(s, u):
        z = np.minimum(s + off + Mall @ u, 700.0)
        r = np.zeros(N)
        np.add.at(r, row, np.exp(z))
        r[done] = 0.0
        return r

    while s < smax and not done.all():
        k1 = f(s, u)
        mx = k1.max()
        h = hmax if mx <= 0 else min(du / mx, hmax)
        k2 = f(s + h / 2, u + h / 2 * k1)
        k3 = f(s + h / 2, u + h / 2 * k2)
        k4 = f(s + h, u + h * k3)
        un = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        cross = (~done) & (un >= lE)
        if cross.any():
            for j in np.where(cross)[0]:
                a, b = u[j] - lE, un[j] - lE
                T[j] = math.exp(s + h * (-a) / (b - a))
                done[j] = True
                un[j] = lE
            if not capped:
                return T
        u, s = un, s + h
    return T


# ---------------- Euler in C -------------------
_lib = None


def _load():
    global _lib
    if _lib is None:
        so = os.path.join(HERE, "euler.so")
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, os.path.join(HERE, "euler.c"), "-lm"])
        _lib = ctypes.CDLL(so)
        _lib.euler.restype = ctypes.c_longlong
    return _lib


def euler_times(sys_, n, eps0=0.5, capped=True, K=1.0, maxsteps=40_000_000, eta=1.0):
    lib = _load()
    N, P = sys_.N, len(sys_.terms)
    A = np.array([[float(a) for a in t[1]] for t in sys_.terms], dtype=np.float64)
    row = np.array([t[0] for t in sys_.terms], dtype=np.int32)
    coef = np.array([t[3] * float(n) ** (-float(t[2])) for t in sys_.terms], dtype=np.float64)
    x0 = np.array([float(n) ** (-float(x)) for x in sys_.d], dtype=np.float64)
    T = np.full(N, -1, dtype=np.int64)
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    lib.euler(N, P, ptr(A), ptr(row), ptr(coef), ptr(x0), ctypes.c_double(eps0), ctypes.c_double(K),
              ctypes.c_int(1 if capped else 0), ctypes.c_longlong(maxsteps), ctypes.c_double(eta), ptr(T))
    return [math.inf if t < 0 else float(t) for t in T]
