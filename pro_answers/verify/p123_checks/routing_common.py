"""Shared quadrature / Monte Carlo helpers for the section-6 routing checks."""
import itertools
import math

import numpy as np
from scipy.special import gammaln, roots_legendre

FAILS = 0
Z_LIMIT = 4.0


# ---------------------------------------------------------------- reporting
def check(name, formula, mean, se, controls=(), tol_rel=None):
    """PASS if |formula-mean|/se < 4; every control (label, value) must be separated (|z|>4)."""
    global FAILS
    z = (formula - mean) / se if se > 0 else 0.0
    ok = abs(z) < Z_LIMIT
    if tol_rel is not None:
        ok = ok and abs(formula - mean) <= tol_rel * abs(mean)
    FAILS += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'} {name}: formula={formula:.8g} MC={mean:.8g}+-{se:.2g} z={z:+.2f}")
    for lab, val in controls:
        zc = (val - mean) / se
        sep = abs(zc) > Z_LIMIT
        FAILS += 0 if sep else 1
        print(f"   {'PASS' if sep else 'FAIL'} control[{lab}] must fail: value={val:.8g} z={zc:+.1f}"
              f" (rel dev {(val - mean) / abs(mean):+.3%})")
    return ok


def finish():
    print(f"FAILS: {FAILS}")


# ---------------------------------------------------------------- Monte Carlo
def mc_chunks(N, sigma, ndraw, chunk, seed):
    rng = np.random.default_rng(seed)
    done = 0
    while done < ndraw:
        m = min(chunk, ndraw - done)
        yield rng, rng.standard_normal((m, N)) * sigma
        done += m


def topk_mask(z, k):
    """Boolean mask of the k largest per row (ties have probability zero)."""
    if k >= z.shape[1]:
        return np.ones_like(z, dtype=bool)
    idx = np.argpartition(-z, k - 1, axis=1)[:, :k]
    mask = np.zeros(z.shape, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return mask


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Acc:
    def __init__(self):
        self.n, self.s, self.s2 = 0, {}, {}

    def add(self, d):
        m = len(next(iter(d.values())))
        self.n += m
        for key, v in d.items():
            self.s[key] = self.s.get(key, 0.0) + float(np.sum(v))
            self.s2[key] = self.s2.get(key, 0.0) + float(np.sum(v * v))

    def get(self, key):
        mean = self.s[key] / self.n
        var = max(self.s2[key] / self.n - mean * mean, 0.0)
        return mean, math.sqrt(var / self.n)


def mc_run(N, k, sigma, ndraw, fn, chunk=200_000, seed=12345):
    """fn(rng, z, p, mask) -> dict of per-draw arrays; returns Acc."""
    acc = Acc()
    for rng, z in mc_chunks(N, sigma, ndraw, max(1000, min(chunk, 8_000_000 // N)), seed):
        p = softmax(z)
        acc.add(fn(rng, z, p, topk_mask(z, k)))
    return acc


# ---------------------------------------------------------------- the defining sums of M(r;u)
def _partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in _partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


def distinct_sum(powersums, exps):
    """sum over distinct ordered labels of prod x_label^{exps[a]}, from power sums {m: sum x^m} (Moebius on partitions)."""
    if not exps:
        return 1.0
    total = 0.0
    for part in _partitions(list(range(len(exps)))):
        coef, term = 1.0, 1.0
        for block in part:
            coef *= (-1) ** (len(block) - 1) * math.factorial(len(block) - 1)
            term = term * powersums[sum(exps[i] for i in block)]
        total = total + coef * term
    return total


def defining_M(p, mask, r, u):
    """per-draw sum defining M(r;u) (p, mask arrays (m,N))."""
    q = sum(r) + sum(u)
    sel = {m: np.sum(np.where(mask, p ** m, 0.0), axis=1) for m in range(1, q + 1)}
    uns = {m: np.sum(np.where(mask, 0.0, p ** m), axis=1) for m in range(1, q + 1)}
    return distinct_sum(sel, list(r)) * distinct_sum(uns, list(u))


# ---------------------------------------------------------------- quadrature grid
def falling(a, j):
    out = 1
    for i in range(j):
        out *= a - i
    return out


class Grid:
    """Trapezoid in s=log t and h over [-7s,7s] on a panel grid (panels aligned with h nodes, GL inside panels)."""

    def __init__(self, sigma, N, ds=0.2, ng=6, span=7.0, qmin=1, dh=None):
        self.sigma, self.N = sigma, N
        self.dh = dh or min(0.15, sigma / 4)
        npan = int(math.ceil(2 * span * sigma / self.dh))
        self.h = -span * sigma + self.dh * np.arange(npan + 1)          # panel edges = h nodes
        x, w = roots_legendre(ng)
        mid = 0.5 * (self.h[:-1] + self.h[1:])
        self.z = (mid[:, None] + 0.5 * self.dh * x[None, :])            # (P, ng)
        self.wz = 0.5 * self.dh * w[None, :] * np.exp(-self.z ** 2 / (2 * sigma ** 2)) / (sigma * math.sqrt(2 * math.pi))
        self.phih = np.exp(-self.h ** 2 / (2 * sigma ** 2)) / (sigma * math.sqrt(2 * math.pi))
        lo = -span * sigma - math.log(N) - 26
        hi = span * sigma + 5
        self.ds = ds
        self.s = np.arange(lo, hi + ds / 2, ds)
        self.t = np.exp(self.s)

    def panels(self, r, tt, uu=None, minus_expm1=False):
        """panel integrals of e^{r z - t e^z - u e^{2z}} phi over each panel, shape (len(tt), [len(uu)], P)."""
        z = self.z.reshape(-1)
        base = np.exp(r * z)[None, :] * self.wz.reshape(-1)[None, :]
        e = np.exp(-tt[:, None] * np.exp(z)[None, :])
        if uu is None:
            f = e * base
            return f.reshape(len(tt), *self.z.shape).sum(-1)
        ez2 = np.exp(2 * z)
        out = np.empty((len(tt), len(uu), self.z.shape[0]))
        for j, u in enumerate(uu):
            damp = -np.expm1(-u * ez2) if minus_expm1 else np.exp(-u * ez2)
            out[:, j] = (e * damp[None, :] * base).reshape(len(tt), *self.z.shape).sum(-1)
        return out

    @staticmethod
    def upper(pan):
        """A^+ at the panel edges h_0..h_P: tail sums (last axis length P+1)."""
        c = np.cumsum(pan[..., ::-1], axis=-1)[..., ::-1]
        return np.concatenate([c, np.zeros_like(c[..., :1])], axis=-1)

    @staticmethod
    def lower(pan):
        c = np.cumsum(pan, axis=-1)
        return np.concatenate([np.zeros_like(c[..., :1]), c], axis=-1)


def M(r, u, N, k, sigma, **kw):
    """Formula (6.3) / (6.4) by quadrature."""
    r, u = list(r), list(u)
    ell, d = len(r), len(u)
    q = sum(r) + sum(u)
    if k < ell:
        return 0.0
    if k == N:
        if d:
            return 0.0
        g = Grid(sigma, N, **kw)
        A = {m: g.upper(g.panels(m, g.t))[:, 0] for m in set(r) | {0}}      # whole line = upper at h_0
        integ = math.exp(0) * np.exp(q * g.s) * A[0] ** (N - ell)
        for m in r:
            integ = integ * A[m]
        return falling(N, ell) / math.exp(gammaln(q)) * float(np.sum(integ)) * g.ds
    J = N - k - 1
    g = Grid(sigma, N, **kw)
    needed = set(r) | set(u) | {0}
    Ap = {m: g.upper(g.panels(m, g.t)) for m in needed}
    Am = {m: g.lower(g.panels(m, g.t)) for m in needed}
    t, h = g.t[:, None], g.h[None, :]
    integ = np.exp(q * g.s)[:, None] * np.exp(-t * np.exp(h)) * Ap[0] ** (k - ell)
    for m in r:
        integ = integ * Ap[m]
    bracket = 0.0
    if J - d >= 0:
        term = falling(J, d) * Am[0] ** (J - d)
        for m in u:
            term = term * Am[m]
        bracket = bracket + term
    if d >= 1 and J - d + 1 >= 0:
        sm = 0.0
        for b in range(d):
            prod = np.exp(u[b] * h)
            for b2 in range(d):
                if b2 != b:
                    prod = prod * Am[u[b2]]
            sm = sm + prod
        bracket = bracket + falling(J, d - 1) * Am[0] ** (J - d + 1) * sm
    integ = integ * bracket * g.phih[None, :]
    pref = N * math.comb(N - 1, k) * falling(k, ell) / math.exp(gammaln(q))
    return pref * float(np.sum(integ)) * g.ds * g.dh


def EsqrtQ2(N, k, sigma, du=0.5, mrange=40.0, **kw):
    """Formula (6.5) (k=N: whole-line powers)."""
    g = Grid(sigma, N, **kw)
    m = np.arange(-mrange, mrange + du / 2, du)
    uu = np.exp(m)
    wu = np.exp(-m / 2) * du
    total = 0.0
    chunk = 40
    for a in range(0, len(g.t), chunk):
        tt = g.t[a:a + chunk]
        if k == N:
            X = g.upper(g.panels(0, tt))[:, None, 0]                         # (T,1)
            D = g.upper(g.panels(0, tt, uu, True))[:, :, 0]
            Y = g.upper(g.panels(0, tt, uu, False))[:, :, 0]
            diff = X ** N - Y ** N
            contrib = np.sum(diff * wu[None, :], axis=1) * tt                # dt = t ds
            total += float(np.sum(contrib))
            continue
        J = N - k - 1
        X = g.upper(g.panels(0, tt))                                         # (T,H)
        Y = g.upper(g.panels(0, tt, uu, False))                              # (T,U,H)
        D = g.upper(g.panels(0, tt, uu, True))
        geo = sum(X[:, None, :] ** j * Y ** (k - 1 - j) for j in range(k))
        diff = D * geo                                                       # X^k - Y^k, stable
        Am = g.lower(g.panels(0, tt))
        pre = np.exp(-tt[:, None] * np.exp(g.h)[None, :]) * Am ** J * g.phih[None, :]
        uint = np.einsum("tuh,u->th", diff, wu)
        total += float(np.sum(pre * uint * tt[:, None])) * g.dh
    pref = (1.0 if k == N else N * math.comb(N - 1, k)) / (2 * math.sqrt(math.pi))
    return pref * total * g.ds
