"""Exact numeric implementation of the limit row map of the attention linear-coefficient program (S positions, d input
dimensions, T steps): the Gram-Schmidt / Cholesky / Ż recursion of `Programs.GenX.stG` / `thetaStarG` evaluated on the
coefficient vectors of the Gaussian row (every G-var is linear in the row), with the program's forms
(formal/TensorEngine/Proofs/AttentionLimit/{Tags,Forms,LinProg}.lean). It validates the Lean evaluation of the step-2
score for any S (`Programs.AttnNet.Step2L`, tests/test_claims_attention_limit.py::test_rowmap_oracle_*): the moments it
returns are the limit moments `attnMomStar`, and the Gram of its G-vars is checked in the tests against a Python mirror of
`Chain.gramEntry`.

Usage: python -m experiments.attn_rowmap_oracle ETA Y0 Y1 [Y2 ...] (S = d = the number of targets)."""
import sys
from math import sqrt

import numpy as np


def pair(a, b):
    return b * b + a if a < b else a * a + a + b


class Prog:
    def __init__(self, S, d, T, x, eta, y):
        self.S, self.d, self.T, self.x, self.eta, self.y = S, d, T, x, eta, y
        tags = []
        for c in range(d):
            tags.append(('emb', c))
        tags.append(('rd',))
        for p in range(S):
            for q in range(S):
                tags.append(('gh', p, q))
        for p in range(S):
            tags += [('fq', p), ('fk', p), ('fv', p)]
        for t in range(T + 1):
            for p in range(S):
                for q in range(S):
                    tags.append(('sc', t, p, q))
                    tags.append(('dp', t, p, q))
            for r in range(T + 1):
                for p1 in range(S):
                    for p in range(S):
                        tags.append(('aa', t, r, p1, p))
                        tags.append(('yy', t, r, p1, p))
            for p in range(S):
                tags += [('fo', t, p), ('fm', t, p), ('bo', t, p)]
        self.tags = sorted(tags, key=lambda a: (self.rk(a), self.enc(a)))
        self.idx = {a: i for i, a in enumerate(self.tags)}
        self.K = len(self.tags)

    def rk(self, a):
        k = a[0]
        if k in ('emb', 'rd'):
            return 0
        if k == 'gh':
            return 1
        if k in ('fq', 'fk', 'fv'):
            return 2
        t = a[1]
        off = {'sc': 1, 'aa': 2, 'fo': 3, 'fm': 4, 'yy': 5, 'bo': 6, 'dp': 7}[k]
        return 16 * (t + 1) + off

    def enc(self, a):
        k = a[0]
        if k == 'emb':
            return pair(0, a[1])
        if k == 'rd':
            return pair(1, 0)
        if k == 'gh':
            return pair(2, pair(a[1], a[2]))
        if k == 'fq':
            return pair(3, a[1])
        if k == 'fk':
            return pair(4, a[1])
        if k == 'fv':
            return pair(5, a[1])
        if k == 'sc':
            return pair(6, pair(a[1], pair(a[2], a[3])))
        if k == 'aa':
            return pair(7, pair(a[1], pair(a[2], pair(a[3], a[4]))))
        if k == 'fo':
            return pair(8, pair(a[1], a[2]))
        if k == 'fm':
            return pair(9, pair(a[1], a[2]))
        if k == 'yy':
            return pair(10, pair(a[1], pair(a[2], pair(a[3], a[4]))))
        if k == 'bo':
            return pair(11, pair(a[1], a[2]))
        if k == 'dp':
            return pair(12, pair(a[1], pair(a[2], a[3])))

    def use(self, a):
        k = a[0]
        return {'fq': (0, False), 'fk': (1, False), 'fv': (2, False)}.get(k) or (
            (3, False) if k == 'fo' else (3, True) if k == 'bo' else None)

    # ---- forms (dict Tag -> coef) ----
    def lin(self, *pairs):
        out = {}
        for c, f in pairs:
            for a, v in f.items():
                out[a] = out.get(a, 0.0) + c * v
        return out

    def bs(self, a):
        return {a: 1.0}

    def dl(self, p, f):
        return f - self.y[p]

    def pw(self, m, t, p, q):
        s = [m[('sc', t, p, j)] for j in range(self.S)]
        e = [np.exp(s[j]) if j <= p else 0.0 for j in range(self.S)]
        Z = sum(e)
        return e[q] / Z if q <= p else 0.0

    def dSF(self, m, t, p, q):
        pwv = self.pw(m, t, p, q)
        return pwv * (m[('dp', t, p, q)] - sum(m[('dp', t, p, j)] * self.pw(m, t, p, j) for j in range(self.S)))

    def hF(self, p):
        return {('emb', c): self.x[p][c] for c in range(self.d)}

    def sd(self, m, t):
        """Loc of block t from moments m (frozen)."""
        S, eta = self.S, self.eta
        loc = {}
        hs = [self.sd(m, r) for r in range(t)]

        def qF(p):
            return self.lin((1, self.bs(('fq', p))), *[(-eta * m[('gh', p1, p)], hs[r]['gQ'][p1]) for r in range(t) for p1 in range(S)])

        def kF(p):
            return self.lin((1, self.bs(('fk', p))), *[(-eta * m[('gh', p1, p)], hs[r]['gK'][p1]) for r in range(t) for p1 in range(S)])

        def vF(p):
            return self.lin((1, self.bs(('fv', p))), *[(-eta * m[('gh', p1, p)], hs[r]['gV'][p1]) for r in range(t) for p1 in range(S)])

        Q = [qF(p) for p in range(S)]
        K = [kF(p) for p in range(S)]
        V = [vF(p) for p in range(S)]
        A = [self.lin(*[(self.pw(m, t, p, q), V[q]) for q in range(S)]) for p in range(S)]
        Y = [self.lin((1, self.bs(('fo', t, p))), *[(-eta * m[('aa', t, r, p1, p)], hs[r]['gy'][p1]) for r in range(t) for p1 in range(S)]) for p in range(S)]
        v = self.lin((1, self.bs(('rd',))), *[(-eta * self.dl(p1, m[('fm', r, p1)]), hs[r]['Y'][p1]) for r in range(t) for p1 in range(S)])
        gy = [self.lin((self.dl(p, m[('fm', t, p)]), v)) for p in range(S)]
        gA = [self.lin((1, self.bs(('bo', t, p))), *[(-eta * m[('yy', t, r, p1, p)], hs[r]['A'][p1]) for r in range(t) for p1 in range(S)]) for p in range(S)]
        gV = [self.lin(*[(self.pw(m, t, p, q), gA[p]) for p in range(S)]) for q in range(S)]
        gQ = [self.lin(*[(self.dSF(m, t, p, q), K[q]) for q in range(S)]) for p in range(S)]
        gK = [self.lin(*[(self.dSF(m, t, p, q), Q[p]) for p in range(S)]) for q in range(S)]
        return dict(Q=Q, K=K, V=V, A=A, Y=Y, gy=gy, gA=gA, gQ=gQ, gK=gK, gV=gV, v=v)

    def inp(self, a, m):
        k = a[0]
        if k in ('fq', 'fk', 'fv'):
            return self.hF(a[1])
        if k == 'fo':
            return self.sd(m, a[1])['A'][a[2]]
        if k == 'bo':
            return self.sd(m, a[1])['gy'][a[2]]
        return {}

    def pab(self, a, m):
        k = a[0]
        if k == 'gh':
            return self.hF(a[1]), self.hF(a[2])
        if k == 'sc':
            s = self.sd(m, a[1])
            return s['Q'][a[2]], s['K'][a[3]]
        if k == 'aa':
            t, r, p1, p = a[1:]
            if r < t:
                return self.sd(m, r)['A'][p1], self.sd(m, t)['A'][p]
            return {}, {}
        if k == 'fm':
            s = self.sd(m, a[1])
            return s['v'], s['Y'][a[2]]
        if k == 'yy':
            t, r, p1, p = a[1:]
            if r < t:
                return self.sd(m, r)['gy'][p1], self.sd(m, t)['gy'][p]
            return {}, {}
        if k == 'dp':
            s = self.sd(m, a[1])
            return s['gA'][a[2]], s['V'][a[3]]
        return {}, {}


def run(S=2, d=2, T=2, x=None, eta=0.5, y=(1.0, 1.0), upto=None, verbose=False):
    if x is None:
        x = [[1.0 if p == c else 0.0 for c in range(d)] for p in range(S)]
    P = Prog(S, d, T, x, eta, list(y))
    K = P.K
    import collections
    m = collections.defaultdict(lambda: float('nan'))
    Z = np.zeros((K, K))        # coefficient vectors of Z_k over xi
    Dm = np.zeros((K, K))       # dir_k
    X = np.zeros((K, K))        # linear part of x~^k
    Xc = np.zeros(K)            # constant part of x~^k
    L = np.zeros((K, K))
    lam = np.zeros(K)
    Gam = np.zeros((K, K))
    cmat = np.zeros((K, K))     # c_kt
    gam = np.zeros((K, K))
    mat = []
    tr = []
    for k, a in enumerate(P.tags):
        u = P.use(a)
        if u is None:
            mat.append(('fresh', k)); tr.append(False)
        else:
            mat.append(('W', u[0])); tr.append(u[1])
    cls = [(mat[k], tr[k]) for k in range(K)]
    opp = [(mat[k], not tr[k]) for k in range(K)]
    usedLater = [any(mat[j] == mat[k] for j in range(k + 1, K)) for k in range(K)]
    for k, a in enumerate(P.tags):
        # moment hosted at k from stage-k row (Z_{<k})
        pa, pb = P.pab(a, m)
        va = sum((c * Z[P.idx[b]] for b, c in pa.items()), np.zeros(K))
        vb = sum((c * Z[P.idx[b]] for b, c in pb.items()), np.zeros(K))
        for b in list(pa) + list(pb):
            assert P.idx[b] < k, (a, b)
            assert not np.isnan(pa.get(b, 0.0)) and not np.isnan(pb.get(b, 0.0)), (a, b)
        if a[0] in ('gh', 'sc', 'aa', 'fm', 'yy', 'dp'):
            m[a] = float(va @ vb)
        # input of k
        if P.use(a) is None:
            Xc[k] = 1.0
            X[k] = 0
        else:
            f = P.inp(a, m)
            for b in f:
                assert P.idx[b] < k
            X[k] = sum((c * Z[P.idx[b]] for b, c in f.items()), np.zeros(K))
        # Gram with earlier same class
        for j in range(k + 1):
            if cls[j] == cls[k]:
                Gam[j, k] = Gam[k, j] = Xc[j] * Xc[k] + X[j] @ X[k]
        same = [s for s in range(k) if cls[s] == cls[k]]
        for s in same:
            num = Gam[k, s] - sum(L[s, t] * L[k, t] for t in same if t < s)
            L[k, s] = num / L[s, s] if abs(L[s, s]) > 1e-12 else 0.0
        diag = Gam[k, k] - sum(L[k, t] ** 2 for t in same)
        L[k, k] = sqrt(max(diag, 0.0))
        if abs(diag) < 1e-12:
            L[k, k] = 0.0
        # c_kt
        r = X[k] - sum((L[k, u_] * Dm[u_] for u_ in same), np.zeros(K))
        for t in range(k):
            if cls[t] == opp[k]:
                cmat[k, t] = r[t]
        lam[k] = (1.0 / L[k, k]) if (usedLater[k] and abs(L[k, k]) > 1e-12) else 0.0
        # gamma_k
        gam[k] = lam[k] * (L[k, k] * np.eye(K)[k] + sum((cmat[k, t] * Dm[t] for t in range(k) if cls[t] == opp[k]), np.zeros(K)))
        Dm[k] = lam[k] * (X[k] - sum((L[k, u_] * Dm[u_] for u_ in same), np.zeros(K)))
        Z[k] = (sum((L[k, s] * gam[s] for s in same), np.zeros(K)) + L[k, k] * np.eye(K)[k]
                + sum((cmat[k, t] * Dm[t] for t in range(k) if cls[t] == opp[k]), np.zeros(K)))
        if upto is not None and a == upto:
            break
    return P, m, Z, Dm, L



class Lin:
    """An affine form a·ξ + c in the Gaussian row ξ ~ N(0, I_K); the product of two forms is read by its expectation."""

    def __init__(self, coef, const=0.0):
        self.coef, self.const = coef, const

    def __add__(self, o):
        return Lin(self.coef + o.coef, self.const + o.const) if isinstance(o, Lin) else Lin(self.coef, self.const + o)

    __radd__ = __add__

    def __sub__(self, o):
        return self + (-1.0) * o

    def __mul__(self, o):
        if isinstance(o, Lin):
            return _Mean(float(self.coef @ o.coef) + self.const * o.const)
        return Lin(o * self.coef, o * self.const)

    __rmul__ = __mul__


class _Mean:
    def __init__(self, v):
        self.v = v

    def mean(self):
        return self.v


def limit_exact(prog, tol=1e-12):
    """The limit row map with moments of any program in the format of tests/tp_helpers (`_limit_m`), evaluated exactly:
    every G-var is an affine form in ξ, so every expectation is an inner product of coefficient vectors. Pivots below
    `tol` are read as 0 (`Programs.cholRec` divides by 0 as 0). Returns (z, m): the G-var forms and the limit moments."""
    from tests.tp_helpers import _cls_g, _opp_g
    mat, tr, sig, inputs, moments = prog
    K = len(mat)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    e = np.eye(K)
    z, dirs, L, lam, c, m, xs = [], [], {}, {}, {}, [], []

    def mom(b):
        val = moments(z, m, b, None)
        return 0.0 if val is None else float(val.mean())

    for k in range(K):
        m.append(mom(k))
        x = inputs(z, m, k, 1, np)
        xs.append(sig[k] * x if isinstance(x, Lin) else Lin(np.zeros(K), sig[k] * float(np.asarray(x).mean())))
        same = [s for s in range(k) if cl[s] == cl[k]]
        for s in same:
            num = (xs[k] * xs[s]).mean() - sum(L[s, t] * L[k, t] for t in same if t < s)
            L[k, s] = num / L[s, s] if abs(L[s, s]) > tol else 0.0
        diag = (xs[k] * xs[k]).mean() - sum(L[k, t] ** 2 for t in same)
        L[k, k] = sqrt(diag) if diag > tol else 0.0
        opp = [t for t in range(k) if cl[t] == _opp_g(mat, tr, k)]
        for t in opp:
            c[k, t] = xs[k].coef[t] - sum(L[k, u] * dirs[u].coef[t] for u in same)
        used_later = any(mat[j] == mat[k] for j in range(k + 1, K))
        lam[k] = 1.0 / L[k, k] if used_later and L[k, k] > 0 else 0.0

        def gam(s):
            return lam[s] * (L[s, s] * Lin(e[s]) + sum((c[s, t] * dirs[t] for t in range(s) if cl[t] == _opp_g(mat, tr, s)),
                                                       Lin(np.zeros(K))))
        zero = Lin(np.zeros(K))
        z.append(L[k, k] * Lin(e[k]) + sum((L[k, s] * gam(s) for s in same), zero) + sum((c[k, t] * dirs[t] for t in opp), zero))
        dirs.append(lam[k] * (xs[k] - sum((L[k, u] * dirs[u] for u in same), zero)))
    m.append(mom(K))
    return z, m


if __name__ == '__main__':
    from experiments.attn_step2 import closed_form
    eta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    y = tuple(float(v) for v in sys.argv[2:]) or (1.0, 1.0)
    P, m, Z, Dm, L = run(S=len(y), d=len(y), eta=eta, y=y)
    print('K', P.K)
    for t in range(P.T + 1):
        print('t', t, 'fm', [m[('fm', t, p)] for p in range(P.S)], 'sc', [[m[('sc', t, p, q)] for q in range(P.S)] for p in range(P.S)],
              'dp', [[m[('dp', t, p, q)] for q in range(P.S)] for p in range(P.S)])
    print('closed form score2', closed_form(eta, np.array(y))['score2'].tolist())
