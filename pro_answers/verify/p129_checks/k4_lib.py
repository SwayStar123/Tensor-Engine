"""r=4 sub-clique contraction library (answer 3.3). Vertices 0..3 (answer's 1..4); numerator edge (0,1) carries R.
Vertex v has colour cols[v] in {0 (row t), 1 (row s)}; S is the joint covariance of the two centred rows;
Gamma_{vw}(i,j) = S[sl[cols[v]], sl[cols[w]]][i,j]."""
import numpy as np

EP = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]          # the five non-numerator edges, telescoping order


class Clique:
    def __init__(self, S, sizes, cols, R, a=None):
        off = np.cumsum([0] + list(sizes))
        self.sl = [slice(off[c], off[c + 1]) for c in range(len(sizes))]
        self.S, self.cols, self.R = S, cols, R
        n = [sizes[c] for c in cols]
        self.a = a if a is not None else [np.full(k, 1.0 / k) for k in n]
        self.u = [self.a[v] * np.exp(np.diag(S)[self.sl[cols[v]]] / 2) for v in range(4)]
        self.z = [x.sum() for x in self.u]
        self.pi = [x / zz for x, zz in zip(self.u, self.z)]
        self.G = {(v, w): S[self.sl[cols[v]], self.sl[cols[w]]] for v in range(4) for w in range(v + 1, 4)}
        self.K = {e: np.exp(g) for e, g in self.G.items()}
        self.H = {e: k - 1 for e, k in self.K.items()}
        self.B = R * self.K[(0, 1)]

    def edges(self, kind):
        """kind: dict edge -> 'K' / 'H' / 'B'/ None (missing). Returns edge matrices dict (v<w)."""
        return {e: (self.B if e == (0, 1) else self.K[e] if kind[e] == "K" else self.H[e]) for e in kind if kind[e]}


def W(Wd, v, w):
    return Wd[(v, w)] if v < w else Wd[(w, v)].T


def brute(c, Wd):
    u = c.u
    return np.einsum("a,b,c,d,ab,ac,ad,bc,bd,cd->", u[0], u[1], u[2], u[3], Wd[(0, 1)], Wd[(0, 2)], Wd[(0, 3)],
                     Wd[(1, 2)], Wd[(1, 3)], Wd[(2, 3)], optimize=False)


def exact_blas(u, Wd):
    """Exact O(T^4): loop over vertex 0, GEMM over the rest."""
    W12, W13, W14 = Wd[(0, 1)], Wd[(0, 2)], Wd[(0, 3)]
    W23, W24, W34 = Wd[(1, 2)], Wd[(1, 3)], Wd[(2, 3)]
    tot = 0.0
    for i in range(len(u[0])):
        w1, w2, w3 = u[1] * W12[i], u[2] * W13[i], u[3] * W14[i]
        tot += u[0][i] * np.sum(((W23.T * w1) @ W24) * W34 * np.outer(w2, w3))
    return tot


def missing_term(u, Wd, miss):
    """Sum over a K4 minus edge `miss`: the other two vertices a, b separate it. 2 GEMMs."""
    c, d = miss
    a, b = [v for v in range(4) if v not in miss]
    P1 = (W(Wd, a, c) * u[c]) @ W(Wd, b, c).T
    P2 = (W(Wd, a, d) * u[d]) @ W(Wd, b, d).T
    return np.sum(np.outer(u[a], u[b]) * Wd[(a, b)] * P1 * P2)


def telescope(c, order=EP, drop=None, swap=False, incl="none"):
    """sum_j (prod_{i<j} H)(prod_{i>j} K) (swap: K before, H after); incl='K'/'H' wrongly keeps the e_j factor."""
    tot = 0.0
    for j, ej in enumerate(order):
        if drop == j:
            continue
        kind = {e: ("H" if i < j else "K") if not swap else ("K" if i < j else "H") for i, e in enumerate(order)}
        kind[(0, 1)] = "B"
        kind.pop(ej)
        Wd = c.edges(kind)
        if incl != "none":
            Wd[ej] = c.K[ej] if incl == "K" else c.H[ej]
            tot += exact_blas(c.u, Wd)
        else:
            tot += missing_term(c.u, Wd, ej)
    return tot


def omitted(c):
    Wd = c.edges({**{e: "H" for e in EP}, (0, 1): "B"})
    return exact_blas(c.u, Wd), Wd


def exact_M(c):
    return exact_blas(c.u, c.edges({**{e: "K" for e in EP}, (0, 1): "B"}))


def cs_bounds(c, Wd_unused=None):
    """Weighted Cauchy-Schwarz bound (O(T^2)) and the inner-product (two GEMM) version, fallback constant."""
    J = {e: np.abs(h) for e, h in c.H.items()}
    pi = c.pi
    A = np.sqrt(pi[0] @ J[(0, 2)] ** 2)
    Bd = np.sqrt(pi[0] @ J[(0, 3)] ** 2)
    C = np.sqrt(pi[1] @ J[(1, 2)] ** 2)
    D = np.sqrt(pi[1] @ J[(1, 3)] ** 2)
    zp = np.prod(c.z) * np.abs(c.B).max()
    b1 = zp * np.sum(np.outer(pi[2], pi[3]) * J[(2, 3)] * np.outer(A * C, Bd * D))
    P = (J[(0, 2)].T * pi[0]) @ J[(0, 3)]
    Q = (J[(1, 2)].T * pi[1]) @ J[(1, 3)]
    b2 = zp * np.sum(np.outer(pi[2], pi[3]) * J[(2, 3)] * P * Q)
    return b1, b2


def fallback(c):
    v = max(np.abs(g).max() for g in c.G.values())
    v = max(v, max(np.abs(np.diag(c.S)[c.sl[k]]).max() for k in set(c.cols)))
    return np.abs(c.R).max() * np.exp(3 * v) * (np.exp(v) - 1) ** 5, v
