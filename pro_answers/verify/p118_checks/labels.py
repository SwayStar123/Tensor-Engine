"""Th 10 (7.2)-(7.3), (7.4)-(7.5) vs label sampling, Sec 7.3 counterexample, Th 14, (10.1)-(10.2)."""
import numpy as np
from math import factorial
from common import check, summary, L

rng = np.random.default_rng(5)


def partitions(s):
    if not s:
        yield []
        return
    f, rest = s[0], s[1:]
    for p in partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[f] + p[i]] + p[i + 1:]
        yield [[f]] + p


def W_direct(ns, pi):
    from itertools import permutations
    return sum(np.prod([pi[c] ** n for c, n in zip(cs, ns)]) for cs in permutations(range(len(pi)), len(ns)))


def W_formula(ns, pi):
    p = lambda m: (pi ** m).sum()
    tot = 0
    for Q in partitions(list(range(len(ns)))):
        tot += np.prod([(-1) ** (len(C) - 1) * factorial(len(C) - 1) * p(sum(ns[j] for j in C)) for C in Q])
    return tot


Kc = 6
pi = 1 / np.arange(1, Kc + 1) ** 1.1
pi /= pi.sum()
worst = max(abs(W_direct(ns, pi) - W_formula(ns, pi)) for ns in [(1,), (2, 1), (1, 1, 1), (3, 2, 1), (1, 1, 2, 1), (2, 2, 1, 1, 1)])
check("(7.3) pattern probabilities W via Moebius", worst < 1e-15, f"max diff {worst:.1e}")
N = 5
tot = sum(W_formula([len(B) for B in P], pi) for P in partitions(list(range(N))))
check("(7.3) sum over patterns = 1", abs(tot - 1) < 1e-13, f"{tot:.15f}")
check("(7.3) uniform: W = (K)_b / K^N", abs(W_formula((2, 2, 1), np.ones(Kc) / Kc) - Kc * (Kc - 1) * (Kc - 2) / Kc ** 5) < 1e-15, "ok")
# Zipf power sums p_m = H_{K,sm}/H_{K,s}^m
s = 1.1
H = lambda e: (1 / np.arange(1, Kc + 1) ** e).sum()
check("Zipf p_m", abs((pi ** 3).sum() - H(3 * s) / H(s) ** 3) < 1e-15, "ok")

# (7.4)-(7.5) with an Adam tau(P) on a random tape, vs label sampling
NT, NH, Pn = 5, 2, 3
w, om, eta = rng.uniform(0.5, 1.5, NT), rng.uniform(0.5, 1.5, NH), rng.uniform(0.5, 1.5, Pn)
X = rng.normal(size=(Pn, NT + NH, 4))
S = np.einsum("pik,pjk->pij", X, X) / 4           # S^{pp}_{ij} over train (0..NT-1) and held rows
eps = 0.5


def tau(Dlab):
    Gam = [np.einsum("i,j,ij,ij->", w, w, Dlab, S[p][:NT, :NT]) for p in range(Pn)]
    Lp = [L(g, eps) for g in Gam]
    return np.array([[sum(eta[p] * S[p][NT + a, i] * Lp[p] for p in range(Pn)) for i in range(NT)] for a in range(NH)])


A_ex, B_ex = 0.0, 0.0
for P in partitions(list(range(N))):
    blk = np.zeros(N, int)
    for bi, B in enumerate(P):
        blk[B] = bi
    ns = [len(B) for B in P]
    D = (blk[:, None] == blk[None, :]) - 1 / Kc
    tP = tau(D)
    Wn = W_formula(ns, pi)
    for a in range(NH):
        for i in range(NT):
            ns2 = list(ns)
            ns2[blk[i]] += 1
            A_ex += om[a] * w[i] * tP[a, i] * (W_formula(ns2, pi) - Wn / Kc)
        B_ex += Wn / Kc * om[a] * np.einsum("i,j,ij,i,j->", w, w, D, tP[a], tP[a])
cache = {}
As, Bs = [], []
for _ in range(400000):
    c = rng.choice(Kc, size=NT, p=pi)
    y = rng.choice(Kc, size=NH, p=pi)
    key = tuple(np.unique(c, return_inverse=True)[1])
    if key not in cache:
        cache[key] = tau((c[:, None] == c[None, :]) - 1 / Kc)
    tP = cache[key]
    D = (c[:, None] == c[None, :]) - 1 / Kc
    As.append(sum(om[a] * w[i] * tP[a, i] * ((y[a] == c[i]) - 1 / Kc) for a in range(NH) for i in range(NT)))
    Bs.append(sum(om[a] / Kc * np.einsum("i,j,ij,i,j->", w, w, D, tP[a], tP[a]) for a in range(NH)))
As, Bs = np.array(As), np.array(Bs)
zA = (As.mean() - A_ex) / (As.std() / np.sqrt(As.size))
zB = (Bs.mean() - B_ex) / (Bs.std() / np.sqrt(Bs.size))
check("(7.4) Adam gain by equality patterns vs label sampling", abs(zA) < 4, f"exact {A_ex:.6f} sampled {As.mean():.6f} z={zA:.2f}")
check("(7.5) curvature by equality patterns vs label sampling", abs(zB) < 4, f"exact {B_ex:.6f} sampled {Bs.mean():.6f} z={zB:.2f}")
# multiplicity-only control: replace tau(P) by the average tau over patterns with the same block-size multiset -> differs
# Sec 7.3 counterexample
Sx = np.array([[1, .5, 0], [.5, 1, 0], [0, 0, 1]])
for blocks, want in [([0, 0, 1], 4), ([0, 1, 0], 3)]:
    bl = np.array(blocks)
    D = (bl[:, None] == bl[None, :]) - 1 / Kc
    check(f"Sec7.3 variance for pattern {blocks}", abs((D * Sx).sum() - (want - 4 / Kc)) < 1e-14, f"{(D*Sx).sum():.4f} = {want} - 4/K")

# Th 14: uniform labels -> exact gain 0 (using (7.4))
piu = np.ones(Kc) / Kc
A_u = 0.0
for P in partitions(list(range(N))):
    blk = np.zeros(N, int)
    for bi, B in enumerate(P):
        blk[B] = bi
    ns = [len(B) for B in P]
    tP = tau((blk[:, None] == blk[None, :]) - 1 / Kc)
    for a in range(NH):
        for i in range(NT):
            ns2 = list(ns); ns2[blk[i]] += 1
            A_u += om[a] * w[i] * tP[a, i] * (W_formula(ns2, piu) - W_formula(ns, piu) / Kc)
check("Th14 uniform labels give A=0 under Adam", abs(A_u) < 1e-14, f"A={A_u:.1e}")

# (10.1)-(10.2)
for _ in range(200):
    n_, K_ = rng.integers(2, 30), rng.integers(2, 10)
    c = rng.integers(0, K_, n_)
    ww = rng.uniform(0, 2, n_)
    D = (c[:, None] == c[None, :]) - 1 / K_
    ev = np.linalg.eigvalsh(D)
    evw = np.linalg.eigvalsh(np.diag(ww) @ D @ np.diag(ww))
    ok = ev.min() > -1e-12 and ev.max() <= np.bincount(c).max() + 1e-12 and evw.max() <= max(np.bincount(c, ww ** 2)) + 1e-12
    ok &= abs(np.trace(D) - n_ * (1 - 1 / K_)) < 1e-12
    if not ok:
        break
check("(10.1)-(10.2) label Gram bounds (200 random cases)", ok, "PSD, trace, ||D||<=m_max, weighted bound")
summary()
