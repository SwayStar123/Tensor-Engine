"""Referee check 4b: exact verification of the chamber found by ref_chamber.py with no single linear primal map.
System (ray r in R^3): x1' = n^-r1 x1^2 x2^2 + n^-r3 x1^2 x2 ;  x2' = n^-(r1+r2+r3) x1 + n^-(r1+r2) x1 x2 ;  d = (r3, r2).
Claim: sigma*(r) = r1 + r2 + r3 on the chamber with vertices V (exact LPs at the vertices + concavity + weak duality),
and no Delta in Q^{2x3} has delta = Delta v primal-optimal at all four vertices (exact Farkas certificate)."""
import os, sys
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reflib import sigma_exact, dual_exact

N, R = 2, 3
terms = [(0, [2, 2]), (0, [2, 1]), (1, [1, 0]), (1, [1, 1])]
D = [[0, 0, 1], [0, 1, 0]]
E = [[1, 0, 0], [0, 0, 1], [1, 1, 1], [1, 1, 0]]
a = (Fr(1), Fr(1), Fr(1))
V = [(Fr(1, 3), Fr(1, 3), Fr(1, 3)), (Fr(1, 2), Fr(0), Fr(1, 2)), (Fr(0), Fr(0), Fr(1)), (Fr(0), Fr(2, 3), Fr(1, 3))]


def system(r):
    d = [sum(Fr(D[j][k]) * r[k] for k in range(R)) for j in range(N)]
    return d, [(i, A, sum(Fr(E[p][k]) * r[k] for k in range(R)), 1.0) for p, (i, A) in enumerate(terms)]


for v in V:
    d, tt = system(v)
    s, delta = sigma_exact(d, tt)
    sd, y = dual_exact(d, tt)
    print("vertex", [str(x) for x in v], " sigma =", s, " dual =", sd, " a.v =", sum(x * y_ for x, y_ in zip(a, v)))
# weak-duality form check: is a an exact dual value for some fixed y valid on the whole chamber? take the dual at the centroid
c = tuple(sum(v[k] for v in V) / len(V) for k in range(R))
d, tt = system(c)
sd, y = dual_exact(d, tt)
print("centroid", [str(x) for x in c], "sigma =", sigma_exact(d, tt)[0], " a.c =", sum(x * y_ for x, y_ in zip(a, c)), " dual y =", [str(x) for x in y])

# Delta feasibility system  G z <= h, z = vec(Delta) (row-major); exact Farkas: lam >= 0, lam^T G = 0, lam^T h < 0
G, h = [], []
for v in V:
    dv = [sum(Fr(D[j][k]) * v[k] for k in range(R)) for j in range(N)]
    av = sum(x * y_ for x, y_ in zip(a, v))
    for j in range(N):
        row = [Fr(0)] * (N * R)
        for k in range(R):
            row[j * R + k] = -v[k]
        G.append(row); h.append(Fr(0))
        G.append([-x for x in row]); h.append(dv[j])
    for p, (i, A) in enumerate(terms):
        Mp = [A[j] - (1 if j == i else 0) for j in range(N)]
        row = [Fr(0)] * (N * R)
        for j in range(N):
            for k in range(R):
                row[j * R + k] = -Mp[j] * v[k]
        G.append(row); h.append(sum(Fr(E[p][k]) * v[k] for k in range(R)) - av)
Gf = np.array([[float(x) for x in r] for r in G]); hf = np.array([float(x) for x in h])
res = linprog(hf, A_eq=Gf.T, b_eq=np.zeros(N * R), bounds=[(0, 1)] * len(h), method="highs")
lam = [Fr(float(x)).limit_denominator(1000) for x in res.x]
lamTG = [sum(lam[r] * G[r][c] for r in range(len(G))) for c in range(N * R)]
lamTh = sum(l * hh for l, hh in zip(lam, h))
print("Farkas certificate exact:  lam >= 0:", all(l >= 0 for l in lam), " lam^T G == 0:", all(x == 0 for x in lamTG), " lam^T h =", lamTh)
print("  nonzero multipliers:", {r: str(l) for r, l in enumerate(lam) if l != 0})
