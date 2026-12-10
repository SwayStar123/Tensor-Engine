"""Referee check 4 (seed 4523): does every linearity chamber C_k of sigma*(r) carry ONE linear primal map delta = Delta r
(the answer's function-wide certificate format)? Random ray systems with r in R^3_{>=0}, d = D r, e_p = E_p r.
Forms a_k = E^T y + D^T w^+ from exact duals at sampled rays; chambers cut out of the slice {r >= 0, sum r = 1};
for chambers with >= 4 vertices, LP-feasibility of Delta (N x 3) with the primal constraints at every vertex."""
import itertools, os, random, sys
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reflib import sigma_exact, dual_exact, _solve

rng = random.Random(4523)
R = 3


def system(N, terms, D, E, r):
    d = [sum(Fr(D[j][k]) * r[k] for k in range(R)) for j in range(N)]
    tt = [(i, A, sum(Fr(E[p][k]) * r[k] for k in range(R)), 1.0) for p, (i, A) in enumerate(terms)]
    return d, tt


def form(N, terms, D, E, y):
    Ms = [[Fr(A[j]) - (1 if j == i else 0) for j in range(N)] for (i, A) in terms]
    w = [sum(y[p] * Ms[p][j] for p in range(len(terms))) for j in range(N)]
    return tuple(sum(y[p] * Fr(E[p][k]) for p in range(len(terms))) + sum(max(w[j], 0) * Fr(D[j][k]) for j in range(N))
                 for k in range(R))


def polygon(ak, forms):
    """vertices of {r >= 0, sum r = 1, (a_u - a_k).r >= 0} (exact)."""
    cons = [tuple(Fr(int(i == k)) for i in range(R)) for k in range(R)]
    cons += [tuple(au[i] - ak[i] for i in range(R)) for au in forms if au != ak]
    verts = set()
    for c1, c2 in itertools.combinations(cons, 2):
        x = _solve([list(c1), list(c2), [Fr(1)] * R], [0, 0, 1])
        if x is None:
            continue
        if all(sum(ci * xi for ci, xi in zip(c, x)) >= 0 for c in cons):
            verts.add(tuple(x))
    return list(verts)


stats = dict(systems=0, chambers=0, nonsimplicial=0, linear_ok=0, linear_fail=0, min_ok=0, min_bad=0)
fails = []
for it in range(150):
    N = rng.choice([1, 2])
    terms = [(i, [rng.choice([0, 1, 2]) for _ in range(N)]) for i in range(N) for _ in range(rng.choice([1, 2, 3]))]
    D = [[rng.choice([0, 1, 1, 2]) for _ in range(R)] for _ in range(N)]
    if any(sum(row) == 0 for row in D):
        continue
    E = [[rng.choice([0, 0, 1]) for _ in range(R)] for _ in terms]
    forms = set()
    for _ in range(60):
        r = [Fr(rng.randint(1, 12)) for _ in range(R)]
        d, tt = system(N, terms, D, E, r)
        s, y = dual_exact(d, tt)
        forms.add(form(N, terms, D, E, y))
    ok = True
    for _ in range(30):
        r = [Fr(rng.randint(0, 12)) for _ in range(R)]
        if sum(r) == 0 or any(sum(Fr(D[j][k]) * r[k] for k in range(R)) == 0 for j in range(N)):
            continue
        d, tt = system(N, terms, D, E, r)
        s = sigma_exact(d, tt)[0]
        ok &= s == min(sum(a[k] * r[k] for k in range(R)) for a in forms)
    stats["min_ok" if ok else "min_bad"] += 1
    if not ok:
        continue
    stats["systems"] += 1
    for ak in forms:
        V = polygon(ak, forms)
        if len(V) < 3:
            continue
        stats["chambers"] += 1
        if len(V) < 4:
            continue
        stats["nonsimplicial"] += 1
        # unknown Delta (N x R), row-major; constraints at each vertex v
        Aub, bub = [], []
        for v in V:
            v = [float(x) for x in v]
            dv = [sum(D[j][k] * v[k] for k in range(R)) for j in range(N)]
            for j in range(N):
                row = [0.0] * (N * R)
                for k in range(R):
                    row[j * R + k] = -v[k]
                Aub.append(row); bub.append(0.0)            # -Delta v <= 0
                Aub.append([-x for x in row]); bub.append(dv[j])  # Delta v <= D v
            akv = sum(float(ak[k]) * v[k] for k in range(R))
            for p, (i, A) in enumerate(terms):
                Mp = [A[j] - (1 if j == i else 0) for j in range(N)]
                row = [0.0] * (N * R)
                for j in range(N):
                    for k in range(R):
                        row[j * R + k] = -Mp[j] * v[k]
                Aub.append(row); bub.append(sum(E[p][k] * v[k] for k in range(R)) - akv)  # a_k v - E_p v - M_p Delta v <= 0
        res = linprog(np.zeros(N * R), A_ub=np.array(Aub), b_ub=np.array(bub), bounds=[(None, None)] * (N * R), method="highs")
        if res.status == 0:
            stats["linear_ok"] += 1
        else:
            stats["linear_fail"] += 1
            fails.append((N, terms, D, E, [str(x) for x in ak], [[str(c) for c in v] for v in V]))
print(stats)
for f in fails[:3]:
    print("FAIL", f)
