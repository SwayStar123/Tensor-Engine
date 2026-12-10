"""Check Cor 1.2' (sums): for alpha>0 with M_p alpha >= 1 on all pairs, sigma* >= s = min d/alpha, and
sigma* = s iff exists y in simplex(pairs) supported on {e_p = 0, M_p alpha = 1} with w(y) >= 0, supp w within argmin d/alpha.
Random systems, seed 11; alpha from random-objective LPs over {alpha >= 0.05, M_p alpha >= 1}."""
import random
import numpy as np
from scipy.optimize import linprog
from onsetlib import *

rng = random.Random(11); nrng = np.random.default_rng(11)
cnt = dict(tested=0, lower_ok=0, equal=0, crit_agrees=0)
for it in range(400):
    N = rng.choice([2, 3])
    d = [rng.choice([1, 2, 3, 4]) for _ in range(N)]
    terms = []
    for i in range(N):
        for _ in range(rng.choice([1, 2])):
            terms.append((i, [rng.choice([0, 0, 1, 2, 3]) for _ in range(N)], rng.choice([0, 0, 0, 1, 2]), 1.0))
    S = System(d, terms)
    Mm = np.array([[float(x) for x in S.M(p)] for p in range(len(terms))])
    ev = np.array([float(t[2]) for t in terms])
    res = linprog(nrng.normal(size=N), A_ub=-Mm, b_ub=-np.ones(len(terms)), bounds=[(0.05, 20)] * N, method="highs")
    if res.status != 0:
        continue
    al = res.x
    s = min(np.array(d) / al)
    sig = sigma_float(S)[0]
    cnt["tested"] += 1
    cnt["lower_ok"] += sig >= s - 1e-7
    tight = [p for p in range(len(terms)) if ev[p] == 0 and abs(Mm[p] @ al - 1) < 1e-7]
    Istar = [j for j in range(N) if abs(d[j] / al[j] - s) < 1e-7]
    # LP feasibility: y >= 0 on tight pairs, sum y = 1, w = Mm^T y >= 0, w_j = 0 off Istar
    if tight:
        Aeq = [np.ones(len(tight))] + [Mm[tight, j] for j in range(N) if j not in Istar]
        beq = [1] + [0] * (N - len(Istar))
        Aub = [-Mm[tight, j] for j in range(N)]
        r2 = linprog(np.zeros(len(tight)), A_ub=Aub, b_ub=np.zeros(N), A_eq=np.array(Aeq), b_eq=beq, bounds=[(0, None)] * len(tight), method="highs")
        crit = r2.status == 0
    else:
        crit = False
    eq = abs(sig - s) < 1e-7
    cnt["equal"] += eq
    cnt["crit_agrees"] += (crit == eq)
print(cnt)
