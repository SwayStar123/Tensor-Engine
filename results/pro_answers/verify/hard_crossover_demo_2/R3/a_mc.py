"""Part A check (ii): brute Monte Carlo of the Gaussian-row estimand at the demo shape P = 262,144.
 iid : P (input, next token) pairs at independent uniform positions of the shard = the declared law (unigram p,
       conditional q(.|v)), no context beyond the current token, no burstiness
 win : 256 contiguous real windows of 1024 (context and burstiness included)
Cotangent d_p = J.(u - e_{y_p}), J ~ N(0, I_V) (exact Gaussian over a hidden row's back-projection, Gamma = T - 11'/V).
Also the ratio-of-expectations value and the white / shuffled-target controls. usage: python a_mc.py MODE nb rows seed"""
import sys, math
import numpy as np
D = '<scratch>/work/DATA/'
T = np.load(D + 'tokens.npy', mmap_mode='r')
V, S, B = 50304, 1024, 256
mode, nb, rows, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rng = np.random.default_rng(seed)
P = B * S
res = {k: [] for k in ("proj", "shuf", "white")}
num = den = 0.0
for b in range(nb):
    if mode == 'iid':
        i = np.sort(rng.integers(0, len(T) - 1, P))
        x, y = np.asarray(T[i], dtype=np.int64), np.asarray(T[i + 1], dtype=np.int64)
    else:
        idx = rng.choice((len(T) - 1) // S, B, replace=False)
        w = np.stack([np.asarray(T[j * S:j * S + S + 1], dtype=np.int64) for j in idx])
        x, y = w[:, :-1].ravel(), w[:, 1:].ravel()
    c = np.bincount(x, minlength=V).astype(float)
    ys = rng.permutation(y)
    r = {k: [] for k in res}
    for _ in range(rows):
        J = rng.standard_normal(V)
        Dv = np.bincount(x, J.mean() - J[y], minlength=V)
        r["proj"].append((c * Dv * Dv).sum() / (Dv * Dv).sum())
        num += (c * Dv * Dv).sum(); den += (Dv * Dv).sum()
        Dv = np.bincount(x, J.mean() - J[ys], minlength=V)
        r["shuf"].append((c * Dv * Dv).sum() / (Dv * Dv).sum())
        Dv = np.bincount(x, rng.standard_normal(P), minlength=V)
        r["white"].append((c * Dv * Dv).sum() / (Dv * Dv).sum())
    for k in res:
        res[k].append(np.mean(r[k]) / P)
for k, v in res.items():
    m, se = np.mean(v), np.std(v, ddof=1) / math.sqrt(nb)
    print(f"{mode} {k:6s}: 1/P_eff {m:.6f} +- {se:.6f}   P_eff {1/m:7.2f} [{1/(m+se):.2f}, {1/(m-se):.2f}]  (nb={nb}, rows={rows})")
print(f"{mode} proj roe: P_eff {P*den/num:.2f}")
