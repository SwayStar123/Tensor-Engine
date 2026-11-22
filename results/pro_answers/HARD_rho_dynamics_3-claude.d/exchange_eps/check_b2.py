import numpy as np, torch
from net_eps import run
L, c, s1, s2, eta = 4, 0.5, 1.2, 1.3, (0.5, 0.7)
def qf(G, e): return torch.sign(G) if e == 0 else G / (G.abs() + e)
chis, corr = (1.0, -0.8, 0.6, -1.2), 0.3
B = len(chis); chi = torch.tensor(chis)
for e in (1.0, 0.0):
    for n in (500, 1000, 2000, 4000):
        gaps, nor = [], []
        for sd in range(4, 10):
            A = run(n, L, c, *eta, e, e, s1, s2, chis=chis, seed=sd, corr=corr, ret_vectors=2)
            Bn = run(n, L, c, *eta, e, e, s1, s2, chis=chis, seed=100 + sd, corr=corr, ret_vectors=2)
            Fh = qf((A["delta"] * chi) @ Bn["x"].T / B, e) @ Bn["x1"] / n
            gaps.append(float((A["own"] - Fh).pow(2).mean().sqrt())); nor.append(float(A["own"].pow(2).mean().sqrt()))
        print(f"e={e} n={n}: abs gap {np.mean(gaps):.4f} (sd {np.std(gaps):.4f}; per seed {np.round(gaps,3)}), ||own||_n {np.mean(nor):.4f}")
