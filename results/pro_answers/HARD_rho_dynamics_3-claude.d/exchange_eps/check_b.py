import numpy as np, torch
from net_eps import run
L, c, s1, s2, eta = 4, 0.5, 1.2, 1.3, (0.5, 0.7)
def qf(G, e): return torch.sign(G) if e == 0 else G / (G.abs() + e)
print("[B] outer LLN (Lemma OUT / OUT-SGN) at block 2, W2 step: rel. L2 gap between the network's own part")
print("    (1/n) sum_j Q(U_i, W_j) x1_j and F_hat(U_i) built from the COLUMNS OF AN INDEPENDENT NETWORK (same law).")
for chis, corr in (((1.0, 1.0), 0.3), ((1.0, -0.6), 0.3), ((1.0, 0.8, 0.6, 1.2), 0.3), ((1.0, -0.8, 0.6, -1.2), 0.3)):
    B = len(chis); chi = torch.tensor(chis)
    for e in (1.0, 0.0):
        line = f"  chi={chis} corr={corr} e={e}:"
        for n in (500, 2000, 4000):
            gaps = []
            for sd in (1, 2, 3):
                A = run(n, L, c, *eta, e, e, s1, s2, chis=chis, seed=sd, corr=corr, ret_vectors=2)
                Bn = run(n, L, c, *eta, e, e, s1, s2, chis=chis, seed=100 + sd, corr=corr, ret_vectors=2)
                G = (A["delta"] * chi) @ Bn["x"].T / B
                Fh = qf(G, e) @ Bn["x1"] / n
                gaps.append(float((A["own"] - Fh).pow(2).mean().sqrt() / A["own"].pow(2).mean().sqrt()))
            line += f" n={n}: {np.mean(gaps):.4f}"
        print(line)
print("[B'] rho1 and <r,sum U> (probe = example 0), 3 seeds, e = 1 and e = 0")
for chis, corr in (((1.0, 1.0), 0.3), ((1.0, -1.0), 0.3), ((1.0, -1.0), 0.9), ((1.0, -1.0), 0.99), ((1.0, 1.0, 1.0, 1.0), 0.3), ((1.0, -1.0, 1.0, -1.0), 0.3)):
    for e in (1.0, 0.0):
        line = f"  chi={chis} corr={corr} e={e}:"
        for n in (500, 2000):
            rs = [run(n, L, c, *eta, e, e, s1, s2, chis=chis, seed=sd, corr=corr) for sd in (1, 2, 3)]
            line += f" n={n}: rho1={np.mean([x['rho1'] for x in rs]):.4f}+-{np.std([x['rho1'] for x in rs]):.4f} rU={np.mean([x['rU'] for x in rs]):.4f}+-{np.std([x['rU'] for x in rs]):.4f};"
        print(line)
