"""G3 final pair: g3.py's four-level fixed tasks, plus a width-independent per-level label noise in model B
(tau^2 = 1 + d on the two L1 tokens, 1 - d/4 elsewhere: sum p tau^2 = 1 unchanged, so rho^2, P_x, P_Gbar are
unchanged) to cancel the residual paired difference in the measured h(1).
Usage: python g3c.py stats d | drift d <sign|adam>"""
import sys
import numpy as np
import g3
import sim_tv

d = float(sys.argv[2])
lvl = np.repeat(np.arange(4), g3.NL)
TAUV = {"A": np.ones(g3.V), "B": np.sqrt(np.where(lvl == 0, 1 + d, 1 - d * 0.2 / 0.8))}
assert abs((g3.p * TAUV["B"] ** 2).sum() - 1) < 1e-12


def stats(k, n, seed, nb=150):
    X = g3.sim.features("gauss", g3.V, 512, n, seed)
    A = g3.targets(k, seed)
    p, P, M = g3.p, g3.P, g3.M
    rng = np.random.default_rng(777 + seed)
    Gbar = P * (-A * p) @ X
    Sx = X.T @ (p[:, None] * X)
    chi = np.einsum("ij,jk,ik->", Gbar, Sx, Gbar) / ((Gbar**2).sum() * np.trace(Sx)) - 1 / n
    nz = act = 0.0
    for _ in range(nb):
        c = rng.multinomial(P, p)
        U = np.nonzero(c)[0]
        cu = c[U].astype(float)
        G = (cu * (-A[:, U]) - np.sqrt(cu) * TAUV[k][U] * rng.standard_normal((M, len(U)))) @ X[U]
        nz += ((G - Gbar) ** 2).sum() / nb
        S = np.sign(G)
        act += np.einsum("ij,jk,ik->", S, Sx, S) / M / nb
    lam = np.linalg.eigvalsh(Sx / n)
    return (Gbar**2).sum() / nz, 1 / (((lam / lam.sum()) ** 2).sum() - 1 / n), 1 / chi, (n - 1) / (act / n - 1)


if sys.argv[1] == "stats":
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    for n in g3.WID:
        r = np.array([[stats(k, n, s) for k in "AB"] for s in range(seeds)])
        mu, se = r.mean(0), r.std(0, ddof=1) / np.sqrt(seeds)
        dd = r[:, 0] - r[:, 1]
        dm, ds = dd.mean(0), dd.std(0, ddof=1) / np.sqrt(seeds)
        for i, k in enumerate("AB"):
            print(f"n={n} {k}: rho2 {mu[i,0]:.4f}({se[i,0]:.4f})  P_x {mu[i,1]:.1f}({se[i,1]:.1f})  P_Gbar {mu[i,2]:.1f}({se[i,2]:.1f})  h(1) {mu[i,3]:.1f}({se[i,3]:.1f})")
        print(f"n={n} paired A-B: rho2 {dm[0]:+.4f}({ds[0]:.4f})  P_x {dm[1]:+.2f}({ds[1]:.2f})  P_Gbar {dm[2]:+.2f}({ds[2]:.2f})  h(1) {dm[3]:+.2f}({ds[3]:.2f})", flush=True)
else:
    opt = sys.argv[3]
    for k in "AB":
        sim_tv.run(g3.p, g3.targets(k, 0), lambda n, sd: sim_tv.features("gauss", g3.V, 512, n, sd), g3.WID, opt,
                   g3.T, g3.P, TAUV[k], list(range(8)), label=f"G3c model {k} (d={d})")
