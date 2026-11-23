"""G3: a FIXED-task pair with equal step-1 statistics (rho^2, P_x, P_Gbar, fresh sign action h(1)) at every width.
Same token law (4 frequency levels), same features, same tau, same total target energy. Only the split of target
energy over the levels differs: w^B - w^A is the null vector of the moments (1, p, p^2) over the levels, so
M11 = sum p t, M21 = sum p^2 t, M31 = sum p^3 t agree; M20 and tau are shared. Nothing depends on n.
Usage: python g3.py stats | drift <A|B> <sign|adam>"""
import sys
import numpy as np
sys.path.insert(0, "../REF_R1")
import sim

NL = np.array([2, 8, 64, 4096])
PL = np.array([0.1, 0.0235, 0.008, 0.1 / 4096])
assert abs((NL * PL).sum() - 1) < 1e-12
Vm = np.vander(PL, 3, increasing=True).T
nu = np.linalg.svd(Vm)[2][-1]
nu = nu / nu[2]                                   # +L3 normalised to 1: pattern (+,-,+,-)
base = np.array([0.1, 0.3, 0.3, 0.3])               # energy shares before the null shift
WA = base - 0.29 * nu
WB = base + 0.97 * min(base[1] / -nu[1], base[3] / -nu[3]) * nu
assert (WA > 0).all() and (WB > 0).all()
TL = {"A": WA / (NL * PL), "B": WB / (NL * PL)}  # per-token target energy on each level
p = np.repeat(PL, NL)
V = len(p)
import os
P, T, TAU, M = int(os.environ.get("G3P", 64)), 128, float(os.environ.get("G3TAU", 1.0)), 32
WID = [128, 256, 512]


def targets(k, seed):
    return np.random.default_rng(20_000 + seed).standard_normal((M, V)) * np.sqrt(np.repeat(TL[k], NL))


def closed(k):
    t = np.repeat(TL[k], NL)
    M11, M21, M31, M20 = (p * t).sum(), (p**2 * t).sum(), (p**3 * t).sum(), (p**2).sum()
    rho2 = P * M21 / (M11 - M21 + TAU**2)
    hinv = (2 / np.pi) * (M21 + (P - 1) * M31 + TAU**2 * M20) / (M11 + (P - 1) * M21 + TAU**2)
    return rho2, 1 / M20, M21 / M31, 1 / hinv


def stats(k, n, seed, nb=200):
    X = sim.features("gauss", V, 512, n, seed)
    A = targets(k, seed)
    rng = np.random.default_rng(777 + seed)
    Gbar = P * (-A * p) @ X
    Sx = X.T @ (p[:, None] * X)
    chi = np.einsum("ij,jk,ik->", Gbar, Sx, Gbar) / ((Gbar**2).sum() * np.trace(Sx)) - 1 / n
    nz = act = 0.0
    for _ in range(nb):
        c = rng.multinomial(P, p)
        U = np.nonzero(c)[0]
        cu = c[U].astype(float)
        G = (cu * (-A[:, U]) - np.sqrt(cu) * TAU * rng.standard_normal((M, len(U)))) @ X[U]
        nz += ((G - Gbar) ** 2).sum() / nb
        S = np.sign(G)
        act += np.einsum("ij,jk,ik->", S, Sx, S) / M / nb
    lam = np.linalg.eigvalsh(Sx / n)
    return (Gbar**2).sum() / nz, 1 / (((lam / lam.sum()) ** 2).sum() - 1 / n), 1 / chi, (n - 1) / (act / n - 1)


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        print("levels N", NL, "p", PL, "\n energy share A", np.round(WA, 4), " B", np.round(WB, 4))
        for k in "AB":
            print(f"closed form {k}: rho2 %.4f  P_x %.1f  P_Gbar %.1f  h(1) %.1f" % closed(k))
        for n in WID:
            for k in "AB":
                r = np.array([stats(k, n, s) for s in range(6)])
                mu, se = r.mean(0), r.std(0, ddof=1) / np.sqrt(len(r))
                print(f"n={n} {k}: rho2 {mu[0]:.4f}({se[0]:.4f})  P_x {mu[1]:.1f}({se[1]:.1f})  P_Gbar {mu[2]:.1f}({se[2]:.1f})"
                      f"  h(1) {mu[3]:.1f}({se[3]:.1f})", flush=True)
    else:
        k, opt = sys.argv[2], sys.argv[3]
        wid = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else WID
        sim.run(p, targets(k, 0), lambda n, sd: sim.features("gauss", V, 512, n, sd), wid, opt, T, P, TAU,
                list(range(6)), label=f"G3 pair model {k}")
