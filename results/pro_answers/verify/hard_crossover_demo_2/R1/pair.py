"""Counterexample pairs: identical step-1 statistics (rho^2, P_x, P_Gbar, h(1), n, T), different optimum drift.
Pair I  (nothing tuned per width): A uniform V=128, |a_v|^2 = 1, tau^2 = 1;  B two-level law (40 tokens at 1/80,
         160 at 1/320), |a_v|^2 = (0.625, 2.5), tau^2 = 0.4375. Population statistics equal in closed form.
Pair II (mode-space targets, uniform V=64): A flat mode energies; B energy on three modes with the same
         0th, 1st, 2nd spectral moments, the slow atom at x1/mean = 0.7, 0.6, 0.5 for n = 128, 256, 512.
Usage: python pair.py stats|drift I|II opt"""
import sys
import numpy as np
import core
import toys

pB = np.r_[np.full(40, 1 / 80), np.full(160, 1 / 320)]
sB = np.sqrt(np.r_[np.full(40, 0.625), np.full(160, 2.5)])
X1 = {64: 0.0, 128: 0.70, 256: 0.60, 512: 0.50}


def f_flat(lam, n):
    return np.full(len(lam), np.sqrt(1.0 / len(lam)))


def f_three(lam, n):
    K = len(lam)
    m0, m1, m2 = 1.0, lam.mean(), (lam**2).mean()
    x1 = X1[n] * m1
    k1 = int(np.argmin(np.abs(lam - x1)))
    x2 = m1 + (m2 - m1**2) / (m1 - lam[k1])
    k2 = int(np.searchsorted(-lam, -x2))          # lam descending: lam[k2-1] >= x2 > lam[k2]
    idx = [k1, k2 - 1, k2]
    Vm = np.vander(lam[idx], 3, increasing=True).T
    w = np.linalg.solve(Vm, [m0, m1, m2])
    assert (w > 0).all(), (n, w)
    e = np.zeros(K)
    e[idx] = w
    return np.sqrt(e)


PAIRS = {
    "I": {"A": (dict(V=128, p=np.full(128, 1 / 128)), 1.0), "B": (dict(V=200, p=pB, tscale=sB), np.sqrt(0.4375))},
    "II": {"A": (dict(V=64, p=np.full(64, 1 / 64), target="spectral", f=f_flat), 1.0),
           "B": (dict(V=64, p=np.full(64, 1 / 64), target="spectral", f=f_three), 1.0)},
}
WID = {"I": [128, 256, 512], "II": [128, 256, 512]}
P, T = 64, 128


def stats(cfg, tau, n, seed, nb=300):
    c = dict(cfg, m=32, nmax=512)
    p = c["p"]
    X, A = core.instance(c, n, seed)
    m, V = A.shape
    rng = np.random.default_rng(777 + seed)
    Gbar = P * (-A * p) @ X
    Sx = X.T @ (p[:, None] * X)
    chi = np.einsum("ij,jk,ik->", Gbar, Sx, Gbar) / ((Gbar**2).sum() * np.trace(Sx)) - 1 / n
    nz, act = 0.0, 0.0
    for _ in range(nb):
        cnt = rng.multinomial(P, p).astype(float)
        G = (cnt * (-A) - np.sqrt(cnt) * tau * rng.standard_normal((m, V))) @ X
        nz += ((G - Gbar) ** 2).sum() / nb
        act += (((np.sign(G) @ X.T) ** 2) * p).sum() / m / nb
    rho2 = (Gbar**2).sum() / nz
    h = (n - 1) / (act / n - 1)
    lam = np.linalg.eigvalsh(Sx / n)
    return rho2, 1 / (((lam / lam.sum()) ** 2).sum() - 1 / n), 1 / chi, h


if __name__ == "__main__":
    mode, pr = sys.argv[1], sys.argv[2]
    if mode == "stats":
        for n in WID[pr]:
            for k, (cfg, tau) in PAIRS[pr].items():
                r = np.array([stats(cfg, tau, n, s) for s in range(4)])
                mu, se = r.mean(0), r.std(0, ddof=1) / 2
                print(f"pair {pr} model {k} n={n}: rho2 {mu[0]:.4f}±{se[0]:.4f}  P_x {mu[1]:.1f}±{se[1]:.1f}  P_Gbar {mu[2]:.1f}±{se[2]:.1f}"
                      f"  h(1) fresh sign action {mu[3]:.1f}±{se[3]:.1f}", flush=True)
    else:
        opt = sys.argv[3]
        toys.WIDTHS = WID[pr]
        for k, (cfg, tau) in PAIRS[pr].items():
            toys.TOYS[f"pair{pr}_{k}_{opt}"] = (cfg, opt, T, P, tau)
            toys.run(f"pair{pr}_{k}_{opt}")
