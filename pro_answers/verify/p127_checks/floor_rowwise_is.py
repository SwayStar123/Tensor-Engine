"""Re-check the heavy-tailed cases where plain 1e7 MC disagreed with exact (2.6)/(2.7): importance sampling h ~ N(0, k Sigma)."""
import math
import numpy as np
from common import check, summary
from floor_lib import toy_R, row_sigma, moments_mp, pair_monos, central_from_raw, S_poly_moment, gauss_sampler

N, CH, KAPPA = 10_000_000, 1_000_000, 2.5
for T, rho2 in ((3, 32.0), (4, 32.0), (5, 16.0), (5, 32.0), (8, 32.0)):
    R = toy_R(T)
    Sig, a = row_sigma(R, T, rho2)
    p1 = {(0, T - 1): a[0] * a[T - 1]}
    p2 = {(u, v): R[u, v] * a[u] * a[v] for u in range(T) for v in range(T)}
    import mpmath as mp
    mp.mp.dps = 50
    m = mp.fsum(mp.mpf(float(a[i])) * mp.exp(mp.mpf(float(Sig[i, i])) / 2) for i in range(T))
    mf = float(m)
    M = {"X1": moments_mp(Sig, a, pair_monos(p1), 6, 50), "X2": moments_mp(Sig, a, pair_monos(p2), 6, 50)}
    L = gauss_sampler(Sig)
    k = L.shape[1]
    rng = np.random.default_rng(T * 7 + int(rho2))
    acc = {}
    for _ in range(N // CH):
        xi = rng.standard_normal((CH, k)) * math.sqrt(KAPPA)
        w = KAPPA ** (k / 2) * np.exp(-0.5 * (xi ** 2).sum(1) * (1 - 1 / KAPPA))
        u = np.exp(xi @ L.T) * a
        Z = u.sum(1)
        d = 1 - Z / mf
        X = {"X1": u[:, 0] * u[:, T - 1], "X2": np.einsum('ci,ij,cj->c', u, R, u)}
        for o, Xo in X.items():
            for n in (4, 6):
                for key, v in ((f"{o}d{n}", w * Xo * d ** n), (f"{o}S{n}", w * Xo * sum((j + 1) * d ** j for j in range(n)) / mf ** 2)):
                    s1, s2 = acc.get(key, (0.0, 0.0))
                    acc[key] = (s1 + v.sum(), s2 + (v ** 2).sum())
    for o in ("X1", "X2"):
        for n in (4, 6):
            for kind in ("d", "S"):
                s1, s2 = acc[f"{o}{kind}{n}"]
                mu = s1 / N
                se = math.sqrt((s2 / N - mu ** 2) / N)
                ex = float(central_from_raw(M[o], m, n)[0]) if kind == "d" else float(S_poly_moment(M[o], m, 2, n))
                z = abs(mu - ex) / se
                check(f"IS(kappa={KAPPA}) T={T} rho2={rho2:.0f} {o} {'E[X d^n]' if kind == 'd' else 'E[X S_2n]'} n={n}", z < 4.5,
                      f"exact {ex:.8e} IS {mu:.8e} se {se:.1e} |z| {z:.2f}")
summary()
