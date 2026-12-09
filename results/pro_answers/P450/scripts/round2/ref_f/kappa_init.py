"""Referee: law of the init NTK kappa_n(theta0) for the deep linear net (L=2, all etas = 0.625, |xi|=1): mean, sd,
sqrt(n)*sd and P(kappa_n < 2), to check (K) (kappa_n = kappa* + O_P(n^-1/2)) and the small-n non-escapes."""
import numpy as np
rng = np.random.default_rng(3)
L, eta = 2, 0.625
for n, reps in [(256, 400), (1024, 200), (4096, 60)]:
    ks = []
    for _ in range(reps):
        h = [rng.standard_normal(n)]
        Ws = [rng.standard_normal((n, n)) / np.sqrt(n) for _ in range(L)]
        for W in Ws:
            h.append(W @ h[-1])
        g = [None] * (L + 1)
        g[L] = rng.standard_normal(n)
        for l in range(L, 0, -1):
            g[l - 1] = Ws[l - 1].T @ g[l]
        ks.append(eta * (np.mean(g[0]**2) + sum(np.mean(g[l]**2) * np.mean(h[l-1]**2) for l in range(1, L+1)) + np.mean(h[L]**2)))
    ks = np.array(ks)
    print(f"n={n}: mean {ks.mean():.4f} sd {ks.std():.4f} sqrt(n)*sd {np.sqrt(n)*ks.std():.2f} P(kappa<2) {np.mean(ks<2):.3f}")
