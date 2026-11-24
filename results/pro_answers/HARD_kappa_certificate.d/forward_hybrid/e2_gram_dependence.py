"""E2: how the mean kernel Gamma(Sigma) = E[Psi | Sigma] depends on the input Gram and on the output norm's eps, on one
4-position sequence, Sigma(rho) = I + rho (e0 e1^T + e1 e0^T), common random numbers across rho and eps. A check that
the dependence on rho is smooth uniformly in eps (report section 3), not a source of constants."""
import sys
import numpy as np
from mixer import heads, C

total, batch, T = int(sys.argv[1]), 4000, 4
seqs = [(0, T)]
rhos = (-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4)
epss = (1e-2, 1e-6, 1e-30)
out = {}
for eps in epss:
    for rho in rhos:
        sigma = np.eye(T)
        sigma[0, 1] = sigma[1, 0] = rho
        chol = np.linalg.cholesky(sigma)
        rng = np.random.default_rng(7)
        acc = np.zeros((T, T))
        for _ in range(total // batch):
            phi, _ = heads(batch, chol, seqs, rng, "gdn", eps)
            acc += np.einsum("hcs,hct->st", phi, phi) / C
        out[eps, rho] = acc / total
for i, j in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2)):
    print(f"Gamma[{i},{j}](rho):")
    for eps in epss:
        g = [out[eps, r][i, j] for r in rhos]
        d1 = (g[4] - g[2]) / 0.2
        d2 = (g[4] - 2 * g[3] + g[2]) / 0.01
        d3 = (g[5] - 2 * g[4] + 2 * g[2] - g[1]) / (2 * 0.1 ** 3)
        print(f"  eps={eps:g}: " + " ".join(f"{x:+.5f}" for x in g) + f"   d1 {d1:+.4f} d2 {d2:+.3f} d3 {d3:+.2f}")
