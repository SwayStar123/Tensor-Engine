"""Cost of the answer's certificates at m = n = 1000 (one draw): Theorem 8's residual l_a0(G) needs one SVD, one
h x h symmetric eigenproblem and O(h^2) divided differences; Theorem 6 / 11 need op norms of d x d second moments
(d = 10^6) and Sigma^(-1/2). Also the Hoeffding sample count of (6.9) for a target margin."""
import time
import numpy as np
from ns import q, dq, phi

rng = np.random.default_rng(11)
m = n = 1000
g = rng.standard_normal((m, n))
t0 = time.perf_counter()
s = np.linalg.svd(g, compute_uv=False)
t1 = time.perf_counter()
t = s / np.linalg.norm(s)
D = dq(t)
u = t
X = (D - 1.0)[:, None] * (np.eye(m) - np.outer(u, u))
np.linalg.eigvalsh((X + X.T) / 2)
qt = q(t)
dd = np.subtract.outer(qt, qt) / (np.subtract.outer(t, t) + np.eye(m))
t2 = time.perf_counter()
phi(g[None])
t3 = time.perf_counter()
print(f"SVD {t1 - t0:.2f} s; h x h eigh + divided differences {t2 - t1:.2f} s; one executed NS step {t3 - t2:.2f} s")
Lq = 4.3 ** 5
for margin_rel in (0.1, 0.01):
    # (6.9) eps > 0: B = (L_q + a0) / eps; baseline ~ a0 / rms. In rms units with eps0 = eps / rms:
    for eps0 in (1e-7, 1e-3, 1.0):
        a0 = 1.0
        B = (Lq + a0) / eps0
        N = np.log(1 / 0.01) / 2 * (B / (margin_rel * a0)) ** 2
        print(f"Hoeffding draws for margin {margin_rel} (rms units), eps0={eps0:g}, zeta=0.01: N = {N:.2e}")
d = m * n
print(f"dense Sigma: {d * d * 8 / 1e12:.0f} TB; eigendecomposition ~{d ** 3:.0e} flops")
