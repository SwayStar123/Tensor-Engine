"""(44): for full-column polar F^T F = I, so J = M^1/2 X^T X M^1/2 does not involve G; K E tr J^2 / (E tr J)^2 vs MC."""
import math
import numpy as np

rng = np.random.default_rng(1245)
FAILS = 0
for n, K in [(8, 12), (16, 32)]:
    C = np.diag(np.exp(rng.uniform(-1, 1, n)))
    S = np.cov(rng.standard_normal((K, 3 * K)))
    M = np.cov(rng.standard_normal((K, 2 * K)))
    Sh = np.linalg.cholesky(S)
    Mh = np.linalg.cholesky(M)
    N = 200000
    X = np.sqrt(np.diag(C))[None, :, None] * rng.standard_normal((N, n, K)) @ Sh.T[None]
    Y = X @ Mh
    J = np.einsum("bki,bkj->bij", Y, Y)
    t1 = np.einsum("bii->b", J)
    t2 = np.einsum("bij,bji->b", J, J)
    mc = K * t2.mean() / t1.mean() ** 2
    T = Sh.T @ M @ Sh
    rc = np.trace(C @ C) / np.trace(C) ** 2
    pred = K * (rc + (1 + rc) * np.trace(T @ T) / np.trace(T) ** 2)
    ok = abs(mc / pred - 1) < 0.01
    FAILS += 0 if ok else 1
    print(("PASS" if ok else "FAIL") + f" (44) n={n} K={K}: MC {mc:.4f} vs {pred:.4f}")
print(f"FAILS: {FAILS}")
