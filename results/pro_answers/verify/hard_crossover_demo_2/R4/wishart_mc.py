"""MC of E[U U^T A U U^T] = s^4 (n^2 A + n A^T + n tr(A) I), U in R^{V x n} iid N(0, s^2): a^T(.)a for a fixed a,
with A = H(pi) = diag(pi) - pi pi^T (Zipf pi) and A = I."""
import numpy as np, math
r = np.random.default_rng(0)
V, n, s, N = 40, 12, 0.3, 40000
pi = 1 / np.arange(1, V + 1); pi /= pi.sum()
H = np.diag(pi) - np.outer(pi, pi)
a = r.standard_normal(V)
for name, A in (("H", H), ("I", np.eye(V))):
    acc = []
    for _ in range(N):
        U = s * r.standard_normal((V, n))
        w = U @ (U.T @ a)
        acc.append(w @ A @ w)
    closed = s**4 * (n * n * a @ A @ a + n * a @ A.T @ a + n * np.trace(A) * a @ a)
    print(f"{name}: MC {np.mean(acc):.5f} ± {np.std(acc, ddof=1)/math.sqrt(N):.5f}  closed {closed:.5f}")
