"""Theorem A's pair kernel: for xi ~ N(0, S), u = a.xi, u' = b.xi with a'Sa = b'Sb = 1, rho = a'Sb,
E[sign(u) sign(u') xi xi'] = (2/pi) asin(rho) S + (2/pi)(1-rho^2)^-1/2 S [a b' + b a' - rho (a a' + b b')] S,
and Theorem A itself on a fixed readout: E||J sign(D X) X'||^2 = n E||Y||^2 + n(n-1)||EY||^2."""
import math
import numpy as np

r = np.random.default_rng(0)
P = 5
A = r.standard_normal((P, P))
S = A @ A.T / P
L = np.linalg.cholesky(S)
a, b = r.standard_normal(P), r.standard_normal(P)
a /= math.sqrt(a @ S @ a)
b /= math.sqrt(b @ S @ b)
rho = a @ S @ b
closed = (2 / math.pi) * (math.asin(rho) * S + (S @ (np.outer(a, b) + np.outer(b, a) - rho * (np.outer(a, a) + np.outer(b, b))) @ S)
                          / math.sqrt(1 - rho ** 2))
acc, acc2, N, B = np.zeros((P, P)), np.zeros((P, P)), 0, 400000
for _ in range(25):
    xi = r.standard_normal((B, P)) @ L.T
    w = np.sign(xi @ a) * np.sign(xi @ b)
    m = np.einsum("s,sp,sq->pq", w, xi, xi) / B
    acc += m
    acc2 += m * m
    N += 1
mean = acc / N
se = np.sqrt((acc2 / N - mean ** 2) / (N - 1))
print(f"rho = {rho:.4f}; max |MC - closed| = {np.abs(mean - closed).max():.2e}, max se = {se.max():.2e}, "
      f"max |z| = {(np.abs(mean - closed) / se).max():.2f}")

# Theorem A on one fixed readout J (V x m, positionwise) and fixed cotangent rows d_i = E'J_i
V, m, Pp, n = 6, 5, 7, 9
J = r.standard_normal((V, m))
E = r.standard_normal((V, Pp))
A = r.standard_normal((Pp, Pp))
S = A @ A.T / Pp
L = np.linalg.cholesky(S)
D = J.T @ E                                              # rows d_i
dh = D / np.sqrt(np.einsum("ip,pq,iq->i", D, S, D))[:, None]
rho = dh @ S @ dh.T
SD = dh @ S                                              # rows S dhat_i
EY = (2 / math.pi) ** 0.5 * np.einsum("vi,ip->vp", J, SD)
JJ = J.T @ J
EY2 = 0.0
for i in range(m):
    for k in range(m):
        if i == k:
            EY2 += JJ[i, i] * np.trace(S)
        else:
            rr = rho[i, k]
            xi_k = (2 / math.pi) * (math.asin(rr) * S + (np.outer(SD[i], SD[k]) + np.outer(SD[k], SD[i])
                                                          - rr * (np.outer(SD[i], SD[i]) + np.outer(SD[k], SD[k]))) / math.sqrt(1 - rr ** 2))
            EY2 += JJ[i, k] * np.trace(xi_k)
law = n * EY2 + n * (n - 1) * (EY ** 2).sum()
vals = []
for _ in range(40):
    X = np.einsum("pq,bqn->bpn", L, r.standard_normal((20000, Pp, n)))        # (batch, P, n)
    U = np.sign(np.einsum("ip,bpn->bin", D, X))
    dz = np.einsum("vi,bin,bpn->bvp", J, U, X)
    vals.append((dz ** 2).sum((1, 2)).mean())
vals = np.array(vals)
print(f"Theorem A (fixed J): MC {vals.mean():.3f} ± {vals.std(ddof=1) / math.sqrt(len(vals)):.3f}  closed {law:.3f}")
