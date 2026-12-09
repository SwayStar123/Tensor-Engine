"""CE1 off the data subvariety: value inputs x_q = U0 xi0 + U1 (zeta_q - zetabar), so the limit Gram C has C1 = c1
for every constant. Self-attention (H_unif: scores <W_Q x_p, W_K x_q>/n), downstream f_p = <R, tanh(h_p)>/n,
squared loss, SGD on W_Q, W_K, W_V, R. Statistic at step k: the score-gradient sum <g_p, V_q - h_p> (p = q = 0)
read at theta_{k-1}. tau = (U1 -> -U1). Prints sqrt(n)*rho_k and sqrt(n)*(rho_k + rho_k o tau).
"""
import sys
import numpy as np

P, d0, d1, eta, K = 3, 2, 3, 0.7, 4
xi0 = np.array([1.0, 0.6])
zeta = np.array([[1.0, -0.4, 0.3], [-0.7, 0.9, 0.2], [0.1, 0.5, -1.1]])
y = np.array([0.5, -0.3, 0.8])


def train(n, seed, flip, wq_zero):
    r = np.random.default_rng(seed)
    U0 = r.normal(0, 1.1 / np.sqrt(d0), (n, d0))
    U1 = r.normal(0, 0.9 / np.sqrt(d1), (n, d1)) * (-1 if flip else 1)
    WQ, WK, WV = (r.normal(0, 1 / np.sqrt(n), (n, n)) for _ in range(3))
    if wq_zero:
        WQ[:] = 0
    R = r.normal(size=n)
    X = U0 @ xi0 + (U1 @ (zeta - zeta.mean(0)).T).T          # P x n
    out = []
    for k in range(1, K + 1):
        Q, Kk, V = X @ WQ.T, X @ WK.T, X @ WV.T
        S = Q @ Kk.T / n
        A = np.exp(S - S.max(1, keepdims=True))
        A /= A.sum(1, keepdims=True)
        H = A @ V
        f = np.tanh(H) @ R / n
        chi = f - y
        G = chi[:, None] * R[None, :] * (1 - np.tanh(H)**2)     # n * dL/dh_p
        a, b = G[0], V[0] - H[0]
        out.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        D = A * ((G @ V.T) - np.sum(G * H, 1, keepdims=True)) / n   # dL/dS_pq (rows p)
        gV = (A.T @ G).T @ X / n                                    # sum_pq A_pq g_p x_q^T / n
        gQ = (D @ Kk).T @ X / n
        gK = (D.T @ Q).T @ X / n
        gR = (np.tanh(H) * chi[:, None]).sum(0)
        WV -= eta * gV
        WQ -= eta * gQ
        WK -= eta * gK
        R -= eta * gR
    return np.array(out)


wq_zero = len(sys.argv) > 1
for n in (400, 1000, 2500):
    rs, ss = [], []
    for seed in range(8):
        a, b = train(n, seed, False, wq_zero), train(n, seed, True, wq_zero)
        rs.append(np.sqrt(n) * a)
        ss.append(np.sqrt(n) * (a + b))
    rs, ss = np.array(rs), np.array(ss)
    print(f'n={n:5d} WQ0={wq_zero}: rms sqrt(n)rho_k = {np.round(np.sqrt((rs**2).mean(0)), 3)}   '
          f'rms sqrt(n)(rho+rho.tau)_k = {np.round(np.sqrt((ss**2).mean(0)), 4)}')
