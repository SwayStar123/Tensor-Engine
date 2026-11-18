"""Cross-sequence entries: heads of two sequences independent; h = f - P5 with f = p_t^T R p'_s (p, p' independent copies of the head law).
usage: tube_cross.py T NPAIRS"""
import sys
import time
import numpy as np
from headlaw import D, EPS, cov_C
from common import A_of, R_of
from tube_eta_lib import taylor_fn

T = int(sys.argv[1]); NP = int(sys.argv[2]); K = 5
C = cov_C(T); R, A = R_of(C, EPS), A_of(C, EPS)
mask = np.tril(np.ones((T, T), bool)); taylor = taylor_fn(T, mask)
rng = np.random.default_rng(321 + T)
s1 = np.zeros((T, T)); s2 = np.zeros((T, T)); done = 0; t0 = time.time()
batch = {8: 5000, 16: 2000, 32: 500}.get(T, 200)
while done < NP:
    B = min(batch, NP - done)
    ps = []
    for _ in range(2):
        X = (A @ rng.standard_normal((B, T, D))) @ (A @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
        ps.append((X, taylor(X)))
    (X1, c1), (X2, c2) = ps
    for sg in (1.0, -1.0):
        def sm(X):
            Z = np.where(mask, sg * X, -np.inf)
            P = np.exp(Z - Z.max(-1, keepdims=True)); return P / P.sum(-1, keepdims=True)
        P1, P2 = sm(X1), sm(X2)
        f = (P1 @ R) @ P2.swapaxes(-1, -2)
        Rc2 = np.einsum("kbtu,uv->kbtv", c2, R)
        poly = 0
        for i in range(K + 1):
            for j in range(K + 1 - i):
                poly = poly + sg ** (i + j) * (c1[i] @ Rc2[j].swapaxes(-1, -2))
        h = f - poly
        s1 += h.sum(0) / 2; s2 += (h * h).sum(0) / 2
    done += B
m = s1 / NP; eta = np.sqrt(np.maximum(s2 / NP - m * m, 0))
full2 = (eta ** 2).sum()
print(f"T={T} cross-sequence (independent heads), {NP} pairs, {time.time() - t0:.0f}s: eta_cross max {eta.max():.3e}, rms over all T^2 ordered entries {np.sqrt((eta ** 2).mean()):.3e}, sqrt(sum_all eta^2) {np.sqrt(full2):.3e}; max |mean| {np.abs(m).max():.2e}")
np.savez(f"tube_cross_T{T}.npz", eta=eta, mean=m)
