"""The `unit_scores` puzzle in the Lean network: UNIT-scaled scores (multiplier 1/sqrt n instead of 1/n), theory first.

Network of `experiments/attn_step2.py` (S = 2 orthonormal tokens, one causal head, W_Q, W_K, W_V, W_O iid N(0, 1),
readout f_p = <v, W_O A_p / sqrt n> / n, loss sum (f_p - y_p)^2 / 2, SGD) with the score multiplier 1/sqrt n, so the scores
are N(0, 1)-sized at init and the attention weights P = softmax(s_0) are NOT uniform; s_0 does not move at first order in the
first step (dP_0 -> 0 as before), so P_1 = P_0 = P in the limit. The derivation of `attn_step2.py` used uniformity of P only
through the matrix P itself, so for a general causal P (row p supported on keys q <= p):

    M = P P^T,  c_0 = -y,  m = M c_0,  f_1 = -3 eta m,  c_1 = f_1 - y,  g = P^T c_0,
    dP_1(p, q) = -3 eta c_1p g_q,   dS_1(p, .) = P_p (dP_1(p, .) - <dP_1(p, .), P_p>),   score_2(p, q) = -2 eta dS_1(p, q)

(with learning rate eta on W_Q, W_K in the unit gauge: the abc-compensation m_u^2 lr_u = m^2 lr_mu, m_u = n^-1/2, m = n^-1,
lr_mu = eta n, i.e. lr_u = eta; W_V, W_O, v keep eta n). The change of the scores at step 2 is then the SAME Theta(1) quantity
as in the muP gauge, only with the random P: no r^(1/2). With the muP lr (eta n) on W_Q, W_K instead, the update of the scores
is larger by a factor n (the gradient has the extra factor m_u / m = sqrt n and the effect on the scores another m_u / m).

Test: per seed, predict score_2 from the MEASURED P (finite width) and compare with the measured score_2.

    python -m experiments.attn_unit_scores
"""
from __future__ import annotations

import math

import numpy as np
import torch

D = torch.float64


def predict(P: np.ndarray, eta: float, y: np.ndarray) -> dict:
    S = len(y)
    c0 = -y
    M = P @ P.T
    f1 = -3 * eta * (M @ c0)
    c1 = f1 - y
    g = P.T @ c0
    dP1 = -3 * eta * np.outer(c1, g)
    dS1 = np.zeros((S, S))
    for p in range(S):
        w = P[p]
        dS1[p] = w * (dP1[p] - (dP1[p] * w).sum())
    return dict(f1=f1, dP1=dP1, score2=-2 * eta * dS1)


def run(n: int, eta: float, y: np.ndarray, seed: int, lr_qk_factor: float, steps: int = 2):
    """Torch autograd SGD of the unit-gauge Lean network; lr eta * lr_qk_factor on W_Q, W_K, eta n on the rest."""
    gen = torch.Generator().manual_seed(seed)
    S = len(y)
    U = torch.randn(n, S, generator=gen, dtype=D)
    H = U.T.contiguous()
    W = [torch.randn(n, n, generator=gen, dtype=D).requires_grad_() for _ in range(4)]
    v = torch.randn(n, generator=gen, dtype=D).requires_grad_()
    yt = torch.tensor(y, dtype=D)
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool))
    out = []
    for t in range(steps + 1):
        q = H @ W[0].T / math.sqrt(n)
        k = H @ W[1].T / math.sqrt(n)
        vv = H @ W[2].T / math.sqrt(n)
        sc = q @ k.T / math.sqrt(n)                                   # unit scores
        P = torch.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
        A = P @ vv
        Yy = A @ W[3].T / math.sqrt(n)
        f = Yy @ v / n
        loss = (0.5 * (f - yt) ** 2).sum()
        grads = torch.autograd.grad(loss, W + [v])
        out.append((sc.detach().numpy().copy(), P.detach().numpy().copy(), f.detach().numpy().copy()))
        with torch.no_grad():
            for i, (prm, gr) in enumerate(zip(W + [v], grads)):
                prm -= (eta * lr_qk_factor if i < 2 else eta * n) * gr
    return out


def main():
    y = np.array([0.7, -0.4])
    for eta in (0.5,):
        print(f"eta = {eta}, targets y = {y.tolist()}")
        for n in (256, 1024, 4096):
            errs, rows = [], []
            for seed in range(3):
                out = run(n, eta, y, seed, 1.0)
                s0, P0, f0 = out[0]
                s1, P1, f1 = out[1]
                s2, P2, f2 = out[2]
                pred = predict(P0, eta, y)
                d2 = (s2 - s0)                                          # change since init at step 2
                rows.append((d2[1, 0], pred["score2"][1, 0], float(np.abs(s1 - s0).max()), P0[1, 0]))
                errs.append(abs(d2[1, 0] - pred["score2"][1, 0]))
            r = np.array(rows)
            print(f"  n={n:5d} seeds: measured change(1,0) {np.round(r[:, 0], 4).tolist()}  predicted {np.round(r[:, 1], 4).tolist()}"
                  f"  max |score_1 - score_0| {np.round(r[:, 2], 4).tolist()}  P_10 {np.round(r[:, 3], 3).tolist()}")
        print("  with the muP lr (eta n) on W_Q, W_K instead (naive transport): change of score(1,0) at step 2")
        for n in (64, 256, 1024):
            vals = []
            for seed in range(3):
                out = run(n, eta, y, seed, float(n))
                vals.append((out[2][0] - out[0][0])[1, 0])
            print(f"  n={n:5d}: {np.round(vals, 3).tolist()}   |mean| = {abs(np.mean(vals)):.3f}")


if __name__ == "__main__":
    main()
