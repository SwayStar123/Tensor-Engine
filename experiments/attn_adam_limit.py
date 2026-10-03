"""Adam on the attention network of the muP limit (S = 2 orthonormal tokens, one causal head, scores factor 1/n, readout
1/n): is attention still learned one step late, and what does epsilon do?

Engine gauge (`derive_for(ADAM)`: W~ = W / sqrt n with init n^(-1/2), lr eta / n, eps eps0 / n; readout init n^-1, lr eta / n,
eps eps0), beta = (0.9, 0.99), the loss sum_p (f_p - y_p)^2 / 2, the shipped Adam recursion (m <- b1 m + (1 - b1) g,
w <- b2 w + (1 - b2) g^2, update (m / (1 - b1^t)) / (sqrt(w / (1 - b2^t)) + eps)).

Theory. Step 0: the limit gradient of W_Q, W_K is exactly 0 (dS_0 -> 0), so at finite width it is a fluctuation of relative
size n^(-1/2) with random SIGNS. Adam's update is g / (|g| + eps) (first step), a bounded function of g / eps:
  * eps0 fixed (the engine's eps scale: eps tracks the typical gradient entry): g / eps = O(n^(-1/2)), the update is
    ~ g / eps, the scores move by O(n^(-1/2)) at step 1 and by Theta(1) from step 2 (when dS_1 != 0): the SGD picture holds;
  * eps0 -> 0 (sign descent): the update is lr * sign(g), the same size whatever the size of g. g_ij is exactly rank S,
    g_ij = sum_p a_i^p h_j^p, so sum_j sign(g_ij) h_j^p' = n sqrt(2/pi) a_i^p' / |a_i| (S = 2 orthonormal h): a COHERENT
    change of q_i of size lr n regardless of the scale of a_i = (dS_0 K)_i. The scores therefore change by Theta(eta) at
    step 1 in the direction fixed by the signs of the noise dS_0: attention does NOT learn one step late; the crossover is
    eps0 ~ n^(-1/2).
The Tensor Programs limit with a zero limit gradient (`tensor_engine/tp`) and any fixed eps predicts the first regime.

    python -m experiments.attn_adam_limit
"""
from __future__ import annotations

import math

import numpy as np
import torch

D = torch.float64


def adam_run(n: int, eps0: float, eta: float, y, seed: int, steps: int = 3, betas=(0.9, 0.99)):
    gen = torch.Generator().manual_seed(seed)
    S = len(y)
    H = torch.randn(S, n, generator=gen, dtype=D)                       # frozen token representations, O(1) entries
    W = [(torch.randn(n, n, generator=gen, dtype=D) / math.sqrt(n)).requires_grad_() for _ in range(4)]   # Q K V O
    v = (torch.randn(n, generator=gen, dtype=D) / n).requires_grad_()
    params = W + [v]
    lr = [eta / n] * 5
    eps = [eps0 / n] * 4 + [eps0]
    m1 = [torch.zeros_like(p) for p in params]
    m2 = [torch.zeros_like(p) for p in params]
    yt = torch.tensor(y, dtype=D)
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool))
    out = []
    for t in range(steps + 1):
        q, k, vv = H @ W[0].T, H @ W[1].T, H @ W[2].T
        sc = q @ k.T / n
        P = torch.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
        f = (P @ vv) @ W[3].T @ v
        loss = (0.5 * (f - yt) ** 2).sum()
        grads = torch.autograd.grad(loss, params)
        out.append((sc.detach().numpy().copy(), P.detach().numpy().copy(), f.detach().numpy().copy()))
        with torch.no_grad():
            for i, (prm, gr) in enumerate(zip(params, grads)):
                m1[i] = betas[0] * m1[i] + (1 - betas[0]) * gr
                m2[i] = betas[1] * m2[i] + (1 - betas[1]) * gr * gr
                mh = m1[i] / (1 - betas[0] ** (t + 1))
                wh = m2[i] / (1 - betas[1] ** (t + 1))
                prm -= lr[i] * mh / (wh.sqrt() + eps[i])
    return out


def main():
    y = [0.7, -0.4]
    eta = 0.5
    print(f"Adam, engine gauge, eta = {eta}, y = {y}: |score(1,0) - score_0(1,0)| at steps 1, 2, 3, mean of 3 seeds")
    print(f"{'eps0':>8} {'n':>6}   step1    step2    step3    (slope of step 1 / step 2 in log n, first -> last width)")
    for eps0 in (1e-12, 1e-3, 1e-1, 1.0, 10.0):
        rows = {}
        for n in (64, 256, 1024, 4096):
            vals = []
            for seed in range(3):
                out = adam_run(n, eps0, eta, y, seed)
                vals.append([abs(out[t][0][1, 0] - out[0][0][1, 0]) for t in (1, 2, 3)])
            rows[n] = np.mean(vals, axis=0)
        ns = list(rows)
        sl = [math.log(rows[ns[-1]][i] / rows[ns[0]][i]) / math.log(ns[-1] / ns[0]) for i in (0, 1)]
        for n in ns:
            print(f"{eps0:8g} {n:6d}  " + " ".join(f"{x:8.4f}" for x in rows[n]) + (f"   slopes {sl[0]:+.2f} / {sl[1]:+.2f}" if n == ns[-1] else ""))


if __name__ == "__main__":
    main()
