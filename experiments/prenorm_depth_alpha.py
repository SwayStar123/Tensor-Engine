"""Depth alpha in [1/2, 1) for the pre-norm residual stream: forward scale and ONE SGD / Adam step, with the
propagated-change coherence statistic (`claims/prenorm_limit.py`: `prenorm_init_depth_theta`, `prenorm_depth_incoherence`).

Network (float64, CPU, the engine's gauge: W' = W / sqrt(n) has std n^-1/2):
    x_0 = U 1,  x_(l+1) = x_l + c W'_l tanh(gamma x_l / sqrt(ms(x_l) + eps)),  f = <v', x_L>,  loss = log(1 + e^-f),
    c = c0 L^-alpha, with the engine's rules for the pre-norm stream with a non-trained gain
    (`tests/test_claims_prenorm_limit.py::test_engine_rules`, and for Adam `derive_for(..., ADAM)`):
        SGD : lr_U = eta0 n, lr_W = eta0 L^(2 alpha - 1), lr_v = eta0 / n
        Adam: lr_U = eta0, lr_W = eta0 L^(alpha - 1) / n, lr_v = eta0 / n   (the first step is lr * sign(grad))

One step changes the weights by dW_l; the stream's change obeys, EXACTLY,
    s_(l+1) = s_l + P_l + own_l,   P_l = c W'^0_l (tanh(a^1_l) - tanh(a^0_l)),   own_l = c dW_l tanh(a^1_l),
the PROPAGATED part P_l (the init matrix acting on the changed branch input) and the block's OWN update.
Statistics (mean squares over the width, averages over seeds):
    sL      ms(x_L^1 - x_L^0)
    own     ms(sum_l own_l)               (coherent over depth by the learning-rate rule: Theta(1) for every alpha)
    prop    ms(sum_l P_l)
    diag    sum_l ms(P_l)
    kappa   ms(sum_l P_l) / sum_l ms(P_l)   (1: orthogonal; L: coherent)
Run:  python -m experiments.prenorm_depth_alpha  [--n 256] [--seeds 3]
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

D = torch.float64
GAMMA, EPS, C0, ETA0 = 1.0, 1e-12, 1.0, 0.5


def _ms(x):
    return float((x ** 2).mean())


def _norm(x):
    return GAMMA * x / torch.sqrt((x ** 2).mean() + EPS)


def forward(u, Ws, c, v):
    xs = [u]
    for W in Ws:
        xs.append(xs[-1] + c * (W @ torch.tanh(_norm(xs[-1]))))
    return xs, v @ xs[-1]


def one_step(n, L, alpha, optimizer, seed, s0=1.0):
    """Init, one step of `optimizer` ('sgd' or 'adam'), and the exact decomposition of the stream's change."""
    gen = torch.Generator().manual_seed(seed)
    c = C0 * L ** -alpha
    u = s0 * torch.randn(n, generator=gen, dtype=D)
    v = torch.randn(n, generator=gen, dtype=D) / n
    Ws = [torch.randn(n, n, generator=gen, dtype=D) / math.sqrt(n) for _ in range(L)]
    params = [u.clone().requires_grad_(True), v.clone().requires_grad_(True)] + [W.clone().requires_grad_(True) for W in Ws]
    xs0, f = forward(params[0], params[2:], c, params[1])
    loss = torch.log1p(torch.exp(-f))
    grads = torch.autograd.grad(loss, params)
    if optimizer == "sgd":
        lr_u, lr_v, lr_w = ETA0 * n, ETA0 / n, ETA0 * L ** (2 * alpha - 1)
        steps = [-lr_u * grads[0], -lr_v * grads[1]] + [-lr_w * g for g in grads[2:]]
    else:
        lr_u, lr_v, lr_w = ETA0, ETA0 / n, ETA0 * L ** (alpha - 1) / n
        steps = [-lr_u * torch.sign(grads[0]), -lr_v * torch.sign(grads[1])] + [-lr_w * torch.sign(g) for g in grads[2:]]
    with torch.no_grad():
        x0 = [x.detach() for x in xs0]
        u1, v1 = u + steps[0], v + steps[1]
        W1 = [W + s for W, s in zip(Ws, steps[2:])]
        x1, _ = forward(u1, W1, c, v1)
        prop, own = [], []
        for l in range(L):
            prop.append(c * (Ws[l] @ (torch.tanh(_norm(x1[l])) - torch.tanh(_norm(x0[l])))))
            own.append(c * (steps[2 + l] @ torch.tanh(_norm(x1[l]))))
        sL = x1[L] - x0[L]
        # the exact identity: s_L = s_0 + sum_l (P_l + own_l)
        s0v = x1[0] - x0[0]
        assert torch.allclose(sL, s0v + sum(prop) + sum(own), atol=1e-9, rtol=1e-9)
        P, O = sum(prop), sum(own)
        diag = sum(_ms(p) for p in prop)
        return {"sL": _ms(sL), "x0L": _ms(x0[L]), "own": _ms(O), "prop": _ms(P), "diag": diag, "kappa": _ms(P) / diag,
                "emb": _ms(s0v)}


def table(n=256, seeds=3, alphas=(1.0, 0.75, 0.5), depths=(4, 8, 16, 32, 64), optimizers=("sgd", "adam")):
    out = {}
    for opt in optimizers:
        for alpha in alphas:
            for L in depths:
                rows = [one_step(n, L, alpha, opt, seed) for seed in range(seeds)]
                out[(opt, alpha, L)] = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
                                        for k in rows[0]}
    return out


def slope(depths, ys):
    return float(np.polyfit(np.log(depths), np.log(ys), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    depths = (4, 8, 16, 32, 64)
    res = table(args.n, args.seeds, depths=depths)
    for opt in ("sgd", "adam"):
        for alpha in (1.0, 0.75, 0.5):
            print(f"\n{opt}  alpha={alpha}  n={args.n}  seeds={args.seeds}")
            print("   L        sL       own      prop     diag    kappa    x0L")
            for L in depths:
                r = res[(opt, alpha, L)]
                print(f"{L:4d}  " + "  ".join(f"{r[k][0]:7.3f}" for k in ("sL", "own", "prop", "diag", "kappa", "x0L")))
            print("slopes vs L:", {k: round(slope(depths, [res[(opt, alpha, L)][k][0] for L in depths]), 2)
                                   for k in ("sL", "own", "prop", "diag", "kappa", "x0L")})


if __name__ == "__main__":
    main()
