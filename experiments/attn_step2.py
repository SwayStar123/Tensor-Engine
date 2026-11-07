"""Attention scores at the second SGD step in the muP limit: the exact coefficient, against the Tensor Programs limit and
finite width.

Setting (the Lean network of `Programs.AttnNet`, tests/test_claims_attention_limit.py): S positions with orthonormal
frozen token representations (x = I), one causal head, W_Q, W_K, W_V, W_O iid N(0, 1), scores `contract(1/n)`, readout
f_p = <v, W_O A_p / sqrt n> / n, loss sum_p (f_p - y_p)^2 / 2, SGD with learning rate eta n. Derivation (by hand, in the
limit calculus: fresh Gaussian vectors are orthonormal, W^T W / n = I on vectors independent of W):

    c_0p = -y_p            (loss derivative at step 0; f_0 -> 0)
    A_0p = sum_q P_pq fv_q (P = causal uniform: step-0 and step-1 scores vanish), M_p'p = sum_q P_p'q P_pq
    m_p = sum_p' c_0p' M_p'p
    f_1p = -3 eta m_p       (the readout update, the W_O update, AND the change of V_1 through G = W_O^T v_0 / sqrt n,
                             which W_O sees again in A_1 = B_1 - eta a G: three equal contributions; c_1p = f_1p - y_p)
    gA_1p = c_1p [G - 2 eta sum_p' c_0p' A_0p'],  (fresh G, <G, G> = 1)
    V_1q = fv_q - eta g_q G,  g_q = sum_p'' P_p''q c_0p''
    dP_1(p, q) = <gA_1p, V_1q> = -3 eta c_1p g_q                          (the first-step gradient dP_0 vanished)
    dS_1(p, .) = P (dP_1 - sum dP_1 P),   score_2(p, q) = -2 eta dS_1(p, q)

For S = 2: score_2(1, 0) = -score_2(1, 1) = (3 eta^2 / 2) y_0 [ (1 - 3 eta / 2) y_1 - (3 eta / 2) y_0 ], score_2(0, .) = 0.

    python -m experiments.attn_step2
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tests.test_claims_attention_limit import AttnProgram, _limit_m, _torch_reference

D = torch.float64


def closed_form(eta: float, y) -> dict:
    """The row-map-calculus quantities for any fixed S with orthonormal tokens and T = 2."""
    y = np.asarray(y, dtype=float)
    S = len(y)
    c0 = -y
    P = np.tril(np.ones((S, S))) / np.arange(1, S + 1)[:, None]
    M = P @ P.T
    f1 = -3 * eta * (M @ c0)
    c1 = f1 - y
    g = P.T @ c0                                                  # g_q = sum_p P_pq c_0p
    dP1 = -3 * eta * np.outer(c1, g)
    dS1 = np.zeros((S, S))
    for p in range(S):
        w = P[p]
        dS1[p] = w * (dP1[p] - (dP1[p] * w).sum())
    score2 = -2 * eta * dS1
    return dict(c0=c0, f1=f1, c1=c1, dP1=dP1, dS1=dS1, score2=score2)


def limit_mc(eta: float, y, samples: int = 200_000, seed: int = 0) -> dict:
    y = np.asarray(y, dtype=float)
    S = len(y)
    ap = AttnProgram(S, S, 2, np.eye(S), eta, y)
    _, _, _, m = _limit_m(ap.prog(), samples=samples, seed=seed)
    get = lambda fam, *a: m[ap.idx[(fam,) + a]]
    return dict(
        f1=np.array([get("fm", 1, p) for p in range(S)]),
        dP0=np.array([[get("dp", 0, p, q) for q in range(S)] for p in range(S)]),
        dP1=np.array([[get("dp", 1, p, q) for q in range(S)] for p in range(S)]),
        score1=np.array([[get("sc", 1, p, q) for q in range(S)] for p in range(S)]),
        score2=np.array([[get("sc", 2, p, q) for q in range(S)] for p in range(S)]))


def finite_width(eta: float, y0: float, y1: float, n: int, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    U = torch.randn(n, 2, generator=gen, dtype=D)
    H = U.T.contiguous()                                          # tokens e_p -> H_p = u_p (S x n)
    W = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(4)]
    v = torch.randn(n, generator=gen, dtype=D)
    out = _torch_reference(H, W, v, torch.tensor([y0, y1], dtype=D), eta, 2)
    return dict(f1=out[1][0].numpy(), score1=out[1][1].numpy(), score2=out[2][1].numpy(),
                dP0=out[0][3].numpy(), dP1=out[1][3].numpy())


def main():
    y0, y1 = 0.7, -0.4
    print(f"targets y = ({y0}, {y1})")
    for eta in (0.2, 0.5, 1.0):
        cf = closed_form(eta, [y0, y1])
        lim = limit_mc(eta, [y0, y1])
        print(f"\neta = {eta}")
        print("  closed form  score_2(1,0) =", round(cf["score2"][1, 0], 5), " dP_1 =", np.round(cf["dP1"], 4).tolist(),
              " f_1 =", np.round(cf["f1"], 4).tolist())
        print("  TP limit MC  score_2(1,0) =", round(lim["score2"][1, 0], 5), " dP_1 =", np.round(lim["dP1"], 4).tolist(),
              " f_1 =", np.round(lim["f1"], 4).tolist(), " |dP_0|max =", round(float(np.abs(lim['dP0']).max()), 4))
        for n in (256, 1024, 4096):
            vals = [finite_width(eta, y0, y1, n, s)["score2"][1, 0] for s in range(3)]
            print(f"  finite n={n:5d} score_2(1,0) = {np.mean(vals): .5f} +- {np.std(vals): .5f}  (3 seeds)")


if __name__ == "__main__":
    main()
