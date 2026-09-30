"""Check the sign-update action formula numerically (the derivation, not training).

Claim (docs/findings.md): for G = sum_p g_p x_p^T over P positions with zero-mean, unit-variance,
independent features x_p in R^n, the sign update dW = sign(G) acts on a training input x_q with
    RMS(dW x_q) ~= sqrt(n) * sqrt(1 + (2/pi) n / P_eff),    P_eff = 1 / < g_qi^2 / sum_p g_pi^2 >.
So the lr keeping per-step changes O(1) is ~ n^-1/2 for n << P_eff and ~ sqrt(P_eff)/n for n >> P_eff.
Also shows what a shared mean component in the features (e.g. ReLU outputs) does: it makes the
update coherent regardless of P.

    python -m experiments.sign_update_theory
"""
import math

import torch


def measured(n: int, P: int, m: int = 256, mean: float = 0.0, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(P, n, device="cuda", generator=g) + mean
    grads = torch.randn(P, m, device="cuda", generator=g)
    dW = torch.sign(grads.T @ x)                                   # (m, n)
    action = x @ dW.T                                              # (P, m): dW x_q for every training input
    p_eff = 1.0 / (grads.pow(2) / grads.pow(2).sum(0, keepdim=True)).mean().item()
    return action.pow(2).mean().sqrt().item(), p_eff


def predicted(n: int, p_eff: float) -> float:
    return math.sqrt(n) * math.sqrt(1 + (2 / math.pi) * n / p_eff)


def main():
    print("zero-mean features: measured / predicted RMS of dW x_q")
    print("P \\ n   " + "".join(f"{n:>14d}" for n in (64, 256, 1024, 4096)))
    for P in (16, 256, 4096, 16384):
        cells = []
        for n in (64, 256, 1024, 4096):
            rms, p_eff = measured(n, P)
            cells.append(f"{rms:7.1f}/{predicted(n, p_eff):6.1f}")
        print(f"{P:<8d}" + "".join(f"{c:>14s}" for c in cells))
    print("\nfeatures with a shared mean of 1 (like ReLU outputs), n = 1024: coherent regardless of P")
    for P in (16, 256, 4096, 16384):
        rms, p_eff = measured(1024, P, mean=1.0)
        print(f"  P = {P:<6d} measured {rms:8.1f}   zero-mean prediction {predicted(1024, p_eff):7.1f}")


if __name__ == "__main__":
    main()
