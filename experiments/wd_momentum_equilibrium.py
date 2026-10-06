"""Equilibrium weight norm under coupled weight decay with momentum (claim `weight_decay_equilibrium`).

The shipped `EngineOptimizer` (Adam, Muon; non-sphere group with weight_decay) on pure-noise gradients, or on the
gradient of a scale-invariant loss (orthogonal to W). Reports mean |W|^2 after burn-in divided by the per-step
reading eta^2 U_step^2 / (1 - a^2), a = 1 - eta wd, next to the theory's factor K_a = 1 + 2 sum_d a^d rho_d, with
rho_d from the engine's own momentum filter and correlation map (`walk.lag_correlation`,
`sampled_map.null_correlation_map`). Null: beta = 0 (uncorrelated steps), where the ratio is 1. Three seeds.

    python -m experiments.wd_momentum_equilibrium
"""
import statistics as st

import numpy as np
import torch

from tensor_engine.calculus import transform_named, with_settings
from tensor_engine.sampled_map import null_correlation_map
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.walk import lag_correlation

ROWS = COLS = 64
ETA, ETA_WD = 0.01, 1e-3
A = 1 - ETA_WD
STEPS, BURN = 8000, 4000
SEEDS = (0, 1, 2)


def transform_for(direction, beta):
    t = transform_named(direction)
    return with_settings(t, momentum=beta) if direction == "muon" else t


def betas_for(direction, beta):
    return (0.9, 0.99) if direction == "muon" else (beta, 0.99)


def predicted_factor(direction, beta):
    """K_a from the engine's description of the executed step (theory only)."""
    t = transform_for(direction, beta)
    kappa, r = lag_correlation(*t.momentum_filter(betas_for(direction, beta)))
    f = null_correlation_map(t, ROWS, COLS)
    f = f.refine(5e-4) if hasattr(f, "refine") else f
    d = np.arange(1, 20000)
    return 1 + 2 * float(np.sum(A ** d * np.asarray(f(kappa * r ** d))))


def run(direction, beta, mode, seed):
    gen = torch.Generator().manual_seed(seed)
    W = torch.nn.Parameter(torch.randn(ROWS, COLS, generator=gen, dtype=torch.float64) * 0.05)
    group = dict(params=[W], lr=ETA, direction=direction, weight_decay=ETA_WD / ETA, eps=1e-12)
    if direction == "muon":
        opt = EngineOptimizer([group], momentum=beta)
    else:
        opt = EngineOptimizer([group], betas=betas_for(direction, beta))
    norms, steps = [], []
    for t in range(STEPS):
        xi = torch.randn(ROWS, COLS, generator=gen, dtype=torch.float64)
        if mode == "scale_invariant":
            w = W.detach()
            xi = (xi - (xi * w).sum() / w.norm() ** 2 * w) / w.norm()
        W.grad = xi
        old = W.detach().clone()
        opt.step()
        if t >= BURN:
            u = (old * A - W.detach()) / ETA
            norms.append(W.detach().pow(2).sum().item())
            steps.append(u.pow(2).sum().item())
    return st.mean(norms) / (ETA ** 2 * st.mean(steps) / (1 - A ** 2))


def main():
    cases = [("adam", b, "noise") for b in (0.0, 0.5, 0.9, 0.95, 0.99)]
    cases += [("muon", b, "noise") for b in (0.0, 0.5, 0.9, 0.95)]
    cases += [("adam", b, "scale_invariant") for b in (0.0, 0.9)]
    cases += [("muon", b, "scale_invariant") for b in (0.0, 0.95)]
    print("direction beta mode             measured (sd)       K_a predicted")
    for direction, beta, mode in cases:
        ratios = [run(direction, beta, mode, seed) for seed in SEEDS]
        print(f"{direction:9s} {beta:4.2f} {mode:15s}  {st.mean(ratios):8.3f} ({st.stdev(ratios):.3f})  "
              f"{predicted_factor(direction, beta):8.3f}", flush=True)


if __name__ == "__main__":
    main()
