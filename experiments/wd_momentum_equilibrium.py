"""Equilibrium weight norm under coupled weight decay with momentum (claim `weight_decay_equilibrium`).

The shipped `EngineOptimizer` (Adam, Muon; non-sphere group with weight_decay) on pure-noise gradients, or on the
gradient of a scale-invariant loss (orthogonal to W). Reports mean |W|^2 after burn-in divided by the per-step
reading eta^2 U_step^2 / (1 - a^2), a = 1 - eta wd, next to the theory's factor K_a = 1 + 2 sum_d a^d rho_d, with
rho_d from the engine's momentum filter and a stated or experiment-measured direction map. Null: beta = 0 (uncorrelated steps), where the ratio is 1. Three seeds.

    python -m experiments.wd_momentum_equilibrium
"""
from pathlib import Path
import statistics as st
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine.calculus import transform_named, Chain
from experiments.step_correlation import MeasuredMap
from tensor_engine.step_correlation import decay_correlation_factor
from tensor_engine.torch_optim import EngineOptimizer

ROWS = COLS = 64
ETA, ETA_WD = 0.01, 1e-3
A = 1 - ETA_WD
STEPS, BURN = 8000, 4000
SEEDS = (0, 1, 2)


def make_optimizer(W, direction, beta):
    betas = (0.9, 0.99) if direction == "muon" else (beta, 0.99)       # Muon takes beta as its momentum
    group = dict(optimizer=Chain(transform_named(direction)), params=[W], lr=ETA, direction=direction, weight_decay=ETA_WD / ETA, eps=1e-12, betas=betas)
    if direction == "muon":
        return EngineOptimizer([group], momentum=beta)
    return EngineOptimizer([group])


def predicted_factor(direction, beta):
    """Stated-map K_a, with experiment-side sampling for stateless directions."""
    W = torch.nn.Parameter(torch.empty(ROWS, COLS))
    group = make_optimizer(W, direction, beta).param_groups[0]
    transform = group["transform"]
    step = transform.stateless_step()
    correlation = (transform.correlation_map(ROWS, COLS) if step is None else
                   MeasuredMap(step, ROWS, COLS, transform.correlation_map(ROWS, COLS)).refine(1e-3))
    described = SimpleNamespace(momentum_filter=transform.momentum_filter,
                                correlation_map=lambda rows, cols: correlation)
    return decay_correlation_factor(described, group["betas"], A, ROWS, COLS)


def run(direction, beta, mode, seed):
    gen = torch.Generator().manual_seed(seed)
    W = torch.nn.Parameter(torch.randn(ROWS, COLS, generator=gen, dtype=torch.float64) * 0.05)
    opt = make_optimizer(W, direction, beta)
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
    ratio = st.mean(norms) / (ETA ** 2 * st.mean(steps) / (1 - A ** 2))
    return ratio


def main():
    cases = [("adam", b, "noise") for b in (0.0, 0.5, 0.9, 0.95, 0.99)]
    cases += [("muon", b, "noise") for b in (0.0, 0.5, 0.9, 0.95)]
    cases += [("adam", b, "scale_invariant") for b in (0.0, 0.9)]
    cases += [("muon", b, "scale_invariant") for b in (0.0, 0.95)]
    print("direction beta mode             measured (sd)       K_a predicted")
    for direction, beta, mode in cases:
        ratios = [run(direction, beta, mode, seed) for seed in SEEDS]
        prediction = predicted_factor(direction, beta)
        print(f"{direction:9s} {beta:4.2f} {mode:15s}  {st.mean(ratios):8.3f} ({st.stdev(ratios):.3f})  "
              f"{prediction:8.3f}", flush=True)


if __name__ == "__main__":
    main()
