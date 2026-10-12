"""Depth coherence of a pre-norm ReLU stack under engine-derived Adam coefficients.

The network is ``x[l+1] = x[l] + c B[l] relu(A[l] (gain[l] * N(x[l])))``.  For each
Adam step the exact stream change is split into the input-propagated channel
``P[l] = branch(theta_old, x_new[l]) - branch(theta_old, x_old[l])`` and the own
parameter channel ``branch(theta_new, x_new[l]) - branch(theta_old, x_new[l])``.
Thus, after the first step, the propagated channel evaluates the trained gain and
trained matrices at both operands.  ``kappa = ms(sum(P[l])) / sum(ms(P[l]))``.

Run the recorded sweep with::

    python -m experiments.prenorm_depth_alpha --measurement
"""
from __future__ import annotations

import argparse
import functools

import numpy as np
import torch

from tensor_engine import ADAM, Assumptions, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import prenorm_mlp_stack

D = torch.float64
BASE_LR, BASE_EPS, NORM_EPS = 0.5, 1e-12, 1e-12


def _ms(x: torch.Tensor) -> float:
    return float(x.square().mean())


@functools.lru_cache(maxsize=None)
def engine_coefficients(alpha: float, n: int, depth: int) -> dict[str, tuple[float, float, float]]:
    """Return (init std, lr, epsilon), evaluated from the gained engine graph."""
    scale = Mono.of(depth=str(-alpha))
    derivation = derive_for(
        prenorm_mlp_stack(scale, gain=True), ADAM, Assumptions()
    )
    if derivation.issues:
        raise RuntimeError("gained pre-norm derivation failed: " + "; ".join(derivation.issues))
    ratios = {"width": float(n), "depth": float(depth)}
    value = lambda x: 1.0 if x is None else x.value(ratios)
    return {
        name: (value(rule.init_std), BASE_LR * value(rule.lr), BASE_EPS * value(rule.eps))
        for name, rule in parameterize(derivation, ADAM).items()
    }


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt(x.square().mean() + NORM_EPS)


def _branch(theta, l: int, x: torch.Tensor, c: float) -> torch.Tensor:
    return c * (theta["B"][l] @ torch.relu(theta["A"][l] @ (theta["gain"][l] * _norm(x))))


def _forward(theta, c: float) -> tuple[list[torch.Tensor], torch.Tensor]:
    xs = [theta["u"]]
    for l in range(len(theta["A"])):
        xs.append(xs[-1] + _branch(theta, l, xs[-1], c))
    return xs, theta["v"] @ xs[-1]


def _parameters(theta):
    return [theta["u"], theta["v"], *theta["A"], *theta["B"], *theta["gain"]]


def run_case(n: int, depth: int, alpha: float, arm: str, seed: int, steps: int = 1) -> dict[str, float]:
    """Run actual Adam and return the final step's exact split statistics."""
    if arm not in {"engine", "scaled", "frozen"}:
        raise ValueError(f"unknown gain arm {arm!r}")
    hp = engine_coefficients(alpha, n, depth)
    gen = torch.Generator().manual_seed(seed)
    init = lambda name, shape: hp[name][0] * torch.randn(*shape, generator=gen, dtype=D)
    c = depth ** -alpha
    theta = {
        "u": init("W_e", (n,)).requires_grad_(),
        "v": init("W_out", (n,)).requires_grad_(),
        "A": [init("W_a", (n, n)).requires_grad_() for _ in range(depth)],
        # The graph folds c into W_b's initialization; this experiment displays it explicitly.
        "B": [(init("W_b", (n, n)) / c).requires_grad_() for _ in range(depth)],
        "gain": [torch.ones(n, dtype=D, requires_grad=True) for _ in range(depth)],
    }
    groups = []
    for key, rule_name in (("u", "W_e"), ("v", "W_out"), ("A", "W_a"), ("B", "W_b"), ("gain", "ln")):
        values = theta[key] if isinstance(theta[key], list) else [theta[key]]
        lr = hp[rule_name][1]
        if key == "gain":
            lr *= 0.0 if arm == "frozen" else depth ** -alpha if arm == "scaled" else 1.0
        groups.append({"params": values, "lr": lr, "eps": hp[rule_name][2]})
    optimizer = torch.optim.Adam(groups, betas=(0.9, 0.99), weight_decay=0.0)
    result = None
    for _ in range(steps):
        old = {k: [z.detach().clone() for z in v] if isinstance(v, list) else v.detach().clone()
               for k, v in theta.items()}
        old_xs, output = _forward(theta, c)
        old_xs = [x.detach().clone() for x in old_xs]
        optimizer.zero_grad()
        torch.nn.functional.softplus(-output).backward()
        optimizer.step()
        with torch.no_grad():
            new_xs, _ = _forward(theta, c)
            prop = [_branch(old, l, new_xs[l], c) - _branch(old, l, old_xs[l], c) for l in range(depth)]
            own = [_branch(theta, l, new_xs[l], c) - _branch(old, l, new_xs[l], c) for l in range(depth)]
            residual = new_xs[-1] - old_xs[-1] - (new_xs[0] - old_xs[0]) - sum(prop) - sum(own)
            diag = sum(_ms(p) for p in prop)
            result = {"kappa": _ms(sum(prop)) / diag, "residual": float(residual.abs().max())}
    assert result is not None
    return result


def _slope_with_se(depths, values):
    x, y = np.log(depths), np.log(values)
    fit = np.polyfit(x, y, 1)
    residual = y - np.polyval(fit, x)
    se = np.sqrt(np.sum(residual ** 2) / (len(x) - 2) / np.sum((x - x.mean()) ** 2))
    return float(fit[0]), float(se)


def measurement(widths=(64, 128), depths=(16, 32, 64, 128, 256), seeds=3):
    for steps in (1, 2):
        for alpha in (0.5, 0.75):
            for arm in ("frozen", "engine", "scaled"):
                for n in widths:
                    rows = []
                    for depth in depths:
                        samples = [run_case(n, depth, alpha, arm, seed, steps)["kappa"] for seed in range(seeds)]
                        rows.append(float(np.mean(samples)))
                        print(f"steps={steps} alpha={alpha} arm={arm} n={n} L={depth} "
                              f"kappa={np.mean(samples):.6g} spread={np.std(samples, ddof=1):.6g} seeds={samples}")
                    slope, se = _slope_with_se(depths, rows)
                    print(f"SLOPE steps={steps} alpha={alpha} arm={arm} n={n}: {slope:.4f} +/- {se:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement", action="store_true")
    parser.add_argument("--n", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    measurement(args.n, args.depths, args.seeds)


if __name__ == "__main__":
    main()
