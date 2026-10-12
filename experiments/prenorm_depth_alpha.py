"""Depth coherence of a pre-norm ReLU stack under engine-derived Adam coefficients.

The residual multiplier is folded into ``W_b``, exactly as in the engine graph.  For
each Adam step two exact splits are measured.  The pre-step-parameter split uses
``P_pre = branch(theta_old, x_new) - branch(theta_old, x_old)`` and an own channel
at ``x_new``.  The post-step split uses ``P_post = branch(theta_new, x_new) -
branch(theta_new, x_old)`` and an own channel at ``x_old``.  The latter is the
external theorem's channel: after step one it uses gain^1, A^1 and B^1 at both
operands.  In either split ``delta_x = delta_x0 + sum(P + own)`` exactly, and
``kappa = ms(sum(P)) / sum(ms(P))``.

Run the recorded sweep with::

    python -m experiments.prenorm_depth_alpha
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


def _branch(theta, l: int, x: torch.Tensor) -> torch.Tensor:
    return theta["W_b"][l] @ torch.relu(theta["A"][l] @ (theta["gain"][l] * _norm(x)))


def _forward(theta) -> tuple[list[torch.Tensor], torch.Tensor]:
    xs = [theta["u"]]
    for l in range(len(theta["A"])):
        xs.append(xs[-1] + _branch(theta, l, xs[-1]))
    return xs, theta["v"] @ xs[-1]


def _parameter_groups(theta, hp, depth: int, alpha: float, arm: str):
    groups = []
    for key, rule_name in (("u", "W_e"), ("v", "W_out"), ("A", "W_a"), ("W_b", "W_b"), ("gain", "ln")):
        values = theta[key] if isinstance(theta[key], list) else [theta[key]]
        lr = hp[rule_name][1]
        if key == "gain":
            lr *= 0.0 if arm == "frozen" else depth ** -alpha if arm == "scaled" else 1.0
        groups.append({"params": values, "lr": lr, "eps": hp[rule_name][2], "rule_name": rule_name})
    return groups


def run_case(n: int, depth: int, alpha: float, arm: str, seed: int, steps: int = 1) -> dict[str, float]:
    """Run actual Adam and return the final step's exact split statistics."""
    if arm not in {"engine", "scaled", "frozen"}:
        raise ValueError(f"unknown gain arm {arm!r}")
    hp = engine_coefficients(alpha, n, depth)
    gen = torch.Generator().manual_seed(seed)
    init = lambda name, shape: hp[name][0] * torch.randn(*shape, generator=gen, dtype=D)
    theta = {
        "u": init("W_e", (n,)).requires_grad_(),
        "v": init("W_out", (n,)).requires_grad_(),
        "A": [init("W_a", (n, n)).requires_grad_() for _ in range(depth)],
        "W_b": [init("W_b", (n, n)).requires_grad_() for _ in range(depth)],
        "gain": [torch.ones(n, dtype=D, requires_grad=True) for _ in range(depth)],
    }
    groups = _parameter_groups(theta, hp, depth, alpha, arm)
    optimizer = torch.optim.Adam(groups, betas=(0.9, 0.99), weight_decay=0.0)
    result = None
    for _ in range(steps):
        old = {k: [z.detach().clone() for z in v] if isinstance(v, list) else v.detach().clone()
               for k, v in theta.items()}
        old_xs, output = _forward(theta)
        old_xs = [x.detach().clone() for x in old_xs]
        optimizer.zero_grad()
        torch.nn.functional.softplus(-output).backward()
        optimizer.step()
        with torch.no_grad():
            new_xs, _ = _forward(theta)
            pre = [_branch(old, l, new_xs[l]) - _branch(old, l, old_xs[l]) for l in range(depth)]
            pre_own = [_branch(theta, l, new_xs[l]) - _branch(old, l, new_xs[l]) for l in range(depth)]
            post = [_branch(theta, l, new_xs[l]) - _branch(theta, l, old_xs[l]) for l in range(depth)]
            post_own = [_branch(theta, l, old_xs[l]) - _branch(old, l, old_xs[l]) for l in range(depth)]
            delta = new_xs[-1] - old_xs[-1] - (new_xs[0] - old_xs[0])
            pre_residual = delta - sum(pre) - sum(pre_own)
            post_residual = delta - sum(post) - sum(post_own)
            result = {
                "pre_kappa": _ms(sum(pre)) / sum(_ms(p) for p in pre),
                "post_kappa": _ms(sum(post)) / sum(_ms(p) for p in post),
                "residual": max(float(pre_residual.abs().max()), float(post_residual.abs().max())),
            }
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
                        cases = [run_case(n, depth, alpha, arm, seed, steps) for seed in range(seeds)]
                        samples = {channel: [case[f"{channel}_kappa"] for case in cases]
                                   for channel in ("pre", "post")}
                        rows.append({channel: float(np.mean(values)) for channel, values in samples.items()})
                        for channel, values in samples.items():
                            print(f"steps={steps} channel={channel} alpha={alpha} arm={arm} n={n} L={depth} "
                                  f"kappa={np.mean(values):.6g} spread={np.std(values, ddof=1):.6g} seeds={values}")
                    for channel in ("pre", "post"):
                        slope, se = _slope_with_se(depths, [row[channel] for row in rows])
                        print(f"SLOPE steps={steps} channel={channel} alpha={alpha} arm={arm} n={n}: "
                              f"{slope:.4f} +/- {se:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    measurement(args.n, args.depths, args.seeds)


if __name__ == "__main__":
    main()
