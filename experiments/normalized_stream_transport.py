"""Measure pathwise tangent transport in the shipped normalised MLP stack."""
from __future__ import annotations

import argparse
import copy
import math

import torch

from experiments.normalized_stream_depth import D, _block_values, _forward, _states, build_case
from tensor_engine.torch_optim import EngineOptimizer


def _rms(x: torch.Tensor) -> float:
    return float(x.square().mean().sqrt().detach())


def _project(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    return x - h * (x * h).mean()


def _suffix(model, start: int, stop: int, value: torch.Tensor) -> torch.Tensor:
    for layer in range(start, stop):
        value = _block_values(model, layer, value)["res"]
    return value


def tangent_suffix_norm(model, states, start: int, stop: int, iterations: int = 8) -> float:
    """Estimate ``||P_m D h_m / D h_l P_l||`` by JVP/VJP power iteration."""
    h0, hm = states[start], states[stop]
    generator = torch.Generator(device=h0.device).manual_seed(start * len(states) + stop)
    vector = _project(torch.randn(h0.shape, dtype=h0.dtype, device=h0.device, generator=generator), h0)
    vector /= vector.norm()

    def function(x):
        return _suffix(model, start, stop, x)

    for _ in range(iterations):
        _, jv = torch.func.jvp(function, (h0,), (vector,))
        jv = _project(jv, hm)
        _, pullback = torch.func.vjp(function, h0)
        vector = _project(pullback(jv)[0], h0)
        norm = vector.norm()
        if norm == 0:
            return 0.0
        vector /= norm
    _, jv = torch.func.jvp(function, (h0,), (vector,))
    return float(_project(jv, hm).norm().detach())


def measure_model(model, x, iterations: int = 8):
    _, recorded = _forward(model, x, record=True)
    states = _states(recorded)
    maximum = max(tangent_suffix_norm(model, states, start, stop, iterations)
                  for start in range(len(states) - 1)
                  for stop in range(start + 1, len(states)))
    branch_rms = min(_rms(value) for value in recorded["W_b"])
    factor = len(recorded["res"]) ** -0.5
    pre_rms = []
    for layer, state in enumerate(states[:-1]):
        values = _block_values(model, layer, state)
        step = model.params[f"step__{layer}"]
        pre_rms.append(_rms(state + factor * step * (values["branch_norm"] - state)))
    return maximum, branch_rms, min(pre_rms)


def _interpolate(before, after, t: float):
    model = copy.deepcopy(before)
    with torch.no_grad():
        for target, left, right in zip(model.parameters(), before.parameters(), after.parameters(), strict=True):
            target.copy_(torch.lerp(left, right, t))
    return model


def run_case(width: int, depth: int, seed: int, base_lr: float, iterations: int = 8):
    model, x, groups, _ = build_case(width, depth, seed, "alpha_half", base_lr)
    optimizer = EngineOptimizer(groups, betas=(0.9, 0.99))
    snapshots = [copy.deepcopy(model)]
    for _ in range(2):
        objective, _ = _forward(model, x)
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        snapshots.append(copy.deepcopy(model))
    rows = []
    for step in range(3):
        path = ((step, 0.0, snapshots[step]),) if step == 0 else tuple(
            (step, t, _interpolate(snapshots[step - 1], snapshots[step], t)) for t in (0.0, 0.5, 1.0))
        for step_number, t, point in path:
            transport, branch, pre = measure_model(point, x, iterations)
            rows.append((step_number, t, transport, branch, pre))
    return rows


def measurement(widths=(32, 64, 128), depths=(16, 64, 256), seeds=3,
                base_lrs=(0.05, 0.5), iterations=8):
    rows = []
    for width in widths:
        for depth in depths:
            for base_lr in base_lrs:
                for seed in range(seeds):
                    for step, t, transport, branch, pre in run_case(
                            width, depth, seed, base_lr, iterations):
                        rows.append((width, depth, base_lr, seed, step, t, transport, branch, pre))
    return rows


def print_measurement(rows):
    print("width depth lr seed step t max_tangent_suffix min_branch_rms min_pre_norm_rms")
    for row in rows:
        print(" ".join(str(value) if isinstance(value, int) else f"{value:.8g}" for value in row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--base-lrs", type=float, nargs="+", default=[0.05, 0.5])
    parser.add_argument("--iterations", type=int, default=8)
    args = parser.parse_args()
    if min(args.widths) < 2 or min(args.depths) < 1 or args.seeds < 1 or args.iterations < 1:
        parser.error("widths >= 2, depths >= 1, seeds >= 1, and iterations >= 1 are required")
    if any(not math.isfinite(lr) or lr <= 0 for lr in args.base_lrs):
        parser.error("base learning rates must be finite and positive")
    print_measurement(measurement(args.widths, args.depths, args.seeds, args.base_lrs, args.iterations))


if __name__ == "__main__":
    main()
