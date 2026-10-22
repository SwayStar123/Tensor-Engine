"""Validate the shipped normalised residual stream's depth parameterisation."""
from __future__ import annotations

import argparse
import copy
from fractions import Fraction

import numpy as np
import torch

from experiments.prenorm_depth_alpha import BASE_EPS, BASE_LR, _ms, _slope_with_se
from tensor_engine import ADAM, Assumptions, Mono, derive_for, parameterize
from tensor_engine.claims import NORMALIZED_ADAM_RATES
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

D = torch.float64
ARMS = ("alpha_half", "depth_independent_rates", "alpha_one")


def _derive(arm: str):
    scale = None if arm == "alpha_one" else Mono.of(depth="-1/2")
    graph = prenorm_mlp_stack(scale, stream="normalized")
    derivation = derive_for(graph, ADAM, Assumptions())
    if derivation.issues:
        raise RuntimeError("normalised-stream derivation failed: " + "; ".join(derivation.issues))
    rules = parameterize(derivation, ADAM)
    rate = NORMALIZED_ADAM_RATES.value
    expected = {
        "step": (Mono.of(depth=rate("half_step_init" if arm != "alpha_one" else "one_step_init")),
                 Mono.of(depth=rate("half_step_lr" if arm != "alpha_one" else "one_step_lr")),
                 Mono.of(depth=rate("half_step_eps" if arm != "alpha_one" else "one_step_eps"), width=-1)),
        "W_a": (Mono.of(width=Fraction(-1, 2)),
                Mono.of(depth=rate("half_matrix_lr" if arm != "alpha_one" else "one_matrix_lr"), width=-1),
                Mono.of(depth=rate("half_matrix_eps" if arm != "alpha_one" else "one_matrix_eps"), width=-1)),
        "W_b": (Mono.of(width=Fraction(-1, 2)),
                Mono.of(depth=rate("half_matrix_lr" if arm != "alpha_one" else "one_matrix_lr"), width=-1),
                Mono.of(depth=rate("half_matrix_eps" if arm != "alpha_one" else "one_matrix_eps"), width=-1)),
    }
    for name, (init, lr, eps) in expected.items():
        actual = rules[name]
        assert (actual.init_std, actual.lr, actual.eps) == (init, lr, eps), (
            name, actual.init_std, actual.lr, actual.eps)
    return graph, derivation, rules


def build_case(n: int, depth: int, seed: int, arm: str, base_lr: float = BASE_LR):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    graph, derivation, rules = _derive(arm)
    shape = Shape({"in": 1, "d_model": 1, "d_ff": 1, "out": 1},
                  {"width": float(n), "depth": float(depth)}, {"stream": 1})
    torch.manual_seed(seed)
    model = GraphModel(graph, derivation, rules, shape).to(D)
    groups = param_groups(model, base_lr, BASE_EPS, optimizer=ADAM)
    for group in groups:
        base = group["name"].rsplit("__", 1)[0]
        if base in {"W_e", "W_out"}:
            group["lr"] = 0.0
        elif arm == "depth_independent_rates" and base in {"step", "W_a", "W_b"}:
            group["lr"] *= depth ** 0.5
    return model, torch.ones(1, 1, 1, dtype=D), groups, rules


def _forward(model, x, *, record=False):
    (loss,), recorded = model(None, inputs={"x": x}, record=record)
    return -loss.squeeze(), recorded


def _states(recorded):
    return [recorded["embed_norm"][0], *recorded["res"]]


def _block_values(model, layer, value):
    block, = model.blocks.values()
    values = {block.stream: value}
    for op in block.ops:
        model._run(op, values, layer, None)
    return {tensor.name: result for tensor, result in values.items()}


def _one_step(model, x, optimizer):
    old_model = copy.deepcopy(model)
    objective, old_recorded = _forward(model, x, record=True)
    old_states = [state.detach().clone() for state in _states(old_recorded)]
    optimizer.zero_grad()
    objective.backward()
    optimizer.step()
    with torch.no_grad():
        _, new_recorded = _forward(model, x, record=True)
        new_states = _states(new_recorded)
        branch_changes, contributions = [], []
        for layer, state in enumerate(old_states[:-1]):
            old_values = _block_values(old_model, layer, state)
            new_values = _block_values(model, layer, state)
            branch_changes.append((_ms(new_values["branch_norm"] - old_values["branch_norm"])) ** 0.5)
            contributions.append(new_values["res"] - old_values["res"])
        coherence = _ms(sum(contributions)) / sum(_ms(z) for z in contributions) / len(contributions)
    return old_states[-1], new_states[-1], float(np.mean(branch_changes)), coherence


def run_case(n: int, depth: int, seed: int, arm: str, lr_factor: float = 1.0, base_lr: float = BASE_LR):
    model, x, groups, _ = build_case(n, depth, seed, arm, base_lr)
    for group in groups:
        group["lr"] *= lr_factor
    optimizer = EngineOptimizer(groups, betas=(0.9, 0.99))
    initial, after_one, own_change, coherence = _one_step(model, x, optimizer)
    _, after_two, _, _ = _one_step(model, x, optimizer)
    return {
        "movement_1": _ms(after_one - initial) ** 0.5,
        "movement_2": _ms(after_two - initial) ** 0.5,
        "own_change": own_change,
        # Coherence of blocks' own fixed-input output changes, not propagated contributions to h_L.
        "local_coherence_over_L": coherence,
    }


def measurement(widths=(64, 128), depths=(16, 64, 256), seeds=3, base_lr: float = BASE_LR):
    widths, depths = list(widths), list(depths)
    if seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")
    if len(depths) < 2 or len(set(depths)) != len(depths) or min(depths) < 1:
        raise ValueError(f"depths must be at least two distinct positive values, got {depths}")
    if not np.isfinite(base_lr) or base_lr <= 0:
        raise ValueError(f"base_lr must be finite and positive, got {base_lr}")
    rows = []
    for n in widths:
        for arm in ARMS:
            arm_rows = []
            for depth in depths:
                full = [run_case(n, depth, seed, arm, base_lr=base_lr) for seed in range(seeds)]
                half = [run_case(n, depth, seed, arm, 0.5, base_lr) for seed in range(seeds)]
                samples = {name: [case[name] for case in full] for name in full[0]}
                samples["lr_linearity"] = [a["movement_1"] / b["movement_1"]
                                           for a, b in zip(full, half, strict=True)]
                arm_rows.append({
                    "depth": depth,
                    "means": {name: float(np.mean(values)) for name, values in samples.items()},
                    "sds": {name: float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                            for name, values in samples.items()},
                    "samples": samples,
                })
            changes = [row["means"]["own_change"] for row in arm_rows]
            if len(depths) == 2:
                slope = float(np.polyfit(np.log(depths), np.log(changes), 1)[0])
                slope_se = float("nan")  # Two depths leave no residual degrees of freedom.
            else:
                slope, slope_se = _slope_with_se(depths, changes)
            rows.append({"width": n, "arm": arm, "base_lr": base_lr, "rows": arm_rows,
                         "own_slope": slope, "own_slope_se": slope_se,
                         "movement_ratio": arm_rows[-1]["means"]["movement_1"] /
                                           arm_rows[0]["means"]["movement_1"]})
    return rows


def print_measurement(results):
    for result in results:
        for row in result["rows"]:
            fields = " ".join(f"{name}={row['means'][name]:.6g}+-{row['sds'][name]:.6g}"
                              for name in row["means"])
            print(f"arm={result['arm']} n={result['width']} L={row['depth']} {fields}")
        first, last = result["rows"][0]["depth"], result["rows"][-1]["depth"]
        print(f"SUMMARY arm={result['arm']} n={result['width']} base_lr={result['base_lr']:.6g} "
              f"movement_ratio_{last}_{first}={result['movement_ratio']:.6g} "
              f"own_slope={result['own_slope']:.6g}+-{result['own_slope_se']:.6g}")


def print_rules(base_lr: float = BASE_LR):
    for arm in ("alpha_half", "alpha_one"):
        _, _, rules = _derive(arm)
        for name in ("step", "W_a", "W_b"):
            rule = rules[name]
            print(f"RULE arm={arm} name={name} base_lr={base_lr:.6g} init={rule.init_std} lr={rule.lr} eps={rule.eps}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--base-lr", type=float, default=BASE_LR)
    args = parser.parse_args()
    print_rules(args.base_lr)
    print_measurement(measurement(args.n, args.depths, args.seeds, args.base_lr))


if __name__ == "__main__":
    main()
