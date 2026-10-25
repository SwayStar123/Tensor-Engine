"""Measure pathwise tangent transport in the shipped normalised MLP stack."""
from __future__ import annotations

import argparse
import copy
import math
from dataclasses import dataclass

import torch

from experiments.normalized_stream_depth import D, _block_values, _forward, _states, build_case
from tensor_engine.torch_optim import EngineOptimizer


def _rms(x: torch.Tensor) -> float:
    return float(x.square().mean().sqrt().detach())


def _project(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    return x - h * (x * h).mean() / h.square().mean()


def _tangent(state: torch.Tensor) -> torch.Tensor:
    flat = state.reshape(-1)
    return torch.eye(flat.numel(), dtype=flat.dtype, device=flat.device) - torch.outer(flat, flat) / flat.square().sum()


def _flat_block(model, layer: int, shape):
    def function(x):
        return _block_values(model, layer, x.reshape(shape))["res"].reshape(-1)

    return function


def block_tangent_jacobians(model, states):
    """Compute each shipped block's Jacobian once, restricted to stream tangents.

    The tangent projection acts on the flattened state, which is exact only because the probe uses a single sample
    (one normalised stream vector); with a batch each sample has its own sphere."""
    matrices = []
    for layer, (left, right) in enumerate(zip(states[:-1], states[1:], strict=True)):
        jacobian = torch.func.jacfwd(_flat_block(model, layer, left.shape))(left.reshape(-1))
        matrices.append(_tangent(right) @ jacobian @ _tangent(left))
    return matrices


@dataclass(frozen=True)
class TransportMeasurement:
    maximum: float
    full_suffix_median: float
    full_suffix_maximum: float
    worst_log_growth: float
    branch_rms: float
    pre_rms: float


def _residual_factor(model) -> float:
    block, = model.blocks.values()
    residual, = (op for op in block.ops if op.kind == "residual")
    return model.factor(residual)


def pre_normalisation(model, layer: int, state: torch.Tensor) -> torch.Tensor:
    """The block's pre-normalisation sum state + factor * step * (branch - state)."""
    values = _block_values(model, layer, state)
    step = model.params[f"step__{layer}"]
    return state + _residual_factor(model) * step * (values["branch_norm"] - state)


def _transport_statistics(jacobians):
    suffixes = []
    full_suffixes = []
    worst_norm = -1.0
    worst_length = 0
    for start in range(len(jacobians)):
        product = torch.eye(jacobians[0].shape[0], dtype=jacobians[0].dtype,
                            device=jacobians[0].device)
        for stop in range(start, len(jacobians)):
            product = jacobians[stop] @ product
            norm = torch.linalg.matrix_norm(product, ord=2).detach()
            suffixes.append(norm)
            if norm > worst_norm:
                worst_norm = float(norm)
                worst_length = stop - start + 1
        full_suffixes.append(suffixes[-1])
    full = torch.stack(full_suffixes)
    return (worst_norm, float(full.median()), float(full.max()),
            math.log(worst_norm) / worst_length)


def measure_model(model, x):
    _, recorded = _forward(model, x, record=True)
    states = _states(recorded)
    maximum, median, full_maximum, log_growth = _transport_statistics(
        block_tangent_jacobians(model, states))
    branch_rms = min(_rms(value) for value in recorded["W_b"])
    factor = _residual_factor(model)
    assert math.isclose(factor, len(recorded["res"]) ** -0.5), factor
    pre_rms = [_rms(pre_normalisation(model, layer, state)) for layer, state in enumerate(states[:-1])]
    return TransportMeasurement(maximum, median, full_maximum, log_growth, branch_rms, min(pre_rms))


def _interpolate(before, after, t: float):
    model = copy.deepcopy(before)
    with torch.no_grad():
        for target, left, right in zip(model.parameters(), before.parameters(), after.parameters(), strict=True):
            target.copy_(torch.lerp(left, right, t))
    return model


def run_case(width: int, depth: int, seed: int, base_lr: float):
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
            result = measure_model(point, x)
            rows.append((step_number, t, result.maximum, result.full_suffix_median,
                         result.full_suffix_maximum, result.worst_log_growth,
                         result.branch_rms, result.pre_rms))
    return rows


def tangent_rotation(old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """The rotation taking old/|old| to new/|new| and fixing their orthogonal complement (maps T_old onto T_new)."""
    u = old.reshape(-1) / old.norm()
    v = new.reshape(-1) / new.norm()
    s = u + v
    eye = torch.eye(u.numel(), dtype=u.dtype, device=u.device)
    return eye - torch.outer(s, s) / (1 + u @ v) + 2 * torch.outer(v, u)


def state_rotations(initial_states, trained_states):
    return [tangent_rotation(old, new) for old, new in zip(initial_states, trained_states, strict=True)]


def transported_perturbations(initial, trained, rotations):
    """E_j = R_(j+1)^T A'_j R_j - A_j: trained tangent maps carried back to the initial tangent spaces.

    Raw A'_j - A_j would carry the O(lambda) per-block projection mismatch, which cancels in the product; the rotations
    leave every product's norm unchanged."""
    return [rotations[layer + 1].T @ matrix @ rotations[layer] - base
            for layer, (base, matrix) in enumerate(zip(initial, trained, strict=True))]


def rotation_drift(rotations, states):
    """P_(j+1) (R_(j+1)^T R_j - I) P_j: the transport part of E_j acting through a block's identity (up to its 1 + O(c)
    normalisation factor)."""
    projections = [_tangent(state) for state in states]
    eye = torch.eye(projections[0].shape[0], dtype=projections[0].dtype, device=projections[0].device)
    return [projections[layer + 1] @ (rotations[layer + 1].T @ rotations[layer] - eye) @ projections[layer]
            for layer in range(len(rotations) - 1)]


def insertion_norms(base, perturbations, order: int = 2):
    """Per degree r = 1..order: (max over intervals, full-interval) operator norm of the r-insertion sum
    sum_(j1<...<jr) A..E_(jr)..E_(j1)..A, the degree-r part of prod_j (A_j + E_j)."""
    depth = len(base)
    eye = torch.eye(base[0].shape[0], dtype=base[0].dtype, device=base[0].device)
    maxima = [0.0] * order
    full = [0.0] * order
    for start in range(depth):
        degrees = [eye] + [torch.zeros_like(eye)] * order
        history = []
        for stop in range(start, depth):
            degrees = [base[stop] @ degrees[0]] + [
                base[stop] @ degrees[r] + perturbations[stop] @ degrees[r - 1] for r in range(1, order + 1)]
            history.append(torch.stack(degrees[1:]))
        norms = torch.linalg.matrix_norm(torch.stack(history), ord=2)
        maxima = [max(value, float(norms[:, r].max())) for r, value in enumerate(maxima)]
        if start == 0:
            full = [float(value) for value in norms[-1]]
    return maxima, full


def _placed(perturbations, states, source: int, layer: int, norm):
    """E_source re-projected onto block layer's tangent spaces, rescaled to operator norm ``norm``."""
    matrix = _tangent(states[layer + 1]) @ perturbations[source] @ _tangent(states[layer])
    return matrix * norm / torch.linalg.matrix_norm(matrix, ord=2)


def insertion_nulls(perturbations, states, generator):
    """Random nulls keeping the block norms ||E_j||: independent block signs and a block permutation."""
    norms = [torch.linalg.matrix_norm(matrix, ord=2) for matrix in perturbations]
    signs = torch.randint(0, 2, (len(perturbations),), generator=generator) * 2 - 1
    order = torch.randperm(len(perturbations), generator=generator)
    return {
        "sign": [int(sign) * matrix for sign, matrix in zip(signs, perturbations, strict=True)],
        "permuted": [_placed(perturbations, states, int(source), layer, norms[int(source)])
                     for layer, source in enumerate(order)],
    }


def coherent_control(perturbations, states):
    """Every E_j replaced by E_0 placed at block j with norm ||E_j||: what coherent growth looks like."""
    return [_placed(perturbations, states, 0, layer, torch.linalg.matrix_norm(matrix, ord=2))
            for layer, matrix in enumerate(perturbations)]


def relu_flips(initial_model, model, initial_states, trained_states) -> int:
    """Number of hidden units whose pre-activation sign differs between the initial and the trained path."""
    return sum(int(((_block_values(initial_model, layer, old)["W_a"] > 0)
                    != (_block_values(model, layer, new)["W_a"] > 0)).sum())
               for layer, (old, new) in enumerate(zip(initial_states[:-1], trained_states[:-1], strict=True)))


def run_insertion_case(width: int, depth: int, seed: int, base_lr: float, steps: int = 2, order: int = 2,
                       draws: int = 3):
    """Insertion statistics of the shipped alpha = 1/2 Adam path at each step endpoint.

    Variants: the trained E, its own-parameter part (trained block at the initial state), the rotation drift, the
    coherent control and ``draws`` draws of each random null. Each row: step, variant, draw, B1/B2 (max, full),
    sum ||E_j||, max and mean ||E_j|| sqrt(L), then the step's ReLU flips per block and mean stream displacement RMS."""
    model, x, groups, _ = build_case(width, depth, seed, "alpha_half", base_lr)
    initial_model = copy.deepcopy(model)
    _, recorded = _forward(model, x, record=True)
    initial_states = [state.detach() for state in _states(recorded)]
    initial = [matrix.detach() for matrix in block_tangent_jacobians(model, initial_states)]
    optimizer = EngineOptimizer(groups, betas=(0.9, 0.99))
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for step in range(1, steps + 1):
        objective, _ = _forward(model, x)
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            _, recorded = _forward(model, x, record=True)
        trained_states = [state.detach() for state in _states(recorded)]
        rotations = state_rotations(initial_states, trained_states)
        trained = [matrix.detach() for matrix in block_tangent_jacobians(model, trained_states)]
        perturbations = transported_perturbations(initial, trained, rotations)
        own = [matrix.detach() - base for matrix, base in
               zip(block_tangent_jacobians(model, initial_states), initial, strict=True)]
        variants = [("trained", 0, perturbations), ("own", 0, own),
                    ("rotation", 0, rotation_drift(rotations, initial_states)),
                    ("coherent", 0, coherent_control(perturbations, initial_states))]
        for draw in range(draws):
            variants += [(name, draw, maps) for name, maps in
                         insertion_nulls(perturbations, initial_states, generator).items()]
        flips = relu_flips(initial_model, model, initial_states, trained_states) / depth
        displacement = sum(_rms(new - old) for old, new in zip(initial_states, trained_states)) / (depth + 1)
        for name, draw, maps in variants:
            maxima, full = insertion_norms(initial, maps, order)
            norms = torch.stack([torch.linalg.matrix_norm(matrix, ord=2) for matrix in maps])
            rows.append((step, name, draw, *maxima, *full, float(norms.sum()), float(norms.max()) * depth ** 0.5,
                         float(norms.mean()) * depth ** 0.5, flips, displacement))
    return rows


def measurement(widths=(32, 64, 128), depths=(16, 64, 256), seeds=3,
                base_lrs=(0.05, 0.5)):
    rows = []
    for width in widths:
        for depth in depths:
            for base_lr in base_lrs:
                for seed in range(seeds):
                    for row in run_case(width, depth, seed, base_lr):
                        rows.append((width, depth, base_lr, seed, *row))
    return rows


def print_measurement(rows):
    print("width depth lr seed step t max_tangent_suffix median_full_suffix max_full_suffix "
          "worst_log_growth_per_block min_branch_rms min_pre_norm_rms")
    for row in rows:
        print(" ".join(str(value) if isinstance(value, int) else f"{value:.8g}" for value in row))


def print_insertions(widths, depths, seeds, base_lrs):
    print("width depth lr seed step variant draw B1_max B2_max B1_full B2_full sum_E max_E_sqrtL mean_E_sqrtL "
          "flips_per_block displacement_rms")
    for width in widths:
        for depth in depths:
            for base_lr in base_lrs:
                for seed in range(seeds):
                    for step, variant, draw, *values in run_insertion_case(width, depth, seed, base_lr):
                        print(width, depth, base_lr, seed, step, variant, draw,
                              " ".join(f"{v:.6g}" for v in values), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--base-lrs", type=float, nargs="+", default=[0.05, 0.5])
    parser.add_argument("--insertion", action="store_true", help="the weighted-insertion statistics instead")
    args = parser.parse_args()
    if min(args.widths) < 2 or min(args.depths) < 1 or args.seeds < 1:
        parser.error("widths >= 2, depths >= 1, and seeds >= 1 are required")
    if any(not math.isfinite(lr) or lr <= 0 for lr in args.base_lrs):
        parser.error("base learning rates must be finite and positive")
    if args.insertion:
        print_insertions(args.widths, args.depths, args.seeds, args.base_lrs)
    else:
        print_measurement(measurement(args.widths, args.depths, args.seeds, args.base_lrs))


if __name__ == "__main__":
    main()
