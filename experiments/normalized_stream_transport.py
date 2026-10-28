"""Measure pathwise tangent transport in the shipped normalised MLP stack."""
from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import itertools
import math
from dataclasses import dataclass

import torch

from experiments.normalized_stream_depth import D, _block_values, _forward, _ms, _states, build_case
from tensor_engine import torch_ops
from tensor_engine.torch_optim import EngineOptimizer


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
    """(max over intervals, median and max over l of ||T_{L<-l}||, log growth per block of the worst interval)."""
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
    branch_rms = min(_ms(value.detach()) ** 0.5 for value in recorded["W_b"])
    factor = _residual_factor(model)
    assert math.isclose(factor, len(recorded["res"]) ** -0.5), factor
    pre_rms = [_ms(pre_normalisation(model, layer, state).detach()) ** 0.5
               for layer, state in enumerate(states[:-1])]
    return TransportMeasurement(maximum, median, full_maximum, log_growth, branch_rms, min(pre_rms))


def _minimal_rotation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The rotation in span(left, right) taking left's direction to right's, identity on their complement."""
    e = left / left.norm()
    f = right / right.norm()
    cosine = (e @ f).clamp(-1, 1)
    d = f - cosine * e
    sine = d.norm()
    # Below sqrt(float64 eps) the plane is numerically undetermined.
    if float(cosine) < 0 and float(sine) < 1e-8:
        raise ValueError("(nearly) antipodal directions have no well-defined minimal rotation")
    if float(sine) == 0:
        return torch.eye(e.numel(), dtype=e.dtype)
    d = d / sine
    return (torch.eye(e.numel(), dtype=e.dtype) + sine * (torch.outer(d, e) - torch.outer(e, d))
            + (cosine - 1) * (torch.outer(e, e) + torch.outer(d, d)))


def moving_frame_maps(jacobians, states):
    """The blocks' tangent maps in the moving frame Q_{j+1} = R_j Q_j (R_j the minimal rotation from h_j to h_{j+1}),
    restricted to e_1^perp: Q_0 is any orthogonal frame whose first column is h_0's direction."""
    first = states[0].reshape(-1).detach()
    frame, _ = torch.linalg.qr(torch.cat([first[:, None], torch.eye(first.numel(), dtype=first.dtype)], dim=1))
    frame = frame * torch.sign(frame[:, :1].T @ first)
    maps = []
    for jacobian, left, right in zip(jacobians, states[:-1], states[1:], strict=True):
        following = _minimal_rotation(left.reshape(-1).detach(), right.reshape(-1).detach()) @ frame
        maps.append((following.T @ jacobian.detach() @ frame)[1:, 1:])
        frame = following
    return maps


def init_statistics(model, x):
    """Init-only transport: interval max, ||T_{L<-0}||, the per-block moments of the moving-frame theorem, and the
    minimum branch RMS.

    ``frobenius_drift`` sums ||A_j||_F^2 / (n - 1) - 1 (the direction-averaged |A_j v|^2 - 1); ``mean_map`` is the
    product of tr(Ã_j) / (n - 1) over the moving-frame maps; ``operator_variance`` sums ||Ã_j - λ I||^2 / λ^2 with the
    large-n mean λ(c), one sample of the product bound's accumulated relative variance v."""
    _, recorded = _forward(model, x, record=True)
    states = _states(recorded)
    jacobians = block_tangent_jacobians(model, states)
    maximum, _, _, _ = _transport_statistics(jacobians)
    endpoint = torch.eye(jacobians[0].shape[0], dtype=jacobians[0].dtype)
    for jacobian in jacobians:
        endpoint = jacobian @ endpoint
    tangent_dim = jacobians[0].shape[0] - 1
    drift = sum(float(a.detach().square().sum()) / tangent_dim - 1 for a in jacobians)
    frame_maps = moving_frame_maps(jacobians, states)
    mean_map = math.prod(float(torch.trace(a)) / tangent_dim for a in frame_maps)
    scale = mean_map_scale(_residual_factor(model))
    eye = torch.eye(tangent_dim, dtype=frame_maps[0].dtype)
    variance = sum(float(torch.linalg.matrix_norm(a - scale * eye, ord=2)) ** 2 for a in frame_maps) / scale ** 2
    branch_rms = min(_ms(value.detach()) ** 0.5 for value in recorded["W_b"])
    return maximum, float(torch.linalg.matrix_norm(endpoint.detach(), ord=2)), drift, mean_map, branch_rms, variance


@contextlib.contextmanager
def stream_eps(eps: float):
    """Run the shipped normalised residual with stream renormalisation ``eps`` (shipped: its 1e-12 default); a
    process-global patch of ``torch_ops.normalized_residual``, restored on exit."""
    shipped = torch_ops.normalized_residual
    torch_ops.normalized_residual = functools.partial(shipped, eps=eps)
    try:
        yield
    finally:
        torch_ops.normalized_residual = shipped


def stream_eps_statistics(width: int, depth: int, seed: int, eps: float):
    """Init transport with stream eps: (max_(j>=1) 1 - r_j, its bound eps / (2((1-c) min r - c)^2), interval max,
    ||T_(L<-0)||), r_j the state RMS."""
    model, x, _, _ = build_case(width, depth, seed, "alpha_half")
    c = _residual_factor(model)
    with stream_eps(eps):
        maximum, endpoint, *_ = init_statistics(model, x)
        _, recorded = _forward(model, x, record=True)
    radii = [_ms(state.detach()) ** 0.5 for state in _states(recorded)]
    return (max(1 - r for r in radii[1:]), eps / (2 * ((1 - c) * min(radii[:-1]) - c) ** 2), maximum, endpoint)


def mean_map_scale(c: float) -> float:
    """The n -> infinity mean map lambda(c) = (1 - c) / sqrt(1 - 2c + 2c^2) of one shipped block."""
    return (1 - c) / math.sqrt(1 - 2 * c + 2 * c * c)


def null_maps(width: int, depth: int, seed: int, kind: str):
    """Null block maps on R^(n-1) with the shipped block's large-n form ((1 - c + c xi) I + c G) / sqrt(1 - 2c + 2c^2):
    G_ij i.i.d. N(0, 1/n) and scalar xi ~ N(0, 1/n) match its first-order covariance, the mean is lambda(c) I and
    E|A v|^2 = 1 exactly. ``ginibre`` uses c = L^-1/2, ``fixed_step`` c = 1/4 at every depth."""
    if kind not in {"ginibre", "fixed_step"}:
        raise ValueError(f"unknown null {kind!r}")
    c = depth ** -0.5 if kind == "ginibre" else 0.25
    generator = torch.Generator().manual_seed(seed)
    eye = torch.eye(width - 1, dtype=D)
    scale = width ** -0.5
    radius = math.sqrt(1 - 2 * c + 2 * c * c)
    return [((1 - c + c * scale * float(torch.randn((), generator=generator, dtype=D))) * eye
             + c * scale * torch.randn(width - 1, width - 1, generator=generator, dtype=D)) / radius
            for _ in range(depth)]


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


def state_rotations(initial_states, trained_states):
    """R_j: the minimal rotation from h_j to h'_j (maps T_(h_j) onto T_(h'_j))."""
    return [_minimal_rotation(old.reshape(-1), new.reshape(-1))
            for old, new in zip(initial_states, trained_states, strict=True)]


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
        displacement = sum(_ms((new - old).detach()) ** 0.5
                           for old, new in zip(initial_states, trained_states)) / (depth + 1)
        for name, draw, maps in variants:
            maxima, full = insertion_norms(initial, maps, order)
            norms = torch.stack([torch.linalg.matrix_norm(matrix, ord=2) for matrix in maps])
            rows.append((step, name, draw, *maxima, *full, float(norms.sum()), float(norms.max()) * depth ** 0.5,
                         float(norms.mean()) * depth ** 0.5, flips, displacement))
    return rows


def _patterns(model, states):
    return [_block_values(model, layer, state)["W_a"] > 0 for layer, state in enumerate(states[:-1])]


# Linear-response control: Adam eps times 1e14 makes the step ~m / eps (linear in the gradient). Check at init (n = 64,
# L = 16 and 256, block 3, seed 0): eps / mean|g| = 110-370 and eps / max|g| = 7-16, so sqrt(v) changes the step by
# < 1/8; the lr factor puts the mean |step| at 0.7-2.2 lr (the shipped sign-like step: about lr).
LINEAR_EPS_FACTOR, LINEAR_LR_FACTOR = 1e14, 250.0


@contextlib.contextmanager
def smooth_activation():
    """Run the stack's ReLU as GELU (smooth, so pattern flips are not Hölder-½); a process-global patch of
    ``torch_ops.ACTIVATIONS``, restored on exit."""
    shipped = torch_ops.ACTIVATIONS["relu"]
    torch_ops.ACTIVATIONS["relu"] = torch.nn.functional.gelu
    try:
        yield
    finally:
        torch_ops.ACTIVATIONS["relu"] = shipped


def flip_coupling(width: int, depth: int, seed: int, base_lr: float, block: int, steps: int = 2,
                  control: bool = False):
    """How block ``block``'s trained input, the earlier updates, the init cotangent and the init suffix depend on the
    sign of W_b^block.

    Two copies differ only by W_b^block -> -W_b^block (an equally likely init). Returns (init suffix change
    ||R^T U^- R - U^+|| op and Frobenius / sqrt(n), U = T_(L<-block+1) carried by the minimal rotations between the
    copies' states; ReLU units whose init pattern differs between the copies after the block; the init cotangent
    difference RMS(R^T u^- - u^+) / RMS(u^+) at the block's output (the cotangent through the suffix, carried by the
    minimal rotation there); the trained input coupling RMS(h'^+ - h'^-) at the block; its displacement RMS(h'^+ - h);
    the earlier blocks' W_a, W_b update difference ||dW^+ - dW^-||_F / ||dW^+||_F; the fraction of those update entries
    whose sign differs). With ``steps=0`` the update ratio is 0 / 0 = NaN. ``control``: GELU and linear-response Adam,
    smooth, so without the Hölder-½ loss of ReLU patterns and sign-like steps."""
    with smooth_activation() if control else contextlib.nullcontext():
        return _flip_coupling(width, depth, seed, base_lr, block, steps, control)


def _flip_coupling(width, depth, seed, base_lr, block, steps, control):
    copies = []
    for sign in (1.0, -1.0):
        model, x, groups, _ = build_case(width, depth, seed, "alpha_half", base_lr)
        with torch.no_grad():
            model.params[f"W_b__{block}"].mul_(sign)
        if control:
            for group in groups:
                group["eps"] *= LINEAR_EPS_FACTOR
                group["lr"] *= LINEAR_LR_FACTOR
        initial = copy.deepcopy(model)
        (loss,), recorded = model(None, inputs={"x": x}, record=True, retain_grad=True)
        cotangent, = torch.autograd.grad(-loss.squeeze(), _states(recorded)[block + 1])
        states = [state.detach() for state in _states(recorded)]
        optimizer = EngineOptimizer(groups, betas=(0.9, 0.99))
        for _ in range(steps):
            objective, _ = _forward(model, x)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
        with torch.no_grad():
            _, recorded = _forward(model, x, record=True)
        updates = torch.cat([(model.params[name] - initial.params[name]).detach().reshape(-1)
                             for layer in range(block) for name in (f"W_a__{layer}", f"W_b__{layer}")])
        product = torch.eye(width, dtype=D)
        for matrix in block_tangent_jacobians(initial, states)[block + 1:]:
            product = matrix.detach() @ product
        copies.append((states, _patterns(initial, states)[block + 1:], product, cotangent,
                       _states(recorded)[block].detach(), updates))
    (plus_states, plus_patterns, plus_suffix, plus_cotangent, plus_input, plus_updates), (
        minus_states, minus_patterns, minus_suffix, minus_cotangent, minus_input, minus_updates) = copies
    rotations = state_rotations(plus_states, minus_states)
    change = rotations[-1].T @ minus_suffix @ rotations[block + 1] - plus_suffix
    flips = sum(int((left != right).sum()) for left, right in zip(plus_patterns, minus_patterns, strict=True))
    return (float(torch.linalg.matrix_norm(change, ord=2)), float(change.norm()) / width ** 0.5, flips,
            (_ms(rotations[block + 1].T @ minus_cotangent.reshape(-1) - plus_cotangent.reshape(-1))
             / _ms(plus_cotangent)) ** 0.5,
            _ms(plus_input - minus_input) ** 0.5, _ms(plus_input - plus_states[block]) ** 0.5,
            float((plus_updates - minus_updates).norm() / plus_updates.norm()),
            float((torch.sign(plus_updates) != torch.sign(minus_updates)).double().mean()))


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


def suffix_norms(jacobians):
    """Exact ||T_{L<-l}|| for every l (L matmuls and SVDs, not the L^2 intervals); the l = 0 entry is the endpoint."""
    product = torch.eye(jacobians[0].shape[0], dtype=jacobians[0].dtype)
    norms = []
    for jacobian in reversed(jacobians):
        product = product @ jacobian.detach()
        norms.append(float(torch.linalg.matrix_norm(product, ord=2)))
    return norms[::-1]


def suffix_measurement(widths, depths, seeds):
    """Init endpoint and max over suffixes l (not over all intervals) for the shipped model and the ginibre null."""
    for width in widths:
        for depth in depths:
            for seed in range(seeds):
                model, x, _, _ = build_case(width, depth, seed, "alpha_half")
                with torch.no_grad():
                    _, recorded = _forward(model, x, record=True)
                    shipped = suffix_norms(block_tangent_jacobians(model, _states(recorded)))
                del model
                null = suffix_norms(null_maps(width, depth, seed, "ginibre"))
                yield width, depth, seed, shipped[0], max(shipped), null[0], max(null)


def init_measurement(widths, depths, seeds):
    for width in widths:
        for depth in depths:
            for seed in range(seeds):
                model, x, _, _ = build_case(width, depth, seed, "alpha_half")
                nulls = [_transport_statistics(null_maps(width, depth, seed, kind))[0]
                         for kind in ("ginibre", "fixed_step")]
                yield (width, depth, seed, *init_statistics(model, x), *nulls)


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
    parser.add_argument("--init-only", action="store_true",
                        help="init statistics of the moving-frame theorem and the two null products")
    parser.add_argument("--suffixes", action="store_true",
                        help="init endpoint and max over suffixes ||T_(L<-l)|| (not all intervals) vs the ginibre null")
    parser.add_argument("--stream-eps", type=float, nargs="+",
                        help="init radius defect and transport at these stream renormalisation eps")
    parser.add_argument("--flip-coupling", action="store_true",
                        help="dependence on the sign of W_b at the middle block (decoupling lemma M1)")
    parser.add_argument("--control", action="store_true",
                        help="with --flip-coupling: the smooth, linear-response control (GELU, eps-dominated Adam)")
    args = parser.parse_args()
    if min(args.widths) < 2 or min(args.depths) < 1 or args.seeds < 1:
        parser.error("widths >= 2, depths >= 1, and seeds >= 1 are required")
    if any(not math.isfinite(lr) or lr <= 0 for lr in args.base_lrs):
        parser.error("base learning rates must be finite and positive")
    if args.stream_eps:
        print("width depth seed eps max_radius_defect defect_bound max_tangent_suffix endpoint")
        for width, depth, seed in itertools.product(args.widths, args.depths, range(args.seeds)):
            for eps in args.stream_eps:
                values = stream_eps_statistics(width, depth, seed, eps)
                print(width, depth, seed, eps, " ".join(f"{v:.17g}" for v in values), flush=True)
        return
    if args.flip_coupling:
        print("width depth lr seed suffix_change_op suffix_change_frob_rms downstream_flips cotangent_difference "
              "input_coupling_rms displacement_rms update_difference sign_differing_fraction")
        for width, depth, base_lr, seed in itertools.product(args.widths, args.depths, args.base_lrs,
                                                             range(args.seeds)):
            values = flip_coupling(width, depth, seed, base_lr, depth // 2, control=args.control)
            print(width, depth, base_lr, seed, " ".join(f"{v:.6g}" for v in values), flush=True)
        return
    if args.insertion:
        print_insertions(args.widths, args.depths, args.seeds, args.base_lrs)
        return
    if args.suffixes:
        print("width depth seed endpoint max_suffix null_endpoint null_max_suffix")
        for width, depth, seed, *values in suffix_measurement(args.widths, args.depths, args.seeds):
            print(width, depth, seed, " ".join(f"{v:.8g}" for v in values), flush=True)
        return
    if args.init_only:
        print("width depth seed max_tangent_suffix endpoint frobenius_drift mean_map min_branch_rms operator_variance "
              "null_ginibre_max null_fixed_step_max")
        for row in init_measurement(args.widths, args.depths, args.seeds):
            print(" ".join(str(value) if isinstance(value, int) else f"{value:.8g}" for value in row), flush=True)
        return
    print_measurement(measurement(args.widths, args.depths, args.seeds, args.base_lrs))


if __name__ == "__main__":
    main()
