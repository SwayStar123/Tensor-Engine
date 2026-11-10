"""Measure pathwise tangent transport in the shipped normalised MLP stack."""
from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import NamedTuple
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.normalized_stream_common import D, block_values, forward, stream_states, train_step
from experiments.normalized_stream_constants import branch_derivative_moments, per_block_bounds
from experiments.normalized_stream_depth import build_case
from experiments.prenorm_depth_alpha import mean_square
from tensor_engine import torch_ops
from tensor_engine.torch_optim import EngineOptimizer


def _tangent(state: torch.Tensor) -> torch.Tensor:
    flat = state.reshape(-1)
    return torch.eye(flat.numel(), dtype=flat.dtype, device=flat.device) - torch.outer(flat, flat) / flat.square().sum()


def _products(maps, size: int):
    """[I, A_0, A_1 A_0, ..., A_(k-1)...A_0] for the ``size``-square maps A_0..A_(k-1)."""
    products = [torch.eye(size, dtype=D)]
    for matrix in maps:
        products.append(matrix @ products[-1])
    return products


def _min_branch_rms(recorded) -> float:
    """The smallest RMS of the blocks' W_b outputs in a recorded forward."""
    return min(mean_square(value.detach()) ** 0.5 for value in recorded["W_b"])


def _flat_block(model, layer: int, shape):
    def function(x):
        return block_values(model, layer, x.reshape(shape))["res"].reshape(-1)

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
    values = block_values(model, layer, state)
    step = model.params[f"step__{layer}"]
    return state + _residual_factor(model) * step * (values["branch_norm"] - state)


def _transport_statistics(jacobians):
    """(max over intervals, median and max over l of ||T_{L<-l}||, log growth per block of the worst interval)."""
    suffixes = []
    full_suffixes = []
    worst_norm = -1.0
    worst_length = 0
    for start in range(len(jacobians)):
        for length, product in enumerate(_products(jacobians[start:], jacobians[0].shape[0])[1:], 1):
            norm = torch.linalg.matrix_norm(product, ord=2).detach()
            suffixes.append(norm)
            if norm > worst_norm:
                worst_norm = float(norm)
                worst_length = length
        full_suffixes.append(suffixes[-1])
    full = torch.stack(full_suffixes)
    return (worst_norm, float(full.median()), float(full.max()),
            math.log(worst_norm) / worst_length)


def measure_model(model, x):
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)
    maximum, median, full_maximum, log_growth = _transport_statistics(
        block_tangent_jacobians(model, states))
    branch_rms = _min_branch_rms(recorded)
    factor = _residual_factor(model)
    assert math.isclose(factor, len(recorded["res"]) ** -0.5), factor
    pre_rms = [mean_square(pre_normalisation(model, layer, state).detach()) ** 0.5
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
    product of tr(Ã_j) / (n - 1) over the moving-frame maps; ``operator_variance`` sums ||Ã_j - λ I||^2 / λ^2 with
    the large-n mean λ(c), one sample of the product bound's accumulated relative variance v."""
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)
    jacobians = block_tangent_jacobians(model, states)
    maximum, _, _, _ = _transport_statistics(jacobians)
    endpoint = _products(jacobians, jacobians[0].shape[0])[-1]
    tangent_dim = jacobians[0].shape[0] - 1
    drift = sum(float(a.detach().square().sum()) / tangent_dim - 1 for a in jacobians)
    frame_maps = moving_frame_maps(jacobians, states)
    mean_map = math.prod(float(torch.trace(a)) / tangent_dim for a in frame_maps)
    scale = mean_map_scale(_residual_factor(model))
    eye = torch.eye(tangent_dim, dtype=frame_maps[0].dtype)
    variance = sum(float(torch.linalg.matrix_norm(a - scale * eye, ord=2)) ** 2 for a in frame_maps) / scale ** 2
    return (maximum, float(torch.linalg.matrix_norm(endpoint.detach(), ord=2)), drift, mean_map,
            _min_branch_rms(recorded), variance)


def stream_eps(eps: float):
    """Run the shipped normalised residual with stream renormalisation ``eps`` (shipped: its 1e-12 default); a
    process-global patch of ``torch_ops.normalized_residual``, restored on exit."""
    shipped = torch_ops.normalized_residual

    def patched(*args, **kwargs):
        call = inspect.signature(shipped).bind(*args, **kwargs)
        call.arguments["eps"] = eps
        return shipped(*call.args, **call.kwargs)

    return mock.patch.object(torch_ops, "normalized_residual", patched)


def stream_eps_statistics(width: int, depth: int, seed: int, eps: float):
    """Init transport with stream eps: (max_(j>=1) 1 - r_j, its bound eps / (2((1-c) min r - c)^2), interval max,
    ||T_(L<-0)||), r_j the state RMS."""
    model, x, _, _ = build_case(width, depth, seed, "alpha_half")
    c = _residual_factor(model)
    with stream_eps(eps):
        maximum, endpoint, *_ = init_statistics(model, x)
        _, recorded = forward(model, x, record=True)
    radii = [mean_square(state.detach()) ** 0.5 for state in stream_states(recorded)]
    return (max(1 - r for r in radii[1:]), eps / (2 * ((1 - c) * min(radii[:-1]) - c) ** 2), maximum, endpoint)


FRAME_COLUMNS = ("square", "mean", "a", "rho", "beta2", "sigma", "tau", "nu", "g2")
SAMPLE_COLUMNS = FRAME_COLUMNS + ("M2", "Lambda2", "g")


def sphere_tangents(width: int, count: int, generator: torch.Generator):
    """``count`` uniform states on the radius-sqrt(n) sphere and uniform unit tangents there (rows)."""
    states = torch.randn(count, width, generator=generator, dtype=D)
    states = states * width ** 0.5 / states.norm(dim=1, keepdim=True)
    tangents = torch.randn(count, width, generator=generator, dtype=D)
    tangents = tangents - (tangents * states).sum(1, keepdim=True) * states / width
    return states, tangents / tangents.norm(dim=1, keepdim=True)


def redraw_init(model, width: int, generator: torch.Generator) -> None:
    """Redraw every block weight W_a, W_b from the engine's init law N(0, 1/n) (``_derive`` checks
    init_std = width^-1/2)."""
    with torch.no_grad():
        for name, value in model.params.items():
            if name.startswith(("W_a", "W_b")):
                value.copy_(width ** -0.5 * torch.randn(value.shape, generator=generator, dtype=D))


def frame_scalars(model, layer: int, states: torch.Tensor, tangents: torch.Tensor) -> torch.Tensor:
    """Per-sample moving-frame quantities of block ``layer`` at stream eps = 0, for batches (rows) of sphere states h
    and unit tangents e: |Ãe|^2 and <R e, A e> from the shipped block's JVP, and the branch scalars a = <e, g>,
    rho = <h, b>/n, beta2 = |b|^2/n, sigma = <b, e>, tau = <h, g>, nu = <b, g>, |g|^2 (b the branch norm output,
    g = Db e)."""
    count, width = states.shape

    def outputs(state):
        values = block_values(model, layer, state.reshape(count, 1, width))
        return values["branch_norm"].reshape(count, width), values["res"].reshape(count, width)

    def dot(left, right):
        return (left * right).sum(1)

    with stream_eps(0.0), torch.no_grad():
        (branch, output), (g, image) = torch.func.jvp(outputs, (states,), (tangents,))
    unit, following = states / width ** 0.5, output / width ** 0.5
    cosine = dot(unit, following)
    plane = following - cosine[:, None] * unit
    plane = plane / plane.norm(dim=1, keepdim=True).clamp_min(torch.finfo(plane.dtype).tiny)
    # <R e, A e> = <e, A e> + <d, e><d, A e>(1 - cos)/cos, R the minimal rotation h -> h', d its in-plane normal.
    mean = dot(tangents, image) + dot(plane, tangents) * dot(plane, image) * (1 - cosine) / cosine
    return torch.stack([dot(image, image), mean, dot(tangents, g), dot(states, branch) / width,
                        dot(branch, branch) / width, dot(branch, tangents), dot(states, g), dot(branch, g),
                        dot(g, g)], 1)


def frame_samples(width: int, depth: int, draws: int, seed: int, batch: int = 32) -> torch.Tensor:
    """I.i.d. per-block samples of ``frame_scalars``, ``second_order_coefficients`` and |g| (columns
    ``SAMPLE_COLUMNS``) at the shipped c = depth^-1/2, weights redrawn by ``redraw_init``. Each row averages one
    weight draw of one block over ``batch`` random (h, e) and over the antithetic pair W_b, -W_b (the flip leaves
    the init law invariant and cancels the first-order term)."""
    model, _, _, _ = build_case(width, depth, seed, "alpha_half")
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(draws):
        redraw_init(model, width, generator)
        for layer in range(depth):
            states, tangents = sphere_tangents(width, batch, generator)
            pair = []
            for _ in range(2):
                values = frame_scalars(model, layer, states, tangents)
                norm = values[:, FRAME_COLUMNS.index("g2"), None].sqrt()
                pair.append(torch.cat([values, second_order_coefficients(values, width), norm], 1).mean(0))
                with torch.no_grad():
                    model.params[f"W_b__{layer}"].neg_()
            rows.append((pair[0] + pair[1]) / 2)
    return torch.stack(rows)


def second_order_coefficients(rows: torch.Tensor, width: int) -> torch.Tensor:
    """Per-sample exact c'^2 coefficients of |Ãe|^2 and <Re, Ae> (item 3.1 expanded):
    M2 = |g|^2 - beta2 - 4 rho (a - rho) - (sigma + tau)^2/n and
    Lambda2 = (3 rho^2 - beta2)/2 - a rho - sigma^2/(2n) - sigma tau/n (the rotation contributes +sigma^2/(2n))."""
    column = dict(zip(FRAME_COLUMNS, rows.T, strict=True))
    a, rho, beta2, sigma, tau = (column[key] for key in ("a", "rho", "beta2", "sigma", "tau"))
    return torch.stack([column["g2"] - beta2 - 4 * rho * (a - rho) - (sigma + tau) ** 2 / width,
                        (3 * rho ** 2 - beta2) / 2 - a * rho - sigma ** 2 / (2 * width) - sigma * tau / width], 1)


def mean_map_scale(c: float) -> float:
    """The n -> infinity mean map lambda(c) = (1 - c) / sqrt(1 - 2c + 2c^2) of one shipped block."""
    return (1 - c) / math.sqrt(1 - 2 * c + 2 * c * c)


def null_maps(width: int, depth: int, seed: int, kind: str, step: float | None = None):
    """Null block maps on R^(n-1) with the shipped block's large-n form ((1 - c + c xi) I + c G) / sqrt(1 - 2c + 2c^2):
    G_ij i.i.d. N(0, 1/n) and scalar xi ~ N(0, 1/n) match its first-order covariance, the mean is lambda(c) I and
    E|A v|^2 = 1 exactly. c is ``step`` if given; otherwise L^-1/2 for ``ginibre`` and 1/4 at every depth for
    ``fixed_step``."""
    if kind not in {"ginibre", "fixed_step"}:
        raise ValueError(f"unknown null {kind!r}")
    c = step if step is not None else depth ** -0.5 if kind == "ginibre" else 0.25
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
    optimizer = EngineOptimizer(groups)
    snapshots = [copy.deepcopy(model)]
    for _ in range(2):
        train_step(model, x, optimizer)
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
    depth, size = len(base), base[0].shape[0]
    maxima = [0.0] * order
    full = [0.0] * order
    for start in range(depth):
        degrees = [torch.zeros(size, size, dtype=D)] * order        # degrees 1..order of the interval so far
        history = []
        for stop, product in zip(range(start, depth), _products(base[start:], size)):   # product: degree 0
            degrees = [base[stop] @ degree + perturbations[stop] @ lower
                       for degree, lower in zip(degrees, [product, *degrees[:-1]], strict=True)]
            history.append(torch.stack(degrees))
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
    return sum(int((old != new).sum()) for old, new in
               zip(_patterns(initial_model, initial_states), _patterns(model, trained_states), strict=True))


def _path_maps(model, x):
    """The stream states of ``model`` on ``x`` and its block tangent maps there."""
    with torch.no_grad():
        _, recorded = forward(model, x, record=True)
    states = [state.detach() for state in stream_states(recorded)]
    return states, [matrix.detach() for matrix in block_tangent_jacobians(model, states)]


class TrainedStep(NamedTuple):
    """One Adam step of the shipped alpha = 1/2 path next to its initial path; ``perturbations`` are the E_j."""
    step: int
    model: object
    initial_model: object
    initial_states: list
    initial: list
    trained_states: list
    rotations: list
    trained: list
    perturbations: list


def rotation_coupled(model, x, block: int, rotate: bool = True) -> None:
    """Apply T_block in place: W_b^block -> -W_b^block and, if ``rotate``, every later W_a, W_b and W_out rotated by
    the minimal rotation R from h_(block+1) to its flipped value (W_a -> W_a R^T, W_b -> R W_b, W_out -> W_out R^T).

    R depends on W_b^block only through the unordered pair of the two states, so T is an involution; given the
    earlier weights R is fixed and the later Gaussians are rotation invariant (steps are 1 at init), so T keeps the
    init law, and the later init states, cotangents and tangent maps are exactly R-conjugated."""
    def following():
        _, recorded = forward(model, x, record=True)
        return stream_states(recorded)[block + 1].reshape(-1).clone()

    with torch.no_grad():
        plus = following()
        model.params[f"W_b__{block}"].neg_()
        if not rotate:
            return
        rotation = _minimal_rotation(plus, following())
        for layer in range(block + 1, sum(name.startswith("W_a__") for name in model.params)):
            model.params[f"W_a__{layer}"].copy_(model.params[f"W_a__{layer}"] @ rotation.T)
            model.params[f"W_b__{layer}"].copy_(rotation @ model.params[f"W_b__{layer}"])
        model.params["W_out__0"].copy_(model.params["W_out__0"] @ rotation.T)


def _linear_response(groups) -> None:
    for group in groups:
        group["eps"] *= LINEAR_EPS_FACTOR
        group["lr"] *= LINEAR_LR_FACTOR


def _trained_paths(width: int, depth: int, seed: int, base_lr: float, steps: int, coupled: int | None = None,
                   rotate: bool = True, linear_adam: bool = False):
    """A ``TrainedStep`` per Adam step 1..steps of the shipped alpha = 1/2 path; ``coupled``: of its image under
    ``rotation_coupled`` at that block (``rotate=False``: the plain W_b flip); ``linear_adam``: with the
    linear-response Adam of the controls. Every yielded step holds the same model, trained further when the generator
    resumes: read a step's ``model`` before advancing (its states and maps are snapshots)."""
    model, x, groups, _ = build_case(width, depth, seed, "alpha_half", base_lr)
    if coupled is not None:
        rotation_coupled(model, x, coupled, rotate)
    if linear_adam:
        _linear_response(groups)
    initial_model = copy.deepcopy(model)
    initial_states, initial = _path_maps(model, x)
    optimizer = EngineOptimizer(groups)
    for step in range(1, steps + 1):
        train_step(model, x, optimizer)
        trained_states, trained = _path_maps(model, x)
        rotations = state_rotations(initial_states, trained_states)
        yield TrainedStep(step, model, initial_model, initial_states, initial, trained_states, rotations, trained,
                          transported_perturbations(initial, trained, rotations))


def _flips_and_displacement(path: TrainedStep):
    depth = len(path.initial_states) - 1
    flips = relu_flips(path.initial_model, path.model, path.initial_states, path.trained_states) / depth
    displacement = sum(mean_square((new - old).detach()) ** 0.5
                       for old, new in zip(path.initial_states, path.trained_states)) / (depth + 1)
    return flips, displacement


def run_insertion_case(width: int, depth: int, seed: int, base_lr: float, steps: int = 2, order: int = 2,
                       draws: int = 3):
    """Insertion statistics of the shipped alpha = 1/2 Adam path at each step endpoint.

    Variants: the trained E, its own-parameter part (trained block at the initial state), the rotation drift, the
    coherent control and ``draws`` draws of each random null. Each row: step, variant, draw, B1/B2 (max, full),
    sum ||E_j||, max and mean ||E_j|| sqrt(L), then the step's ReLU flips per block and mean stream displacement RMS."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for path in _trained_paths(width, depth, seed, base_lr, steps):
        own = [matrix.detach() - base for matrix, base in
               zip(block_tangent_jacobians(path.model, path.initial_states), path.initial, strict=True)]
        variants = [("trained", 0, path.perturbations), ("own", 0, own),
                    ("rotation", 0, rotation_drift(path.rotations, path.initial_states)),
                    ("coherent", 0, coherent_control(path.perturbations, path.initial_states))]
        for draw in range(draws):
            variants += [(name, draw, maps) for name, maps in
                         insertion_nulls(path.perturbations, path.initial_states, generator).items()]
        flips, displacement = _flips_and_displacement(path)
        for name, draw, maps in variants:
            maxima, full = insertion_norms(path.initial, maps, order)
            norms = torch.stack([torch.linalg.matrix_norm(matrix, ord=2) for matrix in maps])
            rows.append((path.step, name, draw, *maxima, *full, float(norms.sum()), float(norms.max()) * depth ** 0.5,
                         float(norms.mean()) * depth ** 0.5, flips, displacement))
    return rows


def run_series_case(width: int, depth: int, seed: int, base_lr: float, steps: int = 4, order: int = 4):
    """Per step 1..steps: the initial product max K, the trained product max, and the trained B_1..B_order (max over
    intervals), for the series bound K + sum_r B_r on the trained product."""
    rows = []
    for path in _trained_paths(width, depth, seed, base_lr, steps):
        rows.append((path.step, _transport_statistics(path.initial)[0], _transport_statistics(path.trained)[0],
                     *insertion_norms(path.initial, path.perturbations, order)[0]))
    return rows


def full_insertions(base, perturbations):
    """X_j = A_(L-1)...A_(j+1) E_j A_(j-1)...A_0: the terms of the full-interval first-order insertion sum."""
    prefixes = _products(base[:-1], base[0].shape[0])
    terms = []
    suffix = prefixes[0]
    for layer in reversed(range(len(base))):
        terms.append(suffix @ perturbations[layer] @ prefixes[layer])
        suffix = suffix @ base[layer]
    return torch.stack(terms[::-1])


def sign_cross_ratio(terms, signs=None):
    """(sum_(j != k) <s_j X_j, s_k X_k>_F) / sum_j ||X_j||_F^2: the off-diagonal part of ||sum_j s_j X_j||_F^2 that a
    second-order (Walsh) expansion over the block signs must control; signs default to +1."""
    total = (terms if signs is None else signs[:, None, None] * terms).sum(0)
    diagonal = terms.square().sum()
    return float((total.square().sum() - diagonal) / diagonal)


def second_order_case(width: int, depth: int, seed: int, base_lr: float, steps: int = 2, draws: int = 20):
    """Full-interval first-order insertion sum of the shipped Adam path (O(L), so deep stacks fit). Per step: ||Z||_op
    and ||Z||_F for Z = sum_j X_j, the diagonal sum_j ||X_j||_F^2, the trained cross ratio, the mean and sd of the
    cross ratio over ``draws`` independent block-sign nulls (its null: mean 0), sum ||E_j||_op, flips per block and the
    mean stream displacement RMS."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for path in _trained_paths(width, depth, seed, base_lr, steps):
        terms = full_insertions(path.initial, path.perturbations)
        total = terms.sum(0)
        nulls = torch.tensor([sign_cross_ratio(terms, torch.randint(0, 2, (depth,), generator=generator) * 2.0 - 1)
                              for _ in range(draws)], dtype=D)
        norms = torch.linalg.matrix_norm(torch.stack(path.perturbations), ord=2)
        rows.append((path.step, float(torch.linalg.matrix_norm(total, ord=2)), float(total.norm()),
                     float(terms.square().sum()), sign_cross_ratio(terms), float(nulls.mean()), float(nulls.std()),
                     float(norms.sum()), *_flips_and_displacement(path)))
    return rows


def _patterns(model, states):
    return [block_values(model, layer, state)["W_a"] > 0 for layer, state in enumerate(states[:-1])]


# Linear-response control: Adam eps times 1e14 makes the step ~m / eps (linear in the gradient). Check at init (n = 64,
# L = 16 and 256, block 3, seed 0): eps / mean|g| = 110-370 and eps / max|g| = 7-16, so sqrt(v) changes the step by
# < 1/8; the lr factor puts the mean |step| at 0.7-2.2 lr (the shipped sign-like step: about lr).
LINEAR_EPS_FACTOR, LINEAR_LR_FACTOR = 1e14, 250.0


def smooth_activation():
    """Run the stack's ReLU as GELU (smooth, so pattern flips are not Hölder-½); a process-global patch of
    ``torch_ops.ACTIVATIONS``, restored on exit."""
    return mock.patch.dict(torch_ops.ACTIVATIONS, relu=torch.nn.functional.gelu)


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
    whose sign differs; the earlier blocks' insertion change ||E^+ - E^-||_F / ||E^+||_F (E_j as in
    ``transported_perturbations``) and flip-set change sum_j |S_j^+ xor S_j^-| / sum_j |S_j^+|, S_j the units whose
    pattern differs between the initial and the trained path; +inf if only the minus copy has flips, NaN if neither
    has). With ``steps=0`` the three ratios are 0 / 0 = NaN. ``control``: GELU and linear-response Adam, smooth, so
    without the Hölder-½ loss of ReLU patterns and sign-like steps; GELU has no kink, so the two flip counts are NaN."""
    with smooth_activation() if control else contextlib.nullcontext():
        return _flip_coupling(width, depth, seed, base_lr, block, steps, control)


def _flip_coupling(width, depth, seed, base_lr, block, steps, control):
    copies = []
    for sign in (1.0, -1.0):
        model, x, groups, _ = build_case(width, depth, seed, "alpha_half", base_lr)
        with torch.no_grad():
            model.params[f"W_b__{block}"].mul_(sign)
        if control:
            _linear_response(groups)
        initial = copy.deepcopy(model)
        (loss,), recorded = model(None, inputs={"x": x}, record=True, retain_grad=True)
        cotangent, = torch.autograd.grad(-loss.squeeze(), stream_states(recorded)[block + 1])
        states = [state.detach() for state in stream_states(recorded)]
        optimizer = EngineOptimizer(groups)
        for _ in range(steps):
            train_step(model, x, optimizer)
        with torch.no_grad():
            _, recorded = forward(model, x, record=True)
        updates = torch.cat([(model.params[name] - initial.params[name]).detach().reshape(-1)
                             for layer in range(block) for name in (f"W_a__{layer}", f"W_b__{layer}")])
        jacobians = [matrix.detach() for matrix in block_tangent_jacobians(initial, states)]
        product = _products(jacobians[block + 1:], width)[-1]
        trained_states = [state.detach() for state in stream_states(recorded)[:block + 1]]
        perturbations = torch.stack(transported_perturbations(
            jacobians[:block], [matrix.detach() for matrix in block_tangent_jacobians(model, trained_states)],
            state_rotations(states[:block + 1], trained_states)))
        patterns = flip_sets = None
        if not control:
            patterns = _patterns(initial, states)
            flip_sets = torch.stack([old != new for old, new in zip(
                patterns[:block], _patterns(model, trained_states), strict=True)])
            patterns = patterns[block + 1:]
        copies.append((states, patterns, product, cotangent, trained_states[block], updates, perturbations, flip_sets))
    (plus_states, plus_patterns, plus_suffix, plus_cotangent, plus_input, plus_updates, plus_insertions,
     plus_flips), (minus_states, minus_patterns, minus_suffix, minus_cotangent, minus_input, minus_updates,
                   minus_insertions, minus_flips) = copies
    rotations = state_rotations(plus_states, minus_states)
    change = rotations[-1].T @ minus_suffix @ rotations[block + 1] - plus_suffix
    flips = flip_set = math.nan
    if not control:
        flips = sum(int((left != right).sum()) for left, right in zip(plus_patterns, minus_patterns, strict=True))
        flip_set = float((plus_flips ^ minus_flips).sum() / plus_flips.sum())
    return (float(torch.linalg.matrix_norm(change, ord=2)), float(change.norm()) / width ** 0.5, flips,
            (mean_square(rotations[block + 1].T @ minus_cotangent.reshape(-1) - plus_cotangent.reshape(-1))
             / mean_square(plus_cotangent)) ** 0.5,
            mean_square(plus_input - minus_input) ** 0.5, mean_square(plus_input - plus_states[block]) ** 0.5,
            float((plus_updates - minus_updates).norm() / plus_updates.norm()),
            float((torch.sign(plus_updates) != torch.sign(minus_updates)).double().mean()),
            float((plus_insertions - minus_insertions).norm() / plus_insertions.norm()), flip_set)


def _interval_insertion(base, perturbations, start: int, stop: int):
    """(A_(stop-1)...A_start, its first-order insertion sum sum_k A..E_k..A over start <= k < stop)."""
    product = torch.eye(base[0].shape[0], dtype=base[0].dtype, device=base[0].device)
    insertion = torch.zeros_like(product)
    for layer in range(start, stop):
        product, insertion = base[layer] @ product, base[layer] @ insertion + perturbations[layer] @ product
    return product, insertion


def algebraic_change(base, perturbations, coupled_map, block: int):
    """sum_(k != block) (X~_k - X_k) when only block ``block``'s init map changes (to ``coupled_map``) and every other
    init map and perturbation is the coupled copy's exactly (R-conjugated after the block): U (A~ - A) T_(<block) +
    T_(>block) (A~ - A) V, with U and V the insertion sums after and before the block."""
    jump = coupled_map - base[block]
    prefix, before = _interval_insertion(base, perturbations, 0, block)
    suffix, after = _interval_insertion(base, perturbations, block + 1, len(base))
    return after @ jump @ prefix + suffix @ jump @ before


def _flip_sets(path: TrainedStep):
    return [old != new for old, new in zip(_patterns(path.initial_model, path.initial_states),
                                           _patterns(path.model, path.trained_states), strict=True)]


def coupled_insertion_change(width: int, depth: int, seed: int, base_lr: float, block: int, steps: int = 1,
                             linear_adam: bool = False, gelu: bool = False):
    """The exchangeable-pair bootstrap's hypotheses on the shipped path, coupled by ``rotation_coupled`` at ``block``;
    per step a (rotated, plain) pair of rows, the plain W_b flip carrying the output by the minimal rotation between
    the final init states.

    With X_k the full-interval insertion terms, X~_k the coupled copy's pulled back by R^T, S = sum X_k and
    G = sum_(k != block) (X~_k - X_k), per step: ||X_j||_F, the oddness defect ||X_j + X~_j|| / ||X_j||, ||S||_F,
    ||G|| / ||S||, its algebraic part (the sub-interval sums times R^T A_j^- - A_j, the init change of block j's map;
    NaN for the plain flip) and the rest, both over ||S||; the earlier W_a, W_b update change ||dW^- - dW^+|| / ||dW^+||;
    the trained input change ||h'_j^- - h'_j^+|| / ||h'_j^+ - h_j|| at the block; the flip-set change
    sum_(k != j) |S_k^+ xor S_k^-| / sum_(k != j) |S_k^+|. Controls: ``linear_adam`` (Adam's step linear in the
    gradient) and ``gelu`` (smooth patterns; no kink, so the flip-set change is NaN)."""
    with smooth_activation() if gelu else contextlib.nullcontext():
        return [(_coupled_change(plus, rotated, block, True, gelu), _coupled_change(plus, plain, block, False, gelu))
                for plus, rotated, plain in zip(
                    _trained_paths(width, depth, seed, base_lr, steps, linear_adam=linear_adam),
                    _trained_paths(width, depth, seed, base_lr, steps, block, True, linear_adam),
                    _trained_paths(width, depth, seed, base_lr, steps, block, False, linear_adam), strict=True)]


def _coupled_change(plus: TrainedStep, minus: TrainedStep, block: int, rotate: bool, smooth: bool):
    depth = len(plus.initial)
    following = block + 1 if rotate else depth
    frame = _minimal_rotation(plus.initial_states[following].reshape(-1), minus.initial_states[following].reshape(-1))
    terms = full_insertions(plus.initial, plus.perturbations)
    coupled = frame.T @ full_insertions(minus.initial, minus.perturbations)
    total = terms.sum(0).norm()
    rest = torch.arange(depth) != block
    change = (coupled[rest] - terms[rest]).sum(0)
    split = (float("nan"), float("nan"))
    if rotate:
        algebraic = algebraic_change(plus.initial, plus.perturbations, frame.T @ minus.initial[block], block)
        split = (float(algebraic.norm() / total), float((change - algebraic).norm() / total))
    names = [f"{name}__{layer}" for layer in range(block) for name in ("W_a", "W_b")]
    updates = [torch.cat([(path.model.params[name] - path.initial_model.params[name]).detach().reshape(-1)
                          for name in names]) for path in (plus, minus)]
    flip_set = math.nan
    if not smooth:
        plus_flips, minus_flips = (torch.stack(_flip_sets(path))[rest] for path in (plus, minus))
        flip_set = float((plus_flips ^ minus_flips).sum() / plus_flips.sum())
    return (plus.step, float(terms[block].norm()), float((terms[block] + coupled[block]).norm() / terms[block].norm()),
            float(total), float(change.norm() / total), *split,
            float((updates[1] - updates[0]).norm() / updates[0].norm()),
            float((minus.trained_states[block] - plus.trained_states[block]).norm()
                  / (plus.trained_states[block] - plus.initial_states[block]).norm()), flip_set)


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
    """Exact ||T_{L<-l}|| for every l (L matmuls and SVDs, not the L^2 intervals); the l = 0 entry is the endpoint.
    Built as the transposes T_{L<-l}^T, products of the transposed maps from the top (same norms)."""
    products = _products([jacobian.detach().T for jacobian in reversed(jacobians)], jacobians[0].shape[0])
    return [float(torch.linalg.matrix_norm(product, ord=2)) for product in products[:0:-1]]


def suffix_measurement(widths, depths, seeds):
    """Init endpoint and max over suffixes l (not over all intervals) for the shipped model and the ginibre null."""
    for width in widths:
        for depth in depths:
            for seed in range(seeds):
                model, x, _, _ = build_case(width, depth, seed, "alpha_half")
                with torch.no_grad():
                    _, recorded = forward(model, x, record=True)
                    shipped = suffix_norms(block_tangent_jacobians(model, stream_states(recorded)))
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


def per_block_measurement(width: int, depth: int, seed: int, rows: int = 512, eps: float = 1e-12):
    """Measured per-block moments at c' = c/(1-c), each (mean, SE) over i.i.d. rows: (mu_2 - 1)/c'^2,
    (lambda - 1)/c'^2, the exact c'^2 coefficients M2, Lambda2 and the paired remainders (mu_2 - 1)/c'^2 - M2,
    (lambda - 1)/c'^2 - Lambda2 (O(c'^2) if the expansion is right: the flip makes mu_2 and lambda even in c');
    then the proved M2 + c' M3 + c'^2 M4 and -(Lambda2 + c'^2 Lambda4) at branch ``eps`` (the shipped 1e-12)."""
    c = depth ** -0.5
    cp = c / (1 - c)
    samples = frame_samples(width, depth, max(1, rows // depth), seed)
    column = dict(zip(SAMPLE_COLUMNS, samples.T, strict=True))
    square, mean = (column["square"] - 1) / cp ** 2, (column["mean"] - 1) / cp ** 2
    measured = [square, mean, column["M2"], column["Lambda2"], square - column["M2"], mean - column["Lambda2"]]
    bounds = per_block_bounds(width, cp, branch_derivative_moments(width, eps))
    return ([(float(value.mean()), float(value.std() / len(value) ** 0.5)) for value in measured],
            (bounds["M2"] + cp * bounds["M3"] + cp ** 2 * bounds["M4"],
             -bounds["Lambda2"] - cp ** 2 * bounds["Lambda4"]))


def operator_deviations(width: int, depth: int, seed: int) -> torch.Tensor:
    """||Ã_j - lambda I||^2 / c'^2 for every block of one shipped init stack (P_op), lambda estimated by the mean of
    tr Ã_j/(n - 1) over its blocks."""
    c = depth ** -0.5
    model, x, _, _ = build_case(width, depth, seed, "alpha_half")
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)
    maps = moving_frame_maps(block_tangent_jacobians(model, states), states)
    scale = sum(float(torch.trace(matrix)) for matrix in maps) / (len(maps) * (width - 1))
    eye = torch.eye(width - 1, dtype=D)
    return torch.stack([torch.linalg.matrix_norm(matrix - scale * eye, ord=2) ** 2 for matrix in maps]) * (
        (1 - c) / c) ** 2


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


def print_series(widths, depths, seeds, base_lrs, steps, order):
    print("width depth lr seed step K product " + " ".join(f"B{r}" for r in range(1, order + 1)))
    for width, depth, base_lr, seed in itertools.product(widths, depths, base_lrs, range(seeds)):
        for step, *values in run_series_case(width, depth, seed, base_lr, steps, order):
            print(width, depth, base_lr, seed, step, " ".join(f"{v:.6g}" for v in values), flush=True)


def print_second_order(widths, depths, seeds, base_lrs):
    print("width depth lr seed step B1_full_op B1_full_frob diagonal cross_ratio null_cross_mean null_cross_sd "
          "sum_E flips_per_block displacement_rms")
    for width, depth, base_lr, seed in itertools.product(widths, depths, base_lrs, range(seeds)):
        for step, *values in second_order_case(width, depth, seed, base_lr):
            print(width, depth, base_lr, seed, step, " ".join(f"{v:.6g}" for v in values), flush=True)


def print_stream_eps(widths, depths, seeds, eps_values):
    print("width depth seed eps max_radius_defect defect_bound max_tangent_suffix endpoint")
    for width, depth, seed in itertools.product(widths, depths, range(seeds)):
        for eps in eps_values:
            values = stream_eps_statistics(width, depth, seed, eps)
            print(width, depth, seed, eps, " ".join(f"{v:.17g}" for v in values), flush=True)


def print_flip_coupling(widths, depths, seeds, base_lrs, control):
    print("width depth lr seed suffix_change_op suffix_change_frob_rms downstream_flips cotangent_difference "
          "input_coupling_rms displacement_rms update_difference sign_differing_fraction "
          "insertion_change flip_set_change")
    for width, depth, base_lr, seed in itertools.product(widths, depths, base_lrs, range(seeds)):
        values = flip_coupling(width, depth, seed, base_lr, depth // 2, control=control)
        print(width, depth, base_lr, seed, " ".join(f"{v:.6g}" for v in values), flush=True)


def print_rotation_coupling(widths, depths, seeds, base_lrs, linear_adam, gelu):
    print("width depth lr seed rotate step x_j odd_defect S_frob change algebraic remainder earlier_update_change "
          "input_change flip_set_change")
    for width, depth, base_lr, seed in itertools.product(widths, depths, base_lrs, range(seeds)):
        for rows in coupled_insertion_change(width, depth, seed, base_lr, depth // 2,
                                             linear_adam=linear_adam, gelu=gelu):
            for rotate, (step, *values) in zip((True, False), rows, strict=True):
                print(width, depth, base_lr, seed, rotate, step, " ".join(f"{v:.6g}" for v in values), flush=True)


def print_per_block(widths, depths, seeds):
    print("width depth seed mu2_excess se lambda_excess se M2 se Lambda2 se mu2_remainder se lambda_remainder se "
          "bound_mu2 bound_lambda")
    for width, depth, seed in itertools.product(widths, depths, range(seeds)):
        measured, bounds = per_block_measurement(width, depth, seed)
        print(width, depth, seed, " ".join(f"{v:.6g}" for pair in measured for v in pair),
              " ".join(f"{v:.6g}" for v in bounds), flush=True)


def print_operator(widths, depths, seeds):
    print("width depth seed mean_operator_deviation se")
    for width, depth, seed in itertools.product(widths, depths, range(seeds)):
        deviations = operator_deviations(width, depth, seed)
        print(width, depth, seed, f"{float(deviations.mean()):.6g}",
              f"{float(deviations.std() / len(deviations) ** 0.5):.6g}", flush=True)


def print_suffixes(widths, depths, seeds):
    print("width depth seed endpoint max_suffix null_endpoint null_max_suffix")
    for width, depth, seed, *values in suffix_measurement(widths, depths, seeds):
        print(width, depth, seed, " ".join(f"{v:.8g}" for v in values), flush=True)


def print_init(widths, depths, seeds):
    print("width depth seed max_tangent_suffix endpoint frobenius_drift mean_map min_branch_rms operator_variance "
          "null_ginibre_max null_fixed_step_max")
    for row in init_measurement(widths, depths, seeds):
        print(" ".join(str(value) if isinstance(value, int) else f"{value:.8g}" for value in row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--base-lrs", type=float, nargs="+", default=[0.05, 0.5])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--insertion", action="store_true",
                       help="the insertion-series statistics (trained transport) instead")
    modes.add_argument("--series", action="store_true",
                       help="the trained B_1..B_order and the product norm over --series-steps steps")
    modes.add_argument("--init-only", action="store_true",
                       help="init statistics of the moving-frame theorem and the two null products")
    modes.add_argument("--suffixes", action="store_true",
                       help="init endpoint and max over suffixes ||T_(L<-l)|| (not all intervals) vs the ginibre null")
    modes.add_argument("--per-block", action="store_true",
                       help="measured per-block moments (init transport item 3) against their proved bounds")
    modes.add_argument("--operator", action="store_true",
                       help="E||Ã - lambda I||^2/c'^2 per block (P_op) on shipped init stacks")
    modes.add_argument("--stream-eps", type=float, nargs="+",
                       help="init radius defect and transport at these stream renormalisation eps")
    modes.add_argument("--flip-coupling", action="store_true",
                       help="dependence on the sign of W_b at the middle block (decoupling lemma M1)")
    modes.add_argument("--second-order", action="store_true",
                       help="full-interval first-order insertion sum and its cross ratio over block signs (O(L))")
    modes.add_argument("--rotation-coupling", action="store_true",
                       help="the exchangeable-pair bootstrap's hypotheses at the middle block, one Adam step, "
                            "rotation coupling and plain flip")
    parser.add_argument("--series-steps", type=int, help="with --series (default 4)")
    parser.add_argument("--series-order", type=int, help="with --series (default 4)")
    parser.add_argument("--linear-adam", action="store_true",
                        help="with --rotation-coupling: linear-response Adam (the ReLU stays unless --gelu)")
    parser.add_argument("--gelu", action="store_true",
                        help="with --rotation-coupling: GELU for the ReLU (Adam stays shipped unless --linear-adam)")
    parser.add_argument("--control", action="store_true",
                        help="with --flip-coupling or --rotation-coupling: the smooth, linear-response control (GELU, "
                             "eps-dominated Adam)")
    args = parser.parse_args()
    if min(args.widths) < 2 or min(args.depths) < 1 or args.seeds < 1:
        parser.error("widths >= 2, depths >= 1, and seeds >= 1 are required")
    if any(not math.isfinite(lr) or lr <= 0 for lr in args.base_lrs):
        parser.error("base learning rates must be finite and positive")
    if not args.series and (args.series_steps is not None or args.series_order is not None):
        parser.error("--series-steps and --series-order need --series")
    if not args.rotation_coupling and (args.linear_adam or args.gelu):
        parser.error("--linear-adam and --gelu need --rotation-coupling")
    if args.control and not (args.flip_coupling or args.rotation_coupling):
        parser.error("--control needs --flip-coupling or --rotation-coupling")
    grid = args.widths, args.depths, args.seeds
    if args.stream_eps:
        print_stream_eps(*grid, args.stream_eps)
    elif args.flip_coupling:
        print_flip_coupling(*grid, args.base_lrs, args.control)
    elif args.rotation_coupling:
        print_rotation_coupling(*grid, args.base_lrs, args.control or args.linear_adam, args.control or args.gelu)
    elif args.per_block:
        print_per_block(*grid)
    elif args.operator:
        print_operator(*grid)
    elif args.series:
        print_series(*grid, args.base_lrs, *(4 if value is None else value
                                             for value in (args.series_steps, args.series_order)))
    elif args.second_order:
        print_second_order(*grid, args.base_lrs)
    elif args.insertion:
        print_insertions(*grid, args.base_lrs)
    elif args.suffixes:
        print_suffixes(*grid)
    elif args.init_only:
        print_init(*grid)
    else:
        print_measurement(measurement(*grid, args.base_lrs))


if __name__ == "__main__":
    main()
