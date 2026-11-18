"""Pathwise tangent transport in the shipped alpha = 1/2 normalised-stream transformer (attention and MLP residuals).

The stream state is a (T, d) sequence normalised per token, so it lives on a product of T spheres and each residual
(attention or MLP) is one block whose Jacobian is restricted to the per-token tangent spaces. Suffix norms and nulls
are the MLP probe's (``experiments.normalized_stream_transport``), applied to the 2L residual blocks."""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.sparse.linalg import svds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.half_depth_scores import gain_ops
from experiments.normalized_stream_transport import null_maps, suffix_norms
from experiments.prenorm_depth_alpha import slope_with_se
from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs

D = torch.float64
BASE = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32}
T = 4
CORNERS = ("derived", "unit")
# The derived corner's one issue, the L^-1/2 score read (normalized_stream.md, "The score read").
EXPECTED_ISSUES = {
    "derived": ["degenerate: softmax probs reads its input scores below its own O(1) scale on the ray depth=1: the read "
                "(trained: init scale or change) L^(-1/2) vanishes there"],
    "unit": [],
}
FIXED_DEPTH = 4     # the fixed-step null holds each block's init step at this depth
COLUMNS = ("sup", "sup_length", "suffix_median", "suffix_max", "endpoint", "attn_branch", "mlp_branch", "attn_pre",
           "mlp_pre")


def derive(corner: str = "derived"):
    """The alpha = 1/2 normalised transformer graph and its derivation at the derived Q/K gains or at unit gains (both
    derived by the engine; normalized_stream.md, "The score read"), which must leave exactly
    ``EXPECTED_ISSUES[corner]`` unresolved (`Derivation.unresolved`)."""
    if corner not in CORNERS:
        raise ValueError(f"unknown corner {corner!r}")
    graph = deep_transformer(stream="normalized", branch_scale=Mono.of(depth="-1/2"))
    unit = {op.param.name: Mono.of() for op in gain_ops(graph)} if corner == "unit" else {}
    derivation = derive_for(graph, ADAM, init=unit or None)
    if derivation.unresolved != EXPECTED_ISSUES[corner]:
        raise RuntimeError("; ".join(derivation.unresolved) or "the expected issue is missing")
    return graph, derivation


def build(width: int, depth: int, seed: int, base_lr: float, corner: str = "derived"):
    """``derive(corner)``'s model at d_model ``width`` (heads grow with it), its Adam groups, one sequence of T random
    tokens and random targets."""
    graph, derivation = derive(corner)
    shape = Shape(BASE, {"width": width / BASE["d_model"], "depth": float(depth)}, {"stream": 1})
    torch.manual_seed(seed)
    adam = ADAM.with_base(ADAM.base.betas, BASE_EPS)
    model = GraphModel(graph, derivation, parameterize(derivation, adam), shape).to(D)
    inputs = {k: v.to(D) if v.is_floating_point() else v for k, v in _inputs(graph, shape, 1, T).items()}
    targets = torch.randint(0, BASE["vocab"], (1, T))
    return model, inputs, targets, param_groups(model, base_lr, optimizer=adam)


def residuals(model) -> list:
    """The block's residual ops in order; residual i maps ``residual_inputs(model)[i]`` to its output."""
    block, = model.blocks.values()
    return [op for op in block.ops if op.kind == "residual"]


def residual_inputs(model) -> list:
    return [op.inputs[0] for op in residuals(model)]


def segment(model, index: int, layer: int):
    """Residual ``index`` of ``layer`` as a function of its stream input alone (a missing input raises)."""
    block, = model.blocks.values()
    ops = block.ops
    stops = [ops.index(op) for op in residuals(model)]
    start = 0 if index == 0 else stops[index - 1] + 1
    source = residual_inputs(model)[index]

    def run(state):
        values = {source: state}
        for op in ops[start:stops[index] + 1]:
            model._run(op, values, layer, None)
        return values[ops[stops[index]].output]

    return run


def token_tangent(state: torch.Tensor) -> torch.Tensor:
    """Projection onto the tangent space of the product of per-token spheres at ``state`` (..., T, d), flattened."""
    units = state.reshape(-1, state.shape[-1])
    units = units / units.norm(dim=1, keepdim=True)
    return torch.eye(units.numel(), dtype=units.dtype) - torch.block_diag(*(torch.outer(u, u) for u in units))


def stream_states(model, inputs):
    """h_0 and every residual output, in order, from one recorded shipped forward."""
    block, = model.blocks.values()
    _, recorded = model(None, inputs=inputs, record=True)
    names = [op.output.name for op in residuals(model)]
    states = [recorded[block.stream.name][0]]
    states += [recorded[name][layer] for layer in range(len(recorded[names[0]])) for name in names]
    return states, recorded


def block_jacobian(run, state: torch.Tensor) -> torch.Tensor:
    """d run(state) / d state, flattened, for a single sequence (1, T, d): one JVP over a batch of copies of the
    sequence, one basis tangent each (sequences in a batch do not interact)."""
    count = state.numel()
    copies = state.expand(count, *state.shape[1:]).clone()
    basis = torch.eye(count, dtype=state.dtype).reshape(copies.shape)
    _, columns = torch.func.jvp(run, (copies,), (basis,))
    return columns.reshape(count, -1).T.detach()


def block_tangent_jacobians(model, states):
    """Every residual block's Jacobian, restricted to the per-token stream tangent spaces."""
    count = len(residuals(model))
    matrices = []
    for position, (left, right) in enumerate(zip(states[:-1], states[1:], strict=True)):
        jacobian = block_jacobian(segment(model, position % count, position // count), left)
        matrices.append(token_tangent(right) @ jacobian @ token_tangent(left))
    return matrices


def spectral_norm(matrix: torch.Tensor) -> float:
    """Largest singular value by Lanczos (ARPACK at machine-precision tolerance): ~10x cheaper than a full SVD here."""
    return float(svds(matrix.numpy(), k=1, return_singular_vectors=False, tol=0)[0])


def interval_sup(jacobians) -> tuple[float, int]:
    """max over intervals l < m of ||A_(m-1) ... A_l||_op, and the attaining interval's length."""
    best, length = -1.0, 0
    for start in range(len(jacobians)):
        product = torch.eye(jacobians[0].shape[0], dtype=jacobians[0].dtype)
        for stop in range(start, len(jacobians)):
            product = jacobians[stop] @ product
            norm = spectral_norm(product)
            if norm > best:
                best, length = norm, stop - start + 1
    return best, length


def _token_rms(x: torch.Tensor) -> torch.Tensor:
    return x.detach().reshape(-1, x.shape[-1]).square().mean(1).sqrt()


def branch_and_pre_rms(model, states, recorded):
    """Per residual kind: min over layers and tokens of the raw branch RMS and of the pre-normalisation RMS
    x + factor * step * (branch_norm - x)."""
    count = len(residuals(model))
    branch, pre = [], []
    for index, op in enumerate(residuals(model)):
        norm = op.inputs[1].producer
        assert norm.kind == "norm", norm.kind
        raw, normed = recorded[norm.inputs[0].name], recorded[op.inputs[1].name]
        branch.append(min(float(_token_rms(value).min()) for value in raw))
        sums = []
        for layer in range(len(raw)):
            x = states[layer * count + index]
            sums.append(x + model.factor(op) * model.used_parameter(op, layer) * (normed[layer] - x))
        pre.append(min(float(_token_rms(value).min()) for value in sums))
    return branch, pre


def measure(model, inputs, intervals: bool):
    """``COLUMNS`` at the model's current parameters (the all-interval columns NaN unless ``intervals``)."""
    with torch.no_grad():
        states, recorded = stream_states(model, inputs)
        jacobians = block_tangent_jacobians(model, states)
        branch, pre = branch_and_pre_rms(model, states, recorded)
    suffixes = suffix_norms(jacobians)
    sup = interval_sup(jacobians) if intervals else (math.nan, math.nan)
    return (*sup, float(np.median(suffixes)), max(suffixes), suffixes[0], *branch, *pre)


def block_steps(width: int, depth: int) -> list[float]:
    """Each residual's init step c = factor x step parameter (constant over channels at init; raises otherwise)."""
    model, *_ = build(width, depth, 0, 0.0)
    steps = []
    for op in residuals(model):
        step = model.factor(op) * model.used_parameter(op, 0).detach()
        if not torch.all(step == step.flatten()[0]):
            raise ValueError(f"{op.output.name}: init step varies over channels, a scalar null does not apply")
        steps.append(float(step.flatten()[0]))
    return steps


def null_measure(width: int, depth: int, seed: int, kind: str, intervals: bool):
    """The MLP probe's null on R^(T(d-1)) with the 2L residual blocks in order, each at its own residual's init step
    c (``ginibre``), or held at its value at L = ``FIXED_DEPTH`` (``fixed_step``, the alpha = 0 positive control);
    (sup or NaN, max suffix, endpoint)."""
    tangent = T * (width - 1) + 1
    steps = block_steps(width, depth if kind == "ginibre" else FIXED_DEPTH)
    draws = [null_maps(tangent, depth, len(steps) * seed + k, kind, step=c) for k, c in enumerate(steps)]
    maps = [m for layer in zip(*draws, strict=True) for m in layer]
    suffixes = suffix_norms(maps)
    return (interval_sup(maps)[0] if intervals else math.nan), max(suffixes), suffixes[0]


def run_case(width: int, depth: int, seed: int, base_lr: float, steps: int, intervals: bool, corner: str):
    """``COLUMNS`` at init and after each of ``steps`` Adam steps on the shipped path."""
    model, inputs, targets, groups = build(width, depth, seed, base_lr, corner)
    optimizer = EngineOptimizer(groups)
    rows = [measure(model, inputs, intervals)]
    for _ in range(steps):
        logits, _ = model(None, inputs=inputs)
        optimizer.zero_grad()
        loss_fn(logits, targets).backward()
        optimizer.step()
        rows.append(measure(model, inputs, intervals))
    return rows


def _read(path: str) -> list[dict]:
    with open(path) as handle:
        header = handle.readline().split()
        return [dict(zip(header, map(float, line.split()), strict=True)) for line in handle]


def summarise(paths: list[str], min_depth: int = 0) -> None:
    """Mean +- sd over seeds per cell, and log-log slopes in L (SE over every (L, seed) row) of each printed file,
    on depths >= ``min_depth``."""
    for path in paths:
        rows = [row for row in _read(path) if row["depth"] >= min_depth]
        keys = [k for k in rows[0] if k not in {"depth", "seed"}]
        cells = [k for k in keys if k in {"width", "lr", "step"}]
        values = [k for k in keys if k not in cells]
        print(path)
        for cell in sorted({tuple(row[k] for k in cells) for row in rows}):
            chosen = [row for row in rows if tuple(row[k] for k in cells) == cell]
            for depth in sorted({row["depth"] for row in chosen}):
                block = np.array([[row[k] for k in values] for row in chosen if row["depth"] == depth])
                print(*(f"{v:g}" for v in cell), int(depth), " ".join(
                    f"{k}={m:.3f}±{d:.3f}" for k, m, d in zip(values, block.mean(0), block.std(0, ddof=1),
                                                             strict=True)))
            fits = []
            for k in values:
                usable = [row for row in chosen if math.isfinite(row[k]) and row[k] > 0]
                if len({row["depth"] for row in usable}) >= 3:
                    slope, se = slope_with_se([row["depth"] for row in usable], [row[k] for row in usable])
                    fits.append(f"{k}={slope:+.3f}±{se:.3f}")
            print(*(f"{v:g}" for v in cell), "slope", " ".join(fits))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--depths", type=int, nargs="+", default=[4, 16, 64])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--base-lrs", type=float, nargs="+", default=[0.01, 0.1])
    parser.add_argument("--corner", choices=CORNERS, default="derived")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--max-interval-depth", type=int, default=64,
                        help="all-interval sup only up to this L (O(L^2) norms); suffixes at every L")
    parser.add_argument("--nulls", action="store_true", help="the ginibre and fixed_step nulls instead")
    parser.add_argument("--summarise", nargs="+", metavar="FILE", help="tables and slopes of printed runs")
    parser.add_argument("--min-depth", type=int, default=0, help="with --summarise: only depths >= this")
    args = parser.parse_args()
    if args.summarise:
        summarise(args.summarise, args.min_depth)
        return
    torch.set_num_threads(2)
    if args.nulls:
        print("width depth seed ginibre_sup ginibre_suffix ginibre_endpoint fixed_sup fixed_suffix fixed_endpoint")
        for width, depth, seed in itertools.product(args.widths, args.depths, args.seeds):
            intervals = depth <= args.max_interval_depth
            values = [v for kind in ("ginibre", "fixed_step") for v in null_measure(width, depth, seed, kind, intervals)]
            print(width, depth, seed, " ".join(f"{v:.6g}" for v in values), flush=True)
        return
    print("width depth lr seed step " + " ".join(COLUMNS))
    for width, depth, base_lr, seed in itertools.product(args.widths, args.depths, args.base_lrs, args.seeds):
        for step, row in enumerate(run_case(width, depth, seed, base_lr, args.steps,
                                            depth <= args.max_interval_depth, args.corner)):
            print(width, depth, base_lr, seed, step, " ".join(f"{v:.6g}" for v in row), flush=True)


if __name__ == "__main__":
    main()
