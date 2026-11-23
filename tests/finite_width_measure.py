"""First sign steps of a released model's matrices, each stepped alone on the shipped path (`GraphModel` with the
released rules, `param_groups`, `EngineOptimizer`), with the init kernels P300's law reads (input Gram, cotangents)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from tensor_engine import ADAM
from tensor_engine import validate as V
from tensor_engine.assumptions import Stated
from tensor_engine.effective_positions import EffectivePositions, from_kernels
from tensor_engine.finite_width import SignAction
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer

ETA = 1e-6      # the measured step's base lr: the change is linear in it


@dataclass(frozen=True)
class Step:
    """One matrix's executed first step at one width and seed: fan-in ``n``, per-unit-base lr ``lr``, input mean square
    ``s``, P_eff read from its init kernels (``kernels``: `sample_corrected`; ``plug_in``: not), ``change``, the RMS
    change of the matrix's own output per unit base lr, and ``damping``, the largest first-step u = eps / RMS(g_i)
    over its moving output rows i, eps the executed group's (0: an undamped group; the sign limit as u -> 0)."""
    n: int
    lr: float
    s: float
    kernels: EffectivePositions
    plug_in: EffectivePositions
    change: float
    damping: float


def law_change(step: Step, positions: EffectivePositions | None = None) -> float:
    """P300 (8) as the engine evaluates it (`finite_width.SignAction`, sign limit): lr(n) A(n), at the step's
    ``kernels`` unless ``positions`` is given."""
    return step.lr * math.sqrt(SignAction(positions or step.kernels).action_sq(step.n, step.s))


def normed_input_matrices(graph) -> list[str]:
    """The stepped matrices reading a norm's output, but not producing a loss input (the head)."""
    heads = {t.name for t in graph.loss_inputs}
    return [op.param.name for op in graph.ops
            if op.kind == "linear" and op.param is not None and op.param.trainable and op.output.name not in heads
            and _producer_kind(op.inputs[0]) == "norm"]


def lookup_matrices(graph) -> list[str]:
    """The normed-input matrices whose norm reads a lookup of the graph's ids: their input is a function of the id."""
    def reads_ids(op):
        norm = op.inputs[0].producer
        lookup = norm.inputs[0].producer
        return lookup is not None and all(t.producer is None for t in lookup.inputs)
    ops = {op.param.name: op for op in graph.ops if op.param is not None}
    return [name for name in normed_input_matrices(graph) if reads_ids(ops[name])]


def _producer_kind(tensor) -> str | None:
    return None if tensor.producer is None else tensor.producer.kind


def first_steps(release, ratio: int, seed: int, names: list[str], *, batch: int, seq: int,
                eps: float = DEFAULT_EPS) -> dict[str, Step]:
    """Each matrix in ``names`` stepped alone (`EngineOptimizer` given only its `param_groups` group, base eps
    ``eps``) from one seeded init and batch, built as `validate._model_and_inputs` builds it but with the released
    rules."""
    graph, rules = release.traced.graph, release.rules
    model, ratios, inputs, masks, rec = _recorded(release, ratio, seed, batch, seq)
    ops = {op.param.name: op for op in graph.ops if op.param is not None and op.param.name in names}
    out = {}
    for name in names:
        op = ops[name]
        (x,), (y,) = rec[op.inputs[0].name], rec[op.output.name]
        xs = x.detach().reshape(-1, x.shape[-1])
        n = xs.shape[1]
        gram = (xs @ xs.T / n).numpy()
        cotangents = y.grad.detach().reshape(-1, y.shape[-1]).numpy()
        groups = _groups(model, name, eps)
        stepped = [p for g in groups for p in g["params"]]
        saved = [p.detach().clone() for p in stepped]
        damping = _row_damping(max(g.get("eps") or 0.0 for g in groups), torch.cat([p.grad.flatten() for p in stepped]),
                               cotangents.T @ xs.numpy())
        EngineOptimizer(groups).step()
        V._set_rng_states(masks)
        with torch.no_grad():
            _, after = model(None, record=True, inputs=inputs)
            for p, p0 in zip(stepped, saved):
                p.copy_(p0)
        out[name] = Step(n=n, lr=float(rules[name].lr.value(ratios)), s=float(gram.diagonal().mean()),
                         kernels=sample_corrected(gram, cotangents, n), plug_in=from_kernels(gram, cotangents),
                         change=V._rms([V._change(a, b) for a, b in zip(after[op.output.name], rec[op.output.name])])
                         / ETA, damping=damping)
    return out


def sample_corrected(gram, cotangents, n: int) -> EffectivePositions:
    """`from_kernels` on ``gram``, the sample Gram of ``n`` Gaussian coordinates, its 1/n self term removed: one draw's
    estimate (error None), the ratio's bias from the sample trace in the denominator kept; refused at its 1/n floor."""
    plug = from_kernels(gram, cotangents)
    # E[d'S^2 d / d'S d | d, tr S] = (1 - 1/n) d'Sigma^2 d / d'Sigma d + tr Sigma / n for S = x x^T / n, x Gaussian
    corrected = (plug.inverse - 1 / n) / (1 - 1 / n)
    if corrected <= 0:
        raise ValueError(f"plug-in 1/P_eff {plug.inverse:.6g} at or below its 1/n floor {1 / n:.6g}")
    return replace(plug, inverse=corrected, error=None, stated=(*plug.stated, Stated(
        "sample Gram", f"S the sample Gram of n = {n} Gaussian coordinates, its 1/n self term removed in expectation")))


def still_matrices(release, names: list[str], *, batch: int, seq: int) -> list[str]:
    """The matrices in ``names`` whose executed gradient is exactly zero (seed 0's init and batch, base width)."""
    model, *_ = _recorded(release, 1, 0, batch, seq)
    return [name for name in names if not any(p.grad.any() for g in _groups(model, name, DEFAULT_EPS)
                                              for p in g["params"])]


def _recorded(release, ratio, seed, batch, seq):
    """(model, ratios, inputs, mask states, recorded pass with gradients) at one seeded init and batch."""
    graph = release.traced.graph
    ratios = V._ratios_of({"width": ratio})
    torch.default_generator.manual_seed(seed)
    model = GraphModel(graph, release.derivation, release.rules,
                       Shape(release.traced.base_sizes, ratios, graph.base_depths)).double()
    inputs = V.draw_inputs(model, batch, seq)
    masks = V._rng_states()
    _, rec, _ = V._record_pass(graph, model, inputs, batch=batch, seq=seq, data=None)
    return model, ratios, inputs, masks, rec


def _groups(model, name, eps):
    return [g for g in param_groups(model, ETA, eps, optimizer=ADAM, base_betas=DEFAULT_BETAS)
            if g["name"].rsplit("__", 1)[0] == name]


def _row_damping(eps: float, grad: torch.Tensor, rows: np.ndarray) -> float:
    """The largest u = eps / RMS over the moving output rows of the executed gradient ``grad``, which is c ``rows``
    (cotangents' x inputs, one row per output unit) up to layout: checked entrywise, c from the Frobenius norms."""
    g = np.sort(np.abs(grad.detach().numpy().ravel()))
    scale = math.sqrt(float((g ** 2).sum()) / float((rows ** 2).sum()))
    if not np.allclose(g, scale * np.sort(np.abs(rows.flatten())), rtol=1e-9, atol=1e-12 * g.max()):
        raise AssertionError("the executed gradient is not a multiple of the cotangents' outer product with the inputs")
    rms = scale * np.sqrt((rows ** 2).mean(1))
    return float(eps / rms[rms > 0].min())


def paired_slopes(steps: dict, ratios: tuple[int, ...], measured, predicted) -> np.ndarray:
    """Per seed, the least-squares log-log slope over the width ``ratios`` of ``measured`` minus that of ``predicted``
    (``steps[ratio][seed]`` -> `Step`; both readings map a `Step` to a positive value)."""
    x = np.log(np.asarray(ratios, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    seeds = sorted(steps[ratios[0]])
    return np.array([sum(wi * (math.log(measured(steps[q][s])) - math.log(predicted(steps[q][s])))
                         for wi, q in zip(w, ratios)) for s in seeds])
