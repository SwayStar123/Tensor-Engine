"""First sign steps of a released model's matrices, each stepped alone on the shipped path (`GraphModel` with the
released rules, `param_groups`, `EngineOptimizer`), with the init kernels P300's law reads (input Gram, cotangents), and
null steps: the same group's executed step on inputs drawn to the law's premises at those kernels."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from experiments.release.arms import engine_training
from tensor_engine import ADAM, parameterize
from tensor_engine import validate as V
from tensor_engine.effective_positions import EffectivePositions, from_kernels
from tensor_engine.finite_width import SignAction
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer

ETA = 1e-6      # the measured step's base lr: the change is linear in it


@dataclass(frozen=True)
class Step:
    """One matrix's executed first step at one width and seed: fan-in ``n``, per-unit-base lr ``lr``, input mean square
    ``s``, P_eff read from its init kernels (``kernels``: sample-corrected; ``plug_in``: not), ``change``, the RMS
    change of the matrix's own output per unit base lr, and ``damping``, the largest first-step u = eps / RMS(g_i)
    over its moving output rows i, eps the executed group's (0: an undamped group; the sign limit as u -> 0);
    ``nulls``: `null_step` draws at its kernels."""
    n: int
    lr: float
    s: float
    kernels: EffectivePositions
    plug_in: EffectivePositions
    change: float
    damping: float
    nulls: tuple[Step, ...] = ()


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
                eps: float = DEFAULT_EPS, nulls: int = 0) -> dict[str, Step]:
    """Each matrix in ``names`` stepped alone (`EngineOptimizer` given only its `param_groups` group, base eps
    ``eps``) from one seeded init and batch, built as `validate._model_and_inputs` builds it but with the released
    schedule at the probe's betas and eps, with ``nulls`` `null_step` draws (seeded by ``seed``)."""
    graph = release.traced.graph
    rules = parameterize(release.derivation, ADAM, training=engine_training(release.derivation),
                         base_betas=DEFAULT_BETAS, base_eps=eps)
    ratios = V._ratios_of({"width": ratio})
    torch.default_generator.manual_seed(seed)
    model = GraphModel(graph, release.derivation, rules, Shape(release.traced.base_sizes, ratios, graph.base_depths))
    model = model.double()
    inputs = V.draw_inputs(model, batch, seq)
    masks = V._rng_states()
    _, rec, _ = V._record_pass(graph, model, inputs, batch=batch, seq=seq, data=None)
    ops = {op.param.name: op for op in graph.ops if op.param is not None and op.param.name in names}
    out = {}
    for name in names:
        op = ops[name]
        (x,), (y,) = rec[op.inputs[0].name], rec[op.output.name]
        xs = x.detach().reshape(-1, x.shape[-1])
        n = xs.shape[1]
        gram = (xs @ xs.T / n).numpy()
        cotangents = y.grad.detach().reshape(-1, y.shape[-1]).numpy()
        groups = [g for g in param_groups(model, ETA, eps, optimizer=ADAM, base_betas=DEFAULT_BETAS)
                  if g["name"].rsplit("__", 1)[0] == name]
        stepped = [p for g in groups for p in g["params"]]
        saved = [p.detach().clone() for p in stepped]
        rows = cotangents.T @ xs.numpy()
        damping = _row_damping(max(g.get("eps") or 0.0 for g in groups), torch.cat([p.grad.flatten() for p in stepped]),
                               rows)
        lr = float(rules[name].lr.value(ratios))
        drawn = ()
        if nulls:
            (group,) = groups
            (p,) = group["params"]
            factor = float(p.grad.norm()) / float(np.linalg.norm(rows))
            assert np.allclose(p.grad.reshape(rows.shape).numpy(), factor * rows, rtol=1e-9,
                               atol=1e-12 * float(p.grad.abs().max())), "the executed gradient is not c D'X, (out, in)"
            rng = np.random.default_rng([seed, ratio, len(out)])
            drawn = tuple(null_step(group, factor, gram, cotangents, lr, rng) for _ in range(nulls))
        EngineOptimizer(groups).step()
        V._set_rng_states(masks)
        with torch.no_grad():
            _, after = model(None, record=True, inputs=inputs)
            for p, p0 in zip(stepped, saved):
                p.copy_(p0)
        out[name] = Step(n=n, lr=lr, s=float(gram.diagonal().mean()),
                         kernels=from_kernels(gram, cotangents, coordinates=n), plug_in=from_kernels(gram, cotangents),
                         change=V._rms([V._change(a, b) for a, b in zip(after[op.output.name], rec[op.output.name])])
                         / ETA, damping=damping, nulls=drawn)
    return out


def null_step(group: dict, factor: float, gram: np.ndarray, cotangents: np.ndarray, lr: float, rng) -> Step:
    """The law's premises made exact at an executed step's kernels: n fresh coordinates x_j ~ N(0, ``gram``) (the
    executed sample Gram as population), the same ``cotangents`` D, and the executed ``group``'s own `EngineOptimizer`
    step on a copy of its weight (layout (out, in)) from the gradient ``factor`` D'X; the change is ``factor`` X dW'
    per unit base lr. ``factor`` is the use's forward multiplier (D = dL/dy, so the executed gradient is ``factor`` D'X
    and the output moves by ``factor`` X dW')."""
    (p,) = group["params"]
    m, n = cotangents.shape[1], p.numel() // cotangents.shape[1]
    w, v = np.linalg.eigh(gram)
    x = v * np.sqrt(w.clip(min=0)) @ rng.standard_normal((gram.shape[0], n))
    rows = cotangents.T @ x
    copy = torch.nn.Parameter(p.detach().clone())
    copy.grad = torch.from_numpy(factor * rows).reshape(p.shape)
    EngineOptimizer([{**group, "params": [copy]}]).step()
    change = factor * x @ (copy.detach() - p.detach()).reshape(m, n).T.numpy()
    sample = x @ x.T / n
    return Step(n=n, lr=lr, s=float(sample.diagonal().mean()), kernels=from_kernels(sample, cotangents, coordinates=n),
                plug_in=from_kernels(sample, cotangents), change=float(np.sqrt((change ** 2).mean())) / ETA,
                damping=_row_damping(group.get("eps") or 0.0, copy.grad, rows))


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
