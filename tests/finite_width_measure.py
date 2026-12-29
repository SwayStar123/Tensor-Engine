"""First sign steps of a released model's matrices, each stepped alone on the shipped path (`GraphModel` with the
released rules, `param_groups`, `EngineOptimizer`), with the init kernels the finite-width sign law reads (input Gram,
cotangents), and null steps: the same group's executed step on inputs drawn to the law's premises at those kernels."""
from __future__ import annotations

from dataclasses import dataclass


from tensor_engine.effective_positions import EffectivePositions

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
