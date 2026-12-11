"""Token separability downstream of a tensor (`Core/Separable.lean`): whether every op the tensor reaches reads each
reached input at its output's own token, so each token's loss term reads the tensor at that token only."""
from __future__ import annotations

import functools

from . import core
from .checks import Passed
from .graph import Graph, Op
from .primitives import of
from .primitives.base import couples_slots


def own(op: Op) -> list[bool]:
    """Per input, whether ``op`` reads it at its output's own token: identity on the position and key axes
    (`Primitive.index_map`), not through other ops, and no batch or position statistic (`couples_slots`)."""
    statistic = couples_slots(op)
    return [m.kind == "identity" and m.keys == "identity" and not m.through and not statistic
            for m in of(op).index_map(op).inputs]


def _never(graph: Graph, start: str) -> bool:
    """Without the core: not separable, the conservative side (the use keeps its query budget)."""
    return False


@core.verified(_never)
def separable(graph: Graph, start: str) -> Passed:
    """Whether the ops downstream of tensor ``start`` read it token by token (`Core/Separable.lean`, `run_agrees`; a
    fire: some op reads a reached input off its own token): each op's inputs flagged by `own`, and each residual
    stream's start reading its updates' outputs at their own tokens (the next block's stream: its feedback edges)."""
    ids = {name: k for k, name in enumerate(graph.tensors)}
    feedback: dict[str, list[str]] = {}
    for op in graph.ops:
        if of(op).stream_role == "update":
            feedback.setdefault(Graph.stream_of(op.output).name, []).append(op.output.name)
    ops = []
    for op in graph.ops:
        ins = [(ids[t.name], int(flag)) for t, flag in zip(op.inputs, own(op), strict=True)]
        ins += [(ids[name], 1) for name in feedback.get(op.output.name, ())]
        ops.append([ids[op.output.name], len(ins), *(k for pair in ins for k in pair)])
    fields = [ids[start], len(ops), *(k for o in ops for k in o)]
    return _decided(" ".join(["separable", *map(str, fields)]))


@functools.lru_cache(maxsize=1 << 10)
def _decided(text: str) -> bool:
    """The core's verdict on a `separable` request; a refusal raises and is not cached."""
    status, _, answer = core.request(text).partition(" ")
    if status != "ok":
        raise core.CoreError(f"separable: {answer}")
    return core._truth(answer)
