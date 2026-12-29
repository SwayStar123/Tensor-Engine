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


class Batch:
    """One budget's lazy wire: materialize each trusted input map only once."""

    def __init__(self, graph: Graph):
        self.graph = graph

    @functools.cached_property
    def flags(self) -> tuple[dict[str, bool], dict[str, bool]]:
        """Own-input and downstream flags, including feedback to the next layer."""
        ids = {name: k for k, name in enumerate(self.graph.tensors)}
        if not core.available():
            absent = dict.fromkeys(ids, False)
            return absent, absent
        feedback: dict[str, list[str]] = {}
        roots: dict[str, str] = {}
        for op in self.graph.ops:       # graph order: inherit the stream root without walking back through its updates
            if op.stream_role == "start":
                roots[op.output.name] = op.output.name
            elif op.stream_role == "update":
                root = roots[op.inputs[op.stream_input].name]
                roots[op.output.name] = root
                feedback.setdefault(root, []).append(op.output.name)
        fields = [len(ids), len(self.graph.ops)]
        for op in self.graph.ops:
            ins = [(ids[t.name], int(flag)) for t, flag in zip(op.inputs, own(op), strict=True)]
            ins.extend((ids[name], 1) for name in feedback.get(op.output.name, ()))
            fields.extend((ids[op.output.name], len(ins)))
            fields.extend(k for pair in ins for k in pair)
        answers = _decided(" ".join(["separable.all", *map(str, fields)]))
        if len(answers) != len(ids) + len(self.graph.ops):
            raise core.CoreError("wrong number of separability flags")
        sources = (op.output.name for op in self.graph.ops)
        return dict(zip(sources, answers[len(ids):], strict=True)), dict(zip(ids, answers[:len(ids)], strict=True))


def _never(graph: Graph, start: str) -> bool:
    """Without the core: not separable, the conservative side (the use keeps its query budget)."""
    return False


@core.verified(_never)
def separable(graph: Graph, start: str) -> Passed:
    """Every input reached from start is read at its own token (`Separable.batch_agrees`)."""
    _, downstream = Batch(graph).flags
    return downstream[start]


@functools.lru_cache(maxsize=1 << 10)
def _decided(text: str) -> tuple[bool, ...]:
    """The core's flags in tensor-id order. A refusal is never cached."""
    return tuple(map(core._truth, core.ask(text).split()))
