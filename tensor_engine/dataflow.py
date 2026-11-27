"""One dataflow driver, each analysis a domain (P0.14 stage 2): a forward pass over ``graph.ops`` (inputs first) or a
backward one (readers first), the per-op transfer the domain's, memoised per derivation scope (`rule_memo.once`). The
driver holds no analysis knowledge: a domain is its transfer, its sources' values and how a tensor's readers combine."""
from __future__ import annotations

from typing import Callable

from .graph import Graph, Op, Tensor


def forward(graph: Graph, name: str, source: Callable[[Tensor], object],
            transfer: Callable[[Op, list], object]) -> dict[Tensor, object]:
    """Per tensor, its value: a graph input's ``source(t)``, an op's output ``transfer(op, its inputs' values)``
    (``name`` keys the memo: one name, one domain's transfer)."""
    from .rule_memo import once

    def compute():
        value = {t: source(t) for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            value[op.output] = transfer(op, [value[x] for x in op.inputs])
        return value
    return once(("dataflow forward", name, graph), graph, compute)


def backward(graph: Graph, name: str, seeds: dict[Tensor, object], pull: Callable[[Op, object], list],
             combine: Callable[[object, object], object], bottom, cut=frozenset()) -> tuple[dict, dict]:
    """(per tensor, its value combined over its readers' edges and ``seeds``; per edge (id(op), input index), the value
    ``pull(op, its output's value)`` sends it). A tensor nothing reads holds ``bottom``; a ``cut`` edge sends
    nothing. ``name`` keys the memo: one name, one domain's transfer."""
    from .rule_memo import once

    def compute():
        value = {t: seeds.get(t, bottom) for t in graph.tensors.values()}
        edge = {}
        for op in reversed(graph.ops):
            for i, sent in enumerate(pull(op, value[op.output])):
                edge[(id(op), i)] = sent
                if (id(op), i) not in cut:
                    value[op.inputs[i]] = combine(value[op.inputs[i]], sent)
        return value, edge
    return once(("dataflow backward", name, graph, cut), graph, compute)
