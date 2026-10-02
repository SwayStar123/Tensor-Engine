"""Structural roles read from a graph: each parameter's role (input / hidden / readout / vector), residual
streams, their repeated blocks, and the stream side of weights.

Roles are derived from the graph's structure (data flow from the inputs and to the loss, declared streams and
residual ops, which inputs an op's output carries the coordinates of: `torch_ops.carried`), never from names or
from which fans grow. Optimizer assignments (`calculus.Assignment`) are keyed by `Role`; `GraphModel` repeats each
stream's block; `torch_bridge` uses the stream sides for per-row spheres. Importing this module does not import
torch (`stream_sides` does, lazily).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .graph import Graph, Op, Tensor


class Role(Enum):
    """A parameter's structural role. A matrix use is an INPUT use if its input is a function of the data alone (no
    parameter upstream, frozen ones included), a READOUT use if no matrix parameter lies between its output and a
    loss input, HIDDEN otherwise. A matrix with several uses takes the first of INPUT, READOUT, HIDDEN among its
    uses' roles: a use at an edge of the network makes it an edge matrix (a tied embedding / head is INPUT, as its
    embedding use reads the data). Vectors (biases, gains, residual steps) are VECTOR."""
    INPUT = "input"
    HIDDEN = "hidden"
    READOUT = "readout"
    VECTOR = "vector"


def structural_roles(graph: Graph) -> dict[str, Role]:
    """Each parameter's `Role`, from the graph's data flow."""
    data_only = {t.name: True for t in graph.tensors.values() if t.producer is None}
    consumers: dict[str, list[Op]] = {}
    for op in graph.ops:
        data_only[op.output.name] = op.param is None and all(data_only[t.name] for t in op.inputs)
        for t in op.inputs:
            consumers.setdefault(t.name, []).append(op)
    # free[t]: t reaches a loss input through ops without a matrix parameter
    losses = {t.name for t in graph.loss_inputs}
    free: dict[str, bool] = {}
    for op in reversed(graph.ops):
        out = op.output.name
        free[out] = out in losses or any(_free_through(c, free) for c in consumers.get(out, ()))
    roles = {}
    for name, p in graph.params.items():
        if not p.is_matrix:
            roles[name] = Role.VECTOR
            continue
        uses = set()
        for op in graph.ops:
            if op.param is p:
                uses.add(Role.INPUT if all(data_only[t.name] for t in op.inputs) else
                         Role.READOUT if free[op.output.name] else Role.HIDDEN)
        roles[name] = next((r for r in (Role.INPUT, Role.READOUT) if r in uses), Role.HIDDEN)
    return roles


def _free_through(op: Op, free: dict[str, bool]) -> bool:
    return not (op.param is not None and op.param.is_matrix) and free[op.output.name]


@dataclass
class Block:
    """A stream's representative block, repeated L times: its ops (those after the stream starts, up to its last
    residual op, that depend on the stream) and the tensor the next block reads as the stream."""
    stream: Tensor          # the stream-start tensor
    ops: list[Op]
    output: Tensor          # the output of the block's last residual op
    residuals: int          # residual ops per block


def blocks(graph: Graph) -> dict[str, Block]:
    """For each declared stream (by its stream tensor's name), its representative block."""
    out = {}
    for start in [op for op in graph.ops if op.kind == "stream"]:
        name = start.output.name
        residuals = [op for op in graph.ops if op.kind == "residual" and op.attrs["stream"] == name]
        first, last = graph.ops.index(start), graph.ops.index(residuals[-1])
        depends = {start.output}
        ops = []
        for op in graph.ops[first + 1:last + 1]:
            if any(t in depends for t in op.inputs):
                depends.add(op.output)
                ops.append(op)
        out[name] = Block(start.output, ops, [o for o in ops if o.kind == "residual"][-1].output,
                          sum(o.kind == "residual" for o in ops))
    return out


def _depends_on(t: Tensor, source: Tensor) -> bool:
    """Whether ``source`` is used to compute ``t``."""
    seen, todo = set(), [t]
    while todo:
        x = todo.pop()
        if x is source:
            return True
        if id(x) not in seen and x.producer is not None:
            seen.add(id(x))
            todo.extend(x.producer.inputs)
    return False


def stream_tensors(graph: Graph) -> set[int]:
    """ids of the residual-stream tensors: the skip input and the output of every residual add, i.e. of
    a declared stream or residual op, or of an add / lerp ``x + f(x)`` one of whose operands is used to
    compute the other (the skip; the other is the branch written into the stream)."""
    out: set[int] = set()
    for op in graph.ops:
        if op.kind in ("stream", "residual"):
            out |= {id(op.inputs[0]), id(op.output)}
        elif op.kind in ("add", "lerp"):
            a, b = op.inputs
            for skip, branch in ((a, b), (b, a)):
                if skip is not branch and _depends_on(branch, skip):
                    out |= {id(skip), id(op.output)}
    return out


def stream_sides(graph: Graph) -> dict[str, str]:
    """For each weight matrix, which of its vectors run along the residual stream: "in" (fan-in vectors)
    for a weight that reads the stream, "out" (fan-out vectors) for one that writes it. nGPT normalises
    these (the fan-in of W_q / W_up / the head, the fan-out of W_o / W_down / the input embedding), so
    they are a per-row sphere's side.

    Read from the graph's structure, not from dim names (a traced d -> d weight has the same dim on both
    sides): a use reads the stream when its input is a stream tensor (`stream_tensors`) carried through
    coordinate-preserving ops (`torch_ops.carried`: norms, gains, reshapes, ...), and writes it when its
    output is carried into a stream tensor. A transposed (tied) use swaps the weight's sides. A weight whose
    uses put the stream on neither side or on both falls back to dims: "out" if its fan-out dims are dims of
    declared streams and its fan-in dims are not, else "in"."""
    from .torch_ops import carried
    streams = stream_tensors(graph)
    consumers: dict[int, list[Op]] = {}
    for op in graph.ops:
        for x in carried(op):
            consumers.setdefault(id(x), []).append(op)

    def reaches_stream(t: Tensor, step) -> bool:
        seen, todo = set(), [t]
        while todo:
            x = todo.pop()
            if id(x) in streams:
                return True
            if id(x) not in seen:
                seen.add(id(x))
                todo.extend(step(x))
        return False

    def upstream(x: Tensor):
        return carried(x.producer) if x.producer is not None else ()

    def downstream(x: Tensor):
        return [op.output for op in consumers.get(id(x), ())]

    found: dict[str, set[str]] = {}
    for op in graph.ops:
        if op.param is None or not op.param.is_matrix:
            continue
        sides = found.setdefault(op.param.name, set())
        swap = bool(op.attrs.get("transpose"))
        if reaches_stream(op.inputs[0], upstream):
            sides.add("out" if swap else "in")
        if reaches_stream(op.output, downstream):
            sides.add("in" if swap else "out")
    stream_dims = {d for op in graph.ops if op.kind == "stream" for d in op.output.dims}
    result = {}
    for name, p in graph.params.items():
        if not p.is_matrix:
            continue
        sides = found.get(name, set())
        if len(sides) == 1:
            result[name] = next(iter(sides))
        else:
            result[name] = "out" if set(p.out_dims) <= stream_dims and not set(p.in_dims) <= stream_dims else "in"
    return result
