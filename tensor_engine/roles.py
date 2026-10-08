"""Structural roles read from a graph: residual streams, their repeated blocks, and the stream side of weights.

Roles are derived from the graph's structure (declared streams and residual ops, which inputs an op's output
carries the coordinates of: `Primitive.carried`), never from names. `GraphModel` repeats each stream's block;
`torch_bridge` uses the stream sides for per-row spheres. Importing it does not import torch.
"""
from __future__ import annotations

from dataclasses import dataclass

from .graph import Graph, Op, Tensor
from .primitives import of


def carried(op: Op) -> tuple:
    """The inputs whose feature coordinates ``op``'s output carries (`Primitive.carried`)."""
    return of(op).carried(op)


@dataclass
class Block:
    """A stream's representative block, repeated L times: its ops (those after the stream starts, up to its last
    residual op, that depend on the stream or feed one that does) and the tensor the next block reads as the
    stream."""
    stream: Tensor          # the stream-start tensor
    ops: list[Op]
    output: Tensor          # the output of the block's last residual op
    residuals: int          # residual ops per block


def blocks(graph: Graph) -> dict[str, Block]:
    """For each declared stream (by its stream tensor's name), its representative block: the ops between the stream's
    start and its last update that depend on the stream, and those between them that feed such an op (a per-layer
    computation that does not read the stream, e.g. a block's own projection of a conditioning vector or of an
    encoder's output computed before the stream: written inside the block, it is repeated with its own parameters).
    A tensor computed before the stream starts is computed once and read by every block."""
    out = {}
    for start in [op for op in graph.ops if of(op).stream_role == "start"]:
        name = start.output.name
        residuals = [op for op in graph.ops if of(op).stream_role == "update" and graph.stream_of(op.output) is start.output]
        if not residuals:
            continue                    # a stream nothing updates has no repeated block
        first, last = graph.ops.index(start), graph.ops.index(residuals[-1])
        span = graph.ops[first + 1:last + 1]
        depends = {start.output}
        needed: set[int] = set()
        for op in span:
            if any(t in depends for t in op.inputs):
                depends.add(op.output)
                needed.add(id(op))
        produced = {id(op.output): op for op in span}
        for op in reversed(span):       # the span's ops feeding the stream's dependents
            if id(op) in needed:
                needed.update(id(produced[id(t)]) for t in op.inputs if id(t) in produced)
        ops = [op for op in span if id(op) in needed]
        updates = [o for o in ops if of(o).stream_role == "update"]
        out[name] = Block(start.output, ops, updates[-1].output, len(updates))
    return out


def depth_tied_streams(graph: Graph) -> list[str]:
    """The streams whose repeated block has the SAME weights at every layer: every parameter used in the block is shared
    across depth (`Graph.tie_depth`), and there is one. The layers' Jacobians then coincide, J_l = J, so what the blocks
    propagate of an upstream change adds coherently (L J v, not sqrt(L) of independent contributions); one weight that is
    independent per layer makes the cross terms <J_l v, J_l' v> vanish in expectation (claims.RESIDUAL_DEPTH_SUMS). A
    parameter read outside the block is one copy read by every layer, so it is the same at every layer by construction
    (not part of the block's ops)."""
    out = []
    for name, block in blocks(graph).items():
        params = {op.param.name for op in block.ops if op.param is not None}
        if params and params <= graph.depth_tied:
            out.append(name)
    return out


def depth_tied_residuals(graph: Graph) -> list[str]:
    """The output names of the residual ops of every depth-tied stream (`depth_tied_streams`): the ops that sum the layers'
    branches, whose forward sum, propagated changes and tied weights' gradients are coherent over depth."""
    tied = depth_tied_streams(graph)
    return [op.output.name for name, block in blocks(graph).items() if name in tied for op in block.ops
            if of(op).stream_role == "update"]


def tied_params(graph: Graph) -> dict[str, str]:
    """Parameter name -> its stream, for the weights used in the block of a depth-tied stream."""
    tied = depth_tied_streams(graph)
    return {op.param.name: name for name, block in blocks(graph).items() if name in tied for op in block.ops
            if op.param is not None}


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
    a stream op (`Primitive.stream_role`), or of an op summing its operands (add, lerp: ``x + f(x)``) one of whose
    operands is used to compute the other (the skip; the other is the branch written into the stream)."""
    out: set[int] = set()
    for op in graph.ops:
        if of(op).stream_role is not None:
            out |= {id(op.inputs[0]), id(op.output)}
        elif of(op).sums_operands:
            a, b = op.inputs
            for skip, branch in ((a, b), (b, a)):
                if skip is not branch and _depends_on(branch, skip):
                    out |= {id(skip), id(op.output)}
    return out


def stream_sides(graph: Graph) -> dict[str, str]:
    """For each weight matrix, which of its vectors run along the residual stream: "in" (fan-in vectors)
    for a weight that reads the stream, "out" (fan-out vectors) for one that writes it. The engine interprets nGPT embedding-axis normalization as normalising
    these (the fan-in of W_q / W_up / the head, the fan-out of W_o / W_down / the input embedding), so
    they are a per-row sphere's side.

    Read from the graph's structure, not from dim names (a traced d -> d weight has the same dim on both
    sides): a use reads the stream when its input is a stream tensor (`stream_tensors`) carried through
    coordinate-preserving ops (`Primitive.carried`: norms, gains, reshapes, ...), and writes it when its
    output is carried into a stream tensor. A transposed (tied) use swaps the weight's sides. A weight whose
    uses put the stream on neither side or on both falls back to dims: "out" if its fan-out dims are dims of
    declared streams and its fan-in dims are not, else "in"."""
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
        swap = of(op).param_transposed(op)
        if reaches_stream(op.inputs[0], upstream):
            sides.add("out" if swap else "in")
        if reaches_stream(op.output, downstream):
            sides.add("in" if swap else "out")
    stream_dims = {d for op in graph.ops if of(op).stream_role == "start" for d in op.output.dims}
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
