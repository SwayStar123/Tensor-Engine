"""Structural roles read from a graph: residual streams, their repeated blocks, and the stream side of weights.

Roles are derived from the graph's structure (declared streams and residual ops, which inputs an op's output
carries the coordinates of: `Primitive.carried`), never from names. `GraphModel` repeats each stream's block;
`torch_bridge` uses the stream sides for per-row spheres. Importing it does not import torch.
"""
from __future__ import annotations

from dataclasses import dataclass

from .graph import Graph, Op, Tensor
from .primitives import of


@dataclass(frozen=True)
class ParamRole:
    """A parameter group's name-independent structural key and the groups that multiply its output."""

    role_key: tuple[str, ...]
    gates: tuple[str, ...] = ()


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


def parameter_roles(graph: Graph) -> dict[str, ParamRole]:
    """Derive transfer roles and trainable multiplicative factors from graph structure.

    Keys contain operator geometry, stream side, local primitive junctions, and the
    stream-write or output path reached. Names are used only to identify reported gate
    groups, never to construct a key.
    """
    from .param_geometry import param_geometry

    geometry = param_geometry(graph)
    sides = stream_sides(graph)
    consumers: dict[int, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for index, value in enumerate(op.inputs):
            consumers.setdefault(id(value), []).append((op, index))

    streams = stream_tensors(graph)

    def inferred_write(op: Op) -> bool:
        return of(op).sums_operands and any(skip is not branch and _depends_on(branch, skip)
                                            for skip, branch in ((op.inputs[0], op.inputs[1]),
                                                                 (op.inputs[1], op.inputs[0])))

    writes = [op for op in graph.ops if id(op.output) in streams and
              (of(op).stream_role == "update" or inferred_write(op))]
    write_ids = {id(op) for op in writes}

    def write_operands(op: Op) -> tuple[Tensor, Tensor]:
        if of(op).stream_role == "update":
            return op.inputs[0], op.inputs[1]
        for skip, branch in ((op.inputs[0], op.inputs[1]), (op.inputs[1], op.inputs[0])):
            if skip is not branch and _depends_on(branch, skip):
                return skip, branch
        raise ValueError(f"{op.kind} output {op.output.name!r} has no structural stream skip")

    def write_stream(op: Op) -> Tensor:
        if of(op).stream_role == "update":
            return graph.stream_of(op.output)
        skip, _ = write_operands(op)
        if skip.producer is not None and id(skip.producer) in write_ids:
            return write_stream(skip.producer)
        return skip

    declared_starts = [op.output for op in graph.ops if of(op).stream_role == "start"]
    stream_starts = list(declared_starts)
    for op in writes:
        start = write_stream(op)
        if all(start is not item for item in stream_starts):
            stream_starts.append(start)
    returned = {id(value): index for index, value in enumerate(graph.return_inputs)}

    def powers(value) -> str:
        return ",".join(f"{axis}^{power}" for axis, power in value.powers) or "1"

    def upstream_params(tensor: Tensor, *, trainable_only: bool = False) -> set[str]:
        found: set[str] = set()
        seen: set[int] = set()
        pending = [tensor]
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if id(value) in streams:
                continue
            if value.producer is not None:
                if value.producer.param is not None:
                    param = value.producer.param
                    if not trainable_only or param.trainable:
                        found.add(param.name)
                    continue
                pending.extend(value.producer.inputs)
        return found

    terminal_ids = set(returned) | {id(op.output) for op in writes}

    def reaches_terminal(tensor: Tensor) -> bool:
        seen, pending = set(), [tensor]
        while pending:
            value = pending.pop()
            if id(value) in terminal_ids:
                return True
            if id(value) in seen:
                continue
            seen.add(id(value))
            pending.extend(op.output for op, _ in consumers.get(id(value), ()))
        return False

    def stream_identity(stream: Tensor) -> str:
        """A stream-local identity from its connectivity to other streams and graph outputs."""
        ancestors = tuple(sorted(stream_identity(other) for other in stream_starts
                                 if other is not stream and _depends_on(stream, other)))
        outputs = tuple(index for index, value in enumerate(graph.return_inputs)
                        if _depends_on(value, stream))
        return f"ancestors:{'|'.join(ancestors) or '-'};outputs:{','.join(map(str, outputs)) or '-'}"

    branch_signatures: dict[int, str] = {}

    def branch_signature(tensor: Tensor, active: set[int] | None = None) -> str:
        active = set() if active is None else active
        if id(tensor) in active:
            producer = "input" if tensor.producer is None else tensor.producer.kind
            raise ValueError(f"structural role cycle at {producer} output {tensor.name!r}")
        if id(tensor) in branch_signatures:
            return branch_signatures[id(tensor)]
        if id(tensor) in streams:
            return "stream"
        if tensor.producer is None:
            return f"input:{tensor.encoding}"
        op = tensor.producer
        if op.param is not None:
            return "parameter"
        active = active | {id(tensor)}
        parts = []
        for index, value in enumerate(op.inputs):
            child = branch_signature(value, active)
            label = of(op).role_path(op, index)
            parts.append(child if label is None else f"{label}({child})")
        branch_signatures[id(tensor)] = "+".join(parts)
        return branch_signatures[id(tensor)]

    write_destinations = {
        id(op): (stream_identity(write_stream(op)), branch_signature(write_operands(op)[1])) for op in writes
    }

    def destinations(tensor: Tensor) -> tuple[str, ...]:
        found: set[str] = set()
        completed: set[tuple[int, tuple[str, ...]]] = set()

        def visit(value: Tensor, path: tuple[str, ...], active: set[int]) -> None:
            state = (id(value), path)
            if state in completed:
                return
            if id(value) in active:
                producer = "input" if value.producer is None else value.producer.kind
                raise ValueError(f"structural role cycle at {producer} output {value.name!r}")
            active = active | {id(value)}
            if value.producer is not None and id(value.producer) in write_destinations:
                identity, branch = write_destinations[id(value.producer)]
                found.add(f"stream:{identity}:write:{branch}:" + "/".join(path))
                completed.add(state)
                return
            if id(value) in returned:
                found.add(f"output:{returned[id(value)]}:" + "/".join(path))
                completed.add(state)
                return
            for op, input_index in consumers.get(id(value), ()):
                label = None if id(op) in write_destinations else of(op).role_path(op, input_index)
                visit(op.output, path if label is None else path + (label,), active)
            completed.add(state)

        visit(tensor, (), set())
        return tuple(sorted(found))

    gates: dict[str, set[str]] = {name: set() for name in graph.params}
    for op in graph.ops:
        if not reaches_terminal(op.output):
            continue
        for value_index, factor_index in of(op).multiplicative_inputs(op):
            values = upstream_params(op.inputs[value_index])
            factors = upstream_params(op.inputs[factor_index], trainable_only=True)
            for name in values:
                gates[name].update(factors - {name})

    uses: dict[str, list[Op]] = {name: [] for name in graph.params}
    for op in graph.ops:
        if op.param is not None:
            uses[op.param.name].append(op)

    result = {}
    for name, param in graph.params.items():
        g = geometry[name]
        param_uses = uses[name]
        paths = tuple(sorted({path for op in param_uses for path in destinations(op.output)}))
        reads_encoded = any(t.producer is None and t.encoding in ("one_hot", "position_index")
                            for op in param_uses for t in op.inputs)
        position = "input" if reads_encoded else "output" if paths and all(p.startswith("output:") for p in paths) \
            else "hidden"
        if position == "input":
            paths = ()
        key = (f"position:{position}", f"side:{sides.get(name, 'none')}",
               f"fan_in:{powers(g.fan_in)}", f"fan_out:{powers(g.fan_out)}",
               f"vector:{str(g.vector).lower()}", f"group:{powers(param.group)}", *paths)
        result[name] = ParamRole(key, tuple(sorted(gates[name])))
    return result
