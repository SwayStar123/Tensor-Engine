"""Forward-before-transpose chronology at init (P51 Theorem 1A, claims.TRANSPOSE_EVENT_PROGRAM), decided per source.

A source is an iid Gaussian draw (`measurable.Facts.draws`; another init law states its own limits, `init_law.stated`)
read only by counted matrix-vector uses (`Primitive.matrix_use`); its uses are the forward ones and their live
reverse-pass transposes, oriented by whichever kind comes first. Certified: sources such that, jointly,
(b) every forward-type use precedes every transposed-type one in the forward, loss and reverse pass (a repeated block's
output feeds its stream), and (d) on every scaling axis, of which there is one at least, rho = rows / cols does not grow
and each use's vector count (max(uses x sequence, P_eff), x a depth-tied source's layers) grows slower than cols.
The theorem bounds each transposed vector W^T g, not sums of them. `ordered` identifies uses read per vector, with
no window fold or later sum (`_summed`). Every stored parameter gradient sums batch/positions, so the derivation
retains random backward independence even at init. These standalone certificates do not discharge its assumptions.
The finite-width band requires exact source multiplicities and the explicit GenX bridge premise
(`assumptions.TRANSPOSE_PROGRAM_BRIDGE`); symbolic member counts and untied repeated blocks refuse it.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod

from .claims import TRANSPOSE_EVENT_PROGRAM
from .exponents import ONE, Mono, Scale
from .graph import Dim, Graph, Op, parameter_axes


@dataclass(frozen=True)
class MatrixUse:
    transposed: bool    # its forward applies the source transposed (W^T x)
    rows: Mono          # the source's rows as stored (a broadcast group's members stacked)
    cols: Mono
    count: Scale        # vectors per position (its hard use count `Graph._parameter_uses`)
    positions: Scale    # its P_eff: vectors per step, at least
    members: tuple[Dim, ...] = ()  # independent matrices per use (empty: one, possibly stacked, matrix)


class UnknownSourceMultiplicity(ValueError):
    """The finite-width union bound lacks an exact count of independent matrices."""


@dataclass(frozen=True)
class Chronology:
    flipped: Mapping[str, bool]     # certified source -> whether its forward-type uses apply it transposed
    uses: Mapping[str, int]         # certified source -> its most uses of one kind (forward- or transposed-type)
    multiplicities: Mapping[str, int | None]  # matrices per certified source; None: no exact execution count
    summed: frozenset[str]          # tensors whose gradient a later sum reads (including stored parameter gradients)

    def band(self, rho: float, vectors: int, delta: float, d: int) -> tuple[float, float] | None:
        """The theorem's band relative to CLT size over these certified sources, at fan-in at least ``d`` and fan
        ratio at most ``rho``, conditional on TRANSPOSE_PROGRAM_BRIDGE, with failure probability ``delta``. ``vectors``
        bounds batch/positions and depth-tied copies per use. None: no sources or outside the theorem's range;
        UnknownSourceMultiplicity: symbolic members or untied layer copies lack an exact execution count."""
        if not self.uses:
            return None
        sources = 0
        for name, count in self.multiplicities.items():
            if count is None:
                raise UnknownSourceMultiplicity(f"{name}: exact Gaussian source multiplicity is unknown")
            sources += count
        counts = tuple(vectors * n for n in self.uses.values())
        return TRANSPOSE_EVENT_PROGRAM.evaluate(rho=rho, counts=counts, sources=sources, delta=delta, d=d)


def ordered(chronology: Chronology, op: Op) -> bool:
    """``op``'s backward to its input (W^T g of a use W x) is a transposed-type use of a certified source, read per
    vector: no window fold, and its W^T g is summed with no other vector on its way up (`analyse`'s ``summed``)."""
    from .primitives import of
    use = of(op).matrix_use(op)
    return (use is not None and chronology.flipped.get(op.param.name) == use.transposed
            and of(op).position_map(op).rows is not None and op.inputs[0].name not in chronology.summed)


@dataclass(frozen=True)
class _Source:
    uses: tuple[tuple[tuple[str, str], bool, Scale], ...]    # (node, applies it transposed, vectors per pass)
    rows: Mono
    cols: Mono
    multiplicity: int | None


def analyse(graph: Graph, gradients: Mapping[str, frozenset[int]]) -> Chronology:
    """The certified sources of ``graph`` (module docstring); ``gradients``: each op's (by output name) inputs its
    gradient reaches (`provenance.backward_reads`)."""
    from .roles import blocks
    repeated = blocks(graph).values()
    edges, backward = _dataflow(graph, gradients, repeated)
    sources = _sources(graph, backward)
    axes = graph.scaling_axes
    flipped = {}
    for name, source in sources.items():        # an orientation the source passes alone, the stored one first
        own = [count for _, _, count in source.uses]
        flip = next((flip for flip in (False, True) if _passes(source, flip, own, edges, axes)), None)
        if flip is not None:
            flipped[name] = flip
    while True:                                 # every certified ordering and use count at once
        caps = [count for name in flipped for _, _, count in sources[name].uses]
        joint = {node: set(out) for node, out in edges.items()}
        for name, flip in flipped.items():
            forward, transposed = _split(sources[name], flip)
            for node in forward:
                joint.setdefault(node, set()).update(transposed)
        kept = {name: flip for name, flip in flipped.items() if _passes(sources[name], flip, caps, joint, axes)}
        if kept == flipped:
            break
        flipped = kept
    uses = {name: max(map(len, _split(sources[name], flip))) for name, flip in flipped.items()}
    nodes = {*edges, *(node for out in edges.values() for node in out)}
    live = {name for kind, name in nodes if kind == "g"}
    return Chronology(flipped, uses, {name: sources[name].multiplicity for name in flipped},
                      _summed(graph, gradients, repeated, live))


def _summed(graph: Graph, gradients: Mapping[str, frozenset[int]], repeated, live: set[str]) -> frozenset[str]:
    """The tensors whose gradient sums several vectors, and those downstream of them along ops passing gradient: a
    gradient fan-in (two consumers, one op reading a tensor twice, a repeated block's loop), a stored parameter
    gradient (the output gradients `Primitive.param_activation` multiplies and sums over batch/positions, also across
    shared or depth-tied uses), copies (`Primitive.backward_copies`), a position read (unless elementwise: a mix, a
    fold, a gather that may repeat), or coordinates summed into a parameter's gradient (`_contracts`). ``live``: the
    tensors whose gradient is computed. The theorem bounds each transposed vector, not sums of them; P51 4.5
    (claims.TRANSPOSE_SUM_PROGRAM) bounds a fan-in of distinct matrices but no guard reads it yet."""
    from .primitives import of
    contributions: dict[str, int] = {}
    for name in [t.name for t in graph.loss_inputs] + [block.stream.name for block in repeated] + [
            op.inputs[i].name for op in graph.ops for i in gradients.get(op.output.name, ())]:
        contributions[name] = contributions.get(name, 0) + 1
    out = {name for name, count in contributions.items() if count > 1 and name in live}
    # Even ONE is a scaling exponent, not an exact singleton batch/position count (task 129).
    out |= {op.output.name for op in graph.ops
            if op.param is not None and op.param.trainable and op.output.name in live}
    out |= {op.output.name for op in graph.ops
            if of(op).backward_copies(op) or _contracts(op)
            or of(op).position_map(op).rows is None and not of(op).elementwise}
    while True:
        before = len(out)
        for op in graph.ops:
            if any(op.inputs[i].name in out for i in gradients.get(op.output.name, ())):
                out.add(op.output.name)
        out |= {block.stream.name for block in repeated if block.output.name in out}
        if len(out) == before:
            return frozenset(out)


def _contracts(op: Op) -> bool:
    """A parameter other than a counted matrix broadcast over a dim of the op's output, dims counted with multiplicity
    (a scalar or per-head gain, a bias over features, a gain over one of two equal axes): its gradient sums the incoming
    vector's coordinates, along the Z-dot direction of a transposed vector that reaches it (break-it 5: a scalar gain's
    gradient grows as n, not n^1/2)."""
    from .primitives import of
    if op.param is None or of(op).matrix_use(op) is not None:
        return False
    try:
        axes = parameter_axes(op.output.dims, op.param.shape, op.output.name)
    except ValueError:
        return True                       # a non-broadcast parameter layout has no per-coordinate certificate
    return len(axes) < len(op.output.dims)


def _passes(source: _Source, flip: bool, caps: list[Scale], edges: Mapping, axes) -> bool:
    """Oriented by ``flip``: on every axis (one at least) rho does not grow and each of ``caps`` grows strictly slower
    than its cols, and no transposed-type use reaches a forward-type one along ``edges``."""
    rows, cols = (source.cols, source.rows) if flip else (source.rows, source.cols)
    return (bool(axes) and all((rows - cols).get(a) <= 0 and all(cap.get(a) < cols.get(a) for cap in caps)
                               for a in axes)
            and not _reaches(edges, *_split(source, flip)))


def _split(source: _Source, flip: bool) -> tuple[set, set]:
    """(forward-type, transposed-type) use nodes of ``source`` as oriented."""
    forward = {node for node, transposed, _ in source.uses if transposed == flip}
    return forward, {node for node, _, _ in source.uses} - forward


def _reaches(edges: Mapping, forward: set, transposed: set) -> bool:
    """Whether a transposed-type use reaches a forward-type one (a cycle through their ordering edges)."""
    if not forward:
        return False
    seen, todo = set(transposed), list(transposed)
    while todo:
        for nxt in edges.get(todo.pop(), ()):
            if nxt in forward:
                return True
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return False


def _dataflow(graph: Graph, gradients: Mapping[str, frozenset[int]], repeated) -> tuple[dict, set[str]]:
    """The successors of each node of the init pass: ("f", t) t's value, ("g", t) its live gradient, ("b", op) op's
    backward; and the ops (by output) whose backward to input 0 is computed."""
    def flows(op: Op) -> list[int]:
        return sorted(gradients.get(op.output.name, ()))

    needs: set[str] = set()                 # tensors depending on a parameter through ops passing gradient
    while True:
        before = len(needs)
        for op in graph.ops:
            if op.param is not None or any(op.inputs[i].name in needs for i in flows(op)):
                needs.add(op.output.name)
        needs |= {block.stream.name for block in repeated if block.output.name in needs}
        if len(needs) == before:
            break
    live: set[str] = set()
    todo = [t.name for t in graph.loss_inputs if t.name in needs]
    while todo:
        name = todo.pop()
        if name not in live:
            live.add(name)
            producer = graph.tensors[name].producer
            todo += [] if producer is None else [producer.inputs[i].name for i in flows(producer)
                                                 if producer.inputs[i].name in needs]
            todo += [block.output.name for block in repeated
                     if block.stream.name == name and block.output.name in needs]
    edges: dict[tuple[str, str], set] = {}

    def edge(a, b):
        edges.setdefault(a, set()).add(b)
    for op in graph.ops:
        out = op.output.name
        for t in op.inputs:
            edge(("f", t.name), ("f", out))
        reached = [op.inputs[i].name for i in flows(op) if op.inputs[i].name in live]
        if out in live and reached:
            for t in (*op.inputs, op.output):
                edge(("f", t.name), ("b", out))
            edge(("g", out), ("b", out))
            for t in reached:
                edge(("b", out), ("g", t))
    for t in graph.loss_inputs:
        edge(("f", t.name), ("g", t.name))
    for block in repeated:
        edge(("f", block.output.name), ("f", block.stream.name))
        edge(("g", block.stream.name), ("g", block.output.name))
    backward = {op.output.name for op in graph.ops if op.output.name in live and op.inputs
                and 0 in flows(op) and op.inputs[0].name in live}
    return edges, backward


def _sources(graph: Graph, backward: set[str]) -> dict[str, _Source]:
    """The candidate sources: random draws at every copy, read only by counted matrix-vector uses of one shape, a
    layer-local one inside the same repeated blocks at every use; each use's forward and live backward nodes."""
    from . import measurable
    from .primitives import of
    from .roles import blocks
    depth = {}                              # op id -> the repeated blocks holding it, and their product of depths
    for block in blocks(graph).values():
        start = block.stream.producer
        for op in block.ops:
            held, size = depth.get(id(op), ((), ONE))
            depth[id(op)] = (held + (block.stream.name,), size + of(start).stream_depth(start))
    draws = measurable.analyse(graph).draws
    readers: dict[str, list[Op]] = {}
    for op in graph.ops:
        if op.param is not None:
            readers.setdefault(op.param.name, []).append(op)
    out = {}
    for name, ops in readers.items():
        found = [of(op).matrix_use(op) for op in ops]
        held = [depth.get(id(op), ((), ONE)) for op in ops]
        tied = name in graph.depth_tied
        if (name not in draws or None in found or len({(u.rows, u.cols, u.members) for u in found}) != 1
                or not tied and len({streams for streams, _ in held}) != 1):
            continue
        members = [dim.extent for dim in found[0].members]
        multiplicity = None if None in members or not tied and held[0][0] else prod(members)
        uses = []
        for op, use, (_, size) in zip(ops, found, held):
            count = (use.count + graph.seq).max(use.positions) + (size if tied else ONE)
            uses.append((("f", op.output.name), use.transposed, count))
            if op.output.name in backward:
                uses.append((("b", op.output.name), not use.transposed, count))
        out[name] = _Source(tuple(uses), found[0].rows, found[0].cols, multiplicity)
    return out
