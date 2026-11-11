"""Forward-before-transpose chronology at init, decided per source from the graph (P51 Theorem 1A,
claims.TRANSPOSE_EVENT_PROGRAM).

The executed init pass is a program of matrix-vector uses of iid Gaussian sources whose every input is a measurable
function of earlier outputs and of data independent of the sources (norms, moments, gates and the loss gradient
included). A source is a parameter that is a random draw at every copy (`measurable.Facts.draws`: the engine's Gaussian
init, any other law stating its own limits, `init_law.stated`; the data is independent of it, measurable's data atom)
and whose every read is a counted matrix-vector use (`Primitive.matrix_use`; any other read is uncounted access). Its
uses are those of the forward pass and their live reverse-pass transposes (the backward of W x is W^T g, of W^T x is
W g): a gradient is live where the loss reaches it and its tensor depends on a parameter through ops that pass gradient
(stop_gradient cuts it; a parameter's own gradient is no use of it). The theorem is symmetric under W <-> W^T, so a
source's orientation picks which kind of use is forward-type.

Certified: sources, each oriented, such that (b) the dataflow graph of the forward, loss and reverse pass plus an edge
from every forward-type to every transposed-type use of every certified source is acyclic (a repeated block's output
feeds its stream, forward and backward: a cycle through that loop is a reuse across layers, of a depth-tied source or,
conservatively, a layer-local one); (d) on every scaling axis of the graph each certified source's fan ratio rho = rows
/ cols (as oriented) does not grow and every certified use's vector count (c: times the blocks repeating it, for a
depth-tied source) grows strictly slower than its cols, so the log of the number of sources is o(cols) too. Sources
failing either are dropped until both hold. There the reading of rms(W^T g) at sigma + f/2 + gamma + kappa
(claims.LINEAR_BACKWARD_RANDOM) is the tolerated band [1 - eps, 1 + rho + eps] times the CLT size with probability
1 - delta. Init only: the trained reading stays stated (`assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE`).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .exponents import ONE, Mono, Scale
from .graph import Graph, Op


@dataclass(frozen=True)
class MatrixUse:
    transposed: bool    # its forward applies the source transposed (W^T x)
    rows: Mono          # the source's rows as stored (a broadcast group's members stacked)
    cols: Mono
    count: Scale        # vectors per use, at most (its hard use count `Graph._parameter_uses` and its P_eff)


@dataclass(frozen=True)
class Chronology:
    flipped: Mapping[str, bool]     # certified source -> whether its forward-type uses apply it transposed


def ordered(chronology: Chronology, op: Op) -> bool:
    """``op``'s backward to its input (W^T g of a use W x) is a transposed-type use of a certified source."""
    from .claims import TRANSPOSE_EVENT_PROGRAM
    from .primitives import of
    use = of(op).matrix_use(op)
    _ = TRANSPOSE_EVENT_PROGRAM     # the claim whose hypotheses `analyse` decided for the certified sources
    return use is not None and chronology.flipped.get(op.param.name) == use.transposed


@dataclass(frozen=True)
class _Source:
    uses: tuple[tuple[tuple[str, str], bool, Scale], ...]    # (node, applies it transposed, vectors per pass)
    rows: Mono
    cols: Mono


def analyse(graph: Graph, gradients: Mapping[str, frozenset[int]]) -> Chronology:
    """The certified sources of ``graph`` (module docstring); ``gradients``: each op's (by output name) inputs its
    gradient reaches (`provenance.backward_reads`)."""
    from .roles import blocks
    edges, backward = _dataflow(graph, gradients, blocks(graph).values())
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
            return Chronology(kept)
        flipped = kept


def _passes(source: _Source, flip: bool, caps: list[Scale], edges: Mapping, axes) -> bool:
    """Oriented by ``flip``: on every axis rho does not grow and each of ``caps`` grows strictly slower than its cols,
    and no transposed-type use reaches a forward-type one along ``edges``."""
    rows, cols = (source.cols, source.rows) if flip else (source.rows, source.cols)
    return (all((rows - cols).get(a) <= 0 and all(cap.get(a) < cols.get(a) for cap in caps) for a in axes)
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
        if (name not in draws or None in found or len({(u.rows, u.cols) for u in found}) != 1
                or not tied and len({streams for streams, _ in held}) != 1):
            continue
        uses = []
        for op, use, (_, size) in zip(ops, found, held):
            count = use.count.max(graph.seq) + (size if tied else ONE)       # a sequence's positions, at most
            uses.append((("f", op.output.name), use.transposed, count))
            if op.output.name in backward:
                uses.append((("b", op.output.name), not use.transposed, count))
        out[name] = _Source(tuple(uses), found[0].rows, found[0].cols)
    return out
