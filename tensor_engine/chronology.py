"""Forward-before-transpose chronology at init (P51 Theorem 1A, claims.TRANSPOSE_EVENT_PROGRAM), decided per source.

A source is an iid Gaussian draw (`measurable.Facts.draws`; another init law states its own limits, `init_law.stated`)
read only by counted matrix-vector uses (`Primitive.matrix_use`): its forward uses and their live reverse-pass
transposes, oriented by whichever kind comes first. Certified jointly: every forward-type use precedes every
transposed-type one (forward, loss and reverse pass; a repeated block's output feeds its stream) and, on every scaling
axis (one at least), rho = rows / cols does not grow and every certified use's vectors grow slower than cols. A use's
reading is discharged where it is read per vector (no window fold) and its W^T g meets no sum on the way up (`_summed`)
but a certified site's (`_sites`, P51 4.5, claims.TRANSPOSE_SUM_PROGRAM); a parameter's gradient other than a dense
matrix use's is such a sum (over examples, positions and uses: `_contracts`). The bridge from the executed pass is
`assumptions.TRANSPOSE_PROGRAM_BRIDGE`; init only (`assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE`).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from .claims import TRANSPOSE_EVENT_PROGRAM, TRANSPOSE_SUM_PROGRAM
from .exponents import ONE, Mono, Scale
from .graph import Graph, Op


@dataclass(frozen=True)
class MatrixUse:
    transposed: bool    # its forward applies the source transposed (W^T x)
    rows: Mono          # the source's rows as stored (a broadcast group's members stacked)
    cols: Mono
    count: Scale        # vectors per position (its hard use count `Graph._parameter_uses`)
    positions: Scale    # its P_eff: vectors per step, at least


@dataclass(frozen=True)
class Chronology:
    flipped: Mapping[str, bool]     # certified source -> whether its forward-type uses apply it transposed
    uses: Mapping[str, int]         # certified source -> its most uses of one kind (forward- or transposed-type)
    summed: frozenset[str]          # tensors whose gradient an uncertified sum (copies, a fan-in) reads later
    sites: frozenset[str]           # fan-ins whose gradient is a certified sum (`_sites`)

    def band(self, rho: float, vectors: int, delta: float, d: int) -> tuple[float, float] | None:
        """The theorem's band of R / (rho Q) over these certified sources, ``vectors`` per use, at fan ratio ``rho``,
        fan-in ``d`` and failure probability ``delta`` (None: the theorem is silent there)."""
        counts = tuple(vectors * n for n in self.uses.values())
        return TRANSPOSE_EVENT_PROGRAM.evaluate(rho=rho, counts=counts, sources=len(self.flipped), delta=delta, d=d)

    def site_band(self, terms: Sequence[tuple[str, float]], vectors: int, delta: float,
                  d: int) -> tuple[float, float] | None:
        """The sum theorem's band of |g|^2 / sum |delta_k|^2 at a site of ``terms`` (source, its m / d), ``vectors`` per
        use, common fan-in ``d``, failure probability ``delta``, its cap the largest over every certified source (None:
        the theorem is silent there)."""
        return TRANSPOSE_SUM_PROGRAM.evaluate(
            rhos=tuple(rho for _, rho in terms), counts=tuple(vectors * self.uses[name] for name, _ in terms),
            cap=vectors * max(self.uses.values()), sources=len(self.flipped), sites=max(1, len(self.sites)),
            delta=delta, d=d)


def ordered(chronology: Chronology, op: Op) -> bool:
    """``op``'s backward to its input (W^T g of a use W x) is a transposed-type use of a certified source, read per
    vector: no window fold, and its W^T g meets no uncertified sum on its way up (`analyse`'s ``summed``)."""
    from .primitives import of
    use = of(op).matrix_use(op)
    return (use is not None and chronology.flipped.get(op.param.name) == use.transposed
            and of(op).position_map(op).rows is not None and op.inputs[0].name not in chronology.summed)


@dataclass(frozen=True)
class _Source:
    uses: tuple[tuple[tuple[str, str], bool, Scale], ...]    # (node, applies it transposed, vectors per pass)
    rows: Mono
    cols: Mono


class _Repeat(NamedTuple):
    block: object               # `roles.Block`
    computed: frozenset[str]    # the tensors its ops compute
    local: frozenset[str]       # the parameters only its ops read (a copy per layer unless depth-tied)


class _Backward(NamedTuple):
    """The reverse pass a site's terms are read from."""
    graph: Graph
    consumers: Mapping[str, list[tuple[Op, int]]]   # tensor -> (op, input index) its gradient comes from
    loops: Mapping[str, _Repeat]                    # a repeated block's output -> its block
    held: Mapping[int, list[_Repeat]]               # op id -> the repeated blocks holding it
    loss: frozenset[str]
    live: set[str]
    flipped: Mapping[str, bool]


def analyse(graph: Graph, gradients: Mapping[str, frozenset[int]]) -> Chronology:
    """The certified sources of ``graph`` (module docstring); ``gradients``: each op's (by output name) inputs its
    gradient reaches (`provenance.backward_reads`)."""
    from .roles import blocks
    repeated = list(blocks(graph).values())
    held = _repeats(graph, repeated)
    edges, backward = _dataflow(graph, gradients, repeated)
    sources = _sources(graph, backward)
    axes = graph.scaling_axes
    alone = {}
    for name, source in sources.items():        # an orientation the source passes alone, the stored one first
        own = [count for _, _, count in source.uses]
        flip = next((flip for flip in (False, True)
                     if _fits(source, flip, own, axes) and not _reaches(edges, *_split(source, flip))), None)
        if flip is not None:
            alone[name] = flip
    kept, joint = _jointly(edges, {name: _split(sources[name], flip) for name, flip in alone.items()},
                           lambda name, kept: _fits(sources[name], alone[name],
                                                    [count for k in kept for _, _, count in sources[k].uses], axes))
    flipped = {name: alone[name] for name in kept}
    uses = {name: max(map(len, _split(sources[name], flip))) for name, flip in flipped.items()}
    live = {name for kind, name in {*edges, *(node for out in edges.values() for node in out)} if kind == "g"}
    fan_ins = _fan_ins(graph, gradients, repeated, held, live)
    consumers: dict[str, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i in sorted(gradients.get(op.output.name, ())):
            consumers.setdefault(op.inputs[i].name, []).append((op, i))
    loops = {repeat.block.output.name: repeat for found in held.values() for repeat in found}
    flow = _Backward(graph, consumers, loops, held, frozenset(t.name for t in graph.loss_inputs), live, flipped)
    sites = _sites(flow, fan_ins, sources, joint)
    return Chronology(flipped, uses, _summed(graph, gradients, repeated, live, fan_ins - sites), sites)


def _jointly(edges: Mapping, nodes: Mapping[str, tuple[set, set]],
             fits: Callable[[str, frozenset[str]], bool]) -> tuple[frozenset[str], dict]:
    """The candidates ``nodes`` (name -> its forward-type, transposed-type use nodes) kept at once, and their program
    order: ``edges`` with every kept candidate's forward-type nodes before its transposed-type ones, in which none's
    transposed-type node reaches its forward-type ones and each ``fits`` beside the others kept."""
    kept = frozenset(nodes)
    while True:
        order = {node: set(out) for node, out in edges.items()}
        for name in kept:
            forward, transposed = nodes[name]
            for node in forward:
                order.setdefault(node, set()).update(transposed)
        now = frozenset(name for name in kept if fits(name, kept) and not _reaches(order, *nodes[name]))
        if now == kept:
            return kept, order
        kept = now


def _repeats(graph: Graph, repeated) -> dict[int, list[_Repeat]]:
    """Each op (by id) -> the repeated blocks holding it."""
    out: dict[int, list[_Repeat]] = {}
    for block in repeated:
        ids = {id(op) for op in block.ops}
        inside = {op.param.name for op in block.ops if op.param is not None}
        outside = {op.param.name for op in graph.ops if op.param is not None and id(op) not in ids}
        repeat = _Repeat(block, frozenset(op.output.name for op in block.ops), frozenset(inside - outside))
        for op in block.ops:
            out.setdefault(id(op), []).append(repeat)
    return out


def _outside(op: Op, name: str, held: Mapping[int, list[_Repeat]]) -> list[_Repeat]:
    """The repeated blocks holding ``op`` but not tensor ``name`` (computed before them, read at every layer)."""
    return [repeat for repeat in held.get(id(op), ())
            if name != repeat.block.stream.name and name not in repeat.computed]


def _fan_ins(graph: Graph, gradients: Mapping[str, frozenset[int]], repeated, held: Mapping[int, list[_Repeat]],
             live: set[str]) -> frozenset[str]:
    """The live tensors (``live``: their gradient is computed) whose gradient sums several contributions: two
    consumers, one op reading a tensor twice, the loss beside a consumer, a repeated block's loop, or an op of a
    repeated block reading a tensor computed outside it (once per layer)."""
    contributions = Counter(t.name for t in graph.loss_inputs)
    contributions.update(block.stream.name for block in repeated)
    for op in graph.ops:
        for i in gradients.get(op.output.name, ()):
            name = op.inputs[i].name
            contributions[name] += 2 if _outside(op, name, held) else 1
    return frozenset(name for name, count in contributions.items() if count > 1 and name in live)


def _sites(flow: _Backward, fan_ins: frozenset[str], sources: Mapping[str, _Source], joint: Mapping) -> frozenset[str]:
    """The fan-ins P51 4.5 bounds two-sidedly, jointly: each meets its own hypotheses (`_site_terms`) and no
    transposed-type use of a site's sources reaches a forward-type one along ``joint`` with every site's order (all
    sites in one program order). The caps need no check here: `analyse`'s joint u already keeps every certified
    source's uses below every certified fan-in, and a site's terms' layers are bounded."""
    found: dict = {}
    nodes = {}
    for name in fan_ins:
        named = _site_terms(flow, name, sources, found)
        if named is not None:
            split = [_split(sources[source], flow.flipped[source]) for source in named]
            nodes[name] = (set().union(*(f for f, _ in split)), set().union(*(t for _, t in split)))
    return _jointly(joint, nodes, lambda name, kept: True)[0]


def _site_terms(flow: _Backward, name: str, sources: Mapping[str, _Source], found: dict) -> set[str] | None:
    """The sources of fan-in ``name``'s terms (`_terms`) where no source is a term twice, they share one fan-in d_v
    and every term's layers are bounded on every axis (J bounded); None elsewhere."""
    entries = _terms(flow, name, frozenset(), found)
    if entries is None:
        return None
    named = {source for source, _, _ in entries}
    fans = {sources[source].rows if flow.flipped[source] else sources[source].cols for source in named}
    if (len(fans) != 1 or len({(source, spans) for source, spans, _ in entries}) != len(entries)
            or any(layers.get(a) > 0 for _, _, layers in entries for a in flow.graph.scaling_axes)):
        return None
    return named


def _terms(flow: _Backward, name: str, cut: frozenset[str], found: dict) -> list | None:
    """``name``'s gradient as (source, streams whose layers it spans, layers) entries, or None (no certified sum): each
    term the transposed vector of a certified source (`_term`) or passed unchanged from a tensor whose contributions are
    all terms (`Primitive.passes_gradient`); a repeated block's output also takes the later layers' terms (its loop),
    and an op of a block reading a tensor from outside it contributes at every layer (`_lift`). ``cut``: the streams
    whose block output's gradient is left out (a layer's own terms); ``found`` memoises."""
    if (name, cut) not in found:
        found[name, cut] = _gather(flow, name, cut, found)
    return found[name, cut]


def _gather(flow: _Backward, name: str, cut: frozenset[str], found: dict) -> list | None:
    """`_terms`, computed."""
    from .primitives import of
    loop = flow.loops.get(name)
    if loop is not None and loop.block.stream.name in cut:
        return []
    if name in flow.loss:
        return None
    out = []
    for op, i in flow.consumers.get(name, ()):
        source = _term(op, i, flow.flipped)
        if op.output.name not in flow.live:
            part = None
        elif source is not None:
            part = [(source, frozenset(), ONE)]
        else:
            part = _terms(flow, op.output.name, cut, found) if i in of(op).passes_gradient(op) else None
        for outer in _outside(op, name, flow.held):
            part = _lift(flow.graph, part, outer)
        if part is None:
            return None
        out += part
    if loop is not None:
        stream = loop.block.stream.name
        looped = _lift(flow.graph, _terms(flow, stream, cut | {stream}, found), loop)
        if looped is None:
            return None
        out += looped
    return out


def _lift(graph: Graph, entries: list | None, repeat: _Repeat) -> list | None:
    """``entries`` at every layer of ``repeat``'s block: each a layer-local source's copy there (None: a source is no
    layer-local one, or spans the block already)."""
    from .primitives import of
    stream = repeat.block.stream
    if entries is None or any(name not in repeat.local or name in graph.depth_tied or stream.name in spans
                              for name, spans, _ in entries):
        return None
    return [(name, spans | {stream.name}, layers + of(stream.producer).stream_depth(stream.producer))
            for name, spans, layers in entries]


def _term(op: Op, i: int, flipped: Mapping[str, bool]) -> str | None:
    """The certified source whose transposed-type vector W^T delta is ``op``'s backward to input ``i``: a forward-type
    use read per vector (no window fold), one vector per position."""
    from .primitives import of
    use = of(op).matrix_use(op)
    if (i or use is None or flipped.get(op.param.name) != use.transposed or use.count != ONE
            or of(op).position_map(op).rows is None):
        return None
    return op.param.name


def _summed(graph: Graph, gradients: Mapping[str, frozenset[int]], repeated, live: set[str],
            fan_ins: frozenset[str]) -> frozenset[str]:
    """The tensors whose gradient sums several vectors outside the sum theorem, and those downstream of them along ops
    passing gradient: an uncertified fan-in (``fan_ins``), copies (`Primitive.backward_copies`), a position read
    (unless elementwise: a mix, a fold, a gather that may repeat), or vectors summed into an operand's gradient
    (`_contracts`)."""
    from .primitives import of
    readers = Counter(op.param.name for op in graph.ops if op.param is not None)
    reused = {name for name, n in readers.items() if n > 1} | set(graph.depth_tied)
    out = set(fan_ins)
    out |= {op.output.name for op in graph.ops
            if of(op).backward_copies(op)
            or _contracts(op, [i for i in gradients.get(op.output.name, ()) if op.inputs[i].name in live], reused)
            or of(op).position_map(op).rows is None and not of(op).elementwise}
    while True:
        before = len(out)
        for op in graph.ops:
            if any(op.inputs[i].name in out for i in gradients.get(op.output.name, ())):
                out.add(op.output.name)
        out |= {block.stream.name for block in repeated if block.output.name in out}
        if len(out) == before:
            return frozenset(out)


def _contracts(op: Op, reached: list[int], reused: set[str]) -> bool:
    """Whether ``op``'s backward sums vectors of its output's gradient into an operand whose gradient is computed: its
    trainable parameter (no batch axis: summed over the step's examples, positions and uses; break-it round 2) unless
    a dense matrix use's outer products sum_p delta_p x_p^T read by this op alone (a one-hot input makes it a lookup,
    whose columns sum vectors; a parameter in ``reused``, shared or depth-tied, sums one example's vectors over its
    uses: break-it round 2's dense shared E); or an input in ``reached`` of an op no counted matrix use, along an output axis linked
    (`Primitive.axis_links`) to another operand, not to it (a mix weight, a route score; break-it 5, round 1). One
    source's transposed vectors summed can cancel (P51 4.5 bounds distinct sources only)."""
    from .param_geometry import is_lookup_input
    from .primitives import of
    from .primitives.base import linked_slots
    primitive = of(op)
    if op.param is not None and op.param.trainable and (primitive.matrix_use(op) is None or op.param.name in reused
                                                         or is_lookup_input(op.inputs[0])):
        return True
    operands = [("in", i) for i in reached]
    if not operands or len(op.inputs) + (op.param is not None) < 2 or primitive.matrix_use(op) is not None:
        return False
    links = linked_slots(op, primitive.axis_links(op))
    for k in range(len(op.output.dims)):
        holders = {slot[:2] if slot[0] == "in" else slot[:1] for slot in links.get(("out", k), ())
                   if slot[0] in ("in", "param")}
        if holders and any(operand not in holders for operand in operands):
            return True
    return False


def _fits(source: _Source, flip: bool, caps: list[Scale], axes) -> bool:
    """Oriented by ``flip``: on every axis (one at least) rho does not grow and each of ``caps`` grows strictly slower
    than its cols."""
    rows, cols = (source.cols, source.rows) if flip else (source.rows, source.cols)
    return bool(axes) and all((rows - cols).get(a) <= 0 and all(cap.get(a) < cols.get(a) for cap in caps)
                              for a in axes)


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
            count = (use.count + graph.seq).max(use.positions) + (size if tied else ONE)
            uses.append((("f", op.output.name), use.transposed, count))
            if op.output.name in backward:
                uses.append((("b", op.output.name), not use.transposed, count))
        out[name] = _Source(tuple(uses), found[0].rows, found[0].cols)
    return out
