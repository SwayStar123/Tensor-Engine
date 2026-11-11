"""Forward-before-transpose chronology at init (P51 Theorem 1A, claims.TRANSPOSE_EVENT_PROGRAM), decided per source.

A source is an iid Gaussian draw (`measurable.Facts.draws`; another init law states its own limits, `init_law.stated`)
read only by counted matrix-vector uses (`Primitive.matrix_use`); its uses are the forward ones and their live
reverse-pass transposes, oriented by whichever kind comes first. Certified: sources such that, jointly,
(b) every forward-type use precedes every transposed-type one in the forward, loss and reverse pass (a repeated block's
output feeds its stream), and (d) on every scaling axis, of which there is one at least, rho = rows / cols does not grow
and each use's vector count (max(uses x sequence, P_eff), x a depth-tied source's layers) grows slower than cols.
Its reading is discharged at a use read per vector (no fold of overlapping windows) whose W^T g meets no sum on the way
up (`_summed`) other than a certified site's (`_sites`, P51 4.5, claims.TRANSPOSE_SUM_PROGRAM): a fan-in whose gradient
is a sum of transposed vectors of distinct certified sources, globally ordered, of a number and summed cap that do not
grow. The bridge from the executed pass to a GenX program is stated in its place
(`assumptions.TRANSPOSE_PROGRAM_BRIDGE`). Init only (`assumptions.TRAINED_RANDOM_BACKWARD_INDEPENDENCE`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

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
        use, common fan-in ``d``, failure probability ``delta`` (None: the theorem is silent there)."""
        counts = tuple(vectors * self.uses[name] for name, _ in terms)
        return TRANSPOSE_SUM_PROGRAM.evaluate(rhos=tuple(rho for _, rho in terms), counts=counts,
                                              sources=len(self.flipped), sites=len(self.sites), delta=delta, d=d)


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
    fan_ins = _fan_ins(graph, gradients, repeated, live)
    sites = _sites(graph, gradients, repeated, live, fan_ins, sources, flipped, joint)
    return Chronology(flipped, uses, _summed(graph, gradients, repeated, fan_ins - sites), sites)


def _fan_ins(graph: Graph, gradients: Mapping[str, frozenset[int]], repeated, live: set[str]) -> frozenset[str]:
    """The live tensors (``live``: their gradient is computed) whose gradient sums several contributions: two
    consumers, one op reading a tensor twice, the loss beside a consumer, a repeated block's loop, or an op of a
    repeated block reading a tensor computed outside it (once per layer)."""
    contributions: dict[str, int] = {}
    for name in [t.name for t in graph.loss_inputs] + [block.stream.name for block in repeated] + [
            op.inputs[i].name for op in graph.ops for i in gradients.get(op.output.name, ())
            for _ in range(1 + bool(_outside(op, op.inputs[i].name, repeated)))]:
        contributions[name] = contributions.get(name, 0) + 1
    return frozenset(name for name, count in contributions.items() if count > 1 and name in live)


def _outside(op: Op, name: str, repeated) -> list:
    """The repeated blocks holding ``op`` but not tensor ``name`` (computed before them, read at every layer)."""
    return [block for block in repeated if any(o is op for o in block.ops) and name != block.stream.name
            and not any(o.output.name == name for o in block.ops)]


def _sites(graph: Graph, gradients: Mapping[str, frozenset[int]], repeated, live: set[str], fan_ins: frozenset[str],
           sources: Mapping[str, _Source], flipped: Mapping[str, bool], joint: Mapping) -> frozenset[str]:
    """The fan-ins whose gradient P51 4.5 bounds two-sidedly: a sum of terms, each the transposed vector of a certified
    source (`_term`) or passed unchanged from a tensor whose contributions are all terms (`_identity`); a repeated
    block's output also takes the later layers' terms (its loop), and an op of a block reading a tensor from outside it
    contributes at every layer: each a layer-local source's copy there (a depth-tied or shared one repeats). Certified
    where no source is a term twice, the terms' layers do not grow on any axis (J bounded), the sources share their
    fan-in d_v, each of their uses' vectors times its layers grows slower than d_v on every axis, and no transposed-type
    use of any of them reaches a forward-type one of any along ``joint`` with every site's order (globally ordered, all
    sites in one program order)."""
    from .primitives import of
    consumers: dict[str, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i in sorted(gradients.get(op.output.name, ())):
            consumers.setdefault(op.inputs[i].name, []).append((op, i))
    loss = {t.name for t in graph.loss_inputs}
    loops = {block.output.name: block for block in repeated}
    found: dict[tuple[str, frozenset[str]], list | None] = {}

    def lift(entries: list | None, block) -> list | None:
        """``entries`` at every layer of ``block`` (None: a source is no layer-local one there, or spans it already)."""
        inside = {o.param.name for o in block.ops if o.param is not None}
        shared = {o.param.name for o in graph.ops if o.param is not None and not any(o is b for b in block.ops)}
        if entries is None or any(name not in inside or name in shared or name in graph.depth_tied
                                  or block.stream.name in spans for name, spans, _ in entries):
            return None
        start = block.stream.producer
        return [(name, spans | {block.stream.name}, layers + of(start).stream_depth(start))
                for name, spans, layers in entries]

    def terms(name: str, cut: frozenset[str]) -> list | None:
        """``name``'s gradient as (source, streams whose layers it spans, layers) entries, or None (no certified sum);
        ``cut``: the streams whose block output's gradient is left out (a layer's own terms)."""
        if (name, cut) not in found:
            found[name, cut] = collect(name, cut)
        return found[name, cut]

    def collect(name: str, cut: frozenset[str]) -> list | None:
        block = loops.get(name)
        if block is not None and block.stream.name in cut:
            return []
        if name in loss:
            return None
        out = []
        for op, i in consumers.get(name, ()):
            source = _term(op, i, flipped)
            part = (None if op.output.name not in live else [(source, frozenset(), ONE)] if source is not None
                    else terms(op.output.name, cut) if _identity(op, i) else None)
            for outer in _outside(op, name, repeated):
                part = lift(part, outer)
            if part is None:
                return None
            out += part
        if block is not None:
            looped = lift(terms(block.stream.name, cut | {block.stream.name}), block)
            if looped is None:
                return None
            out += looped
        return out

    orders = {}                     # site -> its sources' (forward-type, transposed-type) use nodes
    for name in fan_ins:
        entries = terms(name, frozenset())
        if entries is None:
            continue
        named = {source for source, _, _ in entries}
        fans = {sources[source].rows if flipped[source] else sources[source].cols for source in named}
        caps = [count + layers for source, _, layers in entries for _, _, count in sources[source].uses]
        if (len(fans) == 1 and len({(source, spans) for source, spans, _ in entries}) == len(entries)
                and all(layers.get(a) <= 0 and all(cap.get(a) < fan.get(a) for cap in caps)
                        for _, _, layers in entries for fan in fans for a in graph.scaling_axes)):
            split = [_split(sources[source], flipped[source]) for source in named]
            orders[name] = (set().union(*(f for f, _ in split)), set().union(*(t for _, t in split)))
    while True:                     # every site's global order in one program order at once
        order = {node: set(out) for node, out in joint.items()}
        for forward, transposed in orders.values():
            for node in forward:
                order.setdefault(node, set()).update(transposed)
        kept = {name: nodes for name, nodes in orders.items() if not _reaches(order, *nodes)}
        if kept.keys() == orders.keys():
            return frozenset(orders)
        orders = kept


def _term(op: Op, i: int, flipped: Mapping[str, bool]) -> str | None:
    """The certified source whose transposed-type vector W^T delta is ``op``'s backward to input ``i``: a forward-type
    use read per vector (no window fold), one vector per position."""
    from .primitives import of
    use = of(op).matrix_use(op)
    if (i or use is None or flipped.get(op.param.name) != use.transposed or use.count != ONE
            or of(op).position_map(op).rows is None):
        return None
    return op.param.name


def _identity(op: Op, i: int) -> bool:
    """Whether ``op`` passes its output's gradient to input ``i`` unchanged: its backward rule there is a sum's
    (claims.ADD_BACKWARD, exact for `Ops.biasAdd`) and it touches each coordinate alone (`Primitive.local_along`: a
    normalised stream update, under the same rule, mixes them)."""
    from .primitives import of
    from .rulelang import Claim, G
    primitive = of(op)
    rule = primitive.rule_set.backward if primitive.runs_rule_set("backward") else ()
    entry = rule[i] if isinstance(rule, tuple) and i < len(rule) else None
    return (isinstance(entry, Claim) and entry.name == "ADD_BACKWARD" and entry.args == (("g", G),)
            and all(primitive.local_along(op, dim, i) is True for dim in op.output.dims))


def _summed(graph: Graph, gradients: Mapping[str, frozenset[int]], repeated, fan_ins: frozenset[str]) -> frozenset[str]:
    """The tensors whose gradient sums several vectors outside the sum theorem, and those downstream of them along ops
    passing gradient: an uncertified fan-in (``fan_ins``), copies (`Primitive.backward_copies`), a position read
    (unless elementwise: a mix, a fold, a gather that may repeat), or coordinates summed into a parameter's gradient
    (`_contracts`)."""
    from .primitives import of
    out = set(fan_ins)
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
    """A parameter other than a counted matrix broadcast over a dim of the op's output (a scalar or per-head gain, a
    bias over features): its gradient sums the incoming vector's coordinates, along the Z-dot direction of a
    transposed vector that reaches it (break-it 5: a scalar gain's gradient grows as n, not n^1/2)."""
    from .primitives import of
    if op.param is None or of(op).matrix_use(op) is not None:
        return False
    own = {dim.name for dim in (*op.param.out_dims, *op.param.in_dims, *op.param.group_dims)}
    return any(dim.name not in own for dim in op.output.dims)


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
