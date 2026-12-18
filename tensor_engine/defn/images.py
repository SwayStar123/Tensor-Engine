"""Feature-coordinate images of the reads of a labelled term."""
import math
from fractions import Fraction

from .. import core, lineage
from . import reads, term, transport
from .extents import half_pair, instructions
from .memo import dependent


def _features(labels):
    return tuple(d for l in labels if l.sort == term.FEATURE for d in l.packed or (l,))


def _placements(op, defn, ins):
    """Use the core's placement fractions: unlike base sizes alone, they require equal growth."""
    pieces = []
    for read, m in zip(ins, reads.reads(op, defn).index_map.inputs, strict=True):
        placed = [(op.output.dims.index(d), (a, b)) for kind, d, _, a, b in m.features if kind == "place"]
        if len(placed) != 1:
            return None
        pieces.append(lineage.placed(read, *placed[0]))
    return lineage.merged(pieces)


def _list(items):
    values = tuple(items)
    return " ".join(map(str, (len(values), *values)))


@dependent
def _movement(op, defn):
    """SSA wire for the physical feature digits. Reuse label occurrences, not dimension names."""
    nodes = term.walk(defn.out)
    src = nodes[0]
    if not isinstance(src, term.Input) or not all(isinstance(t, term.Move) for t in nodes[1:]):
        return "spread"
    x, y = op.inputs[src.index], op.output
    before, after = _features(src.labels), _features(defn.out.labels)
    if tuple(l.dim for l in before) != x.dims or tuple(l.dim for l in after) != y.dims:
        return "spread"
    ids, program, dropped = {}, [], []

    def emit(l, code):
        ids[l] = len(program)
        program.append(code)

    for i, l in enumerate(before):
        emit(l, f"i {i}")
    inputs = _list(ids.values())
    unknown = len(before) + sum(len(t.labels) for t in nodes)
    block = None
    for node in nodes[1:]:
        ix = node.ix
        if isinstance(ix, term.Radix):
            axes, outs = _features(ix.axes), _features(ix.outs)
            if any(l.sort != term.FEATURE for l in (*ix.axes, *ix.outs)):
                if axes or outs:
                    return "spread"     # crosses the boundary of the feature frame
                continue
            if len(nodes) == 2:
                block = axes, outs
            args = _list(ids.get(l, unknown) for l in axes)
            for l in outs:
                emit(l, f"r {args} 1" if len(outs) == 1 else "?")
        elif isinstance(ix, term.Cat):
            return "spread"
        elif ix.axis.sort == term.FEATURE:
            k = ids.get(ix.axis, unknown)
            if isinstance(ix, term.Bc):
                emit(ix.axis, "b")
            elif isinstance(ix, term.Aff) and (cut := reads.interval(ix)) is not None:
                lo, hi = (reads.boundary(ix.axis, v) for v in cut)
                emit(ix.window, f"c {k} {lo.numerator} {lo.denominator} {hi.numerator} {hi.denominator}")
            elif isinstance(ix, term.Gat) and isinstance(ix.ids, int) and ix.axis.dim is not None:
                dropped.append(len(program))
                program.append(f"p {k} {ix.axis.dim.extent or 0} {ix.ids}")
            else:
                return "spread"
    outputs = _list(ids.get(l, unknown) for l in after)
    labels, growth = {}, {}

    def axes(ls):
        return _list(labels.setdefault(l, len(labels)) for l in ls)

    def shape(t):
        base = math.prod(d.base_size or 0 for d in t.dims)
        return f"{growth.setdefault(t.size, len(growth))} {base}"

    return core.ask(" ".join(["transport.axes", _list(program), inputs, outputs, _list(dropped),
                              shape(x), shape(y), axes(transport.digits(src.labels)), axes(transport.digits(defn.out.labels)),
                              "0" if block is None else f"1 {axes(block[0])} {axes(block[1])}"]))


def _moved(op, defn, read):
    x, = op.inputs
    y = op.output
    tokens = iter(_movement(op, defn).split())
    plan = next(tokens)
    if plan == "spread":
        return lineage.spread(read, y.dims)
    slots, repeats, cuts = [], set(), {}
    for tag in tokens:
        k = None if tag == "_" else int(next(tokens))
        if tag in ("p", "c"):
            cuts[k] = tuple(Fraction(int(next(tokens)), int(next(tokens))) for _ in range(2))
        if tag == "r":
            repeats.add(len(slots))
        if tag != "p":
            slots.append(k)
    if cuts:
        read = lineage.sliced(read, cuts)
    if plan in ("regroup", "pick"):
        return lineage.regrouped(read, x.dims, y.dims)
    return lineage.copied(read, tuple(slots), frozenset(repeats))


def image(op, defn, ins, carried):
    if defn is not None:
        out = defn.out
        if isinstance(out, term.Const):
            return {}
        if isinstance(out, term.Fold) and isinstance(out.stream, term.Input) and any(
                isinstance(t, term.Ein) and out.stream in t.args for t in term.walk(out.step)):
            return lineage.merged(lineage.spread(read, op.output.dims) for read in ins)
        if transport.parts(defn) and out.ix.out.sort == term.FEATURE:
            if (placed := _placements(op, defn, ins)) is not None:
                return placed
        if len(ins) == 1:
            moves = instructions(defn)
            if any(map(half_pair, moves)) and not isinstance(out, term.Input):
                read, = ins
                m, = reads.reads(op, defn).index_map.inputs
                for kind, d, _, _, _ in m.features:
                    if kind == "rotate":
                        return lineage.paired(read, op.output.dims.index(d))
                return lineage.spread(read, op.output.dims)
            if isinstance(out, term.Move) and not any(isinstance(ix, term.Aff) and ix.tap for ix in moves):
                read, = ins
                return _moved(op, defn, read) if core.available() else lineage.spread(read, op.output.dims)
    return lineage.merged(lineage.onto(l, t.dims, op.output.dims) if t in carried
                          else lineage.spread(l, op.output.dims) for t, l in zip(op.inputs, ins))


def scale_input(op, defn, dims):
    """Scale factors are broadcast by dimension, or reshaped flat into the source matrix rows."""
    if defn is None or len(op.inputs) != 1 or not core.available():
        return None
    out = defn.out
    if isinstance(out, term.Input):
        return out.index
    if isinstance(out, term.Move) and isinstance(out.ix, term.Radix) and isinstance(out.args[0], term.Input):
        src, = out.args
        if transport.positions(src) != transport.positions(out):
            return None
        if any(l.sort != term.FEATURE or l.dim in (dims or ()) for l in out.ix.axes):
            return None
        retained = tuple(l for l in src.labels if l not in out.ix.axes)
        if retained == tuple(l for l in out.labels if l not in out.ix.outs):
            return src.index
        return None
    moves = instructions(defn)
    resized = any(isinstance(l.extent, tuple) and l.extent[0] == "resize" for l in out.labels)
    if not (isinstance(out, term.Move) or resized or any(map(half_pair, moves))):
        return None
    sources = {node.index for node in term.walk(out) if isinstance(node, term.Input)}
    if len(sources) != 1:
        return None
    source, = sources
    if op.output.dims != op.inputs[source].dims:
        return None
    for ix in moves:
        if isinstance(ix, (term.Gat, term.Drop, term.Cat)):
            return None
        if isinstance(ix, (term.Aff, term.Mod)) and any(l.dim in (dims or ()) for l in _features((ix.axis,))):
            return None
    return source
