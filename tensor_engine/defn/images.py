"""Feature-coordinate images of the reads of a labelled term."""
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


@dependent
def _movement(op, defn):
    """Transport named digits through a unary chain. Return the source slots, repeats and cuts.
    A general change of radix has no slot map; only a contiguous regroup can preserve its frame."""
    nodes = term.walk(defn.out)
    src = nodes[0]
    x, y = op.inputs[0], op.output
    if not isinstance(src, term.Input) or not all(isinstance(t, term.Move) for t in nodes[1:]):
        return None
    before, after = _features(src.labels), _features(defn.out.labels)
    if tuple(l.dim for l in before) != x.dims or tuple(l.dim for l in after) != y.dims:
        return None
    origins = {l: i for i, l in enumerate(before)}
    cuts, repeated = {}, set()
    for ix in instructions(defn):
        if isinstance(ix, term.Bc):
            origins[ix.axis] = None
        elif isinstance(ix, term.Radix):
            if all(l.sort == term.POSITION for l in (*ix.axes, *ix.outs)):
                continue
            if any(l.sort != term.FEATURE for l in (*ix.axes, *ix.outs)):
                return None
            if len(ix.outs) == 1 and len(ix.axes) == 2 and origins.get(ix.axes[1], -1) is None:
                origins[ix.outs[0]] = origins[ix.axes[0]]
                repeated.add(ix.outs[0])
            elif ix.axes or ix.outs:
                if len(nodes) == 2 and transport.positions(src) == transport.positions(defn.out):
                    return (), frozenset(), {}
                return None
        elif isinstance(ix, term.Cat):
            return None
        elif ix.axis.sort == term.FEATURE:
            if ix.axis not in origins:
                return None
            k = origins[ix.axis]
            if isinstance(ix, term.Aff) and (cut := reads.interval(ix)) is not None:
                cuts[k] = cut
                origins[ix.window] = k
            elif isinstance(ix, term.Gat) and isinstance(ix.ids, int) and (n := ix.axis.dim.extent):
                cuts[k] = Fraction(ix.ids % n, n), Fraction(ix.ids % n + 1, n)
            else:
                return None
    if not all(l in origins for l in after):
        return None
    slots = tuple(origins[l] for l in after)
    return slots, frozenset(i for i, l in enumerate(after) if l in repeated), cuts


def _moved(op, defn, read):
    x, y = op.inputs[0], op.output
    # A pure view or repetition must have the core's uniform-fibre witness. A cut has its own image.
    if transport.image(defn) is None and not any(isinstance(ix, (term.Aff, term.Gat)) for ix in instructions(defn)):
        return lineage.spread(read, y.dims)
    mapping = _movement(op, defn)
    if mapping is None:
        return lineage.spread(read, y.dims)
    slots, repeats, cuts = mapping
    if cuts:
        read = lineage.sliced(read, cuts)
    if sorted(i for i in slots if i is not None) == list(range(len(x.dims))):
        return lineage.copied(read, slots, repeats)
    return lineage.regrouped(read, x.dims, y.dims)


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
                m, = reads.reads(op, defn).index_map.inputs
                for kind, d, _, _, _ in m.features:
                    if kind == "rotate":
                        return lineage.paired(ins[0], op.output.dims.index(d))
                return lineage.spread(ins[0], op.output.dims)
            if isinstance(out, term.Move) and not any(isinstance(ix, term.Aff) and ix.tap for ix in moves):
                return _moved(op, defn, ins[0]) if core.available() else lineage.spread(ins[0], op.output.dims)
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
    if op.output.dims != op.inputs[0].dims:
        return None
    for ix in moves:
        if isinstance(ix, (term.Gat, term.Drop, term.Cat)):
            return None
        if isinstance(ix, (term.Aff, term.Mod)) and any(l.dim in (dims or ()) for l in _features((ix.axis,))):
            return None
    return 0
