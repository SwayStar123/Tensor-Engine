"""Feature-coordinate images of the reads of a labelled term."""
import math
from fractions import Fraction

from .. import core, lineage
from . import reads, term, transport
from .extents import grid, half_pair, instructions
from .memo import dependent


def _features(labels):
    return tuple(d for l in labels if l.sort == term.FEATURE for d in l.packed or (l,))


@dependent
def _placements(op, defn):
    """Cat along a feature axis with one verified placement per operand. `place_sound` gives the interval only, so a
    part may wrap its operand on non-feature axes alone: it then reads it at the same feature coordinates."""
    if not transport.joins(op, defn) or not all(map(_bare_features, defn.out.args)):
        return None
    out = defn.out
    feature = _features(out.labels)
    if out.ix.out not in feature or any(l.dim is None for l in out.ix.axes):
        return None
    if tuple(l.dim for l in feature) != op.output.dims or len(out.ix.axes) != len(op.inputs):
        return None
    growth = {}
    total = out.ix.out.dim.base_size
    if total is None:
        return None

    def scale(d):
        return growth.setdefault(d.size, len(growth))
    parts = _list(f"{scale(l.dim)} {l.dim.base_size or 0}" for l in out.ix.axes)
    reply = core.ask(f"transport.project place {total} {scale(out.ix.out.dim)} {parts}")
    if reply == "_":
        return None
    limits = iter(Fraction(int(x), total) for x in reply.split())
    return feature.index(out.ix.out), tuple(zip(limits, limits, strict=True))


def _bare_features(t):
    while isinstance(t, term.Move):
        if any(l.sort == term.FEATURE for l in (t.ix.axis, getattr(t.ix, "out", t.ix.axis))):
            return False
        t, = t.args
    return True


@dependent
def _pair_axis(op, defn):
    """Encode all paths, including those outside the candidate half-turn."""
    nodes = term.walk(defn.out)
    labels = _features(defn.out.labels)
    if len(set(labels)) != len(labels) or tuple(l.dim for l in labels) != op.output.dims:
        return None
    indices = {t: j for j, t in enumerate(nodes)}
    axes = {l: j for j, l in enumerate(labels)}
    encoded, candidate = [], None
    for t in nodes:
        if isinstance(t, term.Input):
            if t.labels != defn.out.labels:
                return None
            edge = "i"
        elif isinstance(t, (term.Co, term.Const, term.Buf, term.Pred, term.Stop)):
            edge = "c"
        elif isinstance(t, term.Move):
            if half_pair(t.ix) and t.ix.axis in axes:
                candidate = axes[t.ix.axis]
                edge = f"h {candidate}"
            else:
                edge = "?"
        else:
            return None
        encoded.append(f"{edge} " + _list(indices[a] for a in t.operands))
    if candidate is None:
        return None
    request = f"transport.project pair {candidate} {_list(encoded)} {indices[defn.out]}"
    return candidate if core.ask(request) == "true" else None


def _list(items):
    values = tuple(items)
    return " ".join(map(str, (len(values), *values)))


@dependent
def movement(op, defn):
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
                n, scaled = grid(ix.axis.dim, cut)
                lo, hi = (Fraction(n * v) for v in cut)
                emit(ix.window, f"c {k} {n} {int(scaled)} {lo.numerator} {lo.denominator} {hi.numerator} {hi.denominator}")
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
    tokens = iter(movement(op, defn).split())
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
            if (placed := _placements(op, defn)) is not None:
                axis, spans = placed
                return lineage.merged(lineage.placed(read, axis, span)
                                      for read, span in zip(ins, spans, strict=True))
        if len(ins) == 1:
            if resized(out) and (not isinstance(out, term.Move) or not op.attrs.get("input_shape")):
                # A masked reduction or unbound resize lacks a digit map. A placed integer
                # resize goes through the same verified broadcast/radix pass as any view.
                read, = ins
                return lineage.spread(read, op.output.dims)
            moves = instructions(defn)
            if any(map(half_pair, moves)) and not isinstance(out, term.Input):
                read, = ins
                if core.available() and (axis := _pair_axis(op, defn)) is not None:
                    return lineage.paired(read, axis)
                return lineage.spread(read, op.output.dims)
            if isinstance(out, term.Move) and not any(isinstance(ix, term.Aff) and ix.tap for ix in moves):
                read, = ins
                return _moved(op, defn, read) if core.available() else lineage.spread(read, op.output.dims)
    return lineage.merged(lineage.onto(l, t.dims, op.output.dims) if t in carried
                          else lineage.spread(l, op.output.dims) for t, l in zip(op.inputs, ins))


def resized(out):
    return any(isinstance(l.extent, tuple) and l.extent[0] == "resize" for l in out.labels)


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
    if resized(out) and any(l.dim in (dims or ()) and isinstance(l.extent, tuple)
                            and l.extent[0] == "resize" for l in out.labels):
        return None
    if not (isinstance(out, term.Move) or resized(out) or any(map(half_pair, moves))):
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
