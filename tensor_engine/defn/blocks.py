"""Restrict a reader's adjoint to paired feature partitions."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

from .. import core
from ..assumptions import (INPUT_PROPORTIONAL_UPDATE, REPRESENTATIVE_SELECTION,
                           Decided, Decision, Stated)
from ..exponents import mono_max, representation
from . import diff, reads, scalar, term
from .evidence import sequence
from .memo import dependent, term_for


MOMENTS = Stated(
    "contraction block moments",
    "The reader's adjoint sum law (including alignment and noncancellation) holds separately on each nonzero "
    "peer block: after dividing out that block's RMS, the gain has the whole sum's order. This does not follow "
    "from matching cuts: a block with a different positional covariance can cancel or sum coherently. The "
    "reader's whole forward and change moment bounds need not be attained by heterogeneous blocks.")


UNRESOLVED = Stated(
    "concat block gradients undetermined",
    "A reader combines feature joins without a verified common partition and slice adjoint for every use. "
    "Whole-gradient estimates here require representative slices; they need not even bound individual "
    "blocks and do not establish undamped onset.")


def _join(op):
    from ..primitives import of
    if (d := term_for(of(op), op)) is not None:
        out = d.out
        if isinstance(out, term.Move) and isinstance(out.ix, term.Cat) and out.ix.out.sort == term.FEATURE:
            return out
    return None


def _axis(join, out, leaf):
    """Bind the physical Cat label through its logical slot to this particular occurrence in the reader."""
    axis = reads.feature_labels(join.output, out.labels).index(out.ix.out)
    return reads.feature_labels(join.output, leaf.labels)[axis]


def _wire(join, out, leaf, labels, sizes):
    label = _axis(join, out, leaf)
    if label not in labels or not all(isinstance(a, term.Input) for a in out.args):
        return None
    local = {}

    def width(d):
        return sizes.setdefault(d if d.extent is None else d.extent, len(sizes))

    def placement(a, part):
        x = join.inputs[a.index]
        ls = reads.feature_labels(x, a.labels)
        layout = sequence(f"{local.setdefault(l, len(local))} {width(d)}" for l, d in zip(ls, x.dims, strict=True))
        return f"{local.setdefault(part, len(local))} {layout}"

    axes = out.ix.axes or (out.ix.out,) * len(out.args)
    if any(part.dim is None for part in axes):
        return None
    slots = sequence(a.index for a in out.args)
    cuts = sequence(width(part.dim) for part in axes)
    bindings = sequence(placement(a, part) for a, part in zip(out.args, axes, strict=True))
    return f"{labels[label]} {slots} {cuts} {bindings}"


@lru_cache(maxsize=4096)
def _proved(message):
    return core.ask("blocks " + message) == "true"


def _paired(reader, d, i, joins, uses):
    j = 1 - i
    leaves = [n for n in term.walk(d.out) if isinstance(n, term.Input)]
    ports = {n.index: n for n in leaves}
    if len(leaves) != 2 or i not in ports or j not in ports:
        return False
    try:
        adj = diff.adjoint(d).get(i)
        if adj is None:
            return False
        nodes, wire, labels = scalar.program(reader, term.Defn(adj))
        # A Differential sums back to its like operand's shape, not necessarily the einsum result shape.
        shapes = sequence(0 if not isinstance(n, diff.Differential) else
                          n.like.index + 1 if isinstance(n.like, term.Input) else len(reader.inputs) + 1
                          for n in nodes)
        sizes = {}
        sides = [_wire(join, out, ports[k], labels, sizes) for k, (join, out) in enumerate(joins)]
        return None not in sides and _proved(f"{sides[i]} {sides[j]} {uses} {i} {j} {shapes} {wire}")
    except (NotImplementedError, ValueError, core.CoreError):
        return False  # no labelled adjoint or no binding through this placement


@dependent
def _plans(graph, native, length):
    """Count every read, including a loss on the concat and repeated operands of one instruction."""
    from ..primitives import of
    uses = Counter(graph.loss_inputs)
    joins = {}
    for op in graph.ops:
        uses.update(op.inputs)
        if (out := _join(op)) is not None:
            joins[op.output] = (op, out)
    found, pending, forward = {}, set(), {}
    for reader in graph.ops:
        parts = [joins[t] for t in reader.inputs if t in joins]
        if len(parts) < 2:
            continue
        d = term_for(of(reader), reader)
        if d is None or isinstance(d.out, term.Move):
            continue  # a layout does not multiply the joined inputs
        for i, (op, _) in enumerate(parts):
            # Charge the two wires to one single-use join, never rescan a shared wide peer for a narrow one.
            if (native and len(reader.inputs) == 2 and uses[op.output] == 1
                    and len(op.inputs) == len(parts[1 - i][0].inputs) and _paired(reader, d, i, parts, uses[op.output])):
                found[op] = parts[1 - i][0]
                if reader not in forward:
                    nodes, wire, labels = scalar.program(reader, d)
                    leaf = next(n for n in nodes if isinstance(n, term.Input) and n.index == i)
                    forward[reader] = (labels[_axis(op, parts[i][1], leaf)], wire)
            else:
                pending.add(op)
    return found, pending, forward


def _current(graph):
    return _plans(graph, core.available(), len(graph.ops))


def readers(graph):
    return _current(graph)[2]


def disjoint(op, program, zero):
    """The full labelled product vanishes where the nonzero blocks cannot overlap."""
    axis, wire = program
    pairs = zip(*(x.producer.inputs for x in op.inputs), strict=True)
    mask = sequence(f"{int(zero(a))} {int(zero(b))}" for a, b in pairs)
    return core.ask(f"blocks.disjoint {axis} {mask} {wire}") == "true"


def peers(graph):
    return _current(graph)[0]


@dependent
def _permanent(graph, length):
    """The same zero analysis as onset, without assuming any growing parameter still zero."""
    from ..onset import _zeros, zero_params
    frozen = zero_params(graph) - {p for p, param in graph.params.items() if param.trainable}
    zeros = _zeros(graph, {p: p in frozen for p in graph.params})
    return frozenset(t for t, zero in zeros.items() if zero)


def permanent(graph):
    return _permanent(graph, len(graph.ops)) if peers(graph) else frozenset()


def stated(graph, op, premises):
    if REPRESENTATIVE_SELECTION not in premises:
        return premises
    found, pending, _ = _current(graph)
    if op in pending:
        return (*premises, UNRESOLVED)
    if op not in found:
        return premises
    return tuple(s for s in premises if s not in (INPUT_PROPORTIONAL_UPDATE, REPRESENTATIVE_SELECTION)) + (MOMENTS,)


def _comparison(x, whole):
    if x is None or whole is None:
        return "undecided"
    try:
        answer = core.ask(f"blocks.alike {core.encode(representation(x))} {core.encode(representation(whole))}")
    except core.CoreError:
        return "undecided"  # outside the scale codec's limits
    return f"{x} vs {whole}: {answer}"


def whole(join, values):
    """Drop zero energies, not their places in the denominator (CONCAT_FORWARD)."""
    total = join.output.size
    return mono_max(x + (t.size - total) / 2 for t, x in zip(join.inputs, values, strict=True) if x is not None)


def _profile(peer, scale, dead):
    values = [None if t.name in dead else scale(t.name) for t in peer.inputs]
    total = whole(peer, values)
    return ["zero" if x is None else _comparison(x, total) for x in values]


def readings(d):
    """Compare at the actual init, not the steady forward stand-ins of zero starts."""
    from ..errors import DerivationError
    from ..onset import init_forward
    paired = peers(d.graph)
    if not paired:
        return
    try:
        forward = init_forward(d)
    except DerivationError:
        forward = None
    dead = permanent(d.graph)
    reasons = []
    for op, peer in paired.items():
        initial = (_profile(peer, forward.__getitem__, ()) if forward is not None
                   else ["undecided"] * len(peer.inputs))
        training = _profile(peer, d.trained, dead)
        parts = [f"{t.name} paired with {other.name} (init {init}, training {trained})"
                 for t, other, init, trained in zip(op.inputs, peer.inputs, initial, training, strict=True)]
        reasons.append(f"{op.output.name}: " + ", ".join(parts))
    yield Decided("concat block restriction", Decision.DERIVED,
                  f"Adjoints restrict to matching blocks; comparisons to the whole under {MOMENTS.name}: "
                  + "; ".join(reasons))


def pull(peer, scale, g, inactive, *, reported=False):
    """G = gain + RMS(peer), including dilution (CONCAT_FORWARD); the same sum on block i reads RMS(peer_i).
    The core proves restriction commutes with the VJP, not the normalized gain law (MOMENTS)."""
    # The reader used its operand scale (including any zero stand-in); a replay of
    # the reported gradient starts instead from the reassembled, live whole.
    values = [None if t.name in inactive else scale(t) for t in peer.inputs]
    total = whole(peer, values) if reported else scale(peer.output)
    return [None if x is None or total is None else g + (x - total) for x in values]
