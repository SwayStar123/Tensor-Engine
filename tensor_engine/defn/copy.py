"""Project a term (or its transpose) on one slice at a time for Core.Copy.

A slice has a *label*, not a dim name. Permuting copies, in contrast, acts on
all occurrences of a name together, including bound and stored coordinates.
"""
from functools import lru_cache
from operator import index
from typing import NamedTuple

from .. import core
from ..errors import DerivationError
from . import contractions, diff, term
from .memo import dependent, fact
from .reads import feature_labels, interval
from .scalar import _function, _list

UNKNOWN, COTANGENT, WEIGHT, INPUT = range(4)
PACKED, SPLIT, PORT = range(3, 6)    # onset projection only (Core.Copy.regroup)


class Slots(NamedTuple):
    exact: frozenset = frozenset()
    packed: frozenset = frozenset()  # a varying digit and copies in one axis
    split: frozenset = frozenset()   # a split may expose the copies
    zero: bool = False

    def common(self, *others):
        return Slots(self.exact.intersection(*(s.exact for s in others)),
                     self.packed.union(*(s.packed for s in others)),
                     self.split.union(*(s.split for s in others)),
                     self.zero and all(s.zero for s in others))


def _axes(labels):
    return tuple(u for lab in labels for u in lab.packed or (lab,))


def _named(lab):
    return lab.dim.name if lab.dim is not None and lab.sort == term.FEATURE else None


def _storage(op, t, lab):
    for used, slot in zip(t.labels, t.slots):
        if used == lab and slot is not None:
            side, k = slot
            return getattr(op.param, side)[k].name
    return None


@fact
def _rows(t, lab):
    """Intern the slices of a recorded table. A packed axis is one storage index."""
    if callable(t.value):
        return None
    import torch
    table = torch.as_tensor(t.value, dtype=torch.float64, device="cpu")
    if table.ndim > len(t.labels):
        return None
    i = next(i for i, l in enumerate(t.labels) if lab in (l.packed or (l,)))
    j = i - len(t.labels) + table.ndim
    if j < 0 or table.shape[j] <= 1:
        return "0"
    ids = {}
    return _list(ids.setdefault(x.contiguous().numpy().tobytes(), len(ids)) for x in table.unbind(j))


@fact
def _pair(t, axes):
    """Intern a recorded table's slices at each (i, j) of ``axes`` (every label axis on the copy label), row-major
    (None: not two unpacked axes of one extent)."""
    if callable(t.value) or len(axes) != 2 or any(l not in t.labels for l in axes):
        return None
    import torch
    table = torch.as_tensor(t.value, dtype=torch.float64, device="cpu")
    js = [i - len(t.labels) + table.ndim for i, l in enumerate(t.labels) if l in axes]
    if table.ndim > len(t.labels) or min(js) < 0 or table.shape[js[0]] != table.shape[js[1]]:
        return None
    n, ids = table.shape[js[0]], {}
    pairs = table.movedim(js, (0, 1)).reshape(n * n, -1)
    return f"{n} " + _list(ids.setdefault(x.contiguous().numpy().tobytes(), len(ids)) for x in pairs)


def _indices(ix):
    """Axes a move replaces, axes it creates, and whether it can insert entries."""
    if isinstance(ix, term.Radix):
        src, dst = _axes(ix.axes), _axes(ix.outs)
        # A storage pack/unpack keeps each of its logical digits.
        return ((), (), False) if src == dst else (src, dst, False)
    if isinstance(ix, term.Aff):
        # Nonpositive pads only crop, including endpoints rounded from fractions of a storage axis.
        def crop(pad):
            if isinstance(pad, tuple) and len(pad) == 3 and pad[:2] == ("round", ix.axis):
                return pad[2] <= 0
            return isinstance(pad, int) and pad <= 0
        fill = ix.mode == "zeros" and not (ix.tap is None and ix.stride == 1 and crop(ix.lo) and crop(ix.hi))
        return _axes((ix.axis,)), _axes(l for l in (ix.window, ix.tap) if l), fill
    if isinstance(ix, term.Cat):
        return _axes(ix.axes or (ix.out,)), _axes((ix.out,)), False
    if isinstance(ix, term.Bc):
        return (), _axes((ix.axis,)), False
    return _axes((ix.axis,)), (_axes((ix.out,)) if getattr(ix, "out", None) else ()), False


@lru_cache(maxsize=16384)
def _reply(wire):
    return core.ask("copies " + wire)


def placed(layout, rank):
    """Original storage coordinates of the executed axes, also after dropping singleton positions."""
    from ..exponents import ONE
    from ..graph import Dim

    if layout is None:
        return None
    if len(layout) == rank:
        return tuple(range(rank))
    kept = tuple(i for i, e in enumerate(layout) if isinstance(e, (Dim, str)) or e not in (1, ONE))
    return kept if len(kept) == rank else None


@dependent
def slots(x, labels):
    """Logical feature slots, plus physical axes where each label binds a single axis."""
    if any(l.sort == term.STORAGE for l in labels):
        return {}
    result = {l: j for j, l in enumerate(feature_labels(x, labels))}
    layout = x.physical_layout or term.placement(x)
    kept = placed(layout, len(labels))
    if (kept is not None and term.UNPLACED not in labels and all(l.width in (None, 1) for l in labels)
            and (len(layout) == len(labels) or all(l.width == 1 for l in labels if l.sort == term.POSITION))):
        result.update((l, len(x.dims) + j) for l, j in zip(labels, kept) if l.sort != term.FEATURE)
    return result


def _source_extent(op, arg, lab):
    """The executed extent of the indexed axis. Zero on the wire means unknown, not the sample size."""
    from ..graph import exact_count
    if isinstance(arg, term.Input):
        source = op.inputs[arg.index]
        layout = source.physical_layout
        kept = placed(layout, len(arg.labels))
        if kept is not None and lab in arg.labels and all(l.width in (None, 1) for l in arg.labels):
            size = layout[kept[arg.labels.index(lab)]]
            if isinstance(size, (int, tuple)) and (not isinstance(size, tuple) or size[0] == "input"):
                return exact_count(size, positions=op.counts.position_extents if op.counts else None) or 0
        if lab.sort == term.FEATURE and lab.dim is not None:
            return lab.dim.extent or 0
    return 0


def support(op, out, labels, copies=(), shared=False, axis=None, digits=()):
    """Source ids per requested label. A named substitution copies the corresponding input and storage axes."""
    return _project(op, tuple((out, lab) for lab in labels), copies, shared, axis, digits)


@dependent
def _project(op, requests, copies, shared=False, axis=None, digits=()):
    if not core.available():
        return (frozenset({UNKNOWN}),) * len(requests)
    nodes = []

    def emit(node):
        nodes.append(node)
        return len(nodes) - 1

    @lru_cache(None)
    def visit(t, lab):
        return emit(encode(t, lab))

    def regroup(refs, split, pieces):
        return f"r {_list(refs)} {int(split)} {int(pieces)}"

    def piecewise(node, parts=()):
        # A join may forget its parts' dependencies. Retain them: separate constant parts
        # can still be equal. Grouping and selection can expose constant pieces.
        return regroup([emit(node), *parts], True, True) if digits else node

    def apply(edges):
        return "a " + _list(visit(a, l) for a, l in edges)

    def encode(t, lab):
        if lab not in _axes(t.labels):
            return "a 0"
        if isinstance(t, term.Input):
            x = op.inputs[t.index]
            k = slots(x, t.labels).get(lab)
            singleton = k is not None and k < len(x.dims) and x.dims[k].extent == 1
            same = k is not None and (singleton or (k in copies[t.index] if copies else
                                                    axis is not None and _named(lab) == axis))
            if digits:
                d = digits[t.index]
                port = SPLIT if k in d.split else PACKED if k in d.packed else PORT + t.index
                return f"p {port} {int(same)}"
            return f"p {INPUT + t.index} {int(same)}"
        if isinstance(t, term.Param):
            stored = _storage(op, t, lab)
            return f"p {WEIGHT} {int(shared or axis is not None and stored == axis)}"
        if isinstance(t, term.Slot):
            return f"p {COTANGENT} 0"
        if isinstance(t, term.Const) and (rows := _rows(t, lab)) is not None:
            return f"t {rows}"
        if isinstance(t, diff.Transpose):
            # A reduction broadcasts g (the weights of a max/product live outside the transpose).
            if isinstance(t.source, term.Move) and lab in _indices(t.source.ix)[0]:
                return "?"      # a scatter can insert zeros or vary multiplicities
            return apply(((t.grad, lab),))
        if isinstance(t, term.Move):
            ix = t.ix
            src, dst, inserts = _indices(ix)
            if lab in dst:
                if isinstance(ix, term.Cat):
                    axes = ix.axes or (ix.out,) * len(t.args)
                    pairs = tuple(zip(t.args, axes, strict=True))
                    refs = [visit(a, l) for a, axis in pairs for l in axis.packed or (axis,)]
                    if ix.out.packed or len(refs) != len(pairs) or not all(isinstance(a, term.Input) for a in t.args):
                        return piecewise("?", parts=refs)
                    parts = {}
                    ids = _list(parts.setdefault((op.inputs[a.index], a.labels.index(l)), len(parts))
                                for a, l in pairs)
                    return piecewise(f"j {ids} {_list(refs)}", parts=refs)
                a, = t.args
                if digits and isinstance(ix, term.Radix):
                    return regroup((visit(a, l) for l in src), len(dst) > 1, False)
                if isinstance(ix, term.Gat) and isinstance(ix.ids, tuple) and ix.ids and not ix.axis.packed:
                    keys = _list(map(index, ix.ids))
                    size = _source_extent(op, a, ix.axis)
                    return piecewise(f"g {size} {keys} {visit(a, ix.axis)} {int(bool(digits))}")
                if digits and isinstance(ix, (term.Aff, term.Gat, term.Mod)):
                    # A restriction may expose one block. Padding is an additional unknown source.
                    refs = [visit(a, l) for l in src]
                    if inserts:
                        refs.append(emit("?"))
                    # A strided window can expose pre-existing pieces, but each tap advances
                    # with the window. It does not pack a repeated digit into that axis.
                    return regroup(refs, True, not isinstance(ix, term.Aff))
                return "?" if inserts else apply((a, l) for l in src)
        if isinstance(t, term.Red) and t.first is not None:
            return apply(((t.arg, lab), (t.first, lab)))
        if isinstance(t, term.Sel) and lab == t.along:
            return "?"
        if isinstance(t, term.Co) and isinstance(t.attr, tuple) and lab in t.attr:
            return "?"          # reads along its labels (a first eligible winner), not one slice at a time
        if isinstance(t, term.Ein) and copies and len(t.args) == 2 and len(over := contractions.summed(t)) == 1:
            from ..primitives import of
            for w, v in (t.args, t.args[::-1]):
                if isinstance(w, term.Input) and over[0] in w.labels and lab in w.labels:
                    x = op.inputs[w.index]
                    if x.producer and over[0] in feature_labels(x, w.labels):
                        k = feature_labels(x, w.labels).index(over[0])
                        fixed = k in of(x.producer).fixed_sums(x.producer)
                        return f"m {visit(w, lab)} {visit(v, lab)} {visit(v, over[0])} {int(fixed)}"
        if isinstance(t, (term.Co, term.Ein, term.Red, term.Move, term.Stop, term.Sel, term.Fold)):
            return apply((a, lab) for a in t.operands)
        return "?"              # draw, predicate, buffer, unanalysed recurrence

    outs = _list(visit(out, l) for out, l in requests)
    reply = iter(_reply(f"slices {_list(nodes)} {outs}").split())
    return tuple(frozenset(int(next(reply)) for _ in range(int(next(reply)))) for _ in requests)


def constant_slots(op, defn, copies, shared=False):
    """Copies in this state, including along separately placed positions."""
    if defn is None:
        return Slots()
    axes = slots(op.output, defn.out.labels)
    deps = support(op, defn.out, tuple(axes), tuple(c.exact for c in copies), shared, None, tuple(copies))
    by_slot = dict(zip(axes.values(), deps))
    return Slots(frozenset(k for k, s in by_slot.items() if not s),
                 frozenset(k for k, s in by_slot.items() if PACKED in s),
                 frozenset(k for k, s in by_slot.items() if SPLIT in s))


def routes(terms):
    """The executed DAG, including a Fold's step. A JetShift handles its own internal reductions."""
    nodes = {op: term.walk(d.out) if d is not None and d.centres is None else () for op, d in terms.items()}
    # Products, contractions and other joins need the guard even in a
    # graph with no additive instruction.
    return nodes if any(isinstance(t, term.Red) and t.how in ("mean", "sum")
                        for ts in nodes.values() for t in ts) else {}


def _sum(t):
    return isinstance(t, term.Co) and t.fn in ("add", "sub")


def _profiles(op, nodes, copies):
    """Only absence of support certifies a shift. Possible copies can flag reductions."""
    groups = {}
    for t in nodes:
        if isinstance(t, term.Red) and t.how in ("mean", "sum") and t.over:
            groups[t] = [(t.arg, t.over)]
        elif isinstance(t, term.Move) and isinstance(t.ix, term.Cat):
            groups[t] = [(t, _axes((t.ix.out,)))]
        elif _sum(t):
            groups[t] = [(a, _axes(t.labels)) for a in t.args]
    if not groups:
        return {}
    exact = tuple(copies[t.name].exact for t in op.inputs)
    possible = tuple(copies[t.name].exact | copies[t.name].split for t in op.inputs)
    result = {}
    for reduction, mask in ((True, possible), (False, exact)):
        part = {t: pairs for t, pairs in groups.items() if isinstance(t, term.Red) == reduction}
        if part:
            requests = tuple((a, l) for pairs in part.values() for a, axes in pairs for l in axes)
            rows = iter(_project(op, requests, mask))
            result.update({t: [[next(rows) for _ in axes] for _, axes in pairs] for t, pairs in part.items()})
    return result


def _axis_facts(op, a, axes, rows):
    """Report exact extents only on labels actually read from an external port."""
    port = isinstance(a, term.Input) and op.inputs[a.index].producer is None
    return _list(f"{_source_extent(op, a, l) if port and l in a.labels else 0} {int(not row)}"
                 for l, row in zip(axes, rows, strict=True))


def _axis_tag(labels, lab):
    """One-based physical axis from the right, zero for an unbound or packed run."""
    if lab not in labels or lab.sort != term.FEATURE or lab.packed:
        return 0
    at = labels.index(lab)
    if any(l.sort != term.FEATURE or l.packed for l in labels[at:]):
        return 0
    return len(labels) - at


def _path_node(op, t, values, profiles):
    """Encode the executed constructor and its certified inputs, not an operation identity."""
    import math
    from fractions import Fraction
    from .bounds import CountRatio, NominalCount

    if isinstance(t, term.Fac):
        q = op.attrs.get("base_factor", 1.)
        return "lit " + core._fraction(Fraction(q)) if math.isfinite(q) else "scalar ? 0"
    if isinstance(t, term.Const) and not t.labels:
        if isinstance(t.value, (CountRatio, NominalCount)):
            return "lit 1 1"   # strictly positive count factors
        if type(t.value) in (float, int, Fraction) and math.isfinite(t.value):
            return "lit " + core._fraction(Fraction(t.value))
    if isinstance(t, term.Ein):
        from ..param_geometry import is_lookup_input
        over = contractions.summed(t)

        def factor(a):
            lookup = (isinstance(a, term.Input) and a.one_hot and is_lookup_input(op.inputs[a.index])
                      and all(l in over for l in feature_labels(op.inputs[a.index], a.labels)))
            return f"{int(lookup)} {values[a]}"
        return "contract " + _list(factor(a) for a in t.args)
    if isinstance(t, (term.Red, term.Move)) and t in profiles:
        support, = profiles[t]
        deps = _list(s for row in support for s in row)
        if isinstance(t, term.Red):
            tag = _axis_tag(t.arg.labels, t.over[0]) if len(t.over) == t.groups == 1 else 0
            return f"reduce {values[t.arg]} {deps} {tag}"
        tag = _axis_tag(t.labels, t.ix.out)
        parts = t.ix.axes or (t.ix.out,) * len(t.args)
        if any(_axis_tag(a.labels, l) != tag for a, l in zip(t.args, parts, strict=True)):
            tag = 0
        return f"join {_list(values[a] for a in t.args)} {deps} {tag}"
    if isinstance(t, term.Move):
        a, = t.args
        src, dst, inserts = _indices(t.ix)
        kept = _list(_axis_tag(a.labels, l) for l in a.labels if l not in src and l not in dst
                     and l in t.labels and _axis_tag(a.labels, l) == _axis_tag(t.labels, l))
        if isinstance(t.ix, term.Aff):
            ends = interval(t.ix)
            if ends is not None and all(isinstance(e, (int, Fraction)) for e in ends):
                lo, hi = (core._fraction(Fraction(e)) for e in ends)
                port = isinstance(a, term.Input) and op.inputs[a.index].producer is None
                n = _source_extent(op, a, t.ix.axis) if port and t.ix.axis in a.labels else 0
                return f"interval {values[a]} {n} {lo} {hi} {kept}"
        return f"move {values[a]} {int(inserts)} {kept}"
    if _sum(t):
        # The core checks that the port is free and the extent is at
        # least two. Never send nonempty support as a variation witness.
        axes = _axes(t.labels)
        masks = (_axis_facts(op, a, axes, rows) for a, rows in zip(t.args, profiles[t], strict=True))
        return " ".join((t.fn, *(values[a] for a in t.args), *masks))
    if isinstance(t, term.Co) and t.fn == "mul":
        a, b = t.args
        return f"mul {values[a]} {values[b]} {int(not a.labels)} {int(not b.labels)}"
    if isinstance(t, term.Co) and t.fn in ("neg", "sq"):
        return " ".join((t.fn, *(values[a] for a in t.args)))
    args = _list(values[a] for a in t.operands)
    fn = _function(t) if isinstance(t, term.Co) else "?"
    return f"scalar {fn} {args}"


def guard_reductions(graph, routes, copies, zero, shared):
    """Check each meeting of marked paths in the executed DAG. The core
    needs a joint witness, never equality of summaries or independent
    existential witnesses on potentially disjoint coordinates."""
    import math
    from fractions import Fraction
    from ..graph import DENSE
    from ..primitives.base import parameter_law
    from . import alternating

    if not core.available():
        raise DerivationError(f"{core.UNAVAILABLE.name}: cannot check copied reduction paths")
    roots = {}
    for t in graph.tensors.values():
        if t.producer is None:
            dense = int(t.encoding == DENSE and t.origin == "data")
            roots[t] = _reply(f"route source {dense} {dense} 1")
    fixed = zero | graph.fixed_inits
    for p in graph.params.values():
        # As in the derivation, assume ordinary independent-entry draws
        # (default Gaussian, with joint support at zero and positive entries).
        # The graph does not certify that support for alternate executors
        # such as orthogonal init. Sign symmetry alone would not suffice.
        law = parameter_law(p.init_use) if p.init_use is not None and p.name not in fixed else None
        if p.name in shared and law == "const":
            q = p.init_constant if p.init_constant is not None else 1.
            if math.isfinite(q):
                roots[p] = _reply("route lit " + core._fraction(Fraction(q)))
                continue
        roots[p] = _reply(f"route source 0 {int(law == 'normal')} 0")
    for op, nodes in routes.items():
        projection = alternating.checked(op, nodes[-1], frozenset(), core.available()) if nodes else None
        profiles = _profiles(op, nodes, copies)
        if projection is not None or not nodes:
            args = [roots[t] for t in op.inputs]
            if op.param is not None:
                args.append(roots[op.param])
            if projection is not None:
                # The verified alternating schedule has a positive output.
                # Preserve all incoming and internal copied reductions.
                labels = nodes[-1].labels
                row = feature_labels(op.output, labels)[projection.row]
                tag = _axis_tag(labels, row) if projection.fixed else 0
                sums = _list(_list(s for group in groups for row in group for s in row)
                             for t, groups in profiles.items() if isinstance(t, term.Red))
                result = _reply(f"route normalized {_list(args)} {sums} {tag}")
            else:
                result = _reply(f"route scalar ? {_list(args)}")
        else:
            values = {}
            for t in nodes:
                if isinstance(t, term.Input):
                    result = roots[op.inputs[t.index]]
                elif isinstance(t, term.Param) and op.param is not None:
                    result = roots[op.param]
                elif isinstance(t, (term.Stop, term.Fold)):
                    source, = t.operands
                    result = values[source]
                else:
                    node = _path_node(op, t, values, profiles)
                    result = _reply(f"route {node}")
                if result == "?":
                    break
                values[t] = result
        if result == "?":
            raise DerivationError(f"{op.output.name}: paths through a copied reduction need a joint nonzero witness")
        roots[op.output] = result
        if copies[op.output.name].zero:
            roots[op.output] = _reply(f"route zero {roots[op.output]}")


def guard_release(graph, lost, first, dead):
    """Losing a copy proof alone does not establish a contrast. Require a live pullback through
    the shift and a newly moving parameter reached only through that slot. As elsewhere in onset,
    the update acts on its gradient and other changes do not exactly cancel it (genericity)."""
    from collections import Counter

    uses = Counter(t for op in graph.ops for t in op.inputs)
    uses.update(graph.loss_inputs)
    reads = Counter(op.param.name for op in graph.ops if op.param)
    exclusive = {}
    for op in graph.ops:
        if op in lost and (dead[op.output.name] or not exclusive.get(op.inputs[lost[op]], False)):
            raise DerivationError(f"{op.output.name}: whether the first move breaks the copies is not derived; "
                                  "no exclusive live gradient path through its centring")
        # A folded stream can also be read by the next block.
        count = uses[op.output] if op.stream_role is None else 0
        name = op.param.name if op.param else None
        parents = _list(int(exclusive.get(t, False)) for t in op.inputs)
        exclusive[op.output] = core._truth(_reply(f"exclusive {count} {reads[name]} {int(name in first)} {parents}"))


def covered(axes, copies):
    return core._truth(_reply(f"covered {_list(axes)} {_list(copies)}"))


def flow(op, defn, copies, shared):
    if defn is None or not op.output.dims:
        return frozenset()
    out = defn.out
    if not any(copies) and not isinstance(out, term.Move):
        return frozenset()
    if not core.available():
        # Unknown is not absent: `onset` refuses on copies, the deviation flow drops them.
        if any(copies) or not _views_input(out):
            raise DerivationError(f"{op.output.name}: {core.UNAVAILABLE.name}: cannot track copies")
        return frozenset()
    if any(l.sort == term.STORAGE for l in out.labels):
        return frozenset()
    labels = tuple(feature_labels(op.output, out.labels))
    deps = support(op, out, labels, tuple(copies), shared)
    return frozenset(k for k, s in enumerate(deps) if not s)


def _views_input(t):
    """A view of one term input that neither broadcasts nor joins: it makes no copies its input lacks."""
    while isinstance(t, term.Move) and len(t.args) == 1 and not isinstance(t.ix, (term.Bc, term.Cat)):
        t, = t.args
    return isinstance(t, term.Input)


def paired(op, axis):
    """Only this matrix occurrence maps constant streams to constant streams under the joint permutation null."""
    from .fold import transport
    w = transport(op)
    return frozenset(w.deferred) if w and w.source.dim.name == axis else frozenset()


def alike(op, defn, axis):
    if defn is None or not core.available():
        return False
    out = defn.out
    labels = tuple(l for l in _axes(out.labels) if _named(l) == axis)
    return not any(support(op, out, labels, (), False, axis))


@dependent
def permutes(op, defn, axis):
    if defn is None or not core.available():
        return False

    def named(l):
        return int(_named(l) == axis)

    def actions():
        for t in term.walk(defn.out):
            if isinstance(t, term.Param):
                for l in t.labels:
                    yield f"p {int(_storage(op, t, l) == axis)} {named(l)}"
            elif isinstance(t, term.Move) and not isinstance(t.ix, term.Bc):
                src, dst, _ = _indices(t.ix)
                yield "i " + _list(map(named, src + dst))
            elif isinstance(t, term.Red):
                if t.first is not None:
                    yield "i " + _list(map(named, t.over + t.first.labels))
                elif t.groups != 1:
                    yield "i " + _list(named(l) for l in t.over if l in t.labels)
                else:
                    yield "s"
            elif isinstance(t, term.Sel):
                yield f"i 1 {named(t.along)}"
            elif isinstance(t, term.Const) and (pair := _pair(t, tuple(l for l in _axes(t.labels) if named(l)))):
                yield f"e 1 {pair}"     # its only two axes on the label: permuted together
            elif isinstance(t, (term.Pred, term.Buf, term.Draw, term.Const)):
                for l in _axes(t.labels):
                    rows = _rows(t, l) if isinstance(t, term.Const) else None
                    yield f"i 1 {named(l)}" if rows is None else f"t {named(l)} {rows}"
            elif isinstance(t, term.Rec):
                yield "i 1 1"
            else:
                yield "s"
    return core._truth(_reply("permute 1 " + _list(actions())))


def broadcasts(op, defn):
    """Dropping a source would omit the entire flow, not just forgo a copy equality."""
    axes = _broadcasts(op, defn)
    if axes and not core.available():
        raise DerivationError(f"{op.output.name}: {core.UNAVAILABLE.name}: cannot track broadcast copies")
    return axes


@dependent
def _broadcasts(op, defn):
    """Pure broadcasts from an input, possibly packing a copy digit behind a source digit."""
    if defn is None:
        return ()
    out = t = defn.out
    axes = {}
    while isinstance(t, term.Move):
        if len(t.args) != 1:
            return ()
        arg, = t.args
        match t.ix:
            case term.Bc(axis=l):
                axes[l] = None
            case term.Radix(axes=(src, digit), outs=(packed,)) if (
                    isinstance(arg, term.Move) and isinstance(arg.ix, term.Bc) and arg.ix.axis == digit):
                axes[packed] = src
                arg, = arg.args
            case _:
                return ()
        t = arg
    if not axes or not isinstance(t, term.Input):
        return ()
    ins = feature_labels(op.inputs[t.index], t.labels)
    outs = feature_labels(op.output, out.labels)
    return tuple((j, None if axes[l] is None else (t.index, ins.index(axes[l])))
                 for j, l in enumerate(outs) if l in axes and (axes[l] is None or axes[l] in ins))


@fact
def _pull_program(x, y):
    """Pointwise VJP paths over the same seed and weight, once per DAG node. Reordering is not a sum."""
    nodes, refs = [], {}
    seed = weight = None
    for t in term.walk(term.Ein((), (x, y))):
        match t:
            case term.Slot():
                if seed is not None and seed is not t:
                    return None
                seed, node = t, "g"
            case term.Co(fn="add", args=(a, b)) if a in refs and b in refs and a.labels == b.labels == t.labels:
                node = f"+ {refs[a]} {refs[b]}"
            case diff.Differential(args=(a, c)) if (
                    a in refs and set(a.labels) == set(t.labels) and set(c.labels) <= set(t.labels)):
                match c:
                    case term.Param():
                        if weight is not None and weight is not c:
                            return None
                        weight, node = c, f"* {refs[a]}"
                    case term.Const(labels=(), value=1):
                        refs[t] = refs[a]
                        continue
                    case term.Const(labels=(), value=-1):
                        node = f"- {refs[a]}"
                    case _:
                        continue
            case _:
                continue
        refs[t] = len(nodes)
        nodes.append(node)
    if x in refs and y in refs:
        return f"anchor {_list(nodes)} {refs[x]} {refs[y]}"
    return None


def anchor(adjoints, i):
    """An adjoint with just the weighted path: use its scale for dJ g, not the whole J g."""
    for j, adj in adjoints.items():
        if j is not None and j != i and (wire := _pull_program(adjoints[i], adj)) and core._truth(_reply(wire)):
            return j
    return i
