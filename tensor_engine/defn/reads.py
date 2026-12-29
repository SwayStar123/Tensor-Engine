"""What a primitive's term says of its reads: per input its `index_maps.Map`, the dims it stays local along
(`Primitive.local_along`), whether it sums its key axis away (`Primitive.key_consumed`), all composed in the verified
core (`Core/Term.lean`, `reads.term`); and which axes index one coordinate space (`Primitive.axis_links`: the slots
one label names). Without the core every read is the top: `index_maps.unknown`, no locality, no key consumed."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction

from .. import core
from ..activations import ACTIVATIONS, resolve
from ..assumptions import DROPOUT_EVAL_SUPPORT
from ..errors import DerivationError
from ..graph import Dim, Op, exact_count
from ..index_maps import IndexMap, Map, ask, unknown
from . import term
from .memo import dependent

SORTS = {term.BATCH: "b", term.POSITION: "p", term.KEY: "k", term.FEATURE: "f", term.ENTRIES: "e"}
RELATIONS = {"identity": "identity", "pfx": "prefix", "across": "across", "all": "all", "top": "top"}


@dataclass(frozen=True)
class Reads:
    """An op's derived reads: its `IndexMap`, per input its dims' `local_along` verdicts (by dim, then one for a dim it
    lacks) and whether its key axis is summed away."""
    index_map: IndexMap
    local: tuple[tuple[dict, bool | None], ...]
    key_consumed: tuple[int, ...]

    def local_along(self, op: Op, dim, index: int) -> bool | None:
        own, absent = self.local[index]
        if dim in own or absent is None:
            return own.get(dim, absent)
        # A broadcast cannot keep an input coordinate on an axis only the output holds.
        return absent and dim not in op.output.dims


def feature_labels(t, labels: tuple) -> list:
    """Physical labels in logical slot order, unpacking each storage axis exactly once."""
    physical = [u for lab in labels if lab.sort == term.FEATURE for u in lab.packed or (lab,)]
    slots = term.feature_order(t.dims, tuple(l.dim for l in physical))
    return [lab for _, lab in sorted(zip(slots, physical, strict=True))]


@dependent
def _inputs(defn: term.Defn) -> dict[int, term.Input]:
    return {t.index: t for t in term.walk(defn.out) if isinstance(t, term.Input)}


def _unplaced(defn):
    """Storage coordinates with no binding to the graph's axes cannot establish a read."""
    return any(l.sort == term.STORAGE or l == term.UNPLACED for t in _inputs(defn).values() for l in t.labels)


@dependent
def _encode(op: Op, defn: term.Defn, query="reads.term", *, tiles=None) -> str:
    return _wire(op, defn, query, tiles, False)[0]


def valued(op: Op, defn: term.Defn, query="term", *, axes=()) -> tuple[str, tuple[term.Label, ...]]:
    """The term's wire with each node's value data (`Core/TermEvalApi.lean`), and its labels in wire order."""
    return _wire(op, defn, query, None, True, axes)


def _literal(value):
    # Const.resolve calls callbacks first, even numeric subclasses. Only encode plain literals.
    return type(value) in (int, Fraction) or type(value) is float and math.isfinite(value)


def _value(t, label, *, value_only=False) -> str:
    """A node's value data: a leaf's source (a scalar constant exactly), a reduction's kind, a zero-padded affine move's
    tap order, a predicate's expression (``label``: a label's wire index); `_` for none."""
    if value_only and isinstance(t, term.Co) and t.fn == "clamp" and _literal(t.attr):
        return f"c {core._fraction(Fraction(t.attr))}"
    if isinstance(t, term.Param):
        return "p" if value_only or t.differential is None else "_"
    if isinstance(t, term.Fac):
        return "f"
    if type(t) is term.Const and _literal(t.value):
        return f"c {core._fraction(Fraction(t.value))}"
    if isinstance(t, (term.Const, term.Buf)):
        return "b"
    if (isinstance(t, term.Red) and (value_only or t.groups == 1)
            and (t.how in ("sum", "mean") or t.how == "max" and t.first is None)):
        return t.how
    if isinstance(t, term.Move) and isinstance(t.ix, term.Aff):
        if value_only:
            return f"c {core._fraction(Fraction(t.ix.fill))}" if _literal(t.ix.fill) else "_"
        if t.ix.mode == "zeros" and _literal(t.ix.fill) and t.ix.fill == 0:
            return f"aff {int(t.ix.reverse)}"
    if isinstance(t, term.Pred) and (e := _ix(t.pred, label)) is not None:
        return f"pred {e}"
    return "_"


_BIN = {"<=": "<=", "<": "<", "=": "=", "add": "+", "mul": "*", "floordiv": "/", "mod": "%", "and": "&"}
_RELATIONS = ("<=", "<", "=", "and")


def _ix(e, label) -> str | None:
    """A predicate expression (`Core/TermEvalApi.lean`), or None outside its grammar."""
    if isinstance(e, term.Label):
        return None if e.packed else f"l {label(e)}"
    if isinstance(e, int) and not isinstance(e, bool):
        return f"i {e}"
    if not isinstance(e, tuple) or not e:
        return None
    op, *args = e
    if op == "size":
        return None if not isinstance(args[0], term.Label) or args[0].packed else f"s {label(args[0])}"
    if op == "coord":
        return _ix(args[0], label)
    if op == "floor32":
        inner = _ix(args[0], label)
        return None if inner is None else f"f {core._fraction(Fraction(args[1]))} {inner}"
    if op == "table":
        # one integer axis: Lean reads off its end as 0 and wraps a negative index once, torch raises or wraps
        import torch
        data = torch.as_tensor(args[0])
        if data.is_floating_point() or data.dtype == torch.bool or data.ndim != 1 or len(args) != 2:
            return None
        inner = _ix(args[1], label)
        values = data.tolist()
        return None if inner is None else " ".join(["t", str(len(values)), *map(str, values), inner])
    # run.py's `and` is bitwise: Lean's logical one agrees only on relations (0 or 1)
    if op == "and" and not all(isinstance(a, tuple) and a and a[0] in _RELATIONS for a in args):
        return None
    if op in _BIN and len(args) >= 2 and (len(args) == 2 or op in ("add", "mul", "and")):
        parts = [_ix(a, label) for a in args]
        if None in parts:
            return None
        out = parts[0]
        for p in parts[1:]:
            out = f"{_BIN[op]} {out} {p}"
        return out
    return None


def boundary(axis, fraction):
    """Fixed extents use the executed rounded boundary; growing axes retain their limiting fraction."""
    n = axis.dim.extent if axis.dim is not None else None
    return Fraction(round(n * fraction), n) if n else Fraction(fraction)


# The wire describes these exact constructors, not subclasses with different evaluation or shapes.
# Coordinate predicates need their own broadcast map if a prior instruction resized a label.
VALUE_NODES = {term.Input, term.Param, term.Const, term.Fac, term.Buf, term.Draw, term.Sel,
                term.Co, term.Red, term.Move, term.Ein, term.Stop}
CONSTRUCTORS = VALUE_NODES | {term.Pred, term.Slot, term.Fold, term.Rec}
_BUILTINS = ACTIVATIONS.copy()


def _degree_kernel(fn) -> str | None:
    """Use a validated family name; the degree theorem allows any fixed node-local slope."""
    # Until torch_ops is loaded its table comes from the registry.
    table = getattr(sys.modules.get("tensor_engine.torch_ops"), "ACTIVATIONS", {})
    family, member, _ = fn.partition("@")
    original = _BUILTINS.get(family)
    if original is None:
        return fn if family not in ACTIVATIONS and fn not in ACTIVATIONS and fn not in table else None
    current = ACTIVATIONS.get(family)
    if current is None or current.torch is not original.torch:
        return None
    if not member:
        return fn if fn not in table or table[fn] is resolve(original.torch) else None
    if current.parameter is not original.parameter or fn in ACTIVATIONS or fn in table:
        return None
    try:
        ACTIVATIONS[fn]  # The registry validates the parameter and constructs the member.
    except (KeyError, ValueError):
        return None
    return family


def _wire(op, defn, query, tiles, values, axes=()):
    labels = {lab: i for i, lab in enumerate(axes)}
    nodes = term.walk(defn.out)
    if axes:
        # TermEval indexes supplied leaves by node. Give them stable addresses across operand permutations.
        nodes = sorted(nodes, key=lambda x: not isinstance(x, term.Param))
    ids = {id(t): k for k, t in enumerate(nodes)}

    def ls(labs) -> str:
        if query != "degrees":  # Value indexing uses the physical (possibly packed) axis.
            labs = tuple(u for lab in labs for u in lab.packed or (lab,))
        return " ".join([str(len(labs)), *(str(labels.setdefault(lab, len(labels))) for lab in labs)])

    def ns(ts) -> str:
        return " ".join([str(len(ts)), *(str(ids[id(t)]) for t in ts)])

    def size(e):
        if isinstance(e, term.Label):
            return f"a {labels[e]}" if e in labels else "_"
        if isinstance(e, Dim):
            return f"d {core._name(e.name)}"
        if isinstance(e, int):
            return f"i {e}"
        if isinstance(e, tuple) and len(e) == 3:
            fn, a, b = e
            if fn == "round" and a in labels:
                q = boundary(a, b)
                return f"r {labels[a]} {q.numerator} {q.denominator}"
            if fn in ("add", "mul", "floordiv"):
                symbol = {"add": "+", "mul": "*", "floordiv": "/"}[fn]
                return f"{symbol} {size(a)} {size(b)}"
        return "_"

    def movement(t):
        ix = t.ix
        a = ids[id(t.args[0])]
        if isinstance(ix, term.Cat):
            axes = ix.axes or (ix.out,) * len(t.args)
            return " ".join(f"{ids[id(x)]} {ls((axis,))} part {labels[ix.out]} {i} {ls(axes)}"
                            for i, (axis, x) in enumerate(zip(axes, t.args, strict=True)))
        if isinstance(ix, term.Radix):
            return f"{a} {ls(ix.axes)} radix {ls(ix.outs)}"
        if isinstance(ix, term.Bc):
            return f"{a} 0 bc"
        edge = f"{a} {ls((ix.axis,))}"
        if isinstance(ix, term.Aff):
            frames = ix.frames()
            data = " ".join(size(v) for frame in frames for v in frame)
            return f"{edge} aff {labels[ix.window]} {labels.get(ix.tap, '_')} {len(frames)} {data}"
        if isinstance(ix, term.Mod):
            return f"{edge} roll {labels[ix.out]} {size(ix.shift)} {int(ix.extent is not None)}"
        if isinstance(ix, term.Drop):
            return f"{edge} pick 0"
        if isinstance(ix.ids, int):
            return f"{edge} pick {ix.ids}"
        if isinstance(ix.ids, slice):
            bounds = (ix.ids.start, ix.ids.stop, ix.ids.step)
            return f"{edge} slice {labels[ix.out]} " + " ".join("_" if k is None else str(k) for k in bounds)
        return f"{edge} gather {labels[ix.out]} {len(ix.ids)} " + " ".join(map(str, ix.ids))

    def table(t, own):
        data = t.value
        if isinstance(t, term.Const) and not callable(data):
            import torch
            values = torch.as_tensor(data, dtype=torch.float64, device="cpu")
            if values.ndim == len(t.labels) and values.numel() and values.isfinite().all():
                matrix = len(t.labels) == 2 and all(l.sort == term.POSITION for l in t.labels)
                if not matrix:
                    slots = [j for j, lab in enumerate(t.labels) if lab.sort != term.FEATURE]
                    features = [j for j, lab in enumerate(t.labels) if lab.sort == term.FEATURE]
                    rows = math.prod(values.shape[j] for j in slots)
                    values = values.permute(*slots, *features).reshape(rows, -1)
                entries = values.tolist()
                tag = "matrix" if matrix else "fixed"
                return " ".join([tag, own, str(len(entries)),
                                 *(" ".join([str(len(row)), *(core._fraction(Fraction(x)) for x in row)])
                                   for row in entries)])
        # A buffer is sized by its declaration, not by inspecting a run.
        rows = op.attrs.get("table_rows")
        return f"buffer {own} " + ("_" if rows is None else str(rows))

    bands = set()

    def node(t) -> str:
        own = ls(t.labels)
        if values and type(t) not in (VALUE_NODES if query == "degrees" else CONSTRUCTORS):
            return f"opaque {own} 0"
        if isinstance(t, term.Input):
            # Env.input has one coordinate representation per slot, not one per read.
            if query == "degrees" and t.labels != leaves[t.index].labels:
                return f"opaque {own} 0"
            return f"in {t.index} {own}"
        if isinstance(t, term.Slot):
            return f"slot {own}"
        if isinstance(t, term.Draw):
            return f"draw {own}"
        if isinstance(t, term.Stop):
            return f"stop {own} {ids[id(t.arg)]}"
        if isinstance(t, term.Fold):
            return f"fold {own} {ids[id(t.step)]} {ids[id(t.stream)]}"
        if (isinstance(t, term.Const) and not t.labels and type(t.value) is float
                and math.isinf(t.value) and t.value < 0):
            return "masked"
        if query == "degrees" and isinstance(t, (term.Const, term.Buf)):
            if isinstance(t, term.Const) and not callable(t.value) and not _literal(t.value):
                return f"opaque {own} 0"
            return f"leaf {own}"
        if isinstance(t, term.Const) and t.like is not None:
            return f"shape {own} {ids[id(t.like)]}"
        if isinstance(t, (term.Const, term.Buf)) and any(l.sort in (term.POSITION, term.KEY) for l in t.labels):
            return table(t, own)
        if isinstance(t, term.Pred):
            fn, *args = t.pred
            if fn == "coord" and isinstance(args[0], term.Label):
                return f"pred {own} coord {labels[args[0]]}"
            if fn == "<=" and all(isinstance(a, term.Label) for a in args):
                return f"pred {own} 1 {labels[args[0]]} {labels[args[1]]}"
            match t.pred:
                case ("and", ("<=", i, j), ("<", m, ("add", n, width))):
                    if all(isinstance(a, term.Label) for a in (i, j, m, n)) and isinstance(width, (Dim, int)):
                        bands.add(i)
                        return f"pred {own} band {labels[i]} {labels[j]} {labels[m]} {labels[n]} {size(width)}"
            return f"pred {own} 0"
        if isinstance(t, (term.Param, term.Fac, term.Const, term.Buf)):
            return f"leaf {own}"
        if isinstance(t, term.Ein):
            return f"ein {own} {ns(t.args)}"
        if isinstance(t, term.Co):
            # A tensor attribute can broadcast beyond the operands' grid.
            fn = t.fn
            if query == "degrees":
                fn = _degree_kernel(fn)
                if fn is None or t.attr is not None and not _literal(t.attr):
                    return f"opaque {own} {ns(t.args)}"
            return f"co {own} {core._name(fn)} {ns(t.args)}"
        if isinstance(t, term.Red):
            additive = t.how == "sum"
            if query == "reads.member":
                additive = t.groups == 1 and t.how in ("sum", "mean")
            tag = "sum" if additive else "red"
            return f"{tag} {own} {ls(t.over)} {ids[id(t.arg)]}"
        if isinstance(t, term.Sel):
            return f"sel {own} {labels.setdefault(t.along, len(labels))} {ids[id(t.arg)]}"
        if isinstance(t, term.Move):
            if query == "degrees":
                return f"route {own} {ns(t.args)}"
            return f"move {own} {len(t.args)} {movement(t)}"
        if isinstance(t, term.Rec):
            if t.reverse:
                raise DerivationError("cannot issue forward reads for a reversed recurrence")
            return f"rec {own} {ns(t.args)} {ids[id(t.state)]} {ns(t.at)} {ids[id(t.next)]} {ids[id(t.out)]}"
        raise TypeError(f"{op.kind}: no read encoding of {type(t).__name__}")

    leaves = _inputs(defn)
    body = [node(t) for t in nodes]

    def dims(t, labs) -> str:
        pairs = zip(t.dims, feature_labels(t, labs))
        slots = (f"{core._name(d.name)} {labels.setdefault(lab, len(labels))}" for d, lab in pairs)
        return " ".join([str(len(t.dims)), *slots])

    scales = {}

    def label(lab):
        base = lab.dim.base_size or 0 if lab.dim is not None else 0
        scale = 0 if lab.dim is None else 1 if not lab.dim.size.powers else scales.setdefault(
            lab.dim.size, len(scales) + 2)
        extent = lab.dim if lab.extent == "infer" and lab.dim is not None else lab.extent
        if isinstance(extent, Dim) and extent.extent is not None:
            extent = extent.extent
        if lab.sort == term.FEATURE and isinstance(extent, Dim) and isinstance(op, Op) and op.counts is not None:
            unit = op.counts.multiples.get(extent.name, 1)
            if unit > 1:
                extent = ("mul", unit, ("floordiv", extent, unit))
        if tiles and lab == tiles[0]:
            cells = sorted(tiles[1])
            data = " ".join(core._fraction(q) for cell in cells for q in cell)
            return f"tiles {base} {scale} {size(extent)} {len(cells)} {data}"
        if lab.sort == term.KEY and lab in bands:
            from ..primitives.base import own_pairs, visible_keys
            sources = [x for x in leaves.values() if lab in x.labels]
            if len(sources) == 1:
                q = next((l for l in sources[0].labels if l.sort == term.POSITION), None)
                source = op.inputs[sources[0].index]
                if q is not None:
                    coord = size(q) if own_pairs(source) else "_"
                    plain = int(visible_keys(source) is None)
                    return f"pair {base} {scale} {coord} {plain} 0 0 _"
        attrs = op.attrs
        if lab.sort == term.KEY and "plain_rows" in attrs:
            from ..exponents import ONE
            from ..index_maps import at_least
            if isinstance(extent, Dim):
                many = (extent.base_size or 0) >= 2 and ONE.le(extent.size)
            else:
                many = extent not in (None, "infer") and not isinstance(extent, term.Label) and at_least(extent, 2)
            from ..primitives.base import loss_key_count
            cap = None if attrs["plain_rows"] else exact_count(loss_key_count(op.inputs[0])[0])
            facts = (attrs["plain_rows"], attrs["nonempty_rows"], many)
            return " ".join([f"pair {base} {scale} {size(extent)}", *(str(int(v)) for v in facts),
                             "_" if cap is None else str(cap)])
        return f"{SORTS[lab.sort]} {base} {scale} {size(extent)}"

    def index(lab):
        return labels.setdefault(lab, len(labels))

    if query == "degrees":
        # Value-only: no graph-axis correspondence or key masks. Include the
        # product and grouped reductions outside the reverse-mode vocabulary.
        vals = [_value(t, index, value_only=True) if type(t) in VALUE_NODES else "_" for t in nodes]
        extra = [f"pad {core._name(t.ix.mode)}" if isinstance(t, term.Move) and isinstance(t.ix, term.Aff) else
                 "const" if isinstance(t, term.Const) else
                 "group" if isinstance(t, term.Red) and t.groups != 1 else
                 "prod" if isinstance(t, term.Red) and t.how == "prod" else "_" for t in nodes]

        def records(items):
            return (f"{len(s.split())} {s}" for s in items)

        # A grouped reduction splits the first reduced label with a dimension (run._grouping).
        shapes = (f"{'f' if l.dim is not None else 'e'} 0 0 _" for l in labels)
        return " ".join([query, str(len(op.inputs)), str(len(labels)), *records(shapes),
                         str(len(nodes)), *records(body), *records(vals), *extra]), tuple(labels)

    xs = [dims(x, leaves[i].labels) if i in leaves else "0" for i, x in enumerate(op.inputs)]
    y = dims(op.output, defn.out.labels)
    masks = []
    for i, leaf in leaves.items():
        if not any(l.sort == term.POSITION for l in leaf.labels):
            continue
        for k in leaf.labels:
            if k.sort == term.KEY and k not in defn.out.labels:
                from ..primitives.base import visible_keys
                shown = visible_keys(op.inputs[i])
                if shown is not None:
                    masks.append(f"{labels[k]} {int(shown.empty or shown.pairs is None)}")
    vals = [str(len(nodes)), *(_value(t, index) for t in nodes)] if values else []
    if query in ("fold", "fold.history"):
        # A Bc's executed multiplicity is its own expression, not its label's extent.
        vals.extend(f"1 {index(t.ix.axis)} {size(t.ix.extent)}"
                    if isinstance(t, term.Move) and isinstance(t.ix, term.Bc) else "0" for t in nodes)
    return " ".join([query, str(len(labels)), *map(label, labels), str(len(masks)), *masks,
                     str(len(body)), *body, str(ids[id(defn.out)]), str(len(xs)), *xs, y, *vals]), tuple(labels)


def _weighted_sum(out: term.Term) -> bool:
    """The weights and values are direct operands sharing the contracted key label."""
    if not isinstance(out, term.Ein) or len(out.args) != 2:
        return False
    if not all(isinstance(x, term.Input) and x.index == i for i, x in enumerate(out.args)):
        return False
    weights, values = out.args
    return any(k.sort == term.KEY and k in values.labels and k not in out.labels for k in weights.labels)


def aligned(records: list[str]) -> bool:
    """Aligned pairs require a contraction on one coordinate space and identity on all intervening edges."""
    return core.available() and ask(" ".join(["reads.pairs", str(len(records)), *records])) == "1"


@core.verified(lambda op, defn, nodes: {})
def normalizers(op, defn, nodes):
    """Sums that normalise exponentials, each with its direct feature logits if any."""
    if _unplaced(defn):
        return {}
    tokens = iter(ask(_encode(op, defn, "reads.norms")).split())
    found = {}
    for _ in range(int(next(tokens))):
        total, direct = nodes[int(next(tokens))], next(tokens)
        found[total] = None if direct == "_" else op.inputs[int(direct)]
    return found


def _verdict(token: str) -> bool | None:
    return None if token == "_" else token == "1"


def _top(op: Op, defn: term.Defn) -> Reads:
    return Reads(unknown(op), tuple(({}, None) for _ in op.inputs), ())


def _position(tokens):
    rel = next(tokens)
    if rel == "window":
        coverage = next(tokens)
        return (rel, True, "same") if coverage == "2" else (rel, coverage == "1")
    if rel in ("part", "pick"):
        return rel, int(next(tokens))
    if rel == "slice":
        bounds = [int(next(tokens)) if next(tokens) == "i" else None for _ in range(3)]
        return rel, slice(*bounds)
    if rel == "table":
        return rel, tuple(frozenset(int(next(tokens)) for _ in range(int(next(tokens))))
                          for _ in range(int(next(tokens))))
    return RELATIONS.get(rel, rel)


def _ratio(tokens):
    return Fraction(int(next(tokens)), int(next(tokens)))


@core.verified(lambda op, defn, i, dim: False)
def covers_members(op, defn, i, dim):
    """Does the selected output have an additive path over every input member?"""
    dims = op.inputs[i].dims
    if defn is None or _unplaced(defn) or dims.count(dim) != 1 or any(x.one_hot for x in _inputs(defn).values()):
        return False
    return ask(f"{_encode(op, defn, 'reads.member')} {i} {dims.index(dim)}") == "1"


def frame_matches(tensor, labels):
    """Compare the ordered storage axes and the digits of each axis.
    Equal sizes or the same flattened list of features do not suffice."""
    def frame(ls):
        return tuple((lab.sort, tuple(d.dim for d in lab.packed or (lab,))) for lab in ls)

    layouts = tensor.physical_layout, term.placement(tensor)
    if layouts == (None, None):
        end = len(labels) - len(tensor.dims)
        return (end >= 0 and not any(l.sort in (term.FEATURE, term.STORAGE) for l in labels[:end])
                and frame(labels[end:]) == frame(term.features(tensor.dims)))
    for placement in layouts:
        if placement is None:
            continue
        try:
            expected = term.bind_axes(placement, tensor.dims, term.features(tensor.dims))
        except ValueError:
            return False
        if frame(labels) != frame(expected):
            return False
    return True


@dataclass(frozen=True)
class Coordinates:
    same_rows: bool = False
    view: bool = False
    independent: bool = False
    bijective: bool = False
    single: bool = False
    passes: bool = False
    kept: frozenset = frozenset()
    regroups: tuple = ()
    selection: Map | None = None


@dependent
def coordinates(op, definition):
    """Read the actual movement term, with packed axes expanded on the wire."""
    from ..index_maps import Regroup

    if not core.available() or definition is None or not definition.coordinates_recorded:
        return Coordinates()
    if any(l.sort == term.STORAGE for t in term.walk(definition.out) for l in t.labels):
        return Coordinates()
    x, = op.inputs
    leaf, = _inputs(definition).values()
    if not frame_matches(x, leaf.labels) or not frame_matches(op.output, definition.out.labels):
        return Coordinates()
    wire, labels = _wire(op, definition, "reads.coordinates", None, False)
    built = " ".join(str(l.dim.built_gcd or 0) if l.dim else "0" for l in labels)
    tokens = iter(ask(f"{wire} {built}").split())
    flags = [next(tokens) == "1" for _ in range(6)]
    dims = {core._name(d.name): d for d in x.dims}
    kept = frozenset(dims[next(tokens)] for _ in range(int(next(tokens))))
    joint = next(tokens)
    groups = ()
    if joint != "_":
        group = [labels[int(k)].dim for k in (joint, next(tokens), next(tokens))]
        groups = (Regroup(*group, int(next(tokens)), next(tokens) == "1", next(tokens) == "1"),)
    selection = None
    if any(isinstance(t, term.Move) and isinstance(t.ix, (term.Gat, term.Bc))
           and t.ix.axis.sort != term.FEATURE for t in term.walk(definition.out)):
        # reads.term projects the first position after batch. A composite
        # batch (e.g. a batch concatenation) is not that position.
        if leaf.labels[:1] == (term.B,):
            selection, = reads(op, definition).index_map.inputs
        else:
            selection = Map("top", "top", unsure=True)
    return Coordinates(*flags, kept, groups, selection)


def movement_wire(op, definition, query):
    """Unrecorded moves and incompatible physical feature frames have no coverage wire."""
    if definition is None or not definition.coordinates_recorded or _unplaced(definition):
        return None
    # Encode only the movement fragment in the term's own physical frame.
    grid = query == "reads.grid"
    actions = (term.Drop, term.Bc) if grid else (term.Radix,)
    for t in term.walk(definition.out):
        if isinstance(t, term.Move):
            if not isinstance(t.ix, actions):
                return None
        elif not isinstance(t, term.Input) and not (grid and isinstance(t, term.Co)):
            return None
    if not frame_matches(op.output, definition.out.labels):
        return None
    try:
        feature_labels(op.output, definition.out.labels)
        slots = {}
        for leaf in term.walk(definition.out):
            if isinstance(leaf, term.Input):
                x = op.inputs[leaf.index]
                if slots.setdefault(leaf.index, leaf.labels) != leaf.labels or not frame_matches(x, leaf.labels):
                    return None
                feature_labels(x, leaf.labels)
    except ValueError:
        return None
    return _encode(op, definition, query)


def feature_crop(op):
    """One feature window replacing one axis, keeping every other coordinate."""
    from ..primitives import of
    from ..primitives.base import term_for
    defn = None if op is None or len(op.inputs) != 1 else term_for(of(op), op)
    if defn is None:
        return None
    out = defn.out
    if not isinstance(out, term.Move) or not isinstance(out.ix, term.Aff):
        return None
    ix, x = out.ix, out.args[0]
    src, dst = ix.axis, ix.window
    if (not isinstance(x, term.Input) or dst.sort != term.FEATURE or dst.dim is None
            or out.labels != tuple(dst if l == src else l for l in x.labels)):
        return None
    if (part := interval(ix)) is not None and all(isinstance(v, (int, Fraction)) for v in part):
        return (op.inputs[0], x.labels.index(src), dst.dim), src, tuple(map(Fraction, part))
    return None


def interval(ix):
    """The fractional endpoints of an affine feature crop, before rounding to executed coordinates."""
    if ix.tap is not None or ix.kernel != 1 or ix.stride != 1 or ix.axis.sort != term.FEATURE:
        return None
    match ix.lo, ix.hi:
        case ("mul", -1, ("round", i, a)), ("add", ("round", j, b), ("mul", -1, k)) if ix.axis == i == j == k:
            return a, b
    return None


def _tiles(tensors):
    parts = {}
    for t in tensors:
        if crop := feature_crop(t.producer):
            key, _, part = crop
            parts.setdefault(key, set()).add(part)
    return parts


def with_siblings(op, tensors, maps):
    """Crops of one executed axis with the same output dim have equal lengths. The core checks coverage."""
    from ..primitives import of
    from ..primitives.base import term_for
    from ..rule_memo import once
    if len(maps) != 1 or not maps[0].unsure or not core.available() or not (crop := feature_crop(op)):
        return maps
    key, src, _ = crop
    parts = once(("feature tiles", id(tensors)), tensors, lambda: _tiles(tensors))[key]
    if len(parts) < 2:
        return maps
    definition = term_for(of(op), op)
    return _read(op, definition, (src, parts)).index_map.inputs


@core.verified(_top)
def reads(op: Op, defn: term.Defn) -> Reads:
    return _read(op, defn, None)


def _read(op, defn, tiles):
    if _unplaced(defn):
        return _top(op, defn)
    wire = _encode(op, defn) if tiles is None else _encode(op, defn, tiles=tiles)
    tokens = iter(ask(wire).split())
    dropped = (DROPOUT_EVAL_SUPPORT,) if any(isinstance(t, term.Draw) for t in term.walk(defn.out)) else ()
    dims = {core._name(d.name): d for x in (*op.inputs, op.output) for d in x.dims}
    maps, local, consumed = [], [], []
    for i in range(int(next(tokens))):
        positions = _position(tokens)
        block, kept = next(tokens), next(tokens) == "1"
        if positions == "block":
            positions = ("block", next(t.ix.kernel for t in term.walk(defn.out) if isinstance(t, term.Move)
                                       and isinstance(t.ix, term.Aff) and isinstance(t.ix.kernel, Dim)
                                       and core._name(t.ix.kernel.name) == block))
        elif positions == "reduce":
            positions = "reduce", 1 if kept else None
        features = tuple((next(tokens), dims[next(tokens)], dims[next(tokens)], _ratio(tokens), _ratio(tokens))
                         for _ in range(int(next(tokens))))
        named = {core._name(d.name): d for d in op.inputs[i].dims}
        whole = tuple(named[next(tokens)] for _ in range(int(next(tokens))))
        passes, detached, lag, unsure, moves, covers = (next(tokens) == "1", next(tokens) == "1", int(next(tokens)),
                                                        next(tokens) == "1", next(tokens) == "1", next(tokens) == "1")
        keys = next(tokens)
        keyed = next(tokens) == "1"
        if keyed:
            consumed.append(i)
        through = next(tokens) == "1"
        support = None
        if keys.endswith("2"):
            from ..primitives.softmax import TWO_VISIBLE_KEYS
            keys, support = keys[:-1], (2, TWO_VISIBLE_KEYS)
        use = "whole" if keyed and i == 0 and not unsure and _weighted_sum(defn.out) else ""
        maps.append(Map(positions, keys, features, passes, whole, moves, covers, detached=detached, lag=lag,
                        unsure=unsure, row_use=use, through=through, key_support=support, assumes=dropped))
        absent = _verdict(next(tokens))
        verdicts = [_verdict(next(tokens)) for _ in range(int(next(tokens)))]
        local.append((dict(zip(op.inputs[i].dims, verdicts)), absent))
    token = next(tokens)
    rows = None if token == "_" else int(token)
    point = rows == 1
    unary = isinstance(defn.out, term.Co) and len(defn.out.args) == 1 and isinstance(defn.out.args[0], term.Input)
    mapped = IndexMap(tuple(maps), rows, uniform=point, pairs=point and unary,
                      origins=defn.origins, centres=defn.centres if point else None)
    return Reads(mapped, tuple(local), tuple(consumed))


@dependent
def slots(op: Op, defn: term.Defn) -> dict[term.Label, list]:
    """The slots each label names: the output's and inputs' feature axes, the parameter's."""
    if any(l.sort == term.STORAGE for t in _inputs(defn).values() for l in t.labels):
        return {}
    groups: dict[term.Label, list] = {}
    for k, lab in enumerate(feature_labels(op.output, defn.out.labels)):
        groups.setdefault(lab, []).append(("out", k))
    for i, leaf in sorted(_inputs(defn).items()):
        for k, lab in enumerate(feature_labels(op.inputs[i], leaf.labels)):
            groups.setdefault(lab, []).append(("in", i, k))
    for t in term.walk(defn.out):
        if isinstance(t, term.Param):
            for lab, slot in zip(t.labels, t.slots):
                if slot is not None:
                    groups.setdefault(lab, []).append(("param", *slot))
    for t in term.walk(defn.out):
        for lab in t.labels:
            if lab.attr:
                attrs = (lab.attr,) if isinstance(lab.attr[0], str) else lab.attr
                for item in attrs:
                    slot = ("attr", *item)
                    if slot not in groups.setdefault(lab, []):
                        groups[lab].insert(0, slot)
            if isinstance(lab.extent, term.Label) and lab.sort == term.FEATURE and lab.extent.dim == lab.dim:
                slots = groups.setdefault(lab.extent, [])
                slots.extend(groups.pop(lab, []))
    return groups


@dependent
def axis_links(op: Op, defn: term.Defn) -> list[list]:
    """The slots one label names, where it names more than one."""
    return [g for g in slots(op, defn).values() if len(g) > 1]


@dependent
def reduction_links(op, defn):
    """Explicit reduction axes bind their attributes even without a complete output placement."""
    from ..primitives.base import known_feature_axis
    if defn is None:
        return None
    for node in term.walk(defn.out):
        if isinstance(node, term.Red) and node.axes and isinstance(node.arg, term.Input) and all(
                lab.attr for lab in node.over):
            i = node.arg.index
            x = op.inputs[i]
            layout = x.physical_layout
            if layout is None:
                return ()
            return tuple((("in", i, k), ("attr", *lab.attr)) for axis, lab in zip(node.axes, node.over, strict=True)
                         if (k := known_feature_axis(layout, x.dims, axis)) is not None)
    return None
