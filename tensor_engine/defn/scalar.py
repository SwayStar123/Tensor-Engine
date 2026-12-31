"""The scalar projection of a definition. The codec supplies the DAG and rounds row measurements
in the kernel dtype. Signs, floors and divisor decisions live in Core/Scalar and Core/ScalarTerm."""
from __future__ import annotations

import math
import threading
from types import SimpleNamespace
import weakref
from collections import Counter
from numbers import Real
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .. import core
from . import term
from .memo import dependent


def machine_epsilon(ctx):
    """The machine epsilon literal, resolved at execution, not at trace."""
    import torch
    return torch.finfo(ctx.dtype).eps


def _function(t):
    from .reads import _degree_kernel
    return core._name(_degree_kernel(t.fn) or "?")


@dataclass(frozen=True)
class Facts:
    safe: bool = False
    floor: bool | core.Unknown | None = None
    dominated: bool = False
    rms: bool = False
    keeps: bool | None = None
    lower: str | None = None
    upper: str | None = None
    bounds: tuple[int, int] | None = None


def _list(items):
    items = list(items)
    return " ".join(map(str, (len(items), *items)))


def _number(x):
    return core._fraction(Fraction(x))


def _extent(lab):
    if isinstance(lab.extent, int):
        return lab.extent
    return lab.dim.extent if lab.dim else None


def _nonempty(lab) -> bool:
    """Whether a reduced label has a positive extent at every build (the core's sums assume a nonempty support)."""
    n = _extent(lab)
    if n is not None:
        return n > 0
    if lab.dim is not None or lab.sort in (term.ENTRIES, term.KEY):
        return True
    if lab.extent in ("infer", "unplaced") or isinstance(lab.extent, term.Label):
        return False
    from ..index_maps import at_least
    return at_least(lab.extent, 1)


def program(op, defn, floors=None, ceilings=None, precision="exact"):
    """Reuse the wire DAG while the graph is immutable, never across derivations."""
    return _encode(op, defn.out, tuple(floors or ()), tuple(ceilings or ()), precision)


def _dtype(precision: str):
    """The kernel dtype named ``precision``."""
    import torch
    return next(t for t in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                if str(t) == f"torch.{precision}")


@dependent
def _encode(op, out, floors, ceilings, precision):
    from ..primitives import of
    from .bounds import fixed_gain
    nodes = term.walk(out, auxiliary=True)
    index = {x: j for j, x in enumerate(nodes)}
    slots = {s: a for t in nodes if isinstance(t, term.Rec) for s, a in zip(t.at, t.args)}
    labels = {lab: i for i, lab in enumerate(dict.fromkeys(l for t in nodes for l in t.labels))}

    def axis(lab):
        return labels.setdefault(lab, len(labels))

    tables = {}

    def coordinate(x):
        if isinstance(x, term.Label):
            return axis(x), 0
        if isinstance(x, tuple) and len(x) == 3 and x[0] == "table" and isinstance(x[2], term.Label):
            return axis(x[2]), tables.setdefault(tuple(x[1]), len(tables) + 1)
        return None

    def literal(x):
        if precision != "exact":
            import torch
            x = float(torch.tensor(float(x), dtype=_dtype(precision), device="cpu"))
        return _number(x) if math.isfinite(x) else None

    def table(value, fixed=True):
        """A table's wire: its entries' sign as executed; a non-finite one is no leaf. ``fixed``: the same in both
        executions a change compares (else a buffer updated between steps)."""
        sign = "0 0 0 0"
        if not callable(value):
            import torch
            x = torch.as_tensor(value, dtype=torch.float64, device="cpu")
            if precision != "exact":
                x = x.to(_dtype(precision)).double()
            if not x.isfinite().all():
                return "?"
            if x.numel():
                lo, hi = x.min().item(), x.max().item()
                sign = f"{int(lo >= 0)} {int(hi <= 0)} {int(lo > 0)} {int(hi < 0)}"
        return f"leaf {sign} {int(fixed)}"

    def instruction(t):
        if isinstance(t, term.Input):
            k = t.index
            producer = op.inputs[k].producer
            bounds = of(producer).value_bounds(producer) if producer and floors else None
            interval = "0" if bounds is None else f"1 {int(bounds[0])} {int(bounds[1])}"
            lower = floors[k] if floors else None
            return f"in {k} {lower or '_'} {int(bool(ceilings and ceilings[k]))} {interval}"
        if isinstance(t, term.Param):
            if floors and (mapping := op.attrs.get("parameter_map")) is not None:
                return f"leaf {int(mapping.sign == 1)} {int(mapping.sign == -1)} 0 0 0"
            return f"param {len(op.inputs)} {int(fixed_gain(op))}"
        if isinstance(t, term.Const):
            if t.value is machine_epsilon:
                return "eps"
            if not isinstance(t.value, Real):
                return table(t.value)
            value = t.value
            if math.isinf(value) and value < 0:
                return "mask"
            q = literal(value)
            return "const " + q if q is not None else "?"
        if isinstance(t, term.Pred) and len(t.pred) == 3 and t.pred[0] in ("=", "<="):
            l, r = map(coordinate, t.pred[1:])
            if l and r:
                return f"rel {t.pred[0]} {l[0]} {r[0]} {l[1]} {r[1]}"
        if isinstance(t, term.Buf):
            if t.recorded is not None:
                if t.moving:
                    raise ValueError(f"{op!r}: a recorded buffer cannot move between steps (its values bound it)")
                return table(t.recorded)
            sign = {"positive": "1 0 1 0", "nonnegative": "1 0 0 0", None: "0 0 0 0"}[t.floor]
            return f"leaf {sign} {int(not t.moving)}"
        if isinstance(t, (term.Fac, term.Pred)):
            return "leaf 0 0 0 0 1"
        if isinstance(t, term.Draw):
            from .mask import Inverted
            return "leaf 1 0 0 0 1" if floors and isinstance(t.law, Inverted) else "draw"
        if isinstance(t, term.Co):
            if t.fn == "clamp":
                q = literal(t.attr)
                return "clamp " + q if q is not None else "?"
            if t.fn == "mul" and len(t.args) == 2:
                a, b = t.args
                if (isinstance(a, term.Input) and isinstance(b, term.Input) and a.labels == b.labels
                        and op.inputs[a.index] is op.inputs[b.index]):
                    return "square"
            return "co " + _function(t)
        if isinstance(t, term.Red):
            if t.first is not None:
                return "?"   # eligibility can exclude the maximum: not a full-row reduction
            sizes = [_extent(lab) for lab in t.over]
            nonempty = all(map(_nonempty, t.over))
            local = all(lab.sort == term.FEATURE for lab in t.over)
            one = None not in sizes and math.prod(sizes) == t.groups
            return f"red {t.how} {_list(map(axis, t.over))} {int(local)} {int(one)} {t.groups} {int(nonempty)}"
        if isinstance(t, term.Sel):
            if t.finite:
                return f"finite {axis(t.along)}"
            # Variable selections run only at validated positive counts.
            count = t.executed_k if isinstance(t.executed_k, int) else 1
            return f"sel {axis(t.along)} {max(0, count)}"
        if isinstance(t, term.Ein):
            return "ein"
        if isinstance(t, term.Rec):
            return "loop"
        if isinstance(t, term.Slot):
            return "alias" if t in slots else "state"
        if isinstance(t, term.Stop):
            return "stop"
        if isinstance(t, term.Fold):
            return "fold"
        if isinstance(t, term.Move) and isinstance(t.ix, term.Cat):
            return "cat"
        if isinstance(t, term.Move) and isinstance(t.ix, (term.Gat, term.Mod, term.Drop)):
            return "copy"
        if isinstance(t, term.Move) and isinstance(t.ix, term.Radix):
            return "radix"
        if isinstance(t, term.Move) and (isinstance(t.ix, term.Bc) or
                                         isinstance(t.ix, term.Aff) and not t.ix.fill):
            return "patch"
        return "?"

    def args(t):
        if isinstance(t, term.Red) and t.first is not None:
            return t.arg, t.first
        if isinstance(t, term.Fold):
            return t.step, t.stream
        if t in slots:
            return (slots[t],)
        if isinstance(t, term.Rec):
            return t.next, t.out
        return t.operands

    wire = _list(f"{instruction(t)} {_list(index[a] for a in args(t))}" for t in nodes)
    axes = " ".join(_list(map(axis, t.labels)) for t in nodes)
    return nodes, f"{len(op.inputs)} {len(labels)} {wire} {axes}", labels


@lru_cache(maxsize=16384)
def _reply(request):
    safe, floor, dominated, rms, keeps, lower, upper, *bounds = core.ask(request).split()
    return Facts(safe == "1", None if floor == "_" else floor == "1", dominated == "1", rms == "1", keeps == "1",
                 None if lower == "_" else lower, "nonpositive" if upper == "1" else None,
                 None if bounds == ["_"] else tuple(map(int, bounds)))


def _top(*args):
    return Facts(floor=core.UNKNOWN)


@core.verified(_top)
def scalar(op, defn, floors=None, ceilings=None, zeros=(), precision="exact"):
    return _scalar(op, defn, tuple(floors or ()), tuple(ceilings or ()), tuple(zeros), precision)


@dependent
def _scalar(op, defn, floors, ceilings, zeros, precision):
    nodes, wire, _ = _encode(op, defn.out, floors, ceilings, precision)
    return _reply(f"scalar {precision} {_list(map(int, zeros))} {wire} {_visibility(op, defn, nodes)} 0 0")


def _read(arg, out):
    """(the input an operand reads, its labels, per label its position in ``out``'s labels or None for a dropped
    singleton), None where the operand is more than an input under singleton broadcasts and drops."""
    leaf, dropped = arg, set()
    while isinstance(leaf, term.Move) and isinstance(leaf.ix, (term.Bc, term.Drop)):
        if isinstance(leaf.ix, term.Drop):
            dropped.add(leaf.ix.axis)
        leaf, = leaf.args
    if not isinstance(leaf, term.Input) or len(set(out.labels)) != len(out.labels):
        return None
    if any(lab not in dropped and lab not in out.labels for lab in leaf.labels):
        return None
    return leaf.index, leaf.labels, tuple(None if lab in dropped else out.labels.index(lab) for lab in leaf.labels)


def _operands(out):
    """The reads of a product's operands; () unless every operand is an input read through singleton moves."""
    if isinstance(out, term.Co) and out.fn == "mul":
        reads = tuple(_read(a, out) for a in out.args)
        if None not in reads:
            return reads
    return ()


def _same_axes(labels, frame):
    """Whether two label tuples of one tensor bind the same executed axes in order (`run._spread`): their fixed widths
    agree, and a run against a fixed width is the one difference, so both fill the same rank."""
    from .run import is_run
    if len(labels) != len(frame) or any(a.sort != b.sort for a, b in zip(labels, frame)):
        return False
    widths = [tuple(None if is_run(lab) else lab.width or 1 for lab in pair) for pair in zip(labels, frame)]
    return (all(a == b for a, b in widths if a is not None and b is not None)
            and sum((a is None) != (b is None) for a, b in widths) <= 1)


def powers(op, out):
    """Whether the product ``out`` of ``op`` repeats a leaf entry, and whether every repeat is even. Leaves are the
    tensors no singleton-broadcast product produces; a leaf entry is keyed by the output coordinate each leaf axis is
    read at (None: a singleton), so one entry read along two paths merges and two entries never do."""
    from ..primitives import of
    from ..primitives.base import scoped_memo, term_for
    top = _operands(out)
    if not core.available() or not top:
        return None
    # by tensor, not name (`Graph.executed` keeps a name while redirecting its read): (leaf entries over its labels,
    # those labels) or None
    seen = scoped_memo("pointwise powers")

    def entries(x, labels, read):
        """``x``'s leaf entries at the coordinates of a product reading it as ``labels`` through ``read``."""
        if seen[x] is None or not _same_axes(labels, seen[x][1]):
            return Counter({(x, read): 1})       # a leaf, or a frame not matched axis for axis: one factor
        counts, _ = seen[x]
        return Counter({(leaf, tuple(None if a is None else read[a] for a in axes)): n
                        for (leaf, axes), n in counts.items()})

    def product(inputs, reads):
        return sum((entries(inputs[i], labels, read) for i, labels, read in reads), Counter())

    stack = [op.inputs[i] for i, _, _ in top]
    while stack:
        x = stack[-1]
        if x in seen:
            stack.pop()
            continue
        producer = x.producer
        defn = None if producer is None else term_for(of(producer), producer)
        reads = () if defn is None else _operands(defn.out)
        if not reads:
            seen[x] = None
        elif pending := [producer.inputs[i] for i, _, _ in reads if producer.inputs[i] not in seen]:
            stack.extend(pending)
        else:
            seen[x] = product(producer.inputs, reads), defn.out.labels
    counts = product(op.inputs, top)
    repeated, even = core.ask("scalar.powers " + _list(counts.values()))
    return repeated == "1", even == "1"


def lower(op, defn, floors, precision="exact"):
    from .bounds import scaled
    if precision == "exact" and (result := scaled(op, defn.out, tuple(floors))):
        return result.lower
    bound = scalar(op, defn, floors, None, (), precision).lower
    if bound is None:
        facts = powers(op, defn.out)
        if facts is not None and facts[1]:
            return "nonnegative"
    return bound


def _visibility(op, defn, nodes):
    from ..primitives.base import MASKED, visible_keys
    from .rows import row
    if not any(isinstance(t, term.Red) and t.how == "max" for t in nodes):
        return "0 0"
    r = row(op, defn)
    if r is None or len(r.inputs) != 1:
        return "1 1"   # no single row restriction to supply
    slot, = r.inputs
    shown = visible_keys(op.inputs[slot])
    masked = shown is not None and shown.hidden == MASKED
    empty = shown is not None and (r.axis.sort != term.KEY or shown.empty or shown.pairs is None)
    return f"{int(masked)} {int(empty)}"


def divisor(op, defn, z):
    return core.available() and _guard(op, defn, tuple(map(bool, z)))


@dependent
def _window(op, defn, z):
    """Supply the zero flags, raw mask and layout evidence. Only a nonempty piece on the summed axis can witness a
    joined row."""
    from ..primitives.base import MASKED, visible_keys
    nodes, wire, labels = program(op, defn)
    index = {x: j for j, x in enumerate(nodes)}
    masked = _list(int(h is not None and h.hidden == MASKED) for h in map(visible_keys, op.inputs))
    pieces, pads = [], []
    for j, t in enumerate(nodes):
        move = isinstance(t, term.Move)
        pads.append(int(move and isinstance(t.ix, term.Aff) and math.isinf(t.ix.fill) and t.ix.fill < 0))
        if move and isinstance(t.ix, term.Cat):
            axes = t.ix.axes or (t.ix.out,) * len(t.args)
            pieces.extend(f"{j} {labels[t.ix.out]} {index[x]}" for x, a in zip(t.args, axes) if _nonempty(a))
    return core.ask(f"scalar.window {_list(map(int, z))} {wire} {masked} {_list(pieces)} {_list(pads)}")


@dependent
def _guarded(op, defn, precision):
    """The program the divisor guard reads (with input floors where a selection or root reads signs) and its key
    visibility."""
    from ..primitives.base import entry_floor
    nodes, wire, _ = program(op, defn, precision=precision)
    signs = any(isinstance(t, term.Sel) or isinstance(t, term.Co) and t.fn == "sqrt" and
                isinstance(t.args[0], term.Input) for t in nodes)
    if signs:
        _, wire, _ = program(op, defn, [entry_floor(t, precision) for t in op.inputs], precision=precision)
    return nodes, wire, _visibility(op, defn, nodes)


@dependent
def _guard(op, defn, z):
    if isinstance(defn.out, term.Red) and defn.out.how == "sum":
        if (window := _window(op, defn, z)) != "_":
            return window == "1"
    _, wire, visibility = _guarded(op, defn, "exact")
    return _reply(f"scalar exact {_list(map(int, z))} {wire} {visibility} 0 0").safe


def guarded(op, defn) -> str:
    """The op's exact program, key visibility and labelling: a certificate op line's `prog` (`Core/ScalarApi.lean`
    `guarded`)."""
    _, wire, visibility = _guarded(op, defn, "exact")
    return f"{wire} {visibility} {_labelling(op, defn)}"


def _labelling(op, defn) -> str:
    """Its feature labels, its selections keeping the whole axis (node numbers) and, per input, the label at each
    logical axis (`Scalar.Labelling`); none for an input read through storage or packed labels (`reads.slots`)."""
    from .reads import feature_labels
    nodes, _, ids = program(op, defn)     # numbered as `_guarded`'s wire: by first occurrence in node order
    features = _list(i for lab, i in ids.items() if lab.sort == term.FEATURE)
    whole = _list(j for j, t in enumerate(nodes) if isinstance(t, term.Sel) and t.every)
    leaves = {t.index: t for t in nodes if isinstance(t, term.Input)}
    axes = [feature_labels(op.inputs[k], leaves[k].labels)
            if k in leaves and not any(l.sort == term.STORAGE or l.packed for l in leaves[k].labels) else []
            for k in range(len(op.inputs))]
    return " ".join([features, whole, *(_list(ids[lab] for lab in ax) for ax in axes)])


@dataclass(frozen=True)
class Jet:
    zero: bool
    changes: bool
    still: bool     # nothing it reads moves: no change, whatever its divisors (`Sample.still_sound`)
    dead: tuple[bool, ...]


@lru_cache(maxsize=16384)
def _jet(request):
    zero, changes, still, *dead = (b == "1" for b in core.ask(request))
    return Jet(zero, changes, still, tuple(dead))


def jet(op, defn, z, pz, d=(), z1=(), dp=False):
    """The first differential and finite step, conditional on both divisor guards but for ``still``."""
    return _step(op, defn, tuple(z), pz, tuple(d), tuple(z1), dp)


@dependent
def _step(op, defn, z, pz, d, z1, dp):
    start = [*z, *([bool(pz)] if op.param else [])]
    finish = [*z1, *([bool(pz) and not dp] if op.param else [])] if z1 else start
    moved = [*d, *([dp] if op.param else [])] if d else [False] * len(start)
    _, wire, _ = program(op, defn)
    flags = " ".join(_list(map(int, row)) for row in (start, finish, moved))
    return _jet(f"scalar.jet {flags} {wire}")


def _never(*args):
    return False, False


@core.verified(_never)
def affine(op, defn):
    """(affine in the inputs at a fixed parameter, its input Jacobian reading no labelled constant), from
    `Core/ScalarAffine.lean`; a lookup's input is its one-hot encoding."""
    return _affine(op, defn)


@dependent
def _affine(op, defn):
    _, wire, _ = program(op, defn)
    return _bits(f"scalar.affine {wire}")


@core.verified(lambda op, defn: False)
def additive(op, defn) -> bool:
    """The output is affine in the inputs, or an affine node times its own second-moment radial
    (`Core/ScalarAffine.lean`, `additive`); without the core, no."""
    return _additive(op, defn)


@dependent
def _additive(op, defn):
    _, wire, _ = program(op, defn)
    return core.ask(f"scalar.additive {wire}") == "1"


@lru_cache(maxsize=16384)
def _bits(request):
    affine, plain = core.ask(request)
    return affine == "1", plain == "1"


_standalone = threading.local()


def _paths(key):
    """Standalone zero readers also walk producers first, without a memo
    scope. Each visit replaces the fact; never retain the graph between reads."""
    from . import memo
    if memo._current.get() is not None:
        return memo.table(key)
    if not hasattr(_standalone, key):
        setattr(_standalone, key, weakref.WeakKeyDictionary())
    return getattr(_standalone, key)


def uniform_paths():
    return _paths("uniform_paths")


def chart_paths():
    return _paths("chart_paths")


def copy_paths():
    return _paths("copy_paths")


def uniform(op, defn, values):
    from ..uniform_value import Uniform, ZERO_VALUE
    # Carry uncertainty across boundaries even when the value reader returns None.
    # Overwrite on every visit: the live zero flags can change between onset steps.
    if not core.available():
        return None
    copy_paths().pop(op, None)
    paths = uniform_paths()
    paths[op.output] = any(v is not None or paths.get(t, t.producer is not None)
                           for t, v in zip(op.inputs, values))
    from .structure import activation
    from .entrywise import program
    from .program import require
    charts = chart_paths()
    charts.pop(op.output, None)
    # ZERO_VALUE can bypass uniform() altogether. Such an edge
    # terminates an earlier path unless the chart itself just emitted it.
    if any(t in charts and (v is not ZERO_VALUE or charts[t]) for t, v in zip(op.inputs, values)):
        charts[op.output] = False
        if (leaf := activation(defn.out)) and leaf.flat:
            require(all(v is not None for v in values), defn.out,
                    f"a support law across a flat registry boundary at {op.output.name}")
    t = defn.out
    # arithmetic on known inputs is known: an exact cancellation (offsets through a product) reads as zero
    read = {n.index for n in term.walk(t) if isinstance(n, term.Input)}
    if not (op.param or activation(t)) and all(values[i] is not None and values[i].exact is not None for i in read):
        from ..jets import Jet
        xs = [values[i] if i in read else ZERO_VALUE for i in range(len(values))]
        if series := program(op, t).jet([Jet.constant(x.exact) for x in xs]):
            def execute(*xs):
                ctx = SimpleNamespace(factor=lambda o: o.attrs.get("base_factor", 1.0))     # a series factor is ONE
                return defn.executes_as(list(xs), None, ctx)
            return Uniform.through(xs, execute, series.value[0])
    if isinstance(t, term.Co) and len(t.args) == 1 and isinstance(t.args[0], term.Input):
        v = values[t.args[0].index]
        if v is not None and v.exact is not None:
            points = _list(_number(x) for x, _ in v.points())
            reply = core.ask(f"scalar.flat {_function(t)} {points}")
            if reply != "_":
                exact, *executed = reply.split()
                return Uniform(Fraction(exact), tuple(float(Fraction(x)) for x in executed))
        if v is not None and activation(t):     # an entrywise function of one value: exact where its jet gives it
            series = None if v.exact is None else _series(op, defn, values, t.args[0].index)
            return Uniform.through([v], _executed(defn, values, t.args[0].index), None if series is None else series.value[0])
    return None


def _series(op, defn, values, slot):
    """The op's jet at the known value of input ``slot``."""
    from ..jets import Jet
    from .entrywise import program
    inputs = [Jet.constant(0)] * len(values)
    inputs[slot] = Jet.constant(values[slot].exact)
    return program(op, defn.out).jet(inputs)


def _executed(defn, values, slot):
    def execute(v):
        xs = [None] * len(values)
        xs[slot] = v
        return defn.executes_as(xs, None, None)
    return execute
