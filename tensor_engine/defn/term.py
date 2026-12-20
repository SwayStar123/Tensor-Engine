"""A primitive's single definition (`Primitive.defn`): a term over labelled values from which its reads and sums are
derived (`defn.reads`, `defn.counts`), with the kernel it executes as.

A label names one coordinate space; equal labels in one term are the same coordinates. Its sort: `BATCH` (the
examples), `POSITION` (the op's own position axis), `KEY` (a pairwise tensor's key axis), `ENTRIES` (depth stack),
`FEATURE` (a graph `Dim`), `STORAGE` (an executed axis of unknown role).
``count``: the terms a sum over it adds (a feature label's dim's size unless bound otherwise: a key's visible keys, a
recurrence's memory, a routed group's selected members). A value's labels are its axes, in order.

Instructions: `Ein` (product of its operands over the union of their labels, summed over those not in its own),
`Co` (a coordinatewise function, operands broadcast over the union), `Red` (sum, mean, max or prod over labels), `Sel`
(a detached top-k indicator along a label), `Move` (an index map: Aff, Mod, Gat, Cat, Radix, Bc or Drop),
`Pred` (an index predicate), `Stop` (no gradient), `Draw` (fresh noise), `Fold` (one step along a stream),
`Rec` (a recurrence along the position). Leaves: `Input` (an op input; ``one_hot``: a lookup's ids),
`Param` (the op's parameter, each axis its slot), `Fac` (the engine's multiplier), `Const`, `Buf`, and inside a `Rec`
its `Slot`s. ``name``: what a sum is called
(`counts`). ``executes_as``: the kernel `Primitive.run` calls; the term interpreted (`defn.run`) gives the same output
(`tests/test_defn.py`)."""
from __future__ import annotations

from collections.abc import Callable
from enum import Enum, auto
from types import SimpleNamespace
from threading import RLock
from weakref import WeakValueDictionary
from dataclasses import dataclass, field

from ..errors import DerivationError
from .memo import fact
from ..exponents import ONE, Mono, is_mono
from ..graph import Dim, Reduction

BATCH, POSITION, KEY, FEATURE, ENTRIES, STORAGE = "b", "p", "k", "f", "e", "s"


class _Extent:
    """Canonical DAG nodes survive as long as a label uses them. Indexing
    across passes uses exact child identities, not a deep structural walk."""
    __slots__ = ("value", "code", "__weakref__")

    def __init__(self, parts):
        self.code = hash(parts)
        self.value = tuple(x.value if isinstance(x, _Extent) else x for x in parts)

    def __hash__(self):
        return self.code


_extents = WeakValueDictionary()
_extent_lock = RLock()


def _intern(parts):
    key = tuple((type(x), x) for x in parts)
    with _extent_lock:
        node = _extents.get(key)
        if node is None:
            node = _extents[key] = _Extent(parts)
        return node


class _BoundExtent:
    """A live raw count node and its interned key. Retain the identity
    handles for its children only while a label uses this DAG."""
    __slots__ = ("children", "key", "raw", "__weakref__")

    def __init__(self, value, children):
        self.raw = value
        self.children = children
        self.key = _intern(tuple(x.key if isinstance(x, _BoundExtent) else x for x in children))

    @property
    def value(self):
        return self.key.value

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return isinstance(other, _BoundExtent) and self.key is other.key

    def __reduce__(self):
        return _bind_extent, (self.raw,)

    def __deepcopy__(self, memo):
        from ..attributes import _copy
        return _bind_extent(_copy(self.raw, memo))


_prefixes = WeakValueDictionary()


def _bind_extent(value):
    with _extent_lock:
        live, pending = {}, [value]
        while pending:
            x = pending.pop()
            if id(x) in live:
                continue
            if (cached := _prefixes.get(id(x))) is not None:
                live[id(x)] = cached
                continue
            missing = [v for v in x if isinstance(v, tuple) and id(v) not in live]
            if missing:
                pending.extend([x, *missing])
                continue
            children = tuple(live[id(v)] if isinstance(v, tuple) else v for v in x)
            live[id(x)] = _prefixes[id(x)] = _BoundExtent(x, children)
        return live[id(value)]


@dataclass(frozen=True)
class Label:
    name: str
    sort: str
    dim: Dim | None = None
    count: Mono | None = None
    extent: object = field(default="infer", compare=False)
    _extent: object = field(init=False, repr=False)
    packed: tuple[Label, ...] = ()
    attr: tuple = ()        # graph attribute and axis naming this dim, or several such pairs
    width: int | None = None        # a position label's executed axes (None: the run the other labels leave)

    def __post_init__(self):
        # Equality still includes the whole extent. Avoid unfolding count DAGs
        # on each hash or when comparing independently constructed labels.
        key = self.extent
        if isinstance(key, tuple):
            key = _bind_extent(key)
        elif isinstance(key, Label):
            # A direct alias is one edge, not the hash of the whole chain.
            # Keep it distinct from a one-element tuple expression.
            key = (Label, _bind_extent((key,)))
        else:
            key = (type(key), key)
        object.__setattr__(self, "_extent", key)

    def __deepcopy__(self, memo):
        """Project the label and count DAG together. Re-intern each
        mapped extent once, without recursively copying its old key."""
        from copy import deepcopy
        from dataclasses import fields
        names = [f.name for f in fields(Label) if f.init]
        pending = [self]
        while pending:
            x = pending.pop()
            if id(x) in memo:
                continue
            if isinstance(x, Label):
                children = tuple(getattr(x, name) for name in names)
            elif type(x) is tuple:
                children = x
            else:
                memo[id(x)] = deepcopy(x, memo)
                continue
            missing = [v for v in children if id(v) not in memo]
            if missing:
                pending.extend([x, *missing])
                continue
            args = tuple(memo[id(v)] for v in children)
            memo[id(x)] = Label(*args) if isinstance(x, Label) else args
        return memo[id(self)]

    @property
    def terms(self) -> Mono:
        return self.dim.size if self.count is None else self.count


def feature(dim: Dim, tag: str = "", count: Mono | None = None, *, extent="infer", attr=()) -> Label:
    return Label(dim.name + tag, FEATURE, dim, count, extent=extent, attr=attr)


def features(dims) -> tuple[Label, ...]:
    """A label per dim, a repeated dim's later occurrences each their own."""
    return tuple(feature(d, f"#{dims[:k].count(d)}" if d in dims[:k] else "") for k, d in enumerate(dims))


B = Label("b", BATCH)
P = Label("p", POSITION)
UNPLACED = Label("unplaced", POSITION, extent="unplaced")     # runtime axes of unrecorded rank


def position(count: Mono | None = None) -> Label:
    return Label("p", POSITION, count=count)


def positions(n: int, first: Label = P) -> tuple[Label, ...]:
    """One position per physical axis, in order."""
    return tuple(first if i == 0 else Label(f"{first.name}{i}", POSITION, width=1) for i in range(n))


def feature_order(dims, placed) -> tuple[int, ...]:
    """Logical slots of physical feature axes, binding the occurrences of a repeated dimension in order."""
    if tuple(dims) == tuple(placed):
        return tuple(range(len(dims)))
    slots = {(d, dims[:i].count(d)): i for i, d in enumerate(dims)}
    try:
        order = tuple(slots[d, placed[:i].count(d)] for i, d in enumerate(placed))
    except KeyError:
        raise ValueError(f"physical feature axes {placed} do not match {dims}") from None
    if len(order) != len(dims):
        raise ValueError(f"incomplete placement of feature axes {dims} in {placed}")
    return order


def placement(t):
    """The executed storage roles; traced axes need not include a logical singleton position."""
    # Tracing can install the executed reshape after construction inferred a provisional placement.
    if t.producer is not None and "physical_shape" in t.producer.attrs:
        return t.physical_layout
    return t.placement if t.placement is not None else t.physical_layout


def leading(t, pairwise=False) -> tuple[Label, ...]:
    """The axes before a trailing feature block."""
    layout = placement(t)
    if layout is None:
        return (B, P, Label("key", KEY)) if pairwise else (B, UNPLACED)
    end = len(layout) - len(t.dims)
    if layout[end:] != t.dims:
        return (UNPLACED,)
    return bind_axes(layout[:end], (), (), pairwise=pairwise)


def pair(t, query: Label, key: Label) -> tuple[Label, ...]:
    """The executed (batch, query, key, ...) axes of a pairwise operand."""
    lead = leading(t, pairwise=True)
    if UNPLACED in lead:
        raise DerivationError(f"{t.name}: its executed axes do not end in its dims, so its pairwise axes are unknown")
    return B, query, key, *lead[3:], *features(t.dims)


def laid_out(t, features: tuple[Label, ...], b: Label = B, p: Label = P, axis: Callable | None = None, *,
             layout: tuple | None = None, counted: bool = False) -> tuple[Label, ...]:
    """``t``'s labels (``features`` its dims') in its executed axis order: (batch, positions, *dims) unless its
    recorded layout places them otherwise (a lead dim the op is applied across, not among ``t``'s dims, a position label
    of its own). ``axis``: a label per executed position axis, ``axis(k)`` that of axis ``k`` (``p`` is axis 1's), a run
    of position entries each its own; ``layout``: instead of ``t``'s recorded one."""
    if layout is None:
        layout = placement(t)
    if layout is None or len(layout) < 2 or (list(layout[2:]) == list(t.dims) and layout[0] == "batch"
                                             and not isinstance(layout[1], Dim) and not counted):
        return (b, p if axis is None else axis(1), *features)
    if axis is None:
        labels = bind_axes(layout, t.dims, features, b, p, counted=counted)
        if len(set(labels)) != len(labels):
            raise ValueError(f"{t.name} has repeated coordinate labels")
        return labels
    by_dim: dict[Dim, list[Label]] = {}
    for d, lab in zip(t.dims, features):
        by_dim.setdefault(d, []).append(lab)
    labels = []
    for entry in layout:
        if entry == "batch":
            labels.append(_batch(b, labels, len(labels)))
        elif entry in t.dims:
            if not by_dim[entry]:
                raise ValueError(f"{t.name}'s layout places {entry.name} more often than its dims")
            labels.append(by_dim[entry].pop(0))
        elif isinstance(entry, Dim):
            labels.append(Label(f"lead {entry.name}@{len(labels)}", POSITION, entry))
        else:
            labels.append(axis(len(labels)))
    if any(by_dim.values()):
        raise ValueError(f"{t.name}'s layout does not place all of its dims")
    return tuple(labels)


def _batch(b: Label, labels: list[Label], i: int, tag: str = "") -> Label:
    """``b``, or at a later batch axis (the batch split into several) a batch label of its own."""
    return Label(f"{b.name}{i}{tag}", BATCH) if b in labels else b


def bind_axes(layout, dims, features, b=B, p=P, *, pairwise=False, tag="", counted=False):
    """Read each storage axis once, unpacking a packed feature into its ordered factors; ``counted``: the first
    position too carries its axis's size as its count."""
    from ..physical_layout import factors
    placed = tuple(d for axis in layout for d in factors(axis) if isinstance(d, Dim) and d in dims)
    slots = iter(feature_order(dims, placed))
    spare = iter(positions(len(layout), p))
    labels = []
    for i, entry in enumerate(layout):
        if entry == "batch":
            labels.append(_batch(b, labels, i, tag))
        elif isinstance(entry, Dim):
            labels.append(features[next(slots)] if entry in dims else Label(f"lead{i}", POSITION, entry))
        elif len(parts := factors(entry)) > 1:
            packed = tuple(features[next(slots)] for _ in parts)
            labels.append(Label(f"packed{i}{tag}", FEATURE, extent=entry, packed=packed))
        else:
            pos = next(spare)
            if (pos != p or counted) and (is_mono(entry) or isinstance(entry, int)):
                pos = Label(pos.name, POSITION, count=entry if is_mono(entry) else ONE,
                            extent=entry if isinstance(entry, int) else "infer", width=pos.width)
            if pairwise and i == 2:
                pos = Label("key", KEY, extent=pos.extent)
            if tag:
                pos = Label(pos.name + tag, pos.sort, count=pos.count, extent=pos.extent, width=pos.width)
            labels.append(pos)
    return tuple(labels)


@dataclass(frozen=True, eq=False)
class Term:
    labels: tuple[Label, ...]

    @property
    def operands(self) -> tuple[Term, ...]:
        return ()


@dataclass(frozen=True, eq=False)
class Input(Term):
    index: int
    one_hot: bool = False


class Start(Enum):
    """Default stored entries per unit init scale, before traced laws and zero starts."""
    DRAW = auto()
    ONES = auto()
    INVERSE_DEPTH = auto()    # unit total step across the stream at base depth


@dataclass(frozen=True, eq=False)
class Param(Term):
    """Read W, optionally as stop(W) + differential * (W - stop(W))."""
    slots: tuple[tuple[str, int] | None, ...] = ()     # per label its ("param", side, k) axis (None: a broadcast)
    differential: Term | None = None
    start: Start = Start.DRAW


@dataclass(frozen=True, eq=False)
class Fac(Term):
    """The engine's multiplier (`ctx.factor`)."""
    labels: tuple[Label, ...] = ()


@dataclass(frozen=True)
class FixedRead:
    """A shape or table callback that receives no op multiplier."""
    read: Callable

    def __call__(self, ctx):
        fields = ("ratios", "dtype", "size", "buffer", "runtime_size")
        return self.read(SimpleNamespace(**{k: getattr(ctx, k) for k in fields if hasattr(ctx, k)}))


@dataclass(frozen=True)
class Table:
    """A fixed tensor source, even if recorded as one number. Only externally named sources have a name."""
    name: str | None


@dataclass(frozen=True, eq=False)
class Const(Term):
    value: object = None        # fixed or ctx -> its value
    like: Input | None = None   # shape only
    scale: Mono | None = None   # a ctx -> value's growth exponent (None: not stated)
    table: Table | None = None

    def resolve(self, ctx):
        return self.value(ctx) if callable(self.value) else self.value


@dataclass(frozen=True, eq=False)
class Buf(Term):
    value: Callable = None      # ctx -> the buffer
    floor: str | None = None    # its entries' stated floor (`POSITIVE`, `NONNEGATIVE`; None: any finite)
    recorded: object = None     # values holding every entry it reads (a runtime selection's source), else None
    moving: bool = False        # updated between training steps (not held fixed like the batch)
    whole: Callable | None = None   # ctx -> values holding every entry it reads at any extent (None: ``value``'s)
    table: Table | None = None


@dataclass(frozen=True, eq=False)
class Ein(Term):
    args: tuple[Term, ...] = ()
    name: str | None = None

    @property
    def operands(self):
        return self.args


@dataclass(frozen=True, eq=False)
class Co(Term):
    fn: str = ""                # scalar instruction or activation key; sqrt0 selects zero slope at zero
    args: tuple[Term, ...] = ()
    attr: object = None         # the function's constant (clamp's floor)

    @property
    def operands(self):
        return self.args


@dataclass(frozen=True, eq=False)
class Red(Term):
    how: str = "sum"
    over: tuple[Label, ...] = ()
    arg: Term = None
    name: str | None = None
    groups: int = 1             # the first feature label's entries fall in this many contiguous groups (GroupNorm)
    axes: tuple = ()            # per ``over`` label the executed axis naming it in the input it names (None: none)
    statistic: Reduction | None = field(default=None, kw_only=True)  # physical extents behind reduced label runs
    first: Term | None = None   # max: first eligible winner in axis order; None splits ties

    @property
    def operands(self):
        return (self.arg,)


@dataclass(frozen=True)
class ScaledCount:
    """A count specified by a reference value and a scaling monomial rather than a graph dimension."""
    size: Mono
    base_size: int

    def resolve(self, ctx, where="selection"):
        import math
        import sys
        try:
            v = self.base_size * self.size.value(ctx.ratios)
            # Each power contributes the errors of pow and of rounding the ratio and exponent.
            tolerance = sys.float_info.epsilon * abs(v) * sum(
                2 + abs(float(p)) * (0.5 + abs(math.log(ctx.ratios[a]))) for a, p in self.size.powers)
        except KeyError as e:
            raise ValueError(f"{where}: the top count's axis {e} has no ratio at this shape") from e
        if abs(v - round(v)) > tolerance:
            raise ValueError(f"{where}: the top count is {v}, not an integer, at this shape")
        return round(v)


def _extent_law(count):
    if isinstance(count, int):
        return ONE, count
    if isinstance(count, (Dim, ScaledCount)):
        return count.size, count.base_size
    return None, None


@dataclass(frozen=True, eq=False)
class Sel(Term):
    """The detached indicator of the largest entries along one axis."""
    arg: Term
    along: Label
    executed_k: Dim | ScaledCount | int
    finite: bool = field(default=False, kw_only=True)

    @property
    def k(self):
        return _extent_law(self.executed_k)[0]

    @property
    def every(self):
        """Selecting the whole axis at every size requires equal reference counts as well as equal growth."""
        extent = self.along.dim if self.along.extent == "infer" else self.along.extent
        scale, base = _extent_law(extent)
        return not self.finite and extent is not None and (
            self.executed_k == extent or base is not None and _extent_law(self.executed_k) == (scale, base))

    def resolve(self, ctx):
        count = self.executed_k
        if isinstance(count, ScaledCount):
            return count.resolve(ctx)
        return ctx.size(count) if isinstance(count, Dim) else count

    @property
    def operands(self):
        return (self.arg,)


@dataclass(frozen=True)
class Aff:
    """Replace axis by window and tap: stride * window + dilation * tap - lo, filling outside.
    Negative padding crops. A tuple kernel acts on a run of axes with row-major taps."""
    axis: Label
    window: Label
    tap: Label | None = None
    lo: object = 0
    hi: object = 0
    stride: object = 1
    dilation: object = 1
    kernel: object = 1
    fill: float = 0.
    mode: str = "zeros"
    reverse: bool = False

    def frames(self):
        many = isinstance(self.kernel, tuple) and not isinstance(self.kernel[0], str)
        n = len(self.kernel) if many else 1

        def repeat(v):
            return v if many and isinstance(v, tuple) and not isinstance(v[0], str) else (v,) * n
        return tuple(zip(*map(repeat, (self.lo, self.hi, self.stride, self.dilation, self.kernel)), strict=True))


@dataclass(frozen=True)
class Mod:
    """Read (out - shift) mod the input size. Default extent: the same size."""
    axis: Label
    out: Label
    shift: object = 0
    extent: object = None


@dataclass(frozen=True)
class Gat:
    """Fixed indices along axis. An integer picks one entry and removes the axis."""
    axis: Label
    out: Label | None
    ids: tuple[int, ...] | slice | int


@dataclass(frozen=True)
class Cat:
    """Join operands along axes (default: out in each operand)."""
    out: Label
    axes: tuple[Label, ...] = ()


@dataclass(frozen=True)
class Radix:
    """Unflatten the row-major index of outs into axes. One extent may be "infer"."""
    axes: tuple[Label, ...]
    outs: tuple[Label, ...]
    extents: tuple = ()


@dataclass(frozen=True)
class Bc:
    """Every entry along a new axis reads the same coordinate."""
    axis: Label
    extent: object


@dataclass(frozen=True)
class Drop:
    """Remove a singleton axis."""
    axis: Label


Ix = Aff | Mod | Gat | Cat | Radix | Bc | Drop


@dataclass(frozen=True, eq=False)
class Move(Term):
    args: tuple[Term, ...]
    ix: Ix

    @property
    def operands(self):
        return self.args


@dataclass(frozen=True, eq=False)
class Pred(Term):
    """Indicator of a relation ("<=", "<", "=", "and") over coordinates, counts, add, mul, floordiv,
    ("floor32", index, scale) rounding the product in float32, and ("table", values, *indices).
    ("coord", expr) gives the numeric index, ("size", label) its extent."""
    pred: tuple


@dataclass(frozen=True, eq=False, init=False)
class Stop(Term):
    arg: Term

    def __init__(self, arg):
        super().__init__(arg.labels)
        object.__setattr__(self, "arg", arg)

    @property
    def operands(self):
        return (self.arg,)


@dataclass(frozen=True, eq=False)
class Draw(Term):
    """One fresh sample per coordinate. law(ctx, empty tensor) gives the samples in label order, ``law.mean`` their
    expectation. A change is taken at a fixed draw, as at a fixed batch (`Primitive.changes`)."""
    law: Callable


@dataclass(frozen=True, eq=False)
class Fold(Term):
    """One step on a stream; count repetitions of the step contribute to the named sum."""
    step: Term
    stream: Term
    count: Mono
    name: str | None = None

    @property
    def operands(self):
        return (self.step,)


def move(labels, ix: Ix, *args: Term) -> Move:
    return Move(tuple(labels), args, ix)


def coord(label: Label) -> Pred:
    return pred(("coord", label))


def size(label: Label) -> Pred:
    return pred(("size", label))


def pred(expr: tuple) -> Pred:
    def free(e):
        if isinstance(e, Label):
            yield e
        elif isinstance(e, tuple) and e[0] != "size":
            for arg in e[2 if e[0] == "table" else 1:]:
                yield from free(arg)
    return Pred(tuple(dict.fromkeys(free(expr))), expr)


@dataclass(frozen=True, eq=False)
class Slot(Term):
    """Inside a `Rec`: its state before the step, or an operand at the step's position."""


@dataclass(frozen=True, eq=False)
class Rec(Term):
    """A recurrence along the position: the state starts at zero; at each position ``step`` reads it and the operands
    there and gives the next state and the output there. ``memory``: the positions the state sums."""
    args: tuple[Term, ...] = ()
    state: Slot = None
    at: tuple[Slot, ...] = ()
    next: Term = None
    out: Term = None
    memory: Mono = None
    name: str | None = None
    reverse: bool = False

    @property
    def operands(self):
        return self.args


@dataclass(frozen=True)
class Defn:
    out: Term
    executes_as: Callable | None = None       # kernel for a primitive; absent for Graph.define
    # Value contracts: origins hold on any derived map (point, table or draw rows); centres on point rows only.
    origins: tuple[int, ...] = ()
    centres: frozenset[int] | None = None
    # Reading conventions, not part of the executed value compared by correspondence.agrees.
    normalise: tuple[Label, ...] = ()    # base factor includes inverse square root of these extents
    coherence: Mono | None = None        # effective horizon of the moment reading
    tape_layout: bool = False   # lowering converts physical axes to the TP tape layout
    domain: tuple[Ix, ...] = ()  # index requirements retained after simplifying the value


def recurrence(args: tuple[Term, ...], state: tuple[Label, ...], out: tuple[Label, ...], memory: Mono,
               step: Callable, name: str) -> Rec:
    """``step(state, *operands at the position) -> (next state, output there)`` along the position label of ``out``."""
    here = Slot(state)
    position = next(lab for lab in out if lab.sort == POSITION)
    at = tuple(Slot(tuple(lab for lab in a.labels if lab != position)) for a in args)
    following, there = step(here, *at)
    return Rec(out, args, here, at, following, there, memory, name)


def ein(out: tuple[Label, ...], *args: Term, name: str | None = None) -> Ein:
    return Ein(out, args, name)


def co(fn: str, *args: Term, attr=None) -> Co:
    labels = tuple(dict.fromkeys(lab for a in args for lab in a.labels))
    return Co(labels, fn, args, attr)


def red(how: str, over: tuple[Label, ...], arg: Term, name: str | None = None, groups: int = 1,
        axes: tuple = (), *, first: Term | None = None, statistic: Reduction | None = None) -> Red:
    """Grouped (``groups`` > 1), the first reduced feature label stays: each entry holds its group's statistic."""
    kept = next(lab for lab in over if lab.dim is not None) if groups != 1 else None
    return Red(tuple(lab for lab in arg.labels if lab not in over or lab is kept),
               how, over, arg, name, groups, axes, first, statistic=statistic)


def view_source(out):
    """The sole input of a path of unary index maps, or None.
    A Cat is a partition even if constructed with just one part."""
    from .memo import table
    sources = table(view_source)
    path = []
    while out not in sources:
        if not isinstance(out, Move) or isinstance(out.ix, Cat) or len(out.args) != 1:
            sources[out] = out if isinstance(out, Input) else None
            break
        path.append(out)
        out, = out.args
    source = sources[out]
    for node in path:
        sources[node] = source
    return source


def walk(t: Term, *, bodies: bool = True, auxiliary: bool = False):
    """Each node once, operands first. Include recurrence bodies by default; ``auxiliary`` also visits
    max eligibility masks and parameter differentials."""
    return _walk(t, bodies, auxiliary)


@fact
def _walk(t, bodies, auxiliary):
    seen: dict[int, Term] = {}

    active = set()
    stack = [(t, False)]
    while stack:
        x, done = stack.pop()
        if id(x) in seen:
            continue
        if done:
            active.remove(id(x))
            seen[id(x)] = x
            continue
        if id(x) in active:
            raise DerivationError("cycle in a definition; use Rec for recurrence")
        active.add(id(x))
        stack.append((x, True))
        stack.extend((a, False) for a in reversed(children(x, bodies, auxiliary)))
    return tuple(seen.values())


def children(x: Term, bodies: bool = True, auxiliary: bool = False) -> tuple[Term, ...]:
    """The terms `walk` visits directly below ``x``, in its order."""
    below = (*x.operands, *((x.stream,) if isinstance(x, Fold) else ()),
             *((x.like,) if isinstance(x, Const) and x.like is not None else ()))
    if auxiliary:
        if isinstance(x, Red) and x.first is not None:
            below += (x.first,)
        if isinstance(x, Param) and x.differential is not None:
            below += (x.differential,)
    return (*below, x.next, x.out) if bodies and isinstance(x, Rec) else below


def softmax(x: Term, along: Label, name="denominator", sink=None) -> Co:
    """Normalise exponentials, optionally with one more logit in the denominator."""
    shift = red("max", (along,), x)
    if sink is not None:
        shift = co("max", shift, sink)
    shift = Stop(shift)     # the shift cancels: its gradient is exactly zero, so no backward sum reads it
    e = co("exp", co("sub", x, shift))
    den = red("sum", (along,), e, name)
    if sink is not None:
        den = co("add", den, co("exp", co("sub", sink, shift)))
    return co("div", e, den)


def patches(x: Term, tap: Label, attrs: dict | None) -> Move:
    """Convolution on the trailing position axes, with one flattened tap label."""
    if attrs is None:       # a graph-API convolution records no geometry: one position axis, its window unknown
        return move((*x.labels, tap), Aff(P, P, tap, None, None, None, None, tap.dim), x)
    kernel = attrs["kernel_size"]
    mode = attrs.get("padding_mode", "zeros")
    lo = hi = attrs.get("padding", 0)
    dilation = attrs.get("dilation", 1)
    if mode != "zeros":
        pads = attrs["pre_padding"]
        lo, hi = tuple(pads[-2::-2]), tuple(pads[::-2])
    elif lo == "valid":
        lo = hi = 0
    elif lo == "same":
        ds = (dilation,) * len(kernel) if isinstance(dilation, (int, Dim)) else dilation
        total = tuple(d * (k - 1) if isinstance(d, int) and isinstance(k, int) else ("mul", d, ("add", k, -1))
                      for d, k in zip(ds, kernel))
        lo = tuple(p // 2 if isinstance(p, int) else ("floordiv", p, 2) for p in total)
        hi = tuple((p + 1) // 2 if isinstance(p, int) else ("floordiv", ("add", p, 1), 2) for p in total)
    ix = Aff(P, P, tap, lo, hi, attrs.get("stride", 1), dilation, kernel, mode=mode)
    frames = ix.frames()
    axes = x.labels[-len(frames):]
    taps = (tap,) if len(frames) == 1 else tuple(
        Label(f"tap{i}", FEATURE, extent=frame[-1]) for i, frame in enumerate(frames))
    for axis, slot, frame in zip(axes, taps, frames, strict=True):
        x = move((*x.labels, slot), Aff(axis, axis, slot, *frame, mode=mode), x)
    if len(taps) == 1:
        return x
    return move((*x.labels[:-len(taps)], tap), Radix(taps, (tap,), ("infer",)), x)
