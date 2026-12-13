"""A primitive's single definition (`Primitive.defn`): a term over labelled values from which its reads and sums are
derived (`defn.reads`, `defn.counts`), with the kernel it executes as.

A label names one coordinate space; equal labels in one term are the same coordinates. Its sort: `BATCH` (the
examples), `POSITION` (the op's own position axis), `KEY` (a pairwise tensor's key axis), `FEATURE` (a graph `Dim`).
``count``: the terms a sum over it adds (a feature label's dim's size unless bound otherwise: a key's visible keys, a
recurrence's memory, a routed group's selected members). A value's labels are its axes, in order.

Instructions: `Ein` (product of its operands over the union of their labels, summed over those not in its own),
`Co` (a coordinatewise function, operands broadcast over the union), `Red` (a sum or mean over some labels), `Sel`
(a detached top-k indicator along a label), `Window` (a convolution's patches), `Rec` (a recurrence along the
position). Leaves: `Input` (an op input; ``one_hot``: a lookup's ids), `Param` (the op's parameter, each axis its
slot), `Fac` (the engine's multiplier), `Const`, `Buf`, and inside a `Rec` its `Slot`s. ``name``: what a sum is called
(`counts`). ``executes_as``: the kernel `Primitive.run` calls; the term interpreted (`defn.run`) gives the same output
(`tests/test_defn.py`)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..exponents import Mono
from ..graph import Dim

BATCH, POSITION, KEY, FEATURE = "b", "p", "k", "f"


@dataclass(frozen=True)
class Label:
    name: str
    sort: str
    dim: Dim | None = None
    count: Mono | None = None
    shows: tuple | None = None      # a key: ("all",) every key, or ("window", unsure) those its pairs show
    width: int | None = None        # a position label's executed axes (None: the run the other labels leave)

    @property
    def terms(self) -> Mono:
        return self.dim.size if self.count is None else self.count


def feature(dim: Dim, tag: str = "", count: Mono | None = None) -> Label:
    return Label(dim.name + tag, FEATURE, dim, count)


def features(dims) -> tuple[Label, ...]:
    """A label per dim, a repeated dim's later occurrences each their own."""
    return tuple(feature(d, f"#{dims[:k].count(d)}" if d in dims[:k] else "") for k, d in enumerate(dims))


B = Label("b", BATCH)
P = Label("p", POSITION)


def position(count: Mono | None = None) -> Label:
    return Label("p", POSITION, count=count)


def laid_out(t, features: tuple[Label, ...], b: Label = B, p: Label = P,
             axis: Callable | None = None) -> tuple[Label, ...]:
    """``t``'s labels (``features`` its dims') in its executed axis order: (batch, positions, *dims) unless its
    recorded layout places them otherwise (a run of position entries one position label, a later run another; a lead
    dim the op is applied across, not among ``t``'s dims, a position label of its own). ``axis``: a label per executed
    position axis, ``axis(k)`` that of axis ``k`` (``p`` is axis 1's)."""
    layout = t.physical_layout
    if layout is None or len(layout) < 2 or list(layout[2:]) == list(t.dims) and layout[0] == "batch":
        return (b, p if axis is None else axis(1), *features)
    spare = iter([p, *(Label(f"p{k}", POSITION) for k in range(1, len(layout)))])
    by_dim: dict[Dim, list[Label]] = {}
    for d, lab in zip(t.dims, features):
        by_dim.setdefault(d, []).append(lab)
    labels: list[Label] = []
    for entry in layout:
        if entry == "batch":
            labels.append(b)
        elif entry in t.dims:
            if not by_dim[entry]:
                raise ValueError(f"{t.name}'s layout places {entry.name} more often than its dims")
            labels.append(by_dim[entry].pop(0))
        elif isinstance(entry, Dim):
            labels.append(Label(f"lead {entry.name}@{len(labels)}", POSITION, entry))
        elif axis is not None:
            labels.append(axis(len(labels)))
        elif not labels or labels[-1].sort != POSITION or labels[-1].dim is not None:
            labels.append(next(spare))
    if any(by_dim.values()):
        raise ValueError(f"{t.name}'s layout does not place all of its dims")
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


@dataclass(frozen=True, eq=False)
class Param(Term):
    slots: tuple[tuple[str, int] | None, ...] = ()     # per label its ("param", side, k) axis (None: a broadcast)


@dataclass(frozen=True, eq=False)
class Fac(Term):
    """The engine's multiplier (`ctx.factor`)."""
    labels: tuple[Label, ...] = ()


@dataclass(frozen=True, eq=False)
class Const(Term):
    value: Callable = None      # ctx -> its value


@dataclass(frozen=True, eq=False)
class Buf(Term):
    value: Callable = None      # ctx -> the buffer


@dataclass(frozen=True, eq=False)
class Ein(Term):
    args: tuple[Term, ...] = ()
    name: str | None = None
    grads: tuple[str | None, ...] = ()     # per operand, the name of the sum its gradient adds (`counts`)

    @property
    def operands(self):
        return self.args


@dataclass(frozen=True, eq=False)
class Co(Term):
    fn: str = ""                # "mul", "add", "sub", "div", "rsqrt", "sq", "sqrt", "clamp", or an activation's key
    args: tuple[Term, ...] = ()
    attr: object = None         # the function's constant (clamp's floor)
    grads: tuple[str | None, ...] = ()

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

    @property
    def operands(self):
        return (self.arg,)


@dataclass(frozen=True, eq=False)
class Sel(Term):
    """The 0 / 1 indicator of the ``k`` largest entries of ``arg`` along ``along`` (detached; its gradient is none)."""
    arg: Term = None
    along: Label = None
    k: Mono = None
    executed_k: Callable = None     # ctx -> k
    every: bool = False             # k is every entry at every size (not just in exponent)

    @property
    def operands(self):
        return (self.arg,)


@dataclass(frozen=True, eq=False)
class Window(Term):
    """A convolution's patches: per output position the input's window of ``taps`` (`torch_ops.convolution_patches`)."""
    arg: Term = None
    taps: Label = None
    spatial: Callable = None        # ctx -> the executed spatial attributes
    covers: bool = False            # every input position lies in some window (stride 1)

    @property
    def operands(self):
        return (self.arg,)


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
    grad: str | None = None     # the sum the state's gradient adds over the memory

    @property
    def operands(self):
        return self.args


@dataclass(frozen=True)
class Defn:
    out: Term
    executes_as: Callable       # (xs, w, ctx) -> the output
    gradient: str | None = None     # why the kernel's gradient is not the term's (a custom backward the term does not
    #                                 express): anything derived from the term's gradient refuses
    # Value contracts, used only when the term derives a position-wise map.
    origins: tuple[int, ...] = ()
    centres: frozenset[int] | None = None


def recurrence(args: tuple[Term, ...], state: tuple[Label, ...], out: tuple[Label, ...], memory: Mono,
               step: Callable, name: str, grad: str) -> Rec:
    """``step(state, *operands at the position) -> (next state, output there)`` along the position label of ``out``."""
    here = Slot(state)
    at = tuple(Slot(tuple(lab for lab in a.labels if lab.sort != POSITION)) for a in args)
    following, there = step(here, *at)
    return Rec(out, args, here, at, following, there, memory, name, grad)


def ein(out: tuple[Label, ...], *args: Term, name: str | None = None, grads: tuple = ()) -> Ein:
    return Ein(out, args, name, grads)


def co(fn: str, *args: Term, attr=None, grads: tuple = ()) -> Co:
    labels = tuple(dict.fromkeys(lab for a in args for lab in a.labels))
    return Co(labels, fn, args, attr, grads)


def red(how: str, over: tuple[Label, ...], arg: Term, name: str | None = None, groups: int = 1,
        axes: tuple = ()) -> Red:
    """Grouped (``groups`` > 1), the first reduced feature label stays: each entry holds its group's statistic."""
    kept = next(lab for lab in over if lab.dim is not None) if groups != 1 else None
    return Red(tuple(lab for lab in arg.labels if lab not in over or lab is kept), how, over, arg, name, groups, axes)


def walk(t: Term):
    """Every term below ``t`` (itself included, a `Rec`'s body too), each once, operands first."""
    seen: dict[int, Term] = {}

    def visit(x: Term):
        if id(x) in seen:
            return
        for y in x.operands:
            visit(y)
        if isinstance(x, Rec):
            visit(x.next)
            visit(x.out)
        seen[id(x)] = x
    visit(t)
    return list(seen.values())
