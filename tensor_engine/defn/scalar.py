"""The scalar projection of a definition. The codec supplies the DAG and rounds row measurements
in the kernel dtype. Signs, floors and divisor decisions live in Core/Scalar and Core/ScalarTerm."""
from __future__ import annotations

import math
import sys
import threading
import weakref
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .. import core
from ..errors import DerivationError
from ..activations import ACTIVATIONS, resolve
from . import term
from .memo import dependent


# A replacement executor under an old registry key does not inherit the original function's guarantees.
_KERNELS = dict(ACTIVATIONS)


def machine_epsilon(ctx):
    """The machine epsilon literal, resolved at execution, not at trace."""
    import torch
    return torch.finfo(ctx.dtype).eps


def _binding(t, *, built_in=False) -> str | None:
    """Resolve a scalar constructor, validating any family member and its actual execution table: None for a replaced
    executor. ``built_in`` (a wire's built-in law): None, not a refusal, for all but arithmetic and original executors;
    a new registration carries its own executor contract."""
    if built_in:
        name = _checked(t)
        return None if name in ACTIVATIONS and name not in _KERNELS else name
    from .program import require
    from .regions import _ARITY
    fn = t.fn
    require(type(fn) is str and bool(fn), t, "a canonical scalar function name")
    name = fn
    if "@" in fn and fn not in ACTIVATIONS:
        name, _, _ = fn.partition("@")
        try:
            ACTIVATIONS[fn]  # validate the generated member against the registered open interval
        except (KeyError, ValueError):
            require(False, t, "a registered scalar family member")
    if name in _ARITY:
        require(len(t.args) == _ARITY[name], t, "the scalar constructor's arity")
    executor = sys.modules.get("tensor_engine.torch_ops")
    # Until torch_ops is loaded its table comes from the registry.
    table = {} if executor is None else executor.ACTIVATIONS
    if name not in ACTIVATIONS:
        return None if name in _KERNELS or fn in table else name
    if name in _KERNELS:
        # Metadata (e.g. a readout certificate) can change without changing execution.
        original, current = _KERNELS[name], ACTIVATIONS[name]
        if (current.torch is not original.torch or current.parameter != original.parameter
                or current.program is not original.program or current.preserves_values != original.preserves_values
                or current.monotone != original.monotone or current.one_signed != original.one_signed
                or current.zero_at_zero != original.zero_at_zero or current.derivative_at_zero != original.derivative_at_zero
                or current.flat != original.flat or current.breakpoints != original.breakpoints
                or current.taylor != original.taylor or current.program_excess != original.program_excess):
            return None
    else:
        require(name not in _ARITY and "@" not in name, t,
                "an unambiguous registration distinct from arithmetic and family keys")
    # A generated member is resolved from the family, not a separately installed kernel.
    if fn in table:
        try:
            expected = resolve(ACTIVATIONS[fn].torch)
        except ImportError:
            require(False, t, "torch to validate the loaded execution table")
        require(name == fn and table[fn] is expected, t, f"an execution contract for the replacement of {fn}")
    return name


def _checked(t):
    """`_binding`, reading a refusal as a replaced executor (None): what a fact query may not rely on."""
    try:
        return _binding(t)
    except DerivationError:
        return None


def validated(out) -> bool:
    """Whether every scalar constructor in ``out`` runs its validated executor (`_binding`)."""
    return all(_checked(n) is not None for n in term.walk(out) if isinstance(n, term.Co))


def _function(t):
    """Share family-wide properties only after checking the exact executed member."""
    name = _binding(t)
    if name is None:
        return "?"
    if name in ACTIVATIONS and name not in _KERNELS:
        return core._name("registered:" + t.fn)
    return core._name(name)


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
    from .program import require
    ports = [t.index for t in nodes if isinstance(t, term.Input)]
    require(all(type(i) is int and i in range(len(op.inputs)) for i in ports) and len(ports) == len(set(ports)),
            out, "a single binding for each input port")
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
            x = float(torch.tensor(float(x), dtype=_dtype(precision)))
        return _number(x) if math.isfinite(x) else None

    def table(value, fixed=True):
        """A table's wire: its entries' sign as executed; a non-finite one is no leaf. ``fixed``: the same in both
        executions a change compares (else a buffer updated between steps)."""
        sign = "0 0 0 0"
        if not callable(value):
            import torch
            x = torch.as_tensor(value, dtype=torch.float64)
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
            fn = _function(t)
            if t.fn == "clamp":
                q = literal(t.attr)
                return "clamp " + q if q is not None else "?"
            if t.fn == "mul" and len(t.args) == 2:
                a, b = t.args
                if (isinstance(a, term.Input) and isinstance(b, term.Input) and a.labels == b.labels
                        and op.inputs[a.index] is op.inputs[b.index]):
                    return "square"
            return "co " + fn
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


def _port(arg, out):
    """(the input an operand reads, None where at the output's coordinate or else the operand's labels), None where it
    is more than an input, singleton-broadcast or dropped."""
    leaf = arg
    while isinstance(leaf, term.Move) and isinstance(leaf.ix, (term.Bc, term.Drop)):
        leaf, = leaf.args
    if not isinstance(leaf, term.Input):
        return None
    return leaf.index, None if arg is leaf and arg.labels == out.labels else arg.labels


def _operands(out):
    """The ports of a product with the labels of each broadcast one (None: read at the output's coordinate). Never
    identify two gathered entries."""
    if isinstance(out, term.Co) and out.fn == "mul":
        ports = tuple(_port(a, out) for a in out.args)
        if None not in ports:
            return ports
    return ()


def powers(inputs):
    """Counts of repeated tensor leaves, sharing the graph rather than expanding the product."""
    from ..primitives import of
    from ..primitives.base import scoped_memo, term_for
    if not core.available():
        return None
    seen = scoped_memo("pointwise powers")        # by tensor name
    stack = list(inputs)
    while stack:
        x = stack[-1]
        if x.name in seen:
            stack.pop()
            continue
        op = x.producer
        defn = None if op is None else term_for(of(op), op)
        slots = () if defn is None else _operands(defn.out)
        if not slots:
            seen[x.name] = Counter({x.name: 1})
        elif pending := [op.inputs[i] for i, _ in slots if op.inputs[i].name not in seen]:
            stack.extend(pending)
        else:    # a broadcast factor is another coordinate's entry: never one with the same tensor read in place;
            # keyed by its tensor and final labels, so a repeat through nested broadcasts still merges
            seen[x.name] = sum((seen[op.inputs[i].name] if labels is None else
                                Counter({(k[0] if isinstance(k, tuple) else k, labels): n for k, n in seen[op.inputs[i].name].items()})
                                for i, labels in slots), Counter())
    counts = sum((seen[x.name] for x in inputs), Counter())
    repeated, even = core.ask("scalar.powers " + _list(counts.values()))
    return repeated == "1", even == "1"


def lower(op, defn, floors, precision="exact"):
    from .bounds import scaled
    if precision == "exact" and (result := scaled(op, defn.out, tuple(floors))):
        return result.lower
    bound = scalar(op, defn, floors, None, (), precision).lower
    if bound is None and (slots := _operands(defn.out)):
        facts = powers([op.inputs[i] for i, _ in slots])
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
def _window(op, defn):
    """Supply raw mask and layout evidence. Only a nonempty piece on the summed axis can witness a joined row."""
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
    return core.ask(f"scalar.window {wire} {masked} {_list(pieces)} {_list(pads)}")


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
        if (window := _window(op, defn)) != "_":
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


def _positive_literal(op, value):
    """The narrowest supported dtype: Scalar.literal_sound covers the binary32 intermediate."""
    if not core.available():
        return False
    literal = term.Const((), value)
    _, wire, _ = program(op, term.Defn(literal))
    return _reply(f"scalar float16 0 {wire} 0 0 0 0").lower == "positive"


def jet(op, defn, z, pz, d=(), z1=(), dp=False):
    """The first differential and finite step, conditional on both divisor guards but for ``still``."""
    from .program import require
    # Unlike a missing sign, an unknown zero can make a dormant parameter appear trainable.
    zero_port = any(z) or any(z1)
    for n in term.walk(defn.out):
        if isinstance(n, term.Co):
            name = _binding(n)
            require(name is not None, n, f"an onset law for the replacement of {n.fn}")
            if name in ACTIVATIONS and zero_port:
                require(name in _KERNELS, n, f"an onset law at zero for the registration of {n.fn}")
                if ACTIVATIONS[name].parameter is not None:
                    require(_positive_literal(op, abs(ACTIVATIONS[n.fn].derivative_at_zero)), n,
                            "derivative support at zero in every execution dtype")
    return _step(op, defn, tuple(z), pz, tuple(d), tuple(z1), dp)


@dependent
def _step(op, defn, z, pz, d, z1, dp):
    start = [*z, *([bool(pz)] if op.param else [])]
    finish = [*z1, *([bool(pz) and not dp] if op.param else [])] if z1 else start
    moved = [*d, *([dp] if op.param else [])] if d else [False] * len(start)
    _, wire, _ = program(op, defn)
    flags = " ".join(_list(map(int, row)) for row in (start, finish, moved))
    return _jet(f"scalar.jet {flags} {wire}")


def uniform_map(op, defn):
    """Encode the actual scalar applications, not the family projection used for signs.
    Only unary registry calls and the chart decoder supply scalar application contracts."""
    from .canonical import number
    from .correspondence import labelled, placed
    from .program import dims
    from .run import physical_axes
    out = defn.out
    if (not core.available() or not isinstance(out, term.Co) or dims(out) != op.output.dims
            or not placed(op.output, out) or physical_axes(len(out.labels), out.labels) is None):
        return False
    nodes = term.walk(out)
    ids, labels, ports = {}, {}, []
    body, registered, axes = [], [], []
    for n in nodes:
        ids[n] = len(ids)
        axes.append(_list(labels.setdefault(l, len(labels)) for l in n.labels))
        if type(n) not in (term.Input, term.Const, term.Co) or not labelled(n):
            return False
        binding = False
        if isinstance(n, term.Input):
            if type(n.index) is not int or n.index not in range(len(op.inputs)):
                return False
            source = op.inputs[n.index]
            if n.one_hot or source.dims != dims(n) or not placed(source, n):
                return False
            ports.append(n)
            code = f"in {n.index} _ 0 0"
        elif (q := number(n)) is not None:
            code = "const " + _number(q)
        elif isinstance(n, term.Co) and n.attr is None:
            name = _binding(n)
            if name is None or name in ACTIVATIONS and name not in _KERNELS:
                return False
            binding = name in _KERNELS
            code = "co " + core._name(n.fn)
        else:
            return False
        body.append(code + " " + _list(ids[a] for a in n.operands))
        registered.append(int(binding))
    if [p.index for p in ports] != list(range(len(op.inputs))):
        return False
    wire = " ".join((str(len(op.inputs)), str(len(labels)), _list(body), *axes, _list(registered)))
    return core.uniform_map(wire)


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


def precision_paths():
    return _paths("precision_paths")


def copy_paths():
    return _paths("copy_paths")


def _image_budget(out, values, base):
    """Bound bit growth before requesting an exact series, even through shared squares."""
    from .canonical import number
    from .program import require

    def bits(q):
        return max(q.numerator.bit_length(), q.denominator.bit_length())

    sizes = {}
    for n in term.walk(out):
        if isinstance(n, term.Input):
            size = bits(values[n.index].exact)
        elif isinstance(n, term.Fac):
            size = bits(Fraction(base))
        elif (q := number(n)) is not None:
            size = bits(q)
        else:
            # One product, common-denominator sum, or square in the exact series language.
            operands = [sizes[a] for a in n.operands]
            size = max(sum(operands) + 1, 2 * max(operands, default=0))
        require(size <= 2048, n, "a uniform exact image within the rational bit budget")
        sizes[n] = size


def zero_chain(op, defn, values, zero):
    """Check the composed registry differential even when zero bypasses image evaluation.
    Zero is a valid dead pullback, but a positive product below the execution floor
    cannot be used to infer a live update. This is a veto, not a proof of activity."""
    from .structure import activation
    from .program import require
    chains = _paths("uniform_zero_derivatives")
    chains.pop(op.output, None)
    if not zero or defn is None or not core.available():
        return
    leaf = activation(defn.out)
    if leaf is None:
        return
    port, = defn.out.args
    value = values[port.index]
    if value is None or not value.zero:
        return
    product = chains.get(op.inputs[port.index], Fraction(1)) * Fraction(leaf.derivative_at_zero)
    require(max(product.numerator.bit_length(), product.denominator.bit_length()) <= 2048,
            defn.out, "a composed derivative support calculation within the rational bit budget")
    require(core.uniform_support("image 1 " + _number(product)) == "1", defn.out,
            "composed derivative support across execution precisions")
    chains[op.output] = product


def _flat_port(t):
    if isinstance(t, term.Co) and len(t.args) == 1:
        arg, = t.args
        if isinstance(arg, term.Input):
            return arg.index
    return None


def uniform(op, defn, values, pz=None):
    from ..uniform_value import Uniform, ZERO_VALUE
    from .program import require
    if any(v is not None for v in values):
        for n in term.walk(defn.out):
            if isinstance(n, term.Co):
                name = _binding(n)
                require(name is not None and (name not in ACTIVATIONS or name in _KERNELS), n,
                        f"an onset law at a uniform input for {n.fn}")
                if name in _KERNELS and _KERNELS[name].parameter is not None:
                    require(False, n, "a value and derivative support law across dtypes at a nonzero uniform input")
    # Carry uncertainty across boundaries even when the value reader returns None.
    # Overwrite on every visit: the live zero flags can change between onset steps.
    if not core.available():
        return None
    copy_paths().pop(op, None)
    paths = uniform_paths()
    paths[op.output] = any(v is not None or paths.get(t, t.producer is not None)
                           for t, v in zip(op.inputs, values))
    from .structure import activation
    from .entrywise import program as series_program
    limited = precision_paths()
    limited.pop(op.output, None)
    if any(t in limited and v is not ZERO_VALUE for t, v in zip(op.inputs, values)):
        # A join can expose the shift alone, e.g. (x + c) + (-x).
        require(len(op.inputs) == 1, defn.out, "a common-precision support law across a join")
        limited[op.output] = True
    charts = chart_paths()
    charts.pop(op.output, None)
    unresolved = _paths("unresolved_uniform")
    unresolved.pop(op.output, None)
    nodes, wire, _ = program(op, defn)
    ports = (flag for t, v in zip(op.inputs, values, strict=True)
             for flag in (v is not None, v is ZERO_VALUE, t in charts, charts.get(t, False), t in unresolved))
    from ..primitives.base import parameter_law
    law = parameter_law(op) if op.param is not None else None
    drawn = law == "normal"
    zero_start = law == "zero" and op.param.trainable
    starts = (isinstance(n, term.Param) and drawn for n in nodes)
    leaf = activation(defn.out)
    sensitive = bool(leaf and (leaf.flat or leaf.parameter or _binding(defn.out) not in _KERNELS))
    flags = " ".join(str(int(x)) for x in (*ports, bool(pz), zero_start, *starts, sensitive))
    chart, pending, closed, boundary, need = core.uniform_support(f"frame {wire} {flags} 0")
    for draw, addend in _addends(op, nodes, values, charts, unresolved) if chart == "1" else ():
        chart, pending, closed, boundary, need = core.uniform_support(f"frame {wire} {flags} 1 {addend}")
        if chart == "0":
            _cleared(op, draw)
            break
    if chart == "1":
        charts[op.output] = False
    if pending == "1":
        unresolved[op.output] = True
    require(boundary == "0", defn.out, f"a support law across a flat registry boundary at {op.output.name}")
    from .transport import values as aliases
    if slots := aliases(defn):
        slot, = slots
        return values[slot]
    t = defn.out
    require(need == "0", t, "a uniform-input onset support law across an unresolved image")
    ports = [n.index for n in term.walk(t) if isinstance(n, term.Input)]
    if (closed == "1" and ports and all(values[i] is not None for i in ports) and op.param is None
            and (not activation(t) or all(values[i].zero for i in ports))):
        from ..jets import Jet
        expression = series_program(op, t)
        if expression.series is not None:
            _image_budget(t, values, expression.base)
        series = expression.jet([Jet.constant(0 if v is None else v.exact) for v in values])
        if series is not None:
            return _uniform_image(defn, values, series.value[0], expression.base)
        require(not op.has_factor, t, "a uniform-input onset support law for a varying factor")
        if any(isinstance(n, (term.Const, term.Buf)) for n in nodes):
            return _onset(op, defn, nodes, wire, values)
    if (slot := _flat_port(t)) is not None:
        v = values[slot]
        if v is not None:
            points = _list(_number(x) for x, _ in v.points())
            if leaf is not None and not v.zero:
                require(not any(q in leaf.breakpoints for q, _ in v.points()), t,
                        "an executed pullback law at the uniform breakpoint")
            reply = core.ask(f"scalar.flat {_function(t)} {points}")
            if reply != "_":
                exact, *executed = reply.split()
                return _consistent(t, Uniform(Fraction(exact), tuple(float(Fraction(x)) for x in executed)))
            leaf = activation(t)
            if leaf is not None and not v.zero:
                _uniform_support(t, v)
            charts[op.output] = False
    return None


_swept = ContextVar("swept_graph", default=(None, None))


@contextmanager
def sweeping(graph, cleared=None):
    """The graph an init sweep reads (None: a later sweep, whose stepped parameters depend on every draw): its frames
    may ask the core's fresh-draw law; ``cleared`` (a dict) receives each cleared frame's output and its draw's
    parameter."""
    token = _swept.set((graph, cleared))
    try:
        yield
    finally:
        _swept.reset(token)


def _cleared(op, draw):
    cleared = _swept.get()[1]
    if cleared is not None:
        cleared[op.output.name] = draw


def _dependence(graph):
    """The swept graph's dependence wire (`Core/Dependence.lean`'s nodes and carries; a draw: the engine's normal law
    read through no value map) and its tensor and parameter tokens."""
    from ..graph import Graph
    from ..primitives.base import parameter_law
    from ..provenance import local_sources
    from ..roles import blocks
    tensors = {t: f"t{i}" for i, t in enumerate(graph.tensors.values())}
    params = {name: f"p{i}" for i, name in enumerate(graph.params)}

    def node(op):
        drawn = op.param is not None and parameter_law(op) == "normal" and not op.value_mapped
        param = "_ 0" if op.param is None else f"{params[op.param.name]} {int(drawn)}"
        stream = "_" if op.stream_role is None else tensors[Graph.stream_of(op.output)]
        return f"{tensors[op.output]} {param} {stream} {_list(tensors[t] for t in op.inputs)}"
    carries = [f"{tensors[graph.tensors[name]]} {tensors[block.output]} "
               f"{_list(params[q] for q in sorted(local_sources(graph, block)))} "
               f"{_list(tensors[o.output] for o in block.ops)}" for name, block in blocks(graph).items()]
    return tensors, params, f"{_list(map(node, graph.ops))} {_list(carries)}"


def _addends(op, nodes, values, charts, unresolved):
    """Candidates for the core's fresh additive draw (`Core/ScalarSupport.lean`'s `Addend`), one per port of unknown
    value whose producer holds a parameter: that parameter's name and the wire (the port, each program's multiplier
    nodes, the producer's ports with no chart or pending obligation, and the swept graph). The core decides; without a swept graph there is none."""
    from ..primitives import of
    from .memo import term_for
    graph = _swept.get()[0]
    if graph is None or not any(t in charts for t in op.inputs):
        return

    def factors(ns):
        return " ".join(str(int(isinstance(n, term.Fac))) for n in ns)
    dependence = None
    for slot, (t, v) in enumerate(zip(op.inputs, values)):
        producer = t.producer
        if v is not None or producer is None or producer.param is None:
            continue
        defn = term_for(of(producer), producer)
        if defn is None:
            continue
        made, produced, _ = program(producer, defn)
        dependence = dependence or _dependence(graph)
        tensors, params, wire = dependence
        clean = " ".join(str(int(x not in charts and x not in unresolved)) for x in producer.inputs)
        own = "_" if op.param is None else params[op.param.name]
        ports = " ".join(tensors[x] for x in op.inputs)
        yield producer.param.name, f"{slot} {factors(nodes)} {produced} {factors(made)} {clean} {own} {ports} {wire}"


def _onset(op, defn, nodes, wire, values):
    """The core's uniform-onset law (`scalar.onset`) through one predicate (a coordinate relation or a 0/1 table) and
    runtime regularizers: one exact value; one value, or a nonzero one, on the visible keys of a mask whose -inf
    entries the output declares hidden (live through its mask, not one value); or every entry
    finite and the value not identically zero, though not one rational (a count or a regularizer fixes it): not
    one value, its readers' uniform paths left unresolved."""
    from .alternating import Regularizer
    from .program import require
    t = defn.out
    facts = []
    for i, n in enumerate(nodes):
        if isinstance(n, term.Const) and isinstance(n.value, Regularizer):
            eps = op.attrs[n.value.key]     # a runtime numeric moves by a positive scale: its sign is the base's
            require(eps >= 0, t, "a nonnegative runtime regularizer")
            facts.append(f"{i} positive" if eps > 0 else f"{i} value 0 1")
        if isinstance(n, term.Pred):  # an indicator: its 0/1 classes split the entries (a coordinate relation's too)
            facts.append(f"{i} predicate")
    counts = []
    for i, n in enumerate(nodes):
        sizes = [_extent(lab) for lab in n.over] if isinstance(n, term.Red) else [None]
        if None not in sizes and math.prod(sizes) % n.groups == 0:
            counts.append(f"{i} {math.prod(sizes) // n.groups}")
    inputs = " ".join(_number(0 if v is None else v.exact) for v in values)
    reply = core.ask(f"scalar.onset {wire} {inputs} {_list(facts)} {_list(counts)}")
    require(reply != "_", t, "a uniform-input onset support law for fixed data")
    if reply == "nonzero":
        return None
    kind, *exact = reply.split()
    if kind == "masked":
        from ..primitives.base import MASKED, visible_keys
        keys = visible_keys(op.output)
        require(keys is not None and keys.hidden == MASKED, t, "the mask's -inf entries read as hidden keys")
        return None     # live through its mask even at q = 0: its reader's distribution over the visible keys
    exact = Fraction(*exact)
    if not any(isinstance(n, term.Red) for n in nodes):
        return _uniform_image(defn, values, exact, op.attrs.get("base_factor", 1.0))
    # through a reduction the executions are not read at one scalar point: an exact zero stays refused
    require(exact != 0, t, "executed zero support for a reduced uniform-input onset value")
    return None


def _uniform_image(defn, values, exact, base):
    """The core's constant series, checked against each execution at those uniform inputs."""
    from .program import require
    from types import SimpleNamespace
    from ..uniform_value import Uniform

    def execute(xs, dtype):
        ctx = SimpleNamespace(dtype=dtype, factor=lambda _: base)
        return defn.executes_as(xs, None, ctx)

    try:
        return _consistent(defn.out, Uniform.through(execute, exact, values))
    except ImportError:
        require(False, defn.out, "uniform execution evidence from torch at each precision")


def _consistent(out, result):
    from .program import require
    require(result is not None and core.uniform_support(
        "image " + _list(_number(q) for q, _ in result.points())) == "1", out,
        "consistent uniform-input onset support across execution precisions")
    return result


def _uniform_support(t, value):
    """Enclose the value and tangent of the registry program on the known input box.
    The slots are constant in the Gaussian variable: their certified expectations bound
    the squares themselves. No inference from monotonicity or sampled autograd."""
    from .. import gauss_quad
    from .program import require
    leaf = ACTIVATIONS[t.fn]
    reason = "value and derivative support at a uniform input"
    points = [Fraction(q) for q, _ in value.points()]
    lo, hi = min(points), max(points)
    require(max(map(abs, points)) <= 64, t, "a uniform support enclosure within the elementary-function budget")
    require(leaf.program is not None and not leaf.program_excess and leaf.float32_contraction is None
            and not any(lo <= x <= hi for x in leaf.breakpoints), t, reason)
    b = gauss_quad.Program()
    x = b.param(0)
    y = leaf.program(b, x)
    slope = b.derivative(y, x)
    bounds = gauss_quad.expectations(b, (b.sq(y), b.sq(slope)), box=((lo, hi),),
                                     tolerance=Fraction(1, 1000), sizes=lambda _: (1, 1))
    # Conditional on the stated error budget for each square: the largest reference
    # unit roundoff (bfloat16) times 1 + the upper bound. Binary16 has the smallest range.
    for lower, upper in bounds:
        require(core.uniform_support(f"margin {_number(lower)} {_number(upper)}") == "1", t, reason)


def _may_supply_image(op, known):
    """Can a sweep pass a uniform value other than ZERO_VALUE? Overapproximate the
    three return paths of uniform: aliases, closed scalar series and flat pieces.
    This only locates obligations; it never certifies a live value or derivative."""
    from ..primitives import of
    from .entrywise import program as series_program
    from .memo import term_for
    from .transport import values as aliases
    primitive = of(op)
    d = term_for(primitive, op)
    if d is None:
        return False
    if slots := aliases(d):
        slot, = slots
        return known.get(op.inputs[slot].producer, False)
    t = d.out
    if op.param is not None or series_program(op, t).series is None:
        return _flat_port(t) is not None
    # A closed image reads known values on every port. If no input can
    # supply a nonzero image, the same zero rule as forward_value applies.
    if any(known.get(x.producer, False) for x in op.inputs):
        return True
    if {n.index for n in term.walk(t) if isinstance(n, term.Input)} != set(range(len(op.inputs))):
        return True
    try:
        return not primitive.forward_zero(op, [True] * len(op.inputs), None)
    except DerivationError:
        # A hypothetical all-zero start need not be admissible. Keep the
        # premise; the actual sweep still requires its own onset law.
        return True


def uniform_premises(op, defn):
    """State the conditional error budget independently of the sweep and its current zero flags."""
    from ..assumptions import per_op
    from ..primitives.base import _upstream, scoped_memo
    from .structure import activation
    from .transport import values as aliases
    if defn is None or activation(defn.out) is None or not core.available() or aliases(defn):
        return ()
    port, = defn.out.args
    source = op.inputs[port.index]
    known = scoped_memo(_may_supply_image)
    for producer in _upstream(source, known):
        known[producer] = _may_supply_image(producer, known)
    if not known.get(source.producer, False):
        return ()
    return (per_op("uniform execution support", op.output.name,
        "When using a uniform-input support enclosure, the registry program and its weak derivative represent "
        "the kernel and its chosen pullback. All lanes and devices have finite intermediates; rounding, "
        "saturation and order change each squared result by at most (1 + its certified upper bound)/256. "
        "The interval calculation checks the remaining margin, not this implementation error assumption."),)
