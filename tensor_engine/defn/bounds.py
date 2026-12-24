"""Exact scaled sums and activation facts. The scalar DAG handles general arithmetic and dtype-specific floors."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from numbers import Real

import numpy as np

from .. import core
from ..activations import ACTIVATIONS
from ..checks import Passed
from ..exponents import Mono
from ..graph import total_size
from . import term
from .memo import dependent, fact, table, term_for
from .scalar import _checked, _list, _nonempty, _number


@dataclass(frozen=True)
class CountRatio:
    """Correct a nominal reciprocal count to the executed one (positive at every build)."""
    dims: tuple

    def __call__(self, ctx):
        return total_size(self.dims).value(ctx.ratios) / ctx.numel(self.dims)


@dataclass(frozen=True)
class NominalCount:
    """A nominal count, cancelling its reciprocal multiplier on an operation that divides by the executed count."""
    size: Mono

    def __call__(self, ctx):
        return self.size.value(ctx.ratios)


@dataclass(frozen=True)
class Scaled:
    lower: str | None = None
    upper: str | None = None
    known: bool = False
    strict: bool = False


@lru_cache(maxsize=4096)
def _ask(wire):
    return core.ask("scalar.bounds " + wire)


@fact
def spine(y):
    """Input or sum, fixed table, divide flag and summed dimensions. Broadcast singleton axes do not change a sum."""
    correction = None
    match y:
        case term.Co(fn="mul", args=(body, term.Const(labels=(), value=CountRatio(dims)))):
            correction, y = dims, body
    match y:
        case term.Co(fn="mul", args=(x, term.Fac()) | (term.Fac(), x)):
            pass
        case _:
            return None
    while isinstance(x, term.Move) and isinstance(x.ix, term.Bc):
        x, = x.args
    match x:
        case term.Red(how="sum", arg=term.Input(index=i), groups=1, over=axes):
            dims = tuple(a.dim for a in axes)
            if None not in dims and all(map(_nonempty, axes)) and (correction is None or correction == dims):
                return i, 1, False, dims
        case term.Input(index=i) if correction is None:
            return i, 1, False, ()
        case term.Co(fn="mul" | "div" as fn, args=(term.Input(index=i), table)) if correction is None:
            if isinstance(table, term.Const):
                return i, table.value, fn == "div", ()
            if isinstance(table, term.Buf):
                return i, table.recorded, fn == "div", ()
    return None


def _extrema(table):
    if isinstance(table, Real):
        return table, table, abs(table)
    if table is None or callable(table):
        return None
    import torch
    x = torch.as_tensor(table, dtype=torch.float64)
    if x.numel():
        return x.min().item(), x.max().item(), x.abs().min().item()


@dependent
def scaled(op, out, floors=(), ceilings=()):
    parts = spine(out)
    if parts is None:
        return None
    i, table, divide, dims = parts
    base = op.attrs.get("base_factor", 1.)
    stats = _extrema(table)
    if not core.available() or stats is None or not all(map(math.isfinite, (base, *stats))):
        return Scaled()
    lower = floors[i] if floors else None
    upper = bool(ceilings and ceilings[i])
    growth = lower == "positive" and op.factor is not None and core.le(-total_size(dims), op.factor)
    return _multiplier(base, stats, divide, lower, upper, growth, dims)


def _multiplier(base, stats, divide, lower, upper, growth, dims):
    numbers = " ".join(map(_number, (base, *stats)))
    nn, pos, np, known, strict = _ask(f"mul {numbers} {int(divide)} {lower or '_'} {int(upper)} 0 {int(growth)}")
    return Scaled("positive" if pos == "1" else "nonnegative" if nn == "1" else None,
                  "nonpositive" if np == "1" else None, known == "1", strict == "1" and not dims)


def known_scalar(value):
    """The multiplier test with no table."""
    return (core.available() and isinstance(value, Real) and math.isfinite(value)
            and _multiplier(value, (1, 1, 1), False, None, False, False, ()).known)


def fixed_gain(op):
    """A known, nonzero constant at init, including an explicit traced initialiser."""
    from ..primitives.base import parameter_law
    return (not op.value_mapped and parameter_law(op) == "const"
            and (op.param.init_law is None or known_scalar(op.param.init_constant)))


def fixed_scalar(value) -> Passed:
    """A literal must survive conversion through the narrowest supported exponent range."""
    from struct import pack, unpack
    try:
        if not known_scalar(value):
            return False
        # Half kernels may convert directly or through binary32 at a halfway boundary.
        rounded, = unpack("e", pack("e", value))
        single, = unpack("f", pack("f", value))
        via_single, = unpack("e", pack("e", single))
    except OverflowError:
        return False
    return known_scalar(rounded) and known_scalar(via_single)


def precisions(value):
    """The executable representations used for both table and scalar scale checks."""
    try:
        import torch
    except ImportError:
        return
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        yield torch.as_tensor(value, dtype=dtype)


@dependent
def known_scale(op, out=None) -> Passed:
    """The rule is reused at every supported execution precision. Certify the converted entries."""
    if out is None:
        from ..primitives import of
        out = term_for(of(op), op).out
    result = scaled(op, out)
    if result is None or not result.known:
        return False
    base = op.attrs.get("base_factor", 1.)
    if not fixed_scalar(base):
        return False
    _, table, divide, _ = spine(out)
    if isinstance(table, Real) and table == 1:
        return True
    # A finite divisor need not have a finite inverse.
    checked = False
    for entries in precisions(table):
        checked = True
        gain = entries.reciprocal() if divide else entries
        for values in (entries, gain, gain * base):
            low, high = values.abs().aminmax()
            if not known_scalar(low.item()) or not known_scalar(high.item()):
                return False
    return checked


def image(out):
    from .structure import activation
    a = activation(out)
    # A replaced executor has no image law: an unknown, not a refusal.
    return a if a is not None and _checked(out) is not None else None


def noncancelling(op, out):
    from ..primitives import of
    from ..primitives.base import entry_floor
    if not core.available():
        return False
    if a := image(out):
        return _ask(f"strict {int(a.strictly_positive)} {int(entry_floor(op.output) == 'positive')}") == "1"
    result = scaled(op, out)
    if result is None or not result.strict:
        return False
    producer = op.inputs[spine(out)[0]].producer
    return producer is not None and of(producer).noncancelling(producer)


def centred_mean(out):
    a = image(out)
    if a is not None and a.scale == "homogeneous" and core.available():
        # Elementwise kernels may return a rank-zero array; pass its scalar to the exact encoder.
        positive, negative = (np.asarray(a.numpy(x)).item() for x in (1., -1.))
        if _ask(f"mean {_number(positive)} {_number(negative)}") == "1":
            return "claims.ACT_HOMOGENEOUS_MEAN"
    return None


def conditional_mean(op, out, given):
    """Trace the one dependency of a shift; the core applies the shifts in execution order."""
    from .. import provenance
    from ..primitives import of
    from ..primitives.base import centred_write
    if not core.available():
        return None
    cache = provenance.once_in_scope("conditional means", given, None, dict, False)
    shifts = []
    while op not in cache:
        if a := image(out):
            # Reflection on a fresh symmetric write: E[f(x) | given] = (f(x) + f(-x)) / 2.
            if a.reflection is not None and centred_write(op.inputs[out.args[0].index], *given) is not None:
                cache[op] = Fraction(_ask(f"shift 1 {_number(a.reflection)} 0 1"))
                break
        match out:
            case term.Co(fn="add", args=(term.Input(index=i), term.Const(labels=(), value=Real() as c))) if (
                    math.isfinite(c)):
                x = op.inputs[i]
                if centred_write(x, *given) is not None:
                    cache[op] = Fraction(_ask(f"shift 0 {_number(0)} {_number(c)}"))
                    break
                parent = x.producer
                if parent is not None and (definition := term_for(of(parent), parent)) is not None:
                    shifts.append((op, c))
                    op, out = parent, definition.out
                    continue
        cache[op] = None
    found = cache[op]
    for owner, c in reversed(shifts):
        if found is not None:
            found = Fraction(_ask(f"shift 0 {_number(found)} {_number(c)}"))
        cache[owner] = found
    return found


def variant(op, out):
    from ..primitives.act import input_regime, SUBGAUSSIAN_LAW, NONPOSITIVE_RANGE
    from .structure import activation
    if a := activation(out):
        fn = out.fn.partition("@")[0]
        regime = input_regime(fn, op.inputs[out.args[0].index]) if a.on_range is not None else None
        return fn + {SUBGAUSSIAN_LAW: " (subgaussian)", NONPOSITIVE_RANGE: " (nonpositive)"}.get(regime, "")
    match out:
        case term.Red(how=how, over=(axis,), arg=term.Co(fn="where", args=(
                term.Pred(pred=("<=", src, row)), term.Input(), term.Const()))) if src == axis and row.extent == axis:
            return how
    return None


def _leaves(t):
    """A port for each non-literal leaf, in walk order."""
    from .canonical import number
    ports = {}
    for x in term.walk(t):
        if not x.operands and number(x) is None and x not in ports:
            ports[x] = term.Input(x.labels, len(ports))
    return ports


def _normal(t):
    """The canonical form of ``t`` where the core proves it the same function of the leaves, else ``t``: a Python
    normal form only proposes."""
    from .canonical import canonical
    from .correspondence import _local
    from .reads import valued
    from ..graph import Op
    proposal = canonical(t)
    ports = _leaves(t)
    if proposal == t or set(_leaves(proposal)) - set(ports):
        return t
    op = Op("", tuple(_port(x.labels) for x in ports), _port(t.labels))
    a, b = (_local(x, dict(ports)) for x in (t, proposal))
    if a is None or b is None or not all(map(_declared, (*term.walk(a), *term.walk(b)))):
        return t
    return proposal if core.equivalent(valued(op, term.Defn(a), "")[0], valued(op, term.Defn(b), "")[0]) else t


@fact
def point(t):
    """The literal the core's exact-real range proves ``t`` equal to everywhere on its domain, if any."""
    from .canonical import _literal, number
    from .correspondence import _local
    from ..graph import Op
    if not core.available() or number(t) is not None:
        return None
    ports = _leaves(t)
    out = _local(t, ports)
    if out is None or not all(map(_declared, term.walk(out))):
        return None
    row = core.row_facts(Op("", tuple(_port(x.labels) for x in ports), _port(out.labels)), term.Defn(out)).get(out)
    if row is None or row.lo is None or row.lo != row.hi or row.lo[1]:
        return None
    return _literal(row.lo[0])


def _edge(x):
    """Propose a same-label port and the other operand: a literal (None), a shift, or a term the core proves a literal
    (substituted). Only the core's edge certificate permits dropping the other operand."""
    from .canonical import number
    if not isinstance(x, term.Co) or x.attr is not None or len(x.args) != 2:
        return None
    ports = [a for a in x.args if a.labels == x.labels and number(a) is None]
    if len(ports) != 1:
        return None
    a, = ports
    b, = (arg for arg in x.args if arg is not a)
    if number(b) is not None:
        return a, None, {}
    # A live sum can be a proved literal (a simplex sum), a temperature and not a shift. A detached field is read as a
    # shift unproved: its prefixes are not resubmitted per edge.
    if not isinstance(b, term.Stop) and (c := point(b)) is not None:
        return a, None, {b: c}
    return (a, b, {}) if isinstance(b, (term.Stop, term.Red)) else None


def _live(field):
    """Stops leave the value action unchanged. Cache every shared prefix."""
    known, path = table(_live), []
    while field not in known and isinstance(field, term.Stop):
        path.append(field)
        field = field.arg
    value = known.get(field, field)
    for x in path:
        known[x] = value
    return value


def _translation(z, axes):
    """Only propose cuts. shift_sound checks each local wire; rewrite_row consumes the composed row path."""
    from .canonical import rebuild
    from .correspondence import _local
    known = table((_translation, axes))
    path = []
    x = z
    while x not in known:
        edge = _edge(x)
        if edge is None:
            known[x] = None if isinstance(x, term.Co) and any(isinstance(a, term.Stop) for a in x.args) else x
            break
        a, b, literal = edge
        path.append((x, a, b, literal))
        x = a
    for x, a, b, literal in reversed(path):
        stripped = known[a]
        if stripped is None or b is None and stripped is a:
            known[x] = stripped if stripped is None else _normal(rebuild(x, literal)) if literal else x
            continue
        # Check the frontier before rebuilding: an unrelated shared field is visited once, not per logit.
        if b is not None and _offset_reads(b, axes) != {a}:
            known[x] = None
            continue
        port = term.Input(a.labels, 0)
        # A first translation can be an arbitrary verified row field. Recentring an earlier
        # translation additionally needs the value action of the field on this port.
        ports, others = {a: port, **literal}, ()
        if b is not None:
            if stripped is a:
                ports[b] = term.Input(b.labels, 1)
                others = (b.labels,)
            else:
                live = _live(b)
                if any(child is not a for child in live.operands):
                    known[x] = None
                    continue
                ports[b] = rebuild(live, ports)
        action = character(_local(x, ports), axes, others)
        if (action is None or b is not None and action.translated is not port
                or not all(c.kind in ("shifted", "invariant") for c in (action.value, action.held))):
            known[x] = None
            continue
        # A further recentering must remove the previous shift. Otherwise even bounded logits can overflow.
        if b is not None and stripped is not a and action.value != core.Shift("invariant"):
            known[x] = None
            continue
        if b is not None:
            known[x] = stripped
        else:
            # Readers take a substituted literal in normal form, licensed by the core against the certified term.
            known[x] = _normal(rebuild(x, {a: stripped, **literal})) if literal else rebuild(x, {a: stripped})
    return known[z]


def _declared(x):
    """A cut cannot erase contradictory statistic metadata absent from the valued wire."""
    from .normalise import statistic
    from .correspondence import labelled
    if isinstance(x, term.Red):
        return (labelled(x) and x.groups == 1 and x.first is None
                and (x.statistic is None or x.statistic == statistic(replace(x, statistic=None))))
    return not isinstance(x, term.Co) or x.attr is None


def _port(labels):
    from ..graph import Tensor
    return Tensor("logit", tuple(l.dim for l in labels if l.sort == term.FEATURE))


def character(out, axes, others=()):
    """The input is a local logit port, not necessarily a graph input."""
    from .correspondence import labelled
    from ..graph import Op
    if out is None or not all(labelled(x) and _declared(x) for x in term.walk(out)):
        return None
    slot = _port(out.labels)
    inputs = (slot, *map(_port, others))
    return core.row_facts(Op("", inputs, slot), term.Defn(out), 0, axes).get(out)


def _certificate(out, axes):
    result = character(out, axes)
    return (result is not None and result.simplex == axes
            and result.value == result.held == core.Shift("invariant"))


@dataclass(frozen=True)
class Ratio:
    logits: term.Term
    axes: tuple
    sink: term.Param | None = None


@fact
def _measure_region(t):
    """Expose the additive mass region, with arbitrary expressions at its logit and offset ports."""
    from .correspondence import _local
    from ..graph import Op
    if not core.available() or not isinstance(t, term.Co) or t.fn != "div":
        return None
    # Cut after one translation edge per exponential. Longer shift chains are certified edge by edge.
    # Each additive constructor is needed only once per path. Further occurrences
    # are arbitrary mass ports, even if they themselves have a large additive DAG.
    region, pending = {t: None}, [(a, ()) for a in t.operands]
    while pending:
        x, path = pending.pop()
        if isinstance(x, term.Co) and x.fn == "exp":
            region[x] = None
            region.update((a, None) for a in x.args if isinstance(a, term.Co) and a.fn in ("add", "sub"))
        elif (isinstance(x, term.Red) and x.how == "sum") or (isinstance(x, term.Co) and x.fn == "add"):
            if type(x) not in path:
                region[x] = None
                pending.extend((a, (*path, type(x))) for a in x.operands)
    ports = {}
    for node in region:
        for a in node.operands:
            if a not in region and a not in ports:
                ports[a] = term.Input(a.labels, len(ports))
    inputs = tuple(_port(x.labels) for x in ports)
    out = _local(t, ports)
    if out is None or not all(map(_declared, term.walk(out))):
        return None
    result = core.row_facts(Op("", inputs, _port(out.labels)), term.Defn(out)).get(out)
    if result is None or result.own is None:
        return None
    return result, {v: k for k, v in ports.items()}


def own_sum(t):
    """The core identifies both occurrences of a mass by their one valued DAG address."""
    region = _measure_region(t)
    if region is None:
        return None
    result, source = region
    mass, extra, axes = result.own
    return source[mass], axes, source.get(extra)


@fact
def ratio(t):
    """The core reads the actual quotient and cancels any common extra-slot offset, including zero."""
    from .correspondence import _local
    region = _measure_region(t)
    if region is None:
        return None
    result, source = region
    if result.normalized is None:
        return None
    z, sink, offset, axes = result.normalized
    z, sink, offset = source[z], source.get(sink), source.get(offset)
    if z.labels != t.labels:
        return None
    if sink is not None:
        if (len(axes) != 1 or axes[0].sort != term.KEY or not isinstance(sink, term.Param)
                or sink.differential is not None or not set(sink.labels) <= set(t.labels).difference(axes)):
            return None
        if offset is not None and not _offset_reads(offset, axes) <= {z, sink}:
            return None
        return Ratio(z, axes, sink)
    if not _certificate(_local(t, {z: term.Input(z.labels, 0)}), axes):
        return None
    logits = _translation(z, axes)
    return Ratio(logits, axes) if logits is not None else None


def _offset_step(x):
    """Check one edge of an erased expression, with already defined operands as free real ports."""
    from ..graph import Op
    from .canonical import rebuild
    from .scalar import scalar
    # No erased literal arithmetic without a floating-intermediate witness.
    if not isinstance(x, (term.Stop, term.Red, term.Co)) or not _declared(x):
        return False
    ports = {}
    for arg in x.operands:
        if arg not in ports:
            ports[arg] = term.Input(arg.labels, len(ports))
    node = rebuild(x, ports) if ports else x
    op = Op("", tuple(_port(a.labels) for a in ports), _port(node.labels))
    definition = term.Defn(node)
    facts = core.row_facts(op, definition)
    if not facts:
        return False
    # Limit the syntax of proposed cuts. Finiteness of executed intermediates remains a premise.
    if isinstance(x, term.Red):
        return x.how in ("mean", "max")
    if isinstance(x, term.Stop) or x.fn in ("max", "min"):
        return True
    span = facts[node]
    return span.lo is not None and span.hi is not None and scalar(op, definition).safe


@fact
def _offset_reads(root, axes):
    """The frontier at key tensors and parameters. A shared row need not know which logits consume it."""
    known = table((_offset_reads, axes))
    stack = [(root, False)]
    while stack:
        x, done = stack.pop()
        if x in known:
            continue
        if isinstance(x, term.Param) or any(l in axes for l in x.labels):
            known[x] = {x}
        elif done:
            reads = set().union(*(known[a] for a in x.operands))
            known[x] = reads if len(reads) <= 2 and _offset_step(x) else {None}
        else:
            stack.append((x, True))
            stack.extend((a, False) for a in x.operands)
    return known[root]


def _events(out):
    """Hazards on every derivative path: `term.walk`'s terms plus a max's first-winner term, a cancelling shift's
    (`ratio`) and a stopped operand's excepted."""
    seen, todo = set(), [out]
    while todo:
        t = todo.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        row = ratio(t)
        if row:
            todo.append(row.logits)
            if row.sink is not None:
                todo.append(row.sink)
        elif not isinstance(t, term.Stop):
            todo.extend(term.children(t))
        if isinstance(t, term.Red) and t.first is not None:
            todo.append(t.first)
        if isinstance(t, term.Sel):
            yield f"sel {int(t.every)}"
        if isinstance(t, term.Red) and t.how == "max":
            # Eligibility can only remove competitors; don't assume any mask is full.
            sizes = [a.extent for a in t.over]
            yield f"max 1 {math.prod(sizes)}" if all(isinstance(n, int) for n in sizes) else "max 0"
        if isinstance(t, term.Co):
            if t.fn == "clamp":
                yield "clamp"
            elif t.fn.partition("@")[0] in ACTIVATIONS:
                a = ACTIVATIONS[t.fn]
                yield f"image {len(a.flat)} {len(a.breakpoints)}"


@fact
def hazards(out):
    if not core.available():
        return True, True
    dead, kink = _ask("hazards " + _list(_events(out)))
    return dead == "1", kink == "1"
