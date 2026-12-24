"""Exact scaled sums and activation facts. The scalar DAG handles general arithmetic and dtype-specific floors."""
from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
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
from .memo import dependent, fact, term_for
from .scalar import _function, _list, _nonempty, _number

HALF_OVERFLOW = 65520     # 2^15 (2 - 2^-11): float16 rounds this magnitude and above to infinity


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
    """A literal must survive conversion through the narrowest supported exponent range (float16's: from
    `HALF_OVERFLOW` on, its half rounds to infinity)."""
    from struct import pack, unpack
    if not isinstance(value, Real) or not isinstance(value, (int, Fraction)) and not math.isfinite(value):
        return False
    if abs(Fraction(value)) >= HALF_OVERFLOW or not known_scalar(value):
        return False
    rounded, = unpack("e", pack("e", value))
    return known_scalar(rounded)


def precisions(value):
    """The executable representations used for both table and scalar scale checks: none without torch (its callers
    then certify nothing)."""
    if importlib.util.find_spec("torch") is None:
        return
    import torch
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        yield torch.as_tensor(value, dtype=dtype)


def loaded_denominators(op, out) -> Passed:
    """Every table ``out`` divides by is a module buffer loaded at each scale, its values unrecorded, and its
    ``base_factor`` is a certified constant. No bound on 1 / t follows from the entries, so the multiplier's scale is
    the stated premise `MULTIPLIER_SCALE_BOUNDS` (`known_scale` is False); the executed values are checked at load
    (`certified_entries`)."""
    divisors = [n.args[1] for n in term.walk(out) if isinstance(n, term.Co) and n.fn == "div"]
    return ("buffer" in op.attrs and bool(divisors) and all(
        isinstance(d, term.Buf) and d.recorded is None for d in divisors)
        and fixed_scalar(op.attrs.get("base_factor", 1.)))


def certified_entries(table, divide, base=1., shift=None) -> Passed:
    """The multiplier read from ``table`` (``shift``: the running variance's (table + shift)^-1/2; ``divide``: its
    reciprocal) and its product with ``base`` are finite and nonzero at every supported execution precision."""
    checked = False
    for entries in precisions(table):
        checked = True
        if shift is not None:
            entries = (entries + shift).rsqrt()
        gain = entries.reciprocal() if divide else entries
        for values in (entries, gain, gain * base):
            low, high = values.abs().aminmax()
            if not known_scalar(low.item()) or not known_scalar(high.item()):
                return False
    return checked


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
    return certified_entries(table, divide, base)     # a finite divisor need not have a finite inverse


def image(out):
    from .structure import activation
    a = activation(out)
    return a if a is not None and _function(out) != "?" else None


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


def _logits(t):
    """x (and a sink) of exp(x - s) / (sum exp(x - s) [+ exp(sink - s)]) with s constant along the sum, else None: s
    cancels, so the ratio's derivative reads only them."""
    match t:
        case term.Co(fn="div", args=(term.Co(fn="exp", args=(term.Co(fn="sub", args=(x, s)),)) as e, den)):
            total, sinks = den, ()
            match den:
                case term.Co(fn="add", args=(term.Red() as part, term.Co(fn="exp", args=(term.Co(
                        fn="sub", args=(sink, shift)),)))) if shift is s:
                    total, sinks = part, (sink,)
            match total:
                case term.Red(how="sum", arg=arg, over=over) if arg is e and not any(a in s.labels for a in over):
                    return (x, *sinks)
    return None


def _events(out):
    """Hazards on every derivative path: `term.walk`'s terms plus a max's first-winner term, a cancelling shift's
    excepted (`_logits`)."""
    seen, todo = set(), [out]
    while todo:
        t = todo.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        logits = _logits(t)
        todo.extend(term.children(t) if logits is None else logits)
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
