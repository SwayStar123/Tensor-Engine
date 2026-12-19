"""One scalar DAG, its differential, and the laws on which the chart exponents are read."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .. import core, gauss_quad, rulelang as r
from ..activations import ACTIVATIONS
from ..assumptions import CHART_LAW
from ..errors import DerivationError
from . import diff, term
from .canonical import number, rebuild
from .correspondence import _local
from .memo import dependent, term_for
from .program import require

# Charts and quadrature contracts cover the shipped functions, not replacements under their names.
_REGISTERED = dict(ACTIVATIONS)


def cuts(out):
    """The unique tensor frontier of each Co, stopping at a mixed node. None denotes a closed scalar."""
    source = {}
    for x in term.walk(out):
        if number(x) is not None:
            source[x] = None
        elif isinstance(x, term.Co) and x.attr is None:
            leaves = {source[a] for a in x.args if source[a] is not None}
            source[x] = next(iter(leaves), None) if len(leaves) <= 1 else x
        else:
            source[x] = x
    return source


def builder(out, base):
    """Execute the user's subgraph, not reassociated products from the proposal."""
    port = term.Input(base.labels, 0)
    leaves = {(base.index, base.labels, base.one_hot): port} if isinstance(base, term.Input) else {}
    local = _local(out, {base: port}, leaves)
    require(local is not None and not getattr(base, "one_hot", False) and
            all(isinstance(n, (term.Co, term.Input)) or number(n) is not None for n in term.walk(local)),
            out, "a scalar expression on one dense tensor and fixed literals")

    def build(g, name, factor, x):
        from ..primitives.pointwise import Pointwise
        profile(local, x)
        return Pointwise._build(g, x, name, local)
    return build


def transfer(x):
    from .rules import Transfer
    mode = r.Str("chart_mode")
    bounded = r.StrIn(mode, ("bounded", "unit"))
    regime = r.If(bounded, r.Regime(x.value.index, "input (no growing scalar chart certificate)"), r.NOTHING)
    pin = r.If(r.StrIn(mode, ("unit", "growing")), r.Require(r.Sub(r.ONE_, x.value),
               "{name}: missing shrinking value or slope chart; need a nonshrinking input"), r.NOTHING)
    bound = r.If(bounded, r.Require(x.change, "{name}: missing growing derivative chart; need O(1) changes"),
                 r.NOTHING)

    def apply(factor, arg, degree):
        d = r.Str(degree)
        outer = r.Str(degree + "_outer")
        power = r.If(r.str_eq(d, "flat"), r.ONE_, r.Times(arg, d))
        # Where the slopes increase across zero, the exact profile is the maximum of the two lines.
        extra = r.If(r.str_eq(outer, "same"), r.NOTHING, r.Times(arg, outer))
        return r.present("CHART_TRANSFER", factor=factor, profile=r.Cat(power, extra))

    value = apply(r.ONE_, x.value, "chart_value")
    change = apply(x.change, r.Cat(x.value, x.change), "chart_slope")
    return Transfer(r.Do(regime, r.Do(pin, value)), r.Do(bound, change),
                    lambda g: x.pull(apply(g, x.value, "chart_slope")), (CHART_LAW,))


@dataclass(frozen=True)
class Profile:
    mode: str
    value: Fraction
    slope: Fraction
    value_outer: Fraction | None = None
    slope_outer: Fraction | None = None


@dependent
def _range(x):
    """For a fixed multiplier give the sign checker the literal actually multiplying the output."""
    from ..exponents import ONE
    from ..primitives import of
    from ..primitives.base import entry_ceiling, entry_floor
    from .scalar import scalar
    lo, hi = entry_floor(x), entry_ceiling(x)
    op = x.producer
    if op is not None and op.has_factor and op.factor == ONE and (d := term_for(of(op), op)):
        bound = {}
        for n in term.walk(d.out, auxiliary=True):
            bound[n] = term.Const((), op.attrs.get("base_factor", 1.)) if isinstance(n, term.Fac) else rebuild(n, bound)
        data = scalar(op, term.Defn(bound[d.out]), list(map(entry_floor, op.inputs)), list(map(entry_ceiling, op.inputs)))
        return lo or data.lower, hi or data.upper
    return lo, hi


def profile(out, x):
    from ..param_geometry import is_lookup_input
    from ..primitives.base import NONNEGATIVE, NONPOSITIVE, POSITIVE
    require(core.available(), out, core.UNAVAILABLE.name + ": cannot certify a scalar region")
    require(not is_lookup_input(x), out, "a dense input law rather than lookup ids")
    for key in _registered_keys(out):
        require(ACTIVATIONS.get(key) is _REGISTERED[key], out, f"a chart certificate for the replacement of {key}")
    lo, hi = _range(x)
    positive = lo in (POSITIVE, NONNEGATIVE)
    negative = hi == NONPOSITIVE
    require(not (positive and negative), out, "a nonzero input law for a scalar chart")
    return _profile(out, 1 if positive else -1 if negative else None)


@lru_cache(maxsize=512)
def _registered_keys(out):
    return {n.fn for n in term.walk(out) if isinstance(n, term.Co) and n.fn in _REGISTERED}


@lru_cache(maxsize=512)
def _profile(out, side):
    for n in term.walk(out):
        if isinstance(n, term.Co):
            binary = n.fn in ("add", "sub", "mul", "div", "pow", "max", "min")
            require(n.attr is None and n.fn not in ("share", "slope") and len(n.args) == 1 + binary and
                    (n.fn != "pow" or number(n.args[1]) is not None), n, "a literal scalar chart instruction")
    slope = diff.scalar(out)
    require(slope is not None, out, "a nonzero derivative certificate")
    pair = out, slope

    def chart(f, s):
        c = core.chart(f, s)
        if c is None or side is None or (c.positive if side == 1 else c.negative):
            return c
        return None  # all lower witnesses are on an excluded sign

    germ = tuple(chart(f, -1) for f in pair)
    tail = tuple(chart(f, 1) for f in pair)
    # A two-sided Gaussian has positive mass on every chart annulus and all polynomial moments.
    # Otherwise ask quadrature, including for the one-sided point-law reference.
    if side is not None or any(a is None and b is None for a, b in zip(germ, tail)):
        _unit(pair, side)
    if None in germ:
        if None in tail:
            return Profile("unit", Fraction(), Fraction())
        return Profile("growing", *(c.degree for c in tail))
    degrees = tuple(c.degree for c in germ)
    if any(c is None or c.degree < d for c, d in zip(tail, degrees)):
        return Profile("bounded", *degrees)
    return Profile("free", *degrees, *(c.degree if c.degree != d else None for c, d in zip(tail, degrees)))


def _unit(pair, side):
    """Certify strictly positive moments, not a floating sample of a possibly cancelling expression."""
    b = gauss_quad.Program()
    x = b.var() if side is None else b.rat(side)
    slots = {}
    for n in term.walk(term.Ein((), pair))[:-1]:
        if isinstance(n, term.Input):
            slots[n] = x
        elif (q := number(n)) is not None:
            slots[n] = b.rat(q)
        else:
            slots[n] = _instruction(b, n, *(slots[a] for a in n.args))
    try:
        bounds = gauss_quad.expectations(b, [b.sq(slots[a]) for a in pair], sizes=lambda _: (1, 1), tolerance=1e-3)
    except DerivationError as e:
        raise DerivationError(f"missing unit scalar chart certificate: {e}") from e
    for what, (lo, _) in zip(("value", "derivative"), bounds):
        require(lo > 0, pair[0], f"a positive {what} second-moment certificate (possible cancellation)")


def _instruction(b, n, x, y=None):
    fn = n.fn
    if fn in ("add", "sub", "mul"):
        return getattr(b, fn)(x, y)
    if fn == "div":
        return b.mul(x, b.inv(y))
    if fn == "reciprocal":
        return b.inv(x)
    if fn == "rsqrt":
        return b.inv(b.sqrt(x))
    if fn in ("sq", "sqrt", "neg"):
        return getattr(b, fn)(x)
    if fn == "pow":
        q = number(n.args[1])
        require(q is not None and q.denominator & (q.denominator - 1) == 0, n, "a dyadic power certificate")
        if not q:
            return b.rat(1)
        for _ in range(q.denominator.bit_length() - 1):
            x = b.sqrt(x)
        return b.power(b.inv(x) if q < 0 else x, abs(q.numerator))
    if fn == "cos":
        return b.sin(b.add(x, b.scaled(Fraction(1, 2), b.pi())))
    if fn in ("max", "min"):
        return b.scaled(Fraction(1, 2), getattr(b, "add" if fn == "max" else "sub")(b.add(x, y), b.abs(b.sub(x, y))))
    if fn == "share":
        return b.scaled(Fraction(1, 2), b.add(b.rat(1), b.sign(b.sub(x, y) if n.attr == "max" else b.sub(y, x))))
    if fn == "slope":
        key, _ = n.attr
        require(key in ACTIVATIONS, n, "an executed activation derivative certificate")
        if key == "relu":
            sign = b.sign(x)
            return b.scaled(Fraction(1, 2), b.add(sign, b.sq(sign)))
        return b.derivative(gauss_quad._activation(key, b, x), x)
    require(y is None and fn in ACTIVATIONS, n, "a scalar chart and quadrature certificate")
    return gauss_quad._activation(fn, b, x)
