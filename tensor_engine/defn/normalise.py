"""A ratio to the root of the numerator's own quadratic statistic.

The numerator reappears in the derivative: the input VJP subtracts the radial component and, for
centring, the constant. Treating the two factors as independent would lose the projection.
"""
from .memo import fact
from ..assumptions import BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, LAYER_NORM_UNCORRELATED
from ..exponents import ONE
from ..primitives.base import Primitive
from ..rulelang import (NOTHING, ONE_, UPDATE, Absent, Cat, Do, Flag, If, Input, Let, Need, Ref, Regime, Saturate,
                        Str, Sub, Sum, Term, Var, claim, str_eq)
from . import contractions, term
from .rules import Transfer, broadcast
from .structure import core


@fact
def parts(t):
    """Cut the projection at its numerator, not at the leaves of the surrounding program."""
    constant = gain = None
    match t:
        case term.Co(fn="mul", args=(y, term.Const(labels=()) as constant)):
            t = y
    match t:
        case term.Co(fn="mul", args=(y, term.Param() as weight)) if set(weight.labels) <= set(y.labels):
            gain, t = weight, y
    found = core(t)
    if found is None:
        return None
    x, square, eps, clamp = found
    if square.how not in ("sum", "mean") or not clamp and eps.labels:
        return None
    kind = "l2" if square.how == "sum" else "rms"
    if kind == "rms" and (source := contractions.centred_source(square)) is not None:
        x, kind = source, "layer"
    return x, kind, square, gain, constant, eps, clamp


def matches(variant, parts_):
    return (isinstance(parts_[0], term.Input)
            and (variant is None or variant == parts_[1]))


def applies(op, parts_):
    from .scalar import machine_epsilon
    x, _, square, gain, constant, floor, clamp = parts_
    reduction = op.attrs["over"]
    first = {l: sum(m.width or 1 for m in x.labels[:k]) for k, l in enumerate(x.labels)}
    axes = tuple(a for l in square.over if l in first for a in range(first[l], first[l] + (l.width or 1)))
    return (matches(op.attrs["norm_kind"], parts_) and (gain is not None) == (op.param is not None)
            and square.groups == reduction.groups
            and axes == reduction.executed(sum(l.width or 1 for l in x.labels))
            and all(l in first for l in square.over) and sum((l.terms for l in square.over), ONE) == reduction.size
            and bool(op.attrs.get("clamp")) == clamp
            and (floor if clamp else floor.value) == (
                machine_epsilon if op.attrs.get("default_eps") else op.attrs["eps"])
            and (None if constant is None else constant.value) == op.attrs.get("constant_gain"))


HAS_GAIN, ZERO_GAIN, FLOOR_BOUND = Flag("has_param"), Flag("zero_gain"), Flag("floor_bound")
L2, CENTRED = str_eq(Str("norm_kind"), "l2"), str_eq(Str("norm_kind"), "layer")
GAIN = If(HAS_GAIN, Need(Var("sigma"), "the norm gain's sigma"), ONE_)
# a unit-L2 norm over D entries makes each entry D^-1/2 (unit-RMS: 1) (claims.L2_NORM_OUTPUT)
L2_SHIFT = If(L2, Term(claim("L2_NORM_OUTPUT", gain=ONE_, size=Var("over_size")), 0, 1), ONE_)
# the length of a unit-L2 norm's output vector: size / 2 (unit-RMS: 1)
L2_LENGTH = Sub(ONE_, L2_SHIFT)
# its gain's (claims.RMS_NORM_OUTPUT, for any input), then the unit-L2 conversion
OUTPUT = Sum(Term(claim("RMS_NORM_OUTPUT", gain=GAIN), 0, 1), L2_SHIFT)
# the root of the moment m the floor is added to (`Norm.eps_moment`): the input's RMS, an l2 norm's vector length
ROOT = Sum(Input(0), L2_LENGTH)


def through_floor(nominal):
    """On the floor branch the divisor is constant. Restore the root factor cancelled in the eps-free
    reading (RMS_NORM_OUTPUT); floor_attained states when the resulting upper bound is attained."""
    return If(FLOOR_BOUND, Sum(nominal, ROOT), nominal)


def _stated(self, op, assumptions=None):
    centred = op.attrs["norm_kind"] in CENTRED.values     # its backward also annihilates the constant exactly
    stated = Primitive.own_stated(self, op, assumptions)
    return (tuple(a for a in stated if not centred or a is not BOUNDED_RADIAL_SHARE)
            + ((LAYER_NORM_UNCORRELATED, BOUNDED_CENTRED_SHARE) if centred else ()))


def normalise(x):
    """The relative change, capped at a full rotation. A gain update uses the unit upper bound."""
    value = Do(Regime(x.value.index, "input", False, L2_LENGTH, divisor=True), through_floor(OUTPUT))
    moved = through_floor(Sub(Sum(Ref("gain"), x.change), x.value))
    relative = If(Absent(x.change), NOTHING, Saturate(moved, Ref("gain")))
    change = If(ZERO_GAIN, NOTHING, Let("gain", OUTPUT, Cat(relative, through_floor(UPDATE))))

    def pull(g):
        args = dict(g=g, gain=GAIN, x=x.value)
        grad = If(L2, claim("L2_NORM_BACKWARD", g=g, gain=GAIN, size=Var("over_size"), x=x.value),
                  If(CENTRED, claim("LAYER_NORM_BACKWARD", **args), claim("RMS_NORM_BACKWARD", **args)))
        return x.pull(through_floor(grad))
    return Transfer(value, change, pull, (BOUNDED_RADIAL_SHARE,), broadcast(through_floor(L2_SHIFT)), _stated)


@fact
def sites(out):
    return tuple(t for t in term.walk(out, bodies=False) if core(t) is not None)


@fact
def projected(out):
    """Output projection, as distinct from a projection inside a logit."""
    from .laws import radial
    return radial(out.step if isinstance(out, term.Fold) else out, term.Term)


@fact
def statistic(out):
    """The one statistic to validate, even below a contraction."""
    from .laws import radial
    found = sites(out)
    return radial(found[0], term.Term) if len(found) == 1 else None


@fact
def at_rest(defn):
    """For an interpolated write test the projection at zero step: its numerator is the incoming state.
    The coefficient may vanish even with a nonzero branch. This is not a zero test of the branch alone."""
    from dataclasses import replace
    from .fold import write
    out = defn.out
    if isinstance(out, term.Fold) and (pair := write(out)) and pair[1] is not None:
        r = projected(out)
        x = out.stream
        square = replace(r.square, arg=term.co("sq", x))
        return term.Defn(term.co("mul", x, term.co("rsqrt", term.co("add", square, r.floor))))
    return defn


def trailing(r):
    if r and r.square.groups == 1 and None not in r.dims and r.source.labels[-len(r.dims):] == r.square.over:
        return r.dims


def multiple(op, out, over):
    from .. import core as verified
    from ..primitives.base import unknown_value
    from . import bounds
    from .scalar import _number
    if not verified.available():
        return False
    match out:
        case term.Co(fn="mul", args=(term.Input(index=0), term.Fac())):
            return bounds.known_scale(op, out)
    r = projected(out)
    if not (r and not r.centred and isinstance(r.source, term.Input) and r.source.index == 0 and trailing(r) == over):
        return False
    for g in r.gains:
        if isinstance(g, term.Param):
            if op.param.zero_init or unknown_value(op) is not None or op.value_mapped:
                return False
        elif callable(g.value) or bounds._ask(f"mul {_number(g.value)} 1 1 1 0 _ 0 0 0")[3] != "1":
            return False
    return True


def measure(r, op, xs, w, ctx):
    """Evaluate the numerator in float64, keeping one entry per group rather than broadcasting the statistic."""
    import torch
    from types import SimpleNamespace
    from ..errors import UnsupportedMeasurementError
    from ..torch_ops import per_group
    from .run import node_value

    if w is None and any(isinstance(n, term.Param) for n in term.walk(r.source)):
        raise UnsupportedMeasurementError(f"{op.output.name}: its renormalised sum reads its step, which the "
                                          "executor does not read")
    double = SimpleNamespace(dtype=torch.float64, factor=lambda op: ctx.factor(op))
    x = node_value(r.source, r.source, op, [a.double() for a in xs], None if w is None else w.double(), double)
    axes, split = grouping(r, x)
    floor = 0.0
    if r.centred:
        # Centring n entries in the recorded dtype errs by at most n u max|x| per entry.
        size = per_group(x.abs(), axes, split, lambda g, ds: g.amax(ds, keepdim=True))
        floor = (x.numel() // size.numel() * torch.finfo(xs[r.source.index].dtype).eps / 2 * size) ** 2

    def reduce(g, ds):
        if r.centred:
            g = g - g.mean(ds, keepdim=True)
        return (torch.sum if r.summed else torch.mean)(g.square(), ds, keepdim=True)

    return per_group(x, axes, split, reduce), r.against(op), floor


def grouping(r, x):
    from .run import _axes_over, _flat, _spread
    value = _spread(x, r.source.labels)
    axes = _axes_over(value, r.square.over)
    if r.square.groups == 1:
        return axes, None
    feature = next(l for l in r.square.over if l.sort == term.FEATURE)
    return axes, (_flat(value).index(feature), r.square.groups)


def tangential(r, use):
    import torch
    from ..torch_ops import per_group
    if r is None or r.centred:
        return None
    x = use.inputs[r.source.index].double()
    axes, split = grouping(r, x)

    def total(t):
        return per_group(t, axes, split, lambda g, ds: g.sum(ds, keepdim=True).expand_as(g))

    with torch.no_grad():
        # At ones, execution returns the applied gain times a scalar per group, which cancels.
        u = use.run([torch.ones_like(use.inputs[r.source.index])]).double() * use.grad.double()
    norm_u, norm_x = total(u * u), total(x * x)
    fraction = (total((u - total(u * x) / norm_x * x) ** 2) / norm_u).sqrt()
    fraction = torch.where(norm_x > 0, fraction, 1.0)
    return torch.where(norm_u > 0, fraction, torch.nan), int(total(torch.ones_like(x)).flatten()[0])
