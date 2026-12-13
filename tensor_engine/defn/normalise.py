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
from .structure import projection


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
    match t:
        case term.Co(fn="mul", args=(_, term.Co(fn="rsqrt", args=(
                term.Co(fn="add", args=(_, term.Const(labels=()) as eps)),)))):
            clamp = False
        case term.Co(fn="div", args=(_, term.Co(fn="clamp", attr=eps, args=(
                term.Co(fn="sqrt" | "sqrt0", args=(term.Red(),)),)))):
            clamp = True
        case _:
            return None
    square = projection(t)
    if not square or square.how not in ("sum", "mean"):
        return None
    x = square.arg.args[0]
    kind = "l2" if square.how == "sum" else "rms"
    if kind == "rms" and (source := contractions.centred_source(square)) is not None:
        x, kind = source, "layer"
    return x, kind, square, gain, constant, eps, clamp


def plain_rms(parts_, eps):
    """Unweighted normalization of a full group, with the specified additive floor."""
    _, kind, square, gain, constant, floor, clamp = parts_
    return (kind == "rms" and square.groups == 1 and gain is None and constant is None and not clamp
            and floor.value == eps)


def matches(variant, parts_):
    return (isinstance(parts_[0], term.Input)
            and (variant is None or variant == parts_[1]))


def applies(op, parts_):
    from .scalar import machine_epsilon
    x, _, square, gain, constant, floor, clamp = parts_
    reduction = op.attrs["over"]
    axes = tuple(x.labels.index(l) for l in square.over if l in x.labels)
    recorded = machine_epsilon if op.attrs.get("default_eps") else op.attrs["eps"]
    actual = floor if clamp else floor.value
    return (matches(op.attrs["norm_kind"], parts_) and (gain is not None) == (op.param is not None)
            and square.groups == reduction.groups and axes == reduction.executed(len(x.labels))
            and len(axes) == len(square.over) and sum((l.terms for l in square.over), ONE) == reduction.size
            and bool(op.attrs.get("clamp")) == clamp
            # Identity keeps the original NaN available to the non-finite floor diagnostic.
            and (actual is recorded or actual == recorded)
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
    stated = Primitive.default_stated(self, op)
    return (tuple(a for a in stated if not centred or a is not BOUNDED_RADIAL_SHARE)
            + ((LAYER_NORM_UNCORRELATED, BOUNDED_CENTRED_SHARE) if centred else ()))


def _upstream(self, op, d, optimizer):
    from ..assumptions import FIXED_NORM_GROUP_ENTRIES
    from ..primitives.norm import undeclared_fixed_extent
    return (FIXED_NORM_GROUP_ENTRIES,) if undeclared_fixed_extent(op, d.graph) else ()


def _post(self, op, d, readers):
    from ..primitives.base import floor_read
    from ..primitives.norm import _centred_share_failure
    from ..solve import refute_premise
    if reason := _centred_share_failure(op, d):
        return refute_premise(op, d, BOUNDED_CENTRED_SHARE, reason)
    return floor_read(op, d, readers) if self.floored(op) else ()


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
    return Transfer(value, change, pull, (BOUNDED_RADIAL_SHARE,), broadcast(through_floor(L2_SHIFT)), _stated,
                    upstream=_upstream, post=_post)
