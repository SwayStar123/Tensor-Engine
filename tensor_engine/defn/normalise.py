"""A ratio to the root of the numerator's own quadratic statistic.

The numerator reappears in the derivative: the input VJP subtracts the radial component and, for
centring, the constant. Treating the two factors as independent would lose the projection.
"""
from ..assumptions import BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE, LAYER_NORM_UNCORRELATED
from ..primitives.base import Primitive
from ..rulelang import (NOTHING, ONE_, UPDATE, Absent, Cat, Do, Flag, If, Input, Let, Need, Ref, Regime, Saturate,
                        Str, Sub, Sum, Term, Var, claim, str_eq)
from . import term
from .rules import Reading, broadcast


def own_square(t):
    """The square reduction in x / root(reduce(x²)), only when it reads the same numerator."""
    match t:
        case term.Co(fn="mul", args=(x, term.Co(fn="rsqrt", args=(
                term.Co(fn="add", args=(square, term.Const(labels=()))),)))):
            pass
        case term.Co(fn="div", args=(x, term.Co(fn="clamp", args=(term.Co(fn="sqrt", args=(square,)),)))):
            pass
        case _:
            return None
    match square:
        case term.Red(arg=term.Co(fn="sq", args=(source,))) if source is x:
            return square
    return None


def matches(variant, t):
    """Centring and the square must have the same group partition."""
    match t:
        case term.Co(fn="mul", args=(y, term.Const(labels=()))):
            t = y
    match t:
        case term.Co(fn="mul", args=(y, term.Param() as gain)) if set(gain.labels) <= set(y.labels):
            t = y
    square = own_square(t)
    if not square or square.how not in ("sum", "mean"):
        return False
    if variant is not None and (square.how == "sum") != (variant in L2.values):
        return False
    match square.arg.args[0]:
        case term.Input(index=0):
            return variant not in CENTRED.values
        case term.Co(fn="sub", args=(term.Input(index=0) as a, term.Red(how="mean") as mean)) if (
                mean.arg is a and mean.over == square.over and mean.groups == square.groups):
            return square.how == "mean" and (variant is None or variant in CENTRED.values)
    return False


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
    """``nominal`` (the eps-free reading of a quantity with one factor 1 / D) through the divisor D^2 = m + eps or
    max(m, eps) on the branch the base moment selects: on the floor-bound branch (`floor_bound`: E m at most eps at
    the base build) D is sqrt(eps), so it is ``nominal`` times m^1/2 (y = G z / D, ms(y) = W m / D^2; the backward
    (u_perp + rho u_par) / D); else ``nominal``. The forward reading is an upper bound under every row law; that it
    is attained is `assumptions.floor_attained`. Past the branch's crossover (`solve._eps_crossovers`) the
    coefficients resting on it are undetermined (`parameterization.PastCrossover`); the limit, D^2 ~ max(m, eps), is
    not read."""
    return If(FLOOR_BOUND, Sum(nominal, ROOT), nominal)


def _stated(self, op, assumptions=None):
    centred = op.attrs["norm_kind"] in CENTRED.values     # its backward also annihilates the constant exactly
    return (tuple(a for a in Primitive.own_stated(self, op, assumptions) if not centred or a is not BOUNDED_RADIAL_SHARE)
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
    return Reading(value, change, pull, (BOUNDED_RADIAL_SHARE,), broadcast(through_floor(L2_SHIFT)), _stated)
