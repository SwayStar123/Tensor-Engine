"""Fold over blocks. Sum changes of the writes, not copies of the incoming stream."""
from ..assumptions import NORMALIZED_STREAM_TRANSPORT
from ..rulelang import (K, NOTHING, UPDATE, And, Attr, Cat, Change, Do, Expr, Flag, If, Input, Let, MaxOf, Need, Ref,
                        Require, Str, StrIn, Sub, Sum, SumGains, Term, Var, claim, present_, str_eq)
from . import term
from .structure import projection
from .rules import Reading, broadcast


def matches(normalized, t):
    """x + c b, or the RMS projection of x + c w (b - x)."""
    if not isinstance(t, term.Fold) or not isinstance(t.stream, term.Input) or t.stream.index != 0:
        return False
    step = t.step
    square = projection(step)
    if normalized is None:
        normalized = square is not None
    if normalized:
        if (square is None or square.how != "mean" or square.groups != 1 or step.fn != "mul"
                or step.args[0] is not square.arg.args[0]):
            return False
        step = square.arg.args[0]
    match step:
        case term.Co(fn="add", args=(x, term.Co(fn="mul", args=(left, right)))) if x is t.stream:
            match left, right:
                case term.Input(index=1), term.Fac():
                    return not normalized
                case term.Co(fn="mul", args=(term.Fac(), term.Param())), term.Co(fn="sub", args=(
                        term.Input(index=1), start)):
                    return normalized and start is x
    return False


STREAM, BRANCH, DEPTH, NORMALIZED = Input(0), Input(1), Attr("depth"), Flag("normalized")
# the multiplier of the branch: the fixed / free factor, times the learned step of a normalised (nGPT) residual
BRANCH_FACTOR = If(NORMALIZED, Sum(K, Need(Var("sigma"), "the step's sigma")), K)
SUMMED = dict(stream=STREAM, factor=K, depth=DEPTH, branch=BRANCH)      # the stream plus the branches over depth
# a stream change compounded through the L blocks' near-identity grown maps (the grown-map channel, read coherently,
# with both changes): the incoming change times the response's depth exponent (claims.FORCED_RESPONSE_NEAR_IDENTITY;
# this tested L^-1 check is necessary for its hypothesis, not sufficient: `GROWN_MAP_NEAR_IDENTITY`), plus the
# coherent depth sum of the per-block actions as forcing (claims.RESIDUAL_DEPTH_SUMS)
GROWN_RESPONSE_READ = And(str_eq(Str("channel"), "prop_grown"), And(str_eq(Str("depth_how"), "aligned"),
                                                                     And(present_(Change(0)), present_(Change(1)))))


def grown_response(per_block: Expr, depth: Expr) -> Expr:
    """`GROWN_RESPONSE` for a stream update writing ``per_block`` per block over ``depth`` blocks."""
    return Let("per_block", per_block, Do(
        Require(Sum(Ref("per_block"), depth),
                "per-block grown-map action through {name} must be at most L^-1 relative to its incoming stream change",
                bound=Change(0)),
        Cat(Sum(Change(0), claim("FORCED_RESPONSE_NEAR_IDENTITY", depth=depth,
                                 per_block=Sub(Ref("per_block"), Change(0)))),
            Sum(Ref("per_block"), SumGains(depth, "aligned")))))


def summed_forward(summed: dict) -> Expr:
    """At init the L writes are independent, so they add like a random sum (CLT: claims.RESIDUAL_FORWARD); the stream at a
    typical layer must not be dominated by them (claims.RESIDUAL_DEPTH_BOUND: factor + depth/2 + branch - stream <= 0).
    The writes of blocks sharing their weights (near-identical inputs), or built from nothing that differs across
    blocks, are the same vector (`roles.depth_tied_residuals`): a coherent sum (L), not the random one; a write's part
    identical in every block beside a mean-zero rest is read so at that part's scale too (`solve._write_means`)."""
    stream, factor, depth, branch = (summed[k] for k in ("stream", "factor", "depth", "branch"))
    return Let("kept", Term(claim("RESIDUAL_FORWARD", **summed), 0, 2),
               Do(Require(If(Flag("depth_tied"), Sub(Sum(factor, SumGains(depth, "aligned"), branch), stream),
                             claim("RESIDUAL_DEPTH_BOUND", **summed)),
                          "branches of {name} summed over depth stay within the stream's scale at init"),
                  Ref("kept")))


GROWN_RESPONSE = grown_response(Sum(BRANCH_FACTOR, Change(1)), DEPTH)


def _stated(self, op, assumptions=None):
    return (NORMALIZED_STREAM_TRANSPORT,) if op.attrs.get("normalized") else ()


def writes(x, b):
    """The projected step uses the same relative change at unit scale, under the transport premise."""
    value = If(NORMALIZED, claim("NORMALIZED_RESIDUAL_FORWARD"), summed_forward(SUMMED))
    moved = If(GROWN_RESPONSE_READ, GROWN_RESPONSE, Sum(BRANCH_FACTOR, Ref("over_depth"), b.change))
    endpoints = Cat(x.value, b.value)
    change = Let("over_depth", SumGains(DEPTH, Str("depth_how")),
                 Cat(x.change, moved, Sum(K, UPDATE, Ref("over_depth"), endpoints)))

    def pull(g):
        yield from x.pull(claim("ADD_BACKWARD", g=g))
        yield from b.pull(If(NORMALIZED, claim("NORMALIZED_RESIDUAL_BACKWARD", g=g, factor=BRANCH_FACTOR),
                             claim("RESIDUAL_BACKWARD", g=g, factor=BRANCH_FACTOR)))
    return Reading(value, change, pull, parameter=Sum(K, broadcast(MaxOf(endpoints))), stated=_stated)


def through(x, y):
    """When the step reads a map of the stream, only the map receives a gradient."""
    keeps = "the map {name} of a stream keeps its scale (the stream at a typical layer is at its start's)"
    value = Do(Require(y.value, keeps, bound=x.value), Do(Require(x.value, keeps, bound=y.value), y.value))
    own = StrIn(Str("channel"), ("shared", "local"))
    change = Cat(x.change, If(own, Sum(SumGains(DEPTH, Str("depth_how")), y.change), y.change))
    return Reading(value, change, lambda g: (*x.pull(NOTHING), *y.pull(g)))
