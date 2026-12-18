"""Fold over blocks. Sum changes of the writes, not copies of the incoming stream."""
from typing import Annotated

from .. import affine_lineage, coordinates, measurable, provenance
from ..assumptions import Stated
from ..checks import Record
from ..exponents import ray_label

from ..assumptions import NORMALIZED_STREAM_TRANSPORT, UNCORRELATED_WRITES
from ..rulelang import (K, NOTHING, UPDATE, And, Attr, Cat, Change, Do, Expr, Flag, If, Input, Let, MaxOf, Need, Ref,
                        Require, Str, StrIn, Sub, Sum, SumGains, Term, Var, claim, present_, str_eq)
from . import term
from .memo import fact
from .rules import Transfer, broadcast
from .structure import projection


TRANSPORT = Stated(
    "stream map transport",
    "along a mapped stream x_k+1 = N_k(x_k + c f_k(x_k)) the products over the blocks of J_N (I + c J_f) are "
    "bounded uniformly in the depth, at init and after the updates: what a stream map's change rule reads (a stream "
    "change passes once; the maps' own writes add to an upper bound). Stated. Proved only without writes, per stream "
    "vector with a tangent direction (at least 2 entries for an RMS norm, 3 for a LayerNorm) and P x_0 != 0: "
    "||J_N(y)|| = |N(y)| / |P y| (P the centring, none for an RMS norm), so the product telescopes to the last radius "
    "over the first, the first LayerNorm's centring charged where RMS norms precede it; a batch's norm is the largest "
    "vector's. Pointwise ||J_N|| <= 1 + O(c) is false off the invariant sphere (g = 1, eps = 1/16, mean square 1/4: "
    "4 / sqrt 5). Assumed: the writes cost prod_k (1 + c ||J_f_k||) / (1 - c |P f_k| / |P x_k|), the relative "
    "writes (a bias before N among them) uniformly below one and the centring losses where a LayerNorm follows an "
    "RMS norm bounded, so O(1) at c = L^-1 (at L^-alpha, alpha < 1, the bound allows exp(O(L^(1 - alpha)))); a bias "
    "after N costs 1 + |beta| / |x|; the trained gains' spread around their decayed baseline (1 + w (1 - lr wd)^t for "
    "a gain map 1 + w, g (1 - lr wd)^t for a gain g) and the relative biases sum to O(1) over the blocks; the gains "
    "stay above their eps floor; and attainment (a later normaliser erases a write's radial part)")

@fact
def write(t):
    """Return a write's branch and optional interpolation weight, sharing the *same* carried state."""
    step = t.step
    square = projection(step)
    if square is not None:
        if (square.how != "mean" or square.groups != 1 or step.fn != "mul"
                or step.args[0] is not square.arg.args[0]):
            return None
        step = square.arg.args[0]
    match step:
        case term.Co(fn="add", args=(x, term.Co(fn="mul", args=(left, right)))) if x is t.stream:
            match left, right:
                case _, term.Fac() if square is None:
                    return left, None
                case term.Co(fn="mul", args=(term.Fac(), term.Param() as w)), term.Co(fn="sub", args=(
                        b, start)) if square is not None and start is x:
                    return b, w
    return None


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
    """At init L writes are independent, so they add like a random sum (CLT: claims.RESIDUAL_FORWARD); the stream at a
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
    return (UNCORRELATED_WRITES, NORMALIZED_STREAM_TRANSPORT) if op.attrs.get("normalized") else ()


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
    return Transfer(value, change, pull, parameter=Sum(K, broadcast(MaxOf(endpoints))), stated=_stated)


def through(x, y):
    """When the step reads a map of the stream, only the map receives a gradient."""
    keeps = "the map {name} of a stream keeps its scale (the stream at a typical layer is at its start's)"
    value = Do(Require(y.value, keeps, bound=x.value), Do(Require(x.value, keeps, bound=y.value), y.value))
    own = StrIn(Str("channel"), ("shared", "local"))
    change = Cat(x.change, If(own, Sum(SumGains(DEPTH, Str("depth_how")), y.change), y.change))
    return Transfer(value, change, lambda g: (*x.pull(NOTHING), *y.pull(g)))


def ports(out, value):
    """The state and value ports, before any peer expansion."""
    def source(node):
        while isinstance(node, term.Move) and isinstance(node.ix, (term.Bc, term.Drop)):
            node, = node.args
        return node.index
    return source(out.stream), source(value)


def projected_write(op, out):
    if isinstance(out, term.Fold) and (step := write(out)) and step[1] is not None:
        return tuple(op.inputs[i] for i in ports(out, step[0]))
    return None


def floored_end(branch):
    """Whether following value-preserving ops from the branch reaches a normaliser whose divisor is floored."""
    from ..primitives import of
    op = branch.producer
    if op is None:
        return False
    primitive = of(op)
    floor = primitive.floored(op)
    if floor is not None:
        return floor
    return any(floored_end(op.inputs[i]) for i in primitive.value_preserving_inputs(op))


def copy_term(x, b, zero):
    terms = affine_lineage.terms(b, zero, stop=x)
    coords = coordinates.source(x.name, x.dims)
    copies = [term for term in terms if term.source is x and term.coordinates == coords]
    if not copies:
        return None
    return {copy.power: terms.pop(copy) for copy in copies}, terms


def write_correlation_failure(operands, d) -> Annotated[tuple[str, str | None] | None, Record]:
    """Compare only with an attained copy scale; fresh centred remainders have zero cross term."""
    x, b = operands
    rows = measurable.rows(d)
    with provenance.scoped(rows.init):
        read = copy_term(x, b, lambda t: rows.zeros[t.name])
    if not read:
        return None
    coefficients, rest = read
    lower = d.attained_forward.get(x.name)
    if lower is None or lower != d.forward[x.name] or rows.zeros[x.name]:
        return None
    fresh = all(t.source is not None and rows.fresh(t.source, [x], t.source.dims) for t in rest)
    ray = affine_lineage.polynomial_dominance(coefficients, lower, affine_lineage.upper_bound(rest, d.forward),
                                             centred=fresh)
    if ray is None:
        return None
    polynomial = " + ".join(f"{coef} * {power}" for power, coef in coefficients.items())
    why = ("there is no remainder" if not rest else
           "the centred remainder does not dominate it" if fresh else "the remainder is smaller")
    return f"{b.name} has copy ({polynomial}) * {x.name} at init; {why}", ray_label(ray) if ray else None
