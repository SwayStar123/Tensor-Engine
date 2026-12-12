"""Fold over blocks. Sum changes of the writes, not copies of the incoming stream."""
from ..assumptions import NORMALIZED_STREAM_TRANSPORT
from ..rulelang import (K, NOTHING, ONE_, UPDATE, And, Attr, Cat, Change, Do, Expr, Flag, If, Input, Let, MaxOf, Need, Ref,
                        Require, Str, StrIn, Sub, Sum, SumGains, Term, Var, claim, present_, str_eq)
from . import term
from .structure import projection
from .rules import Transfer, broadcast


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


def applies(op, t, branch, weight):
    if branch.labels != t.stream.labels or t.labels != t.stream.labels:
        return False
    if weight is None:
        return op.param is None and not op.attrs.get("normalized")
    from ..torch_ops import NORMALIZED_EPS
    from . import normalise
    parts = normalise.parts(t.step)
    if not parts or not op.attrs.get("normalized") or op.param is None:
        return False
    _, kind, square, gain, constant, floor, clamp = parts
    features = tuple(l for l in t.labels if l.sort == term.FEATURE)
    return (kind == "rms" and not clamp and gain is None and constant is None and floor.value == NORMALIZED_EPS
            and features == square.over == weight.labels and tuple(l.dim for l in features) == op.param.out_dims
            and weight.slots == tuple(("out_dims", k) for k in range(len(features))))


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
    return Transfer(value, change, pull, parameter=Sum(K, broadcast(MaxOf(endpoints))), stated=_stated, post=_post, block=_stated)


def through(x, y):
    """When the step reads a map of the stream, only the map receives a gradient."""
    keeps = "the map {name} of a stream keeps its scale (the stream at a typical layer is at its start's)"
    value = Do(Require(y.value, keeps, bound=x.value), Do(Require(x.value, keeps, bound=y.value), y.value))
    own = StrIn(Str("channel"), ("shared", "local"))
    change = Cat(x.change, If(own, Sum(SumGains(DEPTH, Str("depth_how")), y.change), y.change))
    return Transfer(value, change, lambda g: (*x.pull(NOTHING), *y.pull(g)), upstream=_transport, reach=_reach)


def _post(self, op, d, readers):
    from ..primitives.base import floor_read
    from ..primitives.residual import UNCORRELATED_WRITES, _write_correlation_failure
    from ..solve import refute_premise
    if reason := _write_correlation_failure(op, d):
        return refute_premise(op, d, UNCORRELATED_WRITES, reason)
    return floor_read(op, d, readers) if op.attrs.get("normalized") else ()


def _reach(op, graph):
    """A later write reaches the map via the next block."""
    from ..roles import blocks
    return (blocks(graph)[graph.stream_of(op.output).name].output,)


def _transport(self, op, d, optimizer):
    from ..primitives.stream_map import TRANSPORT
    return () if op.inputs[1] is op.inputs[0] else (TRANSPORT,)


def _independent(self, op, assumptions=None):
    from .. import rules
    from ..primitives.depth_push import UNCORRELATED
    tied = assumptions is not None and rules.stream_depth_tied(op, assumptions)
    return self.default_stated(op) + (() if tied else (UNCORRELATED,))


def append(x, b):
    """In the sum of stack entries, appending one entry is an additive write at unit scale."""
    value = summed_forward(dict(stream=x.value, factor=ONE_, depth=DEPTH, branch=b.value))
    moved = If(GROWN_RESPONSE_READ, grown_response(b.change, DEPTH), Sum(Ref("over_depth"), b.change))
    change = Let("over_depth", SumGains(DEPTH, Str("depth_how")), Cat(x.change, moved))
    return Transfer(value, change, lambda g: (*x.pull(g), *b.pull(g)), stated=_independent)


def singleton(t):
    from ..exponents import ONE
    match t:
        case term.Move(args=(x,), ix=term.Bc(axis=e, extent=1)) if (
                e.sort == term.ENTRIES and e.count == ONE and x.labels[:2] == (term.B, term.P)
                and t.labels == (*x.labels[:2], e, *x.labels[2:])):
            return x
    return None


def appended(t):
    """A repeated stack and one new entry, along the same entry slot as the output."""
    match t:
        case term.Move(args=(stack, last), ix=term.Cat(axes=(old, new), out=out)) if (
                singleton(last) is not None and old.sort == out.sort == term.ENTRIES and old.count == out.count
                and new == last.labels[2] and stack.labels == (*last.labels[:2], old, *last.labels[3:])
                and t.labels == (*last.labels[:2], out, *last.labels[3:])):
            return stack, last.args[0]
    return None


class _Scales(dict):
    """Scales of the summands, fused factor and parameter in the projected write."""


def share(primitive, op, out, d):
    """Read the trained and init shares from the same fold rule at full and unit depth."""
    from .. import rules
    from ..exponents import mono_max
    from ..primitives.base import (BUFFERS_DIFFER, IDENTICAL_PART, DepthShare, buffers_differ, identical_share)

    stream = op.inputs[0]
    dxs = [None] * len(op.inputs)
    projected = projection(out.step)
    # Only the additive forcing is summed; changes of the transport matrix do not write entries.
    if projected or not (isinstance(out.step, term.Co) and out.step.fn == "add" or appended(out.step)):
        writes = ()
    else:
        forcing = out.step.args[1]
        writes = tuple(t.index for t in term.walk(forcing) if isinstance(t, term.Input))
    if writes:
        terms = tuple(op.inputs[i] for i in writes)
        for i in writes:
            dxs[i] = d.delta[op.inputs[i].name]
    elif projected:
        terms = (op.inputs[1],)
        dxs[1] = d.delta[terms[0].name]
    else:
        dxs[1] = d.own[op.inputs[1].name]
        terms = () if dxs[1] is None else (op.inputs[1],)
    required, changes = primitive.depth_rules(op, d, dxs)
    single, one_changes = primitive.depth_rules(op, d, dxs, one_block=True)
    init = None
    if writes:
        each, init = (xs[-1] + d.forward[stream.name] for xs in (single, required))
        tied = rules.stream_depth_tied(op, d.assumptions)
        if len(writes) == 1:
            reading = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`: identical writes, "
                       "or depth-tied blocks' near-identical ones, stated)" if tied
                       else "a CLT sum: independent mean-zero writes, claims.RESIDUAL_FORWARD")
        else:
            reading = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`), "
                       "claims.HYPER_DEPTH_SUM_COHERENT" if tied
                       else "a CLT sum: writes orthogonal across blocks, claims.HYPER_DEPTH_BOUND")
        if (identical := identical_share(op, d)) is not None:
            init, reading = mono_max([init, identical]), IDENTICAL_PART
        if (differ := buffers_differ(op, d)) is not None:
            attained = primitive.depth_share(op, differ)
            init, reading = attained.init, f"{attained.init_reading}; {BUFFERS_DIFFER}"
    elif projected:
        scales = _Scales(d.forward)
        scales.factors = d.factors
        scales.params = {name: result.sigma for name, result in d.params.items()}
        each = primitive.capture_write_scale(op, scales)
        reading = ("not derived: claims.NORMALIZED_RESIDUAL_FORWARD gives the renormalised stream's unit RMS, "
                   "not the part of it the blocks' writes hold (each block's renormalisation rescales the "
                   "earlier writes by a factor no rule bounds)")
    else:
        each = d.forward[op.inputs[1].name]
        reading = "not derived: the map's write x -> T(x) - x is a difference of equal scales"
    return DepthShare(stream, terms, each, mono_max(one_changes) if one_changes else None, init,
                      mono_max(changes) if changes else None, reading,
                      "a coherent bound given the per-block changes, claims.RESIDUAL_DEPTH_SUMS (2)")
