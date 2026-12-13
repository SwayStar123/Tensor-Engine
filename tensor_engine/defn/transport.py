"""Repeated column-substochastic transport and a rank-one write."""
from ..assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS
from ..exponents import ONE
from . import term
from .rules import Transfer
from ..rulelang import (DX, G, K, NOTHING, ONE_, TRAINING, Absent, Acting, And, Attr, Cat, Change, DeviatingAlong,
                        Deviation, Do, Fail, Flag, If, Input, Le, Let, MaxOf, Not, Ref, Require, Str, Sub, Sum, SumGains,
                        Under, Var, activation_gain, claim, common_part, present, present_, str_eq)

STREAM, WRITE, BRANCH = Input(0), Input(2), Input(3)
DEPTH, DEFECT, STREAMS = Attr("depth"), Attr("defect"), Var("copy_axis_size")
FEATURES = Sub(Var("input_size"), STREAMS)         # the stream's coordinates per copy
AXIS = "copy_axis"                                  # the attribute that records the stream axis
TRAINED = Cat(STREAM, DX)                           # the stream after the step
# the stream's deviation from its copies after the step: that of `copies` for a stream on a copy flow, else the stream
SEEN_DEVIATION = Deviation(0, AXIS, TRAINED)
# one block's write: the change of the product of the write vector and the branch (claims.MUL_DELTA)
WRITE_CHANGE = present("MUL_DELTA", a=WRITE, da=Change(2), b=BRANCH, db=Change(3))
# the mixing's change acting on the sources: sum_j dM_jk X_j = sum_j dM_jk (X_j - m) + (sum_j dM_jk) m, the sums' part
# eps-scaled (claims.FIXED_SUM_ANNIHILATION, claims.HYPER_STREAM_DEVIATION) and absent for exact column sums
SOURCES = activation_gain(STREAMS)


def mixed(deviations, means):
    """Without a mixing change nothing is read (the context's deviation included); ``sources`` is `SOURCES`, bound."""
    return If(Absent(Change(1)), NOTHING,
              Sum(Cat(present("FIXED_SUM_ANNIHILATION", change=Change(1), deviation=deviations),
                      present("HYPER_STREAM_DEVIATION", eps=DEFECT, change=Change(1), mean=means)), Ref("sources")))


# the stream's change transported by the mixing (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT)
THROUGH = present("COLUMN_SUBSTOCHASTIC_TRANSPORT", x=DX)
# geometric memory (claims.HYPER_STREAM_DEVIATION): the contracted deviation, one block's write, and the mixing's
# deviation on the stream's deviation and, through its column sums, on the mean (the forcing)
DEVIATION_DELTA = Let("sources", SOURCES, Cat(THROUGH, Sum(K, WRITE_CHANGE), mixed(DX, STREAM)))
# the writes summed over depth, and a mixing change acting on the stream's deviation after the step (that of `copies`
# for a stream on a copy flow, else the stream) and on its mean through the column sums; the transport is by the
# mixing's init part, a fixed matrix rather than an independent mean-zero draw, so it keeps the incoming channel
# (the mixing's own change is the grown map). A stream change compounds through the L blocks' maps A_l = M_l + G_l: the
# transport M_l is nonexpansive in l1 over the streams (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT; in the operator norm up
# to the stream count), so with the grown action ||G_l|| at most L^-1 relative to the incoming change (required, as a
# residual's GROWN_RESPONSE) the response stays within e^K of this reading, up to the stream count (discrete Gronwall,
# not formalised)
GROWN_READ = And(str_eq(Str("channel"), "prop_grown"), And(str_eq(Str("depth_how"), "aligned"), present_(Change(0))))
DEPTH_DELTA = Let("sources", SOURCES, Let("over_depth", SumGains(DEPTH, Str("depth_how")), Let(
    "writes", Sum(Ref("over_depth"), K, WRITE_CHANGE),
    Let("mixing", Sum(Ref("over_depth"), mixed(SEEN_DEVIATION, TRAINED)), Do(
        If(GROWN_READ, Require(Cat(Ref("writes"), Ref("mixing")), "per-block grown-map action through {name} must be "
                               "at most L^-1 relative to its incoming stream change", bound=Change(0)), NOTHING),
        Cat(Ref("writes"), Acting(Cat(THROUGH, Ref("mixing")), init=(0,), grown=(1,), decorrelates=False)))))))
# the mixing's and write's gradients: sums over the stream's feature coordinates (claims.COEFFICIENT_GRADIENT)
GRADIENT_MEAN = common_part(FEATURES, Str("gradient_coherence"))


# the gap of the writes summed over depth: coherent for writes read as one vector (`Assumptions.depth_tied`)
DEPTH_BOUND = If(Flag("depth_tied"),
                 claim("HYPER_DEPTH_SUM_COHERENT", factor=K, depth=DEPTH, write=WRITE, branch=BRANCH, stream=STREAM),
                 claim("HYPER_DEPTH_BOUND", factor=K, depth=DEPTH, write=WRITE, branch=BRANCH, stream=STREAM))


def coefficient_gradient(operand, factor):
    return Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), MaxOf(claim(
        "COEFFICIENT_GRADIENT", grad=G, count=FEATURES, mean=Sum(operand, GRADIENT_MEAN), noise=operand,
        factor=factor)), FEATURES)


def parts(t):
    """Match the contracted source, output channel and broadcast write on their physical axes."""
    match t.step:
        case term.Co(fn="add", args=(term.Ein(args=(stream, matrix)) as carried, term.Co(fn="mul", args=(
                term.Fac(), term.Co(fn="mul", args=(gate, branch)))))) if stream is t.stream:
            if len(matrix.labels) < 2:
                return None
            *prefix, source, target = matrix.labels
            head = tuple(prefix)
            tail = stream.labels[len(head) + 1:]
            if (source.sort == target.sort == term.FEATURE and source.dim == target.dim and source.dim is not None
                    and source.dim.size == ONE and source != target and gate.labels == (*head, target)
                    and stream.labels == (*head, source, *tail) and branch.labels == head + tail
                    and carried.labels == t.labels == (*head, target, *tail) and t.step.labels == t.labels):
                return source, matrix, gate, branch
    return None


def mixing_bound(mixing, axis, depth):
    from ..primitives import of
    op = mixing.producer
    return None if op is None else of(op).mixing_bound(op, axis.name, depth)


def _certificate(op):
    """The producer's evidence at this horizon. A ray changes both the defect and its statement."""
    from ..claims.core import attributing, shifted, unlogged
    # Rechecking a producer is not a term of the consumer's exponent or its perturbation.
    with unlogged(), attributing(None), shifted(None):
        return mixing_bound(op.inputs[1], op.attrs["copy_axis"], op.attrs["depth"])


def bounded(op, source, count):
    if source.dim != op.attrs["copy_axis"] or count != op.attrs["depth"]:
        return False
    bound = _certificate(op)
    return (bound is not None and bound.defect == op.attrs["defect"]
            and bound.doubly_stochastic == op.attrs["doubly_stochastic"])


def _stated(self, op, assumptions=None):
    from ..primitives.hyper_residual import STREAM_CONSENSUS
    return self.assumes + (STREAM_CONSENSUS,) + _certificate(op).stated


def writes(stream, matrix, gate, branch):
    from ..primitives.hyper_residual import FIXED_MIXING, STREAM_GRADIENT_INDEPENDENCE
    budget = Require(DEPTH_BOUND, "writes of {name} summed over depth stay within the stream's scale at init")
    leak = If(And(present_(DEFECT), Not(Le(Sum(DEFECT, DEPTH), ONE_))),
              Fail("{kind} {name}: the mixing {inputs[1]}'s column sums fall short of one at scale {defect}, "
                   "which leaks the stream over {depth} blocks: its depth transfer is undetermined",
                   defect=DEFECT, depth=DEPTH), NOTHING)
    value = Do(leak, Do(budget, stream.value))
    change = If(And(str_eq(Str("channel"), "deviation"), DeviatingAlong(AXIS)), DEVIATION_DELTA, DEPTH_DELTA)

    def pull(g):
        yield from stream.pull(MaxOf(claim("COLUMN_SUBSTOCHASTIC_TRANSPORT", x=g)))
        yield from matrix.pull(coefficient_gradient(stream.value, ONE_))
        yield from gate.pull(coefficient_gradient(branch.value, K))
        average = If(TRAINING, claim("WEIGHTED_SUM_COHERENT", size=STREAMS, weight=gate.value, x=g, factor=K),
                     claim("WEIGHTED_SUM_ORTHOGONAL", size=STREAMS, weight=gate.value, x=g, factor=K))
        yield from branch.pull(Under((STREAM_GRADIENT_INDEPENDENCE,), MaxOf(average), STREAMS))
    return Transfer(value, change, pull, (FIXED_MIXING, PRODUCT_CHANGE_MOMENTS), stated=_stated)
