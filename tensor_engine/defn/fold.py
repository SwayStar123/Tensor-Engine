"""Fold over blocks. Sum changes of the writes, not copies of the incoming stream."""
from dataclasses import dataclass

from .. import core
from ..assumptions import NORMALIZED_STREAM_TRANSPORT, UNCORRELATED_WRITES
from ..capture import CaptureScales, factor_scale
from ..errors import DerivationError
from ..exponents import Mono, mono_max
from ..index_maps import ask
from ..rulelang import (K, NOTHING, UPDATE, And, Attr, Cat, Change, Do, Expr, Flag, If, Input, Let, MaxOf, Need, Ref,
                        Require, Str, StrIn, Sub, Sum, SumGains, Term, Var, claim, present_, str_eq)
from . import term
from .memo import dependent, fact, term_for
from .reads import valued


@fact
def role(defn):
    if defn is None or not isinstance(defn.out, term.Fold):
        return None, None
    state, = (x.index for x in term.walk(defn.out.stream) if isinstance(x, term.Input))
    return ("start" if defn.out.step is defn.out.stream else "update"), state


@dataclass(frozen=True)
class Write:
    """The structural scope of a bound step; a transport still needs its declared mixing bound."""
    depth: Mono
    state: int
    mode: str
    subjects: tuple[int, ...]
    coefficients: tuple[int, ...]
    deferred: tuple[int, ...]
    scaled: tuple[int, ...]

    def scale(self, op, scales):
        value = mono_max(scales[op.inputs[i].name] for i in self.subjects)
        if self.mode == "add":
            value += factor_scale(scales, op)
        for i in self.coefficients:
            value += scales[op.inputs[i].name]
        if self.scaled:
            params = getattr(scales, "params", None)
            if params is None or op.param.name not in params:
                raise ValueError(f"{op.output.name}: capture-law propagation needs the derived scale of {op.param.name}")
            value += params[op.param.name]
        return value


def _scope(op, query):
    """No fallback may guess the subjects of a sum or an Euler projection."""
    if not core.available():
        raise DerivationError(f"{op.output.name}: {core.UNAVAILABLE.name}; cannot establish stream write or history scope")
    reply = ask(query)
    if reply == "_":
        raise DerivationError(f"{op.output.name}: no verified stream write or history scope for this term")
    return reply


def _bound_port(op, depth):
    """External evidence: the producer at the declared slot still supplies this exact bound."""
    from ..primitives import of
    port = op.attrs.get("mixing_port")
    if port is None or not 0 <= port < len(op.inputs):
        return None
    matrix = op.inputs[port]
    axis = op.attrs.get("copy_axis")
    producer = matrix.producer
    if axis is None or matrix.dims != (axis, axis) or producer is None:
        return None
    bound = of(producer).mixing_bound(producer, axis.name, depth)
    # Graph.along maps the numeric contract, not the axis names in the premise text.
    if bound is not None and (bound.defect, bound.doubly_stochastic) == (
            op.attrs.get("defect"), op.attrs.get("doubly_stochastic")):
        return port
    return None


@dependent
def update(primitive, op):
    if op.stream_role != "update":
        return None
    defn = term_for(primitive, op)
    wire, labels = valued(op, defn, "fold")
    # Only an axis explicitly bound to a transport contract can compose over depth.
    copies = [str(i) for i, lab in enumerate(labels) if lab.attr and lab.dim is not None
              and lab.attr == ("copy_axis", 0) and lab.dim == op.attrs.get("copy_axis") and "mixing_bound" in op.attrs]
    bounded = _bound_port(op, defn.out.count)
    request = " ".join([wire, str(len(copies)), *copies, "_" if bounded is None else str(bounded)])
    state, mode, *ports = _scope(op, request).split()
    return Write(defn.out.count, int(state), mode, *(tuple(map(int, p.split(","))) if p != "_" else () for p in ports))


def copy_term(x, b, zero):
    """Split an affine branch into copies of the carried coordinate and the remainder."""
    from .. import affine_lineage, coordinates
    terms = affine_lineage.terms(b, zero, stop=x)
    coords = coordinates.source(x.name, x.dims)
    copies = [t for t in terms if t.source is x and t.coordinates == coords]
    if not copies:
        return None
    return {copy.power: terms.pop(copy) for copy in copies}, terms


def premise_scale_inputs(op, write, zero):
    if not write or not write.scaled:
        return ()
    branch, = write.scaled
    state = op.inputs[write.state]
    if not copy_term(state, op.inputs[branch], zero):
        return ()
    start = state.producer
    initial = start.inputs[start.stream_input] if start is not None and start.stream_role == "start" else state
    return initial, state


def _identities(op, ids):
    return " ".join([str(len(op.inputs)), *(str(ids[x]) for x in op.inputs)])


@dependent
def state_projection(op, defn, i, premise):
    """The core identifies both the history input and any repeated occurrence of its first key."""
    from ..graph import Graph
    from ..primitives import of
    source = op.inputs[i]
    if source.producer is None or source.producer.stream_role is None:
        return None
    start = Graph.stream_of(source).producer
    if not of(start).keeps_writes:
        return None
    wire, _ = valued(op, defn, "fold.history")
    origin, _ = valued(start, term_for(of(start), start), "fold.history")
    ids = {x: j for j, x in enumerate((*start.inputs, *op.inputs))}
    request = " ".join([wire, origin.partition(" ")[2], str(i), _identities(op, ids), _identities(start, ids)])
    return tuple(map(int, _scope(op, request).split(","))), premise


SUMMED_BOUND = "a coherent bound given the per-block changes, claims.RESIDUAL_DEPTH_SUMS (2)"


def _accumulation(primitive, op, d, write, init):
    from .. import rules
    from ..primitives.base import BUFFERS_DIFFER, IDENTICAL_PART, buffers_differ, identical_share
    tied = rules.stream_depth_tied(op, d.assumptions)
    if write.deferred:
        reading = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`), "
                   "claims.HYPER_DEPTH_SUM_COHERENT" if tied
                   else "a CLT sum: writes orthogonal across blocks, claims.HYPER_DEPTH_BOUND")
    else:
        reading = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`: identical writes, "
                   "or depth-tied blocks' near-identical ones, stated)" if tied
                   else "a CLT sum: independent mean-zero writes, claims.RESIDUAL_FORWARD")
    if (identical := identical_share(op, d)) is not None:
        init, reading = mono_max([init, identical]), IDENTICAL_PART
    if (differ := buffers_differ(op, d)) is not None:
        attained = primitive.depth_share(op, differ)
        return attained.init, f"{attained.init_reading}; {BUFFERS_DIFFER}"
    return init, reading


def depth_share(primitive, op, d, write):
    """Read the very same forward requirement and shared changes with one block and with the full count."""
    from ..primitives.base import DepthShare
    stream = op.inputs[write.state]
    replacement = write.mode == "replace"
    operands = (*write.coefficients, *(i for i in write.subjects if i != write.state))
    delta = d.own if replacement else d.delta
    dxs = [delta[x.name] if i in operands else None for i, x in enumerate(op.inputs)]
    writes = tuple(op.inputs[i] for i in operands if not replacement or dxs[i] is not None)
    required, changes = primitive.depth_rules(op, d, dxs)
    one_required, one_changes = primitive.depth_rules(op, d, dxs, one_block=True)
    init = None
    if replacement:
        value, = write.subjects
        each = d.forward[op.inputs[value].name]
        reading = "not derived: the map's write x -> T(x) - x is a difference of equal scales"
    elif write.scaled:
        scales = CaptureScales(d.forward)
        scales.factors = d.factors
        scales.params = {op.param.name: d.params[op.param.name].sigma}
        each = write.scale(op, scales)
        reading = ("not derived: claims.NORMALIZED_RESIDUAL_FORWARD gives the renormalised stream's unit RMS, "
                   "not the part of it the blocks' writes hold (each block's renormalisation rescales the "
                   "earlier writes by a factor no rule bounds)")
    else:
        # The depth bound is the last requirement of summed_forward, relative to the carried stream.
        each = one_required[-1] + d.forward[stream.name]
        init, reading = _accumulation(primitive, op, d, write, required[-1] + d.forward[stream.name])
    return DepthShare(stream, writes, each, mono_max(one_changes) if one_changes else None, init,
                      mono_max(changes) if changes else None, reading, SUMMED_BOUND)


def residual_ports(t):
    """Candidate cuts for Graph.define before binding: both operands can still be compound programs."""
    from .structure import projection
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
    from .rules import Transfer, broadcast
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
    from .rules import Transfer
    keeps = "the map {name} of a stream keeps its scale (the stream at a typical layer is at its start's)"
    value = Do(Require(y.value, keeps, bound=x.value), Do(Require(x.value, keeps, bound=y.value), y.value))
    own = StrIn(Str("channel"), ("shared", "local"))
    change = Cat(x.change, If(own, Sum(SumGains(DEPTH, Str("depth_how")), y.change), y.change))
    return Transfer(value, change, lambda g: (*x.pull(NOTHING), *y.pull(g)))
