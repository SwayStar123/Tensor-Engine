"""Fold over blocks. Sum changes of the writes, not copies of the incoming stream."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Annotated

from .. import core
from ..assumptions import (FORCING_ALONG_THE_MEAN, MIXER_ROW_BOUND, MIXER_STREAM_SENSITIVITY, NEAR_IDENTITY_SKIP,
                           NORMALIZED_STREAM_TRANSPORT, ORTHOGONAL_BLOCK_DEVIATIONS, UNCORRELATED_WRITES, Stated)
from ..capture import CaptureScales, factor_scale
from ..checks import Record
from ..errors import DerivationError
from ..exponents import ONE, Mono, mono_max, ray_label
from ..graph import Dim, Graph, Tensor
from ..index_maps import ask
from ..rulelang import (K, NOTHING, UPDATE, And, Attr, Cat, Change, Do, Expr, Flag, If, Input, Let, MaxOf, Need, Ref,
                        Require, Str, StrIn, Sub, Sum, SumGains, Term, Var, claim, present_, str_eq)
from . import term
from .alternating import EntryFloor
from .memo import dependent, fact, scope, term_for
from .reads import valued

CLAIMS = ("HYPER_DEVIATION_SUM",)


@fact
def role(defn):
    if defn is None or not isinstance(defn.out, term.Fold):
        return None, None
    state, = (x.index for x in term.walk(defn.out.stream) if isinstance(x, term.Input))
    return ("start" if defn.out.step is defn.out.stream else "update"), state


@dataclass(frozen=True)
class Write:
    """Structural scope of a bound step, with its product contract for a mixed write."""
    depth: Mono
    state: int
    mode: str
    subjects: tuple[int, ...]
    coefficients: tuple[int, ...]
    deferred: tuple[int, ...]
    scaled: tuple[int, ...]
    source: term.Label | None = None
    product: Product | None = None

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


def _scope(op, query, native):
    """No fallback may guess the subjects of a sum or an Euler projection."""
    if not native:
        raise DerivationError(f"{op.output.name}: {core.UNAVAILABLE.name}; cannot establish stream write or history scope")
    reply = ask(query)
    if reply == "_":
        raise DerivationError(f"{op.output.name}: no verified stream write or history scope for this term")
    return reply


@dataclass(frozen=True)
class Summable:
    """Bounded products under the stated summability of this additive perturbation."""
    source: object = field(repr=False)
    premise = NEAR_IDENTITY_SKIP


@dataclass(frozen=True)
class Product:
    """Live reading. Only the source tokens and evidence survive a graph copy, not scales or tensors."""
    evidence: EntryFloor | Summable
    stated: tuple[Stated, ...]
    defect: Mono | None
    doubly_stochastic: bool
    learned: Tensor | None = None


def _not_identity(fixed, x, out, n) -> str | None:
    """Rejection guard for the stated skip. Only leading singleton broadcasts preserve the recorded matrix."""
    import numpy as np
    from ..attributes import _List

    def literal(v):
        return all(map(literal, v)) if type(v) in (tuple, _List) else type(v) in (int, float, bool, Fraction)

    if type(fixed) is not term.Const or not literal(fixed.value):
        return "records no fixed values"
    if n.extent is None:
        return f"cannot be checked against {n.name}, whose extent is not recorded"
    table = np.asarray(fixed.value, dtype=object)
    axes = fixed.labels[-2:]
    if (x.labels == out.labels and fixed.labels == x.labels[len(x.labels) - table.ndim:]
            and len(fixed.labels) == table.ndim and tuple(l.dim for l in axes) == (n, n) and len(set(axes)) == 2
            and all(l.sort == term.FEATURE and not l.packed for l in axes)
            and all(k == 1 for k in table.shape[:-2]) and table.shape[-2:] == (n.extent, n.extent)
            and np.array_equal(table.reshape(n.extent, n.extent), np.eye(n.extent))):
        return None
    return f"is not the identity eye({n.extent})"


@dependent
def product(mixing, axis, depth, state):
    """A producer's entry floor or an aligned fixed table plus an input. A bad recorded table names the fault."""
    from ..primitives import of
    from .structure import added_input, projected_affine
    producer = mixing.producer
    if producer is None or producer.output is not mixing or not producer.inputs:
        return None
    primitive = of(producer)
    bound = primitive.mixing_bound(producer, axis.name, depth)
    if bound is not None and bound.gap is not None:
        stated = (bound.gap.premise,) + bound.gap.assumes + bound.stated
        return Product(bound.gap, stated, bound.defect, bound.doubly_stochastic)
    d = term_for(primitive, producer)
    if d is None or not (pair := added_input(d.out)):
        return None
    fixed, x = pair
    if fixed.table is None and not fixed.labels:
        return None  # a scalar shift is not a recorded matrix
    if why := _not_identity(fixed, x, d.out, axis):
        name = fixed.table.name if fixed.table else None
        return f"adds fixed table {name!r}, which {why}"
    if not 0 <= x.index < len(producer.inputs):
        return None
    learned = producer.inputs[x.index]
    source = producer.bound_source(x.index)
    if source is None or learned.dims != mixing.dims:
        return None
    evidence = Summable(source)
    # Column sums are free: a mixing change acts on the stream's mean in full.
    cost = MIXER_ROW_BOUND if projected_affine(learned) is state else MIXER_STREAM_SENSITIVITY
    stated = (evidence.premise, ORTHOGONAL_BLOCK_DEVIATIONS, FORCING_ALONG_THE_MEAN, cost)
    return Product(evidence, stated, ONE, False, learned)


@dataclass(frozen=True)
class BoundPort:
    """Source tokens check live edges but do not distinguish isomorphic wirings."""
    index: int
    source: object = field(repr=False, compare=False)
    state: object = field(repr=False, compare=False)
    axis: Dim
    evidence: EntryFloor | Summable = field(compare=False)


def _binding(op):
    bound = op.attrs.get("mixing_port")
    if not isinstance(bound, BoundPort) or type(bound.index) is not int or not 0 <= bound.index < len(op.inputs):
        return "_ 0 0"
    sources = [x.source for x in op.inputs]
    ids = {x: j for j, x in enumerate([bound.source, *sources])}
    return f"{bound.index} {ids[bound.source]} {_identities(sources, ids)}"


@dependent
def _on_grid(op, out, lead):
    """Match every executed port against the common leading coordinates and its own ordered feature block."""
    sorts = tuple(l.sort for l in lead)
    for leaf in term.walk(out):
        if isinstance(leaf, term.Input):
            tensor = op.inputs[leaf.index]
            prefix, features = leaf.labels[:len(lead)], leaf.labels[len(lead):]
            if (term.leading(tensor) != lead or tuple(l.sort for l in prefix) != sorts
                    or any(l.sort != term.FEATURE or l.packed for l in features)
                    or tuple(l.dim for l in features) != tensor.dims):
                return False
    return True


def _transport(op, out, w, source):
    """The matrix rank fixes the contraction position. Check both the Fold and the producer on this grid."""
    from ..primitives import of
    port = op.attrs["mixing_port"]
    matrix, = w.deferred
    n = source.dim
    state, mixing = op.inputs[w.state], op.inputs[matrix]
    lead = term.leading(state)
    leaf, = (t for t in term.walk(out.stream) if isinstance(t, term.Input))
    if (w.state != op.stream_input or state.source is not port.state or port.axis != n
            or source not in leaf.labels or leaf.labels.index(source) != len(lead)
            or mixing.dims != (n, n) or out.labels != out.step.labels
            or not any(l.extent == source and l.dim == n for l in out.labels)
            or term.UNPLACED in lead or not _on_grid(op, out, lead)):
        raise DerivationError(f"{op.output.name}: mixed Fold ports do not bind the same stream and copy axis")
    start = Graph.stream_of(state)
    if (start.name != op.attrs.get("stream") or w.depth is None or w.depth != op.attrs.get("depth")
            or w.depth != of(start.producer).stream_depth(start.producer)):
        raise DerivationError(f"{op.output.name}: mixed Fold count does not match the live stream")
    live = product(mixing, n, w.depth, state)
    p = mixing.producer
    if (not isinstance(live, Product) or live.evidence != port.evidence
            or not _on_grid(p, term_for(of(p), p).out, lead)
            or op.attrs.get("near_identity") is not isinstance(live.evidence, Summable)
            or "defect" not in op.attrs or op.attrs["defect"] != live.defect
            or op.attrs.get("doubly_stochastic") is not live.doubly_stochastic):
        raise DerivationError(f"{op.output.name}: mixed Fold lacks its declared product bound on the live matrix")
    return replace(w, source=source, product=live)


def update(primitive, op):
    if op.stream_role != "update" and primitive.stream_role != "update":
        return None
    # Core availability can change without a graph edit, even within a structural memo scope.
    return _update(primitive, op, core.available())


@dependent
def _update(primitive, op, native):
    defn = term_for(primitive, op) if op.inputs else None
    if op.stream_role != "update" or defn is None or not isinstance(defn.out, term.Fold):
        raise DerivationError(f"{op.output.name}: no verified stream write without a Fold update")
    try:
        wire, labels = valued(op, defn, "fold")
        copies = [i for i, lab in enumerate(labels) if lab.attr == ("copy_axis", 0) and lab.dim is not None
                  and lab.dim == op.attrs.get("copy_axis")]
        request = " ".join([wire, str(len(copies)), *map(str, copies), _binding(op)])
        state, mode, *ports = _scope(op, request, native).split()
        args = (tuple(map(int, p.split(","))) if p != "_" else () for p in ports)
        w = Write(defn.out.count, int(state), mode, *args)
    except (ValueError, core.CoreError) as e:
        raise DerivationError(f"{op.output.name}: no verified stream write with these bindings: {e}") from e
    if w.deferred:
        i, = copies
        return _transport(op, defn.out, w, labels[i])
    return w


def transport(op):
    """The graph-dependent mixed Write, with its source label and live product evidence."""
    from ..primitives import of
    with scope():
        w = update(of(op), op)
        return w if w and w.product else None


def kept_count(op, axis):
    """Only bounded products without a contraction gap keep every block's added disagreement."""
    w = transport(op)
    if w and w.source.dim.name == axis and isinstance(w.product.evidence, Summable):
        return w.depth
    return None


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


def _identities(items, ids):
    return " ".join([str(len(items)), *(str(ids[x]) for x in items)])


@dependent
def state_projection(op, defn, i, premise):
    """The core identifies both the history input and any repeated occurrence of its first key, given the modes of
    the updates between the stream's start and the read."""
    from ..primitives import of
    source = op.inputs[i]
    if source.producer is None or source.producer.stream_role is None:
        return None
    modes, node = [], source.producer
    while node.stream_role == "update":
        modes.append(update(of(node), node).mode)
        node = node.inputs[node.stream_input].producer
    start = node
    if not of(start).keeps_writes:
        return None
    wire, _ = valued(op, defn, "fold.history")
    origin, _ = valued(start, term_for(of(start), start), "fold.history")
    ids = {x: j for j, x in enumerate((*start.inputs, *op.inputs))}
    request = " ".join([wire, origin.partition(" ")[2], str(i), _identities(op.inputs, ids), _identities(start.inputs, ids),
                        str(len(modes)), *modes])
    return tuple(map(int, _scope(op, request, core.available()).split(","))), premise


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
        yield from x.pull(If(NORMALIZED, claim("NORMALIZED_RESIDUAL_STREAM_BACKWARD", g=g), claim("ADD_BACKWARD", g=g)))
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


def ports(out, value):
    """The state and value ports, before any peer expansion."""
    def source(node):
        while isinstance(node, term.Move) and isinstance(node.ix, (term.Bc, term.Drop)):
            node, = node.args
        return node.index
    return source(out.stream), source(value)


def projected_write(op, out):
    if isinstance(out, term.Fold) and (step := residual_ports(out)) and step[1] is not None:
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


def write_correlation_failure(operands, d) -> Annotated[tuple[str, str | None] | None, Record]:
    """Compare only with an attained copy scale; fresh centred remainders have zero cross term."""
    from .. import affine_lineage, measurable, provenance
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
