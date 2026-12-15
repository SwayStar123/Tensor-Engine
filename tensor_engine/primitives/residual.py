"""residual: ``stream + factor * branch``, repeated in every block of the stream that is its input 0.

With ``normalized=True`` (nGPT) it is ``Norm(stream + factor * a * (branch - stream))`` with a learned per-channel
step ``a`` (its parameter, "eigen learning rate"), for a stream kept at unit RMS. Kept as a variant of the residual
rather than norm o lerp: the per-block renormalisation removes the residual's depth bound at init, and the
stream / block structure would need a stream norm op.
"""
from __future__ import annotations

from dataclasses import replace

import weakref
from typing import Annotated

from .. import affine_lineage, coordinates, measurable, provenance, rulelang, rules
from ..assumptions import NORMALIZED_STREAM_TRANSPORT, UNCORRELATED_COPY_GRADIENTS, Coherence, Stated
from ..capture import factor_scale, join, join_scaled, leading_indices, renormalized
from ..crossover import BaseCount
from ..checks import Record
from ..errors import FirstStepRefused, UnsupportedMeasurementError
from ..exponents import ONE, Mono, mono_max, ray_label
from ..graph import SUMMED as SUMMED_COUNT, Dim, Graph, Op, Tensor
from ..lipschitz import OpBound, const, factor, normaliser
from ..netsor import Combine, Outside
from ..rulelang import (COPIES, G, K, ONE_, UPDATE, And, Attr, Cat, Change, Do, Expr, Flag, If, Input, Let, MaxOf, Need, Ref,
                        Require, Str, Sub, Sum, SumGains, Term, Var, broadcast_pick, claim, present_, str_eq)
from ..index_maps import position_wise
from .base import (first_order, AT_LEAST, BUFFERS_DIFFER, CARRIES, EXACT, IDENTICAL_PART, POSITION, UNIT, Accumulation,
                   BaseValue, Dependence, DepthShare, FloorRows, InitRows, KeepsStreamMoment, OwnGains,
                   Primitive, Sums, backward_sum, buffers_differ, centred_write, constant_start, derived_factor, equal,
                   floor_read, identical_share, key_axis, mix, param_axes, passes, per_entry_support, rescaled,
                   same_axes, stream_depth_sums, suffix_axes, undeclared, unknown_value, use_positions, weight_gradient)
from .base import ForwardSum, forward_accumulation


_KEY_AXES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()   # by residual output: its operands' `key_axis`


def _floored_end(branch):
    """Whether following value-preserving ops from the branch reaches a normaliser whose divisor is floored."""
    from . import of
    op = branch.producer
    if op is None:
        return False
    primitive = of(op)
    floor = primitive.floored(op)
    if floor is not None:
        return floor
    return any(_floored_end(op.inputs[i]) for i in primitive.value_preserving_inputs(op))


UNCORRELATED_WRITES = Stated(
    "normalised-stream writes uncorrelated",
    "a normalised (nGPT) stream's writes b are uncorrelated with the stream x they are interpolated with (independent "
    "random branches at init), so renormalising (1 - c) x + c b restores the -c x shrink to first order and the stream "
    "forgets its past over 1/c^2 blocks (at most the depth); writes aligned with the stream forget over 1/c, so the "
    "declared length is then an upper bound")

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
SUMMED_BOUND = "a coherent bound given the per-block changes, claims.RESIDUAL_DEPTH_SUMS (2)"


def summed_share(primitive, op, derivation) -> DepthShare:
    """A stream update's L writes (its input 1) summed as its rules sum them (`Primitive.depth_rules`): per step
    coherently (claims.RESIDUAL_DEPTH_SUMS (2)), at init the forward rule's requirement (CLT, or coherent if
    depth-tied; a part identical in every block, or coinciding buffers, read so)."""
    stream, branch = op.inputs
    dxs = [None, derivation.delta[branch.name]]
    required, changes = primitive.depth_rules(op, derivation, dxs)
    one_required, one_changes = primitive.depth_rules(op, derivation, dxs, one_block=True)
    # the forward rule's last requirement is `summed_forward`'s depth bound (an update may require more before it)
    init, each = (terms[-1] + derivation.forward[stream.name] for terms in (required, one_required))
    reading = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`: identical writes, "
               "or depth-tied blocks' near-identical ones, stated)" if rules.stream_depth_tied(op, derivation.assumptions)
               else "a CLT sum: independent mean-zero writes, claims.RESIDUAL_FORWARD")
    if (identical := identical_share(op, derivation)) is not None:
        init = mono_max([init, identical])
        reading = IDENTICAL_PART
    if (differ := buffers_differ(op, derivation)) is not None:
        attained = primitive.depth_share(op, differ)
        init, reading = attained.init, f"{attained.init_reading}; {BUFFERS_DIFFER}"
    return DepthShare(stream, (branch,), each, mono_max(one_changes) if one_changes else None, init,
                      mono_max(changes) if changes else None, reading, SUMMED_BOUND)


def stream_blocks(self, op, graph) -> tuple[BaseCount, ...]:
    """`Primitive.base_counts` of a stream update: the blocks of its stream, which its writes are summed over."""
    start = graph.stream_of(op.output).name
    return (BaseCount("depth", f"blocks of stream {start}", op.attrs["depth"], graph.base_depths.get(start)),)


def _normalized(op) -> bool:
    return bool(op.attrs.get("normalized"))


def _copy_term(op, zero):
    x, b = op.inputs
    terms = affine_lineage.terms(b, zero, stop=x)
    coords = coordinates.source(x.name, x.dims)
    copies = [term for term in terms if term.source is x and term.coordinates == coords]
    if not copies:
        return None
    return {copy.power: terms.pop(copy) for copy in copies}, terms


def _initial_stream(x):
    """The first block's stream input; a later update has no such identity."""
    from . import of
    op = x.producer
    return op.inputs[0] if op is not None and of(op).stream_role == "start" else x


def _write_correlation_failure(op, d) -> Annotated[tuple[str, str | None] | None, Record]:
    """Compare only with an attained copy scale; fresh centred remainders have zero cross term."""
    if not _normalized(op):
        return None
    x, b = op.inputs
    rows = measurable.rows(d)
    with provenance.scoped(rows.init):
        read = _copy_term(op, lambda t: rows.zeros[t.name])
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


class _DerivedScales(dict):
    """A derivation's scales as `capture_write_scale` reads them: tensor scales, with ``factors`` and ``params``."""


class Residual(BaseValue, KeepsStreamMoment, FloorRows, InitRows, Primitive):
    kind = "residual"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: both inputs get the output's gradient, the branch's scaled
    sums = Sums.DECLARED
    layout_preserving = True
    equivariant = True
    constant_param = True                   # starts at ones
    stream_role = "update"

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        links = same_axes(op, [0, 1])
        if op.param is None:
            return links
        return links + suffix_axes(len(op.inputs[0].dims), param_axes(op, "out_dims"))     # broadcast by suffix

    rule_set = rulelang.RuleSet(
        "residual",
        # the branches summed over depth (`summed_forward`); a normalised residual is renormalised to unit RMS
        forward=If(NORMALIZED, claim("NORMALIZED_RESIDUAL_FORWARD"), summed_forward(SUMMED)),
        # Summed over the L blocks with each channel's depth coherence (`rules.depth_coherence`): the blocks' own
        # updates coherently, stream changes pushed through each block's independent init Jacobian as a random sum
        # (aligned, the worst case true for any trained stack, for tied blocks: claims.RESIDUAL_DEPTH_SUMS). A
        # normalised residual (nGPT) divides by the stream's unit scale, so the same terms are its relative change; its
        # learned step a adds its own update times (branch - stream). A stream change acted on by grown maps compounds
        # through them (`GROWN_RESPONSE`).
        delta=Let("over_depth", SumGains(DEPTH, Str("depth_how")),
                  Cat(Change(0),
                      If(GROWN_RESPONSE_READ, GROWN_RESPONSE, Sum(BRANCH_FACTOR, Ref("over_depth"), Change(1))),
                      Sum(K, UPDATE, Ref("over_depth"), Cat(STREAM, BRANCH)))),
        backward=(claim("ADD_BACKWARD", g=G),
                  If(NORMALIZED, claim("NORMALIZED_RESIDUAL_BACKWARD", g=G, factor=BRANCH_FACTOR),
                     claim("RESIDUAL_BACKWARD", g=G, factor=BRANCH_FACTOR))),
        # the learned step of a normalised residual
        param_activation=Sum(K, broadcast_pick(claim("GAIN_PARAM_GRADIENT", copies=COPIES, x=MaxOf(Cat(STREAM, BRANCH)),
                                                     mean=ONE_, noise=ONE_), (UNCORRELATED_COPY_GRADIENTS,))))
    claims = rule_set.claims()

    builders = ("residual",)

    def index_map(self, op):
        decl = position_wise(op, origins=(0,))       # a plain sum: each entry its own coordinate of both operands
        return replace(decl, inputs=tuple(replace(m, passes=not _normalized(op)) for m in decl.inputs))

    def sum_rule(self, op, d):
        """Over the depth (`stream_depth_sums`). A normalised stream h = (1 - c) x + c b (c = factor x step): with
        writes uncorrelated with the stream (`UNCORRELATED_WRITES`) the renormalisation undoes the -c x shrink to
        first order, so it forgets its past over M = min(depth, 1/c^2) blocks, each write c (b - x) adding to a stream
        x / (c max(x, b)) times its size (the carried gradient alike, under `NORMALIZED_STREAM_TRANSPORT`); its
        renormalisation sums squares over the features (aligned), its backward the radial projection
        (`backward_sum`), and the step's weight gradient its uses."""
        if not _normalized(op):
            return stream_depth_sums(op, d, op.inputs[1].name)
        if reason := _write_correlation_failure(op, d):
            why, ray = reason
            where = f" on ray {ray}" if ray else ""
            undeclared(self.kind, f"{UNCORRELATED_WRITES.name}{where}: {why}")
        depth, size = op.attrs["depth"], op.output.size
        x, branch = (d.trained(t.name) for t in op.inputs)
        inverse = -(derived_factor(op, d) + d.scales[op.param.name].trained)       # 1 / c
        forgets = inverse * 2
        memory = depth if depth.le(forgets) else forgets if forgets.le(depth) else None
        gain = inverse + x - mono_max([x, branch])
        if memory is None or not (ONE.le(inverse) and (memory / 2).le(gain) and gain.le(memory)):
            undeclared(self.kind, f"a normalised stream with interpolation weight {-inverse} over {depth} blocks, "
                                  f"its writes {gain} times smaller than it: no sum of comparable terms")
        stated = (UNCORRELATED_WRITES, NORMALIZED_STREAM_TRANSPORT)
        sums = (Accumulation("depth", memory, gain, stated, forward=True),     # its memory: at most the depth declared
                forward_accumulation(op, "mean square", rules.aligned_gain(size, Coherence.ALIGNED)))
        if d.grad.get(op.output.name) is not None:
            sums += (Accumulation("depth gradient", memory, gain, stated, forward=False),
                     backward_sum("radial gradient", size, d))
        if op.param.trainable:
            sums += (weight_gradient(op, d, use_positions(op, d.graph)),)
        return sums

    def netsor(self, op, ctx):
        if _normalized(op):
            return Outside(f"residual {op.output.name!r}: a normalised stream update is not a sum")
        if op.factor is None:
            return Outside(f"residual {op.output.name!r}: a branch factor the engine derives, with no stated width law")
        return Combine((1.0, ctx.factor(op)))

    def local_along(self, op, dim, index):
        return not _normalized(op)              # nGPT's normalisation mixes the features

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """An ordinary residual has a constant linear VJP; normalized residuals need their own Jacobian rule."""
        if _normalized(op):
            return super().copy_backward(op, xs, g, p, factor, a, numeric_scales, sym)
        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{} for _ in op.inputs]
        for axis in sym.out_axes:
            part = sym.centered.get(axis)
            passed = None if part is None else rules.backward(op, xs, part, p, factor, a)
            for i in range(len(op.inputs)):
                if axis in sym.axes[i]:
                    centered[i][axis] = None if passed is None else passed[i]
        for i in range(len(op.inputs)):
            for axis in sym.axes[i] - sym.out_axes:
                centered[i][axis] = grads[i]
        return grads, centered

    @staticmethod
    def residual(graph: Graph, stream: Tensor, branch: Tensor, name: str, scale: Mono | None = None,
                 free_axes: tuple[str, ...] | None = None, normalized: str | None = None) -> Tensor:
        """``stream + scale * branch``, repeated in every block. ``scale=None`` lets the engine derive it.

        ``normalized=<param name>``: the nGPT update ``Norm(stream + a * (branch - stream))`` with a
        learned per-channel step ``a`` ("eigen learning rate"; shared if the name is reused), for a
        stream kept at unit RMS. The engine derives a's scale like a residual multiplier; ``scale``
        is then an extra fixed factor.
        """
        from . import of
        graph._same(stream, branch)
        keys = key_axis(stream), key_axis(branch)
        if None not in keys and keys[0] != keys[1]:
            held, lacking = (stream, branch) if keys[0] else (branch, stream)
            raise ValueError(f"residual {name}: {held.name} has a key axis (`key_axis`) {lacking.name} lacks")
        start = graph.stream_of(stream)
        param = None
        if normalized is not None:
            param = graph._param(normalized, stream.dims, shared=True)
            scale = ONE if scale is None else scale
        uses = graph._parameter_uses(stream, stream.dims, name=name) if param is not None else None
        imposed = {"imposed_scale_inputs": (1,)} if scale is not None and scale != ONE else {}
        return graph._op(Residual.kind, (stream, branch), stream.dims, name, param=param, factor=scale, uses=uses,
                         **imposed, free_axes=free_axes, stream=start.name, depth=of(start.producer).stream_depth(start.producer),
                         normalized=normalized is not None)

    def depth_share(self, op, derivation):
        """The L branches summed as the rules sum them (`summed_share`); none at init for a normalised one."""
        if not _normalized(op):
            return summed_share(self, op, derivation)
        stream, branch = op.inputs
        scales = _DerivedScales(derivation.forward)
        scales.factors = derivation.factors
        scales.params = {name: result.sigma for name, result in derivation.params.items()}
        dxs = [None, derivation.delta[branch.name]]
        _, changes = self.depth_rules(op, derivation, dxs)
        _, one_changes = self.depth_rules(op, derivation, dxs, one_block=True)
        return DepthShare(stream, (branch,), self.capture_write_scale(op, scales),
                          mono_max(one_changes) if one_changes else None, None,
                          mono_max(changes) if changes else None,
                          "not derived: claims.NORMALIZED_RESIDUAL_FORWARD gives the renormalised stream's unit RMS, "
                          "not the part of it the blocks' writes hold (each block's renormalisation rescales the "
                          "earlier writes by a factor no rule bounds)", SUMMED_BOUND)

    base_counts = stream_blocks

    def own_stated(self, op: Op, assumptions=None) -> tuple[Stated, ...]:
        return (NORMALIZED_STREAM_TRANSPORT,) if _normalized(op) else ()

    def premise_scale_inputs(self, op, zero):
        return (_initial_stream(op.inputs[0]), op.inputs[0]) if _normalized(op) and _copy_term(op, zero) else ()

    def post_solve_premises(self, op, d, readers):
        from ..solve import refute_premise
        if reason := _write_correlation_failure(op, d):
            return refute_premise(op, d, UNCORRELATED_WRITES, reason)
        return floor_read(op, d, readers) if _normalized(op) else ()

    def init_rows(self, op, over, rows):
        """The stream plus its write (`measurable.Rows.summed`). Normalised, over every feature, with a known nonzero
        step c: the interpolated row h = (1 - c) x + c b has |h|^2 >= ((1 - c)^2 |x|^2 + c^2 |b|^2)(1 - |cos(x, b)|)
        and E |h|^2 = (1 - c)^2 E |x|^2 + c^2 E |b|^2 for a fresh write b (`measurable.Rows.fresh`), so the stream's
        and the write's floors together are its own, which the renormalisation keeps (as `Norm.init_rows`)."""
        x, b = op.inputs
        d = rows.d
        if not _normalized(op):
            return rows.summed([(x, d.forward[x.name]), (b, d.forward[b.name] + derived_factor(op, d))], over)
        if over != op.output.dims or unknown_value(op) is not None:
            return None
        return measurable.weakest(measurable.jointly(rows.of(x, over), rows.of(b, over)), rows.fresh(b, [x], over))

    def keeps_stream_moment(self, op, base):
        """A plain sum with a centred write (`centred_write`): E |x + a b|^2 = E |x|^2 + a^2 E |b|^2, and so for any
        fixed mean of both (``mean_over``); centred where both terms are (the write's cross terms vanish)."""
        write = None if _normalized(op) else centred_write(op.inputs[1], op.inputs[0])
        if write is None or base.side not in (EXACT, AT_LEAST):
            return None
        return base._replace(side=AT_LEAST, lower=None, centred=base.centred & write)

    def base_value(self, op, bases, graph):
        """Its stream input's, kept (`keeps_stream_moment`)."""
        return None if bases[0] is None else self.keeps_stream_moment(op, bases[0])

    def floor_rows(self, op):
        return op.output.dims if _normalized(op) else None

    def issues(self, op, assumptions):
        if not _normalized(op) or _floored_end(op.inputs[1]):
            return ()
        return (f"{op.output.name}: the branch is not ended by a norm with a positive epsilon (through value-preserving "
                "ops): `NORMALIZED_STREAM_TRANSPORT` bounds the average of K_l Lambda_l, Lambda_l <= 2 / sqrt(ms + eps_b) "
                "such a normaliser's local constant; without one it holds only if the branch RMS is bounded below, which "
                "the engine does not establish",)

    def param_stated(self, op: Op) -> tuple[Stated, ...]:
        return (NORMALIZED_STREAM_TRANSPORT,) if _normalized(op) else ()

    def capture_law(self, op, laws, scales):
        if _normalized(op):
            difference = join(laws[1], laws[0])
            write = self.capture_write_scale(op, scales)
            before_norm = join_scaled([laws[0], difference], [scales[op.inputs[0].name], write])
            return renormalized(before_norm)
        exponents = [scales[op.inputs[0].name], scales[op.inputs[1].name] + factor_scale(scales, op)]
        return join_scaled(laws, exponents)

    def capture_write_scale(self, op, scales):
        if _normalized(op):
            params = getattr(scales, "params", None)
            if params is None or op.param.name not in params:
                raise ValueError(f"{op.output.name}: capture-law propagation needs the derived scale of {op.param.name}")
            difference = scales[op.inputs[0].name].max(scales[op.inputs[1].name])
            return difference + factor_scale(scales, op) + params[op.param.name]
        return scales[op.inputs[1].name] + factor_scale(scales, op)

    def capture_inputs(self, op, laws, scales):
        if _normalized(op):
            return (0, 1)
        exponents = [scales[op.inputs[0].name], scales[op.inputs[1].name] + factor_scale(scales, op)]
        return leading_indices(exponents)

    def capture_write_law(self, op, laws, scales):
        return join(laws[1], laws[0]) if _normalized(op) else laws[1]

    def capture_write_inputs(self, op, laws, scales):
        return (0, 1) if _normalized(op) else (1,)

    def eps_dominated(self, op, z):
        # it divides by sqrt(ms((1 - c) x + c b) + eps): a zero stream may leave it eps-set (its step c may be zero; the
        # conservative side, which drops invariances), a zero branch over a nonzero stream does not
        return _normalized(op) and z[0]

    def eps_moment(self, op, ins, bases):
        """The interpolated row h = (1 - c) x + c b's moment, of order at least the smaller input's at every step c:
        |h|^2 >= ((1 - c)^2 |x|^2 + c^2 |b|^2)(1 - |cos(x, b)|) and min_c (1 - c)^2 X + c^2 B = X B / (X + B) >=
        min(X, B) / 2 (cos bounded below 1: `UNCORRELATED_WRITES`), at least their per-axis minimum as the axis
        grows. Its base value is not derived (it reads the write, the step and the blocks before): read at unit RMS."""
        from ..torch_ops import NORMALIZED_EPS
        if not _normalized(op):
            return None
        least = Mono.from_dict({axis: min(x.get(axis) for x in ins) for axis in ins[0].axes | ins[1].axes})
        return least * 2, NORMALIZED_EPS, UNIT

    def eps_statistic(self, op, xs, w, ctx):
        """Reads the step ``w``: unmeasurable on a user's module, which records no used parameter."""
        if not _normalized(op):
            return None
        if w is None:
            raise UnsupportedMeasurementError(f"{op.output.name}: its renormalised sum reads its step, which the "
                                              "executor does not read")
        from ..torch_ops import NORMALIZED_EPS, interpolated
        h = interpolated(xs[0].double(), xs[1].double(), w.double(), ctx.factor(op))
        return h.pow(2).mean(tuple(range(-len(op.output.dims), 0)), keepdim=True), NORMALIZED_EPS, 0.0

    def renormalises_output(self, op):
        return _normalized(op)

    def projects_backward(self, op):
        return _normalized(op)          # nGPT's RMS norm of the updated stream over its features

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # the step a multiplies (branch - stream) entrywise

    def gradient_support(self, op):
        declared = frozenset({"factor", "imposed_scale_inputs", "free_axes", "stream", "depth", "normalized"})
        return per_entry_support(op, declared)

    def rescaling(self, op):
        # stream + factor * branch; a normalised one (nGPT) pinned
        return rescaled(op, {} if _normalized(op) else {0: 1, 1: 0}, () if _normalized(op) else equal(0, 1))

    def carried(self, op):
        return op.inputs

    def count_dims(self, op):
        return (Dim(SUMMED_COUNT, op.attrs["depth"]),)

    def forward_sums(self, op):
        # one write per block; a normalised stream's renormalisation (unbounded) over its features
        depth = (ForwardSum("depth", op.attrs["depth"], False, None),)
        axes = tuple(("in", 0, k) for k in range(len(op.output.dims)))
        return depth + ((ForwardSum("mean square", op.output.size, False, axes),) if _normalized(op) else ())

    def dependence(self, op):
        # claims.RESIDUAL_FORWARD given the stream, `mix`, the first step's sum_kurtosis
        return Dependence(((0, 1),), sum=True)

    def param_is_multiplier(self, op):
        return op.param is not None         # a normalised residual's step is the branch multiplier

    def parameter_scaled_inputs(self, op):
        return (1,) if _normalized(op) else ()

    def parameter_multiplied_inputs(self, op):
        return (1,) if _normalized(op) else ()

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (a.one, a.mul(a.factor(op), a.blocks(op))),
                        "a normalised residual renormalises its sum" if _normalized(op) else None)

    # ----- structural zeros: s + f b, or Norm(s + a (b - s)) -------------------------------------------------------
    def invariance(self, op, out, copies):
        shift = () if _normalized(op) else {POSITION}        # s + f (b + c) = s + f b + f c
        return [passes(out, shift)] * 2 + [passes(out)] * (op.param is not None)

    def forward_zero(self, op, z, pz):
        if _normalized(op):
            return z[0] and (z[1] or pz)
        return z[0] and z[1]

    def backward_zero(self, op, z, pz):
        if _normalized(op):                 # d b = a J^T g, d a = J^T g (b - s)
            return [False, bool(pz)], z[0] and z[1]
        return [False, False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        if _normalized(op):
            return d[0] or (dp and not (z1[0] and z1[1])) or (not pz0 and d[1])
        return any(d)

    def init_parity(self, op, xs, sweep):
        y = provenance.par_merge(xs[0], xs[1])
        return provenance.par_merge(y, xs[0]) if _normalized(op) else y

    def flip_parity(self, op, xs, w):
        from ..measurable import odd_in, summed
        return odd_in(xs, w, ()) if _normalized(op) else summed(xs, w)     # stream + factor * branch

    def constants(self, op, step):
        x, branch = step.constants
        return None if _normalized(op) else x.where((x == 0) & (branch == 0), float("nan"))

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return not _normalized(op)     # entrywise; the normalised variant normalises the trailing axes

    def lipschitz(self, op, xs, weight, ctx):
        x, b = (t.size_in("rms") for t in xs)
        k = factor(ctx, op)
        if not _normalized(op):
            return OpBound(("rms", "rms"), (const(1.0), k), x + k * b)
        # h = x + k a (b - x), then h / sqrt(ms(h) + eps) (`torch_ops.normalized_residual`, `lipschitz.normaliser`),
        # whose output has RMS at most 1
        from ..torch_ops import NORMALIZED_EPS
        renorm = normaliser(op, NORMALIZED_EPS)
        return OpBound(("rms", "rms"), ((1 + k * weight) * renorm, k * weight * renorm), const(1.0),
                       weight=k * (x + b) * renorm)

    def normalised_rms(self, op, xs, w, ctx):
        x, b = xs
        return (x + ctx.factor(op) * w * (b - x)).pow(2).mean(tuple(range(-len(op.output.dims), 0))).sqrt()

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        stream, branch = xs[0].shape, xs[1].shape
        if op.output not in _KEY_AXES:
            _KEY_AXES[op.output] = key_axis(op.inputs[0]), key_axis(op.inputs[1])
        keys = _KEY_AXES[op.output]
        # refused: at equal rank, a misfit or key axes that differ (one side's unknown included); else a longer branch
        # or a trailing broadcast where either may have a key axis
        if (any(b not in (1, s) for b, s in zip(branch, stream)) or keys[0] != keys[1]
                if len(branch) == len(stream) else len(branch) > len(stream) or keys != (False, False)):
            raise UnsupportedMeasurementError(f"residual {op.output.name}: branch {op.inputs[1].name} "
                                              f"{tuple(branch)} is not laid out as its stream "
                                              f"{op.inputs[0].name} {tuple(stream)}")
        if _normalized(op):
            return torch_ops.normalized_residual(xs[0], xs[1], w, ctx.factor(op), n_over=len(op.output.dims))
        return torch_ops.residual(xs[0], xs[1], ctx.factor(op))

    def predict(self, op, xs, ctx):
        out = mix(xs[0], (ctx.factor(op) * xs[1][0], xs[1][1]))
        return (1.0, out[1]) if _normalized(op) else out

    def init(self, op, shape, scale, ctx):
        """A normalised residual's step (nGPT's alpha, its only parameter). Its base value is a convention for the
        base constant, not derived: at the base shape the steps of all the residual ops along the stream sum to
        ~1, as for nGPT's alpha ~ 1/n_layers; a traced init starts at its own value (`constant_start`)."""
        traced = op.param.init_law is not None
        return constant_start(op, shape, (1.0 if traced else 1 / ctx.base_residuals(op)) * scale, ctx)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule, mix_uses, scaled, sum_flags, sum_kurtosis, summand_scales
        if _normalized(op):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: a normalised residual")
        a = sc.ctx.factor(op)
        energies = [xs[0].rms ** 2, (a * xs[1].rms) ** 2]
        uses = mix_uses(sc, list(zip(xs, energies))) if sum(energies) > 0 else None
        branch = scaled(xs[1], a)
        scales = (summand_scales(sc.ctx, [x.name for x in op.inputs], sc.ctx.factor_scale(op))   # none: flags kept
                  if any(x.random_gram for x in xs) and sc.ctx.factor_scale is not None else None)
        # claims.RESIDUAL_BACKWARD: the branch gets factor * dy
        return StepRule(lambda g: (g, scaled(g, abs(a))), kurt=sum_kurtosis(xs[0], branch), uses=uses,
                        **sum_flags([xs[0], branch], scales, sc.ctx))

    def limit(self, op, model, xs, layer, name):
        """x + f branch, or nGPT's h = x + f step (branch - x) renormalised as the executor does (its
        `normalized_residual` with a zero step leaves h unchanged before renormalising)."""
        from ..tp.series import Scalar
        x, branch = xs
        f = model.factor(op)
        tape = model.tape
        if not _normalized(op):
            return tape.add(x, tape.scale(branch, f), name)
        import torch

        from .. import torch_ops
        axes = model.act_axes(op.output)
        diff = tape.add(branch, tape.scale(x, Scalar(-1.0)))
        moved = tape.scale(tape.bilinear(torch_ops.gain, diff, model.param(op, layer), axes), f)
        h = tape.add(x, moved)
        zero, n_over = torch.zeros((), dtype=model.dtype), len(op.output.dims)
        return model.smooth(lambda a: torch_ops.normalized_residual(a, a, zero, n_over=n_over), op, h, axes, name)
