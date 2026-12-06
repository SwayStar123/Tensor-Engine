"""Multi-stream residual update ``X'_k = sum_j M_jk X_j + scale * c_k b``."""
from __future__ import annotations


from .. import provenance, rulelang, rules
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, SINKHORN_RANGE_CHECK,
                           WEIGHTED_PRODUCT_MOMENT, Coherence, Stated)
from ..capture import factor_scale, join_scaled, leading_indices
from ..claims import COEFFICIENT_GRADIENT
from ..errors import DerivationError
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor, total_size
from ..objectives import CROSS_ENTROPY
from ..lipschitz import OpBound, factor, least
from ..rulelang import (DX, G, K, NOTHING, ONE_, TRAINING, Absent, Acting, And, Attr, Cat, Change, DeviatingAlong,
                        Deviation, Do, Fail, Flag, If, Input, Le, Let, MaxOf, Not, Ref, Require, Str, Sub, Sum, SumGains,
                        Under, Var, activation_gain, claim, common_part, present, present_, str_eq)
from ..rulelang import semantics
from ..index_maps import position_wise
from .base import (first_order, ALL, AT_LEAST, BUFFERS_DIFFER, EXACT, IDENTICAL_PART, NONNEGATIVE, POSITIVE, Base,
                   BaseValue, Dependence, DepthShare, KeepsStreamMoment, Moments, OwnGains, Primitive, Retention, Sums,
                   backward_sum, buffers_differ, centred_write, entry_floor, gradient_formed, identical_share, mix,
                   passes, rescaled, stream_depth_sums, same_axes)
from .base import ForwardSum, forward_accumulation

FIXED_MIXING = Stated(
    "mixing independent of the writes",
    "the stream's depth upper bound for writes not read as one vector takes the mixings as fixed, the blocks' "
    "writes c (x) b coordinatewise uncorrelated across blocks, and each write's second moment within a constant of its "
    "write vector's times its branch's (E c_k^2 b_r^2 <= C E c_k^2 E b_r^2, read as write + branch) (writes read as one "
    "vector take claims.HYPER_DEPTH_SUM_COHERENT); the mixing "
    "depends on the stream through its coefficient projection, which correlates it with earlier writes at any gate "
    "scale (mHC's alpha ~ 0.01 included): this assumes it away",
    consequence=("hyper_depth_bound",))

UNMIXED_STREAM = Stated(
    "stream kept through its mixing",
    "a hyper-residual whose operands' second moments along the streams are not derived reads the mixed stream at the "
    "entering stream's mean square (exact for a mixing of unit column sums over copies; streams that differ are "
    "contracted) and adds the write as orthogonal to it (the cross term of their means read zero); it derives no "
    "moments along the streams")

STREAM_GRADIENT_INDEPENDENCE = Stated(
    "stream-gradient independence",
    "the branch's gradient sum_k c_k g_k over the streams is read with the output gradient independent of the write c "
    "at init (claims.WEIGHTED_SUM_ORTHOGONAL) and fully aligned with it in training (claims.WEIGHTED_SUM_COHERENT)")

STREAM_CONSENSUS = Stated(
    "stream consensus",
    "the mixing's entry floor (its mixing bound) gives a contraction gap bounded below, so the streams' disagreement "
    "stays within O(one block's write) plus the column sums' spread times the mean (geometric memory, "
    "claims.HYPER_STREAM_DEVIATION), not accumulated over depth; at leading order in depth the mixing's parameters "
    "then reach the consensus only through its column and row sums' defects (gpt-6-pro p21 Theorem 8, unverified, "
    "task 85)")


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


class HyperResidual(BaseValue, KeepsStreamMoment, Primitive):
    kind = "hyper_residual"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    equivariant = True                      # permuting the streams permutes M's rows and columns and c with them
    stream_role = "update"
    assumes = (FIXED_MIXING, PRODUCT_CHANGE_MOMENTS)

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        # stream (n, *d), mixing (n, n), write (n,), branch (*d)
        rank = len(op.output.dims)
        links = same_axes(op, [0])
        links[0] += [("in", 1, 0), ("in", 1, 1), ("in", 2, 0), ("attr", "copy_axis", 0)]
        return links + [[("out", k), ("in", 3, k - 1)] for k in range(1, rank)]

    rule_set = rulelang.RuleSet(
        "hyper_residual",
        # the start transported by the mixings plus the writes summed over depth
        # (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT), which must stay within the stream's scale: orthogonal across blocks
        # (claims.HYPER_DEPTH_BOUND), or coherent for writes read as one vector (claims.HYPER_DEPTH_SUM_COHERENT)
        forward=Do(If(And(present_(DEFECT), Not(Le(Sum(DEFECT, DEPTH), ONE_))),
                      Fail("{kind} {name}: the mixing {inputs[1]}'s column sums fall short of one at scale {defect}, "
                           "which leaks the stream over {depth} blocks: its depth transfer is undetermined",
                           defect=DEFECT, depth=DEPTH), NOTHING),
                   Do(Require(DEPTH_BOUND,
                              "writes of {name} summed over depth stay within the stream's scale at init"),
                      STREAM)),
        delta=If(And(str_eq(Str("channel"), "deviation"), DeviatingAlong(AXIS)), DEVIATION_DELTA,
                 DEPTH_DELTA),
        # the stream: M g, not expanded in the sum over streams; the branch: sum_k c_k g_k over the n streams, aligned
        # in training, orthogonal at init
        backward=(MaxOf(claim("COLUMN_SUBSTOCHASTIC_TRANSPORT", x=G)),
                  coefficient_gradient(STREAM, ONE_),
                  coefficient_gradient(BRANCH, K),
                  Under((STREAM_GRADIENT_INDEPENDENCE,), MaxOf(
                      If(TRAINING, Under((WEIGHTED_PRODUCT_MOMENT,), claim("WEIGHTED_SUM_COHERENT", size=STREAMS,
                                                                           weight=WRITE, x=G, factor=K), STREAMS),
                         claim("WEIGHTED_SUM_ORTHOGONAL", size=STREAMS, weight=WRITE, x=G, factor=K))), STREAMS)))
    claims = rule_set.claims()

    builders = ("hyper_residual",)

    sums = Sums.DECLARED

    def index_map(self, op):
        return position_wise(op)  # mixes the streams of one position

    def multiplicative_inputs(self, op):
        return ((0, 1), (3, 2))

    def input_composition_depth(self, op, input_index):
        return op.attrs["depth"] if input_index == 1 else None

    @staticmethod
    def hyper_residual(graph: Graph, stream: Tensor, mixing: Tensor, write: Tensor, branch: Tensor, name: str,
                       scale: Mono | None = None, free_axes: tuple[str, ...] | None = None) -> Tensor:
        """``X'_k = sum_j mixing[j, k] X_j + scale * write[k] * branch`` on the stream ``stream`` (dims (n, *d)),
        repeated in every block. ``mixing`` (n, n) must come from an op with a `Primitive.mixing_bound` (`sinkhorn`),
        ``write`` has dims (n,), ``branch`` the stream's feature dims. ``scale=None`` lets the engine derive it
        (varying only along ``free_axes``)."""
        from . import of
        if not stream.dims:
            raise ValueError(f"hyper_residual {name}: the stream needs a leading stream dim")
        n = stream.dims[0]
        if n.size != ONE:
            raise DerivationError(
                f"hyper_residual {name}: growing stream axis {n.name} makes the sqrt(k) product bound one-sided, "
                "so its scale coefficient is undetermined")
        if mixing.dims != (n, n):
            raise ValueError(f"hyper_residual {name}: the mixing must be ({n}, {n}), not {mixing.dims}")
        if write.dims != (n,):
            raise ValueError(f"hyper_residual {name}: the write vector must be ({n},), not {write.dims}")
        if branch.dims != stream.dims[1:]:
            raise ValueError(f"hyper_residual {name}: the branch's dims {branch.dims} must be the stream's features "
                             f"{stream.dims[1:]}")
        start = graph.stream_of(stream)
        depth = of(start.producer).stream_depth(start.producer)
        producer = mixing.producer
        bound = None if producer is None else of(producer).mixing_bound(producer, n.name, depth)
        if bound is None:
            raise DerivationError(f"hyper_residual {name}: the mixing {mixing.name} must come from an op that bounds "
                                  "the executed matrix as a stream mixing over its source axis "
                                  "(`Primitive.mixing_bound`, e.g. sinkhorn): an unconstrained mixing's products grow "
                                  "geometrically in depth")
        from .. import copies
        copy_start = 0 in copies.exact_axes(graph).get(start.name, frozenset())
        write_producer = write.producer
        noncancelling_write = (write_producer is not None
                               and of(write_producer).noncancelling(write_producer))
        if not copy_start and not noncancelling_write:
            raise DerivationError(
                f"hyper_residual {name}: the forward scale coefficient is undetermined because stream "
                f"{start.name} is not copy-constant along {n.name} and write {write.name} is not structurally "
                "non-cancelling")
        return graph._op(HyperResidual.kind, (stream, mixing, write, branch), stream.dims, name, factor=scale,
                         free_axes=free_axes, stream=start.name, copy_axis=n, depth=depth, defect=bound.defect,
                         mixing_bound=bound.stated, doubly_stochastic=bound.doubly_stochastic)

    def keeps_stream_moment(self, op, base):
        """The stream's mean over its copy axis where the mixing is exactly doubly stochastic (its producer's
        `MixingBound.doubly_stochastic`): mean(Y) = mean(X) + s c_bar b, and at init the branch is odd in a fresh draw
        the stream, the mixing and the write are not computed from (`centred_write`), so E ms(mean Y) = E ms(mean X) +
        s^2 E[c_bar^2 ms(b)]; the stream's mean square is at least its mean's (Jensen over the copies). Kept where the
        input's base bounds that mean (``mean_over``); centred nowhere. An executed Sinkhorn's eps and truncation
        shrink the mean by a factor per block only a premise on its logits bounds (`premised_retention`)."""
        if not op.attrs["doubly_stochastic"] or not self._keeps_mean(op, base):
            return None
        return Base(base.value, AT_LEAST, mean_over=frozenset({op.attrs["copy_axis"]}))

    def premised_retention(self, op, base):
        """An executed mixing whose producer bounds the mean's per-block share by its logits' range
        (`MixingBound.retention`, claims.STREAM_MEAN_RETENTION): as `keeps_stream_moment` reads it, where the structure
        keeps the share (`retains_along`), for a stream whose start's spread is bounded (`Stream.base_value`)."""
        bound = self._retaining(op)
        if bound is None or not self._bounds_mean(op, base):
            return None
        axis = op.attrs["copy_axis"]
        return Retention(Base(base.value, AT_LEAST, mean_over=frozenset({axis})), SINKHORN_RANGE_CHECK,
                         op.inputs[1].producer.output.name, bound.retention, axis)

    def retains_along(self, op):
        """Its copy axis where the mixing is not exactly doubly stochastic (such a mixing keeps the mean itself,
        `keeps_stream_moment`, which claims no spread bound), its producer bounds the share by the logits' range, the
        write coefficients are nonnegative by structure (`entry_floor`: sum_k (c_k - c_bar)^2 <= n (n - 1) c_bar^2) and
        the branch is centred given the stream, the mixing and the coefficients (`centred_write`): each block then keeps
        the spread invariant (claims.STREAM_MEAN_RETENTION)."""
        return None if self._retaining(op) is None else op.attrs["copy_axis"]

    @staticmethod
    def _retaining(op):
        """The mixing's bound where the update keeps a share (`retains_along`), else None."""
        stream, mixing, write, branch = op.inputs
        bound = HyperResidual._mixing_bound(op)
        if (op.attrs["doubly_stochastic"] or bound is None or bound.retention is None
                or entry_floor(write) not in (POSITIVE, NONNEGATIVE)
                or centred_write(branch, stream, mixing, write) is None):
            return None
        return bound

    @staticmethod
    def _mixing_bound(op):
        from . import of
        mixing = op.inputs[1]
        return None if mixing.producer is None else of(mixing.producer).mixing_bound(
            mixing.producer, op.attrs["copy_axis"].name, op.attrs["depth"])

    @staticmethod
    def _bounds_mean(op, base) -> bool:
        """Whether the input's base bounds its mean over the copy axis from below."""
        return base.side in (EXACT, AT_LEAST) and op.attrs["copy_axis"] in base.mean_over

    @classmethod
    def _keeps_mean(cls, op, base) -> bool:
        """`_bounds_mean`, and the write centred given the stream, the mixing and the write coefficients
        (`centred_write`)."""
        stream, mixing, write, branch = op.inputs
        return cls._bounds_mean(op, base) and centred_write(branch, stream, mixing, write) is not None

    def base_value(self, op, bases, graph):
        """Its stream input's, kept (`keeps_stream_moment`); where a share is kept (`premised_retention`), as kept
        where the input rests on that share's premise: its stream's covers every block's (`Stream.base_value`)."""
        base = bases[0]
        kept = None if base is None else self.keeps_stream_moment(op, base)
        if kept is not None or base is None:
            return kept
        share = self.premised_retention(op, base)
        covered = share is not None and any((p.check, p.source) == (share.check, share.source) for p in base.premises)
        return share.kept if covered else None

    def own_stated(self, op, assumptions=None):
        return self.assumes + (STREAM_CONSENSUS,) + op.attrs["mixing_bound"]

    def sum_rule(self, op, d):
        """Over the depth, one write c b per block (`stream_depth_sums`: under `FIXED_MIXING` as the forward rule's
        claims.HYPER_DEPTH_BOUND reads them, coherent for writes read as one vector, claims.HYPER_DEPTH_SUM_COHERENT);
        over the n streams the mixing sum_j M_jk X_j and, backward, the stream's M g and the branch's sum_k c_k g_k:
        K = 1, the builder rejecting a growing n; the mixing's and the write's gradients sum g x over the stream's
        features (claims.COEFFICIENT_GRADIENT, `backward_coherence`)."""
        n, features = semantics.quantity(STREAMS, op), semantics.quantity(FEATURES, op)
        orthogonal = () if rules.stream_depth_tied(op, d.assumptions) else (FIXED_MIXING,)
        sums = (forward_accumulation(op, "streams", rules.aligned_gain(n, Coherence.ALIGNED)),)
        sums += stream_depth_sums(op, d, op.inputs[3].name, orthogonal)
        gradients = (("stream gradient", n), ("mixing gradient", features), ("write gradient", features),
                     ("branch gradient", n))
        return sums + tuple(backward_sum(what, length, d) for i, (what, length) in enumerate(gradients)
                            if gradient_formed(op, d, i))

    def unattained_inputs(self, op, claim, graph, zero):
        """claims.COEFFICIENT_GRADIENT's Cauchy-Schwarz bound is shown attained for the mixing's gradient at no stream
        start (its `unattained`), so the edge is cut; along the feature count's axes the init reading is the
        independence one, which `bounds` keeps two-sided. The write's reads the branch, not a stream."""
        if claim.name != COEFFICIENT_GRADIENT.name:
            return super().unattained_inputs(op, claim, graph, zero)
        return frozenset({1})

    def copy_flow(self, op, copies, shared):
        """out_k = sum_j M_jk X_j + c_k b. The streams (axis 0) are identical when the write is and either the mixing
        is one along its target axis k (every target the same sum of the sources) or the streams are and the mixing's
        columns sum to one; a feature axis is a copy where the stream and the branch are."""
        stream, mixing, write, branch = copies
        keep = {k for k in range(1, len(op.output.dims)) if k in stream and k - 1 in branch}
        if 0 in write and (1 in mixing or (0 in stream and op.attrs["defect"] is None)):
            keep.add(0)
        return frozenset(keep)

    def invariance(self, op, out, copies):
        """For identical streams the mixing's column sums are one whatever it is: the output does not depend on it (the
        mixing's gradient <g_k, x_j> is the same for every source j, which the fixed-sum projection removes)."""
        operands = [passes(out)] * (len(op.inputs) + (op.param is not None))
        if op.attrs["defect"] is None and 0 in copies[0]:
            operands[1] = ALL
        return operands

    def capture_law(self, op, laws, scales):
        exponents = [scales[op.inputs[0].name],
                     factor_scale(scales, op) + scales[op.inputs[2].name] + scales[op.inputs[3].name]]
        return join_scaled([laws[0], laws[3]], exponents)  # mixing and write are weights

    def capture_write_scale(self, op, scales):
        return factor_scale(scales, op) + scales[op.inputs[2].name] + scales[op.inputs[3].name]

    def capture_inputs(self, op, laws, scales):
        exponents = [scales[op.inputs[0].name], self.capture_write_scale(op, scales)]
        return tuple((0, 3)[i] for i in leading_indices(exponents))

    def capture_write_inputs(self, op, laws, scales):
        return (3,)

    # ----- theory --------------------------------------------------------------------------------------------------
    def depth_share(self, op, derivation):
        """The L writes summed as the rules sum them (`Primitive.depth_rules`): per step coherently (claims.MUL_DELTA,
        claims.RESIDUAL_DEPTH_SUMS (2)), at init the forward rule's depth bound (claims.HYPER_DEPTH_BOUND: orthogonal
        across blocks; claims.HYPER_DEPTH_SUM_COHERENT for writes read as one vector, `Assumptions.depth_tied`)."""
        stream, _, write, branch = op.inputs
        forward, delta = derivation.forward, derivation.delta
        dxs = [None, None, delta[write.name], delta[branch.name]]
        required, changes = self.depth_rules(op, derivation, dxs)
        one_required, one_changes = self.depth_rules(op, derivation, dxs, one_block=True)
        change = mono_max(changes) if changes else None
        each_change = mono_max(one_changes) if one_changes else None
        (each,) = (t + forward[stream.name] for t in one_required)
        bound = "a coherent bound given the per-block changes, claims.RESIDUAL_DEPTH_SUMS (2)"
        (gap,) = required
        reading = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`), "
                   "claims.HYPER_DEPTH_SUM_COHERENT" if rules.stream_depth_tied(op, derivation.assumptions)
                   else "a CLT sum: writes orthogonal across blocks, claims.HYPER_DEPTH_BOUND")
        init = gap + forward[stream.name]
        if (identical := identical_share(op, derivation)) is not None:
            init, reading = mono_max([init, identical]), IDENTICAL_PART
        if (differ := buffers_differ(op, derivation)) is not None:
            attained = self.depth_share(op, differ)
            init, reading = attained.init, f"{attained.init_reading}; {BUFFERS_DIFFER}"
        return DepthShare(stream, (write, branch), each, each_change, init, change, reading, bound)

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centered gradients along the stream axis: the stream's M g is the whole gradient (the executed mixing's rows
        are not normalised, so a copy-constant cotangent reaches the streams unequally); the mixing's source-centered
        part <g_k, X_j - mean X> is first order in the streams' deviation; the write's is the output's centered part
        on the branch."""
        from .. import copies
        grads = rules.backward(op, xs, g, p, factor, a)
        cen = copies.centered(self, op, xs, grads, p, factor, a, sym)
        axis = op.inputs[0].dims[0].name
        if axis not in sym.out_axes:
            return grads, cen
        c, dev = sym.centered[axis], sym.devs[0][axis]
        count = total_size(op.inputs[0].dims[1:])
        common = rules.gradient_common(count, a)       # backward's reading of the same gradients, under its regime
        cen[0][axis] = grads[0]
        if axis in sym.axes[1]:
            cen[1][axis] = None if dev is None else mono_max(
                COEFFICIENT_GRADIENT.exponent(grad=g, count=count, mean=dev + common, noise=dev, factor=ONE))
        if axis in sym.axes[2]:
            cen[2][axis] = None if c is None else mono_max(
                COEFFICIENT_GRADIENT.exponent(grad=c, count=count, mean=xs[3] + common, noise=xs[3], factor=factor))
        return grads, cen

    # ----- structure -----------------------------------------------------------------------------------------------
    def rescaling(self, op):
        # mixing x stream + factor * write x branch: bilinear terms, the two scaled alike
        return rescaled(op, {0: 1, 1: 1, 2: 0, 3: 0}, ({0: 1, 1: 1, 2: -1, 3: -1},))

    def carried(self, op):
        return (op.inputs[0], op.inputs[3])     # the stream's and the branch's feature coordinates

    def forward_sums(self, op):
        # the mixing over the streams, and one write per block over the depth
        streams = semantics.quantity(STREAMS, op)
        return ForwardSum("streams", streams, False), ForwardSum("depth", op.attrs["depth"], False)

    def dependence(self, op):
        # stream and branch: a sum of independent parts (FIXED_MIXING covers the mixing's dependence on the stream and
        # the writes across blocks, not a branch reading this block's stream through no fresh weight)
        return Dependence(((0, 3),), sum=True)

    def deferred_inputs(self, op):
        # the mixing acts only on the stream's deviation from its mean, which earlier blocks wrote: its block-local
        # parameters come after this block's write in the unrolled network
        return (1,)

    def own_gains(self, op):
        # the branch written into the stream times its learned write weights
        return OwnGains(lambda xs, y, a: (a.one, None, None, a.mul(a.factor(op), xs[2], a.blocks(op))),
                        "its streams mix through learned weights, whose coefficient is not derived")

    # ----- structural zeros: M^T X + f c b -------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return (z[0] or z[1]) and (z[2] or z[3])

    def backward_zero(self, op, z, pz):
        # d X = M g, d M = X g, d c = g . b, d b = c . g
        return [z[1], z[0], z[3], z[2]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return ((d[1] and not z1[0]) or (not z0[1] and d[0])            # dM X1 + M0 dX
                or (d[2] and not z1[3]) or (not z0[2] and d[3]))        # dc b1 + c0 db

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(provenance.par_mul(xs[1], xs[0]), provenance.par_mul(xs[2], xs[3]))

    def constants(self, op, step):
        from .dependence import zero_unless
        stream, mixing, write, branch = (step.nonzero(i) for i in range(4))
        lead = mixing.dim() - 2
        mixed = (mixing.reshape(*mixing.shape, *[1] * (stream.dim() - lead - 1)) & stream.unsqueeze(lead + 1)).any(lead)
        written = write.reshape(*write.shape, *[1] * (branch.dim() - lead)) & branch.unsqueeze(lead)
        return zero_unless(mixed | written, step.out_shape)

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # per slot X' = M^T X + c w b^T: ||M^T X||_F <= ||M||_F ||X||_F and ||w b^T||_F = ||w|| ||b||, each product
        # bilinear; an entry is at most max_k sum_j |M_jk| max |X| + |c| max |w| max |b|
        stream, mixing, write, branch = xs
        c = factor(ctx, op)
        r = stream.numel ** -0.5
        column = least(mixing.size_in("l1"), write.numel * mixing.size_in("max"))
        return OpBound(("rms",) * 4,
                       (mixing.l2(), r * mixing.numel ** 0.5 * stream.l2(),
                        c * r * write.numel ** 0.5 * branch.l2(), c * r * branch.numel ** 0.5 * write.l2()),
                       r * (mixing.l2() * stream.l2() + c * write.l2() * branch.l2()),
                       also={"max": column * stream.size_in("max") + c * write.size_in("max") * branch.size_in("max")})

    def output_layout(self, op):
        return self.common_lead_layout(op)       # `hyper_update` mixes and writes on the inputs' common lead

    def run(self, op, xs, w, ctx):
        from ..torch_ops import hyper_update
        return hyper_update(*xs, factor=ctx.factor(op))

    def predict(self, op, xs, ctx):
        """The mixed stream plus the independent write, each from second moments (`mix.stream_moments`), with the cross
        term of their means, their covariances along the streams adding where the stream and its mixing are certified
        to read no draw the write and the branch read (`Context.disjoint`); with an operand whose moments along the
        streams are not derived, `UNMIXED_STREAM`'s reading, deriving none."""
        from ..along import fixed_dims, sum_across, summed
        from .mix import STREAM_MOMENTS, streamed_moments
        stream, mixing, write, branch = xs
        if any(x.along is None or x.along.mean is None for x in xs):
            ctx.state(UNMIXED_STREAM)
            return mix(stream, (ctx.factor(op) * write[0] * branch[0], write[1] * branch[1]))
        if fixed_dims(op.inputs[3].dims):       # the branch's dims: the streams' features
            raise DerivationError(f"hyper_residual {op.output.name}: its streams' features have fixed-size dims, whose "
                                  "second moments are not composed with those along the streams")
        ctx.state(STREAM_MOMENTS)
        n = ctx.size(op.inputs[0].dims[0])
        mixed = streamed_moments(mixing, stream, n, n, 1.0)
        written = streamed_moments(write, branch, 1, n, ctx.factor(op))
        parts = [(mixed.along, mixed[0]), (written.along, written[0])]
        apart = all(ctx.disjoint(a, b) for a in op.inputs[:2] for b in op.inputs[2:])
        along = summed(parts, n) if apart else None
        return Moments(*sum_across(parts, *mix(mixed, written)), along)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step_reads_along(self, op, xs):
        return frozenset({(0, op.inputs[0].dims[0].name)})

    def first_step(self, op, xs, y, sc):
        """The mixed streams sum_j M_jk X_j and the write scale c_k b as two weighted sums of second moments
        (`mix.mixed_stream`, `mix.STREAM_MOMENTS`: over the n sources into n targets, and over one source into the n
        targets), independent (the branch reads the stream through fresh weights), added."""
        from ..along import summand_cosines
        from ..step_constants import StepRule, mix_uses, sum_flags, sum_kurtosis, summand_gradient
        from .base import UnsupportedFirstStepError
        from .mix import STREAM_MOMENTS, mixed_stream
        stream, mixing, write, branch = xs
        if any(x.along is None or x.along.mean is None for x in xs):
            raise UnsupportedFirstStepError(self.kind, op, "an operand's second moments along the streams are not "
                                            "derived")
        sc.state(STREAM_MOMENTS)
        ctx = sc.ctx
        n, features = ctx.size(op.inputs[0].dims[0]), ctx.numel(op.inputs[3].dims)
        mixed, mix_back = mixed_stream(sc, op, mixing, stream, n, n, features, 1.0)
        written, write_back = mixed_stream(sc, op, write, branch, 1, n, features, ctx.factor(op))
        parts = [(mixed, mixed.rms ** 2), (written, written.rms ** 2)]

        along_parts = [(mixed.along, mixed.rms), (written.along, written.rms)]
        cosines = summand_cosines(along_parts)

        def backward(g):
            # each part is one summand of the output, along which g's radial share is (as `add`'s)
            d_mixing, d_stream = mix_back(summand_gradient(g, cosines[0]))
            d_write, d_branch = write_back(summand_gradient(g, cosines[1]))
            return d_stream, d_mixing, d_write, d_branch
        # a sum: gated where a part is, an atom at 0 only where both parts have one (`Add.first_step`)
        return StepRule(backward, kurt=sum_kurtosis(mixed, written), uses=mix_uses(sc, parts), structured=True,
                        **sum_flags([mixed, written]))

    # ----- the infinite-width limit ----------------------------------------------------------------------------------
    def limit(self, op, model, xs, layer, name):
        """The mixed stream (bilinear in the mixing and the stream, summed over the n streams: a fixed dim) plus the
        residual multiplier times the write (bilinear in the write vector and the branch, broadcast over the features:
        its backward sums over the growing features, which the tape counts)."""
        from ..torch_ops import mix_streams, write_streams
        stream, mixing, write, branch = xs
        axes = model.act_axes(op.output)
        tape = model.tape
        mixed = tape.bilinear(mix_streams, mixing, stream, axes)
        written = tape.bilinear(write_streams, write, branch, axes)
        return tape.add(mixed, tape.scale(written, model.factor(op)), name)

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        from ..torch_ops import hyper_residual
        return (hyper_residual,)

    def trace(self, builder, node, args):
        from ..frontend import Value
        stream, mixing, write, branch = args[:4]
        y = builder.g.hyper_residual(stream.tensor, mixing.tensor, write.tensor, branch.tensor, node.name, scale=ONE)
        return Value(y, list(stream.axes))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, Deviation, powered_seeds
        # the mixing's gradients (its own, claims.COEFFICIENT_GRADIENT: Cauchy-Schwarz plus a measured L^-1/2; its
        # logits', the Sinkhorn bound) and the copies' first-step changes rest on unattained claims: upper bounds
        # `bounds` reads off them, not listed
        read = "first order in copy deviation, which the bound keeps: measured above it along depth"
        deviations = tuple(Deviation("grad", name, "lower", read, axis="depth") for name in ("A", "W_pre", "S_pre"))
        return ConformanceCase(graph=conformance_graph, allowance=SMALL_SIZES, axes=("width", "depth"),
                               optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}), ("ratios", (1, 2, 4, 8)),
                                       ("base_depth", {"stream": 2}), ("batch", 2), ("seq", 4),
                                       ("seeds", powered_seeds(58)), ("gradient_scale", "init"),
                                       ("init_independent_of", ())),
                               deviations=lambda: deviations)


def conformance_graph(scale: Mono | None = None, random_biases: bool = False, eps: float = 0.0,
                      streams: int | None = None, copied: bool = True, uniform_mixing: bool = False,
                      logit_scale: float | None = None, final: str = "rms", width: int | None = None,
                      reuse_mixing: bool = False) -> Graph:
    """The multi-stream residual conformance graph; exact column sums isolate the supported depth rule. ``streams``:
    n's exact extent (as a trace records it). ``copied``: the streams start as copies of one embedding, else as a
    graph input per stream. ``uniform_mixing``: the mixing's map zero-initialised (with eps 0, exactly uniform).
    ``logit_scale``: the mixing's logits times this fixed factor (mHC's alpha). ``final``: the collapse's norm kind.
    ``width``: the base size of the width dims. ``reuse_mixing``: a second update of the block by the same mixing."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", base_size=width, width=1), g.dim("n", base_size=streams)
    d_ff = g.dim("d_ff", base_size=width, width=1)
    start = (g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)) if copied
             else g.input("streams", (n, d), encoding="dense"))
    X = g.stream(start, "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)

    def gate(dims, name):
        zero = uniform_mixing and name == "res"
        return g.bias(g.linear(xh, dims, "W_" + name, zero_init=zero), "S_" + name, zero_init=not random_biases)

    A = g.act(gate((n,), "pre"), "sigmoid", name="A")
    C = g.act(gate((n,), "post"), "sigmoid", name="C")
    logits = gate((n, n), "res")
    if logit_scale is not None:
        logits = g.scale(logits, ONE, "alpha_res", base_factor=logit_scale)
    B = g.sinkhorn(logits, n, n, "B", eps=eps)
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    branch = g.linear(g.act(g.linear(h, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res", scale=scale)
    if reuse_mixing:
        branch2 = g.linear(g.act(g.linear(h, d_ff, "W_up2"), "relu", name="act2"), d, "W_down2")
        X = g.hyper_residual(X, B, C, branch2, "res2", scale=scale)
    xf = g.norm(X, "xf", gain=False)
    pre = g.act(g.bias(g.linear(xf, (n,), "W_head_pre"), "S_head_pre", zero_init=not random_biases), "sigmoid", name="head_pre")
    y = g.norm(g.mix(pre, X, n, "collapse"), "ln_f", kind=final)
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g
