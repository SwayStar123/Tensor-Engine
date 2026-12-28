"""Multi-stream residual update ``X'_k = sum_j M_jk X_j + scale * c_k b``."""
from __future__ import annotations


from .. import provenance, rulelang, rules
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, FORCING_ALONG_THE_MEAN, ORTHOGONAL_BLOCK_DEVIATIONS,
                           ORTHOGONAL_TERMS, PRODUCT_CHANGE_MOMENTS, STREAM_GRADIENT_INDEPENDENCE,
                           UNCORRELATED_SUMMED_COORDINATES, Coherence, Stated)
from ..capture import factor_scale, join_scaled, leading_indices
from ..claims import COEFFICIENT_GRADIENT
from ..errors import DerivationError
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor, total_size
from ..defn import term
from ..defn.fold import BoundPort
from ..defn.surface import Surface
from ..objectives import CROSS_ENTROPY
from ..lipschitz import OpBound, factor, least
from ..rulelang import (DX, G, K, NOTHING, ONE_, TRAINING, Absent, Acting, And, Attr, Cat, Change, DeviatingAlong,
                        Deviation, Do, Emit, Fail, Flag, If, Input, Le, Let, MaxOf, Not, Ref, Require, Str, Sub, Sum,
                        SumGains, Under, Var, activation_gain, claim, common_part, init_under, present, present_,
                        str_eq)
from ..rulelang import semantics
from ..index_maps import position_wise
from .base import (first_order, ALL, Dependence, OwnGains, Primitive, Sums,
                   backward_sum, gradient_formed, passes, rescaled, stream_depth_sums)
from .base import forward_accumulation

FIXED_MIXING = Stated(
    "mixing independent of the writes",
    "the stream's depth upper bound for writes not read as one vector takes the mixings as fixed and the blocks' "
    "writes orthogonal across blocks (writes read as one vector take claims.HYPER_DEPTH_SUM_COHERENT); the mixing "
    "depends on the stream through its coefficient projection, which correlates it with earlier writes at any gate "
    "scale (mHC's alpha ~ 0.01 included): this assumes it away")


STREAM_CONSENSUS = Stated(
    "stream consensus",
    "The mixing's entry floor (its mixing bound) gives a contraction gap bounded below, so the streams' disagreement "
    "stays within O(one block's write) plus the column sums' spread times the mean (geometric memory, "
    "claims.HYPER_STREAM_DEVIATION), not accumulated over depth; at leading order in depth the mixing's parameters "
    "then reach the consensus only through its column and row sums' defects (a theorem on paper, not verified).")


NEAR_IDENTITY_SKIP = Stated(
    "near-identity mixing",
    "the mixing is the identity (its recorded table, checked) plus a learned part D, whose solved init scale times "
    "the depth is checked O(1) (`HyperResidual.post_solve_premises`); at every step the mixing before the step has "
    "stream cost n (u + v) (entry bound u, stream sensitivity v, HyperDepth.Dynamic.Cost) and the scaled writes "
    "stream Lipschitz constants g, summed over the blocks to O(1) (the budget row reads D's typical change and "
    "response to stream changes, not these sup bounds), and the comparison path stays bounded with bounded prefix "
    "defects; then the executed stack's deviation is at most e^C (initial difference + prefix defect) "
    "(HyperDepth.Dynamic.hyper_stack_dynamic), forward; the transport and backward reads "
    "(claims.COLUMN_SUBSTOCHASTIC_TRANSPORT's exponent) take that e^C bound, the backward one as the adjoint of the "
    "e^C-Lipschitz forward map (not formalised)")

MIXER_ROW_BOUND = Stated(
    "mixer row bound",
    "the learned part of a near-identity mixing is W rmsnorm(stream) + b, whose per-step change has cost n (B + 2 K) "
    "for K = max_jk sqrt(m) ||dW_jk||_2 (dW_jk the step of the row giving entry jk, m the stream's coordinates) and "
    "B = max |db| (HyperDepth.Dynamic.projected_cost); the rows' step is taken aligned with the normalised stream, so "
    "K is the change's entry scale (an unaligned step's entry change can be below K by up to sqrt(m))")

MIXER_STREAM_SENSITIVITY = Stated(
    "mixer stream sensitivity",
    "the learned part of a near-identity mixing changes, per step, by a function of the stream whose stream "
    "sensitivity is at most its entry change (n (u' + v') at most its entry scale, HyperDepth.Dynamic.Cost); proved "
    "given row bounds for an RMS-normalised affine producer, W rmsnorm(stream) + b (HyperDepth.Dynamic."
    "projected_cost: n (B + 2 K)), not this one")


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


def mixed(deviations, means, forcing=lambda e: e):
    """Without a mixing change nothing is read (the context's deviation included); ``sources`` is `SOURCES`, bound;
    ``forcing`` wraps the column sums' part."""
    return If(Absent(Change(1)), NOTHING, Sum(Cat(
        present("FIXED_SUM_ANNIHILATION", change=Change(1), deviation=deviations),
        forcing(present("HYPER_STREAM_DEVIATION", eps=DEFECT, change=Change(1), mean=means))), Ref("sources")))


# the stream's change transported by the mixing (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT)
THROUGH = present("COLUMN_SUBSTOCHASTIC_TRANSPORT", x=DX)
# geometric memory (claims.HYPER_STREAM_DEVIATION): the contracted deviation, one block's write, and the mixing's
# deviation on the stream's deviation and, through its column sums, on the mean (the forcing; under a near-identity
# mixing a per-copy rescaling of the mean, `Channel.RESCALING`, stated: FORCING_ALONG_THE_MEAN)
DEVIATION_DELTA = Let("sources", SOURCES, Cat(THROUGH, Sum(K, WRITE_CHANGE), mixed(
    DX, STREAM, lambda e: If(Flag("near_identity"), Emit("rescaling", e), e))))
# a near-identity mixing's learned step summed over the blocks stays O(1), r <= -1 - a - s for its lr exponent r
# (HyperDepth.Dynamic.hyper_stack_dynamic_lr; the stream count is fixed)
NEAR_IDENTITY_BUDGET = If(Flag("near_identity"), Require(
    Sum(DEPTH, Change(1)), "the near-identity mixing of {name}: its per-block change summed over depth must be O(1)"),
    NOTHING)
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
    Let("mixing", Sum(Ref("over_depth"), mixed(SEEN_DEVIATION, TRAINED)), Do(NEAR_IDENTITY_BUDGET, Do(
        If(GROWN_READ, Require(Cat(Ref("writes"), Ref("mixing")), "per-block grown-map action through {name} must be "
                               "at most L^-1 relative to its incoming stream change", bound=Change(0)), NOTHING),
        Cat(Ref("writes"), Acting(Cat(THROUGH, Ref("mixing")), init=(0,), grown=(1,), decorrelates=False))))))))
# the mixing's and write's gradients: sums over the stream's feature coordinates (claims.COEFFICIENT_GRADIENT)
GRADIENT_MEAN = common_part(FEATURES, Str("gradient_coherence"))


# the gap of the writes summed over depth: coherent for writes read as one vector (`Assumptions.depth_tied`)
DEPTH_BOUND = If(Flag("depth_tied"),
                 claim("HYPER_DEPTH_SUM_COHERENT", factor=K, depth=DEPTH, write=WRITE, branch=BRANCH, stream=STREAM),
                 claim("HYPER_DEPTH_BOUND", factor=K, depth=DEPTH, write=WRITE, branch=BRANCH, stream=STREAM))


def coefficient_gradient(operand, factor):
    return init_under((UNCORRELATED_SUMMED_COORDINATES,), Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), MaxOf(claim(
        "COEFFICIENT_GRADIENT", grad=G, count=FEATURES, mean=Sum(operand, GRADIENT_MEAN), noise=operand,
        factor=factor)), FEATURES), FEATURES)


class HyperResidual(Primitive):
    kind = "hyper_residual"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    equivariant = True                      # permuting the streams permutes M's rows and columns and c with them
    paired_inputs = frozenset({1})          # the mixing's deviation is from c1 I + c2 11^T, the fixed point of that
    stream_hint = "update"
    assumes = (FIXED_MIXING, PRODUCT_CHANGE_MOMENTS)

    rule_set = rulelang.RuleSet(
        "hyper_residual",
        # the start transported by the mixings plus the writes summed over depth
        # (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT), which must stay within the stream's scale: orthogonal across blocks
        # (claims.HYPER_DEPTH_BOUND), or coherent for writes read as one vector (claims.HYPER_DEPTH_SUM_COHERENT)
        forward=Do(If(And(And(present_(DEFECT), Not(Flag("near_identity"))), Not(Le(Sum(DEFECT, DEPTH), ONE_))),
                      Fail("{kind} {name}: the mixing {inputs[1]}'s column sums fall short of one at scale {defect}, "
                           "which leaks the stream over {depth} blocks: its depth transfer is undetermined",
                           defect=DEFECT, depth=DEPTH), NOTHING),
                   Do(Require(DEPTH_BOUND,
                              "writes of {name} summed over depth stay within the stream's scale at init"),
                      STREAM)),
        delta=If(And(str_eq(Str("channel"), "deviation"), DeviatingAlong(AXIS)), DEVIATION_DELTA,
                 DEPTH_DELTA),
        # the stream: M g, not expanded in the sum over streams; the branch: sum_k c_k g_k over the n streams, aligned
        # in training, orthogonal at init, premised at any count (correlated stream gradients under a positive write
        # break it)
        backward=(MaxOf(claim("COLUMN_SUBSTOCHASTIC_TRANSPORT", x=G)),
                  coefficient_gradient(STREAM, ONE_),
                  coefficient_gradient(BRANCH, K),
                  Under((STREAM_GRADIENT_INDEPENDENCE,), MaxOf(
                      If(TRAINING, claim("WEIGHTED_SUM_COHERENT", size=STREAMS, weight=WRITE, x=G, factor=K),
                         Under((ORTHOGONAL_TERMS,),
                               claim("WEIGHTED_SUM_ORTHOGONAL", size=STREAMS, weight=WRITE, x=G, factor=K)))),
                        STREAMS)))
    claims = rule_set.claims() + ("HYPER_DEVIATION_SUM",)       # its depth reading (`deviation_depth`) reads it

    builders = ("hyper_residual",)
    surface = Surface("tensor_engine.torch_ops.hyper_residual", tensors=("stream", "mixing", "write", "branch"),
                      fixed=(("scale", ONE),))    # a model's own function has no multiplier

    sums = Sums.DECLARED

    def index_map(self, op):
        return position_wise(op, origins=(0,))  # mixes the streams of one position

    @staticmethod
    def hyper_residual(graph: Graph, stream: Tensor, mixing: Tensor, write: Tensor, branch: Tensor, name: str,
                       scale: Mono | None = None, free_axes: tuple[str, ...] | None = None) -> Tensor:
        """``X'_k = sum_j mixing[j, k] X_j + scale * write[k] * branch`` on the stream ``stream`` (dims (n, *d)),
        repeated in every block. ``mixing`` (n, n) must come from an op with a `Primitive.mixing_bound` (`sinkhorn`)
        or be a fixed table plus a learned part (`offset`: near-identity, its step budgeted over depth), ``write`` has
        dims (n,), ``branch`` the stream's feature dims. ``scale=None`` lets the engine derive it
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
        tabled = producer is not None and producer.kind == "offset" and "table" in producer.attrs
        near_identity = bound is None and tabled
        if bound is None and not near_identity:
            raise DerivationError(
                f"hyper_residual {name}: mixing {mixing.name} lacks a product bound across depth, so constrain it "
                "with g.sinkhorn(logits, n, n, name) or torch_ops.sinkhorn(logits, eps=self.eps) "
                "with a writable float self.eps, or add a learned part to a fixed identity table "
                "(g.offset(..., table=..., table_value=eye(n)))")
        if near_identity and (why := _not_identity(producer, n)):
            raise DerivationError(f"hyper_residual {name}: mixing {mixing.name} adds fixed table "
                                  f"{producer.attrs['table']!r}, which {why}, so it is no near-identity skip and the "
                                  "mixing lacks a product bound across depth")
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
        if near_identity:
            # column sums free: a change of the mixing acts on the stream's mean in full (defect one)
            stated = (NEAR_IDENTITY_SKIP, ORTHOGONAL_BLOCK_DEVIATIONS, FORCING_ALONG_THE_MEAN,
                      MIXER_ROW_BOUND if _affine_of(producer.inputs[0], stream) else MIXER_STREAM_SENSITIVITY)
            return graph._op(HyperResidual.kind, (stream, mixing, write, branch), stream.dims, name, factor=scale,
                             free_axes=free_axes, stream=start.name, copy_axis=n, depth=depth, defect=ONE,
                             near_identity=True, mixing_port=BoundPort(1, mixing.source), mixing_bound=stated,
                             doubly_stochastic=False)
        return graph._op(HyperResidual.kind, (stream, mixing, write, branch), stream.dims, name, factor=scale,
                         free_axes=free_axes, stream=start.name, copy_axis=n, depth=depth, defect=bound.defect,
                         mixing_port=BoundPort(1, mixing.source), mixing_bound=bound.stated,
                         doubly_stochastic=bound.doubly_stochastic)

    def post_solve_premises(self, op, d, readers):
        """A near-identity mixing's learned part D, over the blocks, must stay O(1) at init: prod (I + D_l) is at most
        e^(L max ||D_l||) (HyperDepth.Dynamic.hyper_stack_dynamic's initial difference), and nothing bounds it once
        D's solved init scale times the depth grows (a sigmoid gate, a Sinkhorn matrix)."""
        from ..solve import refute_premise
        found = super().post_solve_premises(op, d, readers)
        if not op.attrs.get("near_identity"):
            return found
        learned = op.inputs[1].producer.inputs[0]
        over = d.forward[learned.name] + op.attrs["depth"]
        if over.le(ONE):
            return found
        return found + refute_premise(op, d, NEAR_IDENTITY_SKIP, (
            f"the learned part {learned.name} of its near-identity mixing is {d.forward[learned.name]} at init, "
            f"{over} over its {op.attrs['depth']} blocks, not O(1)", None))

    def deviation_depth(self, op, axis):
        """A near-identity mixing has no entry floor, so no consensus contraction (`STREAM_CONSENSUS`): the streams keep
        every block's added deviation along the stream axis (`DEVIATION_DELTA`'s reading) over the depth."""
        return op.attrs["depth"] if op.attrs.get("near_identity") and op.attrs[AXIS].name == axis else None

    def block_deviations_odd(self, op, graph):
        """A block adds its learned mixing part D's deviation on the incoming streams (which read none of its draws)
        and its write's on the branch: odd in its own draws where D is mean zero given the earlier blocks
        (`roles.write_means`) and the write times the branch is odd in one of its sign-symmetric draws."""
        from .. import roles
        from ..provenance import init_provenance, odd_sources
        block = roles.blocks(graph).get(Graph.stream_of(op.output).name)
        means = roles.write_means(graph, op)
        if not op.attrs.get("near_identity") or block is None or means is None:
            return False
        local, _ = roles.local_draws(graph, block)
        parity = init_provenance(graph).parity
        write, branch = op.inputs[2:]
        return (means.get(id(op.inputs[1].producer.inputs[0])) == roles.ZERO_MEAN
                and bool(local & set(odd_sources(parity[write.name], parity[branch.name]))))

    def mean_drift(self, op, fwd, change, factor, a):
        """At init the writes summed coherently over the depth relative to the stream (an upper bound whatever part of
        them is identical in every block); in training the stream's change relative to it."""
        from ..claims import HYPER_DEPTH_SUM_COHERENT
        stream, _, write, branch = op.inputs
        init = mono_max(HYPER_DEPTH_SUM_COHERENT.exponent(factor=factor, depth=op.attrs["depth"], write=fwd[write],
                                                          branch=fwd[branch], stream=fwd[stream]))
        moved = [v for v in change[op.output].values() if v is not None]
        return init, (mono_max(moved) - fwd[op.output] if moved else None)

    def own_stated(self, op, assumptions=None):
        consensus = () if op.attrs.get("near_identity") else (STREAM_CONSENSUS,)
        return self.assumes + consensus + op.attrs["mixing_bound"]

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

    def capture_inputs(self, op, laws, scales):
        exponents = [scales[op.inputs[0].name], self.capture_write_scale(op, scales)]
        return tuple((0, 3)[i] for i in leading_indices(exponents))

    # ----- theory --------------------------------------------------------------------------------------------------
    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centered gradients along the stream axis: the stream's M g is the whole gradient (the executed mixing's rows
        are not normalised, so a copy-constant cotangent reaches the streams unequally); the mixing's source-centered
        part <g_k, X_j - mean X> is first order in the streams' deviation, plus for a near-identity mixing the
        target-centered part; the write's is the output's centered part on the branch."""
        from .. import copies
        grads = rules.backward(op, xs, g, p, factor, a)
        cen = copies.centered(self, op, xs, grads, p, factor, a, sym)
        axis = op.inputs[0].dims[0].name
        if axis not in sym.out_axes:
            return grads, cen
        c, dev = sym.centered[axis], sym.devs[0][axis]
        count = total_size(op.inputs[0].dims[1:])
        common = rules.gradient_common(count, a)       # backward's reading of the same gradients: it states the premise
        cen[0][axis] = grads[0]
        if axis in sym.axes[1]:
            terms = [] if dev is None else list(
                COEFFICIENT_GRADIENT.exponent(grad=g, count=count, mean=dev + common, noise=dev, factor=ONE))
            if c is not None and op.attrs.get("near_identity"):
                # the target-centered <g_k - mean g, mean X>: a bounded mixing's producer reads that source-constant
                # cotangent itself (`alternating.copy_backward`); a near-identity table passes it
                terms += COEFFICIENT_GRADIENT.exponent(grad=c, count=count, mean=xs[0] + common, noise=xs[0],
                                                       factor=ONE)
            cen[1][axis] = mono_max(terms) if terms else None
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

    def dependence(self, op):
        # stream and branch: a sum of independent parts (FIXED_MIXING covers the mixing's dependence on the stream and
        # the writes across blocks, not a branch reading this block's stream through no fresh weight)
        return Dependence(((0, 3),), sum=True)

    def own_gains(self, op):
        # the branch written into the stream times its learned write weights
        return OwnGains(lambda xs, y, a: (a.one, None, None, a.mul(a.factor(op), xs[2], a.blocks(op))),
                        "its streams mix through learned weights, whose coefficient is not derived")

    def changes(self, op, d, z0, z1, dp, pz0):
        return ((d[1] and not z1[0]) or (not z0[1] and d[0])            # dM X1 + M0 dX
                or (d[2] and not z1[3]) or (not z0[2] and d[3]))        # dc b1 + c0 db

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(provenance.par_mul(xs[1], xs[0]), provenance.par_mul(xs[2], xs[3]))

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

    def defn(self, op):
        """One stream step: transport the old streams and add the scaled branch write."""
        n, *dims = op.output.dims
        source = term.feature(n, "/source", attr=("copy_axis", 0))
        target = term.feature(n, "/target", extent=source)
        features = term.features(dims)
        lead = term.leading(op.inputs[0])
        stream = term.Input((*lead, source, *features), 0)
        mixing = term.Input((*lead, source, target), 1)
        write = term.Input((*lead, target), 2)
        branch = term.Input(lead + features, 3)
        mixed = term.ein((*lead, target, *features), stream, mixing, name="streams")
        update = term.co("mul", write, branch)
        step = term.co("add", mixed, term.co("mul", term.Fac(), update))
        out = term.Fold(step.labels, step, stream, op.attrs["depth"], "depth")

        def execute(xs, w, ctx):
            from ..torch_ops import hyper_update
            return hyper_update(*xs, factor=ctx.factor(op))
        return term.Defn(out, execute)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        """The mixed streams sum_j M_jk X_j and the write scale c_k b as two weighted sums of second moments
        (`mix.mixed_stream`, `mix.STREAM_MOMENTS`: over the n sources into n targets, and over one source into the n
        targets), independent (the branch reads the stream through fresh weights), added."""
        from ..along import sum_rms, summand_cosines, summed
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
        mixed, mix_back, read = mixed_stream(sc, op, mixing, stream, n, n, features, 1.0)
        written, write_back, _ = mixed_stream(sc, op, write, branch, 1, n, features, ctx.factor(op))
        parts = [(mixed, mixed.rms ** 2), (written, written.rms ** 2)]

        along_parts = [(mixed.along, mixed.rms), (written.along, written.rms)]
        cosines = summand_cosines(along_parts)

        def backward(g):
            # each part is one summand of the output, along which g's radial share is (as `add`'s)
            d_mixing, d_stream = mix_back(summand_gradient(g, cosines[0]))
            d_write, d_branch = write_back(summand_gradient(g, cosines[1]))
            return d_stream, d_mixing, d_write, d_branch
        # a sum: gated where a part is, an atom at 0 only where both parts have one (`Add.first_step`)
        return StepRule(backward, rms=sum_rms(along_parts), kurt=sum_kurtosis(mixed, written),
                        uses=mix_uses(sc, parts), structured=True, mixed_values=read, along=summed(along_parts, n),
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


def _not_identity(op, n) -> str | None:
    """Why offset ``op``'s recorded table is not exactly eye(n) over the mixing's (n, n) (None: it is)."""
    table = op.attrs.get("table_value")
    if table is None or {"table_selection", "buffer"} & op.attrs.keys():
        return "records no fixed values"
    if n.base_size is None:
        return f"cannot be checked against {n.name}, whose extent is not recorded"
    import numpy as np
    table = np.asarray(table, dtype=float)
    while table.ndim > 2 and table.shape[0] == 1:
        table = table[0]                    # the executed layout's leading broadcast axes
    return None if np.array_equal(table, np.eye(n.base_size)) else f"is not the identity eye({n.base_size})"


def _affine_of(x: Tensor, stream: Tensor) -> bool:
    """``x`` is W rmsnorm(stream) + b up to fixed factors: a gain-free RMS norm over all of the stream's coordinates
    read by one linear map, then biases and fixed scales (`HyperDepth.Dynamic.projected_cost`)."""
    op = x.producer
    while op is not None and (op.kind == "bias" or (op.kind == "scale" and op.param is None)):
        op = op.inputs[0].producer
    if op is None or op.kind != "linear" or tuple(op.param.in_dims) != tuple(stream.dims):
        return False
    norm = op.inputs[0].producer
    if norm is None or norm.kind != "norm" or norm.inputs[0] is not stream or norm.param is not None:
        return False
    over, at = norm.attrs["over"], norm.attrs
    return (at["norm_kind"] == "rms" and over.groups == 1 and tuple(over.extents) == tuple(stream.dims)
            and not at.get("clamp") and "constant_gain" not in at)


def identity(n) -> list[list[float]]:
    """eye(n) at ``n``'s recorded extent, as an offset's table values."""
    return [[float(i == j) for j in range(n.base_size)] for i in range(n.base_size)]


def conformance_graph(scale: Mono | None = None, random_biases: bool = False, eps: float = 0.0,
                      streams: int | None = None, copied: bool = True, uniform_mixing: bool = False,
                      logit_scale: float | None = None, final: str = "rms", width: int | None = None,
                      reuse_mixing: bool = False, near_identity: bool = False) -> Graph:
    """The multi-stream residual conformance graph; exact column sums isolate the supported depth rule. ``streams``:
    n's exact extent (as a trace records it). ``copied``: the streams start as copies of one embedding, else as a
    graph input per stream. ``uniform_mixing``: the mixing's map zero-initialised (with eps 0, exactly uniform).
    ``logit_scale``: the mixing's logits times this fixed factor (mHC's alpha). ``final``: the collapse's norm kind.
    ``width``: the base size of the width dims. ``reuse_mixing``: a second update of the block by the same mixing.
    ``near_identity``: the mixing is the identity table plus the logits (hyper-connections), not their Sinkhorn
    (needs ``streams``)."""
    if near_identity and streams is None:
        raise ValueError("an identity table needs the streams' extent")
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
    B = (g.offset(logits, "B", table="identity", table_value=identity(n)) if near_identity
         else g.sinkhorn(logits, n, n, "B", eps=eps))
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
