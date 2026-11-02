"""Multi-stream residual update ``X'_k = sum_j M_jk X_j + scale * c_k b``."""
from __future__ import annotations

import math

from .. import provenance, rules
from ..assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE, GradientScale, Stated
from ..capture import factor_scale, join_scaled, leading_indices
from ..claims import (COEFFICIENT_GRADIENT, COLUMN_SUBSTOCHASTIC_TRANSPORT, FIXED_SUM_ANNIHILATION,
                      HYPER_DEPTH_BOUND, HYPER_STREAM_DEVIATION, RADIAL_STREAM_GRADIENT, WEIGHTED_SUM_COHERENT,
                      WEIGHTED_SUM_ORTHOGONAL)
from ..claims.core import gradient_of, read_under
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor, total_size
from ..lipschitz import OpBound, least
from .base import ALL, MixingBound, Primitive, mix, passes

FIXED_MIXING = Stated(
    "mixing independent of the writes",
    "the stream's depth upper bound takes the mixings as fixed and the blocks' writes "
    "orthogonal across blocks; the mixing depends on the stream through its coefficient projection (in mHC gated by "
    "alpha ~ 0.01 at init, so nearly constant), which correlates it with earlier writes")

STREAM_GRADIENT_INDEPENDENCE = Stated(
    "stream-gradient independence",
    "the branch's gradient sum_k c_k g_k over the streams is read with the output gradient independent of the write c "
    "at init (claims.WEIGHTED_SUM_ORTHOGONAL) and fully aligned with it in training (claims.WEIGHTED_SUM_COHERENT)")

RADIAL_STREAM = Stated(
    "radial stream gradient",
    "on a stream of linear updates (`Primitive.radial_terms`) read only through scale-invariant readers, or continuing "
    "from its final state into such streams (`copies.radial_streams`), the transported part <G_(l+1), M^T X_l> is minus "
    "every later write's term, over every update of the stream and of every continuation "
    "(claims.RADIAL_STREAM_GRADIENT: exact for exactly scale-invariant readers; a norm with eps > 0 is so only up to its "
    "relative eps, eps / mean square). That is the M-weighted sum over the streams; the mixing's copy-constant part "
    "sum_jk <g_k, mean X> differs from it by the source-centred part (kept as the rule's first-order term) and the "
    "column defect. Stated, not proved: each stream's <g_k, mean X> is read at that radial scale (the per-stream parts "
    "are not bounded separately), and the writes' terms add over depth independently at init and aligned in training "
    "(the init reading's L^-1/2 for a 1/L write); this replaces coefficient-gradient independence for the mixing's "
    "copy-constant part")


class HyperResidual(Primitive):
    kind = "hyper_residual"
    equivariant = True                      # permuting the streams permutes M's rows and columns and c with them
    first_step_excluded = (
        "the n streams are copies of one input at init, perfectly correlated along the stream axis, and the "
        "mixing and write matrices are activations computed by sinkhorn blocks: the independence the "
        "first-step rules read does not hold across the stream axis")
    stream_role = "update"
    assumes = (FIXED_MIXING, RADIAL_STREAM)

    claims = ("FIXED_SUM_ANNIHILATION", "COLUMN_SUBSTOCHASTIC_TRANSPORT", "HYPER_STREAM_DEVIATION",
              "HYPER_DEPTH_BOUND", "COEFFICIENT_GRADIENT", "WEIGHTED_SUM_COHERENT",
              "WEIGHTED_SUM_ORTHOGONAL", "RADIAL_STREAM_GRADIENT")   # changes: `rules._product_delta`

    builders = ("hyper_residual",)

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
            raise ValueError(
                f"hyper_residual {name}: growing stream axis {n.name} makes the sqrt(k) product bound one-sided, "
                "so its scale coefficient is undetermined")
        if len(mixing.dims) != 2 or any(d.size != n.size for d in mixing.dims):
            raise ValueError(f"hyper_residual {name}: the mixing must be ({n}, {n}), not {mixing.dims}")
        if len(write.dims) != 1 or write.dims[0].size != n.size:
            raise ValueError(f"hyper_residual {name}: the write vector must be ({n},), not {write.dims}")
        if branch.dims != stream.dims[1:]:
            raise ValueError(f"hyper_residual {name}: the branch's dims {branch.dims} must be the stream's features "
                             f"{stream.dims[1:]}")
        start = graph.stream_of(stream)
        depth = of(start.producer).stream_depth(start.producer)
        producer = mixing.producer
        bound = None if producer is None else of(producer).mixing_bound(producer, n.name, depth)
        if bound is None:
            raise ValueError(f"hyper_residual {name}: the mixing {mixing.name} must come from an op that bounds the "
                             "executed matrix as a stream mixing over its source axis (`Primitive.mixing_bound`, e.g. "
                             "sinkhorn): an unconstrained mixing's products grow geometrically in depth")
        from .. import copies
        copy_start = n.name in copies.exact_axes(graph).get(start.name, frozenset())
        write_producer = write.producer
        noncancelling_write = (write_producer is not None
                               and of(write_producer).noncancelling(write_producer))
        if not copy_start and not noncancelling_write:
            raise ValueError(
                f"hyper_residual {name}: the forward scale coefficient is undetermined because stream "
                f"{start.name} is not copy-constant along {n.name} and write {write.name} is not structurally "
                "non-cancelling")
        return graph._op(HyperResidual.kind, (stream, mixing, write, branch), stream.dims, name, factor=scale,
                         free_axes=free_axes, stream=start.name, depth=depth, defect=bound.defect,
                         mixing_bound=bound.stated, contracting=bound.contracting)

    def stated(self, op, assumptions=None):
        return self.assumes + (op.attrs["mixing_bound"],)

    def copy_flow(self, op, copies):
        """Identical streams stay identical when the mixing's columns sum to one and keep that if the
        write vector and the branch are also identical along the stream axis."""
        if op.attrs["defect"] is not None:
            return frozenset()
        out = {d.name for d in op.output.dims}
        keep = set(copies[0])
        for i in (2, 3):
            keep &= set(copies[i]) | (out - {d.name for d in op.inputs[i].dims})
        return frozenset(keep & out)

    def invariance(self, op, out, copies):
        """For identical streams the mixing's column sums are one whatever it is: the output does not depend on it (the
        mixing's gradient <g_k, x_j> is the same for every source j, which the fixed-sum projection removes)."""
        n = op.output.dims[0].name
        operands = [passes(out)] * (len(op.inputs) + (op.param is not None))
        if op.attrs["defect"] is None and n in copies[0]:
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
    def forward(self, op, xs, p, ctx):
        # the start transported by the mixings plus the writes summed over depth (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT),
        # which must stay within the stream's scale (claims.HYPER_DEPTH_BOUND)
        stream, _, write, branch = xs
        defect = op.attrs["defect"]
        if defect is not None and not (defect + op.attrs["depth"]).le(ONE):
            raise ValueError(
                f"hyper_residual {op.output.name}: the mixing {op.inputs[1].name}'s column sums fall short of one at scale "
                f"{defect}, which leaks the stream over {op.attrs['depth']} blocks: its depth transfer is undetermined")
        (gap,) = HYPER_DEPTH_BOUND.exponent(factor=ctx.factor(op), depth=op.attrs["depth"], write=write, branch=branch,
                                            stream=stream)
        ctx.require_le(gap, ONE,
                       f"writes of {op.output.name} summed over depth stay within the stream's scale at init")
        return [stream]

    def delta(self, op, xs, dxs, p, ctx):
        a = ctx.assumptions
        stream, mixing, write, branch = xs
        d_stream, d_mixing, d_write, d_branch = dxs
        k = ctx.factor(op)
        sources = rules.aligned_gain(op.inputs[0].dims[0].size, a.activation_alignment)   # sum_j dM_jk X_j
        through = [] if d_stream is None else COLUMN_SUBSTOCHASTIC_TRANSPORT.exponent(x=d_stream)
        if ctx.channel == rules.Channel.DEVIATION and ctx.deviation_axis == op.inputs[0].dims[0].name:
            # geometric memory (claims.HYPER_STREAM_DEVIATION): the contracted deviation, one block's write, and the
            # mixing's deviation on the stream's deviation and, through its column sums, on the mean (the forcing)
            writes = rules._product_delta(write, d_write, branch, d_branch, k)
            return through + writes + self._mixed(op, d_mixing, rules._keep(d_stream), [stream], sources)
        over_depth = rules.sum_gains(op.attrs["depth"], rules.depth_coherence(ctx.channel, rules.stream_depth_tied(op, a)))
        writes = [t for gain in over_depth for t in rules._product_delta(write, d_write, branch, d_branch, k + gain)]
        # a mixing change acts on the stream's deviation after the step (that of `copies` for a stream on a copy flow,
        # else the stream) and on its mean through the column sums
        deviation = None if d_mixing is None else ctx.deviation(op.inputs[0], op.inputs[0].dims[0].name)
        trained = rules._keep(stream, d_stream)
        mixes = [t + gain for gain in over_depth
                 for t in self._mixed(op, d_mixing, trained if deviation is None else deviation, trained, sources)]
        # the transport is by the mixing's init part, a fixed matrix rather than an independent mean-zero draw, so it
        # keeps the incoming channel; the mixing's own change is the grown map
        acted = rules.parameter_dx_terms(ctx, through, mixes, decorrelates=False)
        return rules._keep(*writes, *acted)

    @staticmethod
    def _mixed(op, d_mixing, deviations, means, sources):
        """sum_j dM_jk X_j = sum_j dM_jk (X_j - m) + (sum_j dM_jk) m (claims.FIXED_SUM_ANNIHILATION); the sums' part is
        eps-scaled (claims.HYPER_STREAM_DEVIATION) and absent for exact column sums."""
        if d_mixing is None:
            return []
        on_deviation = [t for dev in deviations
                        for t in FIXED_SUM_ANNIHILATION.exponent(change=d_mixing, deviation=dev)]
        defect = op.attrs["defect"]
        on_mean = [] if defect is None else [t for mean in means
                                             for t in HYPER_STREAM_DEVIATION.exponent(eps=defect, change=d_mixing,
                                                                                       mean=mean)]
        return [t + sources for t in on_deviation + on_mean]

    def radial_terms(self, op):
        # M^T X + s c (x) b: sum_k c_k <g_k, s b> (claims.RADIAL_STREAM_GRADIENT) summed over the depth
        # (`RADIAL_STREAM`, stated)
        return lambda xs, g, grads, factor, a: rules.radial_depth_sum(
            op, RADIAL_STREAM_GRADIENT.exponent(write=xs[2], write_grad=grads[2]), a)

    def mixing_bound(self, op, source, composition_depth=None):
        """Its transport's: the mixing's over the stream axis."""
        if source != op.inputs[0].dims[0].name:
            return None
        return MixingBound(op.attrs["mixing_bound"], op.attrs["defect"], op.attrs["contracting"])

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centered gradients along the stream axis: the stream's M g is the whole gradient (the executed mixing's rows
        are not normalised, so a copy-constant cotangent reaches the streams unequally); the mixing's source-centered
        part <g_k, X_j - mean X> is first order in the streams' deviation; the write's is the output's centered part
        on the branch. The attained reading (``sym.attained``) of a contracting mixing (`MixingBound.contracting`) leaves
        out what acts only through the mixing's row sums: the stream gets M's transport of the centered part, the mixing
        its doubly centered part <c_k, X_j - mean X>, second order. On a stream read only through scale-invariant
        readers (``sym.radial``) the mixing's copy-constant part <g_k, mean X> is radial (`RADIAL_STREAM`)."""
        from .. import copies
        grads = rules.backward(op, xs, g, p, factor, a)
        cen = copies.centered(self, op, xs, grads, p, factor, a, sym)
        axis = op.inputs[0].dims[0].name
        if axis not in sym.out_axes:
            return grads, cen
        c, dev = sym.centered[axis], sym.devs[0][axis]
        count = total_size(op.inputs[0].dims[1:])
        common = rules.gradient_common(count, a)       # backward's reading of the same gradients, under its regime
        net = sym.attained and op.attrs["contracting"]
        cen[0][axis] = (None if c is None else rules.backward(op, xs, c, p, factor, a)[0]) if net else grads[0]
        if axis in sym.axes[1]:
            def against(grad):
                return None if grad is None or dev is None else mono_max(
                    COEFFICIENT_GRADIENT.exponent(grad=grad, count=count, mean=dev + common, noise=dev, factor=ONE))
            first = against(g)
            cen[1][axis] = against(c) if net else first
            if sym.radial is not None:
                # minus the later writes' terms: every update's of this stream and of the streams it continues into
                terms = self.radial_terms(op)(xs, g, grads, factor, a) + list(sym.radial)
                grads[1] = mono_max(terms + ([] if first is None else [first]))
        if axis in sym.axes[2]:
            cen[2][axis] = None if c is None else mono_max(
                COEFFICIENT_GRADIENT.exponent(grad=c, count=count, mean=xs[3] + common, noise=xs[3], factor=factor))
        return grads, cen

    def backward(self, op, xs, g, p, factor, a):
        stream, mixing, write, branch = xs
        training = a.gradient_scale == GradientScale.TRAINING
        # the stream: M g, not expanded in the sum over streams (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT)
        with gradient_of(0):
            d_stream = mono_max(COLUMN_SUBSTOCHASTIC_TRANSPORT.exponent(x=g))
        # the mixing and the write: sums over the stream's feature coordinates (claims.COEFFICIENT_GRADIENT)
        count = total_size(op.inputs[0].dims[1:])
        common = rules.gradient_common(count, a)
        with gradient_of(1):
            read_under(COEFFICIENT_GRADIENT_INDEPENDENCE, over=count)
            d_mixing = mono_max(COEFFICIENT_GRADIENT.exponent(grad=g, count=count, mean=stream + common, noise=stream,
                                                              factor=ONE))
        with gradient_of(2):
            read_under(COEFFICIENT_GRADIENT_INDEPENDENCE, over=count)
            d_write = mono_max(COEFFICIENT_GRADIENT.exponent(grad=g, count=count, mean=branch + common, noise=branch,
                                                             factor=factor))
        # the branch: sum_k c_k g_k over the n streams, aligned in training, orthogonal at init
        streams = op.inputs[0].dims[0].size
        with gradient_of(3):
            read_under(STREAM_GRADIENT_INDEPENDENCE, over=streams)
            claim = WEIGHTED_SUM_COHERENT if training else WEIGHTED_SUM_ORTHOGONAL
            d_branch = mono_max(claim.exponent(size=streams, weight=write, x=g, factor=factor))
        return [d_stream, d_mixing, d_write, d_branch]

    # ----- structure -----------------------------------------------------------------------------------------------
    def carried(self, op):
        return (op.inputs[0], op.inputs[3])     # the stream's and the branch's feature coordinates

    def deferred_inputs(self, op):
        # the mixing acts only on the stream's deviation from its mean, which earlier blocks wrote: its block-local
        # parameters come after this block's write in the unrolled network
        return (1,)

    def own_through(self, op, ins, fwd, scales, ctx):
        stream, _, _, branch = ins
        written = None if branch is None else branch + ctx.factor(op) + fwd[op.inputs[2]]
        return mono_max([v for v in (stream, written) if v is not None])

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

    def demand(self, op, step, out):
        # out[..., k, :] = sum_j M[..., j, k] X[..., j, :] + scale c[..., k] b[..., :] (`torch_ops.hyper_update`): each
        # factor is read where the other is not an exact zero
        from .dependence import reduce_to, summed_product
        stream, mixing, write, branch = (step.nonzero(i) for i in range(4))
        lead = mixing.dim() - 2
        dm, ds = summed_product(out, mixing.reshape(*mixing.shape, *[1] * (stream.dim() - lead - 1)),
                                stream.unsqueeze(lead + 1), (lead,))
        laid_write = write.reshape(*write.shape, *[1] * (branch.dim() - lead))
        laid_branch = branch.unsqueeze(lead)
        dw = reduce_to(out & laid_branch, laid_write.shape).reshape(write.shape)
        db = reduce_to(out & laid_write, laid_branch.shape).squeeze(lead)
        return [ds.squeeze(lead + 1), dm.reshape(mixing.shape), dw, db], None

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # per slot X' = M^T X + c w b^T: ||M^T X||_F <= ||M||_F ||X||_F and ||w b^T||_F = ||w|| ||b||, each product
        # bilinear; an entry is at most max_k sum_j |M_jk| max |X| + |c| max |w| max |b|
        stream, mixing, write, branch = xs
        c = abs(ctx.factor(op))
        r = 1 / math.sqrt(stream.numel)
        column = least(mixing.size_in("l1"), write.numel * mixing.size_in("max"))
        return OpBound(("rms",) * 4,
                       (mixing.l2(), r * math.sqrt(mixing.numel) * stream.l2(),
                        c * r * math.sqrt(write.numel) * branch.l2(), c * r * math.sqrt(branch.numel) * write.l2()),
                       r * (mixing.l2() * stream.l2() + c * write.l2() * branch.l2()),
                       also={"max": column * stream.size_in("max") + c * write.size_in("max") * branch.size_in("max")})

    def run(self, op, xs, w, ctx):
        from ..torch_ops import hyper_update
        return hyper_update(*xs, factor=ctx.factor(op))

    def predict(self, op, xs, ctx):
        """Combine the mixed stream's moments with the independent write."""
        (rs, ps), _, (rc, pc), (rb, pb) = xs
        return mix((rs, ps), (ctx.factor(op) * rc * rb, pc * pb))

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
        from ..validate import ConformanceCase
        read = "first order in copy deviation"
        eps_width = ("eps (1e-6) read width-constant: its O(eps) terms set the bound and are "
                     "pre-asymptotic at these widths")
        eps = "first-step copy deficit"
        expected = tuple(((q, name), read) for q in ("grad", "param")
                         for name in ("A", "W_pre", "S_pre", "W_head_pre", "S_head_pre"))
        expected += tuple((("grad", name), eps_width) for name in ("xf", "head_pre"))
        expected += tuple((("delta", name), eps) for name in ("B", "W_res", "S_res"))
        # 32 positions x 3 seeds: S_res's gradient (a bias's, summed over the positions) resolves inside its interval
        return ConformanceCase(graph=conformance_graph, axes=("width", "depth"), optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}), ("ratios", (1, 2, 4, 8)),
                                       ("base_depth", {"stream": 2}), ("batch", 2), ("seq", 16), ("seeds", 3),
                                       ("init_independent_of", ())),
                               expected=expected)


def conformance_graph(scale: Mono | None = None, random_biases: bool = False, eps: float = 0.0) -> Graph:
    """The multi-stream residual conformance graph; exact column sums isolate the supported depth rule."""
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    X = g.stream(g.expand(x, (n, d), "copies"), "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)

    def gate(dims, name):
        return g.bias(g.linear(xh, dims, "W_" + name), "S_" + name, zero_init=not random_biases)

    A = g.act(gate((n,), "pre"), "sigmoid", name="A")
    C = g.act(gate((n,), "post"), "sigmoid", name="C")
    B = g.sinkhorn(gate((n, n), "res"), n, n, "B", eps=eps)
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    branch = g.linear(g.act(g.linear(h, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res", scale=scale)
    xf = g.norm(X, "xf", gain=False)
    pre = g.act(g.bias(g.linear(xf, (n,), "W_head_pre"), "S_head_pre", zero_init=not random_biases), "sigmoid", name="head_pre")
    y = g.norm(g.mix(pre, X, n, "collapse"), "ln_f")
    g.loss(g.linear(y, vocab, "head"))
    return g
