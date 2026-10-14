"""hyper_residual: a multi-stream residual update X'_k = sum_j M_jk X_j + scale * c_k b, repeated in every block.

The stream X has n parallel copies of the model's features (dims (n, *d), n fixed); each block mixes them with M (n, n),
indexed [source, target] as DeepSeek's mHC kernel does, and writes its branch b (dims *d) into every stream with a
write vector c (n,), times the residual multiplier ``scale``. M and c are activations computed by the block (mHC: a
gated projection of the normalised stream through a Sinkhorn projection and a sigmoid). The mixing's producer states
how the executed matrix acts (`Primitive.mixing_bound`, the finite eps-final Sinkhorn: column sums 1 - eta_k <= 1, no
row control, an entry floor).

Theory, the residual's (`primitives.residual`) generalised:
* forward and backward: column sums at most one transport the stream (max over streams) and its gradient (sum over
  streams) without expanding them at every layer (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT), so the stream is its start
  plus the writes summed over depth, bounded by claims.HYPER_DEPTH_BOUND;
* change: the stream's change passes through the mixing; each block adds its write's and branch's changes and its
  mixing's change applied to the stream, summed over depth (`rules.depth_coherence`). A change of exactly
  column-stochastic weights acts on the stream's deviation from copies only (claims.FIXED_SUM_ANNIHILATION);
* deviation from copies (`copies`, `Channel.DEVIATION`): the entry floor contracts it geometrically, so it is one
  block's write and, for column sums that vary (eps > 0), the mixing's deviation times the stream (the
  mean-to-difference forcing), not a sum over depth (claims.HYPER_STREAM_DEVIATION);
* gradients of M and c: sums over the stream's feature coordinates (claims.COEFFICIENT_GRADIENT); of b:
  sum_k c_k g_k over the streams (claims.WEIGHTED_SUM_*).
``scale=None`` lets the engine derive the residual multiplier (its depth exponent).
"""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import DEPTH_COHERENCE, Coherence, GradientScale, Stated
from ..claims import (COEFFICIENT_GRADIENT, COLUMN_SUBSTOCHASTIC_TRANSPORT, FIXED_SUM_ANNIHILATION,
                      HYPER_DEPTH_BOUND, HYPER_STREAM_DEVIATION, WEIGHTED_SUM_COHERENT, WEIGHTED_SUM_ORTHOGONAL)
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor, total_size
from .base import ALL, Primitive, mix, passes

FIXED_MIXING = Stated(
    "mixing independent of the writes",
    "the stream's depth upper bound takes the mixings as fixed and the blocks' writes "
    "orthogonal across blocks; the mixing depends on the stream through its coefficient projection (in mHC gated by "
    "alpha ~ 0.01 at init, so nearly constant), which correlates it with earlier writes")

STREAM_GRADIENT_INDEPENDENCE = Stated(
    "stream-gradient independence",
    "the mixing's and write's gradients (sums of g x over the stream's features) and the branch's (sum_k c_k g_k "
    "over the streams) are read with the output gradient independent of the vectors it multiplies at init and fully "
    "aligned in training (claims.COEFFICIENT_GRADIENT, claims.WEIGHTED_SUM_*)")


class HyperResidual(Primitive):
    kind = "hyper_residual"
    equivariant = True                      # permuting the streams permutes M's rows and columns and c with them
    first_step_excluded = (
        "the n streams are copies of one input at init, perfectly correlated along the stream axis, and the "
        "mixing and write matrices are activations computed by sinkhorn blocks: the independence the "
        "first-step rules read does not hold across the stream axis")
    stream_role = "update"
    assumes = (FIXED_MIXING, STREAM_GRADIENT_INDEPENDENCE)

    claims = ("FIXED_SUM_ANNIHILATION", "COLUMN_SUBSTOCHASTIC_TRANSPORT", "HYPER_STREAM_DEVIATION",
              "HYPER_DEPTH_BOUND", "COEFFICIENT_GRADIENT", "WEIGHTED_SUM_COHERENT",
              "WEIGHTED_SUM_ORTHOGONAL")   # changes: `rules._product_delta`

    builders = ("hyper_residual",)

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
        producer = mixing.producer
        bound = None if producer is None else of(producer).mixing_bound(producer, n.name)
        if bound is None:
            raise ValueError(f"hyper_residual {name}: the mixing {mixing.name} must come from an op that bounds the "
                             "executed matrix as a stream mixing over its source axis (`Primitive.mixing_bound`, e.g. "
                             "sinkhorn): an unconstrained mixing's products grow geometrically in depth")
        start = graph.stream_of(stream)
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
        depth = of(start.producer).stream_depth(start.producer)
        return graph._op(HyperResidual.kind, (stream, mixing, write, branch), stream.dims, name, factor=scale,
                         free_axes=free_axes, stream=start.name, depth=depth, defect=bound.defect,
                         mixing_bound=bound.stated, mixing_deviation=bound.deviation)

    def stated(self, op, assumptions=None):
        depth = (DEPTH_COHERENCE,) if rules.sum_grows(op.attrs["depth"]) else ()
        return self.assumes + (op.attrs["mixing_bound"],) + depth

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
            if not op.attrs["mixing_deviation"]:
                raise ValueError(f"hyper_residual {op.output.name}: positive-epsilon mixing has no proved quantitative entry "
                                 "floor, so its deviation and geometric memory are undetermined")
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
        return rules._keep(*through, *writes, *mixes)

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

    def copy_backward(self, op, xs, g, p, factor, a, sym):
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
        common = -rules._effective_count(count, Coherence.ALIGNED if a.gradient_scale == GradientScale.TRAINING
                                         else Coherence.INDEPENDENT) / 2
        cen[0][axis] = grads[0]
        if axis in sym.axes[1]:
            cen[1][axis] = None if dev is None else mono_max(
                COEFFICIENT_GRADIENT.exponent(grad=g, count=count, mean=dev + common, noise=dev, factor=ONE))
        if axis in sym.axes[2]:
            cen[2][axis] = None if c is None else mono_max(
                COEFFICIENT_GRADIENT.exponent(grad=c, count=count, mean=xs[3] + common, noise=xs[3], factor=factor))
        return grads, cen

    def backward(self, op, xs, g, p, factor, a):
        stream, mixing, write, branch = xs
        training = a.gradient_scale == GradientScale.TRAINING
        # the stream: M g, not expanded in the sum over streams (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT)
        d_stream = mono_max(COLUMN_SUBSTOCHASTIC_TRANSPORT.exponent(x=g))
        # the mixing and the write: sums over the stream's feature coordinates (claims.COEFFICIENT_GRADIENT)
        count = total_size(op.inputs[0].dims[1:])
        common = -rules._effective_count(count, Coherence.ALIGNED if training else Coherence.INDEPENDENT) / 2
        d_mixing = mono_max(COEFFICIENT_GRADIENT.exponent(grad=g, count=count, mean=stream + common, noise=stream,
                                                          factor=ONE))
        d_write = mono_max(COEFFICIENT_GRADIENT.exponent(grad=g, count=count, mean=branch + common, noise=branch,
                                                         factor=factor))
        # the branch: sum_k c_k g_k over the n streams, aligned in training, orthogonal at init
        claim = WEIGHTED_SUM_COHERENT if training else WEIGHTED_SUM_ORTHOGONAL
        d_branch = mono_max(claim.exponent(size=op.inputs[0].dims[0].size, weight=write, x=g, factor=factor))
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

    # ----- execution -----------------------------------------------------------------------------------------------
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
        axes = model.act_axes(op.output.dims)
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
        eps_width = ("eps (1e-6) read width-constant (`sinkhorn.EPS_SCALE`): its O(eps) terms set the bound and are "
                     "pre-asymptotic at these widths")
        mixing = ("second order in copy deviation, measured at near-unit Sinkhorn rows (1e-17 at these near-zero "
                  "logits) and negligible eps; the bound keeps both: " + eps_width)
        raw = "raw Sinkhorn-gradient upper bound"
        eps = "first-step copy deficit"
        expected = tuple(((q, name), read) for q in ("grad", "param")
                         for name in ("A", "W_pre", "S_pre", "W_head_pre", "S_head_pre"))
        expected += tuple(((q, name), mixing) for q in ("grad", "param") for name in ("W_res", "S_res"))
        expected += tuple((("grad", name), eps_width) for name in ("xf", "head_pre"))
        expected += ((("grad", "B"), raw),)
        expected += tuple((("delta", name), eps) for name in ("B", "W_res", "S_res"))
        return ConformanceCase(graph=conformance_graph, axes=("width", "depth"), optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}), ("ratios", (1, 2, 4, 8)),
                                       ("base_depth", {"stream": 2}), ("batch", 2), ("seq", 4), ("seeds", 3),
                                       ("gradient_scale", "init"), ("init_independent_of", ())),
                               expected=expected)


def conformance_graph(scale: Mono | None = None, random_biases: bool = False, eps: float = 0.0,
                      eps_scale: Mono | None = None) -> Graph:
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
    B = g.sinkhorn(gate((n, n), "res"), n, n, "B", eps=eps, eps_scale=eps_scale)
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    branch = g.linear(g.act(g.linear(h, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res", scale=scale)
    xf = g.norm(X, "xf", gain=False)
    pre = g.act(g.bias(g.linear(xf, (n,), "W_head_pre"), "S_head_pre", zero_init=not random_biases), "sigmoid", name="head_pre")
    y = g.norm(g.mix(pre, X, n, "collapse"), "ln_f")
    g.loss(g.linear(y, vocab, "head"))
    return g
