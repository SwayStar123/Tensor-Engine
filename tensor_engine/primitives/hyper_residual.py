"""hyper_residual: a multi-stream residual update X' = mix(M, X) + scale * c (x) b, repeated in every block.


The stream X has n parallel copies of the model's features (dims (n, *d)); each block mixes them with a
doubly-stochastic matrix M (n, n), indexed [source, target] as DeepSeek's mHC kernel does (X'_k = sum_j M_jk X_j), and
writes its branch b (dims *d) into every stream with a write vector c (n,), times the residual multiplier ``scale``.
M and c are activations computed by the block (mHC: a gated projection of the normalised stream through a Sinkhorn
projection and a sigmoid), so their changes are activation changes, not parameter updates. Uses: mHC (DeepSeek-V4,
V4.1), hyper-connections with a doubly-stochastic mixing, and any n-stream residual whose streams are mixed by a
Sinkhorn projection (the mixing must come from a doubly-stochastic op: `Primitive.doubly_stochastic`).

Theory, the residual's (`primitives.residual`) generalised:
* forward: a doubly-stochastic mixing is an l2 contraction closed under products that preserves the stream mean
  (claims.DOUBLY_STOCHASTIC_*), so the stream at a typical layer is its start plus the writes summed over depth
  through contractions: max(stream, factor + depth/2 + write + branch) (claims.HYPER_STREAM_FORWARD, two-sided for a
  positive write vector), and the stream must stay bounded over depth (claims.HYPER_DEPTH_BOUND), exactly the
  residual's constraint with the branch replaced by write x branch;
* change: the stream's accumulated change passes through the mixing (a contraction); each block adds its write's and
  branch's changes (dc b, c db, dc db) and its mixing's change applied to the stream (dM X, dM dX), summed over depth
  as the residual's branch changes are (channel-dependent coherence). A mixing's change keeps the row sums, so it
  annihilates equal streams and acts only on the stream's deviation from its mean over streams: for streams started
  as copies (`Primitive.copy_axes`) that is the writes summed over depth, not the stream
  (claims.HYPER_STREAM_DEVIATION);
* backward: to the stream M^T g (a contraction); to M and c a sum over the stream's feature coordinates
  (claims.COEFFICIENT_GRADIENT: CLT at init, aligned in training); to b sum_k c_k g_k over the streams
  (claims.WEIGHTED_SUM_*: aligned in training, orthogonal at init).
``scale=None`` lets the engine derive the residual multiplier (its depth exponent).
"""
from __future__ import annotations

from .. import provenance, rules
from ..assumptions import Coherence, GradientScale, Stated
from ..claims import (COEFFICIENT_GRADIENT, DOUBLY_STOCHASTIC_CONTRACTION, HYPER_DEPTH_BOUND, HYPER_STREAM_DEVIATION,
                      HYPER_STREAM_FORWARD, WEIGHTED_SUM_COHERENT, WEIGHTED_SUM_ORTHOGONAL)
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor, total_size
from .base import ALL, Primitive, mix, passes

FIXED_MIXING = Stated(
    "mixing independent of the writes",
    "the stream's depth reading (claims.HYPER_STREAM_FORWARD) takes the mixings as fixed and the blocks' writes "
    "orthogonal across blocks; the mixing depends on the stream through its coefficient projection (in mHC gated by "
    "alpha ~ 0.01 at init, so nearly constant), which correlates it with earlier writes")

STREAM_GRADIENT_INDEPENDENCE = Stated(
    "stream-gradient independence",
    "the mixing's and write's gradients (sums of g x over the stream's features) and the branch's (sum_k c_k g_k "
    "over the streams) are read with the output gradient independent of the vectors it multiplies at init and fully "
    "aligned in training (claims.COEFFICIENT_GRADIENT, claims.WEIGHTED_SUM_*)")

DISTINCT_STREAMS = Stated(
    "distinct streams",
    "the coefficient gradients (sums of g x_s over the features) are read as CLT sums at init for streams that differ. "
    "n identical copies of one vector (the embedding copied into n streams: the first block's input always; later blocks' "
    "while the static gate biases are zero and the dynamic gates, alpha ~ 0.01 in mHC, are small) give the read weights "
    "the same gradient <g, x> for every stream, and a mix that feeds a normalisation has g orthogonal to its input, so "
    "(sum_s A_s) <g, x> = 0: exactly zero in the first block, and smaller by n^-1/2 (and a constant of order alpha) in the "
    "later ones, as is the collapse weights' gradient (the streams of a later block differ by the writes, whose per-stream "
    "gates are r^-1/2 apart at init: derived by hand, limit r^-1 against the engine's r^-1/2, not by the engine). What the "
    "engine does derive is the exact part: the first block's read gate and mixing gate have an identically zero gradient "
    "(`onset.first_block_null`, from `expand` copies, a weighted read of copies being (sum A) x and the mixing of identical "
    "streams not depending on the mixing). The exponent is therefore an upper bound at that symmetric point and "
    "exact for generic streams (random static biases), where finite widths follow it (DeepSeek-V4 replica: slopes -1 at "
    "zero biases, -1/2 with random ones; tests/test_tp_primitives.py::"
    "test_identical_stream_copies_give_the_first_read_gate_no_gradient)")


def mix_streams(mixing, stream):
    """sum_j M_jk X_j: mixing (..., n, n) [source, target], stream (..., n, *d) -> (..., n, *d)."""
    lead = mixing.dim() - 2                 # the leading dims
    extra = stream.dim() - lead - 1         # the feature dims *d
    return (mixing.reshape(*mixing.shape, *([1] * extra)) * stream.unsqueeze(lead + 1)).sum(lead)


def write_streams(write, branch):
    """c_k b into every stream: write (..., n), branch (..., *d) -> (..., n, *d)."""
    lead = write.dim() - 1
    return write.reshape(*write.shape, *([1] * (branch.dim() - lead))) * branch.unsqueeze(lead)


def hyper_update(stream, mixing, write, branch, factor: float = 1.0):
    """X'_k = sum_j M_jk X_j + factor c_k b: stream (..., n, *d), mixing (..., n, n) [source, target], write (..., n),
    branch (..., *d), the leading dims shared."""
    return mix_streams(mixing, stream) + factor * write_streams(write, branch)


def hyper_residual(stream, mixing, write, branch):
    """torch-level multi-stream residual update (`hyper_update` with factor 1): X'_k = sum_j mixing[j, k] X_j +
    write[k] * branch, e.g. mHC's X' = B X + C^T F(A X) with mixing = sinkhorn(...) indexed [source, target]."""
    return hyper_update(stream, mixing, write, branch)


class HyperResidual(Primitive):
    kind = "hyper_residual"
    first_step_excluded = (
        "the n streams are copies of one input at init, perfectly correlated along the stream axis, and the "
        "mixing and write matrices are activations computed by sinkhorn blocks: the independence the "
        "first-step rules read does not hold across the stream axis")
    stream_role = "update"
    assumes = (FIXED_MIXING, STREAM_GRADIENT_INDEPENDENCE, DISTINCT_STREAMS)

    claims = ("DOUBLY_STOCHASTIC_CONTRACTION", "HYPER_STREAM_FORWARD", "HYPER_STREAM_DEVIATION", "HYPER_DEPTH_BOUND",
              "COEFFICIENT_GRADIENT", "WEIGHTED_SUM_COHERENT", "WEIGHTED_SUM_ORTHOGONAL")   # changes: `rules._product_delta`

    builders = ("hyper_residual",)

    @staticmethod
    def hyper_residual(graph: Graph, stream: Tensor, mixing: Tensor, write: Tensor, branch: Tensor, name: str,
                       scale: Mono | None = None, free_axes: tuple[str, ...] | None = None,
                       dilution: Mono | None = None) -> Tensor:
        """``X'_k = sum_j mixing[j, k] X_j + scale * write[k] * branch`` on the stream ``stream`` (dims (n, *d)),
        repeated in every block. ``mixing`` (n, n) must be produced by a doubly-stochastic op (`sinkhorn`), ``write``
        has dims (n,), ``branch`` the stream's feature dims. ``scale=None`` lets the engine derive it (varying only
        along ``free_axes``). ``dilution``: K, where K^-1/2 is the relative size of the direction the blocks'
        updates share (default: the graph's ``depth_dilution``)."""
        from . import of
        if not stream.dims:
            raise ValueError(f"hyper_residual {name}: the stream needs a leading stream dim")
        n = stream.dims[0]
        if len(mixing.dims) != 2 or any(d.size != n.size for d in mixing.dims):
            raise ValueError(f"hyper_residual {name}: the mixing must be ({n}, {n}), not {mixing.dims}")
        if len(write.dims) != 1 or write.dims[0].size != n.size:
            raise ValueError(f"hyper_residual {name}: the write vector must be ({n},), not {write.dims}")
        if branch.dims != stream.dims[1:]:
            raise ValueError(f"hyper_residual {name}: the branch's dims {branch.dims} must be the stream's features "
                             f"{stream.dims[1:]}")
        producer = mixing.producer
        if producer is None or not getattr(of(producer), "doubly_stochastic", False):
            raise ValueError(f"hyper_residual {name}: the mixing {mixing.name} must come from a doubly-stochastic op "
                             "(e.g. sinkhorn): only then is the stream bounded over depth (an unconstrained mixing's "
                             "products grow geometrically in depth, not as a power law)")
        start = graph.stream_of(stream)
        # streams started as copies of one vector (the start's input broadcast into the stream dim) deviate from
        # their mean only through the writes (claims.HYPER_STREAM_DEVIATION)
        initial = start.producer.inputs[0]
        copies = initial.producer is not None and 0 in of(initial.producer).copy_axes(initial.producer)
        return graph._op(HyperResidual.kind, (stream, mixing, write, branch), stream.dims, name, factor=scale,
                         free_axes=free_axes, stream=start.name, depth=of(start.producer).stream_depth(start.producer),
                         dilution=graph.depth_dilution if dilution is None else dilution, copies=copies)

    def copy_flow(self, op, copies):
        """Identical streams stay identical under a doubly-stochastic mixing (every column sums to one) and keep that if the
        write vector and the branch are also identical along the stream axis."""
        out = {d.name for d in op.output.dims}
        keep = set(copies[0])
        for i in (2, 3):
            keep &= set(copies[i]) | (out - {d.name for d in op.inputs[i].dims})
        return frozenset(keep & out)

    def invariance(self, op, out, copies):
        """For identical streams the mixing's column sums are one whatever it is: the output does not depend on it (the
        mixing's gradient <g_k, x_j> is the same for every source j, which the doubly-stochastic projection removes)."""
        n = op.output.dims[0].name
        operands = [passes(out)] * (len(op.inputs) + (op.param is not None))
        if n in copies[0]:
            operands[1] = ALL
        return operands

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        # the start through products of doubly-stochastic mixings plus the writes summed over depth
        # (claims.HYPER_STREAM_FORWARD); the stream at a typical layer must not be dominated by the writes
        stream, _, write, branch = xs
        k, depth = ctx.factor(op), op.attrs["depth"]
        kept, _ = HYPER_STREAM_FORWARD.exponent(stream=stream, factor=k, depth=depth, write=write, branch=branch)
        (gap,) = HYPER_DEPTH_BOUND.exponent(factor=k, depth=depth, write=write, branch=branch, stream=stream)
        ctx.require_le(gap, ONE,
                       f"writes of {op.output.name} summed over depth stay within the stream's scale at init")
        return [kept]

    def delta(self, op, xs, dxs, p, ctx):
        # The stream's accumulated change passes through the mixing (a contraction); each block's own changes (its
        # write and branch, its mixing applied to the stream) are summed over the L blocks as the residual's branch
        # changes are: coherent in the "shared" channel, diluted / random sums otherwise (noise channels: random).
        a = ctx.assumptions
        stream, mixing, write, branch = xs
        d_stream, d_mixing, d_write, d_branch = dxs
        how = {rules.Channel.SHARED: a.depth_alignment, rules.Channel.LOCAL: a.local_depth_alignment,
               rules.Channel.PROP: Coherence.INDEPENDENT}.get(ctx.channel, Coherence.INDEPENDENT)
        over_depth = rules.sum_gains(op.attrs["depth"], how, op.attrs.get("dilution", ONE))
        k, depth = ctx.factor(op), op.attrs["depth"]
        sources = rules.aligned_gain(op.inputs[0].dims[0].size, a.activation_alignment)   # sum_j dM_jk X_j
        through = [] if d_stream is None else DOUBLY_STOCHASTIC_CONTRACTION.exponent(x=d_stream)
        writes = [t for gain in over_depth for t in rules._product_delta(write, d_write, branch, d_branch, k + gain)]
        # a mixing's change annihilates equal streams: it acts on the stream's deviation from its mean over streams,
        # the writes summed over depth for streams started as copies, else also the start
        # (claims.HYPER_STREAM_DEVIATION); dM dX: the change's own deviation, at most dX
        deviation = rules._present(HYPER_STREAM_DEVIATION, start=None if op.attrs.get("copies") else stream,
                                   factor=k, depth=depth, write=write, branch=branch)
        mixes = [t for gain in over_depth for dev in deviation
                 for t in rules._product_delta(None, d_mixing, dev, d_stream, gain + sources)]
        return rules._keep(*through, *writes, *mixes)

    def backward(self, op, xs, g, p, factor, a):
        stream, mixing, write, branch = xs
        training = a.gradient_scale == GradientScale.TRAINING
        # the stream: M^T g, a contraction (claims.DOUBLY_STOCHASTIC_CONTRACTION)
        d_stream = mono_max(DOUBLY_STOCHASTIC_CONTRACTION.exponent(x=g))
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
    def position_lengths(self, op, inputs, ctx):
        from .base import broadcast_positions
        return broadcast_positions(op, inputs, ctx)

    def run(self, op, xs, w, ctx):
        return hyper_update(*xs, factor=ctx.factor(op))

    def predict(self, op, xs, ctx):
        """The mixed stream keeps the stream's moments (exactly for copies, which a doubly-stochastic mixing
        preserves; a contraction otherwise), plus the write (independent)."""
        (rs, ps), _, (rc, pc), (rb, pb) = xs
        return mix((rs, ps), (ctx.factor(op) * rc * rb, pc * pb))

    # ----- the infinite-width limit ----------------------------------------------------------------------------------
    def limit(self, op, model, xs, layer, name):
        """The mixed stream (bilinear in the mixing and the stream, summed over the n streams: a fixed dim) plus the
        residual multiplier times the write (bilinear in the write vector and the branch, broadcast over the features:
        its backward sums over the growing features, which the tape counts)."""
        stream, mixing, write, branch = xs
        axes = model.act_axes(op.output)
        tape = model.tape
        mixed = tape.bilinear(mix_streams, mixing, stream, axes)
        written = tape.bilinear(write_streams, write, branch, axes)
        return tape.add(mixed, tape.scale(written, model.factor(op)), name)

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        return (hyper_residual,)

    def trace(self, builder, node, args):
        from ..frontend import Value
        stream, mixing, write, branch = args[:4]
        y = builder.g.hyper_residual(stream.tensor, mixing.tensor, write.tensor, branch.tensor, node.name, scale=ONE)
        return Value(y, list(stream.axes))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import ConformanceCase
        read = ("upper bound not attained: the read weights mix near-copy streams into a scale-invariant norm, so the "
                "output gradient is orthogonal to the read and <g, X_j> sees only the streams' deviation from it "
                "(claims.COEFFICIENT_GRADIENT's reading takes the whole stream)")
        mixing = ("upper bound not attained: Sinkhorn's backward annihilates the column-constant part of the mixing's "
                  "gradient <g_k, X_j>, which is all of it for copies: only the streams' deviation survives")
        eps = ("Adam's eps follows the engine's (upper-bound) gradient scale of the mixing projection, whose actual "
               "gradient is smaller (see the mixing's gradient), so eps damps its first step; Muon has no eps")
        expected = tuple(((q, name), read) for q in ("grad", "param")
                         for name in ("A", "W_pre", "S_pre", "head_pre", "W_head_pre", "S_head_pre", "xf"))
        expected += tuple(((q, name), mixing) for q in ("grad", "param") for name in ("B", "W_res", "S_res", "xh"))
        expected += tuple((("delta", name), eps) for name in ("B", "W_res", "S_res"))
        return ConformanceCase(graph=conformance_graph, axes=("width", "depth"), optimizers=("adam", "muon"),
                               kwargs=(("base", {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}), ("ratios", (1, 2, 4, 8)),
                                       ("base_depth", {"stream": 2}), ("batch", 2), ("seq", 4), ("seeds", 3),
                                       ("gradient_scale", "init"), ("init_independent_of", ())),
                               expected=expected)


def conformance_graph(scale: Mono | None = None, random_biases: bool = False) -> Graph:
    """``random_biases``: draw the static gate biases at random instead of zero. At zero the n streams stay copies of one
    vector (every gate then reads and writes them alike), a symmetric point at which the read / mix gates' gradients vanish
    exactly to leading order; random biases make the streams generic. An mHC stack: the embedding copied into n streams; per block a read vector A = sigmoid, a write vector
    C = sigmoid and a Sinkhorn mixing B, each from a learned projection of the normalised stream plus a static bias;
    the branch is an MLP of norm(A X); X' = B X + scale C (x) branch. The streams are collapsed by a sigmoid-weighted
    mix, normalised and read out."""
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    X = g.stream(g.expand(x, (n, d), "copies"), "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)

    def gate(dims, name):
        return g.bias(g.linear(xh, dims, "W_" + name), "S_" + name, zero_init=not random_biases)

    A = g.act(gate((n,), "pre"), "sigmoid", name="A")
    C = g.act(gate((n,), "post"), "sigmoid", name="C")
    B = g.sinkhorn(gate((n, n), "res"), n, n, "B")
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    branch = g.linear(g.act(g.linear(h, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res", scale=scale)
    xf = g.norm(X, "xf", gain=False)
    pre = g.act(g.bias(g.linear(xf, (n,), "W_head_pre"), "S_head_pre", zero_init=not random_biases), "sigmoid", name="head_pre")
    y = g.norm(g.mix(pre, X, n, "collapse"), "ln_f")
    g.loss(g.linear(y, vocab, "head"))
    return g
