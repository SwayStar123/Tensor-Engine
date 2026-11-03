"""depth_read: a learned softmax mixture over the entries of a depth stack (Block Attention Residuals, AttnRes).


    h = sum_s alpha_s v_s,   alpha_s = softmax_s(w . RMSNorm(v_s))

over the sources v_s: the stack's entries (`depth_stack`: an embedding and the completed blocks' sums) and optionally
the current block's partial sum (``partial``, one more source), with a learned pseudo-query w over the feature dims
(the op's parameter; zero-initialised by default, as AttnRes requires). Keys are the sources RMS-normalised (so a
large source cannot dominate the weights), values the raw sources. With n = the stack's depth sources:

* forward: at a zero query the weights are exactly 1/n (claims.depthmix_uniform_weights), so a read is the mean of its
  sources, n^-1/2 of their scale for pairwise-uncorrelated sources (claims.depthmix_mean; stated: `UNCORRELATED`).
  A random query makes the weights depend on the sources: then the convex bound, the sources' scale
  (claims.depthmix_convex_bound), with logits O(1) required.
* change: sum_s alpha_s dv_s + sum_s dalpha_s v_s. Over the stack's entries the first is the change of the stack's
  uniform mixture, the stack's change (summed over the blocks with each channel's depth coherence where the entries are
  written, `depth_push`; spread weights change it by a constant, claims.depthmix_spread_weights); the partial sum adds
  its change times its weight 1/n. The second is the weights' change from the logits' change dl (the query's update on
  the unit keys, as a readout: `QUERY_UPDATE`; and its init and grown parts on a changed key, at most unit, routed as
  maps acting on a change, `rules.parameter_dx_terms`): dalpha ~ dl / n (claims.depthmix_spread_weights), summed over the
  sources with the activation alignment (as attention's learned weights). The logits' change must be O(1).
* backward: each source gets its weight times the read's gradient (1/n); a stack entry is read by every later read,
  so the gradient a read sends to the stack sums over its copies in later blocks (`solve._repeated_reads`). The path
  through the logits carries the logits' scale (O(1) or smaller: w and its updates act on the unit keys with the
  logit-change bound), times alpha_s (g . (v_s - h)) of the value path's size, so it never exceeds the value path and
  is left out.
* the query's gradient: sum_s alpha_s (g . (v_s - h)) u_s, the softmax mixture's derivative: a sum over the features
  (g . v_s) and over the n sources of terms of weight 1/n (coherent in training, independent at init).
"""
from __future__ import annotations

import functools
import math

from .. import provenance, rules
from ..assumptions import NORM_EPS_DOMINANCE, TRAINED_GAIN_READING, Coherence, Stated
from ..capture import join_scaled, leading_indices
from ..claims import DEPTHMIX_CONVEX_BOUND, DEPTHMIX_MEAN, DEPTHMIX_SPREAD_WEIGHTS, DEPTHMIX_UNIFORM_WEIGHTS
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, extent, normaliser
from .base import Accumulation, Dependence, Primitive, Sums, backward_sum, gradient_formed, product_sum, weight_gradient
from .depth_stack import DepthStack, _count_key, stack_depth, stack_start

UNCORRELATED = Stated(
    "uncorrelated depth sources",
    "at init the sources a depth read mixes are pairwise uncorrelated: each block's sum ends in its own block's "
    "independently initialised zero-mean random map and the stack's first entry (an embedding) is independent of them, "
    "so their cross moments vanish (claims.depthmix_mean reads the mean of n of them as n^-1/2 of their scale). A "
    "source not written by an independent random map (a zero-initialised last map, a shared component) makes the mean "
    "larger, up to the sources' scale (the convex bound)")

QUERY_UPDATE = Stated(
    "query update as a readout",
    "the pseudo-query's update acts on every source's unit key as a readout's update acts on its input (the update "
    "structure's gain over the features, `rules.update_gains`), so the logits change by mu plus the predicted "
    "diluted action, including its independent fluctuation term")


KEY_EPS = 1e-12             # the keys' RMS normalisation (`source_keys`)


def sources(op) -> Mono:
    """How the number of sources of a read grows: its stack's depth (the in-block partial sum adds one)."""
    return stack_depth(op.inputs[0])


def _partial(op) -> bool:
    return len(op.inputs) == 2


class DepthRead(Primitive):
    kind = "depth_read"
    first_step_excluded = (
        "a softmax mixture over the depth stack's entries, an axis the first-step `Stat` does not carry (see "
        "depth_stack), with a zero-initialised pseudo-query")
    assumes = (UNCORRELATED, QUERY_UPDATE, NORM_EPS_DOMINANCE)       # the keys are RMS-normalised sources

    claims = ("DEPTHMIX_UNIFORM_WEIGHTS", "DEPTHMIX_MEAN", "DEPTHMIX_SPREAD_WEIGHTS", "DEPTHMIX_CONVEX_BOUND")

    builders = ("depth_read",)

    sums = Sums.DECLARED

    def sum_rule(self, op, d):
        """Per source the key's mean square over the features (aligned) and its logit w . u over them (a trainable
        query read aligned, `QUERY_UPDATE`; else CLT); over the n sources the softmax's denominator (positive,
        aligned) and the mixture sum_s alpha_s v_s (`product_sum`: weights 1/n, on `UNCORRELATED` sources for a zero
        query, the convex bound for a random one). Backward (`backward_sum`): the mixing weights' g . v_s over the
        features, sum_s alpha_s dalpha_s over the sources, each key's radial projection over the features; the query's
        gradient over its uses times the sources (`weight_gradient`). The stack's gradient over its later reads is
        `DepthPush`'s."""
        n, features = sources(op), op.output.size
        aligned = rules.aligned_gain(features, Coherence.ALIGNED)
        logits = (Accumulation("logits", features, aligned, (TRAINED_GAIN_READING,)) if op.param.trainable else
                  Accumulation("logits", features, rules.init_gain(features)))
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=n)
        term = weight + mono_max([d.trained(t.name) for t in op.inputs])
        uncorrelated = (UNCORRELATED,) if d.scales[op.param.name].sigma is None else ()
        sums = (Accumulation("key mean square", features, aligned), logits,
                Accumulation("denominator", n, rules.aligned_gain(n, Coherence.ALIGNED)),
                product_sum("mixture", n, term, op, d, uncorrelated))
        inputs = any(gradient_formed(op, d, i) for i in range(len(op.inputs)))
        if d.grad.get(op.output.name) is not None and (inputs or op.param.trainable):
            sums += (backward_sum("mixing-weight gradient", features, d), backward_sum("weighted gradient", n, d))
        if inputs:
            sums += (backward_sum("key radial gradient", features, d),)
        if op.param.trainable:
            sums += (weight_gradient(op, d, op.attrs["positions"], within=n),)
        return sums

    def stated(self, op, assumptions=None):
        """Conditions behind depth mixing and the query update's action on tested keys."""
        update = (() if assumptions is None else rules.tested_use_stated(
            rules.param_structure(op, assumptions), op.attrs.get("positions", ONE), op.output.size))
        return self.assumes + update

    def eps_moment(self, op, ins):
        return functools.reduce(Mono.min, ins) * 2      # each source's keys divide by sqrt(ms + eps): the smallest

    @staticmethod
    def depth_read(graph: Graph, stack: Tensor, name: str, partial: Tensor | None = None, query: str | None = None,
                   zero_init: bool = True, positions: Mono | None = None, uses: Mono | None = None) -> Tensor:
        """A learned softmax mixture over the entries of the depth ``stack`` (and the in-block ``partial`` sum, one more
        source). ``query``: the pseudo-query's parameter name (default ``name``); ``zero_init``: start it at zero
        (exactly uniform weights at init, as AttnRes requires). ``positions``: P_eff of the query's gradient (default:
        the graph's ``positions``). ``uses`` is its hard per-step outer-product count (default: the graph's)."""
        try:
            start = stack_start(stack)
        except ValueError as error:
            raise ValueError(f"{name}: depth_read needs a depth stack (graph.depth_stack), not {stack.name}") from error
        if start.kind != DepthStack.kind:
            raise ValueError(f"{name}: depth_read needs a depth stack (graph.depth_stack), not {stack.name}")
        if partial is not None:
            graph._same(stack, partial)
        p = graph._param(query or name, stack.dims, zero_init=zero_init)
        inputs = (stack,) if partial is None else (stack, partial)
        return graph._op(DepthRead.kind, inputs, stack.dims, name, param=p,
                         positions=graph.positions if positions is None else positions,
                         uses=graph._parameter_uses(stack, stack.dims, uses, name))

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])  # a mixture of the stack's sources

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    # ----- theory ----------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        n = sources(op)
        partial = xs[1] if _partial(op) else None
        if p.sigma is None:
            # a zero query: exactly uniform weights (claims.depthmix_uniform_weights), the mean of uncorrelated sources;
            # of sources that meet (`rules.average_coherence`), bounded by them (claims.depthmix_convex_bound)
            if rules.average_coherence(op, ctx.assumptions, Coherence.INDEPENDENT) == Coherence.INDEPENDENT:
                return rules._present(DEPTHMIX_MEAN, x=xs[0], sources=n, p=partial)
        else:
            # a random query: its logits sum over the features (CLT) and must be O(1); the weights then depend on the
            # sources, so the read is bounded by its sources (claims.depthmix_convex_bound)
            ctx.require_le(p.sigma + rules.init_gain(op.output.size), ONE,
                           f"{op.output.name}: the mixture's logits are O(1) at init")
        return [t for x in xs for t in DEPTHMIX_CONVEX_BOUND.exponent(x=x)]

    def delta(self, op, xs, dxs, p, ctx):
        a = ctx.assumptions
        n = sources(op)
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=n)
        terms = []
        if dxs[0] is not None:          # sum_s alpha_s dv_s over the entries: the stack's (uniform mixture's) change
            terms.append(dxs[0])
        if _partial(op) and dxs[1] is not None:
            terms.append(dxs[1] + weight)            # the partial sum's weight times its change

        def read(dls):          # sum_s dalpha_s v_s for each logit change; every one must be O(1)
            out = []
            for dl in dls:
                ctx.require_le(dl, ONE, f"{op.output.name}: the mixture's logits change by O(1) per step")
                (dw,) = DEPTHMIX_SPREAD_WEIGHTS.exponent(dl=dl, sources=n)
                # over the entries with the activation alignment (as attention's weights), the partial sum's too
                out.append(dw + xs[0] + rules.aligned_gain(n, a.activation_alignment))
                if _partial(op):
                    out.append(dw + xs[1])
            return out

        update, init, grown = _logit_change(op, dxs, p, ctx)
        # the init- and grown-query parts route as maps acting on the sources' changes (`rules.parameter_dx_terms`)
        terms += read(update) + rules.parameter_dx_terms(ctx, read(init), read(grown), decorrelates=True)
        return terms

    def backward(self, op, xs, g, p, factor, a):
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=sources(op))
        return [g + weight for _ in op.inputs]       # each source: its weight times the read's gradient

    def param_activation(self, op, xs, a, factor=ONE):
        n, d = sources(op), op.output.size
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=n)
        values = mono_max(xs)
        # sum_s alpha_s (g . v_s) u_s: g . v_s sums over the features, then over the n sources with weight 1/n; both
        # coherent in training, independent at init (`rules._pick`)
        training = values + rules.aligned_gain(d, Coherence.ALIGNED) + rules.aligned_gain(n, Coherence.ALIGNED)
        init = values + rules.aligned_gain(d, Coherence.INDEPENDENT) + rules.aligned_gain(n, Coherence.INDEPENDENT)
        return rules._pick([training + weight, init + weight], a, op)

    def param_roles(self, op):
        return ("in",) * len(op.param.shape)                # the query is summed against every source's unit key

    def carried(self, op):
        return op.inputs                    # mixes the sources' coordinates

    def dependence(self, op):
        # claims.depthmix_mean's uncorrelated sources (UNCORRELATED states a hypothesis, not a structural dependence):
        # the stack's entries over the layers and the partial sum, averaged at a zero query (a random one reads the
        # convex bound)
        return Dependence(((0, 1),) if _partial(op) else (), layers=(0,), averaged=sources(op), weights=op.param.name)

    # ----- structural zeros: the weights are never zero; the query's gradient vanishes with the sources ---------------
    def forward_zero(self, op, z, pz):
        return all(z)

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), all(z)

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d) or (dp and not all(z1))

    def init_parity(self, op, xs, sweep):
        if op.param.name in sweep.out.zero:     # uniform weights: a fixed linear combination of the sources
            out = xs[0]
            for x in xs[1:]:
                out = provenance.par_merge(out, x)
            return out
        return provenance.par_generic(*xs)

    def constants(self, op, step):
        from .dependence import zero_unless
        return zero_unless((source_values(*step.constants) != 0).any(2), step.out_shape)     # every source zero there

    def demand(self, op, step, out):
        # h = sum_s alpha_s v_s, alpha = softmax_s(w . RMSNorm(v_s)) over the sources (the stack's entries, then the
        # partial sum): every source's features are read through its key (a norm over them) and its value
        import torch
        from .dependence import copies, gather_demand, softmax_rows
        index, _ = copies(lambda xs: source_values(*xs), step.shapes)
        nonzero = source_values(*step.constants) != 0
        spread = [1] * (nonzero.dim() - 3)
        keyed = nonzero.flatten(3).any(-1)                      # (batch, positions, sources): a key not exactly zero
        row = out.flatten(2).any(-1)[..., None].expand(keyed.shape)
        logits = softmax_rows(row, torch.ones_like(keyed), 2, read=keyed) & keyed
        read = out.unsqueeze(2).expand(nonzero.shape) | logits.reshape(*logits.shape, *spread)
        query = (logits.reshape(*logits.shape, *spread) & nonzero).flatten(0, 2).any(0)
        return gather_demand(index, read, step.shapes), query

    # ----- execution -------------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # h = sum_s a_s v_s, a = softmax(w . u_s), u_s = v_s / sqrt(ms(v_s) + eps): ||u_s|| <= sqrt(N), Lipschitz
        # `lipschitz.normaliser` in RMS, so |dz_s| <= sqrt(N) (|dw| + |w| RMS(dv_s) normaliser) (l2 norm of w); with a
        # fixed, h moves by at most each source's RMS change; a logit change moves it by Cov_a(dz, v), at most
        # max |dz| max_s RMS(v_s) (Popoviciu); a convex mixture's RMS is at most its sources' largest. w is measured
        # as a row (sqrt(numel) |w|, `param_geometry.ParamNorm`)
        n = (extent(ctx, op.output.dims) / extent(ctx, op.param.shape)) ** 0.5
        size = sum((x.size_in("rms") for x in xs[1:]), xs[0].size_in("rms"))
        lip = 1 + size * weight * n * normaliser(op, KEY_EPS)
        return OpBound(("rms",) * len(xs), (lip,) * len(xs), size, weight=size * n,
                       also={"max": sum((x.size_in("max") for x in xs[1:]), xs[0].size_in("max"))})

    def normalised_rms(self, op, xs, w, ctx):
        import torch
        values = xs[0] if not _partial(op) else torch.cat([xs[0], xs[1].unsqueeze(2)], dim=2)
        return values.pow(2).mean(tuple(range(3, values.dim()))).sqrt()

    def run(self, op, xs, w, ctx):
        return depth_read(xs[0], w, xs[1] if _partial(op) else None)

    def predict(self, op, xs, ctx):
        count = ctx.notes.get(_count_key(op.inputs[0]), 1)
        (stack, rho_s) = xs[0]
        power, weighted = count * stack * stack, count * stack * stack * rho_s
        m = count
        if _partial(op):
            partial, rho_p = xs[1]
            power, weighted, m = power + partial * partial, weighted + partial * partial * rho_p, m + 1
        # the mean of m uncorrelated sources (exact at a zero query, the default)
        return math.sqrt(power) / m, (weighted / power if power > 0 else 0.0)

    def base_gain(self, op, ctx):
        """1/sqrt(base features): a random query's logits w . u then start O(1)."""
        return 1 / math.sqrt(math.prod(ctx.base_size(dim) for dim in op.output.dims))

    def limit(self, op, model, xs, layer, name):
        """The executed mixture as series operations: the sources (the stack's entries and the partial sum) side by side,
        their keys (each source RMS-normalised over the features: a smooth map of degree 0), the logits (a moment over
        the growing features: bilinear in the keys and the query; an odd integrand has LLN limit zero, here the zero
        query's exactly, and a fixed-size output keeps its CLT fluctuation), the softmax over the sources (smooth,
        bounded logits) and the weighted sum of the raw sources (bilinear)."""
        import torch
        tape = model.tape
        dims = tuple(op.output.dims)
        sources = ("B", "P", "N")
        values = xs[0]
        if _partial(op):
            added = model.fixed_map(xs[1], lambda a: a.unsqueeze(2), sources + dims)
            values = tape.concat([xs[0], added], 2, sources + dims)
        features = tuple(range(3, len(values.shape)))
        keys = tape.smooth(lambda v: source_keys(v, features), [values], [0], sources + dims, odd=True)
        grows = tuple(d for d in dims if model.layout.grows(d))
        logits = tape.bilinear(lambda k, w: (k * w).sum(features), keys, model.param(op, layer), sources, moment=grows)
        weights = tape.smooth(lambda z: torch.softmax(z, dim=2), [logits], [None], sources)
        return tape.bilinear(mix_sources, weights, values, model.act_axes(op.output), name=name)

    # ----- the torch frontend ----------------------------------------------------------------------------------------
    def traced(self):
        return (depth_read,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        stack, query, partial = (list(args) + [None])[:3]
        if not (isinstance(query, Value) and query.kind == "param"):
            raise FrontendError(f"{node.name}: depth_read's query must be a parameter used directly")
        if query.param in builder.g.params:
            raise FrontendError(f"{node.name}: depth_read's query {query.param} is used twice")
        builder.record_param(query.param, builder.params[0][query.param])
        feature_axes = tuple(i for i, axis in enumerate(stack.axes[:2] + stack.axes[3:]) if axis.role == "feat")
        t = builder.g.depth_read(stack.tensor, node.name, partial=None if partial is None else partial.tensor,
                                 query=query.param, zero_init=builder.is_zero(query.param),
                                 uses=builder.parameter_uses(node.name, feature_axis=feature_axes))
        return Value(t, stack.axes[:2] + stack.axes[3:])

    def conformance_case(self):
        return attnres_case(axes=("width",))


def _logit_change(op, dxs, p, ctx) -> tuple[list, list, list]:
    """The logit-change terms of the query's update on the unit keys, and of its init and grown parts on the keys'
    change. A key is its source RMS-normalised, so a changed source moves it by at most the unit scale, whatever the
    source's own change (relative to an entry's scale, which the stack's one scale does not resolve)."""
    a = ctx.assumptions
    # A pseudo-query is a readout: its scalar output makes every flat update rank one regardless of its use count.
    gains = rules.update_gains(op.output.size, ONE, rules.param_structure(op, a), op.attrs.get("positions", ONE))
    update = [] if p is None or p.mu is None else [p.mu + gain for gain in gains]
    changed = any(dx is not None for dx in dxs)
    gain = rules.propagation_gain(op.output.size, ONE, rules.built_share(a, op))
    init = [p.sigma + gain] if changed and p is not None and p.sigma is not None else []
    grown = [p.grown + g for g in gains] if changed and p is not None and p.grown is not None else []
    return update, init, grown


def source_keys(values, features: tuple, eps: float = KEY_EPS):
    """Each source RMS-normalised over the feature dims (``features``: their positions in ``values``)."""
    import torch
    return values * torch.rsqrt(values.pow(2).mean(features, keepdim=True) + eps)


def mix_sources(alpha, values):
    """sum_s alpha_s v_s over the sources (dim 2): alpha (batch, positions, sources), values (batch, positions, sources,
    *features)."""
    return (alpha.reshape(*alpha.shape, *([1] * (values.dim() - alpha.dim()))) * values).sum(2)


def source_values(stack, partial=None):
    """The sources a read mixes, (batch, positions, sources, *features): the stack's entries, then the partial sum."""
    import torch
    return stack if partial is None else torch.cat([stack, partial.unsqueeze(2)], dim=2)


def depth_read(stack, query, partial=None, eps: float = KEY_EPS):
    """sum_s softmax_s(query . RMSNorm(v_s)) v_s over the entries v_s of ``stack`` (batch, positions, entries,
    *features) and, if given, ``partial`` (batch, positions, *features) as one more source; ``query`` has the features'
    shape. The torch-level function a model calls; the frontend traces it to a depth_read op."""
    import torch
    values = source_values(stack, partial)
    features = tuple(range(3, values.dim()))
    keys = source_keys(values, features, eps)
    logits = (keys * query).sum(features)                       # (batch, positions, sources)
    return mix_sources(torch.softmax(logits, dim=2), values)


# ----- the conformance case (shared by depth_stack, depth_push and depth_read) ------------------------------------------

def attnres_graph(layers: int = 2, depth: Mono | None = None, branch_scale: Mono | None = ONE,
                  zero_init: bool = True) -> Graph:
    """A small Block AttnRes decoder: a depth stack started by the token embedding, blocks of ``layers`` layers (each
    an attention and an MLP sublayer, each sublayer reading the stack and the block's partial sum through its own
    depth_read, pre-norm), the block's sum pushed, a final read before the output norm (as Kimi K3). Width grows
    d_model, heads and d_ff; ``depth`` (default ``Mono.of(depth=1)``) the number of blocks. ``branch_scale``: a fixed
    multiplier on every sublayer's output (ONE: none, as K3), or None for an engine-derived one. ``zero_init``: the
    reads' queries start at zero (uniform weights, as AttnRes; False: random, a convex bound)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, d_ff = g.dim("heads", width=1), g.dim("head_dim"), g.dim("d_ff", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack",
                          depth=Mono.of(depth=1) if depth is None else depth)

    def branch(y, name):
        return y if branch_scale == ONE else g.scale(y, branch_scale, name=name, free_axes=("depth",))

    partial = None
    for i in range(layers):
        a = g.norm(g.depth_read(stack, f"read_attn{i}", partial=partial, zero_init=zero_init), f"ln_attn{i}")
        q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}{i}") for c in "qkv")
        q = g.norm(q, f"q_norm{i}", over=(head_dim,), gain_dims=(head_dim,))
        k = g.norm(k, f"k_norm{i}", over=(head_dim,), gain_dims=(head_dim,))
        scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=None, free_axes=("width",))
        o = g.attend(g.softmax(scores, f"probs{i}"), v, f"attn{i}")
        y = branch(g.linear(g.reshape(o, (d,), f"merge{i}"), d, f"W_o{i}"), f"scale_attn{i}")
        partial = y if partial is None else g.add(partial, y, f"sum_attn{i}")
        m = g.norm(g.depth_read(stack, f"read_mlp{i}", partial=partial, zero_init=zero_init), f"ln_mlp{i}")
        u = g.act(g.linear(m, d_ff, f"W_up{i}"), "gelu", name=f"act{i}")
        partial = g.add(partial, branch(g.linear(u, d, f"W_down{i}"), f"scale_mlp{i}"), f"sum_mlp{i}")
    stack = g.depth_push(stack, partial, "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out", zero_init=zero_init), "ln_f"), vocab, "unembed"))
    return g


ATTNRES_BASE = (("vocab", 64), ("d_model", 32), ("heads", 2), ("head_dim", 16), ("d_ff", 64))


def attnres_case(axes: tuple[str, ...] = ("width", "depth"), optimizers: tuple[str, ...] = ("adam", "muon")):
    """The conformance case of the depth-mixing primitives: `attnres_graph` (Kimi K3's configuration: zero queries, no
    depth multiplier) along width and depth (blocks), Adam and Muon, gradients compared at init, the tolerance of the
    transformer width check (0.3). The three primitives share the graph, so each measures part of it: depth_read
    width (Adam and Muon), depth_push depth (Adam), depth_stack depth (Muon). Expected deviations, measured and
    explained (`_expected`): along depth, optimizer-dependent per-step changes that persist through step 50 and the
    gradients (a depth profile: per layer ~ l^-1/2, not a function of l / L); along width, two the plain
    pre-norm transformer shows at the same settings."""
    from ..validate import ConformanceCase
    return ConformanceCase(
        graph=attnres_graph, axes=axes, optimizers=optimizers, tol=0.3,
        kwargs=(("base", dict(ATTNRES_BASE)), ("base_depth", {"stack": 2}), ("batch", 4), ("seq", 16), ("seeds", 4),
                ("gradient_scale", "init")),
        expected=_expected())


_TRANSIENT = ("updates from zero queries without a depth multiplier: the n blocks' own updates add coherently into "
              "every read (a block's change) while a read starts at n^-1/2 of its sources, so its pre-norm turns by "
              "~n^1/2 of a block's relative change and every block downstream follows. The engine reads the norm's "
              "saturated change, O(1): its input's trained scale is its change. Later-step behavior remains under "
              "calibration; see the dated AttnRes finding")
_PROFILE = ("a read at layer l weighs every entry 1/l, not 1/n: a block's gradient at init goes as l^-1/2 in its own "
            "position l (measured 2-32 blocks: the first block's flat, slope +0.1; the last block's -0.43 to -0.5, the "
            "engine's typical layer), so the layer-averaged slope (-0.1 to -0.3) is not the typical layer's -1/2; the "
            "first entry (read by every read) and the queries are dominated by the early reads")
_FINAL_GAIN = ("the final norm's gain gradient at 16 positions x 4: the plain pre-norm transformer measures -1.33 at the "
               "same settings (a finite-size crossover, not depth mixing)")
_HEAD = ("the head's per-step change approaches its width-independent limit from below at these widths, as in the "
         "transformer width check")


def _expected() -> tuple:
    """The known deviations: along depth, every per-step change downstream of the first read (`_TRANSIENT`) and every
    gradient of a block tensor, a read, the stack or the first entry (`_PROFILE`); along width, the final gain's
    gradient and the head's change (also the plain transformer's)."""
    from ..roles import blocks
    g = attnres_graph()
    block = {op.output.name for op in blocks(g)["stack"].ops}
    changing = [t.name for t in g.tensors.values() if t.producer is not None and t.name not in ("embed", "stack")]
    profiled = sorted(block | {op.output.name for op in g.ops if op.kind == "depth_read"} | {"embed", "stack"})
    params = sorted({op.param.name for op in g.ops if op.param is not None and op.output.name in profiled})
    return (tuple((("depth", "delta", name), _TRANSIENT) for name in changing)
            + tuple((("depth", "grad", name), _PROFILE) for name in profiled)
            + tuple((("depth", "param", name), _PROFILE) for name in params)
            + ((("width", "param", "ln_f"), _FINAL_GAIN), (("width", "delta", "unembed"), _HEAD)))
