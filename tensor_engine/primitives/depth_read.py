"""depth_read: a learned softmax mixture over the entries of a depth stack (Block Attention Residuals, AttnRes).


    h = sum_s alpha_s v_s,   alpha_s = softmax_s(w . RMSNorm(v_s))

over the sources v_s: the stack's entries (`depth_stack`: an embedding and the completed blocks' sums) and optionally
the current block's partial sum (``partial``, one more source), with a learned pseudo-query w over the feature dims
(the op's parameter; zero-initialised by default, as AttnRes requires). Keys are the sources RMS-normalised (so a
large source cannot dominate the weights), values the raw sources. With n = the stack's depth sources:

* forward: at a zero query the weights are exactly 1/n (claims.depthmix_uniform_weights), so a read is the mean of its
  sources, n^-1/2 of their scale for pairwise-uncorrelated sources (claims.depthmix_mean; stated: `UNCORRELATED`);
  stack entries that meet (`rules.average_coherence`) read at their scale (the convex bound), the partial at 1/n.
  A random query makes the weights depend on the sources: then the convex bound, the sources' scale
  (claims.depthmix_convex_bound), with logits O(1) required.
* change: sum_s alpha_s dv_s + sum_s dalpha_s v_s. Over the stack's entries the first is the change of the stack's
  uniform mixture, the stack's change (summed over the blocks with each channel's depth coherence where the entries are
  written, `depth_push`; spread weights change it by a constant, claims.depthmix_spread_weights); the partial sum adds
  its change times its weight 1/n. The second is the weights' change from the logits' change dl (the query's update on
  the unit keys, as a readout: `QUERY_UPDATE`; and its init and grown parts on a changed key, at most unit, routed as
  maps acting on a change, `rulelang.Acting`): dalpha ~ dl / n (claims.depthmix_spread_weights), summed over the
  sources with the activation alignment (as attention's learned weights). The logits' change must be O(1).
* backward: each source gets its weight times the read's gradient (1/n); a stack entry is read by every later read,
  so the gradient a read sends to the stack sums over its copies in later blocks (`solve._repeated_reads`). The path
  through the logits carries the logits' scale (O(1) or smaller: w and its updates act on the unit keys with the
  logit-change bound), times alpha_s (g . (v_s - h)) of the value path's size, so it never exceeds the value path and
  is left out.
* the query's gradient: sum_s alpha_s (g . (v_s - h)) u_s, the softmax mixture's derivative: a sum over the features
  (g . v_s) and over the n sources of terms of weight 1/n (coherent in training, independent at init but for each
  key's own feature, aligned over the sources: g_i v_si u_si = g_i v_si^2 / rms).
"""
from __future__ import annotations

import functools
import math

from .. import provenance, rulelang, rules
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, NORM_EPS_DOMINANCE, TRAINED_GAIN_READING,
                           UNCORRELATED_COPY_GRADIENTS, Coherence, Stated)
from ..capture import join_scaled, leading_indices
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, extent, normaliser
from ..rulelang import (COHERENT_AVERAGE, DX, G, NOTHING, ONE_, UPDATE, X, Absent, Acting, Cat, Do, Each, Expr, If,
                        Item, Let, MaxOf, Need, PropagationGain, Ref, Require, Str, Sum, SumGains, Term, UpdateGains,
                        Under, Var, activation_gain, broadcast_pick, claim, param_part, present, present_)
from ..rulelang import semantics
from . import linear
from .base import (POSITION_WISE, Accumulation, Dependence, Primitive, Sums, backward_sum, gradient_formed, keyless,
                   product_sum, weight_gradient, same_axes)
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


SOURCES = Need(Var("stack_depth"), "the depth stack's sources")      # entries mixed (the in-block partial sum adds one)
RANDOM = Var("sigma")               # the query's random part (absent: zero init)
WEIGHT = claim("DEPTHMIX_UNIFORM_WEIGHTS", sources=SOURCES)    # each source's weight at a zero query
PARTIAL = Each(Item("input"), first=1)        # the in-block partial sum, if any (the builder gives a read one or two inputs)
SOURCE_GAIN = activation_gain(SOURCES)       # the sources' sum, aligned as learned
CHANGED = present_(Each(Item("change")))
CONVEX = Each(claim("DEPTHMIX_CONVEX_BOUND", x=Item("input")))      # bounded by its sources
FORWARD = If(
    Absent(RANDOM),
    # a zero query: exactly uniform weights (claims.DEPTHMIX_UNIFORM_WEIGHTS), the mean of uncorrelated sources; of
    # sources that meet (`rules.average_coherence`), bounded by them (claims.DEPTHMIX_CONVEX_BOUND), the partial at 1/n
    If(COHERENT_AVERAGE, Cat(claim("DEPTHMIX_CONVEX_BOUND", x=X), Each(Sum(Item("input"), WEIGHT), first=1)),
       present("DEPTHMIX_MEAN", x=X, sources=SOURCES, p=PARTIAL)),
    # a random query: its logits sum over the features (CLT) and must be O(1); the weights then depend on the sources,
    # so the read is bounded by its sources (claims.DEPTHMIX_CONVEX_BOUND)
    Do(Require(Sum(RANDOM, Term(claim("SUM_OF_MEAN_PLUS_NOISE", size=Var("output_size"), mean=ONE_, noise=ONE_), 1, 2)),
               "{name}: the mixture's logits are O(1) at init"), CONVEX))


def logit_read(dls: Expr) -> Expr:
    """sum_s dalpha_s v_s for each logit change in ``dls`` (every one must be O(1)): dalpha ~ dl / n
    (claims.DEPTHMIX_SPREAD_WEIGHTS), summed over the sources with the activation alignment (as attention's learned
    weights), the partial sum's too."""
    return Let("dl", dls, Do(Require(Ref("dl"), "{name}: the mixture's logits change by O(1) per step"),
                             Sum(present("DEPTHMIX_SPREAD_WEIGHTS", dl=Ref("dl"), sources=SOURCES),
                                 Cat(Sum(X, SOURCE_GAIN), PARTIAL))))


# The logit change of the query: its update on the unit keys as a readout's update on its input (a pseudo-query's scalar
# output makes every flat update rank one regardless of its use count), its init and grown parts on a changed key. A key
# is its source RMS-normalised, so a changed source moves it by at most the unit scale, whatever the source's own change.
DELTA = Let(
    "gains", UpdateGains(Var("output_size"), ONE_, Str("structure"), linear.DENSE_POSITIONS, NOTHING),
    Let("key_gain", PropagationGain(Var("output_size"), ONE_, Var("share")),
        # sum_s alpha_s dv_s over the entries (the stack's uniform mixture's change) and the partial sum, then the
        # weights' change; the query's init and grown parts act on the sources' changes
        Cat(DX, Each(Sum(Item("change"), WEIGHT), first=1),
            Acting(Cat(logit_read(Sum(UPDATE, Ref("gains"))),
                       logit_read(If(CHANGED, Sum(param_part("sigma"), Ref("key_gain")), NOTHING)),
                       logit_read(If(CHANGED, Sum(param_part("grown"), Ref("gains")), NOTHING))),
                   init=(1,), grown=(2,), decorrelates=True))))


FEATURES = Var("output_size")


def source_read(features: Expr, how: str, stated: tuple[Stated, ...] = ()) -> Expr:
    """The query's gradient sum_s alpha_s (g . (v_s - h)) u_s: g . v_s (alpha_s's gradient) sums over ``features``,
    under ``stated``, then over the n sources (the query's copies) with weight 1/n, both as ``how``."""
    summed = Term(SumGains(features, how), 0, 1)
    return Sum(MaxOf(Each(Item("input"))), Under(stated, summed, features) if stated else summed,
               Term(SumGains(SOURCES, how), 0, 1), WEIGHT)


# a key is its own source normalised (u_s = v_s / rms), so g . v_s's own feature pairs with u_s's: g_i v_si^2 / rms has
# g_i's sign at every source, aligned over the n sources even at init (the feature sum's other terms are independent)
OWN_FEATURE = source_read(ONE_, "aligned")
# coherent in training; at init the larger of the independent sum and the own feature's
GRADIENT = Cat(source_read(FEATURES, "aligned"),
               MaxOf(Cat(source_read(FEATURES, "independent", (COEFFICIENT_GRADIENT_INDEPENDENCE,)), OWN_FEATURE)))


def _partial(op) -> bool:
    return len(op.inputs) == 2


class DepthRead(Primitive):
    kind = "depth_read"
    first_step_excluded = (
        "a softmax mixture over the depth stack's entries, an axis the first-step `Stat` does not carry (see "
        "depth_stack), with a zero-initialised pseudo-query")
    assumes = (UNCORRELATED, QUERY_UPDATE, NORM_EPS_DOMINANCE)       # the keys are RMS-normalised sources
    normalises = (SOURCES, None)        # logits w . RMSNorm(v_s): the query, its parameter, and every source

    def key_axis(self, op, held):
        return keyless(op, held, "reads a stream's layers stacked after the positions")

    def axis_links(self, op):
        links = same_axes(op, list(range(len(op.inputs))))     # the stack (and the partial sum): the stack's dims
        return links + [[("param", "out_dims", k), ("in", 0, k)] for k in range(len(op.param.out_dims))]

    rule_set = rulelang.RuleSet(
        "depth_read", forward=FORWARD, delta=DELTA, backward=Each(Sum(G, WEIGHT)),     # each source: its weight times g
        param_activation=broadcast_pick(GRADIENT, (UNCORRELATED_COPY_GRADIENTS,), SOURCES))
    claims = rule_set.claims()

    builders = ("depth_read",)

    sums = Sums.DECLARED

    def position_map(self, op):
        return POSITION_WISE  # mixes one position's entries

    def sum_rule(self, op, d):
        """Per source the key's mean square over the features (aligned) and its logit w . u over them (a trainable
        query read aligned, `QUERY_UPDATE`; else CLT); over the n sources the softmax's denominator (positive,
        aligned) and the mixture sum_s alpha_s v_s (`product_sum`: weights 1/n, on `UNCORRELATED` sources for a zero
        query whose sources do not meet, else the convex bound). Backward (`backward_sum`): the mixing weights' g . v_s over the
        features, sum_s alpha_s dalpha_s over the sources, each key's radial projection over the features; the query's
        gradient over its uses times the sources (`weight_gradient`). The stack's gradient over its later reads is
        `DepthPush`'s."""
        n, features = semantics.quantity(SOURCES, op), semantics.quantity(Var("output_size"), op)
        aligned = rules.aligned_gain(features, Coherence.ALIGNED)
        logits = (Accumulation("logits", features, aligned, (TRAINED_GAIN_READING,)) if op.param.trainable else
                  Accumulation("logits", features, rules.init_gain(features)))
        weight = semantics.quantity(WEIGHT, op)
        term = weight + mono_max([d.trained(t.name) for t in op.inputs])
        mean = (d.scales[op.param.name].sigma is None
                and rules.average_coherence(op, d.assumptions, Coherence.INDEPENDENT) == Coherence.INDEPENDENT)
        uncorrelated = (UNCORRELATED,) if mean else ()
        sums = (Accumulation("key mean square", features, aligned), logits,
                Accumulation("denominator", n, rules.aligned_gain(n, Coherence.ALIGNED)),
                product_sum("mixture", n, term, op, d, uncorrelated))
        inputs = any(gradient_formed(op, d, i) for i in range(len(op.inputs)))
        if d.grad.get(op.output.name) is not None and (inputs or op.param.trainable):
            sums += (backward_sum("mixing-weight gradient", features, d), backward_sum("weighted gradient", n, d))
        if inputs:
            sums += (backward_sum("key radial gradient", features, d),)
        if op.param.trainable:
            sums += (weight_gradient(op, d, self.gradient_positions(op, d.graph), within=n),)
        return sums

    def gradient_positions(self, op, graph):
        return op.attrs["positions"]

    def own_stated(self, op, assumptions=None):
        """Conditions behind depth mixing and the query update's action on tested keys."""
        update = (() if assumptions is None else rules.tested_use_stated(
            rules.param_structure(op, assumptions), op.attrs.get("positions", ONE), op.output.size))
        return super().own_stated(op, assumptions) + update

    def eps_moment(self, op, ins):
        return functools.reduce(Mono.min, ins) * 2, KEY_EPS      # each source's keys divide by sqrt(ms + eps)

    def eps_statistic(self, op, xs, w, ctx):
        values = source_values(xs[0].double(), xs[1].double() if _partial(op) else None)
        return values.pow(2).mean(tuple(range(3, values.dim())), keepdim=True), KEY_EPS, 0.0     # as `source_keys`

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

    def param_roles(self, op):
        return ("in",) * len(op.param.shape)                # the query is summed against every source's unit key

    def carried(self, op):
        return op.inputs                    # mixes the sources' coordinates

    def dependence(self, op):
        # claims.depthmix_mean's uncorrelated sources (UNCORRELATED states a hypothesis, not a structural dependence):
        # the stack's entries over the layers and the partial sum, averaged at a zero query (a random one reads the
        # convex bound)
        return Dependence(((0, 1),) if _partial(op) else (), layers=(0,), averaged=stack_depth(op.inputs[0]),
                          weights=op.param.name)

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
        return depth_read(xs[0], w, xs[1] if _partial(op) else None, KEY_EPS)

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
# the finite-size allowance (`validate.off`) of the transformer width check at the same settings: d_model 32-256 with a
# fixed head count, where a pre-norm block's slopes still carry its subleading terms
ATTNRES_SIZES = 0.3
# the case's settings (`validate.conformance`'s keywords)
ATTNRES_KWARGS = (("base", dict(ATTNRES_BASE)), ("base_depth", {"stack": 2}), ("batch", 4), ("seq", 16),
                  ("seeds", 24), ("gradient_scale", "init"))


def attnres_case(axes: tuple[str, ...] = ("width", "depth"), optimizers: tuple[str, ...] = ("adam", "muon")):
    """The conformance case of the depth-mixing primitives: `attnres_graph` (Kimi K3's configuration: zero queries, no
    depth multiplier) along width and depth (blocks), Adam and Muon, gradients compared at init, the tolerance of the
    transformer width check (0.3). The three primitives share the graph, so each measures part of it: depth_read
    width (Adam and Muon), depth_push depth (Adam), depth_stack depth (Muon). Expected deviations, measured and
    explained (`_deviations`): along depth, optimizer-dependent per-step changes that persist through step 50 and the
    gradients (a depth profile: per layer ~ l^-1/2, not a function of l / L); along width, two the plain
    pre-norm transformer shows at the same settings."""
    from ..validate import ConformanceCase
    return ConformanceCase(graph=attnres_graph, allowance=ATTNRES_SIZES, axes=axes, optimizers=optimizers,
                           kwargs=ATTNRES_KWARGS,
                           deviations=functools.cache(lambda: _deviations(axes, dict(ATTNRES_KWARGS))))


_TRANSIENT = ("updates from zero queries without a depth multiplier: the n blocks' own updates add coherently into "
              "every read (a block's change) while a read starts at n^-1/2 of its sources, so its pre-norm turns by "
              "~n^1/2 of a block's relative change and every block downstream follows. The "
              "engine reads the norm's saturated change, O(1): its input's trained scale is its change. Later-step "
              "behavior remains under calibration; see the dated AttnRes finding. One coarse cap for every changing "
              "tensor (+0.5 to +1.27 measured): a regression tripwire at the largest held-out size, not a bound")
# its cap (`validate.Deviation`: a tripwire): the largest size at held-out seeds (1000+) and the gate's, rounded up to a
# tenth; coarse (docs/todo.md)
TRANSIENT_CAP = 1.3
_PROFILE = ("a read at layer l weighs every entry 1/l, not 1/n: a block's gradient at init goes as l^-1/2 in its own "
            "position l (measured 2-32 blocks: the first block's flat, slope +0.1; the last block's -0.43 to -0.5, the "
            "engine's typical layer), so the layer-averaged slope sits above the typical layer's -1/2")
_FIRST_ENTRY = ("an engine error, not a profile (docs/findings_log.md, 2026-11-06 'A wrong rule of a primitive's own'): "
                "at init, with zero queries, same-scale sources and a norm after each read, entry s gets "
                "G_typ (L/s)^1/2 (K = 1 approximation), so the first entry's gradient (the executor records the stack "
                "as its first entry) is L^1/2 above the typical entry's that depth_stack's backward passes it")
_READS = ("as `_PROFILE`, seen from a read's output: its gradient is its layer's, which the early reads' 1/l weights "
          "pull below the typical layer's")
# finite-width deviations of a pre-norm block's readout, shared by the cases measuring one (and the plain transformer)
HEAD_CHANGE = ("the head's per-step change approaches its width-independent limit only from below at these small "
               "widths (as an MLP's readout does, flat by width ~1000)")
FINAL_GAIN_MEAN = ("the final norm gain's gradient has a mean over random targets (smaller logits lower the expected "
                   "loss): sigma_head^2 (1 - 1/V) per position (Stein on the head), coherent over the B T positions "
                   "where the CLT part is not, at ms ratio R = B T l^2 (1 - 1/V) / n to it (l the logits' RMS: n^-2 "
                   "under the head's init); the slope bends toward 2x the exponent where R is O(1) (docs/findings_log.md, "
                   "2026-11-05)")


def final_gain_bend(graph, optimizer, gain: str, base: dict, base_depth: dict, batch: int, seq: int, ratios,
                    init_independent_of=("depth",)) -> float:
    """`FINAL_GAIN_MEAN`'s bend of ``gain``'s gradient slope along width: the least-squares slope over ``ratios`` of
    1/2 log(1 + R), R = B T l^2 (1 - 1/V) / n, with l the engine's predicted logits RMS (`GraphModel.predicted_rms`)
    and n the gain's size at each width."""
    import numpy as np
    from ..parameterization import parameterize
    from ..solve import derive_for
    from ..torch_model import AxisRatios, GraphModel, Shape
    d = derive_for(graph, optimizer, init_independent_of=init_independent_of)
    rules = parameterize(d, optimizer)
    (logits,) = graph.loss_inputs
    (op,) = (op for op in graph.ops if op.param is not None and op.param.name == gain)
    bend = []
    for ratio in ratios:
        model = GraphModel(graph, d, rules, Shape(base, AxisRatios({"width": float(ratio)}), base_depth))
        rms, vocab = model.predicted_rms(seq)[logits.name][0], model.ctx.numel(logits.dims)
        bend.append(0.5 * math.log1p(batch * seq * rms ** 2 * (1 - 1 / vocab) / model.ctx.numel(op.output.dims)))
    return float(np.polyfit(np.log(ratios), bend, 1)[0])


def final_gain_mean(graph, optimizer, kwargs: dict, gain: str = "ln_f"):
    """`FINAL_GAIN_MEAN` on ``gain``'s gradient along width, offset by its derived bend (`final_gain_bend`) at a
    conformance case's settings (``kwargs``, `validate.conformance`'s), the init rendered for ``optimizer``. A case
    passes one optimizer for all its runs: the bend is the same under each of its optimizers
    (`test_final_gain_bend_is_the_same_under_each_case_optimizer`)."""
    from ..validate import Deviation
    bend = final_gain_bend(graph, optimizer, gain, kwargs["base"], kwargs.get("base_depth", {}),
                           kwargs["batch"], kwargs["seq"], kwargs.get("ratios", (1, 2, 4)),
                           kwargs.get("init_independent_of", ("depth",)))
    return Deviation("param", gain, "upper", FINAL_GAIN_MEAN, axis="width", offset=bend)


# the profile's entries seen beyond the allowance, listed, not derived (docs/todo.md: the AttnRes profile's per-tensor
# signs): every block tensor is downstream of the first read, and the profile is not one-signed per tensor
PROFILED = (("grad", "W_v1"), ("param", "ln_attn1"), ("param", "W_v1"), ("param", "W_o1"))
# the stack's first entry's gradient and its writer's, seen through `_FIRST_ENTRY`
FIRST_ENTRY = (("grad", "embed"), ("grad", "stack"), ("param", "embed"))


def _deviations(axes: tuple[str, ...], kwargs: dict) -> tuple:
    """The known deviations along ``axes`` (`validate.Deviation`): along depth, every per-step change downstream of the
    first read (`_TRANSIENT`), the gradient profile's entries seen beyond the allowance (`_PROFILE`, `PROFILED`; a
    read's own, `_READS`) and the first entry's (`_FIRST_ENTRY`, `FIRST_ENTRY`); along width, the final gain's
    gradient (`final_gain_mean`, at the case's settings ``kwargs``) and the head's change (also the plain
    transformer's)."""
    from ..calculus import ADAM
    from ..validate import Deviation
    g = attnres_graph()
    changing = [t.name for t in g.tensors.values() if t.producer is not None and t.name not in ("embed", "stack")]
    depth = (tuple(Deviation("delta", name, "lower", _TRANSIENT, axis="depth", cap=TRANSIENT_CAP) for name in changing)
             + tuple(Deviation(q, name, "lower", _PROFILE, axis="depth") for q, name in PROFILED)
             + tuple(Deviation(q, name, "lower", _FIRST_ENTRY, axis="depth") for q, name in FIRST_ENTRY)
             + (Deviation("grad", "read_mlp0", "upper", _READS, axis="depth"),))
    if "width" not in axes:
        return depth if "depth" in axes else ()
    width = (final_gain_mean(g, ADAM, kwargs), Deviation("delta", "unembed", "upper", HEAD_CHANGE, axis="width"))
    return (depth if "depth" in axes else ()) + width
