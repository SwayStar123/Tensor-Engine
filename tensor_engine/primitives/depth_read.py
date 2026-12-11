"""depth_read: a learned softmax mixture over the entries of a depth stack (Block Attention Residuals, AttnRes).


    h = sum_s alpha_s v_s,   alpha_s = softmax_s(w . RMSNorm(v_s))

over the sources v_s: the stack's entries (`depth_stack`: an embedding and the completed blocks' sums) and optionally
the current block's partial sum (``partial``, one more source), with a learned pseudo-query w over the feature dims
(the op's parameter; zero-initialised by default, as AttnRes requires). Keys are the sources RMS-normalised (so a
large source cannot dominate the weights), values the raw sources. With n = the stack's depth sources:

* forward: at a zero query the weights are exactly 1/n (claims.depthmix_uniform_weights), so a read is the stack's
  state (the sum of its entries, a residual stream: `depth_push`) over n, the partial at 1/n. A random query's logits
  must be O(1): its weights are then within a constant of 1/n (claims.depthmix_spread_weights), and over near-orthogonal
  entries, at most a width's worth, their spread re-weights them within a constant of the state over n (the operator
  norm bound, `RANDOM_QUERY`).
* change: sum_s alpha_s dv_s + sum_s dalpha_s v_s. Over the stack's entries the first is the state's change over n
  (spread weights change it by a constant, claims.depthmix_spread_weights); the partial sum adds its change times its
  weight 1/n. The second is the weights' change from the logits' change dl (the query's update on the unit keys, as a
  readout: `QUERY_UPDATE`; and its init and grown parts on a changed key, at most unit, routed as maps acting on a
  change, `rulelang.Acting`): dalpha ~ dl / n (claims.depthmix_spread_weights) times the sources summed as the state
  (`QUERY_UPDATE`), the partial sum's too. The logits' change must be O(1).
* backward: each source gets its weight times the read's gradient (1/n); a stack entry is read by every later read,
  so the gradient a read sends to the stack sums over its copies in later blocks (`solve._repeated_reads`). The path
  through the logits carries the logits' scale (O(1) or smaller: w and its updates act on the unit keys with the
  logit-change bound), times alpha_s (g . (v_s - h)) of the value path's size, so it never exceeds the value path and
  is left out.
* the query's gradient: sum_s alpha_s (g . (v_s - h)) u_s, the adjoint of the weights' change (`logit_read`) with its
  gains: weight 1/n times g times the sources' sum (no count over the sources: it is their own depth sum, at the
  scale the solver reads the stack at, `STATE_DIRECTION`) times the features' gain on g . v_s (coherent in training,
  independent at init) times, at init, the keys acting on their own transpose's product (`KEYS`: the CLT part or the
  keys' mean term, crossing at a width's worth of sources, `ORTHOGONAL_KEYS`).
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction

from .. import certified, provenance, rulelang, rules
from ..assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE, TRAINED_GAIN_READING, Coherence, Stated
from ..capture import join_scaled, leading_indices
from ..crossover import BaseCount
from ..errors import DerivationError
from ..exponents import ONE, Mono, mono_max
from ..graph import AVERAGED, Dim, Graph, Tensor
from ..objectives import CROSS_ENTROPY
from ..lipschitz import OpBound, extent, normaliser
from ..rulelang import (DX, G, INIT_COHERENT, NOTHING, ONE_, TRAINING, UPDATE, X, Absent, Acting, Cat, Do, Each, Expr,
                        If, Item, Let, MaxOf, Need, Or, PropagationGain, Ref, Require, Str, Sub, Sum, SumGains, Term,
                        UpdateGains, Under, Var, aligned_gain, claim, param_part, present, present_)
from ..rulelang import semantics
from . import linear
from ..index_maps import position_wise
from .base import (first_order, UNIT, Dependence, Primitive, Sums, backward_sum, floor_read,
                   gradient_formed, product_sum, weight_gradient, same_axes, use_positions, declared_positions)
from .base import ForwardSum, forward_accumulation
from .depth_stack import DepthStack, _count_key, stack_depth, stack_start
from .stream import stream_updates

RANDOM_QUERY = Stated(
    "random depth query",
    "a random (or trained) query's weights depend on the entries through O(1) logits, each within a constant C of 1/n "
    "(claims.DEPTHMIX_SPREAD_WEIGHTS), so the read is bounded pathwise, whatever that dependence: "
    "||sum_s alpha_s v_s|| <= ||U||_op (sum_s alpha_s^2 ||v_s||^2)^1/2 <= C ||U||_op (the entries' CLT sum) / n, U "
    "the entries' unit directions. Read at the state over n, this needs ||U||_op = O(1): near-orthogonal entries "
    "(independent inits give ||U^T U - I||_op ~ 2 (n / width)^1/2) at most of the order of the width in number. "
    "Past n ~ width, or over aligned entries, the read and the gradients through it may be under-stated (not derived)")

QUERY_UPDATE = Stated(
    "query update as a readout",
    "the pseudo-query's update acts on every source's unit key as a readout's update acts on its input (the update "
    "structure's gain over the features, `rules.update_gains`), so the logits change by mu plus the predicted "
    "diluted action, including its independent fluctuation term; the weights' change re-weights the sources, whose "
    "sum is read at the stack's state's trained scale: the softmax ignores the keys' common mode (a logit shift equal "
    "at every source moves no weight), so over their incoherent parts and at most a width's worth of sources the "
    "logit changes have O(1) l2 norm, and by Cauchy-Schwarz the init entries' re-weighting is within their "
    "CLT sum (bounded within the start by `depth_push`), its changes summed by channel (`rules.depth_coherence`). The "
    "query's gradient is this read's adjoint and carries its gains (the weight, g, the sources' sum, no count over "
    "the sources). A read at block l is the state over l, read at the representative block's l = L and at the earliest "
    "layer's O(1) (`solve.earliest_layer`)")


STATE_DIRECTION = Stated(
    "depth read direction",
    "where the loss ignores a read's scale (a normaliser after it: not `solve.profiled_reads`) its gradient g is "
    "orthogonal to the read h = sum_s alpha_s v_s (Euler): at uniform weights the stack's state over n, at spread "
    "weights within their constant of it. The query's gradient sum_s alpha_s (g . v_s) u_s then sees the start, which "
    "carries the state alone, only through alpha_0 g . v_0 = -g . sum_{s>0} alpha_s v_s: the sources the read declares "
    "(`Primitive.state_projection`: the stack, and a partial sum that is its start) are read at the writes' depth sum "
    "(`solve.state_reads`), not at the state. At init an equality for uncorrelated entries "
    "(`depth_push.UNCORRELATED`; tied ones: one vector) and g isotropic in the read's complement, approached from "
    "above in the depth (`STATE_SHARE`). In training an upper reading (the writes' changes summed by channel), "
    "attained only once they have grown to the start's scale and keep a part orthogonal to the read that does not "
    "cancel over the sources (values all along h: the gradient vanishes). A read at block l sees the l writes so "
    "far: read at the representative block's L and at the earliest layer's one block (`solve.earliest_layer`)")

ORTHOGONAL_KEYS = Stated(
    "near-orthogonal depth keys",
    "a query's init gradient sum_s alpha_s (g . v_s) u_s is the unit keys' matrix U (N features x n sources) acting "
    "on its own transpose's product, U U^T g weighted by the sources' RMS r_s: in mean square per |g|^2 a CLT part "
    "and the keys' mean term E[(g . v_s) u_s] = r_s g, coherent over the sources (claims.PROPAGATION_SPLIT's two "
    "terms): (N - 1) sum_s r_s^2 + (sum_s r_s)^2 for unit keys (N + n - 1 at equal RMS), (N + 1) sum_s r_s^2 + "
    "(sum_s r_s)^2 for Gaussian ones before normalisation. Exact for independent isotropic keys and g independent "
    "of them; the mean term is read at the sources' CLT sum times n^1/2, their l1 sum for comparable "
    "sources and a bound where one dominates (a read at the state: its start). The terms cross at n ~ N "
    "(`Derivation.crossovers`, constants read at 1): along depth at a fixed width the exponent is the mean term's, "
    "the CLT one holding below the crossover. Behind a scale-invariant consumer the start's key doubles the CLT "
    "part (-(g . B) u_0, `STATE_DIRECTION`): n ~ 2 N. An eps sized at this reading (`solve.eps_readings`) is "
    "sized at a bound where the mean term is one. Depth-tied writes W share one key u_w: the gradient is "
    "(g . W)(u_w - u_0) over n, which the reading bounds (its keys' gain is at least one)")


KEY_EPS = 1e-12             # the keys' RMS normalisation (`source_keys`)


SOURCES = Need(Var("stack_depth"), "the depth stack's sources")      # entries mixed (the in-block partial sum adds one)
RANDOM = Var("sigma")               # the query's random part (absent: zero init)
WEIGHT = claim("DEPTHMIX_UNIFORM_WEIGHTS", sources=SOURCES)    # each source's weight at a zero query
PARTIAL = Each(Item("input"), first=1)        # the in-block partial sum, if any (the builder gives a read one or two inputs)
CHANGED = present_(Each(Item("change")))
# the stack's state over n, the partial at 1/n: exact at a zero query (claims.DEPTHMIX_UNIFORM_WEIGHTS); a random
# query's logits sum over the features (CLT) and must be O(1), so every weight is within a constant of 1/n
# (claims.DEPTHMIX_SPREAD_WEIGHTS (1)); over near-orthogonal entries, at most a width's worth, their spread re-weights
# them within a constant of the state over n (`RANDOM_QUERY`)
MEAN = Cat(Sum(X, WEIGHT), Each(Sum(Item("input"), WEIGHT), first=1))
FORWARD = If(Absent(RANDOM), MEAN, Do(
    Require(Sum(RANDOM, Term(claim("SUM_OF_MEAN_PLUS_NOISE", size=Var("output_size"), mean=ONE_, noise=ONE_), 1, 2)),
            "{name}: the mixture's logits are O(1) at init"), MEAN))


def logit_read(dls: Expr) -> Expr:
    """sum_s dalpha_s v_s for each logit change in ``dls`` (every one must be O(1)): dalpha ~ dl / n
    (claims.DEPTHMIX_SPREAD_WEIGHTS) times the sources summed as the stack's state at its trained scale
    (`QUERY_UPDATE`), the partial sum's at its trained scale too."""
    return Let("dl", dls, Do(Require(Ref("dl"), "{name}: the mixture's logits change by O(1) per step"),
                             Sum(present("DEPTHMIX_SPREAD_WEIGHTS", dl=Ref("dl"), sources=SOURCES),
                                 Cat(X, DX, PARTIAL, Each(Item("change"), first=1)))))


# The logit change of the query: its update on the unit keys as a readout's update on its input (a pseudo-query's scalar
# output makes every flat update rank one regardless of its use count), its init and grown parts on a changed key. A key
# is its source RMS-normalised, so a changed source moves it by at most the unit scale, whatever the source's own change.
DELTA = Let(
    "gains", UpdateGains(Var("output_size"), ONE_, Str("structure"), linear.DENSE_POSITIONS, NOTHING),
    Let("key_gain", PropagationGain(Var("output_size"), ONE_, Var("share")),
        # sum_s alpha_s dv_s over the entries (the state's change over n) and the partial sum, then the weights'
        # change; the query's init and grown parts act on the sources' changes
        Cat(Sum(DX, WEIGHT), Each(Sum(Item("change"), WEIGHT), first=1),
            Acting(Cat(logit_read(Sum(UPDATE, Ref("gains"))),
                       logit_read(If(CHANGED, Sum(param_part("sigma"), Ref("key_gain")), NOTHING)),
                       logit_read(If(CHANGED, Sum(param_part("grown"), Ref("gains")), NOTHING))),
                   init=(1,), grown=(2,), decorrelates=True))))


FEATURES = Var("output_size")


def source_read(features: Expr, entries: Expr | None = None) -> Expr:
    """The query's gradient sum_s alpha_s (g . (v_s - h)) u_s: g . v_s (alpha_s's gradient) sums over the features as
    ``features``; weighted 1/n, the entries sum to the scale the solver reads the stack at (`STATE_DIRECTION`) times
    ``entries``, the partial sum is one more source."""
    return Sum(MaxOf(Cat(X if entries is None else Sum(X, entries), PARTIAL)), features, WEIGHT)


# The keys' matrix U (features x sources) acting on its own transpose's product, sum_s (g . u_s) u_s = U U^T g, over
# its CLT sum over the sources: 1, or (sources / features)^1/2 where the keys' mean term leads (`ORTHOGONAL_KEYS`)
KEYS = Sub(PropagationGain(SOURCES, FEATURES, ONE_), Term(SumGains(SOURCES, "independent"), 0, 1))
# coherent in training (or at a coherent init); independent at init over the sources' keys (the sources' own sum is
# the solver's reading of the stack: its pushes state `depth_push.UNCORRELATED` where untied)
GRADIENT = If(Or(INIT_COHERENT, TRAINING), source_read(aligned_gain(FEATURES, "aligned")),
              Under((ORTHOGONAL_KEYS,), source_read(
                  Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), aligned_gain(FEATURES, "independent"), FEATURES),
                  KEYS), SOURCES))


def _partial(op) -> bool:
    return len(op.inputs) == 2


class DepthRead(Primitive):
    kind = "depth_read"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_excluded = (
        "a softmax mixture over the depth stack's entries, an axis the first-step `Stat` does not carry (see "
        "depth_stack), with a zero-initialised pseudo-query")
    assumes = (QUERY_UPDATE,)
    normalises = (SOURCES, None)        # logits w . RMSNorm(v_s): the query, its parameter, and every source

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        links = same_axes(op, list(range(len(op.inputs))))     # the stack (and the partial sum): the stack's dims
        return links + [[("param", "out_dims", k), ("in", 0, k)] for k in range(len(op.param.out_dims))]

    rule_set = rulelang.RuleSet(
        "depth_read", forward=FORWARD, delta=DELTA, backward=Each(Sum(G, WEIGHT)),     # each source: its weight times g
        param_activation=GRADIENT)
    claims = rule_set.claims()

    builders = ("depth_read",)

    sums = Sums.DECLARED

    def index_map(self, op):
        return position_wise(op)  # mixes one position's entries

    def forward_sums(self, op):
        # each key's RMS norm over its features (unbounded), its logit w . u over them, then over the sources the
        # softmax's normaliser (convex weights) and the mixture
        n, features = semantics.quantity(SOURCES, op), semantics.quantity(FEATURES, op)
        axes = tuple(("param", "out_dims", k) for k in range(len(op.param.out_dims)))
        return (ForwardSum("key mean square", features, False, axes), ForwardSum("logits", features, False, axes),
                ForwardSum("denominator", n, True, None), ForwardSum("mixture", n, False, None))

    def count_dims(self, op):
        return (Dim(AVERAGED, semantics.quantity(SOURCES, op)),)

    def sum_rule(self, op, d):
        """Per source the key's mean square over the features (aligned) and its logit w . u over them (a trainable
        query read aligned, `QUERY_UPDATE`; else CLT); over the n sources the softmax's denominator (positive,
        aligned) and the mixture sum_s alpha_s v_s (`product_sum`: the state over n). Backward (`backward_sum`): the
        mixing weights' g . v_s over the features, sum_s alpha_s dalpha_s over the sources, each key's radial
        projection over the features; the query's gradient over the sources, then over its uses
        (`weight_gradient`). The stack's gradient over its later reads is `DepthPush`'s."""
        n, features = semantics.quantity(SOURCES, op), semantics.quantity(FEATURES, op)
        aligned = rules.aligned_gain(features, Coherence.ALIGNED)
        logits = (forward_accumulation(op, "logits", aligned, (TRAINED_GAIN_READING,)) if op.param.trainable else
                  forward_accumulation(op, "logits", rules.init_gain(features)))
        weight = semantics.quantity(WEIGHT, op)
        term = weight + mono_max([d.trained(t.name) for t in op.inputs])
        sums = (forward_accumulation(op, "key mean square", aligned), logits,
                forward_accumulation(op, "denominator", rules.aligned_gain(n, Coherence.ALIGNED)),
                product_sum("mixture", term, op, d))
        inputs = any(gradient_formed(op, d, i) for i in range(len(op.inputs)))
        if d.grad.get(op.output.name) is not None and (inputs or op.param.trainable):
            sums += (backward_sum("mixing-weight gradient", features, d), backward_sum("weighted gradient", n, d))
        if inputs:
            sums += (backward_sum("key radial gradient", features, d),)
        if op.param.trainable:
            sums += (backward_sum("query gradient", n, d),
                     weight_gradient(op, d, use_positions(op, d.graph)))
        return sums

    def state_projection(self, op, i):
        """The stack, whose start entry carries the state alone; the partial sum too where it is the start's value
        (one key twice: Euler removes both)."""
        start = stack_start(op.inputs[0]).inputs[0]
        return tuple(j for j, t in enumerate(op.inputs) if j == i or t is start), STATE_DIRECTION

    def base_counts(self, op, graph):
        """The keys' gradient read's fans (over the sources, into the features: `KEYS`) and the query's update's fan-in
        (its logits sum the features: `DELTA`, `update_fan_in`). No positions count: the query's sign read's P_eff is
        not its use count's (`positions_law`)."""
        blocks = graph.base_depths.get(stack_start(op.inputs[0]).output.name)
        return (BaseCount("fan_in", "the depth stack's sources", semantics.quantity(SOURCES, op),
                          None if blocks is None else blocks + 1),
                BaseCount("fan_out", "the keys' features", semantics.quantity(FEATURES, op),
                          linear._base_size(op.output.dims)),
                self.update_fan_in(op, graph))

    def update_fan_in(self, op, graph):
        """The query's update moves each logit q . u_s, a sum over the features (`DELTA`)."""
        return BaseCount("fan_in", "the query's features", semantics.quantity(FEATURES, op),
                         linear._base_size(op.output.dims))

    def positions_law(self, op, graph, ratios):
        """`effective_positions.mixture` over the query's uses per step and `most_sources` at the build ``ratios``,
        which it records (the bound moves with the uses and the stack's depth): its copies share one lr, and each row
        behind them pools copies whose counts lie in the bracket. None where a count is unknown at the base or no copy
        mixes two sources (one source: a zero gradient, no update). Not `DELTA`'s positions (depth^0): at fixed uses
        those are an upper exponent for the coherence multiplier, and neither place the meeting nor order the
        copies' gains."""
        from ..effective_positions import mixture       # cycle: effective_positions imports the primitives
        uses, sources = graph.base_uses.get(op.output.name), most_sources(op, graph, ratios)
        if uses is None or sources is None or sources < 2:
            return None
        size = op.attrs.get("uses", ONE)
        built = tuple(sorted((axis, float(ratios.get(axis, 1))) for axis in size.axes | stack_depth(op.inputs[0]).axes))
        return mixture(_whole(uses * size.factor(ratios), f"{op.output.name}'s uses"), sources, built)

    def gradient_positions(self, op, graph):
        return op.attrs["positions"]

    def own_stated(self, op, assumptions=None):
        """Conditions behind depth mixing and the query update's action on tested keys."""
        update = (() if assumptions is None else rules.tested_use_stated(
            rules.param_structure(op, assumptions), op.attrs["positions"], op.output.size))
        random = () if op.param.zero_init else (RANDOM_QUERY,)
        return super().own_stated(op, assumptions) + random + update

    def post_solve_premises(self, op, d, readers):
        """The keys' divisor: their attenuation where the query's logits read them, their backward to the sources."""
        return floor_read(op, d, readers, output=op.param.trainable or not op.param.zero_init)

    def eps_moment(self, op, ins, bases):
        """Each source's keys divide by sqrt(ms + eps). The sources' base values are not derived (the stack holds its
        stream at every depth): the rule reads the keys at unit, the eps-free branch."""
        return functools.reduce(Mono.min, ins) * 2, KEY_EPS, UNIT

    def eps_statistic(self, op, xs, w, ctx):
        values = source_values(xs[0].double(), xs[1].double() if _partial(op) else None)
        return values.pow(2).mean(tuple(range(3, values.dim())), keepdim=True), KEY_EPS, 0.0     # as `source_keys`

    @staticmethod
    def depth_read(graph: Graph, stack: Tensor, name: str, partial: Tensor | None = None, query: str | None = None,
                   zero_init: bool = True, positions: Mono | None = None, uses: Mono | None = None,
                   base_uses: int | None = None) -> Tensor:
        """A learned softmax mixture over the entries of the depth ``stack`` (and the in-block ``partial`` sum, one more
        source). ``query``: the pseudo-query's parameter name (default ``name``); ``zero_init``: start it at zero
        (exactly uniform weights at init, as AttnRes requires). ``positions``: P_eff of the query's gradient (default:
        the graph's ``positions``). ``uses`` is its hard per-step outer-product count (default: the graph's);
        ``base_uses``: as `Linear.linear`'s."""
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
                         **declared_positions(graph, stack, positions),
                         uses=graph._parameter_uses(stack, stack.dims, uses, name, base_uses))

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])  # a mixture of the stack's sources

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    def param_roles(self, op):
        return ("in",) * len(op.param.shape)                # the query is summed against every source's unit key

    def carried(self, op):
        return op.inputs                    # mixes the sources' coordinates

    def dependence(self, op):
        return Dependence()     # the state over n (a random query: within a constant of it), whatever the sources' law

    # ----- structural zeros: the weights are never zero; the query's gradient vanishes with the sources ---------------
    def forward_zero(self, op, z, pz):
        return all(z)

    def backward_zero(self, op, z, pz):
        return [False] * len(op.inputs), all(z)

    def flat_at(self, op, values, graph):
        # one source at every block (the start alone: no push on the stack, no partial): its weight is 1 whatever the
        # logits, so the query's gradient is exactly zero
        one = not _partial(op) and not stream_updates(Graph.stream_of(op.inputs[0]), graph)
        return [False] * len(op.inputs), one and op.param is not None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d) or (dp and not all(z1))

    def init_parity(self, op, xs, sweep):
        # the logits w . u_s over the growing features, CLT: exactly zero at a zero query; a random one is the read's
        # own parameter (`Graph._param` refuses a reused name), which no key reads. The query gradient's feature sum
        # that reads this verdict states its own premises (`GRADIENT`)
        zero = op.param.name in sweep.out.zero
        if grown := tuple(d for d in op.param.shape if provenance.grows((d,))):
            reason = "a zero query: exactly zero logits" if zero else f"keys independent of {op.param.name}"
            sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, grown, (), (), reason,
                                                                 of_output=False))
        if zero:                                # uniform weights: a fixed linear combination of the sources
            return functools.reduce(provenance.par_merge, xs)
        return provenance.par_generic(*xs)

    def constants(self, op, step):
        from .dependence import zero_unless
        return zero_unless((source_values(*step.constants) != 0).any(2), step.out_shape)     # every source zero there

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
        return certified.product([(Fraction(math.prod(ctx.base_size(dim) for dim in op.output.dims)), Fraction(-1, 2))])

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
        counts = builder.use_counts(node.name, feature_axis=feature_axes)
        t = builder.g.depth_read(stack.tensor, node.name, partial=None if partial is None else partial.tensor,
                                 query=query.param, zero_init=builder.is_zero(query.param),
                                 uses=builder.factor(*counts), base_uses=counts[0])
        return Value(t, stack.axes[:2] + stack.axes[3:])

    def conformance_case(self):
        return attnres_case(axes=("width",))


def _whole(count: float, what: str) -> int:
    """``count`` as the whole number a build has of ``what``; refused otherwise (a ratio no build realises)."""
    if count < 1 or not math.isclose(count, round(count), rel_tol=1e-9):
        raise DerivationError(f"{what} at the build: {count:g} is no positive whole count")
    return round(count)


def most_sources(op, graph: Graph, ratios) -> int | None:
    """The sources the read ``op``'s copy in its stack's last block mixes at the build ``ratios`` (to the base's), its
    most: the start, the entries pushed before it ((blocks - 1) x the block's pushes, plus the pushes its stack input
    is behind in the block: all of them for a read after the blocks) and its partial sum. None: the stack's base depth
    is unknown."""
    start = stack_start(op.inputs[0])
    base = graph.base_depths.get(start.output.name)
    if base is None:
        return None
    blocks = _whole(base * stack_depth(op.inputs[0]).factor(ratios), f"{start.output.name}'s blocks")
    behind, stack = 0, op.inputs[0]
    while stack.producer is not start:
        behind, stack = behind + 1, stack.producer.inputs[0]
    return 1 + (blocks - 1) * len(stream_updates(start.output, graph)) + behind + (len(op.inputs) - 1)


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
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out", zero_init=zero_init), "ln_f"), vocab, "unembed"),
           CROSS_ENTROPY)
    return g


ATTNRES_BASE = (("vocab", 64), ("d_model", 32), ("heads", 2), ("head_dim", 16), ("d_ff", 64))
# the finite-size allowance (`validate.off`) of the transformer width check at the same settings: d_model 32-256 with a
# fixed head count, where a pre-norm block's slopes still carry its subleading terms
ATTNRES_SIZES = 0.3
# the case's settings (`validate.conformance`'s keywords); inits may depend on depth: without a branch multiplier the
# branch outputs' init carries the stack's depth factor
ATTNRES_KWARGS = (("base", dict(ATTNRES_BASE)), ("base_depth", {"stack": 2}), ("batch", 4), ("seq", 16),
                  ("seeds", 24), ("gradient_scale", "init"), ("init_independent_of", ()))


def attnres_case(axes: tuple[str, ...] = ("width", "depth"), optimizers: tuple[str, ...] = ("adam", "muon")):
    """The conformance case of the depth-mixing primitives: `attnres_graph` (Kimi K3's configuration: zero queries, no
    depth multiplier, so the branch outputs' init carries the depth factor) along width and depth (blocks), Adam and
    Muon, gradients compared at init, the tolerance of the transformer width check (0.3). The three primitives share
    the graph, so each measures part of it: depth_read width (Adam and Muon), depth_push depth (Adam), depth_stack
    depth (Muon). Expected deviations, measured and explained (`_deviations`): along depth, the pushed stack's
    recorded entries; along width, two the plain pre-norm transformer shows at the same settings. Its 2-8 blocks are
    below the depth range of the queries' eps reading (`solve.EARLIEST_DEPTH`): their damped rows are undetermined
    there, checked at 8-32 by `test_attnres_query_eps_holds_from_eight_blocks`."""
    from ..validate import ConformanceCase, Miss
    return ConformanceCase(graph=attnres_graph, allowance=ATTNRES_SIZES, axes=axes, optimizers=optimizers,
                           kwargs=ATTNRES_KWARGS,
                           deviations=functools.cache(lambda: _deviations(axes, dict(ATTNRES_KWARGS))),
                           misses=(Miss("depth", _DEPTH_MISS),) if "depth" in axes else ())


_ENTRIES = ("the executor records a depth stack as its entries side by side, not as the state (their sum) the engine's "
            "scale stands for: over n uncorrelated entries (`depth_push.UNCORRELATED`) their RMS is the state's over "
            "n^1/2")
_DEPTH_MISS = ("at 2-8 blocks the attention reads' queries' gradients sit above their finite-depth predictions "
               "(`state_direction_bends`), `read_attn0` by +0.31 ± 0.06 and `read_attn1` by +0.19 (an attention "
               "branch's backward gain and its positions' dependent gradients are not derived); block 1's attention "
               "gradients 0.24 above (Adam), block 0's read changes 0.3 above (Muon)")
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
    from ..validate import _unrefused
    from ..solve import derive_for
    from ..torch_model import AxisRatios, GraphModel, Shape
    d = derive_for(graph, optimizer, init_independent_of=init_independent_of)
    rules = _unrefused(parameterize(d, optimizer))
    (logits,) = graph.loss_inputs
    (op,) = (op for op in graph.ops if op.param is not None and op.param.name == gain)
    bend = []
    for ratio in ratios:
        model = GraphModel(graph, d, rules, Shape(base, AxisRatios({"width": float(ratio)}), base_depth))
        rms, vocab = model.predicted_rms(seq)[logits.name][0], model.ctx.numel(logits.dims)
        bend.append(0.5 * math.log1p(batch * seq * rms ** 2 * (1 - 1 / vocab) / model.ctx.numel(op.output.dims)))
    return float(np.polyfit(np.log(ratios), bend, 1)[0])


def final_gain_mean(graph, optimizer, kwargs: dict, gain: str = "ln_f") -> tuple:
    """`FINAL_GAIN_MEAN` on ``gain``'s gradient along width, offset by its derived bend (`final_gain_bend`) at a
    conformance case's settings (``kwargs``, `validate.conformance`'s), the init rendered for ``optimizer``: on its
    gradient row and on its damped statistic (a vector's: Adam's sqrt(v), the gradient's degree). A case passes one
    optimizer for all its runs: the bend is the same under each of its optimizers
    (`test_final_gain_bend_is_the_same_under_each_case_optimizer`)."""
    from ..validate import DEFAULT_RATIOS, Deviation
    bend = final_gain_bend(graph, optimizer, gain, kwargs["base"], kwargs.get("base_depth", {}),
                           kwargs["batch"], kwargs["seq"], kwargs.get("ratios", DEFAULT_RATIOS),
                           kwargs.get("init_independent_of", ("depth",)))
    return tuple(Deviation(quantity, gain, "upper", FINAL_GAIN_MEAN, axis="width", offset=bend, derived=True)
                 for quantity in ("param", "damped"))


STATE_SHARE = ("at these depths a query's sources are not yet a dominant start beside its writes' sum "
               "(`STATE_DIRECTION`): per block the share of their mean square its gradient sees (`key_share`: the part "
               "orthogonal to the state and the keys' cosines, `ORTHOGONAL_KEYS`) falls to its depth exponent from "
               "above, block 1's read of the start alone has no gradient, and the blocks' copies pool by their "
               "consumers' gradients (`query_moments`), larger at the early blocks than the representative's")


SHARE_TOLERANCE = 0.002    # `key_share`'s quadrature: its relative standard error (a slope error ~0.001)
SHARE_ENTRIES, SHARE_MAX_DRAWS = 1 << 22, 1 << 18       # key entries drawn per batch (32 MB), draws at most


def key_share(rms, features: int, cosines: bool = True) -> float:
    """E|sum_s (g . v_s) u_s|^2 / (N^2 A), A = sum_s r_s^2, per unit of g's isotropic source's variance: the share of
    the sources' mean square (RMS ``rms``, N ``features``) a query's gradient sees, g isotropic off their sum. With M =
    sum_s r_s u_s u_s^T over the unit keys and h = sum_s r_s u_s it is (tr M^2 - |M h|^2 / |h|^2) / A. Orthogonal keys
    (not ``cosines``): 1 - sum r^4 / A^2. Independent spherical keys: E tr M^2 = A + ((sum r)^2 - A) / N exactly
    (unit keys; Gaussian ones before normalisation add 2 A / N), the share's mean by quadrature over the keys' law at
    any n and N, that trace its control variate (one seeded realisation, its standard error within `SHARE_TOLERANCE`, else
    refused)."""
    import numpy as np
    r = np.asarray(rms, dtype=float)
    total = float(r @ r)
    if len(r) == 1:
        return 0.0          # the projection removes the one source
    if not cosines:
        return 1 - float((r ** 4).sum()) / total ** 2
    trace = total + (r.sum() ** 2 - total) / features
    rng, shares, traces = np.random.default_rng(0), np.empty(0), np.empty(0)
    batch = max(2, SHARE_ENTRIES // (len(r) * features))
    while True:
        keys = rng.standard_normal((batch, len(r), features))
        keys /= np.linalg.norm(keys, axis=2, keepdims=True)
        h = np.einsum("s,ksn->kn", r, keys)
        state = (h ** 2).sum(1)
        if not state.all():
            raise ValueError(f"key_share: a draw's sources sum to zero ({len(r)} sources, {features} features): the "
                             "read has no direction to project off")
        moved = np.einsum("s,ksn,ks->kn", r, keys, np.einsum("ksn,kn->ks", keys, h))
        drawn = np.einsum("s,t,kst->k", r, r, np.einsum("ksn,ktn->kst", keys, keys) ** 2)
        traces = np.append(traces, drawn)
        shares = np.append(shares, drawn - (moved ** 2).sum(1) / state)
        # the trace's known mean as a control variate: the share's error is mostly the draws' trace's
        beta = np.cov(shares, traces)[0, 1] / traces.var(ddof=1)
        corrected = shares - beta * (traces - trace)
        share = corrected.mean() / total
        if corrected.std(ddof=1) / np.sqrt(len(corrected)) / total <= SHARE_TOLERANCE * share:
            return float(share)
        if len(shares) >= SHARE_MAX_DRAWS:
            raise ValueError(f"key_share: the quadrature's relative standard error exceeds {SHARE_TOLERANCE} at "
                             f"{SHARE_MAX_DRAWS} draws ({len(r)} sources, {features} features)")


def query_moments(model, start, seq: int, cosines: bool = True) -> dict[str, list[tuple[float, float]]]:
    """Per read of the stack ``start`` starts, by query: each block's copy's (consumer gradient's mean square,
    `key_share` of its sources at their predicted RMS: the start, the entries written so far and the partial sum),
    their product the query's gradient's mean square over N, in units of the gradient after the reads behind the
    blocks' normalisers. The gradients follow the forward's stated model backward, at init: a read sends each source
    its consumer's gradient over the sources' summed mean square, less the normaliser's 1 / N; a branch's backward
    gain is its forward one, its write's mean square over its unit input (exact for a linear branch; a nonlinearity's
    or an attention's own constant is not derived); gradients from distinct reads add in mean square. Models branches
    each written after its own read onto a growing partial sum, and one read after the blocks."""
    from ..roles import blocks
    block = blocks(model.graph)[start.output.name]
    rms = model.predicted_rms(seq)
    reads = [op for op in model.graph.ops if op.kind == DepthRead.kind and stack_start(op.inputs[0]) is start]
    inside = [op for op in reads if op in block.ops]
    written = list(zip(*(rms[update.inputs[1].name] for update in block.updates)))
    features = model.ctx.numel(start.output.dims)
    keep = 1 - 1 / features         # a normaliser's backward projects its input's direction out

    def sources(read, layer):
        entries = [x for layer_entries in written[:layer] for x in layer_entries]
        return [rms[start.inputs[0].name][0], *entries, *(rms[t.name][layer] for t in read.inputs[1:])]

    def sends(gradient, read, layer):
        return keep * gradient / sum(x * x for x in sources(read, layer))

    after = [op for op in reads if op not in block.ops]
    if len(after) != 1:
        raise ValueError(f"{start.output.name}: query_moments models one read after the blocks, not {len(after)}")
    moments = {op.param.name: [(1.0, key_share(sources(op, len(written)), features, cosines))] for op in after}
    entry = sum(sends(1.0, op, len(written)) for op in after)       # what each entry of a block gets from later reads
    for op in inside:
        moments[op.param.name] = []
    for layer in reversed(range(len(written))):
        partials = [sum(rms[t.name][layer] ** 2 for t in op.inputs[1:]) for op in inside]
        partials.append(sum(x * x for x in written[layer]))
        if any(later < earlier for earlier, later in zip(partials, partials[1:])):
            raise ValueError(f"{start.output.name}: query_moments models branches written onto a growing partial sum")
        branch, sent = entry, 0.0       # the gradient at the branch's write: the pushed sum's and the later partials'
        for k, op in reversed(list(enumerate(inside))):
            gradient = (partials[k + 1] - partials[k]) * branch
            moments[op.param.name].insert(0, (gradient, key_share(sources(op, layer), features, cosines)))
            sent += sends(gradient, op, layer)
            if len(op.inputs) > 1:
                branch += sends(gradient, op, layer)
        entry += sent
    return moments


def state_share(moments: list[tuple[float, float]]) -> float | None:
    """`STATE_SHARE`: 1/2 log of the blocks' mean of a query's gradient's mean square (`query_moments`), as the
    measurement pools its copies. None where no copy has a gradient (one source)."""
    pooled = sum(gradient * share for gradient, share in moments) / len(moments)
    return 0.5 * math.log(pooled) if pooled else None


def state_direction_bends(graph, optimizer, kwargs: dict) -> dict[str, float]:
    """`STATE_SHARE`'s bend of each query's gradient slope along depth at a conformance case's settings (``kwargs``),
    by query: the least-squares slope of `state_share` over the ratios, less the depth exponent the derivation gives
    the query's init gradient over the gradient after the stack's last read's consumer (`query_moments`' unit). A query
    without a gradient at some ratio, or of a stack `query_moments` does not model, has none."""
    import numpy as np
    from dataclasses import replace
    from ..assumptions import GradientScale
    from ..parameterization import parameterize
    from ..validate import _unrefused
    from ..solve import derive_for, evaluate_resolved
    from ..torch_model import AxisRatios, GraphModel, Shape
    from ..validate import DEFAULT_RATIOS
    d = derive_for(graph, optimizer, init_independent_of=kwargs.get("init_independent_of", ("depth",)))
    init = evaluate_resolved(d.graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                             d.evaluated_factors)
    rules_, ratios = _unrefused(parameterize(d, optimizer)), kwargs.get("ratios", DEFAULT_RATIOS)
    models = [GraphModel(graph, d, rules_, Shape(kwargs["base"], AxisRatios({"depth": float(ratio)}),
                                                 kwargs.get("base_depth", {}))) for ratio in ratios]
    bends = {}
    for start in (op for op in graph.ops if op.kind == DepthStack.kind):
        by_model = [query_moments(model, start, kwargs["seq"]) for model in models]
        last = [op for op in graph.ops if op.kind == DepthRead.kind and stack_start(op.inputs[0]) is start][-1]
        (consumer,) = (op for op in graph.ops if last.output in op.inputs)      # `query_moments`' unit
        for query in by_model[0]:
            shares = [state_share(moments[query]) for moments in by_model]
            if None not in shares:      # a query whose copies read one source at some ratio has no gradient there
                ray = {"depth": Fraction(1)}
                exponent = init.params[query].grad.at(ray) - init.grad[consumer.output.name].at(ray)
                bends[query] = float(np.polyfit(np.log(ratios), shares, 1)[0]) - float(exponent)
    return bends


def _deviations(axes: tuple[str, ...], kwargs: dict) -> tuple:
    """The known deviations along ``axes`` (`validate.Deviation`): along depth, the pushed stack's forward, recorded as
    its entries (`_ENTRIES`: offset by the stack's entries' count to the -1/2), and each query's gradient
    (`STATE_SHARE`: offset by its bend, derived under `STATE_DIRECTION` and `ORTHOGONAL_KEYS`, on the side of its
    sign, `state_direction_bends`); along width, the final gain's gradient (`final_gain_mean`, at the case's settings
    ``kwargs``) and the head's change (also the plain transformer's)."""
    from ..calculus import ADAM
    from ..validate import Deviation
    g = attnres_graph()
    (push,) = (op for op in g.ops if op.kind == "depth_push")
    entries = stack_depth(push.output).get("depth")
    depth = (Deviation("forward", push.output.name, "upper", _ENTRIES, axis="depth", offset=-float(entries) / 2,
                       derived=True),)
    if "depth" in axes:
        depth += tuple(Deviation("param", query, "lower" if bend > 0 else "upper", STATE_SHARE, axis="depth",
                                 offset=bend, derived=True,
                                 premises=(STATE_DIRECTION, ORTHOGONAL_KEYS))
                       for query, bend in state_direction_bends(g, ADAM, kwargs).items() if bend)
    if "width" not in axes:
        return depth if "depth" in axes else ()
    width = (*final_gain_mean(g, ADAM, kwargs), Deviation("delta", "unembed", "upper", HEAD_CHANGE, axis="width"))
    return (depth if "depth" in axes else ()) + width
