"""pool: learned softmax pooling over blocks of r consecutive positions, per channel:

    out_i[c] = sum_{j in block i} softmax_j(z_j[c] + B_{j mod r}[c]) v_j[c]

with values v and logits z (two activations of the same dims, e.g. two linear maps of the stream) and an optional
learned positional bias B (dims (block, *channels), the block a Dim of size r). With ``overlap`` each output pools 2r
entries: the current block from the second half of the last channel dim of v / z and the previous block from the first
half (DeepSeek-V4's CSA compressor; the first block's previous entries are empty), so the output's last dim is half the
input's. Executed (batch, T, *d) -> (batch, T // r, *d): causal at block granularity (output i reads blocks i and
i - 1 only; a consumer sees it once the block is complete, `keymask` mode "blocks").


General: DeepSeek-V4's compressed KV (CSA r = 4 overlapped, HCA r = 128) and V4.1's CSA2 (r = 2, 1, no overlap, no
bias); attention pooling over fixed windows of tokens, patches or frames (learned per-channel pooling, Set-Transformer
style pooling at a fixed group size, token merging by learned weights); r = 1 is the identity.

Theory, per channel a convex combination of n = r (2r) entries (claims.CONVEX_MEAN_PLUS_NOISE): at init (spread
weights, claims.BLOCK_SOFTMAX_WEIGHTS) independent positions average down by n^-1/2 and a common part is kept (the
values' independence across positions is `Assumptions.value_independence`, as for attention); the logits' gradient and
the weights' change are the softmax derivative (claims.BLOCK_SOFTMAX_DERIVATIVE): g + x - size and dz - size; the
values' gradient is the weight times g (g - size, exact per entry: every value entry feeds one output entry); the
weights' change acts on the values coherently over the block in training (activation alignment, as attention's). The
bias B is a vector parameter (no fan-in): a logit, O(1) at init and O(1) per step at most; its gradient per position
is the logits'. The number of the pooled tensor's positions is T / r: the per-op ``positions`` of a linear reading it
(the P_eff its weight gradient sums over) is the graph's over the ratio, which the builder of that linear must pass.
"""
from __future__ import annotations

import math

import numpy as np

from .. import provenance, rulelang, rules
from ..assumptions import (JOINT_CAPTURE_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, TRAINED_GAIN_READING, Coherence, JointLaw,
                           Stated)
from ..capture import Law, averaged
from ..graph import DENSE, Dim, Graph, Tensor, as_dims
from ..errors import DerivationError
from ..lipschitz import OpBound, extent, least
from ..position_cov import PositionCov
from ..rulelang import (COHERENT_AVERAGE, DX, G, NOTHING, UPDATE, X, Cat, Change, Do, Expr, Flag, If, Prune, Regime,
                        Require, Str, Sum, Term, Var, averaged_product_delta, claim, common_part, present, semantics)
from .base import (Accumulation, Dependence, PositionMap, Primitive, Sums, backward_coherence, rescaled,
                   weight_gradient, weight_std)

SPREAD_POOLING = Stated(
    "spread pooling",
    "a softmax pooling's weights are spread over its block (logits whose range is O(1), as at init: each weight "
    "~ 1/n, sum w^2 ~ 1/n); sharp pooling (weights on O(1) of the n entries) keeps the values' independent part (an "
    "output up to n^1/2 larger) and its derivatives O(1) instead of ~1/n: the rules then under-estimate. Only a growing "
    "block size makes this an exponent; at a fixed r it is a constant. The derivative readings also take the values "
    "not concentrated on their weighted mean (their centred part at their own scale)",
    consequence=("convex_mean_plus_noise", "block_softmax_weights"))


SIZE = Var("block_size")        # how the entries pooled per output grow (2r with overlap: the same exponent)
WEIGHT = Term(claim("BLOCK_SOFTMAX_WEIGHTS", size=SIZE), 0, 1)


def _moved(change: Expr) -> Expr:
    """The weights' change from a change of the logits (or of the bias)."""
    return present("BLOCK_SOFTMAX_DERIVATIVE", v=change, size=SIZE)


class Pool(Primitive):
    kind = "pool"
    first_step_excluded = (
        "its output has T / ratio positions while StepConstants.uses remains batch * seq_len; its softmax-weight "
        "and centered-value second moments depend on the logits and positional bias laws; "
        "overlap also gives the boundary block a different number of finite entries")

    def axis_links(self, op):
        # values, logits: same dims; the output: theirs, its last halved with overlap; a bias (block, *values.dims)
        rank = len(op.output.dims)
        kept = rank - 1 if op.attrs["overlap"] else rank
        links = [[("out", k), ("in", 0, k), ("in", 1, k)] for k in range(kept)]
        if op.attrs["overlap"]:
            links.append([("in", 0, rank - 1), ("in", 1, rank - 1)])
        if op.param is not None:
            for k in range(rank):
                links[k].append(("param", "out_dims", k + 1))
        return links

    assumes = (SPREAD_POOLING, PRODUCT_CHANGE_MOMENTS)
    normalises = (SIZE, (1,))                   # the bias, its parameter, adds to the logits

    builders = ("pool",)

    sums = Sums.DECLARED

    def position_map(self, op):
        return PositionMap(changes=True)

    def output_layout(self, op):
        # (batch, T, *dims) -> (batch, T // r, *out dims): the position axis floor-divided by the block size
        x = op.inputs[0]
        layout = x.physical_layout
        if layout is None or len(layout) != 2 + len(x.dims) or layout[0] != "batch" or layout[2:] != x.dims:
            return None
        return ("batch", ("floordiv", layout[1], op.attrs["block"]), *op.output.dims)

    def own_stated(self, op, assumptions=None):
        return super().own_stated(op, assumptions) + (
            () if assumptions is None else rules.value_change_stated(semantics.quantity(SIZE, op), assumptions))

    @staticmethod
    def pool(graph: Graph, values: Tensor, logits: Tensor, block: Dim, name: str, overlap: bool = False,
             bias: bool | str = True, out: Dim | tuple[Dim, ...] | None = None, zero_init: bool = True) -> Tensor:
        """Softmax pooling of ``values`` with ``logits`` (same dims) over blocks of r positions, r the size of the
        ``block`` dim (fixed, or growing along a compression axis: its size is the ratio). ``overlap``: each output
        also pools the previous block (the current one from the second half of the last channel dim, the previous
        from the first), so ``out`` (the output dims) must halve that dim. ``bias``: a learned positional bias of dims
        (block, *channels) added to the logits (True: named ``{name}_bias``; a str: that name; False: none), zero at
        init by default (uniform pooling)."""
        graph._same(values, logits)
        if out is None:
            if overlap:
                raise ValueError(f"pool {name}: with overlap the output halves the last channel dim; give out")
            out = values.dims
        out = as_dims(out)
        if len(out) != len(values.dims) or out[:-1] != values.dims[:-1] or (not overlap and out != values.dims):
            raise ValueError(f"pool {name}: output dims {out} do not fit the values' {values.dims}")
        param = None
        if bias:
            param = graph._param(bias if isinstance(bias, str) else f"{name}_bias", (block,) + values.dims,
                                 zero_init=zero_init)
        uses = graph._parameter_uses(logits, logits.dims, name=param.name) if param is not None else None
        return graph._op(Pool.kind, (values, logits), out, name, param=param, block=block, overlap=overlap, uses=uses)

    def capture_law(self, op, laws, scales):
        if scales.assumptions.capture_joint_law is JointLaw.UNKNOWN:
            return Law.UNKNOWN
        return averaged(laws[0])

    def capture_inputs(self, op, laws, scales):
        return (0,)

    def capture_stated(self, op, laws, scales):
        return (JOINT_CAPTURE_INDEPENDENCE,) if self.capture_law(op, laws, scales) is not Law.UNKNOWN else ()

    def gradient_positions(self, op, graph):
        return graph.positions - semantics.quantity(SIZE, op)          # T / r blocks

    def sum_rule(self, op, d):
        """Over a block's n slots: the softmax's normaliser (positive terms: aligned), the weighted values (terms the
        spread weight times a value, their gain the forward and change rules': a trained reading once the values,
        logits or bias change) and, backward, the softmax's sum_j p_j (g v)_j (`backward_coherence`); a positional
        bias's gradient: slot j's over the batch x T / r blocks, 1 / r of the logits' uses."""
        size, (values, logits), out = semantics.quantity(SIZE, op), op.inputs, op.output.name
        weight = semantics.quantity(WEIGHT, op)
        changes = [d.delta.get(t.name) for t in op.inputs] + [None if op.param is None else d.params[op.param.name].mu]
        trained = (TRAINED_GAIN_READING,) if any(c is not None for c in changes) else ()
        sums = (Accumulation("denominator", size, rules.aligned_gain(size, Coherence.ALIGNED)),
                Accumulation("pooled values", size, d.trained(out) - weight - d.trained(values.name),
                             (SPREAD_POOLING,) + trained))
        if d.grad.get(out) is not None and d.grad.get(logits.name) is not None:
            how, stated = backward_coherence(d)
            sums += (Accumulation("weighted gradient", size, rules.aligned_gain(size, how), stated),)
        if op.param is not None and op.param.trainable:
            # share 1 / r, overlap or not: slot j's entry reads slot j of every block, each in one output (its half)
            sums += (weight_gradient(op, d, self.gradient_positions(op, d.graph), -size),)
        return sums

    # ----- theory ----------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "pool",
        # a convex combination of the block's values: their common part (relative size n^-beta/2, value_independence;
        # the whole scale where the logits meet the values, `rules.average_coherence`, the bound of
        # claims.ATTEND_COHERENT_BOUND per channel) is kept, the rest averages down by n^-1/2
        # (claims.CONVEX_MEAN_PLUS_NOISE)
        forward=Do(Regime(1, "logits"), Do(If(Flag("owns_param"), Regime(None, "positional bias"), NOTHING), Prune(
            claim("CONVEX_MEAN_PLUS_NOISE", size=SIZE, noise=X,
                  mean=Sum(X, If(COHERENT_AVERAGE, common_part(SIZE, "aligned"),
                                 common_part(SIZE, Str("value_independence")))))))),
        # a logit (or bias) change moves the weights by the softmax derivative (claims.BLOCK_SOFTMAX_DERIVATIVE); the
        # change of the average as attention's (`averaged_product_delta`)
        delta=Do(Require(Change(1), "logits' change of {kind} {name} must be O(1)"),
                 Do(Require(UPDATE, "positional bias's change of {kind} {name} must be O(1)"),
                    averaged_product_delta(WEIGHT, Cat(_moved(Change(1)), _moved(UPDATE)), X, DX, SIZE))),
        # dv_j = p_j g (each value entry feeds one output entry); dz_j = p_j (v_j - out) g, the softmax derivative of
        # the values times g
        backward=(Sum(G, WEIGHT), Term(claim("BLOCK_SOFTMAX_DERIVATIVE", v=Sum(G, X), size=SIZE), 0, 1)),
        # the bias's gradient (per position) is the logits': p_j (v_j - out) times the output gradient
        param_activation=Term(claim("BLOCK_SOFTMAX_DERIVATIVE", v=X, size=SIZE), 0, 1))
    claims = rule_set.claims()

    def param_roles(self, op):
        return ("out",) + ("diag",) * (len(op.param.shape) - 1)     # a logit per block slot, per channel

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # linear in the values; the logits and the bias pinned

    def linear_inputs(self, op):
        return (0,)  # softmax(logits)-weighted sums of the values

    def carried(self, op):
        return () if op.attrs["overlap"] else op.inputs[:1]    # per channel (overlap: two halves into one)

    def dependence(self, op):
        # claims.CONVEX_MEAN_PLUS_NOISE: the logits' weights fixed given the values (and, over a fixed block, the input
        # they share, as attend's), averaged over the block (2r entries with overlap: the same exponent). Values and
        # logits of one input meet across the block through its Gram: softmax(z) v ~ mean(v) + Cov_j(z_j, v_j), whose
        # covariance is Theta(1) for Theta(1) logits (exact for jointly Gaussian ones), read coherent; logits
        # shrinking as the block grows leave it an upper bound (an issue)
        size = op.attrs["block"].size
        return Dependence(((0, 1),), averaged=size, given_input=not provenance.count_grows(size), across=((0, 1),),
                          logits=op.inputs[1], across_moment=True)

    # ----- structural zeros: sum_j w_j v_j, w = softmax(z + B) is never zero ------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False, z[0]], (z[0] if op.param is not None else None)

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or ((d[1] or dp) and not z1[0])         # dw v1 + w0 dv

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], provenance.par_generic(xs[1]))

    def lipschitz(self, op, xs, weight, ctx):
        # per output channel: |sum_j p_j dv_j| <= max_j |dv_j| (p fixed), and a logit change moves it by
        # Cov_p(dz, v) <= max_j |dz_j| max_j |v_j| (Popoviciu); sum_c max_j u_j[c]^2 over the m pooled positions is at
        # most min(m, D_out) times a position's sum of squares: RMS factor sqrt(min(m, D_out) D_in / D_out). The bias
        # is measured as columns (its largest per-channel RMS over its S slots), so max |db| <= sqrt(S) times it
        d_in, d_out = extent(ctx, op.inputs[0].dims), extent(ctx, op.output.dims)
        m = extent(ctx, (op.attrs["block"],)) * (2 if op.attrs["overlap"] else 1)
        spread = (least(m, d_out) * d_in / d_out) ** 0.5
        v = xs[0]
        top = v.size_in("max")
        slots = None if weight is None else extent(ctx, op.param.shape[:1]) ** 0.5
        return OpBound(("rms", "rms"), (spread, spread * top), least(top, spread * v.size_in("rms")),
                       weight=None if weight is None else slots * top, also={"max": top})

    def constants(self, op, step):
        from .dependence import zero_unless
        _, values, _, finite = _slots(op, step)
        return zero_unless((values & finite).any(2), step.out_shape)

    def demand(self, op, step, out):
        # the block gather (`blocks`) places each value and logit in a slot of its block; each output is the softmax
        # mixture over its block's slots (`dependence.softmax_rows`); the bias is added to the gathered logits
        import torch
        from .dependence import copies, gather_demand, softmax_rows
        ratio, overlap = step.ctx.size(op.attrs["block"]), op.attrs["overlap"]
        value_index, values, logit_index, finite = _slots(op, step)
        slots = out.unsqueeze(2)
        read_values = slots & finite
        read_logits = softmax_rows(slots.expand(finite.shape), finite, 2, read=values)
        ins = [gather_demand([value_index], read_values, step.shapes[:1])[0],
               gather_demand([logit_index], read_logits, step.shapes[1:])[0]]
        if op.param is None:
            return ins, None
        zeros = [torch.zeros(s, dtype=torch.float64) for s in step.shapes]
        (bias_index,), _ = copies(lambda ws: blocks(*zeros, ratio, ws[0], overlap)[1], [step.w_shape])
        return ins, gather_demand([bias_index], read_logits, [step.w_shape])[0]

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        return pool(xs[0], xs[1], ctx.size(op.attrs["block"]), w, op.attrs["overlap"])

    def predict(self, op, xs, ctx):
        """Output i averages its slots S_i (its block; with overlap the previous block's other channel half too) by
        softmax weights of i.i.d. logits: K'_ii = s Sum_a K_aa + q Sum_{a != b} K_ab (s = E w^2, q = E w_a w_b), and for
        i != k Sum_{a, b} E[w_a w_b] K_ab over slots of one channel half (other halves are other features). Without a
        bias the outputs' weights are independent (their means 1 / n); a bias shared by the blocks correlates aligned
        slots (`softmax_moments.overlap`). Outputs whose slots read alike input groups are exchangeable."""
        from ..softmax_moments import overlap, sum_p2
        x, z = xs
        if not np.all(z.power == z.power[0]):
            raise DerivationError(f"{op.output.name}: logits of unequal powers across positions, which the pooled "
                                  "softmax's i.i.d. logit law does not read")
        r, two = ctx.size(op.attrs["block"]), op.attrs["overlap"]
        outputs = x.positions // r
        if not outputs:
            raise DerivationError(f"{op.output.name}: {x.positions} positions hold no complete block of {r}")
        bias = 0.0 if op.param is None else weight_std(op, ctx)
        sigma = math.hypot(math.sqrt(z.power[0]), bias)
        # per output and half: its slots' positions (-1: none, before the first block)
        start = np.arange(outputs)[:, None] * r + np.arange(r)
        slots = np.stack([start - r, start] if two else [start])
        slots[slots < 0] = -1
        count = (slots >= 0).sum(axis=(0, 2))
        if bias and len(set(count)) > 1:
            raise DerivationError(f"{op.output.name}: overlapped pooling with a positional bias: the first block's "
                                  f"{r} weights and the others' {2 * r} share the bias, a joint moment not derived")
        k = x.matrix()
        # distinct outputs read distinct positions of a half (and one output's cross entry is between sequences): the
        # values' cross entries
        c = x.cross[np.ix_(x.groups, x.groups)]
        shared = np.zeros((outputs, outputs))
        aligned = np.zeros((outputs, outputs))
        for half in slots:
            seen = half >= 0
            index = np.where(seen, half, 0)
            onto = np.zeros((outputs, x.positions))
            np.add.at(onto, (np.repeat(np.arange(outputs), r)[seen.reshape(-1)], half[seen]), 1.0)
            shared += onto @ c @ onto.T                     # Sum over the halves' slot pairs of K_ab
            for j in range(r):
                column = np.where(seen[:, j], index[:, j], 0)
                aligned += np.outer(seen[:, j], seen[:, j]) * c[np.ix_(column, column)]
        read = [slots[:, i][slots[:, i] >= 0] for i in range(outputs)]
        diagonal = np.array([np.diag(k)[a].sum() for a in read])
        own_cross = np.array([np.diag(c)[a].sum() for a in read])        # `shared`'s a = b terms
        n = count.astype(float)
        s = np.array([sum_p2(int(m), sigma).value / m for m in count])
        q = np.where(n > 1, (1 - n * s) / np.maximum(n * (n - 1), 1), 0.0)
        power = s * diagonal + q * (np.diag(shared) - own_cross)
        if bias:
            ov = overlap(int(count[0]), sigma, bias ** 2 / sigma ** 2).value
            m = count[0]
            cross = ov / m * aligned + (1 - ov) / (m * (m - 1)) * (shared - aligned)
        else:
            cross = shared / np.outer(n, n)
        groups = np.where(slots >= 0, x.groups[np.where(slots >= 0, slots, 0)], -1).transpose(1, 0, 2).reshape(outputs, -1)
        out = cross.copy()
        np.fill_diagonal(out, power)
        if outputs == 1 and x.positions > 1:    # one output of several positions: no between-sequence entry (`PositionCov`)
            return PositionCov(np.zeros(1, dtype=np.int64), np.full((1, 1), np.nan), power)
        return PositionCov.from_matrix(out, groups)

    def limit(self, op, model, xs, layer, name):
        """A smooth map of the values (linear), the logits (bounded) and the positional bias (bounded), expanded in the
        width; the blocks and the overlap are fixed index maps along the positions (the output has T / r of them)."""
        values, logits = xs
        block, overlap = model.ctx.size(op.attrs["block"]), op.attrs["overlap"]
        inputs = [values, logits]
        if op.param is not None:
            inputs.append(model.param(op, layer))
        return model.tape.smooth(lambda v, z, *b: pool(v, z, block, *b, overlap=overlap), inputs,
                                 [1, None, None][:len(inputs)], model.act_axes(op.output), name=name, linear=0)

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, Deviation
        base = {"feats": 16, "d": 32, "d2": 64, "block": 2, "classes": 8}
        before = ("the step is the mean loss's over the T / r pooled positions (`validate`): r times the mean over "
                  "the T uses of a parameter before the pool, which its per-use gradient (`rules.param_activation`) "
                  "does not carry (parameter-gradient count lineage): +1 along compression (measured +0.8 to +1.3)")
        pooled = ("used at the T / r pooled positions, which compression shrinks: the use mean of their incoherent "
                  "gradients at init grows as (T / r)^-1/2, +1/2 (measured +0.5 to +0.7; the training reading is 0)")
        # hand-derived offsets (the lineage the engine does not carry, docs/todo.md): r, and (T / r)^-1/2, along
        # compression. W_z measures +1.29, outside +1 + the allowance (1.25): it passes on the k se margin only
        offsets = {before: 1.0, pooled: 0.5}
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, axes=("width", "compression"),
                               kwargs=(("base", base), ("seq", 32), ("batch", 8), ("seeds", 14)),
                               deviations=lambda: tuple(
                                   Deviation("param", name, "lower", reason, axis="compression", offset=offsets[reason])
                                   for name, reason in (("W_in", before), ("W_v", before), ("W_v2", before),
                                                        ("W_z", before), ("W_z2", before), ("pooled_bias", pooled),
                                                        ("pooled_overlap_bias", pooled))))

    # ----- frontend --------------------------------------------------------------------------------------------------
    def traced(self):
        return (pool,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Axis, Value
        values, logits = args[0], args[1]
        if values.axes[1].role != "pos" or values.axes[-1].role != "feat":
            raise FrontendError(f"{node.name}: pool needs (batch, positions, ..., channels)")
        block = builder.dim(*(int(r) for r in builder.literal(node, 2, "ratio")))
        overlap = bool(builder.literal(node, 4, "overlap", False)[0])
        axes = list(values.axes)
        source = axes[1].runtime_position
        if source is not None:
            axes[1] = Axis("pos", runtime_position=("floordiv", source, block))
        if overlap:
            axes[-1] = Axis("feat", builder.dim(*builder.sizes(node, -1)))
        bias = builder.argument(node, "bias", 3)
        name = False
        if bias is not None:
            if bias.kind != "param":
                raise FrontendError(f"{node.name}: the pool's bias must be a parameter used directly")
            name = bias.param
            weight = builder.params[0][name]
            expected = (int(builder.literal(node, 2, "ratio")[0]),) + tuple(builder.shapes(node.args[0])[0][2:])
            if tuple(weight.shape) != expected:
                raise FrontendError(f"{node.name}: bias shape {tuple(weight.shape)} is not (ratio, *channels) "
                                    f"{expected}")
            builder.record_param(name, weight)
        out = builder.g.pool(values.tensor, logits.tensor, block, node.name, overlap=overlap, bias=name,
                             out=builder.feat_dims(axes), zero_init=bool(name) and builder.is_zero(name))
        if name:     # the logits' count, as the builder's: the bias's gradient reads 1 / r of it (`sum_rule`)
            feature_axes = tuple(i for i, axis in enumerate(logits.axes) if axis.role == "feat")
            out.producer.attrs["uses"] = builder.parameter_uses(node.args[1].name, feature_axis=feature_axes)
        return Value(out, axes)


def conformance_graph() -> Graph:
    """A pooling of two linear maps of a dense input over blocks of r positions, plain and overlapped (CSA-style:
    2r entries from the two halves of a doubled channel dim), summed and read out at the T / r pooled positions; the
    block size grows along a ``compression`` axis. The logits' maps start at zero (uniform pooling at init: the spread
    weights the rules assume, exactly; random O(1) logits over a few entries are sharper, see SPREAD_POOLING)."""
    g = Graph()
    feats, d, d2 = g.dim("feats"), g.dim("d", width=1), g.dim("d2", width=1)
    block = g.dim("block", compression=1)
    h = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    plain = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z", zero_init=True), block, "pooled")
    overlapped = g.pool(g.linear(h, d2, "W_v2"), g.linear(h, d2, "W_z2", zero_init=True), block, "pooled_overlap",
                        overlap=True, out=(d,))
    g.loss(g.linear(g.add(plain, overlapped, "pooled_sum"), g.dim("classes"), "W_out"))
    return g


def _slots(op, step):
    """Each output's pool slots (`blocks`): which value and logit entry each slot copies, which values are not exact
    zeros and which logits are not -inf."""
    from .dependence import copies, gather_constants
    ratio, overlap = step.ctx.size(op.attrs["block"]), op.attrs["overlap"]
    (value_index, _), inserted = copies(lambda xs: blocks(*xs, ratio, None, overlap)[0], step.shapes)
    values = gather_constants([value_index], inserted, step.constants[:1]) != 0
    (_, logit_index), inserted = copies(lambda xs: blocks(*xs, ratio, None, overlap)[1], step.shapes)
    finite = gather_constants([logit_index], inserted, step.constants[1:]) != float("-inf")
    return value_index, values, logit_index, finite


def pool(values, logits, ratio: int, bias=None, overlap: bool = False):
    """Softmax pooling over blocks of ``ratio`` positions, per channel (`Pool`): values, logits (batch, T, *d) ->
    (batch, T // ratio, *d) (the last dim halved with ``overlap``); ``bias``: (ratio, *d) added to the logits. Trailing
    positions of an incomplete block are dropped."""
    import torch
    v, z = blocks(values, logits, ratio, bias, overlap)
    return (torch.softmax(z, dim=2) * v).sum(dim=2)


def blocks(values, logits, ratio: int, bias=None, overlap: bool = False):
    """The values and (biased) logits of each output's pool, (batch, T // ratio, slots, *d): its block's positions,
    with ``overlap`` the previous block's first half-channels (none before the first: values 0, logits -inf)."""
    import torch
    B, T = values.shape[:2]
    blocks = T // ratio
    shape = (B, blocks, ratio) + tuple(values.shape[2:])
    v = values[:, :blocks * ratio].reshape(shape)
    z = logits[:, :blocks * ratio].reshape(shape)
    if bias is not None:
        z = z + bias
    if overlap:
        half = v.shape[-1] // 2
        prev_v = torch.cat([torch.zeros_like(v[:, :1, ..., :half]), v[:, :-1, ..., :half]], dim=1)
        prev_z = torch.cat([torch.full_like(z[:, :1, ..., :half], float("-inf")), z[:, :-1, ..., :half]], dim=1)
        v = torch.cat([prev_v, v[..., half:]], dim=2)
        z = torch.cat([prev_z, z[..., half:]], dim=2)
    return v, z
