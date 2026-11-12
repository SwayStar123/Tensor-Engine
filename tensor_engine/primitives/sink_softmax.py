"""sink_softmax: a softmax over the keys with a learned logit b per row of the scores' features (e.g. per head) added
to the denominator only:

    p_k = exp(s_k) / (sum_j exp(s_j) + exp(b)),    p_sink = exp(b) / (sum_j exp(s_j) + exp(b)) = 1 - sum_k p_k

so an attention row can put weight on "nothing" and shrink its output (GPT-OSS's per-head sink, DeepSeek-V4's
``attn_sink``, StreamingLLM's fixed-zero ``Zero Sink`` special case, "off-by-one" softmax with b fixed). It is the block softmax
over the keys and one more slot whose weight is discarded.


Theory (claims.SINK_SOFTMAX_NORMALISATION, claims.BLOCK_SOFTMAX_DERIVATIVE): with a bounded sink logit every weight is
~ 1/(keys + 1), so the forward reading is softmax's, -keys; the scores' gradient and the weights' change from a score
change are the softmax derivative (v - keys); a sink change moves each weight by -p_k p_sink db (db - 2 keys). The sink
logit's gradient is -p_sink times the weights' gradient averaged with the weights over the keys (a convex-like
combination, claims.CONVEX_MEAN_PLUS_NOISE); its mean is resolved with the other broadcast parameter sums. The sink is
a vector parameter (no fan-in), a logit: O(1) at init and O(1) per step at most.
Spread attention is assumed (`assumptions.SPREAD_ATTENTION`); a dominant sink (p_sink -> 1) is the regime the readings
do not cover.
"""
from __future__ import annotations

from .. import provenance, rulelang, rules
from ..assumptions import SPREAD_ATTENTION
from ..exponents import ONE, Mono, mono_max
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import OpBound, const, key_count
from ..rulelang import (BOUNDED_CHANGE, DX, G, ONE_, UPDATE, Cat, Do, Regime, Require, Sum, Term, broadcast_pick, claim,
                        present)
from ..rulelang import semantics
from . import softmax
from .base import (FULL, MASKED, ZERO, Dependence, KeyRestriction, PairCounts, Primitive, Sums, gradient_formed,
                   contracted_pairs, same_axes, visible_counts, weight_gradient)
from .softmax import MASKS, Mask, logit_support, readable, row_visibility, softmax_pairs, softmax_sums


WEIGHT = Term(claim("SINK_SOFTMAX_NORMALISATION", keys=softmax.VISIBLE), 0, 1)


def _key_positions(tensor, keys: Mono | None):
    """The physical keys summed inside each query's sink gradient, before visibility restrictions: the scores'
    contraction's, else the declared ``keys`` of scores no contraction forms."""
    pairs = contracted_pairs(tensor)
    if pairs is not None:
        return pairs.keys
    if keys is None:
        raise ValueError(f"{tensor.name}: sink gradient needs a contraction's or a declared key-position count")
    return keys


class SinkSoftmax(Primitive):
    kind = "sink_softmax"
    carries_copies = True                   # normalises over key positions, alike for every slice
    layout_preserving = True
    first_step_excluded = (
        "sink attention needs the joint per-key attention-mass moments E[(sum_q p_qk)(sum_q' p_q'l)] in "
        "every shared-value and values-gradient term, and the sink logit's own gradient law is not derived")

    def position_count(self, op, inputs, parameter=None, recorded=None):
        if parameter is None:
            return super().position_count(op, inputs, recorded=recorded)
        return parameter - _key_positions(op.inputs[0], op.attrs["keys"])

    def axis_links(self, op):
        rank = len(op.inputs[0].dims)                   # one sink per entry of x's feature dims
        return same_axes(op, [0]) + [[("param", "out_dims", k), ("in", 0, k)] for k in range(rank)]

    assumes = (SPREAD_ATTENTION,)
    normalises = (softmax.VISIBLE, (0,))       # the sink logit, its parameter, is one more trained logit

    builders = ("sink_softmax",)

    sums = Sums.DECLARED

    @staticmethod
    def sink_softmax(graph: Graph, x: Tensor, name: str, sink: str | None = None, mask: Mask = "none",
                     keys: Mono | None = None, queries: Mono | None = None, zero_init: bool = True) -> Tensor:
        """Softmax of the scores ``x`` over the implicit keys with a learned sink logit per entry of x's feature dims
        (e.g. per head; parameter ``sink``, default ``{name}_sink``, zero at init by default) in the denominator.
        ``mask``: "causal" or "none" (`Graph.softmax`; "none" for keys restricted upstream, e.g. by a `keymask`).
        ``keys``, ``queries``: as `Graph.softmax`."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        p = graph._param(sink or f"{name}_sink", x.dims, zero_init=zero_init)
        shown = softmax_pairs(graph, x, mask, keys, queries)
        uses = graph._parameter_uses(x, x.dims, name=sink or name, span=_key_positions(x, shown.keys))
        return graph._op(SinkSoftmax.kind, (x,), x.dims, name, param=p, keys=shown.keys, queries=shown.queries,
                         mask=mask, uses=uses)

    # ----- theory ----------------------------------------------------------------------------------------------------
    def local_along(self, op, dim, index):
        return True       # normalises a query's scores over its keys: the query position is kept

    rule_set = rulelang.RuleSet(
        "sink_softmax",
        forward=Do(Regime(0, "input"),
                   Do(Regime(None, "sink logit"), claim("SINK_SOFTMAX_NORMALISATION", keys=softmax.VISIBLE))),
        # the softmax derivative over the keys and the sink slot (input change), and the sink change: d p_k = -p_k
        # p_sink db (claims.SINK_SOFTMAX_NORMALISATION)
        delta=Cat(Do(Require(DX, BOUNDED_CHANGE), present("BLOCK_SOFTMAX_DERIVATIVE", v=DX, size=softmax.VISIBLE)),
                  Do(Require(UPDATE, "sink logit's change of {kind} {name} must be O(1)"),
                     Sum(UPDATE, WEIGHT, WEIGHT))),
        # ds_k = p_k (g_k - sum_j p_j g_j): the softmax derivative (the sink slot's weight gradient is 0)
        backward=(claim("BLOCK_SOFTMAX_DERIVATIVE", v=G, size=softmax.VISIBLE),),
        # db = -p_sink sum_k p_k g_k: the sink weight times a weighted mean of the weights' gradient over the keys,
        # whose common part is all of it once training aligns the terms, else of relative size keys^-1/2
        param_activation=Sum(WEIGHT, broadcast_pick(
            claim("CONVEX_MEAN_PLUS_NOISE", size=softmax.VISIBLE, mean=ONE_, noise=ONE_))))
    claims = rule_set.claims()

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """First-order centering of the smooth block-softmax Jacobian applied to the cotangent."""
        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        for axis in sym.axes[0]:
            part = sym.centered.get(axis)
            terms = [] if part is None else rules.backward(op, xs, part, p, factor, a)
            dev = sym.devs[0].get(axis)
            if dev is not None:
                terms.append(grads[0] + dev - xs[0])
            relative = sym.param_relative.get(axis)
            if relative is not None:
                terms.append(grads[0] + relative)
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

    def sum_rule(self, op, d):
        """A softmax's (`softmax_sums`, the sink one more positive term) and the sink logit's weight gradient over its
        uses (`weight_gradient`): per use -p_sink times the weighted gradient sum."""
        backward = d.grad.get(op.output.name) is not None and (gradient_formed(op, d, 0) or op.param.trainable)
        sums = softmax_sums(semantics.quantity(softmax.VISIBLE, op), d, backward)
        if op.param.trainable:
            sums += (weight_gradient(op, d),)
        return sums

    def visible_keys(self, op):
        return KeyRestriction(PairCounts(op.attrs["keys"], op.attrs["queries"]), ZERO)

    def pair_restriction(self, op):
        return softmax.causal_restriction(op)

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # one sink logit per row's softmax

    def carried(self, op):
        return ()                           # weights over positions, not the scores' coordinates

    def dependence(self, op):
        return Dependence()     # as softmax

    def logits(self, op):
        return op.inputs[0]

    # ----- structural zeros: weights are never zero; db = -p_sink <p, g> -----------------------------------------------
    def forward_zero(self, op, z, pz):
        return False

    def backward_zero(self, op, z, pz):
        return [False], False

    def gradient_share(self, op, index, reach, inputs, output):
        if reach != FULL or not reach.base_full:
            return super().gradient_share(op, index, reach, inputs, output)
        return logit_support(op, inputs[0])

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or dp

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def lipschitz(self, op, xs, weight, ctx):
        # softmax over the keys and the sink slot: its weights' l1 change is at most the largest change of a logit
        # (`Softmax.lipschitz`), max(|ds|, |db|) <= |ds| + |db|, and dropping the sink's weight only lowers it
        return OpBound(("max",), (const(1.0),), const(1.0), "keys_l1", weight=const(1.0),
                       keys=key_count(op, ctx), also={"max": const(1.0)})

    def constants(self, op, step):
        from .dependence import softmax_constants
        return softmax_constants(readable(op.attrs["mask"], step.constants[0]), 2, sink=True)

    def demand(self, op, step, out):
        # the sink logit (one per lead index) in the denominator keeps a lone readable key from being a constant 1
        from .dependence import reduce_to, softmax_rows
        finite = readable(op.attrs["mask"], step.constants[0])
        rows = (out & finite).any(2)
        return [softmax_rows(out, finite, 2, sink=True)], reduce_to(rows, step.w_shape)

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        softmax.require_score_axes(op, xs[0])
        scores = xs[0].movedim((1, 2), (-2, -1))
        return sink_softmax(scores, w, causal=op.attrs["mask"] == "causal").movedim((-2, -1), (1, 2))

    def predict(self, op, xs, ctx):
        # the sink logit at init: zero, or a draw of mean zero (a typical value)
        ctx.notes[op.output] = (xs[0][0], row_visibility(op, ctx).with_sink(0.0))
        return float("nan"), 0.0            # probabilities: not a unit-scale tensor

    def init(self, op, shape, scale, ctx):
        import torch
        return torch.zeros(shape) if op.param.zero_init else super().init(op, shape, scale, ctx)

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        """A smooth map of the scores (bounded) and the sink logit (bounded), expanded in the width; the scores' key mask
        sets those entries to -inf inside the map."""
        x, plain = xs[0], model.fn(op)
        fn = plain
        if x.mask is not None:
            masked = x.mask
            fn = lambda s, w: plain(s.masked_fill(masked, float("-inf")), w)
        return model.tape.smooth(fn, [x, model.param(op, layer)], [None, None], x.axes, name=name)

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        base = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "classes": 8}
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, optimizers=("adam",),
                               kwargs=(("base", base), ("seq", 8), ("batch", 2), ("seeds", 44)))

    # ----- frontend --------------------------------------------------------------------------------------------------
    def traced(self):
        return (sink_softmax,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        scores = args[0]
        if [a.role for a in scores.axes[-2:]] != ["pos", "pos"]:
            raise FrontendError(f"{node.name}: sink_softmax needs (..., queries, keys) position axes last")
        sink = builder.argument(node, "sink", 1)
        if sink is None or sink.kind != "param":
            raise FrontendError(f"{node.name}: the sink must be a parameter used directly")
        weight = builder.params[0][sink.param]
        feats = [s for s, a in zip(builder.shapes(node.args[0])[0], scores.axes) if a.role == "feat"]
        if list(weight.shape) != feats:
            raise FrontendError(f"{node.name}: sink shape {tuple(weight.shape)} is not the scores' features {feats}")
        builder.record_param(sink.param, weight)
        causal = bool(builder.literal(node, 2, "causal", False)[0])
        shown = builder.traced_pair_counts(visible_counts(scores.tensor, MASKED), builder.sizes(node.args[0], -2),
                                           builder.sizes(node.args[0], -1))
        out = builder.g.sink_softmax(scores.tensor, node.name, sink=sink.param, mask="causal" if causal else "none",
                                     keys=shown.keys, queries=shown.queries, zero_init=builder.is_zero(sink.param))
        feature_axes = tuple(i for i, axis in enumerate(scores.axes) if axis.role == "feat")
        out.producer.attrs["uses"] = (builder.parameter_uses(node.name, feature_axis=feature_axes)
                                      - _key_positions(scores.tensor, shown.keys))
        return Value(out, list(scores.axes))


def conformance_graph() -> Graph:
    """Causal multi-head attention whose softmax has a learned sink per head."""
    g = Graph()
    feats, d, heads, hd = g.dim("feats"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    q, k, v = (g.linear(h, (heads, hd), name) for name in ("W_q", "W_k", "W_v"))
    probs = g.sink_softmax(g.contract(q, k, over=hd, name="scores", scale=ONE), "probs", sink="sink", mask="causal")
    g.loss(g.linear(g.attend(probs, v, "attended"), g.dim("classes"), "W_out"))
    return g


def sink_softmax(scores, sink, causal: bool = False):
    """Softmax over the last dim of ``scores`` (batch, *dims, queries, keys) with ``sink`` (*dims) as one more logit in
    the denominator, whose weight is dropped (`SinkSoftmax`); ``causal``: query t sees keys <= t."""
    import torch
    if causal:
        Tq, Tk = scores.shape[-2:]
        allowed = torch.ones(Tq, Tk, dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~allowed, float("-inf"))
    lead = scores.shape[1:-2]
    slot = sink.reshape((1,) + tuple(lead) + (1, 1)).expand(scores.shape[:-1] + (1,))
    return torch.softmax(torch.cat([scores, slot], dim=-1), dim=-1)[..., :-1]

