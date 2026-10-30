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

from functools import lru_cache

from .. import provenance, rules
from ..assumptions import SPREAD_ATTENTION, Coherence
from ..claims import BLOCK_SOFTMAX_DERIVATIVE, CONVEX_MEAN_PLUS_NOISE, SINK_SOFTMAX_NORMALISATION
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const
from .base import (Accumulation, Primitive, RegimeRead, Sums, backward_sum, finite_keys, gradient_formed,
                   weight_gradient)
from .softmax import MASKS, readable, softmax_keys


class SinkSoftmax(Primitive):
    kind = "sink_softmax"
    layout_preserving = True
    first_step_excluded = (
        "sink attention needs the joint per-key attention-mass moments E[(sum_q p_qk)(sum_q' p_q'l)] in "
        "every shared-value and values-gradient term, and the sink logit's own gradient law is not derived")

    claims = ("SINK_SOFTMAX_NORMALISATION", "BLOCK_SOFTMAX_DERIVATIVE", "CONVEX_MEAN_PLUS_NOISE")
    assumes = (SPREAD_ATTENTION,)

    builders = ("sink_softmax",)

    sums = Sums.DECLARED

    @staticmethod
    def sink_softmax(graph: Graph, x: Tensor, name: str, sink: str | None = None, mask: str = "none",
                     keys: Mono | None = None, zero_init: bool = True) -> Tensor:
        """Softmax of the scores ``x`` over the implicit keys with a learned sink logit per entry of x's feature dims
        (e.g. per head; parameter ``sink``, default ``{name}_sink``, zero at init by default) in the denominator.
        ``mask``: "causal" or "none" (`Graph.softmax`; "none" for keys restricted upstream, e.g. by a `keymask`).
        ``keys``: as `Graph.softmax`."""
        if mask not in MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {MASKS}")
        p = graph._param(sink or f"{name}_sink", x.dims, zero_init=zero_init)
        uses = graph._parameter_uses(x, x.dims, name=sink or name)
        return graph._op(SinkSoftmax.kind, (x,), x.dims, name, param=p, keys=softmax_keys(graph, x, mask, keys),
                         mask=mask, uses=uses)

    # ----- theory ----------------------------------------------------------------------------------------------------
    def local_along(self, op, dim, index):
        return True       # normalises a query's scores over its keys: the query position is kept

    def regime_reads(self, op):
        return (RegimeRead(0, "input"), RegimeRead(None, "sink logit"))

    def forward(self, op, xs, p, ctx):
        return SINK_SOFTMAX_NORMALISATION.exponent(keys=op.attrs["keys"])

    def delta(self, op, xs, dxs, p, ctx):
        keys = op.attrs["keys"]
        dx, db = dxs[0], (p.mu if p is not None else None)
        terms = []
        if dx is not None:          # the softmax derivative over the keys and the sink slot
            rules._bounded(ctx, op, dx, "input change")
            terms += BLOCK_SOFTMAX_DERIVATIVE.exponent(v=dx, size=keys)
        if db is not None:          # d p_k = -p_k p_sink db (claims.SINK_SOFTMAX_NORMALISATION)
            rules._bounded(ctx, op, db, "sink logit's change")
            (weight,) = SINK_SOFTMAX_NORMALISATION.exponent(keys=keys)
            terms.append(db + weight + weight)
        return terms

    def backward(self, op, xs, g, p, factor, a):
        # ds_k = p_k (g_k - sum_j p_j g_j): the softmax derivative (the sink slot's weight gradient is 0)
        return [mono_max(BLOCK_SOFTMAX_DERIVATIVE.exponent(v=g, size=op.attrs["keys"]))]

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

    def param_activation(self, op, xs, a, factor=ONE):
        # db = -p_sink sum_k p_k g_k: the sink weight times a weighted mean of the weights' gradient over the keys,
        # whose common part is all of it once training aligns the terms, else of relative size keys^-1/2
        keys = op.attrs["keys"]
        (weight,) = SINK_SOFTMAX_NORMALISATION.exponent(keys=keys)
        return weight + rules._pick(CONVEX_MEAN_PLUS_NOISE.exponent(size=keys, mean=ONE, noise=ONE), a, op)

    def sum_rule(self, op, d):
        """Softmax's (`Softmax.sum_rule`: the denominator, positive terms over the keys and the sink, aligned; backward,
        sum_k p_k g_k at `backward_coherence`), and the sink logit's weight gradient over its uses (`weight_gradient`,
        P_eff the graph's positions): per use -p_sink times that weighted sum."""
        keys = op.attrs["keys"]
        sums = (Accumulation("denominator", keys, rules.aligned_gain(keys, Coherence.ALIGNED)),)
        if d.grad.get(op.output.name) is not None and (gradient_formed(op, d, 0) or op.param.trainable):
            sums += (backward_sum("weighted gradient", keys, d),)
        if op.param.trainable:
            sums += (weight_gradient(op, d, d.graph.positions),)
        return sums

    def visible_keys(self, op):
        return op.attrs["keys"]

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # one sink logit per row's softmax

    def carried(self, op):
        return ()                           # weights over positions, not the scores' coordinates

    # ----- structural zeros: weights are never zero; db = -p_sink <p, g> -----------------------------------------------
    def forward_zero(self, op, z, pz):
        return False

    def backward_zero(self, op, z, pz):
        return [False], False

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or dp

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def lipschitz(self, op, xs, weight, ctx):
        # softmax over the keys and the sink slot: its weights' l1 change is at most the largest change of a logit
        # (`Softmax.lipschitz`), max(|ds|, |db|) <= |ds| + |db|, and dropping the sink's weight only lowers it
        return OpBound(("max",), (const(1.0),), const(1.0), "keys_l1", weight=const(1.0),
                       keys=finite_keys(op, ctx), also={"max": const(1.0)})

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
        scores = xs[0].movedim((1, 2), (-2, -1))
        return sink_softmax(scores, w, causal=op.attrs["mask"] == "causal").movedim((-2, -1), (1, 2))

    def predict(self, op, xs, ctx):
        from .keymask import Visibility
        restricted = ctx.notes.get(op.inputs[0])
        base = restricted if isinstance(restricted, Visibility) else Visibility(op.attrs["mask"])
        # the sink logit at init: zero, or a draw of mean zero (a typical value)
        ctx.notes[op.output] = (xs[0][0], base.with_sink(0.0))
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
        from ..validate import ConformanceCase
        base = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "classes": 8}
        sign = ("Adam's readout update is the sign of a sum over the step's P_eff positions: the engine reads its action "
                "as coherent (fan_in) at a fixed P_eff, but at these sizes (fan_in 32-128, P_eff 16) the incoherent part "
                "sqrt(fan_in) is comparable (`rules.update_gains` 'sign'), so the logits' first-step change grows "
                "slower: not the sink's rule")
        return ConformanceCase(conformance_graph, optimizers=("adam",),
                               kwargs=(("base", base), ("seq", 8), ("batch", 2), ("seeds", 6)),
                               expected=((("delta", "W_out"), sign),))

    # ----- frontend --------------------------------------------------------------------------------------------------
    def traced(self):
        return (sink_softmax,)

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        from .keymask import _argument
        scores = args[0]
        if [a.role for a in scores.axes[-2:]] != ["pos", "pos"]:
            raise FrontendError(f"{node.name}: sink_softmax needs (..., queries, keys) position axes last")
        sink = _argument(builder, node, args, 1, "sink")
        if sink is None or sink.kind != "param":
            raise FrontendError(f"{node.name}: the sink must be a parameter used directly")
        weight = builder.params[0][sink.param]
        feats = [s for s, a in zip(builder.shapes(node.args[0])[0], scores.axes) if a.role == "feat"]
        if list(weight.shape) != feats:
            raise FrontendError(f"{node.name}: sink shape {tuple(weight.shape)} is not the scores' features {feats}")
        builder.record_param(sink.param, weight)
        causal = bool(builder.literal(node, 2, "causal", False)[0])
        out = builder.g.sink_softmax(scores.tensor, node.name, sink=sink.param, mask="causal" if causal else "none",
                                     zero_init=builder.is_zero(sink.param))
        feature_axes = tuple(i for i, axis in enumerate(scores.axes) if axis.role == "feat")
        out.producer.attrs["uses"] = builder.parameter_uses(node.name, feature_axis=feature_axes)
        return Value(out, list(scores.axes))


def conformance_graph() -> Graph:
    """Causal multi-head attention whose softmax has a learned sink per head."""
    g = Graph()
    feats, d, heads, hd = g.dim("feats"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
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


@lru_cache(maxsize=None)
def mean_visible_weight_energy(keys: int, score_rms: float, sink: float | None,
                               samples: int = 20000) -> float:
    """Expected squared energy of visible weights when a sink logit is in the denominator."""
    import numpy as np
    if keys == 0:
        return 0.0
    s = np.random.default_rng(0).standard_normal((samples, keys)) * score_rms
    top = s.max(axis=1, keepdims=True) if sink is None else np.maximum(s.max(axis=1, keepdims=True), sink)
    e = np.exp(s - top)
    total = e.sum(axis=1, keepdims=True) + (0.0 if sink is None else np.exp(sink - top))
    return float(((e / total) ** 2).sum(axis=1).mean())
