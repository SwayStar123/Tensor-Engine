"""sink_softmax: a softmax over the keys with a learned logit b per row of the scores' features (e.g. per head) added
to the denominator only:

    p_k = exp(s_k) / (sum_j exp(s_j) + exp(b)),    p_sink = 1 - sum_k p_k

so a row can put weight on "nothing" (GPT-OSS's per-head sink, DeepSeek-V4's ``attn_sink``, StreamingLLM's ``Zero
Sink``, "off-by-one" softmax with b fixed).

Theory (claims.SINK_SOFTMAX_NORMALISATION, claims.BLOCK_SOFTMAX_DERIVATIVE), every reading under `SINK_RANGE` (each
weight ~ 1/(K + 1)): the forward and score derivative are softmax's; a sink change moves each weight by -p_k p_sink db;
the sink gradient -p_sink sum_k p_k g_k has a coherent part p_sink (1 - p_sink) times the row's mean gradient and an
independent part of variance p_sink^2 sum_k p_k^2 (claims.CONVEX_MEAN_PLUS_NOISE), each read per query. Counts: the
keys unmasked, each reading's own aggregate under a causal mask (`softmax.row_pairs`). The sink is a vector parameter
(no fan-in), a logit: O(1) at init and per step.

First step (`first_step`): softmax's score rows with the sink slot in each row's normaliser (`SINK_ROWS`); the sink
logit's gradient is a bias on the per-query signals -p_sink <p, dP> (`sink_moments`) plus its population part (the sink
shrinks every weight, `sink_shrink`). Refused: a drawn sink, keys or values correlated across positions.
"""
from __future__ import annotations

from ..objectives import CROSS_ENTROPY
from dataclasses import replace

import numpy as np

from .. import provenance, rulelang, rules
from ..assumptions import SPREAD_ATTENTION, UNCORRELATED_COPY_GRADIENTS, Stated
from ..exponents import ONE, Mono, mono_max
from ..graph import DENSE, Graph, Tensor
from ..lipschitz import OpBound, const, key_count
from ..rulelang import (BOUNDED_CHANGE, DX, G, ONE_, UPDATE, Attr, Cat, Do, Need, Regime, Require, Sum, Term, Under,
                        broadcast_pick, claim, present)
from ..rulelang import semantics
from . import softmax
from ..index_maps import IndexMap, Map
from .base import (first_order, MASKED, NONNEGATIVE, ZERO, ConvexRead, Dependence, KeyRestriction, PairCounts, Primitive, Sums,
                   UnsupportedFirstStepError, emptied_rows, gradient_formed, per_entry_support, same_axes, visible_counts,
                   visible_keys, weight_gradient, use_positions)
from .softmax import (MASKS, Mask, RowLaw, readable, row_premises, row_stated, row_visibility, softmax_forward,
                      softmax_pairs, softmax_sums)
from .attend import mean_cosine


# a row's p_k and p_sink at the count its sink change's rows aggregate to (`softmax.sink_count`)
SINK_KEYS = Need(Attr("sink_keys"), "attrs[sink_keys]")
SINK_WEIGHT = Term(claim("SINK_SOFTMAX_NORMALISATION", keys=SINK_KEYS), 0, 1)
# a row's p_sink and its weights' energy at the count the sink gradient's independent part aggregates to
# (`softmax.sink_noise_count`)
SINK_NOISE = Need(Attr("sink_noise"), "attrs[sink_noise]")
NOISE_WEIGHT = Term(claim("SINK_SOFTMAX_NORMALISATION", keys=SINK_NOISE), 0, 1)
# a row's p_sink at the count the sink gradient's coherent part aggregates to (`softmax.sink_mean_count`)
SINK_MEAN = Need(Attr("sink_mean"), "attrs[sink_mean]")
MEAN_WEIGHT = Term(claim("SINK_SOFTMAX_NORMALISATION", keys=SINK_MEAN), 0, 1)

SINK_RANGE = Stated(
    "sink logit range",
    "a sink logit within a bound independent of the scaling axes of every visible score of its rows (|b - s_k| <= 2M): "
    "every p_sink and p_k is then within e^{+-2M} of 1/(K + 1), as every sink reading needs, at any count "
    "(claims.SOFTMAX_ROW_COUNT `causal_sink_rows`, `causal_sink_noise`, `causal_sink_mean`). A bounded score spread "
    "does not give it: K visible scores log T below the sink give p_k = 1/(K + T), T^-1 at fixed K (p_sink = 1/2 at "
    "K = T)",
    consequence=("softmax_row_count", "sink_softmax_normalisation"))


def sink_premises(attrs) -> tuple[Stated, ...]:
    """What a sink change's aggregate rests on (logged where it grows): spread attention and, where read, the declared
    extents."""
    return (SPREAD_ATTENTION,) + softmax.declared_stated(attrs)


def in_range(e):
    """``e``, read under `SINK_RANGE` at any count."""
    return Under((SINK_RANGE,), e)


class SinkSoftmax(Primitive):
    kind = "sink_softmax"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    carries_copies = True                   # normalises over key positions, alike for every slice
    layout_preserving = True

    def keeps_entries(self, op):
        return False

    def key_inputs(self, op):
        return (0,)                         # each query's row of keys normalised: the probabilities keep them

    def index_map(self, op):
        # over the keys of each query, those at or before it under a causal mask
        return IndexMap((Map(keys="prefix" if op.attrs["mask"] == "causal" else "all"),), None)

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
        uses = graph._parameter_uses(x, x.dims, name=sink or name)
        return graph._op(SinkSoftmax.kind, (x,), x.dims, name, param=p, mask=mask, uses=uses,
                         **softmax_pairs(graph, x, mask, keys, queries, sink=True))

    # ----- theory ----------------------------------------------------------------------------------------------------
    def own_stated(self, op, assumptions=None):
        return super().own_stated(op, assumptions) + row_stated(op.attrs)

    def narrows(self, op, own):
        return softmax.causal_narrows(op, own)

    def local_along(self, op, dim, index):
        return True       # normalises a query's scores over its keys: the query position is kept

    rule_set = rulelang.RuleSet(
        "sink_softmax",
        forward=Do(Regime(0, "input"),
                   Do(Regime(None, "sink logit"), in_range(claim("SINK_SOFTMAX_NORMALISATION", keys=softmax.VISIBLE)))),
        # the softmax derivative over the keys and the sink slot (input change), and the sink change: d p_k = -p_k
        # p_sink db (claims.SINK_SOFTMAX_NORMALISATION), its rows aggregated at `SINK_KEYS`
        delta=Cat(Do(Require(DX, BOUNDED_CHANGE),
                     in_range(Under(row_premises, present("BLOCK_SOFTMAX_DERIVATIVE", v=DX, size=softmax.VISIBLE),
                                    softmax.VISIBLE))),
                  Do(Require(UPDATE, "sink logit's change of {kind} {name} must be O(1)"),
                     in_range(Under(sink_premises, Sum(UPDATE, SINK_WEIGHT, SINK_WEIGHT), SINK_KEYS)))),
        # ds_k = p_k (g_k - sum_j p_j g_j): the softmax derivative (the sink slot's weight gradient is 0)
        backward=(in_range(Under(row_premises, claim("BLOCK_SOFTMAX_DERIVATIVE", v=G, size=softmax.VISIBLE),
                                 softmax.VISIBLE)),),
        # db = -p_sink sum_k p_k g_k: the sink weight times a weighted mean of the weights' gradient over the keys (the
        # sink's copies, one per key's weight): its coherent part p_sink (1 - p_sink) g at its aggregate `SINK_MEAN`,
        # its independent part, of variance p_sink^2 sum_k p_k^2, at `SINK_NOISE`, each per unit row noise (`ROW_LAW`)
        param_activation=in_range(Under(row_premises, broadcast_pick(Cat(
            Sum(MEAN_WEIGHT, Term(claim("CONVEX_MEAN_PLUS_NOISE", size=SINK_MEAN, mean=ONE_, noise=ONE_), 0)),
            Sum(NOISE_WEIGHT, Term(claim("CONVEX_MEAN_PLUS_NOISE", size=SINK_NOISE, mean=ONE_, noise=ONE_), 1))),
            (UNCORRELATED_COPY_GRADIENTS,), softmax.VISIBLE), softmax.VISIBLE)))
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

    def forward_sums(self, op):
        return softmax_forward(semantics.quantity(softmax.VISIBLE, op))

    def sum_rule(self, op, d):
        """A softmax's (`softmax_sums`, the sink one more positive term) and the sink logit's weight gradient over its
        uses (`weight_gradient`, P_eff the graph's positions): per use -p_sink times the weighted gradient sum."""
        backward = d.grad.get(op.output.name) is not None and (gradient_formed(op, d, 0) or op.param.trainable)
        sums = softmax_sums(op, d, backward)
        if op.param.trainable:
            sums += (weight_gradient(op, d, use_positions(op, d.graph)),)
        return sums

    def visible_keys(self, op):
        return KeyRestriction(PairCounts(op.attrs["keys"], op.attrs["queries"]), ZERO, empty=emptied_rows(op))

    def convex_read(self, op, t, weights):
        if weights:
            return None
        shown = visible_keys(t)
        keys = shown.keys if shown is not None and shown.hidden == MASKED else None
        return ConvexRead(weights=True, key_counts=(keys, op.attrs["keys"]))

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # one sink logit per row's softmax

    def gradient_support(self, op):
        return per_entry_support(op, frozenset({"keys", "queries", "mask"}))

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

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or dp

    def entry_floor(self, op, floors):
        return NONNEGATIVE                  # exponentials over their sum (a masked entry exactly 0)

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

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        scores = xs[0].movedim((1, 2), (-2, -1))
        return sink_softmax(scores, w, causal=op.attrs["mask"] == "causal").movedim((-2, -1), (1, 2))

    def predict(self, op, xs, ctx):
        # the sink logit at init: zero, or a draw of mean zero (a typical value)
        ctx.notes[op.output] = (xs[0][0], row_visibility(op, ctx).with_sink(0.0))
        return float("nan"), 0.0            # probabilities: not a unit-scale tensor

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import Column, GradientLaw, Stat, StepRule, population_gradient
        from ..claims import SINK_SOFTMAX_BACKWARD_SECOND_MOMENT
        if not op.param.zero_init:
            raise UnsupportedFirstStepError(op.kind, op, "a drawn sink logit enters every row's normaliser at its own "
                                                         "value per head; the row law reads one sink logit, 0")
        classes = xs[0].score_classes
        if classes is not None and _correlated(classes.keys):
            raise UnsupportedFirstStepError(op.kind, op, CORRELATED_KEYS)
        sc.state(SINK_ROWS)
        rows = softmax.first_step_rows(op, xs, sc, SINK_SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
        scores = softmax.score_backward(sc, op.inputs[0], rows)

        def backward(gp):
            _uncorrelated_values(op, gp)
            return scores(gp)

        def gradient(g):
            # db = -Sum_t p_sink,t <p_t, dP_t> per head over the batch and the queries: a bias on the uses' signals u_t
            _uncorrelated_values(op, g)
            positions = xs[0].positions
            ones = Stat(1.0, 1.0, 1.0, 1.0, 1.0, sc.constant_uses(positions), positions=positions)
            heads = sc.ctx.numel(op.param.shape)
            uses = sc.uses(op, xs[0]) * sc.ctx.numel(op.output.dims) / heads
            u = sink_signal(sc, op.output, g, rows.law)
            # the population gradient (`step_constants.population_gradient`): the sink shrinks every weight,
            # d Sum_k p_k^2 / db / 2 = -p_sink Sum_k p_k^2 per use, coherently over the uses
            energy = -sc.batch * float(sink_shrink(rows.law, _values(g, rows.law)).sum())
            mean = population_gradient(sc, g, energy, sc.ctx.multiplier(op))
            return GradientLaw(heads, (Column(1, uses, uses ** 0.5),), sc.ctx.multiplier(op), u, uses, False, ones,
                               coherence=sc.coherence(op, ones, u), mean=mean)
        return StepRule(backward, gradient=gradient, classes=classes)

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
        if causal:
            operand = node.args[0]
            builder.require_supported_causal_rows(node, builder.sizes(operand, -2), builder.sizes(operand, -1),
                                                  ("probs", -2, -1))
        shown = builder.traced_pair_counts(visible_counts(scores.tensor, MASKED), builder.sizes(node.args[0], -2),
                                           builder.sizes(node.args[0], -1))
        out = builder.g.sink_softmax(scores.tensor, node.name, sink=sink.param, mask="causal" if causal else "none",
                                     keys=shown.keys, queries=shown.queries, zero_init=builder.is_zero(sink.param))
        feature_axes = tuple(i for i, axis in enumerate(scores.axes) if axis.role == "feat")
        out.producer.attrs["uses"] = builder.parameter_uses(node.name, feature_axis=feature_axes)
        return Value(out, list(scores.axes))


SINK_ROWS = Stated(
    "sink rows",
    "first-step sink attention: `SCORE_ROWS` with a sink slot at the sink's init logit 0 in every row's normaliser, "
    "keys and values uncorrelated across positions (checked); the sink logit's gradient -p_sink <p, dP> per use read "
    "Gaussian at the row law's second moments (claim `sink_softmax_backward_second_moment`), plus its population part "
    "(`sink_shrink` through `step_constants.population_gradient`: derived, its linearised softmax and isotropic "
    "Jacobian not proved; no claim), its spread over the init not read")
CORRELATED_KEYS = ("keys correlated across positions: their common score part shifts every key against the sink logit, "
                   "which the row law (key-centred scores) does not carry")


def _correlated(cov: np.ndarray) -> bool:
    return bool((np.abs(cov - np.diag(np.diag(cov))) > 1e-12).any())


def _uncorrelated_values(op, g) -> None:
    """A sink row passes the values' common part (A_t 1 = p_sink,t p_t != 0), which `ScoreRows.query` reads at the
    values' variances: refuse correlated values."""
    if g.key_uses is not None and _correlated(g.key_uses):
        raise UnsupportedFirstStepError(op.kind, op, "values correlated across positions: a sink row passes their "
                                                     "common part, which the query side's row moments drop")


def _with_sink(expect, left: str, right: str) -> np.ndarray:
    """``expect`` of row t's weights at ``left`` and row u's at ``right``, each times its sink weight 1 - Sum_a p_a."""
    return sum(a * b * expect(l, r) for a, l in ((1, left), (-1, "a" + left)) for b, r in ((1, right), (-1, "b" + right)))


def sink_moments(law: RowLaw, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(M, M_x): M_tu = E[p_sink,t p_sink,u p_t^T V p_u] over row pairs of one sequence (V the values' key covariance;
    rows t != u independent) and M_x the same over two sequences' independently drawn rows at V = I: the sink logit's
    per-use signals u_t = -p_sink,t <p_t, dP_t> have covariance Lambda_tu M_tu for dP_ts = dO_t . v_s at row
    correlation Lambda (claim `sink_softmax_backward_second_moment`, part 2, on its diagonal)."""
    within = _with_sink(lambda l, r: law.pairs(l, r, [(values, "kl")], "tu"), "k", "l")
    eye = np.eye(law.visible.shape[1])
    across = _with_sink(lambda l, r: law.expect((("t", l), ("u", r)), [(eye, "kl")], "tu"), "k", "l")
    return within, across


def sink_shrink(law: RowLaw, values: np.ndarray) -> np.ndarray:
    """E[p_sink,t Sum_k V_kk p_tk^2] per row t: minus the derivative in the sink logit of half the row's weight energy
    at the values' variances, the energy derivative `step_constants.population_gradient` reads (derived, not proved:
    no claim covers it; stated in `SINK_ROWS`)."""
    diagonal = np.diag(np.diag(values))
    return sum(sign * law.within(left, "l", [(diagonal, "kl")], "t") for sign, left in ((1, "k"), (-1, "ak")))


def _values(g, law: RowLaw) -> np.ndarray:
    """The values' key covariance the weights' gradient carries (`Stat.key_uses`; none: independent unit values)."""
    return np.eye(law.visible.shape[1]) if g.key_uses is None else g.key_uses


def sink_signal(sc, to, g, law: RowLaw):
    """The sink logit's per-use signal, formed for ``to``, from its weights' gradient ``g`` (`sink_moments`): a sum over
    the keys (Gaussian, `mixed_gaussian`) whose covariance and loss kernel over the queries are g's times M at the
    signals' mean variance, its Jacobian Gram (`Stat.gram`) the same at its own (every `Uses` at unit mean diagonal)."""
    from ..use_kernels import Uses
    from ..step_constants import mixed_gaussian
    within, across = sink_moments(law, _values(g, law))

    def carried(u, scale=None):
        scale = float(np.diag(u.within * within).mean()) if scale is None else scale
        return Uses(u.within * within / scale, u.across_matrix * across / scale)
    gu = sc.uses_of(g)
    scale = float(np.diag(gu.within * within).mean())
    uses = carried(gu, scale)
    return replace(mixed_gaussian(sc, to, g, scale * g.rms ** 2), uses=uses, rho=uses.mean, rho_across=uses.across_mean,
                   loss_kernel=None if g.loss_kernel is None else carried(g.loss_kernel, scale),
                   gram=None if g.gram is None else carried(g.gram),
                   share=g.share * mean_cosine(within, np.diag(within), 0.0))


def conformance_graph() -> Graph:
    """Causal multi-head attention whose softmax has a learned sink per head."""
    g = Graph()
    feats, d, heads, hd = g.dim("feats"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    q, k, v = (g.linear(h, (heads, hd), name) for name in ("W_q", "W_k", "W_v"))
    probs = g.sink_softmax(g.contract(q, k, over=hd, name="scores", scale=ONE), "probs", sink="sink", mask="causal")
    g.loss(g.linear(g.attend(probs, v, "attended"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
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

