"""route: top-k routing over a group, out = c sum_{e in topk(s + b)} w_e v_e (mixture of experts).

``scores`` (dims (over,)) are the router's affinities after its activation (e.g. a sigmoid or sqrt(softplus) of a
linear map), ``values`` (dims (over, *d)) every member's output (computed densely, e.g. by `Graph.grouped`). Per
position the k = ``top`` members with the largest biased scores s + b are selected (b: a non-gradient balancing bias,
which changes the selection only, executed by the torch-level `route`); their weights are w_e = s_e / sum_{selected} s
(``normalize``) or s_e, times the scale c (``factor``: fixed, or None for the engine to derive, e.g. DeepSeek's
route_scale).

Theory (claims in `claims/routing.py`):
* forward: the selected members' outputs are uncorrelated at init (independent member weights, the selection fixed
  by the input and the router), so the output's second moment is c^2 sum w^2 E[v^2]: scale + weight + top / 2 + value
  (claims.ROUTE_FORWARD); normalised weights are each ~1/k (claims.ROUTE_NORMALIZER: weight = -top), so the routed
  sum is k^(-1/2) of a member's output;
* change: the weights' change times the values plus the weights times the values' change (claims.MUL_DELTA through
  `rules._product_delta`), summed over the k selected members aligned (they are trained by the same output gradient,
  `Assumptions.activation_alignment`); a normalised weight's change is (score change) / S (claims.ROUTE_WEIGHT_CHANGE);
  the selected set is held fixed over a step (stated);
* backward: the values' gradient is c w_e g for the selected members and 0 for the others, so its RMS over the
  members carries their exposure k / N (claims.ROUTE_BACKWARD_VALUES): this is where each member's data exposure
  B k / N enters the members' parameter gradients, Adam's eps and SGD's lr, with no rule of its own; the scores'
  gradient is c <g, v_e - u> / S over the value coordinates (CLT at init, aligned in training) on the selected members
  (claims.SPARSE_RMS over the N members).

The builder marks the upstream broadcast `grouped` ops whose outputs carry ``over`` with their ``active`` count k
(walking upstream through the ops whose outputs carry the ``over`` dim: derived from dims, never names), which their
backward sum over the members reads.
"""
from __future__ import annotations

import math

from .. import provenance, rules
from ..assumptions import Coherence, GradientScale, Stated
from ..claims import (ROUTE_BACKWARD_VALUES, ROUTE_FORWARD, ROUTE_NORMALIZER, ROUTE_WEIGHT_CHANGE, SPARSE_RMS)
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor
from .base import Primitive

SPREAD_ROUTING = Stated(
    "spread routing weights",
    "the selected members' scores are comparable (their ratio bounded, as for positive router scores of O(1) logits "
    "at init): each normalised weight is Theta(1/k) and an unnormalised one Theta(score) (claims.ROUTE_NORMALIZER's "
    "bounds); a router that has sharpened onto fewer than k members (one weight ~ 1) makes the rules under-estimate "
    "the routed output and its gradients")

UNCORRELATED_MEMBERS = Stated(
    "uncorrelated selected members",
    "at init the selected members' outputs are uncorrelated given the input (independent member weights; the "
    "selection and the weights depend on the router's weights only), claims.ROUTE_FORWARD's hypothesis; members that "
    "share weights, or outputs correlated with their scores (in training), add more coherently")

FIXED_SELECTION = Stated(
    "selection fixed over a step",
    "the change rules hold the selected set fixed over a step: members entering or leaving the top-k change the "
    "output by their weight times the members' output difference at the positions whose k-th and (k+1)-th biased "
    "scores cross, which the rules do not count (a vanishing fraction of positions for a small step); the selection "
    "has no gradient (as executed), and a balancing bias moves the selection only")

BALANCED_EXPOSURE = Stated(
    "balanced exposure",
    "each member is selected at a fraction k / N of the positions (a load-balanced router; a balancing bias or "
    "quantile balancing enforces it): the values' gradient RMS over the members then gives each member's gradient "
    "with exposure k / N. Unbalanced routing gives members different exposures (each its own lr / eps requirement), "
    "not modelled; nor is the per-member dilution of sign-like updates: a member's gradient sums P k / N positions, "
    "while its update structure reads the graph's P_eff")


class Route(Primitive):
    kind = "route"
    first_step_excluded = (
        "top-k routing sends each expert a data-dependent fraction of the positions, so an expert's "
        "parameters are used at batch x seq x top / experts positions, not the uniform batch x seq of "
        "`StepContext.uses`, and the selected weights depend on the router's scores")
    output_factor = True
    assumes = (SPREAD_ROUTING, UNCORRELATED_MEMBERS, FIXED_SELECTION, BALANCED_EXPOSURE)

    claims = ("ROUTE_NORMALIZER", "ROUTE_FORWARD", "ROUTE_BACKWARD_VALUES", "ROUTE_WEIGHT_CHANGE", "SPARSE_RMS")
    # its change: `rules._product_delta` (claims.MUL_DELTA) and the shared sum gains (claims.EQUICORRELATED_SUM)

    builders = ("route",)

    @staticmethod
    def route(graph: Graph, scores: Tensor, values: Tensor, over: Dim, top: Dim | Mono, name: str,
              normalize: bool = True, scale: Mono | None = ONE, base_scale: float = 1.0,
              free_axes: tuple[str, ...] | None = None) -> Tensor:
        """Top-k routing: c sum over the ``top`` members of ``over`` with the largest scores of w_e values_e.

        ``top``: the number k of selected members, a `Dim` (its size at the shape is the executed k; e.g.
        ``graph.dim("topk", granularity=1)``) or a `Mono` (how k grows; derivation only). ``normalize``: weights
        s_e / sum of the selected scores (else s_e). ``scale``: how the route scale c grows (fixed; None: derived by
        the engine, varying only along ``free_axes``); ``base_scale``: its base value (e.g. 1.5 or 2.5)."""
        if scores.dims != (over,):
            raise ValueError(f"route {name}: scores must have dims ({over},), not {scores.dims}")
        if len(values.dims) < 2 or values.dims[0] != over:
            raise ValueError(f"route {name}: values must have dims ({over}, *d), not {values.dims}")
        top_dim = top if isinstance(top, Dim) else None
        k = top.size if isinstance(top, Dim) else top
        if not k.le(over.size):
            raise ValueError(f"route {name}: k = {k} may outgrow the group {over} = {over.size}")
        mark_active(values, over, k)
        mark_active(scores, over, k)
        return graph._op(Route.kind, (scores, values), values.dims[1:], name, top=k, top_dim=top_dim,
                         normalize=normalize, factor=scale, base_scale=base_scale, free_axes=free_axes)

    # ----- theory --------------------------------------------------------------------------------------------------
    def weights(self, op, score):
        """(the weights' scale, the normaliser's or None): s_e / S with S = top + score (claims.ROUTE_NORMALIZER), or
        s_e itself."""
        if not op.attrs["normalize"]:
            return score, None
        (normaliser,) = ROUTE_NORMALIZER.exponent(top=op.attrs["top"], score=score)
        return score - normaliser, normaliser

    def forward(self, op, xs, p, ctx):
        weight, _ = self.weights(op, xs[0])
        return ROUTE_FORWARD.exponent(scale=ctx.factor(op), weight=weight, top=op.attrs["top"], value=xs[1])

    def delta(self, op, xs, dxs, p, ctx):
        weight, normaliser = self.weights(op, xs[0])
        dscore, dvalue = dxs
        dweight = dscore
        if dscore is not None and normaliser is not None:
            (dweight,) = ROUTE_WEIGHT_CHANGE.exponent(dscore=dscore, normalizer=normaliser)
        # the k selected members are trained by the same output gradient: aligned
        gain = rules.aligned_gain(op.attrs["top"], ctx.assumptions.activation_alignment)
        return [t + ctx.factor(op) for t in rules._product_delta(weight, dweight, xs[1], dvalue, gain)]

    def backward(self, op, xs, g, p, factor, a):
        top, over = op.attrs["top"], op.inputs[0].size
        weight, normaliser = self.weights(op, xs[0])
        d_values = ROUTE_BACKWARD_VALUES.exponent(scale=factor, weight=weight, g=g, top=top, over=over)
        # c <g, v_e - u> / S summed over the value coordinates: aligned in training, else independent terms
        training = a.gradient_scale == GradientScale.TRAINING
        summed = rules.sum_gains(op.output.size, Coherence.ALIGNED if training else Coherence.INDEPENDENT)
        per_member = [factor + g + xs[1] + gain for gain in summed]
        if normaliser is not None:
            per_member = [t for m in per_member for t in ROUTE_WEIGHT_CHANGE.exponent(dscore=m, normalizer=normaliser)]
        d_scores = [t for m in per_member for t in SPARSE_RMS.exponent(x=m, active=top, total=over)]
        return [mono_max(d_scores), mono_max(d_values)]

    def carried(self, op):
        return op.inputs[1:]                # a weighted sum of the members' output coordinates

    # ----- structural zeros: c sum w v; positive weights (normalised: never zero) ----------------------------------
    def forward_zero(self, op, z, pz):
        return z[1] or (not op.attrs["normalize"] and z[0])

    def backward_zero(self, op, z, pz):
        return [z[1], not op.attrs["normalize"] and z[0]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or d[1]                     # dw v1 + w0 dv

    def init_parity(self, op, xs, sweep):
        # the selection and the weights are a generic (non-odd) function of the scores
        return provenance.par_mul(provenance.par_generic(xs[0]), xs[1])

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.route(xs[0], xs[1], executed_k(op, ctx), op.attrs["normalize"], executed_scale(op, ctx))

    def predict(self, op, xs, ctx):
        (s, _), (v, rho) = xs
        k = executed_k(op, ctx)
        # spread weights: normalised ~1/k each (uniform: the stated assumption), unnormalised ~ the scores' RMS
        weights = math.sqrt(1 / k) if op.attrs["normalize"] else math.sqrt(k) * s
        return executed_scale(op, ctx) * weights * v, rho

    # ----- the infinite-width limit ----------------------------------------------------------------------------------
    def limit(self, op, model, xs, layer, name):
        """The executed routing as a composition of series operations: the selection (the k largest scores per position,
        ranked in the limit's lexicographic order, `tp.select`: scores that tie to leading order, e.g. all of a
        router's at init, are separated by their r^-1/2 fluctuation, which the series carries) is a fixed 0 / 1 array
        within the pass and has no gradient; the selected scores (linear), their weights (s / sum: homogeneous of
        degree 0, or the scores themselves), the weighted sum over the members (bilinear, a fixed dim), times the
        route scale."""
        from ..tp.select import topk_mask
        from ..tp.series import Scalar
        scores, values = xs
        tape = model.tape
        keep, ties = topk_mask(scores.value, executed_k(op, model.ctx), -1, scores.shape)
        if ties:
            model.issue(f"{op.output.name}: the selection ties in every kept order at {ties} positions (broken by "
                        "member index)")
        selected = tape.linear_map(scores, lambda a: a * keep, scores.axes)
        if op.attrs["normalize"]:
            weights = tape.smooth(lambda a: a / a.sum(-1, keepdim=True), [selected], [0], scores.axes)
        else:
            weights = selected
        out = tape.bilinear(members_sum, weights, values, model.act_axes(op.output.dims))
        f = model.factor(op)
        return tape.scale(out, Scalar(op.attrs["base_scale"] * f.coef, f.exp), name)

    # ----- frontend ------------------------------------------------------------------------------------------------
    def traced(self):
        return (route,)

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        scores, values = args[0], args[1]
        if len(scores.axes) < 1 or scores.axes[-1].role != "feat":
            raise FrontendError(f"{node.name}: route's scores must end with the group axis")
        over = scores.axes[-1].dim
        if len(values.axes) < 2 or values.axes[-2].dim != over:
            raise FrontendError(f"{node.name}: route's values must have shape (..., N, d) with N the scores' last axis")
        ks = builder.literal(node, 2, "k")
        top = builder.dim(*(int(k) for k in ks))         # a dim: the executed count k, and how it grows
        normalize = builder.literal(node, 3, "normalize", True)
        if len(set(normalize)) != 1:
            raise FrontendError(f"{node.name}: normalize differs between builds")
        scales = builder.literal(node, 4, "scale", 1.0)
        y = builder.g.route(scores.tensor, values.tensor, over, top, node.name, normalize=bool(normalize[0]),
                            scale=builder.factor(*(float(c) for c in scales)), base_scale=float(scales[0]))
        return Value(y, values.axes[:-2] + values.axes[-1:])

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(
            graph=lambda: moe_block("sqrt_softplus", shared_act="softplus"), axes=("width", "experts"),
            optimizers=("adam", "muon"), tol=0.25,
            kwargs=(("ratios", (1, 2, 4)), ("base", MOE_BASE), ("batch", 2), ("seq", 16), ("seeds", 3),
                    ("gradient_scale", "init")),
            expected=MOE_EXPECTED)



def mark_active(t: Tensor, over: Dim, k: Mono) -> None:
    """Mark the ops upstream of ``t`` whose outputs carry ``over`` and that sum their output gradient over it in their
    backward (a matrix parameter: a broadcast `grouped` member sum, a linear map's fan-out) with ``support_over`` =
    over and ``support`` = k:
    their output gradient is supported on the k selected of the ``over`` members. Walks upstream through the ops whose
    outputs carry the ``over`` dim (from the dims only)."""
    seen, stack = set(), [t]
    while stack:
        t = stack.pop()
        if id(t) in seen or t.producer is None or over not in t.dims:
            continue
        seen.add(id(t))
        op = t.producer
        if op.param is not None and op.param.is_matrix:
            if op.attrs.get("support_over", over) != over or op.attrs.get("support", k) != k:
                raise ValueError(f"{op.output.name} is routed twice with different supports")
            op.attrs["support_over"], op.attrs["support"] = over, k     # a Mono attr: `Graph.along` maps it
        stack.extend(op.inputs)


def members_sum(weights, values):
    """sum_e w_e v_e over the members: weights (..., N), values (..., N, *d) -> (..., *d)."""
    lead = weights.dim() - 1
    return (weights.reshape(*weights.shape, *([1] * (values.dim() - weights.dim()))) * values).sum(lead)


def executed_k(op, ctx) -> int:
    """The executed number of selected members: the size of the op's ``top`` dim at the current shape."""
    top_dim = op.attrs.get("top_dim")
    if top_dim is None:
        raise NotImplementedError(f"route {op.output.name}: top is a Mono, not a Dim; it has no executed size")
    return ctx.size(top_dim)


def executed_scale(op, ctx) -> float:
    """The executed route scale: the base value times the (fixed or derived) factor relative to the base shape."""
    return op.attrs["base_scale"] * ctx.factor(op)


def route(scores, values, k: int, normalize: bool = True, scale: float = 1.0, bias=None, configuration=None,
          token_ids=None, update_state: bool = False):
    """Top-k routing: per position, the k members with the largest ``scores + bias`` (``bias``: a non-gradient
    selection bias, e.g. a load-balancing bias; it changes the selection only), weights w = scores of the selected
    (divided by their sum if ``normalize``) times ``scale``, and the weighted sum of their ``values``.
    Balancing state is updated only when the caller explicitly passes ``update_state=True`` (normally
    ``update_state=module.training``).
    scores (..., N), values (..., N, d) -> (..., d)."""
    from .. import torch_ops
    if configuration is not None and bias is not None:
        raise ValueError("route: pass either bias or configuration, not both")
    index = None
    if update_state and configuration is None:
        raise ValueError("route: update_state requires a routing configuration")
    if configuration is not None:
        index = configuration.selection(scores, k, token_ids)
    out = torch_ops.route(scores, values, k, normalize, scale, bias=bias, index=index)
    if update_state:
        configuration.observe(index, scores, k)
    return out


def _balancing_types():
    """Create the stateful execution helpers without importing torch for theory-only users."""
    import torch

    class HashRouting(torch.nn.Module):
        """Frozen balanced token-to-expert selections."""
        def __init__(self, table):
            super().__init__()
            table = torch.as_tensor(table).detach().clone()
            if table.dtype == torch.bool or table.is_floating_point() or table.is_complex():
                raise ValueError(f"hash routing: table must hold integer expert indices, got {table.dtype}")
            table = table.long()
            if table.ndim != 2 or table.shape[0] == 0 or table.shape[1] == 0:
                raise ValueError("hash routing: table must have shape (tokens, k) with k > 0")
            if (table < 0).any():
                raise ValueError("hash routing: expert indices must be non-negative")
            if torch.sort(table, dim=1).values.diff(dim=1).eq(0).any():
                raise ValueError("hash routing: a token cannot select the same expert twice")
            experts = int(table.max()) + 1
            counts = torch.bincount(table.flatten(), minlength=experts)
            if not counts.eq(counts[0]).all():
                raise ValueError(
                    f"hash routing: table does not give every expert exposure k/N: counts={counts.tolist()}")
            self.register_buffer("table", table)

        @property
        def experts(self):
            return int(self.table.max()) + 1

        def selection(self, scores, k, token_ids):
            if token_ids is None:
                raise ValueError("hash routing: token_ids are required")
            if scores.shape[-1] != self.experts:
                raise ValueError(f"hash routing: table has {self.experts} experts but scores have {scores.shape[-1]}")
            if k != self.table.shape[1]:
                raise ValueError(f"hash routing: requested k={k}, table selects {self.table.shape[1]}")
            if not isinstance(token_ids, torch.Tensor):
                raise ValueError("hash routing: token_ids must be an integer tensor")
            if token_ids.dtype == torch.bool or token_ids.is_floating_point() or token_ids.is_complex():
                raise ValueError(f"hash routing: token_ids must be integer, got {token_ids.dtype}")
            ids = token_ids.to(device=scores.device, dtype=torch.long)
            if ids.shape != scores.shape[:-1]:
                raise ValueError(f"hash routing: token_ids have shape {tuple(ids.shape)}, expected {scores.shape[:-1]}")
            if (ids < 0).any() or (ids >= self.table.shape[0]).any():
                raise ValueError("hash routing: token id is outside the frozen table")
            return self.table.to(scores.device)[ids]

        def observe(self, index, scores, k):
            return None

    class AuxFreeBias(torch.nn.Module):
        """Load-balancing bias updated by signed load error."""
        def __init__(self, experts: int, step: float | None):
            super().__init__()
            if step is None:
                raise ValueError("aux-free routing: update step is not derivable from scores; provide it in score units")
            if experts < 1 or step <= 0 or not math.isfinite(step):
                raise ValueError("aux-free routing: experts and update step must be positive and finite")
            self.register_buffer("bias", torch.zeros(experts))
            self.step = float(step)

        def selection(self, scores, k, token_ids):
            if scores.shape[-1] != self.bias.numel():
                raise ValueError(
                    f"aux-free routing: bias has {self.bias.numel()} experts but scores have {scores.shape[-1]}")
            return (scores.detach() + self.bias.to(scores)).topk(k, dim=-1).indices

        def observe(self, index, scores, k):
            experts = scores.shape[-1]
            counts = torch.bincount(index.reshape(-1).cpu(), minlength=experts).to(self.bias)
            target = index.numel() / experts
            self.bias.add_(self.step * torch.sign(target - counts))

    class QuantileBalancing(torch.nn.Module):
        """Per-expert quantile-balancing bias."""
        def __init__(self, experts: int):
            super().__init__()
            if experts < 2:
                raise ValueError("quantile balancing: at least two experts are required")
            self.register_buffer("bias", torch.zeros(experts))

        def selection(self, scores, k, token_ids):
            if not 0 < k < scores.shape[-1]:
                raise ValueError("quantile balancing: k must be smaller than the number of experts")
            if scores.shape[-1] != self.bias.numel():
                raise ValueError(
                    f"quantile balancing: bias has {self.bias.numel()} experts but scores have {scores.shape[-1]}")
            return (scores.detach() + self.bias.to(scores)).topk(k, dim=-1).indices

        def observe(self, index, scores, k):
            with torch.no_grad():
                flat = scores.detach().reshape(-1, scores.shape[-1])
                biased = flat + self.bias.to(flat)
                cutoff = biased.topk(k + 1, dim=-1).values[:, -1]
                q = 1 - k / flat.shape[-1]
                updated = -torch.quantile(flat - cutoff[:, None], q, dim=0)
                self.bias.copy_((updated - updated.mean()).to(self.bias))

    return HashRouting, AuxFreeBias, QuantileBalancing


def __getattr__(name):
    if name not in {"HashRouting", "AuxFreeBias", "QuantileBalancing"}:
        raise AttributeError(name)
    hash_routing, aux_free, quantile = _balancing_types()
    globals().update(HashRouting=hash_routing, AuxFreeBias=aux_free, QuantileBalancing=quantile)
    return globals()[name]


# ----- the MoE block the conformance cases measure -------------------------------------------------------------------

# base sizes: ``topk`` is the number of selected experts (it grows along ``granularity``, as the experts do while each
# expert's hidden width shrinks)
MOE_BASE = {"vocab": 64, "d_model": 32, "ff": 32, "experts": 4, "topk": 2, "shared_ff": 32}
# measured deviations (findings): conformance of the MoE block, Adam and Muon, along width and experts, at batch 2 x
# seq 16. The granularity axis is measured by tests/test_routing.py (its changes are second order in the maximal-update
# reading: the experts' hidden activations start at granularity^(-1/2), so da db dominates the glu's change, which a
# first step at a small lr does not reach).
MOE_EXPECTED: tuple = (
    (("delta", "routed"),
     "discrete re-selection over the step (stated: selection fixed over a step): the positions whose k-th and (k+1)-th "
     "scores cross (0.5-5% of them, measured) jump by w (v_e' - v_e); the score spacing shrinks like 1 / N, and like "
     "n^-1/2 under the router's readout init, so the measured RMS change grows (+0.3); without the switched positions "
     "it is within +0.1 along width"),
    (("param", "W_router"),
     "pre-asymptotic normaliser: at the base shape the router logits are O(1), so the selected scores are top-k order "
     "statistics (S > k act(0)); the readout init shrinks the logits as n^-1/2 and S falls to k act(0), a constant "
     "factor ~1.4 over the measured widths (slope -0.22 for -0.5); along experts the order statistics grow like log N"),
    (("param", "ln_f"),
     "not routing: the same deviation (-1.25 for -1) is measured in the block with the routed experts removed"),
    (("delta", "W_down"),
     "a member's change is coherent only at the positions routed to it (its update is built from them): the RMS over "
     "all members and positions mixes in the incoherent change at the others, whose share 1 - k / N grows with N "
     "(Muon -0.31, Adam -0.15); stated: balanced exposure, the per-member P_eff is not modelled"),
    (("delta", "glu"), "as delta W_down: the members' hidden change, averaged over the positions not routed to them"),
    (("delta", "W_router"),
     "Muon at 32 positions per step: the router's gradient has rank <= 32 = d_model, at the edge of the flat-spectrum "
     "assumption (min(fan_in, fan_out) <= positions); conforms at 512 positions"),
    (("delta", "scores"), "as delta W_router (the sigmoid-like score of the router's change)"),
)


def moe_block(router: str = "sigmoid", shared_act: str = "silu", normalize: bool = True):
    """A pre-norm MoE block on a token embedding: router linear -> ``router`` activation -> top-k route over SwiGLU
    experts (`grouped`: gate and up broadcast, down batched), plus a shared expert (``shared_act``), into a residual add
    and an unembedding. Axes: width (d_model, expert hidden), experts (N grows, k fixed), granularity (N and k grow,
    the expert hidden width shrinks: fine-grained experts at a fixed active parameter count)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    experts = g.dim("experts", experts=1, granularity=1)
    topk = g.dim("topk", granularity=1)
    shared_ff = g.dim("shared_ff", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "W_router"), router, "scores")
    gate = g.act(g.grouped(x, experts, ff, "W_gate"), "silu", "gate")
    up = g.grouped(x, experts, ff, "W_up")
    y = g.grouped(g.mul(gate, up, "glu"), experts, d, "W_down")
    routed = g.route(scores, y, experts, topk, "routed", normalize=normalize)
    shared = g.linear(g.act(g.linear(x, shared_ff, "W_shared_up"), shared_act, "shared_h"), d, "W_shared_down")
    h = g.add(h, g.add(routed, shared, "moe"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g
