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
* change: the weights' change times the values plus the weights times the values' change (claims.MUL_DELTA), summed
  over the k selected members aligned (they are trained by the same output gradient,
  `Assumptions.activation_alignment`), except the members' own changes (the local channel of a member-private matrix
  use, `member_values`: CLT actions, and fluctuations on a member-private input), which add as an uncorrelated sum
  (claims.ROUTE_FORWARD's identity on the changes, UNCORRELATED_MEMBERS); a
  normalised weight's change is (score change) / S (claims.ROUTE_WEIGHT_CHANGE; the selected mean's centering, a
  factor (k - 1) / k read as 1, is stated: SELECTED_MEAN_CENTERING); the selected set is held fixed over a
  step (stated). The weights' change keeps a part along the output gradient that does not shrink with k (the router's
  own descent): aligned in training; at the init reading D^-1/2 of a member's term, the rest sqrt(k) (findings
  2026-10-31);
* backward: the values' gradient is c w_e g for the selected members and 0 for the others, so its RMS over the
  members carries their exposure k / N (claims.ROUTE_BACKWARD_VALUES): this is where each member's data exposure
  B k / N enters the members' parameter gradients, Adam's eps and SGD's lr; a sign-like update sums over the positions
  selecting the member (claims.ROUTED_EFFECTIVE_POSITIONS); the scores' gradient is c <g, v_e - u> / S over the value
  coordinates (CLT at init, aligned in training) on the selected members (claims.SPARSE_RMS over the N members).

`refresh_routed_support` marks the matrix parameters whose output gradient the route supports on its selected members
(derived from the dims, the consumers and each primitive's `local_along`, never names) with the count k, which their
backward sum over the members and their sign-update P_eff read.
"""
from __future__ import annotations

import math
from fractions import Fraction

from .. import provenance, rules
from ..assumptions import Coherence, GradientScale, JOINT_CAPTURE_INDEPENDENCE, JointLaw, Stated
from ..capture import Law, averaged
from ..claims import (MUL_DELTA, ROUTE_BACKWARD_VALUES, ROUTE_FORWARD, ROUTE_NORMALIZER, ROUTE_WEIGHT_CHANGE,
                      SPARSE_RMS)
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Op, Tensor
from ..lipschitz import OpBound, no_rule
from ..sde import Exposure
from .base import Primitive

SPREAD_ROUTING = Stated(
    "spread routing weights",
    "the selected members' scores are comparable (their ratio bounded, as for positive router scores of O(1) logits "
    "at init): each normalised weight is Theta(1/k) and an unnormalised one Theta(score) (claims.ROUTE_NORMALIZER's "
    "bounds); a router that has sharpened onto fewer than k members (one weight ~ 1) makes the rules under-estimate "
    "the routed output and its gradients")

SELECTED_MEAN_CENTERING = Stated(
    "selected-mean centering",
    "normalised weights: the scores' gradient c <g, v_e - u> / S and the weights' change sum_e ds_e (v_e - u) / S read "
    "the members' deviations from their weighted mean u (claims.ROUTE_WEIGHT_CHANGE), which for uncorrelated members "
    "hold 1 - 2 w_e + sum_j w_j^2 ~ (k - 1) / k of a member's square; the rules read 1, an upper bound reached as k "
    "grows. Along an axis growing k from k_base both rise toward the rules by up to sqrt(k_base / (k_base - 1)) "
    "(sqrt 2 from k = 2; an update linear in the gradient, SGD, carries it twice), which a base tuned at k_base does "
    "not see (findings 2026-10-31)")

UNCORRELATED_MEMBERS = Stated(
    "uncorrelated selected members",
    "at init the selected members' outputs are uncorrelated given the input (independent member weights; the "
    "selection and the weights depend on the router only), claims.ROUTE_FORWARD's hypothesis. A member's own change "
    "(its init's CLT action; on a member-private input its update's and grown map's fluctuations, mean zero given "
    "what the members share) adds as sqrt(k); on a shared input the fluctuations correlate through the shared "
    "positions ((2/pi) arcsin((k-1)/(N-1)) per pair) and are read aligned (exact in exponent while k / N or k is "
    "fixed, an over-estimate where k grows as k / N shrinks), as are the coherent parts, inherited changes and the "
    "second-order term")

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
    "with exposure k / N. Selections at different positions are independent given the router (as the P_eff positions "
    "are), so a member's parameter gradient sums over 1 + Binomial(P - 1, k / N) of them "
    "(claims.ROUTED_EFFECTIVE_POSITIONS); routers that specialise by sequence or domain correlate the selections and "
    "raise that count. Unbalanced routing gives members different exposures (each its own lr / eps requirement), not "
    "modelled.")


class Route(Primitive):
    kind = "route"
    first_step_excluded = (
        "top-k routing sends each expert a data-dependent fraction of the positions, so an expert's "
        "parameters are used at batch x seq x top / experts positions, not the uniform batch x seq of "
        "`StepContext.uses`, and the selected weights depend on the router's scores")
    output_factor = True
    assumes = (SPREAD_ROUTING, UNCORRELATED_MEMBERS, FIXED_SELECTION, BALANCED_EXPOSURE)

    claims = ("ROUTE_NORMALIZER", "ROUTE_FORWARD", "ROUTE_BACKWARD_VALUES", "ROUTE_WEIGHT_CHANGE", "SPARSE_RMS",
              "MUL_DELTA")
    # its change also reads the shared sum gains (claims.EQUICORRELATED_SUM)

    builders = ("route",)

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    @staticmethod
    def route(graph: Graph, scores: Tensor, values: Tensor, over: Dim, top: Dim | Mono, name: str,
              normalize: bool = True, scale: Mono | None = ONE, base_scale: float = 1.0,
              free_axes: tuple[str, ...] | None = None, top_base_size: int | None = None) -> Tensor:
        """Top-k routing: c sum over the ``top`` members of ``over`` with the largest scores of w_e values_e.

        ``top``: the number k of selected members, a `Dim` (its size at the shape is the executed k) or a
        `Mono` (how k grows; derivation only, with ``top_base_size`` the integer reference k). ``over`` and a ``top``
        Dim need an exact ``base_size``: the exposure is k/N, constant ``top_base/over_base``. ``normalize``: weights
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
        if top_dim is None:
            if isinstance(top_base_size, bool) or not isinstance(top_base_size, int) or top_base_size <= 0:
                raise ValueError(f"route {name}: top_base_size must be a positive integer when top is a Mono, "
                                 f"got {top_base_size!r}")
            support_base = top_base_size
        else:
            if top_base_size is not None:
                raise ValueError(f"route {name}: top_base_size is derived from the top Dim")
            support_base = top_dim.base_size
        missing = [dim.name for dim in (over, top_dim) if dim is not None and dim.base_size is None]
        if over.base_size is None or support_base is None:
            if over.base_size is None and over.name not in missing:
                missing.append(over.name)
            raise ValueError(f"route {name}: exact reference size is required for dimensions {', '.join(missing)}")
        if support_base > over.base_size:
            raise ValueError(f"route {name}: reference k = {support_base} exceeds {over} = {over.base_size}")
        exposure = Exposure(k - over.size, Fraction(support_base, over.base_size))
        out = graph._op(Route.kind, (scores, values), values.dims[1:], name, top=k, top_dim=top_dim,
                        normalize=normalize, factor=scale, base_scale=base_scale, free_axes=free_axes,
                        exposure_scale=exposure.scale, exposure_constant=exposure.constant)
        refresh_routed_support(graph)
        return out

    def stated(self, op, assumptions=None):
        return self.assumes + ((SELECTED_MEAN_CENTERING,) if op.attrs["normalize"] else ())

    def local_along(self, op, dim, index):
        return dim != op.inputs[0].dims[0]          # sums over its group's members

    def capture_law(self, op, laws, scales):
        if scales.assumptions.capture_joint_law is JointLaw.UNKNOWN:
            return Law.UNKNOWN
        return averaged(laws[1])

    def capture_inputs(self, op, laws, scales):
        return (1,)

    def capture_stated(self, op, laws, scales):
        return (JOINT_CAPTURE_INDEPENDENCE,) if self.capture_law(op, laws, scales) is not Law.UNKNOWN else ()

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
        da_b, a_db, da_db = (rules._present_terms(MUL_DELTA, (i,), a=weight, da=dweight, b=xs[1], db=dvalue)
                             for i in range(len(MUL_DELTA.terms)))
        weights, members = [t + gain for t in da_b], [t + gain for t in a_db]
        if op.attrs["member_values"]:
            if ctx.channel == rules.Channel.LOCAL and dvalue is not None:
                # the members' own changes are uncorrelated across them (UNCORRELATED_MEMBERS): ROUTE_FORWARD's identity
                members = ROUTE_FORWARD.exponent(scale=ONE, weight=weight, top=op.attrs["top"], value=dvalue)
            if ctx.assumptions.gradient_scale != GradientScale.TRAINING:
                # the weights' change: its part along the output gradient (Cov(v) g) is D^-1/2 of a member's term while
                # <g, v_e - u> is a CLT sum over the values' D coordinates (as `backward`), the rest adds as sqrt(k)
                size = op.output.size
                coherent = rules.aligned_gain(size, Coherence.INDEPENDENT) - rules.aligned_gain(size, Coherence.ALIGNED)
                own = rules.aligned_gain(op.attrs["top"], Coherence.INDEPENDENT)
                weights = [t + gain + coherent for t in da_b] + [t + own for t in da_b]
        return [t + ctx.factor(op) for t in weights + members + [t + gain for t in da_db]]

    def backward(self, op, xs, g, p, factor, a):
        top, over = op.attrs["top"], op.inputs[0].size     # inputs[0] has the one dim `over` (checked in `route`)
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

    def lipschitz(self, op, xs, weight, ctx):
        members = ctx.size(op.inputs[1].dims[0])
        if executed_k(op, ctx) < members:
            return no_rule(op, "no finite bound: the top-k selection jumps where the biased scores tie")
        if op.attrs["normalize"]:
            return no_rule(op, "no finite bound: s / sum(s) is unbounded where the scores sum to 0")
        # every member selected: out = c sum_e s_e v_e, and ||sum_e s_e v_e|| <= ||s|| ||v||_F (Cauchy-Schwarz over the
        # N members): RMS at most |c| N RMS(s) RMS(v); bilinear, so each factor's change times the other's bound
        c = abs(executed_scale(op, ctx)) * members
        s, v = (x.size_in("rms") for x in xs)
        return OpBound(("rms", "rms"), (c * v, c * s), c * s * v)

    def constants(self, op, step):
        from .dependence import zero_unless
        scores, values = step.nonzero(0), step.nonzero(1)
        lead = scores.dim() - 1
        terms = scores.reshape(*scores.shape, *[1] * (values.dim() - lead - 1)) & values
        return zero_unless(terms.any(lead), step.out_shape)

    def demand(self, op, step, out):
        # out = c sum over the selected members of w_e v_e (`torch_ops.route`); which k members are selected is value
        # dependent, so any may be. A value is read where its score is not an exact zero (its weight is then zero); a
        # score is read where its member's value is not an exact zero on a demanded output, except normalised weights
        # that are the constant 1: a single selected member, or a single score not an exact zero (scores after the
        # router's activation are positive, so that score is always selected)
        scores, values = step.nonzero(0), step.nonzero(1)
        lead = scores.dim() - 1
        flat = values.reshape(*values.shape[:lead + 1], -1)
        row = out.reshape(*out.shape[:lead], -1)
        read_values = row.unsqueeze(lead) & scores.unsqueeze(-1)
        read_scores = (row.unsqueeze(lead) & flat).any(-1)
        if op.attrs["normalize"]:
            several = (scores.sum(-1, keepdim=True) > 1) & (executed_k(op, step.ctx) > 1)
            read_scores = read_scores.any(-1, keepdim=True) & scores & several
        return [read_scores, read_values.reshape(values.shape)], None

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
        selected = model.fixed_map(scores, lambda a: a * keep, scores.axes)
        if op.attrs["normalize"]:
            weights = tape.smooth(lambda a: a / a.sum(-1, keepdim=True), [selected], [0], scores.axes)
        else:
            weights = selected
        out = tape.bilinear(members_sum, weights, values, model.act_axes(op.output))
        f = model.factor(op)
        return tape.scale(out, Scalar(op.attrs["base_scale"] * f.coef, f.exp), name)

    # ----- frontend ------------------------------------------------------------------------------------------------
    def traced(self):
        return (route,)

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        configurations = builder.literal(node, 6, "configuration")
        if any(configuration is not None for configuration in configurations):
            names = sorted({type(configuration).__name__ for configuration in configurations
                            if configuration is not None})
            raise FrontendError(
                f"{node.name}: route configuration {', '.join(names)} cannot be lowered exactly; "
                "configured routing selection and state transitions are not represented in the engine graph")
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



ROUTED_ATTRS = ("support_over", "support", "exposure_scale", "exposure_constant")
DENSE = "dense"


def refresh_routed_support(graph: Graph) -> None:
    """Mark each member parameter (a route's group among its dims) whose output gradient carries one route's selection
    (`carried_selections`) with ``support_over`` = the group, ``support`` = k, the route's exposure and whether its input
    is member-private (``private_input``, `member_private`), and each route with whether its values are a member-private
    matrix use (``member_values``), from the whole graph (`solve.derive` re-runs it, so a consumer added after the route
    counts)."""
    groups = {op.inputs[0].dims[0] for op in graph.ops if op.kind == Route.kind}
    for op in graph.ops:
        if op.kind != Route.kind and op.attrs.get("support_over") in groups:
            for attr in ROUTED_ATTRS + ("private_input",):
                op.attrs.pop(attr, None)
    for over in groups:
        carried = carried_selections(graph, over)
        for op in graph.ops:
            route = carried.get(id(op.output))
            if op.param is None or over not in op.param.shape or not isinstance(route, Op):
                continue
            if "support_over" in op.attrs:
                raise ValueError(f"{op.output.name} carries the selections of routes over {op.attrs['support_over']} "
                                 f"and {over}: nested routing is not derived")
            op.attrs.update(zip(ROUTED_ATTRS, (over, route.attrs["top"], route.attrs["exposure_scale"],
                                               route.attrs["exposure_constant"])))   # Mono attrs: `Graph.along` maps them
            op.attrs["private_input"] = bool(op.inputs) and member_private(op.inputs[0], over)
    for op in graph.ops:
        if op.kind == Route.kind:
            op.attrs["member_values"] = member_values(op)


def support_stated(op: Op) -> tuple[Stated, ...]:
    """What a parameter use carrying a route's selection rests on: the route's balance (its exposure and routed count)
    and spread weights."""
    return (BALANCED_EXPOSURE, SPREAD_ROUTING) if "support_over" in op.attrs else ()


def member_values(op: Op) -> bool:
    """Whether a route's values are a member-private matrix use (`private_rows`) whose change splits by coherence (it
    carries this route's selection, ``support_over``, `primitives.linear.SPLIT_DELTA`): its local-channel change is then
    uncorrelated across the members (UNCORRELATED_MEMBERS)."""
    producer, over = op.inputs[1].producer, op.inputs[0].dims[0]
    return producer is not None and producer.attrs.get("support_over") == over and private_rows(producer, over)


def private_rows(op: Op, over: Dim) -> bool:
    """Whether ``op`` is a matrix use with a random init whose rows along ``over`` are each member's own (the group is
    among its parameter's dims, not summed, and in its output)."""
    from . import of
    from .linear import summed_side
    p = op.param
    return (p is not None and of(op).applies_matrix and not p.zero_init and over in p.shape
            and over not in summed_side(op) and over in op.output.dims)


def member_private(t: Tensor, over: Dim) -> bool:
    """Whether each member's slice of ``t`` (along ``over``) is a function of that member's own init and of what the
    members share, with no part common to them: the output of `private_rows`, or of a parameter-free op local along
    ``over`` (`Primitive.local_along`) whose inputs all carry ``over`` and are member-private. Conservative: an input
    without the group, or a shared parameter, adds a part common to the members."""
    from . import of
    op = t.producer
    if op is None or over not in t.dims:
        return False
    if private_rows(op, over):
        return True
    return op.param is None and all(of(op).local_along(op, over, i) is True and member_private(x, over)
                                    for i, x in enumerate(op.inputs))


def carried_selections(graph: Graph, over: Dim) -> dict[int, Op | str]:
    """For each tensor whose gradient is reached, the route over ``over`` whose selection that gradient is supported on,
    or DENSE (by tensor id). A route gives its scores and values its selection (whatever reaches its output); an op
    local along the group (`Primitive.local_along`) passes on its output's; a loss, a tensor without the group, or a
    member- or position-mixing op makes it dense; dense joined with a selection is dense, two routes' selections (a
    union) are rejected; an op that passes no gradient (`Primitive.backward_zero`) contributes nothing."""
    from . import of
    consumers: dict[int, dict] = {}
    for op in graph.ops:
        for t in op.inputs:
            consumers.setdefault(id(t), {})[op] = None
    losses = {id(t) for t in graph.loss_inputs}
    carried: dict[int, Op | str] = {}
    for op in reversed(graph.ops):
        t = op.output
        reaching = {DENSE} if id(t) in losses else set()
        for user in consumers.get(id(t), ()):
            blocked = of(user).backward_zero(user, [False] * len(user.inputs), None if user.param is None else False)[0]
            out = carried.get(id(user.output))
            for index, x in enumerate(user.inputs):
                if x is not t or blocked[index]:
                    continue
                if user.kind == Route.kind and user.inputs[0].dims[0] == over:
                    reaching.add(user)
                    continue
                if out is None:
                    continue
                local = out is not DENSE and of(user).local_along(user, over, index)
                if local is None:
                    raise ValueError(f"{user.output.name}: {user.kind} does not determine whether its input {index} "
                                     f"keeps route {out.output.name}'s selection along {over} (`Primitive.local_along`)")
                reaching.add(out if local else DENSE)
        routes = sorted((r for r in reaching if r is not DENSE), key=lambda r: r.output.name)
        if len(routes) > 1 and DENSE not in reaching:
            raise ValueError(f"{t.name} carries the selections of routes {routes[0].output.name} and "
                             f"{routes[1].output.name} over {over}: the count of a union of selections is not derived")
        if reaching:
            carried[id(t)] = routes[0] if len(reaching) == 1 and routes and over in t.dims else DENSE
    return carried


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
    experts = scores.shape[-1]
    if isinstance(k, bool) or not isinstance(k, int) or not 0 < k <= experts:
        raise ValueError(f"route: k must be a positive integer no greater than the {experts} experts, got {k!r}")
    if configuration is not None and bias is not None:
        raise ValueError("route: pass either bias or configuration, not both")
    index = None
    if update_state and configuration is None:
        raise ValueError("route: update_state requires a routing configuration")
    if configuration is not None:
        # a selection too (it reads the router's scores and the balancing state), held like the unconfigured draw
        index = torch_ops.select(lambda: configuration.selection(scores, k, token_ids))
    out = torch_ops.route(scores, values, k, normalize, scale, bias=bias, index=index)
    if update_state:
        configuration.observe(index, scores, k)
    return out


# ----- the MoE block the conformance cases measure -------------------------------------------------------------------

# base sizes: ``topk`` is the number of selected experts (it grows along ``granularity``, as the experts do while each
# expert's hidden width shrinks)
MOE_BASE = {"vocab": 64, "d_model": 32, "ff": 32, "experts": 4, "topk": 2, "shared_ff": 32}
# measured deviations (findings): conformance of the MoE block, Adam and Muon, along width and experts, at batch 2 x
# seq 16. The granularity axis is measured by tests/test_routing.py (its entries are qualified by the axis; Muon's
# experts' changes are open there).
MOE_EXPECTED: tuple = (
    (("granularity", "delta", "routed"),
     "pre-asymptotic: the engine's 0 (the training reading, the weights' term aligned whole; the init reading's "
     "D^-1/2 part along the output gradient gives the same 0 along granularity alone) is the router's own descent, "
     "k^0, which in a toy layer (D = 32) is 40x below the members' term at k = 128, so the members' term (k^-1/2) "
     "dominates to k ~ 2e5 (measured -0.47 at k = 2-8; scores frozen: -0.48 for the engine's -1/2; findings "
     "2026-10-31)"),
    (("experts", "delta", "routed"),
     "pre-asymptotic in P k / N, the positions routed to a member per step, whose sign-update dilution the engine's "
     "P_eff -> 1 drops (stated, measured: Adam +0.28 at 4-16 experts, +0.12 at 16-64; +0.09 at P = 4; findings "
     "2026-10-30)"),
    (("param", "W_router"),
     "pre-asymptotic normaliser: at the base shape the router logits are O(1), so the selected scores are top-k order "
     "statistics (S > k act(0)); the readout init shrinks the logits as n^-1/2 and S falls to k act(0), a constant "
     "factor ~1.4 over the measured widths (slope -0.22 for -0.5); along experts the order statistics grow like log N"),
    (("param", "ln_f"),
     "not routing: the same deviation (-1.25 for -1) is measured in the block with the routed experts removed"),
    (("delta", "W_down"),
     "a member's change is coherent only at the positions routed to it (its update is built from them): the RMS over "
     "all members and positions mixes in the incoherent change at the others, whose share 1 - k / N grows with N "
     "(Muon -0.31, Adam -0.15); stated: balanced exposure"),
    (("delta", "glu"), "as delta W_down: the members' hidden change, averaged over the positions not routed to them"),
    (("delta", "W_router"),
     "Muon at 32 positions per step: the router's gradient has rank <= 32 = d_model, at the edge of the flat-spectrum "
     "assumption (min(fan_in, fan_out) <= positions); conforms at 512 positions"),
    (("delta", "scores"), "as delta W_router (the sigmoid-like score of the router's change)"),
    # the router-only block along width x granularity jointly (axis "t", tests/test_routing.py), 12 seeds x 8 offsets.
    # Both rise toward the rules from below (an upper bound with their constants, not from a base tuned at k = 2)
    (("t", "delta", "scores"),
     "pre-asymptotic: SGD +0.11 ± 0.04 for 0 is the gradient's stated selected-mean centering ((k - 1) / k, 0.52 at "
     "k = 2); Muon +0.32 ± 0.02 the update's stated row-space share (rank N = 4-16 below the ~26 distinct inputs per "
     "step: share 0.27 -> 1 at N = 32; over its square root the change measures -0.08 to -0.01 per octave; +0.09 at 4 "
     "positions); Adam -0.15 lies below. Not the score normaliser: the logits stay O(1) along t (S / k 1.04 -> 1.08 "
     "over t = 1-16; findings 2026-10-31)"),
    (("t", "delta", "routed"),
     "pre-asymptotic: SGD -0.28 ± 0.06 and Muon -0.05 ± 0.04 for -1/2 (Adam -0.53) carry the scores' rise times the "
     "weights' factor (-0.37 to -0.38: the centering); local slopes reach -0.54 / -0.53 at t = 16-32, and at "
     "k_base = 8 with 4 positions all three conform (findings 2026-10-31)"),
)


def moe_block(router: str = "sigmoid", shared_act: str = "silu", normalize: bool = True):
    """A pre-norm MoE block on a token embedding: router linear -> ``router`` activation -> top-k route over SwiGLU
    experts (`grouped`: gate and up broadcast, down batched), plus a shared expert (``shared_act``), into a residual add
    and an unembedding. Axes: width (d_model, expert hidden), experts (N grows, k fixed), granularity (N and k grow,
    the expert hidden width shrinks: fine-grained experts at a fixed active parameter count)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    # base sizes 1: the exact exposure constant k/N is for the unit reference point
    experts = g.dim("experts", base_size=1, experts=1, granularity=1)
    topk = g.dim("topk", base_size=1, granularity=1)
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
