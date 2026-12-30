"""feature_softmax: a softmax over an explicit trailing feature dim ``over`` of N entries, p = softmax(x) along it (e.g.
router probabilities over N experts), a block of features and positions, or the groups of a fixed index table
along a position axis (``groups``: each entry normalised over the entries of its group, e.g. a graph's edge softmax
over each node's incoming edges), a fixed N.

Theory: a softmax over n slots (claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE, the claims of `pool`'s
weights), read with n = N: each weight is ~1/N under spread logits (`SPREAD_MEMBERS`), and the weights' change from a
logit change and the logits' gradient are dp = p (ds - <p, ds>): v - N. N may grow along any scaling axis on which
every sum computing its logits adds a fixed number of terms (validated along the experts, stacked routers included);
a sum whose terms grow with it is refused (`joint_growth`). Unlike `softmax` (attention weights over the implicit key
positions), a block binds physical axes: their Cartesian product is the N entries of one row.

First step (`first_step`, feature dim only): the weights' and the backward map's moments over Gaussian logits of the
predicted RMS (`LOGIT_LAW`), using row moment enclosures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, lru_cache, partial

import numpy as np

from .. import core, provenance, rulelang
from ..assumptions import KEY_COUNT_SCORE_RATE, SPREAD_MEMBERS, Stated
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..defn import rows, scalar, term
from ..defn.memo import dependent, table, term_for
from ..exponents import ONE, is_mono
from ..graph import Count, Dim, Graph, Reduction, Tensor
from ..lipschitz import OpBound, const, extent
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Require, Var, claim
from ..index_maps import IndexMap, Map, position_wise
from .base import (ALL, ANY, FEATURES, POSITION, SCALE, BroadcastShift, Dependence, Primitive, Sums,
                   _upstream, attr_axes, coupled_examples, couples_slots, own_first, passes)
from ..constants import checked, midpoint, correlation_midpoint
from ..softmax_moments import BACKWARD, FORWARD, KEY, MehlerSeries, expect, row_moments
from .softmax import mean_sum_p2

OVER = Var("over_size")
PAIR_DEGREES = (4, 8, 12, 16)       # Mehler truncation degrees tried, in order (`pair_correlation`)
ROOT_DEGREES = (8, 12, 16)         # degrees of the polynomial brackets (`_root`)


def _require_core():
    if not core.available():
        raise DerivationError(f"{core.UNAVAILABLE.name}: cannot establish block softmax reads")


def _over(op):
    """The three row domains are exclusive, including on replay after an attribute edit."""
    over = op.attrs.get("over")
    if isinstance(over, Reduction):
        _require_core()
        if "groups" in op.attrs or over.groups != 1 or not over.axes or "row" not in op.attrs:
            raise DerivationError("block softmax requires one ungrouped reduction")
    elif "row" in op.attrs or not (over == () if "groups" in op.attrs else isinstance(over, Dim)):
        raise DerivationError("conflicting softmax row domains")
    return over


class FeatureSoftmax(Primitive):
    kind = "feature_softmax"
    sums_operands = False
    unit_constant = False
    equivariant = True                  # equal logits along any dim give equal weights along it
    first_step_excluded = (
        "the joint logit law and position covariance for a block or grouped softmax are not derived")
    assumes = (SPREAD_MEMBERS,)

    def defn(self, op):
        x, = op.inputs
        features = term.features(x.dims)
        over = _over(op)
        if isinstance(over, Reduction):
            layout = x.physical_layout
            if layout is None or len(layout) != over.rank:
                raise DerivationError("unverified softmax block layout")
            row = op.attrs["row"]
            if len(row.labels) != over.rank or _source_axes(row) != over.axes:
                raise DerivationError("softmax reduction does not match the executed axes and counts")
            labels = list(term.laid_out(x, features, layout=layout, counted=True))
            current = _sizes(x, op.counts, over.axes)
            fixed = tuple(zip(over.axes, over.fixed_extents(op.counts.position_extents), strict=True))
            for (axis, n), e in zip(fixed, current, strict=True):
                if isinstance(e, Count) and labels[axis].dim is None:
                    labels[axis] = replace(labels[axis], extent=n if n is not None else e.expr)
            if not all(_same_extent(op.counts, a, b) for a, b in zip(current, over.extents, strict=True)):
                raise DerivationError("softmax reduction does not match the executed axes and counts")
            out = term.softmax(term.Input(tuple(labels), 0), tuple(labels[i] for i in over.axes))
        elif "groups" not in op.attrs:
            along = term.feature(op.attrs["over"], attr=("over", 0))
            scores = term.Input(term.laid_out(x, (*features[:-1], along)), 0)
            out = term.softmax(scores, along)
        else:
            axis, ids = op.attrs["axis"], op.attrs["groups"]
            labels = list(term.laid_out(x, features))
            pos = labels[axis] = replace(labels[axis], count=ONE, extent=len(ids))
            scores = term.Input(tuple(labels), 0)
            target = term.Label("target", term.POSITION, extent=pos)
            same = term.pred(("=", ("table", ids, pos), ("table", ids, target)))
            masked = term.co("where", same, scores, term.Const((), float("-inf")))
            weights = term.softmax(masked, pos)
            out = term.ein(scores.labels, weights, term.pred(("=", pos, target)))

        def execute(xs, w, ctx):
            import torch
            if isinstance(over, Reduction):
                if xs[0].ndim != over.rank or any(n is not None and xs[0].shape[i] != n for i, n in fixed):
                    raise DerivationError("block softmax requires its declared physical extents")
                if any(n is None and xs[0].shape[i] < 2 for i, n in fixed):
                    raise DerivationError("block softmax needs at least two entries on each unbound axis; "
                                          "bind singleton extents before derivation")
                end = tuple(range(-len(over.axes), 0))
                block = xs[0].movedim(over.axes, end)
                from ..defn.run import float_work
                weights = torch.softmax(float_work(block.flatten(end[0])), dim=-1)
                return weights.to(block.dtype).reshape_as(block).movedim(end, over.axes)
            if "groups" not in op.attrs:
                return torch.softmax(xs[0], dim=-1)
            x = xs[0].movedim(axis, -1)
            same = _same_group(op, x.device)
            shift = torch.where(same, x[..., None, :], float("-inf")).amax(-1)       # each entry's group max
            e = torch.exp(x - shift)
            return (e / (e @ same.to(e.dtype).T)).movedim(-1, axis)

        # One product count, still subject to the upstream sum restriction on every ray.
        restricted = ((out.args[1], 0),) if isinstance(over, Reduction) else ()
        definition = term.Defn(out, execute, fixed_sums_of=restricted, float_work=isinstance(over, Reduction))
        if isinstance(over, Reduction):
            _verified_row(op, definition)
        return definition

    builders = ("feature_softmax", "group_softmax")

    sums = Sums.DECLARED

    def index_map(self, op):
        if isinstance(op.attrs["over"], Reduction):
            return super().index_map(op)
        # a group softmax normalises over the groups of a position axis, on the position axis or another
        if "groups" not in op.attrs:
            return position_wise(op)
        return IndexMap((Map(("window", True)) if op.attrs["axis"] == 1 else Map(keys="all"),), None)

    def own_stated(self, op, assumptions=None):
        # fixed group sizes: 1/N is Theta(1), only `coupled_examples`
        if _over(op) == ():
            return coupled_examples(op)
        stated = super().own_stated(op, assumptions)
        over = op.attrs["over"]
        if isinstance(over, Reduction):
            if KEY_COUNT_SCORE_RATE not in stated:
                stated += (KEY_COUNT_SCORE_RATE,)
            if None in over.fixed_extents(op.counts.position_extents):
                stated += (UNBOUND_AXES,)
        return stated + (COUPLED_ROWS,) if couples_slots(op) else stated

    def own_gains(self, op):
        if "groups" in op.attrs or couples_slots(op):
            return own_first("it mixes positions, which hold other rows")

    @staticmethod
    def feature_softmax(graph: Graph, x: Tensor, over: Dim, name: str) -> Tensor:
        """Softmax of ``x`` along its last dim ``over``, executed along the last axis."""
        if not x.dims or x.dims[-1] != over:
            raise ValueError(f"feature_softmax {name}: {x.name}'s last dim must be {over}, not "
                             f"{x.dims[-1] if x.dims else 'absent'}")
        layout = x.physical_layout
        if layout is not None and layout[-1] != over:
            raise DerivationError(f"feature_softmax {name}: {x.name} is executed with {layout[-1]} last, not {over}")
        return _build(graph, x, over, name)

    @staticmethod
    def group_softmax(graph: Graph, x: Tensor, axis: int, groups: tuple[int, ...], name: str) -> Tensor:
        """Softmax of ``x`` over the entries of position axis ``axis`` (physical) with equal ``groups`` ids (a fixed
        index table, one id per entry), each group a fixed number of entries."""
        layout = x.physical_layout
        if layout is None or not -len(layout) <= axis < len(layout):
            raise ValueError(f"group_softmax {name}: axis {axis} outside {x.name}'s verified physical layout")
        extent = layout[axis]
        if not is_mono(extent) or extent.powers:
            raise ValueError(f"group_softmax {name}: {x.name}'s axis {axis} ({extent}) is not a position axis of "
                             "fixed extent")
        return graph._op(FeatureSoftmax.kind, (x,), x.dims, name, over=(), axis=axis % len(layout),
                         groups=tuple(groups))

    # ----- theory --------------------------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        # softmax(x + c) = softmax(x) for c constant along ``over`` (one entry: always 1); over a group of positions,
        # for c the same at every position (a bias)
        over = _over(op)
        if over == ():
            return [passes(out) | {POSITION}]
        if not core.available():  # only the original trailing feature kernel is available
            return [passes(out) | {FEATURES} | ({ANY} if over.extent == 1 else set())]
        definition = term_for(self, op)
        r = _verified_row(op, definition)
        if r.flat[0]:
            return [ALL]
        if isinstance(over, Reduction):
            _check_joint_paths(*op.inputs)
        labels = definition.out.labels
        features = tuple(l for l in labels if l.sort == term.FEATURE)
        positions = tuple(l for l in labels if l.sort == term.POSITION)

        def accepts(support):
            return rows.row(op, definition, varies=support).shift

        # Verify the whole support. Functions on subsets are broadcasts of functions on it.
        allowed = tuple(l for l in features if accepts((l,)))
        if not accepts(allowed):
            raise DerivationError("cannot establish the joint broadcast shift")
        kinds = {BroadcastShift(frozenset(allowed))}
        if accepts(features):
            kinds.add(POSITION)
        if accepts(positions):
            kinds.add(FEATURES)
        return [passes(out) | kinds]

    def _rules(self, op):
        over = _over(op)
        if isinstance(over, Reduction):
            r = _verified_row(op, term_for(self, op))
            x, = op.inputs
            _check_growth(x, over, op.output.name)
            if not r.flat[0]:
                _check_joint_paths(x)
        return super()._rules(op)

    def local_along(self, op, dim, index):
        # dx_e = p_e (g_e - <p, g>): <p, g> is the loss's derivative along a common scale of the row's weights, which
        # is a `SCALE` (one factor along every feature dim) only when ``over`` is the output's one feature dim
        if isinstance(op.attrs["over"], Reduction):
            return super().local_along(op, dim, index)
        if dim != op.attrs["over"]:
            return True
        return SCALE if op.output.dims == (dim,) else False

    rule_set = rulelang.RuleSet(
        "feature_softmax",
        # N weights summing to 1, each within e^{+-2M}/N for a logit range <= 2M (spread: assumed)
        forward=Do(rulelang.Regime(0, "input"), claim("BLOCK_SOFTMAX_WEIGHTS", size=OVER)),
        # dp = p (ds - <p, ds>), and the logits' gradient the same map of the weights' gradient
        delta=If(Absent(DX), NOTHING, Do(Require(DX, BOUNDED_CHANGE), claim("BLOCK_SOFTMAX_DERIVATIVE", v=DX,
                                                                              size=OVER))),
        backward=(claim("BLOCK_SOFTMAX_DERIVATIVE", v=G, size=OVER),))
    claims = rule_set.claims()

    def carried(self, op):
        return ()                           # weights over the entries, not the logits' coordinates

    def dependence(self, op):
        # `predict` reads the N logits along ``over`` as i.i.d. (`mean_sum_p2`, `correlation_map`)
        if not isinstance(op.attrs["over"], Dim):
            return Dependence()
        return Dependence(along=tuple((0, a) for a in attr_axes(self, op, 0, "over")))

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def lipschitz(self, op, xs, weight, ctx):
        if "groups" in op.attrs or couples_slots(op):
            # the Jacobian diag(p) - p p^T has l_inf row sums 2 p_e (1 - p_e) <= 1/2, and every weight is at most 1
            return OpBound(("max",), (const(0.5),), const(1.0), "max")
        # per row of N entries ||dp||_2 <= ||dp||_1 <= max |ds| (softmax's l1 bound) and ||p||_2 <= 1: over a slot's
        # numel / N rows the RMS change is at most max |ds| / sqrt(N) and the RMS at most 1 / sqrt(N)
        over = op.attrs["over"]
        n = extent(ctx, over.extents if isinstance(over, Reduction) else (over,))
        unit = n ** -0.5
        return OpBound(("max",), (unit,), unit, also={"max": const(1.0), "l1": extent(ctx, op.output.dims) / n})

    # ----- execution -----------------------------------------------------------------------------------------------

    def predict(self, op, xs, ctx):
        if isinstance(op.attrs["over"], Reduction):
            raise FirstStepRefused(f"{op.output.name}: block softmax moments require a joint logit covariance law")
        if "groups" in op.attrs:
            raise FirstStepRefused(f"{op.output.name}: grouped softmax moments require position covariance "
                                   "statistics")
        from ..defn.laws import Gram, Law, LawMoments
        (x, rho), n = xs[0], ctx.size(op.attrs["over"])
        rms, state = math.sqrt(mean_sum_p2(n, x) / n), getattr(ctx, "moments", None)
        correlation = partial(_weights_rho, n, x, rho)
        if state is None:
            return rms, correlation()
        # in a law the weights' correlation (a certified Mehler enclosure) is computed only where something reads it
        state[op.output] = law = Law(rms, {term.POSITION: Gram(correlation)})
        return LawMoments(law)

    limit_masked = True

    def first_step(self, op, xs, y, sc):
        if not isinstance(op.attrs.get("over"), Dim):       # over a position axis's groups (`first_step_excluded`)
            return super().first_step(op, xs, y, sc)
        from ..step_constants import StepRule, mapped_signal, mapped_uses, sign_mean
        sc.state(LOGIT_LAW)
        n, rms = sc.ctx.size(op.attrs["over"]), xs[0].rms
        m = member_moments(n, rms)
        z = sc.uses_of(xs[0])

        def backward(g):
            # dx_e = p_e (g_e - <p, g>): given the weights, Gaussian of variance sigma^2 w_e (claim
            # `softmax_backward_second_moment`, w_e its energy per entry) over the logits' law
            if m.energy == 0.0:                                 # one entry: p = 1, so dx = g - g
                return (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0),)
            return (mapped_signal(sc, g, z, correlation_map(n, rms, backward=True), math.sqrt(m.energy / n),
                                  sign_mean() * g.rms * m.root / n, 3.0 * n * m.energy_sq / m.energy ** 2),)
        # every weight is positive with mean 1/N (N exchangeable weights summing to 1, claims.BLOCK_SOFTMAX_WEIGHTS)
        return StepRule(backward, abs_mean=1.0 / n, kurt=n * m.sum_p4 / m.sum_p2 ** 2,
                        uses=mapped_uses(z, correlation_map(n, rms)))

    def limit(self, op, model, xs, layer, name):
        if isinstance(op.attrs["over"], Reduction):
            raise LimitRefusal(f"{name}: softmax over physical axes requires the joint row layout")
        x, fn = xs[0], model.fn(op)
        if x.mask is not None:
            visible = ~x.mask.expand(x.shape)
            counts = _in_groups(op, visible) if "groups" in op.attrs else visible.sum(-1, keepdim=True)
            if bool((counts == 0).any()):
                raise LimitRefusal(f"{name}: an empty masked softmax group produces NaNs in execution")
            plain = fn
            fn = lambda value: plain(value.masked_fill(x.mask, float("-inf")))
        return model.smooth(fn, op, x, model.act_axes(op.output), name)

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..calculus import ADAM, FLAT_SPECTRUM
        from ..validate import SMALL_SIZES, ConformanceCase, Deviation, powered_seeds
        from .depth_read import final_gain_mean
        from .route import MOE_BASE, ROUTER_RANK, ROUTER_RANK_CAP, moe_block
        predicted = (("forward", "routed"), ("grad", "gate"), ("grad", "glu"), ("grad", "W_router"),
                     *((q, name) for q in ("grad", "param") for name in ("W_gate", "W_up", "W_down")))
        along = (("delta", "routed", ROUTED_CHANGE), ("delta", "scores", WEIGHTS_CHANGE),
                 ("param", "W_router", ROUTER_SUM), *((q, name, SELECTED_WEIGHTS) for q, name in predicted))
        kwargs = (("ratios", (1, 2, 4)), ("base", MOE_BASE), ("batch", 2), ("seq", 16), ("seeds", powered_seeds(46)),
                  ("gradient_scale", "init"))   # 46 needed: the experts' damped W_gate along experts

        def graph():
            return moe_block("softmax", shared_act="softplus", normalize=False)

        known = (*(Deviation(q, name, "lower", why, axis="experts") for q, name, why in along),
                 Deviation("delta", "W_router", "lower", ROUTER_RANK, axis="experts", rests_on=FLAT_SPECTRUM,
                           cap=ROUTER_RANK_CAP))
        return ConformanceCase(graph=graph, allowance=SMALL_SIZES, axes=("width", "experts"),
                               optimizers=("adam", "muon"), kwargs=kwargs, known=known,
                               derived=cache(lambda: final_gain_mean(graph(), ADAM, dict(kwargs))))


# deviations of the case from the rules (measured in docs/findings_log.md, "A raw top-k of softmax router weights")
SELECTED_WEIGHTS = "`SPREAD_MEMBERS`: the selected weights carry the order-statistic factor of the Gaussian logit law"
ROUTER_SUM = "the logit gradient's law summed over positions; above the law, not derived"
ROUTED_CHANGE = ("`SPREAD_MEMBERS`' order-statistic factor (about +0.5, as on the routed output) and a rest not "
                 "derived; not selection switching: the measured passes hold the selection")
WEIGHTS_CHANGE = "the weights' change: Adam matches -1 + sigma / sqrt(2 ln N); Muon has no law; not derived"


def _same_group(op, device=None):
    """The (entries, entries) mask of a grouped softmax's entries sharing a group."""
    import torch
    ids = torch.tensor(op.attrs["groups"], device=device)
    return ids[:, None] == ids[None, :]


def _in_groups(op, mask):
    """For each entry along the op's axis, how many entries of its group ``mask`` sets."""
    import torch
    axis = op.attrs["axis"]
    counts = mask.movedim(axis, -1).to(torch.float64) @ _same_group(op, mask.device).to(torch.float64).T
    return counts.movedim(-1, axis)


def _verified_row(op, definition):
    r = rows.row(op, definition)
    over = op.attrs["over"]
    labels = definition.out.labels
    axes = tuple(labels[i] for i in over.axes) if isinstance(over, Reduction) else labels[-1:]
    if not (r and r.ordered and r.inputs == (0,) and r.shift and r.axes == axes
            and rows.source(definition.out) == (r.scores, r.axes)
            and sum((a.terms for a in r.axes), ONE) == over.size):
        raise DerivationError("block softmax needs a verified direct row over the bound axes")
    if not scalar.divisor(op, definition, ()):
        raise DerivationError("block softmax needs finite logits and a nonempty denominator")
    return r


def _source_axes(row):
    cut = rows.source(row)
    if not cut:
        raise DerivationError("need the same computation as an exponential row over one input")
    source, axes = cut
    if not (isinstance(source, term.Input) and source.index == 0 and not source.one_hot and source.labels == row.labels):
        raise DerivationError("need the same computation as an exponential row over one input")
    return tuple(source.labels.index(l) for l in axes)


def _position_count(counts, x, axis, entry):
    from ..index_maps import current_extent
    if not is_mono(entry) or "batch" in entry.axes:
        return None
    recorded = counts.position_extents
    if x.producer is None and (x.name, axis) in recorded:
        expr = ("input", x.name, axis)
    elif axis == 1 and entry == counts.seq and (span := current_extent(x, counts)).sequence:
        if span.axis == entry:
            return Count(entry)  # implicit sequence
        expr = span.axis
    else:
        return None
    if isinstance(expr, tuple) and expr[0] == "input" and expr[1:] in recorded:
        base, scale = recorded[expr[1:]]
        if scale == entry and base is not None and base > 0:
            return Count(entry, expr)


def _same_extent(counts, a, b):
    # A projection can identify recorded inputs of equal base and projected growth (index_maps._shared).
    if a == b:
        return True
    if (isinstance(a, Count) and isinstance(b, Count) and a.scale == b.scale
            and isinstance(a.expr, tuple) and isinstance(b.expr, tuple) and a.expr[0] == b.expr[0] == "input"):
        law = counts.position_extents.get(a.expr[1:])
        return law is not None and law == counts.position_extents.get(b.expr[1:])
    return False


def _sizes(x, counts, axes):
    layout = x.physical_layout
    sizes = []
    for axis in axes:
        entry = layout[axis]
        if isinstance(entry, Dim) and "batch" not in entry.size.axes:
            sizes.append(entry if entry in x.dims else Count(entry.size, entry))
        elif type(entry) is int and entry > 0:
            sizes.append(Count(ONE, entry))
        elif count := _position_count(counts, x, axis, entry):
            sizes.append(count)
        else:
            raise DerivationError(f"{x.name}: axis {axis} needs a feature or position count")
    return tuple(sizes)


def block(graph, x, name, row):
    """A local normalisation read by `program.block_softmax`, over axes of the bound tensor."""
    _require_core()
    axes = _source_axes(row)
    layout = x.physical_layout
    if layout is None or len(layout) != len(row.labels):
        raise DerivationError(f"{name}: need distinct softmax axes in a verified layout")
    over = Reduction.of(graph, _sizes(x, graph.counts, axes), name, (axes, len(layout)))
    return _build(graph, x, over, name, row=row)


def _disjoint_subtrees(known, boundary):
    """In one certified tree, disjoint postorder intervals reuse the same edge-disjointness proof."""
    if len(boundary) < 2:
        return True
    owner, _, _ = known[next(iter(boundary))]
    if any(known[b][0] is not owner for b in boundary):
        return False
    intervals = sorted(known[b][1:] for b in boundary)
    return all(end < start for (_, end), (start, _) in zip(intervals, intervals[1:]))


def _check_joint_paths(x):
    """No joint law for shifts reaching a row by multiple paths. Each input occurrence
    is an edge, including two ports of the same consumer (singlePaths_sound)."""
    from ..defn import evidence
    known = table("single score paths")
    if x.producer is None or x.producer in known:
        return
    seen_params = table("score parameters")
    steps = _upstream(x, known)
    # Previously certified disjoint prefixes are opaque inputs. Expand a new frontier together
    # once; a repeated storage name also requires checking the actual edges across the frontier.
    frontiers = table("joint score prefixes")
    boundary = frozenset(t.producer for step in steps for t in step.inputs if t.producer in known)
    params = {step.param.name for step in steps if step.param is not None and step.param.trainable}
    previous = (seen_params.get(p) for p in params)
    if (boundary not in frontiers and not _disjoint_subtrees(known, boundary)
            or boundary and params and not evidence.proves("apart", *evidence.supports(params, previous))):
        steps = _upstream(x)
    ids = {x.producer: 0}

    def vertex(source):
        return ids.setdefault(source, len(ids))

    def edges():
        for step in steps:
            target = vertex(step)
            if step.param is not None and step.param.trainable:
                yield f"{vertex(step.param.name)} {target}"
            for t in step.inputs:
                if t.producer is not None:
                    yield f"{vertex(t.producer)} {target}"

    if core.ask("scalar.paths " + evidence.sequence(edges())) != "1":
        raise DerivationError(f"{x.name}: need joint broadcast incidence for score paths sharing "
                              "an intermediate or parameter")
    # In the certified DFS, every source (including an opaque prefix) occurs once. Thus two
    # nonoverlapping subtree intervals also have disjoint trainable sources.
    owner = object()
    for i, step in enumerate(steps):
        start = i
        for t in step.inputs:
            if t.producer is not None:
                proof, lo, _ = known[t.producer]
                if proof is owner:
                    start = min(start, lo)
        known[step] = owner, start, i
    seen_params.update((p, p) for p in params)
    frontiers[boundary] = True


@dependent
def _check_growth(x, over, name):
    if joint := joint_growth(x, over):
        raise DerivationError(f"feature_softmax {name}: a softmax over {over} is not validated: {joint}")


def _build(graph, x, over, name, **attrs):
    _check_growth(x, over, name)
    return graph._op(FeatureSoftmax.kind, (x,), x.dims, name, over=over, **attrs)


def joint_growth(x: Tensor, over: Dim | Reduction) -> str | None:
    """Why a softmax over ``over`` of the logits ``x`` is not validated, or None: an op computing them declares no
    forward sums, or adds one (`Primitive.forward_sums`, a bounded normaliser aside) growing on an axis ``over``'s
    size changes on, given it grows on one. A dim merely carried is not a sum."""
    from ..solve import _sum_ray_limits, check_ray_domain
    for limit, op, source in _sum_ray_limits(x, over.size, x.name, "denominator", "feature_softmax", builder=True):
        for axis, _ in over.size.powers:
            if check_ray_domain((limit,), {axis: Fraction(1)}):
                if source is None:
                    return f"{op.kind} {op.output.name} computes its logits and declares no forward sums"
                return (f"a sum of {source.length} terms computing its logits "
                        f"({op.kind} {op.output.name}'s {source.what}) grows along {axis}, on which its size changes")
    return None


UNBOUND_AXES = Stated(
    "block softmax support",
    "Each normalized axis without a fixed declared extent has at least two entries at execution. "
    "Declare singletons before derivation so the gradient cuts include them.")


COUPLED_ROWS = Stated(
    "position-coupled softmax",
    "Spread and cotangent nonconcentration refer to the full product of normalised axes. The shared denominator "
    "couples positions; per-position scales and effective gradient counts assume this coupling does not change "
    "their exponents, not independence of positions.")


LOGIT_LAW = Stated(
    "feature softmax logit law",
    "first-step feature softmax: each position's N logits i.i.d. N(0, sigma^2) at their predicted RMS, two uses' logits "
    "correlated entry by entry as their predicted correlation; the weights' gradient independent of the weights, its "
    "entries uncorrelated at one variance (claim `softmax_backward_second_moment`) and read Gaussian given the weights. "
    "Row moments by the Gamma/Laplace identity (DLMF 5.2.1) or small-variance heat expansion; "
    "E Sum sqrt(w) by polynomial brackets, pair correlations by Mehler with a Parseval tail. "
    "These classical identities are not formalised; integral enclosures are checked by the core. "
    "Readings wider than their tolerance are refused.")


@dataclass(frozen=True)
class MemberMoments:
    """Sums over the N entries of one row of weights p and backward energies w_e = p_e^2 (1 - 2 p_e + Sum p^2) (claim
    `softmax_backward_second_moment`), in expectation over the logits' law: E Sum p^2, E Sum p^4, E Sum w, E Sum
    sqrt(w), E Sum w^2."""
    sum_p2: float
    sum_p4: float
    energy: float
    root: float
    energy_sq: float


def _bernstein(intervals, degree, offsets):
    """Integer numerators and denominators of the Bernstein coefficients of ∏(x-offset).

    On [a/d,b/d], multiply each linear factor's endpoint pair as a polynomial, padding by
    (1,1) to elevate the degree. The k-th coefficient divides by binom(degree,k).
    """
    columns, scales = [], []
    for a, b, d in intervals:
        poly = np.array([1], dtype=object)
        for offset in offsets:
            poly = np.convolve(poly, [a - d * offset, b - d * offset])
        for _ in range(degree - len(offsets)):
            poly = np.convolve(poly, [d, d])
        columns.extend(poly)
        scales.extend(d ** degree * math.comb(degree, i) for i in range(degree + 1))
    return np.array(columns, dtype=object), np.array(scales, dtype=object)


def _root_basis(n, degree):
    """Bernstein columns on a partition of [0,1] × [sqrt(1+1/(n-1)), sqrt(2)] rounded out."""
    elevated = degree == ROOT_DEGREES[-1]
    count, order = (12 if elevated else 5), 4
    xs = [(count ** 2 - i ** 2, count ** 2 - (i - 1) ** 2, count ** 2) for i in range(count, 0, -1)]
    unit = 1 << 16
    left, right = math.isqrt(n * unit ** 2 // (n - 1)), math.isqrt(2 * unit ** 2) + 1
    edges = [left * (count - i) + right * i for i in range(count + 1)]
    zs = [(a, b, unit * count) for a, b in zip(edges, edges[1:])]
    x, dx = _bernstein(xs, degree, (1,))
    z, dz = _bernstein(zs, 2 * order, (0,))
    target = -np.outer(x, z).ravel()
    denominators = np.outer(dx, dz).ravel()
    basis = {}
    for j in range(order + 1):
        z, _ = _bernstein(zs, 2 * order, (-1, 1) * j)
        for i in range(degree + 1 - 2 * j):
            # At high degree use the positive Bernstein basis, not cancelling powers of p.
            k = degree - i - 2 * j if elevated else 0
            x, _ = _bernstein(xs, degree, (0,) * i + (1,) * (2 * j + k))
            basis[i, j, k] = np.outer(x * (-1) ** k, z).ravel()
    return tuple(basis), np.stack(list(basis.values()), axis=1), target, denominators


def _root_terms(n, i, j, k):
    """E Sum p^(i+1) r^j (1-p)^k. Expand the sums over other keys, grouping distinct-key powers."""
    terms = {(): n}
    for size in (2,) * j + (1,) * k:
        following = {}
        for parts, c in terms.items():
            for a, power in enumerate(parts):
                key = tuple(sorted(parts[:a] + (power + size,) + parts[a + 1:], reverse=True))
                following[key] = following.get(key, 0) + c
            if len(parts) < n - 1:
                key = tuple(sorted(parts + (size,), reverse=True))
                following[key] = following.get(key, 0) + c * (n - 1 - len(parts))
        terms = following
    return {(tuple(sorted((i + 1,) + p, reverse=True)), 0): c for p, c in terms.items()}


def _root_enclosure(n, logit_rms, degree, level):
    """Lower bounds for both signs of E Sum p (1-p) z, z = sqrt(1+r/(1-p)^2).

    Cauchy gives 1/(n-1) ≤ r/(1-p)^2 ≤ 1. Bracket (1-p)z on the resulting rectangle
    by polynomials in p,r. The LP only proposes coefficients. Substituting r=(1-p)^2(z²-1)
    gives an exact polynomial residual, bounded below by its least Bernstein coefficient
    (the basis functions are nonnegative and sum to one). Sum p = 1 pays that shift once.
    """
    from scipy.optimize import linprog
    keys, basis, target, denominators = _root_basis(n, degree)
    moments = row_moments(n, 0, logit_rms, degree + 1)
    terms = [_root_terms(n, *key) for key in keys]
    means = [moments.bounds(m, level) for m in terms]
    lower, upper = np.asarray(means, dtype=float).T
    columns = np.asarray(basis / denominators[:, None], dtype=float)
    units = 1 / np.maximum(columns.max(axis=0), 1e-12)
    matrix = np.column_stack((columns * units, -columns * units))
    rhs = np.asarray(target / denominators, dtype=float)

    scale = 1 << 40

    def bound(sign):
        solution = linprog(1e4 * np.r_[-lower * units, upper * units], A_ub=matrix, b_ub=sign * rhs,
                           options={"primal_feasibility_tolerance": 1e-9})
        if not solution.success:
            return {((), 0): -2}  # trivial lower bound for either sign
        weights = [round(scale * (x - y) * u) for x, y, u in zip(*np.split(solution.x, 2), units)]
        residual = sign * scale * target - basis @ weights
        shift = min(Fraction(a, b) for a, b in zip(residual, denominators))
        combined = {((), 0): shift / scale}
        for w, monomials in zip(weights, terms):
            for key, count in monomials.items():
                combined[key] = combined.get(key, 0) + Fraction(w * count, scale)
        return combined

    below, above = bound(1), bound(-1)
    lo, _ = moments.bounds(below, level)
    neg_hi, _ = moments.bounds(above, level)
    # Even perfect quadrature cannot remove the intrinsic polynomial gap. Cancel shared terms first.
    gap = {key: -below.get(key, 0) - above.get(key, 0) for key in below.keys() | above.keys()}
    return (lo, -neg_hi), moments.bounds(gap, level)[0]


def _root(n: int, logit_rms: float) -> float:
    """Refine the polynomial degree, then its moments if those still limit the read."""
    from ..certified import Arithmetic, START
    from ..constants import MOMENT_TOLERANCE
    from ..gauss_quad import refined
    what = f"E Sum sqrt(w) of {n} softmax weights over logits at RMS {logit_rms:g}"
    if n == 1:
        return 0.0
    if not logit_rms or n == 2:
        arith = Arithmetic(START)
        square = Fraction(n - 1, n) if not logit_rms else Fraction(8)
        a, b = map(Fraction, arith.sqrt(arith.value(square)))
        if not logit_rms:
            return midpoint(checked(what, a, b, 0))
        # Two keys: Sum sqrt(w) = 2 sqrt(2) p_1 p_2.
        moments = row_moments(n, 0, logit_rms, 2)

        def pair(level):
            lo, hi = moments.bounds({((1, 1), 0): 1}, level)
            return a * lo, b * hi

        return refined(what, pair)
    for degree in ROOT_DEGREES:
        bounds, gap = _root_enclosure(n, logit_rms, degree, 1)
        try:
            return midpoint(checked(what, *bounds, 0))
        except DerivationError as error:
            refused = error
    # Even perfect moments cannot close an intrinsic gap between these polynomials.
    if gap <= MOMENT_TOLERANCE * max(map(abs, bounds)):
        bounds, _ = _root_enclosure(n, logit_rms, degree, 2)
        try:
            return midpoint(checked(what, *bounds, 0))
        except DerivationError as error:
            refused = error
    raise FirstStepRefused(str(refused)) from refused


@lru_cache(maxsize=None)
def member_moments(n: int, logit_rms: float) -> MemberMoments:
    """`MemberMoments` of n i.i.d. N(0, logit_rms^2) logits: midpoint reads of row moments and the polynomial
    enclosure of E Sum sqrt(w) (`_root`)."""
    from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    from ..claims.step_constants import softmax_backward_energies

    def average(poly):
        return expect(poly, n, 0, logit_rms)
    p = KEY
    w = softmax_backward_energies(p)
    return MemberMoments(average((p ** 2).sum()), average((p ** 4).sum()), average(SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p)),
                         _root(n, logit_rms), average((w ** 2).sum()))


SHARP_FORWARD = ("the engine's predicted weights' RMS (`GraphModel.predicted_rms`: `SPREAD_MEMBERS`' factor over "
                 "Gaussian logits at their predicted RMS) against the exponent's 1 / N, slope over the measured sizes")


def sharpness_deviation(graph, optimizer, softmax: str, axis: str, *, base: dict, ratios, batch: int, seq: int,
                        base_depth=None, init_independent_of=("depth",)) -> tuple:
    """Feature softmax ``softmax``'s forward row's derived offset along ``axis`` for a `validate.measure` run with these
    settings and its defaults otherwise (gauge, init law, fixed positions, rules unedited; any other setting is no
    argument): the least-squares slope over ``ratios`` of its predicted RMS over its exponent's value, the RMS pooled
    over its layers as the measurement pools them. Empty where that correction does not move (beyond roundoff); refused
    where a ratio rounds a count, whose rounding the correction would read as sharpness."""
    from ..parameterization import parameterize
    from ..solve import derive_for
    from ..torch_model import GraphModel, Shape
    from ..validate import LOWER, UPPER, Deviation, _ratios, _unrefused, at_measurement
    base_depth = base_depth or {}
    d = derive_for(at_measurement(graph, base, base_depth, batch=batch, seq=seq), optimizer,
                   init_independent_of=init_independent_of)
    rules, exponent = _unrefused(parameterize(d, optimizer)), d.forward[softmax]
    correction = []
    for r in ratios:
        model = GraphModel(d.graph, d, rules, Shape(base, _ratios(axis, r), base_depth))
        rounded = [dim.name for dim in d.graph.dims.values()
                   if model.ctx.size(dim) != base[dim.name] * dim.size.value(_ratios(axis, r))]
        if rounded:
            raise DerivationError(f"sharpness_deviation: ratio {r} along {axis} rounds the counts of {rounded}: only "
                                  "an exact-count sweep separates the weights' sharpness from count rounding")
        pooled = math.sqrt(np.mean(np.square(model.predicted_rms(seq, batch=batch, through=[softmax])[softmax])))
        correction.append(pooled / exponent.value(_ratios(axis, r)))
    if math.isclose(max(correction), min(correction), rel_tol=1e-12):     # roundoff: uniform or fixed weights
        return ()
    offset = float(np.polyfit(np.log(ratios), np.log(correction), 1)[0])
    return (Deviation("forward", softmax, UPPER if offset < 0 else LOWER, SHARP_FORWARD, axis=axis, offset=offset,
                      derived=True, rests_on=SPREAD_MEMBERS),)


@cache
def _series(n: int, logit_rms: float, backward: bool, level: int) -> MehlerSeries:
    return MehlerSeries(n, logit_rms, BACKWARD if backward else FORWARD, level)


@lru_cache(maxsize=None)
def pair_correlation(n: int, logit_rms: float, rho: float, backward: bool = False) -> float:
    """E <F(s), F(t)> / E |F(s)|^2 for the weights p, q of two rows of n i.i.d. N(0, logit_rms^2) logits correlated
    ``rho`` entry by entry, F = p (the forward overlap) or ``backward`` diag(p) - p p^T (E tr(J(s) J(t)) =
    E Sum p_e q_e (1 - p_e - q_e + <p, q>): the cross moment of the backward maps for weight gradients correlated alike at
    every entry, dx = p (g - <p, g>)). The midpoint of a Mehler enclosure over row moment intervals (`MehlerSeries`), its
    degree raised through `PAIR_DEGREES` until `correlation_midpoint` accepts it, else refused."""
    what = f"softmax {'backward ' if backward else ''}correlation of {n} logits at RMS {logit_rms:g}, rho {rho:g}"
    from ..gauss_quad import refined
    if not backward and rho == 0:
        # Independent rows overlap by n(E p_1)^2 = 1/n. No series coefficients needed.
        m = row_moments(n, 0, logit_rms, 2)

        def independent(level):
            low, high = m.bounds({((2,), 0): n ** 2}, level)
            # Sum p² ≥ 1/n pointwise.
            return 1 / max(1, high), 1 / max(1, low)

        return refined(what, independent, read=lambda label, bounds: correlation_midpoint(label, *bounds))

    def read(label, series):
        if rho == 1:
            return 1.0
        if 0.9 < rho < 1:
            try:
                return correlation_midpoint(label, *series.at_one(Fraction(rho)))
            except DerivationError:
                pass
        for degree in PAIR_DEGREES[:-1]:
            try:
                return correlation_midpoint(label, *series.correlation(Fraction(rho), degree))
            except DerivationError:
                pass
        return correlation_midpoint(label, *series.correlation(Fraction(rho), PAIR_DEGREES[-1]))

    return refined(what, lambda level: _series(n, logit_rms, backward, level), levels=(1, 2), read=read)


def _weights_rho(n: int, logit_rms: float, rho: float) -> float:
    return float(correlation_map(n, logit_rms)(rho))


def correlation_map(n: int, logit_rms: float, backward: bool = False):
    """The vectorised map rho -> the correlation of two uses' weights (``backward``: of their backward maps' factors)
    from their logits' correlation rho (`pair_correlation`)."""
    return np.vectorize(lambda rho: pair_correlation(n, logit_rms, float(rho), backward), otypes=[float])
