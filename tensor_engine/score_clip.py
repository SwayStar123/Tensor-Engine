"""Engine generalization of Kimi K2's signed-maximum QK-Clip to maximum-absolute bilinear scores.


After an optimizer step, for every bilinear score (`Primitive.bilinear_score`: attention's q . k, a cosine-similarity
head, an indexer) and every coordinate of its feature dims (a head), with S_max its largest |score| in the step's
training forward: if S_max > tau, the parameters that scale the score's two operands are rescaled so the score shrinks
by eta = tau / S_max (claims.QK_CLIP): eta^alpha on one operand's, eta^(1 - alpha) on the other's (Kimi K2:
alpha = 1/2). Which parameters: walking back from each operand through the ops it is positively homogeneous of degree
one in (`Rescaling.homogeneous`: a linear map, a rotation, a reshape, a norm's gain, ...) to the first parameter that
scales it (`scaling_param`), never by name. Per coordinate where that parameter carries the score's feature dims
(per head); a parameter without them (e.g. a key shared by all heads, or a gain shared by the heads), or with a score
dim repeated in the score, the operand or the parameter (no one axis to map it to), cannot be scaled per head: the
other operand then takes all of eta (Kimi K2's rule for MLA's shared rope key), and if neither can, both take the
smallest eta over the heads. An operand no parameter scales (behind a norm without gain) leaves all of
eta to the other; a score neither of whose operands can be scaled is not clipped (`ScoreClip.unclippable`).

Engine view (`update_norms.clip_factor`): the clip enforces the bounded scores the derivation already requires, so
under engine-derived rules it binds by at most a constant and changes no exponent; under a parameterisation whose
scores grow as N^s it acts as the score multiplier N^-s (stated: `update_norms.CLIP_AS_MULTIPLIER`).

`GraphModel` records each tracked score's per-coordinate max |score| in training forwards (``output_max``);
`torch_optim.EngineOptimizer(score_clip=...)` applies the clip after every step. A model's scores over all (query,
key) pairs are recorded, causally masked pairs included (a stronger bound than over the attended pairs only).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .assumptions import CLIP_AS_MULTIPLIER
from .errors import DerivationError
from .graph import Graph, Op, Tensor


@dataclass(frozen=True)
class Plan:
    """How one score is clipped: (parameter name, the op using it, share of eta, per coordinate?) per scaled
    parameter; a parameter scaled per coordinate carries every feature dim of the score."""
    score: str
    entries: tuple[tuple[str, Op, float, bool], ...]
    operands: tuple[Tensor, ...]


def _uses(graph: Graph) -> dict[str, int]:
    uses: dict[str, int] = {}
    for op in graph.ops:
        if op.param is not None:
            uses[op.param.name] = uses.get(op.param.name, 0) + 1
    return uses


def scaling_param(graph: Graph, t: Tensor, uses: dict[str, int] | None = None) -> Op | None:
    """The op whose parameter scales tensor ``t`` linearly (``t`` is positively homogeneous of degree one in it, through
    a chain of such ops), the first one walking back from ``t``; None if there is none (a graph input, a nonlinearity,
    a norm without gain, a residual stream). A parameter used by several ops (tied, shared) is passed over: scaling it
    would change its other uses."""
    from .primitives import of
    from .primitives.base import PARAM
    uses = _uses(graph) if uses is None else uses
    op = t.producer
    if op is None or of(op).stream_role == "start":       # past the first block, a stream is not its start's input
        return None
    homogeneous = of(op).rescaling(op).homogeneous
    if PARAM in homogeneous and op.param is not None and uses[op.param.name] == 1:
        return op
    for i in homogeneous:
        if isinstance(i, int):
            found = scaling_param(graph, op.inputs[i], uses)
            if found is not None:
                return found
    return None


def clip_plan(graph: Graph, score: Op, alpha: float = 0.5) -> Plan:
    """The `Plan` of a bilinear score op (see module docstring)."""
    uses = _uses(graph)
    dims = score.output.dims
    entries = []
    operands = []
    components = _score_components(score)
    for pair in components:
        component_entries, component_operands = _component_plan(graph, pair, dims, uses, alpha)
        if len(components) > 1 and not component_entries:
            raise DerivationError(f"{score.output.name}: no parameter scales score component {pair[0].name} x {pair[1].name}")
        entries.extend(component_entries)
        operands.extend(component_operands)
    unique = {}
    for entry, operand in zip(entries, operands):
        name, use, share, per = entry
        action = (use, share, per, tuple(operand.dims))
        if name in unique and unique[name][0] != action:
            raise DerivationError(f"{score.output.name}: score components overlap at parameter {name}")
        unique[name] = (action, entry, operand)
    entries = [item[1] for item in unique.values()]
    operands = [item[2] for item in unique.values()]
    return Plan(score.output.name, tuple(entries), tuple(operands))


def _score_components(score: Op) -> tuple[tuple[Tensor, Tensor], ...]:
    """Corresponding additive terms of a contraction whose feature operands were concatenated."""
    left, right = score.inputs
    cats = [t.producer if t.producer is not None and t.producer.kind == "concat" else None for t in (left, right)]
    split = [cat is not None and cat.attrs.get("along") == "features"
             and cat.attrs["axis"] in score.attrs["over"] for cat in cats]
    if not any(split):
        return ((left, right),)
    if not all(split):
        raise DerivationError(f"{score.output.name}: contracted feature concatenations must occur on both score operands")
    left_cat, right_cat = cats
    if left_cat.attrs["axis"] != right_cat.attrs["axis"]:
        raise DerivationError(f"{score.output.name}: concatenated score operands use different contracted axes")
    if len(left_cat.inputs) != len(right_cat.inputs):
        raise DerivationError(f"{score.output.name}: cannot pair concatenated score operands")
    pairs = tuple(zip(left_cat.inputs, right_cat.inputs))
    count = len(score.attrs["over"])
    if any(a.dims[-count:] != b.dims[-count:] for a, b in pairs):
        raise DerivationError(f"{score.output.name}: concatenated score component contracted shapes do not match")
    return pairs


def _component_plan(graph: Graph, operands: tuple[Tensor, Tensor], dims: tuple, uses: dict[str, int],
                    alpha: float) -> tuple[list[tuple[str, Op, float, bool]], list[Tensor]]:
    sides = [scaling_param(graph, t, uses) for t in operands]
    per = [s is not None and _carries_score_dims(s, operand, dims) for s, operand in zip(sides, operands)]
    if sides[0] is not None and sides[1] is not None and sides[0].param.name == sides[1].param.name:
        # both operands from one parameter (e.g. a shared query / key projection): the score is quadratic in it
        coordinatewise = per[0] and per[1] and operands[0].dims == operands[1].dims
        return [(sides[0].param.name, sides[0], 0.5, coordinatewise)], [operands[0]]
    shares = [alpha, 1 - alpha]
    if per[0] != per[1] and all(s is not None for s in sides):
        shares = [1.0 if p else 0.0 for p in per]       # only one side can be scaled per coordinate: it takes all
    elif sides[0] is None or sides[1] is None:
        shares = [0.0 if s is None else 1.0 for s in sides]
    kept = [(s, operand, share, p) for s, operand, share, p in zip(sides, operands, shares, per)
            if s is not None and share > 0]
    return ([(s.param.name, s, share, p) for s, _, share, p in kept],
            [operand for _, operand, _, _ in kept])


def _carries_score_dims(use: Op, operand: Tensor, dims: tuple) -> bool:
    """Whether independent slices of ``use``'s parameter carry the score coordinates (over ``dims``) through to
    ``operand``.

    Besides dimensions represented explicitly in the stored parameter, a matrix's output rows retain coordinates
    through plain regrouping reshapes (and rotations, which commute with a scalar on each retained coordinate).
    Anything else is not treated as a coordinate map: equal total size alone is insufficient. A score dim repeated in
    the score, the operand or the parameter has no one axis there (`_broadcast` maps dims by name): refused.
    """
    score_dims = set(dims)
    if any(tuple(axes).count(d) > 1 for d in score_dims for axes in (dims, operand.dims, use.param.shape)):
        return False
    if not _retains_rows(operand, use, score_dims):
        return False
    if score_dims <= set(use.param.shape):
        return True
    return (use.param.is_matrix and score_dims <= set(operand.dims) and use.output.size == operand.size)


def _retains_rows(tensor: Tensor, use: Op, score_dims: set) -> bool:
    """Whether primitive rules retain independent row scales from ``use`` to ``tensor``."""
    from .primitives import of
    op = tensor.producer
    if op is use:
        return True
    if op is None:
        return False
    input_index = of(op).coordinate_scale_input(op, score_dims)
    if input_index is None:
        return False
    return _retains_rows(op.inputs[input_index], use, score_dims)


class ScoreClip:
    """QK-Clip on a `GraphModel` (see module docstring): ``tau``, the bound on every head's largest |score|; ``alpha``,
    the share of eta on the first operand's parameter; ``scores``: the names of the scores to clip (default: every
    bilinear score of the graph). Call `apply` after each optimizer step (`EngineOptimizer(score_clip=...)` does);
    ``history`` holds, per call, {score name: number of (layer, head) slices clipped}."""
    assumes = (CLIP_AS_MULTIPLIER,)

    def __init__(self, model, tau: float = 100.0, alpha: float = 0.5, scores=None):
        from .primitives import of
        if not 0 < tau < math.inf:
            raise ValueError(f"QK-Clip threshold tau = {tau} must be positive and finite (claims.QK_CLIP's tau > 0)")
        self.model, self.tau, self.alpha = model, tau, alpha
        graph = model.graph
        ops = [op for op in graph.ops if of(op).bilinear_score and (scores is None or op.output.name in scores)]
        plans = {op: clip_plan(graph, op, alpha) for op in ops}
        self.unclippable = sorted(op.output.name for op, plan in plans.items() if not plan.entries)
        self.plans = {op: plan for op, plan in plans.items() if plan.entries}
        model.track |= set(self.plans)
        self.history: list[dict[str, int]] = []

    def _key(self, use: Op, layer: int) -> str:
        """The stored parameter of ``use`` at the score's layer (a parameter outside the repeated block: its one copy)."""
        return self.model._key(use, layer if use in self.model.in_block else 0)

    @staticmethod
    def _broadcast(factor, score_dims, param_dims):
        """``factor`` (over the score's feature dims) as a tensor broadcasting over the parameter's dims."""
        order = sorted(range(len(score_dims)), key=lambda i: param_dims.index(score_dims[i]))
        factor = factor.permute(*order) if order else factor
        position = {d: k for k, d in enumerate(param_dims)}
        shape = [1] * len(param_dims)
        for i in order:
            shape[position[score_dims[i]]] = factor.shape[order.index(i)]
        return factor.reshape(shape)

    def apply(self, optimizer=None) -> dict[str, int]:
        """Clip after a step from the maxima the last training forward recorded, then forget them. With the optimizer
        (an `EngineOptimizer`), a clipped parameter kept on a sphere gets its new norm as its radius."""
        import torch
        model, clipped = self.model, {}
        with torch.no_grad():
            for (op, layer), smax in model.output_max.items():
                plan = self.plans.get(op)
                if plan is None:
                    continue
                eta = (self.tau / smax.clamp_min(1e-30)).clamp(max=1.0)
                hit = int((eta < 1).sum())
                if hit == 0:
                    continue
                clipped[plan.score] = clipped.get(plan.score, 0) + hit
                for (name, use, share, per_coordinate), operand in zip(plan.entries, plan.operands):
                    p = model.params[self._key(use, layer)]
                    if per_coordinate:
                        factor = self._broadcast_operand(eta ** share, op.output.dims, operand, use)
                    else:
                        factor = eta.min() ** share
                    p.mul_(factor.to(p.dtype))
                    if optimizer is not None:
                        _new_radius(optimizer, p)
        model.output_max.clear()
        self.history.append(clipped)
        return clipped

    def _broadcast_operand(self, factor, score_dims, operand: Tensor, use: Op):
        """Broadcast a per-score-coordinate factor through a flattened matrix output when necessary."""
        if set(score_dims) <= set(use.param.shape):
            return self._broadcast(factor, score_dims, use.param.shape)
        order = sorted(range(len(score_dims)), key=lambda i: operand.dims.index(score_dims[i]))
        factor = factor.permute(*order) if order else factor
        shape = [1] * len(operand.dims)
        for axis, i in enumerate(order):
            shape[operand.dims.index(score_dims[i])] = factor.shape[axis]
        full = factor.reshape(shape).expand(*(self.model._dim_size(d) for d in operand.dims))
        out_dims = use.param.group_dims + use.param.out_dims
        rows = full.reshape(*(self.model._dim_size(d) for d in out_dims))
        return rows.reshape(rows.shape + (1,) * len(use.param.in_dims))


def _new_radius(optimizer, p) -> None:
    """A clipped parameter on a sphere: its radius is its new norm (the clip rescales the sphere)."""
    state = optimizer.state.get(p)
    if not state or "radius" not in state:
        return
    group = next(g for g in optimizer.param_groups if any(q is p for q in g["params"]))
    rows = p.shape[:group["out_ndim"]].numel() if p.dim() > 1 else 1
    state["radius"] = optimizer._norms(p.view(rows, -1), group["per"], group["side"]).clone()
