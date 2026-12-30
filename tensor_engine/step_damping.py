"""Per-step damping estimates."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import reduce

from . import fixpoint
from .assumptions import (BUILT_DERIVATIVE_ORDER, MOMENTUM_NONCANCELLATION, NESTED_BUILT_SHARE, PROPAGATION_START,
                          Checked, GradientScale)
from .errors import DerivationError
from .onset import orders
from .exponents import ONE, Mono, mono_max
from .graph import Graph
from .param_geometry import param_geometry
from .parameterization import optimizer_refusal
from .provenance import backward_regimes_at, scoped, zero_set
from .solve import UNSETTLED_SHARES, Derivation, eps_sized_for, evaluate_resolved, evaluate_with_shares

# statuses from the most to the least exact
_STATUSES = ("exact", "upper_bound")


def _worse(*statuses: str) -> str:
    return max(statuses, key=_STATUSES.index)


def _gradient(retained: Mono | None, built: Estimate | None) -> tuple[Estimate, bool]:
    """A step's gradient, the larger of its retained and built terms, and whether the built term leads on some ray (the
    larger is not the retained term alone, e.g. an envelope of the two): then it carries the built term's status. A
    bound below the retained term cannot raise it."""
    g = mono_max([t for t in (retained, None if built is None else built.value) if t is not None])
    leads = built is not None and (retained is None or g != retained)
    return Estimate(g, built.status if leads else "exact"), leads


def _peak(before: Estimate | None, g: Estimate) -> Estimate:
    """The running peak gradient after ``g``, with the status of what sets it (the worse of both where both do)."""
    if before is None:
        return g
    top = before.value.max(g.value)
    if top == g.value:
        return Estimate(top, g.status)
    return Estimate(top, before.status if top == before.value else _worse(g.status, before.status))


@dataclass(frozen=True)
class Step:
    """``status`` "upper_bound": the update is an upper bound, its deficit a lower bound (its gradient or peak one); with
    no deficit, "structural_zero" or "undetermined: <order> derivative order" (an order the damping does not support)."""
    grad: Mono | None
    built: bool
    deficit: Mono | None
    status: str = "exact"


@dataclass(frozen=True)
class Estimate:
    value: Mono
    status: str = "exact"


@dataclass
class Damping:
    derivation: Derivation
    retained: dict[str, Mono]
    training: dict[str, Mono]
    steps: dict[str, list[Step]]
    change: list[dict[str, Estimate | None]]
    def update(self, param: str, k: int) -> Estimate | None:
        step = self.steps[param][k - 1]
        return None if step.deficit is None else Estimate(self.derivation.scales[param].mu - step.deficit, step.status)

    @property
    def damped(self) -> dict[str, list[int]]:
        """The steps damped by their deficit; one with an upper-bound update may be damped where its
        deficit does not show it."""
        out = {p: [k for k, s in enumerate(steps, 1) if s.deficit is not None and s.deficit != ONE]
               for p, steps in self.steps.items()}
        return {p: ks for p, ks in out.items() if ks}

    def __str__(self) -> str:
        lines = [f"{'param':14s} {'retained':12s} {'training':12s} steps: update deficit (gradient, * = built term)"]
        for p, steps in self.steps.items():
            cells = [(s.status if s.deficit is None and s.status != "structural_zero" else "-")
                     if s.deficit is None else f"{s.deficit} ({s.grad}{'*' if s.built else ''}; {s.status})"
                     for s in steps]
            lines.append(f"{p:14s} {str(self.retained[p]):12s} {str(self.training[p]):12s} " + " | ".join(cells))
        return "\n".join(lines)


def _built_deficit(terms: list[Estimate]) -> Estimate:
    return Estimate(reduce(Mono.min, (term.value for term in terms)), _worse(*(term.status for term in terms)))


def _gradient_reads(graph: Graph) -> tuple[dict[str, dict[str, int]], dict[str, str | None]]:
    """Conservative derivative dependencies and their leading orders."""
    live = {t.name for t in graph.loss_inputs}
    todo = list(graph.loss_inputs)
    while todo:
        producer = todo.pop().producer
        if producer is None:
            continue
        for operand in producer.inputs:
            if operand.name not in live:
                live.add(operand.name)
                todo.append(operand)
    consumers: dict[str, list] = {t: [] for t in graph.tensors}
    for op in graph.ops:
        for t in op.inputs:
            if op.output.name in live:
                consumers[t.name].append(op)
    ancestors = {t.name: frozenset({t.name}) for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        ancestors[op.output.name] = frozenset({op.output.name}).union(*(ancestors[t.name] for t in op.inputs))
    from .primitives import of
    out: dict[str, dict[str, int]] = {}
    unsupported: dict[str, str | None] = {}
    for op in graph.ops:
        if op.param is None or op.output.name not in live:
            continue
        read: dict[str, int] = {}
        bad = None
        local = of(op).gradient_order(op, None)
        if local is None:
            bad = op
        elif local < math.inf:
            for t in set().union(*(ancestors[t.name] for t in op.inputs)):
                read[t] = local
        orders, todo = {op.output.name: 1}, [op.output.name]
        while todo:
            t = todo.pop()
            order = orders[t]
            for candidate in consumers[t]:
                edges = [of(candidate).gradient_order(candidate, i) for i, x in enumerate(candidate.inputs)
                         if x.name == t]
                local = None if None in edges else min(edges)
                if local is None:
                    bad = bad or candidate
                    composed = order
                elif math.isinf(local):     # its value does not read t
                    continue
                else:
                    composed = order * local
                read[candidate.output.name] = min(read.get(candidate.output.name, composed), composed)
                for operand in candidate.inputs:
                    for ancestor in ancestors[operand.name]:
                        read[ancestor] = min(read.get(ancestor, composed), composed)
                name = candidate.output.name
                if name not in orders or composed < orders[name]:
                    orders[name] = composed
                    todo.append(name)
        previous = out.setdefault(op.param.name, {})
        for t, order in read.items():
            previous[t] = min(previous.get(t, order), order)
        if bad is not None:
            unsupported[op.param.name] = bad.kind
        else:
            unsupported.setdefault(op.param.name, None)
    return out, unsupported


def _update_dependencies(graph: Graph) -> dict[str, frozenset[str]]:
    dependencies = {t.name: frozenset() for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        upstream = frozenset().union(*(dependencies[t.name] for t in op.inputs))
        own = frozenset((op.param.name,)) if op.param is not None and op.param.trainable else frozenset()
        dependencies[op.output.name] = upstream | own
    return dependencies


def _response_degree(optimizer, param, geometry) -> int:
    """Gradient degree of the executed update above its damping."""
    transform = optimizer.transform_for(param, geometry)
    if not transform.executable:
        raise RuntimeError(f"damping: {param.name} uses unexecuted transform {transform}")
    manifold = optimizer.manifold_for(param, geometry)
    if manifold is not None and manifold.step in ("normalized", "tangent"):
        return 0
    return transform.entry(Mono.of(gradient=1), ONE, ONE).get("gradient")


def damping(derivation: Derivation, optimizer, steps: int = 3) -> Damping:
    """Each trained parameter's gradient and update deficit (below its trained update) over the first ``steps``. Its eps
    are sized for ``optimizer`` (`solve.eps_sized_for`); a derivation of other steps or eps is refused, as
    `parameterize` refuses it."""
    with scoped(zero_set(derivation)), fixpoint.memoized():
        if (error := optimizer_refusal(derivation, optimizer)) is not None:
            raise error
        return _damping(eps_sized_for(derivation, optimizer), optimizer, steps)


def _damping(derivation: Derivation, optimizer, steps: int) -> Damping:
    d = replace(derivation, stated=tuple(dict.fromkeys(
        derivation.stated + (MOMENTUM_NONCANCELLATION,))))
    graph = d.graph
    geometry = param_geometry(graph)
    training = evaluate_resolved(graph, d.scales, d.assumptions, d.evaluated_factors)
    run = orders(derivation, optimizer, damping=False)
    first, on = run.grad[0], run.onset
    d = replace(d, stated=tuple(dict.fromkeys(d.stated + on.stated)))
    reads, unsupported = _gradient_reads(graph)
    update_dependencies = _update_dependencies(graph)
    trained = [p for p, r in training.params.items() if r.mu is not None]      # not frozen or untrained
    regimes = backward_regimes_at(graph, d.assumptions, d.scales, GradientScale.INIT, trained, solve_axes=d.solve_axes)
    d = replace(d, stated=regimes.added_to(d.stated), param_stated=regimes.merged(d.param_stated))
    E = {p: training.params[p].grad for p in trained}
    G0 = {p: first[p] for p in trained}
    # the gradient each lr is sized by (`Optimizer.step_gradient`): the run's peak only for a step growing with it
    ref = {p: optimizer.step_gradient(derivation.params[p]) for p in trained}
    degree = {p: _response_degree(optimizer, graph.params[p], geometry[p]) for p in trained}
    damped = {p: optimizer.below_damping_degree(graph.params[p], geometry[p]) for p in trained}
    # the gradient each damped step's eps damps below: its size (`ParamResult.eps_gradient`), else the sizing one
    eps_at = {p: d.params[p].eps_gradient or ref[p] for p in trained}
    full = {t: v for t, v in training.delta.items() if v is not None}
    history: dict[str, list[Step]] = {p: [] for p in trained}
    peak: dict[str, Estimate] = {}           # the largest gradient so far, with the status of the step that set it
    least: dict[str, Mono] = {}               # smallest deficit so far per parameter (its accumulated updates')
    accumulated: dict[str, Estimate] = {}     # accumulated change deficit per tensor
    uncertain_updates: dict[str, str] = {}   # parameter -> the status of an update read off a not-exact step
    bounded_reasons: list[str] = []           # why a step's shares are not exact (its changes are then not exact)
    nested: list = []           # the steps' nested-share premises (`assumptions.nested_share`)
    changes = []
    for k in range(1, steps + 1):
        for p in trained:
            start = on.update[p]
            if start is None or k < start:
                # orders has refused any earlier motion without a full-step law.
                if on.moved[p] is not None and on.moved[p] <= k:
                    history[p].append(Step(None, False, ONE))
                    least[p] = ONE
                else:
                    history[p].append(Step(None, False, None, "structural_zero"))
                continue
            built = [Estimate(accumulated[t].value * order, accumulated[t].status)
                     for t, order in reads[p].items() if t in accumulated]
            if built and unsupported[p] is not None:
                history[p].append(Step(None, False, None, f"undetermined: {unsupported[p]} derivative order"))
                continue
            if start != 1 and not built:
                raise RuntimeError(f"damping: {p} updates from step {start} but nothing it reads has changed")
            deficit_built = _built_deficit(built) if built else None
            g, leads = _gradient(G0[p] if start == 1 else None,
                                 None if deficit_built is None else Estimate(E[p] - deficit_built.value,
                                                                             deficit_built.status))
            peak[p] = _peak(peak.get(p), g)
            deficit = (ref[p] - peak[p].value).max(ONE) * degree[p]
            if damped[p] is not None:
                deficit = deficit.max((eps_at[p] - peak[p].value).max(ONE) * damped[p])
            history[p].append(Step(g.value, leads, deficit, peak[p].status))
            least[p] = least[p].min(deficit) if p in least else deficit
        scales = dict(d.scales)
        for p in trained:
            s, deficit = d.scales[p], history[p][-1].deficit
            scales[p] = replace(s, mu=None if deficit is None else s.mu - deficit,
                                grown=s.grown - least[p] if p in least else s.grown)
        reading = d.assumptions.gradient_scale if accumulated else GradientScale.INIT
        evaluated = evaluate_with_shares(
            graph, scales, replace(d.assumptions, gradient_scale=reading, propagation=None), d.evaluated_factors)
        failed = [v.issue for (q, _), vs in evaluated.unsound.items() if q == "delta" for v in vs]
        if not evaluated.settled or failed:
            why = ("the damped evaluation did not settle: " + "; ".join(evaluated.unsettled)
                   if not evaluated.settled else "; ".join(dict.fromkeys(failed)))
            raise DerivationError(f"step damping at step {k}: {why}")
        uncertain_updates.update({p: _worse(uncertain_updates.get(p, "exact"), history_p[-1].status)
                                  for p, history_p in history.items()
                                  if history_p[-1].deficit is not None and history_p[-1].status != "exact"})
        # shares left unsettled or read at an upper bound (`solve._derived_propagation`, `Checked.BOUNDED`) make every
        # change of the step a bound, those of tensors the shares do not reach too (conservative); each is reported
        bounded = [f"step damping at step {k}: {reason}" for reason in (
            *(issue for issue in evaluated.issues if issue.startswith(UNSETTLED_SHARES)),
            *(note.reason for note in evaluated.joint_optimality_unchecked if note.kind is Checked.BOUNDED))]
        bounded_reasons += bounded
        nested += [s for s in evaluated.stated if s.name in (NESTED_BUILT_SHARE, PROPAGATION_START)]
        read = "upper_bound" if bounded else "exact"
        step = {t: Estimate(v, _worse(read, *(uncertain_updates[p] for p in update_dependencies[t]
                                               if p in uncertain_updates)))
                if v is not None and (c := on.change.get(t)) is not None and c <= k else None
                for t, v in evaluated.delta.items()}
        changes.append(step)
        for t, v in step.items():
            if v is not None and t in full:
                gap = Estimate((full[t] - v.value).max(ONE), v.status)
                if t in accumulated:
                    gap = Estimate(accumulated[t].value.min(gap.value), _worse(accumulated[t].status, gap.status))
                accumulated[t] = gap
    if any(step.built for steps_for_param in history.values() for step in steps_for_param):
        d = replace(d, stated=tuple(dict.fromkeys(d.stated + (BUILT_DERIVATIVE_ORDER,))))
    d = replace(d, stated=tuple(dict.fromkeys(d.stated + tuple(nested))))     # the damped steps' shares below 1
    if bounded_reasons:
        d = replace(d, issues=d.issues + list(dict.fromkeys(bounded_reasons)))
    return Damping(d, G0, E, history, changes)
