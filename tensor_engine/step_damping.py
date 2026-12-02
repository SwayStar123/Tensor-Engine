"""Per-step damping estimates."""
from __future__ import annotations

from dataclasses import dataclass, replace
from . import fixpoint
from .assumptions import (BUILT_DERIVATIVE_ORDER, MOMENTUM_NONCANCELLATION,
                          NESTED_BUILT_SHARE, Checked, GradientScale)
from .errors import DerivationError
from .onset import orders
from .exponents import ONE, Mono
from .graph import Graph
from .nondegeneracy import onset_of
from .param_geometry import param_geometry
from .provenance import backward_regimes_at, scoped, zero_set
from .solve import UNSETTLED_SHARES, Derivation, Estimate, evaluate_resolved, evaluate_with_shares


def _combine(*statuses: str) -> str:
    directions = set(statuses) - {"exact"}
    return "undetermined" if len(directions) > 1 else next(iter(directions), "exact")


def _reverse(status: str) -> str:
    return {"upper_bound": "lower_bound", "lower_bound": "upper_bound"}.get(status, status)


def _difference(a: Estimate, b: Estimate) -> Estimate:
    return Estimate(a.value - b.value, _combine(a.status, _reverse(b.status)),
                    tuple(dict.fromkeys((*a.stated, *b.stated))))


def _gradient(retained: Estimate | None, built: Estimate | None) -> tuple[Estimate, bool]:
    """A step's gradient, the larger of its retained and built terms, and whether the built term leads on some ray (the
    larger is not the retained term alone, e.g. an envelope of the two)."""
    g = Estimate.extreme((retained, built))
    return g, built is not None and (retained is None or g.value != retained.value)


def _peak(before: Estimate | None, g: Estimate) -> Estimate:
    """The running peak gradient and its bound direction."""
    return Estimate.extreme((before, g))


@dataclass(frozen=True)
class Step:
    """``status`` describes the update; the deficit has the opposite direction."""
    grad: Estimate | None
    built: bool
    deficit: Mono | None
    status: str = "exact"
    stated: tuple = ()

    def update(self, full: Estimate) -> Estimate | None:
        if self.deficit is None:
            return None
        return Estimate(full.value - self.deficit, _combine(full.status, self.status), full.stated).under(*self.stated)


@dataclass
class Damping:
    derivation: Derivation
    retained: dict[str, Estimate | None]
    training: dict[str, Estimate]
    steps: dict[str, list[Step]]
    change: list[dict[str, Estimate | None]]
    def update(self, param: str, k: int) -> Estimate | None:
        scale = self.derivation.scales[param]
        return self.steps[param][k - 1].update(scale.mu_read or Estimate(scale.mu))

    @property
    def damped(self) -> dict[str, list[int]]:
        """Steps with a deficit witnessed on some ray."""
        out = {p: [k for k, s in enumerate(steps, 1) if s.deficit is not None and not s.deficit.le(ONE)
                   and s.status in ("exact", "upper_bound")]
               for p, steps in self.steps.items()}
        return {p: ks for p, ks in out.items() if ks}

    def __str__(self) -> str:
        lines = [f"{'param':14s} {'retained':12s} {'training':12s} steps: update deficit (gradient, * = built term)"]
        for p, steps in self.steps.items():
            cells = [(s.status if s.deficit is None and s.status != "structural_zero" else "-")
                     if s.deficit is None else f"{s.deficit} ({s.grad.value}{'*' if s.built else ''}; {s.status})"
                     for s in steps]
            retained = None if self.retained[p] is None else self.retained[p].value
            lines.append(f"{p:14s} {str(retained):12s} {str(self.training[p].value):12s} " + " | ".join(cells))
        return "\n".join(lines)


def _built_deficit(terms: list[Estimate]) -> Estimate:
    return Estimate.extreme(terms, maximum=False)


def _deficit(reference: Estimate, order: Estimate, degree: int) -> Estimate:
    gap = Estimate.extreme((Estimate(ONE), _difference(reference, order)))
    status = _reverse(gap.status) if degree < 0 else gap.status if degree else "exact"
    return Estimate(gap.value * degree, status, gap.stated)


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
        else:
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
    """Each trained parameter's gradient and update deficit (below its trained update) over the first ``steps``."""
    with scoped(zero_set(derivation)), fixpoint.memoized():
        return _damping(derivation, optimizer, steps)


def _damping(derivation: Derivation, optimizer, steps: int) -> Damping:
    d = replace(derivation, stated=tuple(dict.fromkeys(
        derivation.stated + (MOMENTUM_NONCANCELLATION,))))
    graph = d.graph
    geometry = param_geometry(graph)
    training = evaluate_resolved(graph, d.scales, d.assumptions, d.evaluated_factors)
    transient = orders(derivation, optimizer, damping=False)
    on = onset_of(d, strict=False)
    reads, unsupported = _gradient_reads(graph)
    trained = [p for p, r in training.params.items() if r.mu is not None]      # not frozen or untrained
    regimes = backward_regimes_at(graph, d.assumptions, d.scales, GradientScale.INIT, trained)
    d = replace(d, stated=regimes.added_to(d.stated), param_stated=regimes.merged(d.param_stated))
    E = {p: training.gradient_read(p) for p in trained}
    G0 = {p: transient.estimate("grad", p, 1) for p in trained}
    # The LR and eps are fixed at their nominal rule sizes for this evaluation.
    ref = {p: Estimate(optimizer.step_gradient(derivation.params[p])) for p in trained}
    degree = {p: _response_degree(optimizer, graph.params[p], geometry[p]) for p in trained}
    damped = {p: optimizer.below_damping_degree(graph.params[p], geometry[p]) for p in trained}
    # the gradient each damped step's eps damps below: its size (`ParamResult.eps_gradient`), else the sizing one
    eps_at = {p: Estimate(d.params[p].eps_gradient) if d.params[p].eps_gradient is not None else ref[p] for p in trained}
    full = {t: training.change_read(t) for t, v in training.delta.items() if v is not None}
    history: dict[str, list[Step]] = {p: [] for p in trained}
    peak: dict[str, Estimate] = {}           # the largest gradient so far, with the status of the step that set it
    grown: dict[str, Estimate] = {}
    accumulated: dict[str, Estimate] = {}     # accumulated change deficit per tensor
    bounded_reasons: list[str] = []           # why a step's shares are not exact (its changes are then not exact)
    premises = [s for s in (*transient.stated, *training.stated) if s.state_read]
    changes = []
    for k in range(1, steps + 1):
        for p in trained:
            start = on.update[p]
            if start is None or k < start:
                history[p].append(Step(None, False, None, "structural_zero"))
                continue
            built = [replace(accumulated[t], value=accumulated[t].value * order)
                     for t, order in reads[p].items() if t in accumulated]
            if built and unsupported[p] is not None:
                history[p].append(Step(None, False, None, f"undetermined: {unsupported[p]} derivative order"))
                continue
            if start != 1 and not built:
                raise RuntimeError(f"damping: {p} updates from step {start} but nothing it reads has changed")
            deficit_built = _built_deficit(built) if built else None
            g, leads = _gradient(G0[p] if start == 1 else None,
                                 None if deficit_built is None else _difference(E[p], deficit_built))
            if g is None:
                history[p].append(Step(None, False, None, "undetermined: no gradient reading"))
                continue
            peak[p] = _peak(peak.get(p), g)
            deficit = _deficit(ref[p], peak[p], degree[p])
            if damped[p] is not None:
                deficit = Estimate.extreme((deficit, _deficit(eps_at[p], peak[p], damped[p])))
            status = _reverse(deficit.status)
            if status == "exact" and not g.has_lower and not optimizer.steps_at_zero_gradient(
                    graph.params[p], geometry[p]):
                status = "upper_bound" if g.has_upper else "undetermined"
            history[p].append(Step(g, leads, deficit.value, status, deficit.stated))
            scale = d.scales[p]
            built_weight = history[p][-1].update(scale.grown_read or Estimate(scale.grown))
            grown[p] = Estimate.extreme((grown.get(p), built_weight))
        scales = dict(d.scales)
        for p in trained:
            s, part = d.scales[p], grown.get(p)
            update = history[p][-1].update(s.mu_read or Estimate(s.mu))
            if part is None:
                part = Estimate.read(s.grown, True)
            scales[p] = replace(s, mu=None if update is None else update.value, mu_read=update,
                                grown=None if part is None else part.value, grown_read=part)
        reading = d.assumptions.gradient_scale if accumulated else GradientScale.INIT
        evaluated = evaluate_with_shares(
            graph, scales, replace(d.assumptions, gradient_scale=reading, propagation=None), d.evaluated_factors)
        if not evaluated.settled:       # its shares iterate over unsettled steps; the result read must not be one
            raise DerivationError(f"step damping at step {k}: the damped evaluation did not settle: "
                                  + "; ".join(evaluated.unsettled))
        # shares left unsettled or read at an upper bound (`solve._derived_propagation`, `Checked.BOUNDED`) make every
        # change of the step a bound, those of tensors the shares do not reach too (conservative); each is reported
        bounded = [f"step damping at step {k}: {reason}" for reason in (
            *(issue for issue in evaluated.issues if issue.startswith(UNSETTLED_SHARES)),
            *(note.reason for note in evaluated.joint_optimality_unchecked if note.kind is Checked.BOUNDED))]
        bounded_reasons += bounded
        premises.extend(s for s in evaluated.stated
                        if s.name == NESTED_BUILT_SHARE or s.state_read)
        read = "upper_bound" if bounded else "exact"
        step = {t: replace(r, status=_combine(read, r.status))
                if (r := evaluated.change_read(t)) is not None and (c := on.change.get(t)) is not None and c <= k
                else None for t in evaluated.delta}
        changes.append(step)
        for t, v in step.items():
            if v is not None and t in full:
                gap = Estimate.extreme((Estimate(ONE), _difference(full[t], v)))
                if t in accumulated:
                    gap = _built_deficit([accumulated[t], gap])
                accumulated[t] = gap
    if any(step.built for steps_for_param in history.values() for step in steps_for_param):
        d = replace(d, stated=tuple(dict.fromkeys(d.stated + (BUILT_DERIVATIVE_ORDER,))))
    d = replace(d, stated=tuple(dict.fromkeys(d.stated + tuple(premises))))
    if bounded_reasons:
        d = replace(d, issues=d.issues + list(dict.fromkeys(bounded_reasons)))
    return Damping(d, G0, E, history, changes)
