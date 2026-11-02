"""Per-step damping estimates."""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from functools import reduce

from .assumptions import BUILT_DERIVATIVE_ORDER, MOMENTUM_NONCANCELLATION, GradientScale
from .exponents import ONE, Mono, mono_max
from .graph import Graph
from .nondegeneracy import onset_of
from .param_geometry import param_geometry
from .solve import Derivation, _derived_propagation, _evaluate


class StepStatus(Enum):
    EXACT = "exact"
    STRUCTURAL_ZERO = "structural_zero"     # onset: the parameter does not update yet
    UNDETERMINED = "undetermined"           # its built term passes an op of undetermined derivative order


@dataclass(frozen=True)
class Step:
    grad: Mono | None
    built: bool
    deficit: Mono | None
    status: StepStatus = StepStatus.EXACT
    undetermined_by: str | None = None      # UNDETERMINED: that op's kind

    def __str__(self) -> str:
        if self.status == StepStatus.UNDETERMINED:
            return f"undetermined: {self.undetermined_by} derivative order"
        if self.deficit is None:
            return "-"
        return f"{self.deficit} ({self.grad}{'*' if self.built else ''}; {self.status.value})"


@dataclass
class Damping:
    derivation: Derivation
    retained: dict[str, Mono]
    training: dict[str, Mono]
    steps: dict[str, list[Step]]
    readings: list[Derivation]                  # per step, the derivation at the damped updates
    onset: dict[str, int | None]                # each tensor's first changing step (`onset.Onset.change`)

    @property
    def change(self) -> list[dict[str, Mono | None]]:
        """Per step, each tensor's change at the damped updates."""
        return self.changes(lambda reading: reading.delta)

    def changes(self, of) -> list[dict[str, Mono | None]]:
        """Per step, the changes ``of`` reads from the damped reading (e.g. `solve.first_block_change`)."""
        return [_from_onset(of(reading), self.onset, k) for k, reading in enumerate(self.readings, 1)]

    def update(self, param: str, k: int) -> Mono | None:
        step = self.steps[param][k - 1]
        return None if step.deficit is None else self.derivation.scales[param].mu - step.deficit

    @property
    def damped(self) -> dict[str, list[int]]:
        out = {p: [k for k, s in enumerate(steps, 1) if s.deficit is not None and s.deficit != ONE]
               for p, steps in self.steps.items()}
        return {p: ks for p, ks in out.items() if ks}

    def __str__(self) -> str:
        lines = [f"{'param':14s} {'retained':12s} {'training':12s} steps: update deficit (gradient, * = built term)"]
        for p, steps in self.steps.items():
            lines.append(f"{p:14s} {str(self.retained[p]):12s} {str(self.training[p]):12s} "
                         + " | ".join(map(str, steps)))
        return "\n".join(lines)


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
        local = of(op).built_gradient_order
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
                local = of(candidate).built_gradient_order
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
    """Gradient degree of the executed update in the deficient-gradient regime."""
    transform = optimizer.transform_for(param, geometry)
    if not transform.executable:
        raise RuntimeError(f"damping: {param.name} uses unexecuted transform {transform}")
    degree = optimizer.below_damping_degree(param, geometry)
    if degree is None:
        probe = Mono.of(gradient=1)
        degree = transform.entry(probe, ONE, ONE).get("gradient")
    manifold = optimizer.manifold_for(param, geometry)
    return 0 if manifold is not None and manifold.step == "normalized" else degree


def damping(derivation: Derivation, optimizer, steps: int = 3, structural: bool = False) -> Damping:
    """Each step's update deficits and the changes they make. A deficit whose built gradient term passes an op of
    undetermined derivative order is reported None; its change is read at the parameter's smallest deficit so far (its
    gradient's terms only add, `MOMENTUM_NONCANCELLATION`), the update dropped if it has none. ``structural``: the
    changes read with only the built parts whose constants the structure fixes (`solve._derived_propagation`)."""
    d = replace(derivation, stated=tuple(dict.fromkeys(
        derivation.stated + (MOMENTUM_NONCANCELLATION,))))
    graph = d.graph
    geometry = param_geometry(graph)
    training = _evaluate(graph, d.scales, d.assumptions, d.evaluated_factors)
    at_init = _evaluate(graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT), d.evaluated_factors)
    on = onset_of(d, strict=False)
    reads, unsupported = _gradient_reads(graph)
    trained = [p for p, prm in graph.params.items() if prm.trainable and p in training.params]
    E = {p: training.params[p].grad for p in trained}
    G0 = {p: at_init.params[p].grad for p in trained}
    # the gradient each lr is sized by (`Optimizer.step_gradient`): the run's peak only for a step growing with it
    ref = {p: optimizer.step_gradient(replace(training.params[p], grad_init=G0[p])) for p in trained}
    degree = {p: _response_degree(optimizer, graph.params[p], geometry[p]) for p in trained}
    full = {t: v for t, v in training.delta.items() if v is not None}
    history: dict[str, list[Step]] = {p: [] for p in trained}
    peak: dict[str, Mono] = {}
    least: dict[str, Mono] = {}               # smallest deficit so far per parameter (its accumulated updates')
    accumulated: dict[str, Mono] = {}         # accumulated change deficit per tensor
    readings = []
    for k in range(1, steps + 1):
        for p in trained:
            start = on.update[p]
            if start is None or k < start:
                history[p].append(Step(None, False, None, StepStatus.STRUCTURAL_ZERO))
                continue
            terms = [(G0[p], False)] if start == 1 else []
            built = [accumulated[t] * order for t, order in reads[p].items() if t in accumulated]
            if built and unsupported[p] is not None:
                history[p].append(Step(None, False, None, StepStatus.UNDETERMINED, unsupported[p]))
                continue
            if built:
                terms.append((E[p] - reduce(Mono.min, built), True))
            if not terms:
                raise RuntimeError(f"damping: {p} updates from step {start} but nothing it reads has changed")
            g = mono_max(m for m, _ in terms)
            peak[p] = peak[p].max(g) if p in peak else g
            deficit = (ref[p] - peak[p]).max(ONE) * degree[p]
            history[p].append(Step(g, terms[-1][1] and g == terms[-1][0], deficit))
            least[p] = least[p].min(deficit) if p in least else deficit
        scales = dict(d.scales)
        for p in trained:
            s, step = d.scales[p], history[p][-1]
            deficit = least.get(p) if step.status == StepStatus.UNDETERMINED else step.deficit
            scales[p] = replace(s, mu=None if deficit is None else s.mu - deficit,
                                grown=s.grown - least[p] if p in least else s.grown)
        reading = d.assumptions.gradient_scale if accumulated else GradientScale.INIT
        evaluated = _derived_propagation(replace(d.assumptions, gradient_scale=reading, propagation=None),
                                         lambda a, scales=scales: _evaluate(graph, scales, a, d.evaluated_factors),
                                         structural=structural)
        readings.append(evaluated)
        change = _from_onset(evaluated.delta, on.change, k)
        for t, v in change.items():
            if v is not None and t in full:
                gap = (full[t] - v).max(ONE)
                accumulated[t] = accumulated[t].min(gap) if t in accumulated else gap
    if any(step.built for steps_for_param in history.values() for step in steps_for_param):
        d = replace(d, stated=tuple(dict.fromkeys(d.stated + (BUILT_DERIVATIVE_ORDER,))))
    return Damping(d, G0, E, history, readings, on.change)


def _from_onset(change: dict[str, Mono | None], onset: dict[str, int | None], k: int) -> dict[str, Mono | None]:
    """Step ``k``'s changes, None for a tensor whose onset is later."""
    return {t: v if v is not None and (c := onset.get(t)) is not None and c <= k else None for t, v in change.items()}
