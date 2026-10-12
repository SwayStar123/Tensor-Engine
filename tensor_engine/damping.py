"""Per-step gradient and update deficits from retained and first-order built terms.

Dependency reachability is reported as an upper bound; unsupported derivative orders are explicitly undetermined.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce

from .assumptions import BUILT_FIRST_ORDER, MOMENTUM_NONCANCELLATION, GradientScale
from .exponents import ONE, Mono, mono_max
from .graph import Graph
from .nondegeneracy import onset_of
from .param_geometry import param_geometry
from .solve import Derivation, _derived_propagation, _evaluate

@dataclass(frozen=True)
class Step:
    """One optimizer step of one parameter: its gradient's leading exponent (None: structurally zero), whether that is
    the built term, and its update's deficit against the derived size (ONE: full; None: no update)."""
    grad: Mono | None
    built: bool
    deficit: Mono | None
    status: str = "exact"


@dataclass
class Damping:
    """``retained`` / ``training``: each trained parameter's init- and training-scale gradient. ``steps[p][k - 1]``:
    step k. ``change[k - 1][t]``: tensor t's change at step k (None: exactly zero)."""
    derivation: Derivation
    retained: dict[str, Mono]
    training: dict[str, Mono]
    steps: dict[str, list[Step]]
    change: list[dict[str, Mono | None]]
    def update(self, param: str, k: int) -> Mono | None:
        deficit = self.steps[param][k - 1].deficit
        return None if deficit is None else self.derivation.scales[param].mu - deficit

    @property
    def damped(self) -> dict[str, list[int]]:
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


def _gradient_reads(graph: Graph) -> tuple[dict[str, frozenset[str]], dict[str, str | None]]:
    """Per parameter, the tensors its loss gradient may depend on: its uses' inputs, everything downstream of their
    outputs, every input of the ops there, and their ancestors. An over-approximation (a linear op's other operand is
    included), which errs toward reading the built term as undamped."""
    consumers: dict[str, list] = {t: [] for t in graph.tensors}
    for op in graph.ops:
        for t in op.inputs:
            consumers[t.name].append(op)
    ancestors = {t.name: frozenset({t.name}) for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        ancestors[op.output.name] = frozenset({op.output.name}).union(*(ancestors[t.name] for t in op.inputs))
    from .primitives import of
    out: dict[str, frozenset[str]] = {}
    unsupported: dict[str, str | None] = {}
    for op in graph.ops:
        if op.param is None:
            continue
        down, todo = set(), [op.output.name]
        while todo:
            t = todo.pop()
            if t not in down:
                down.add(t)
                todo.extend(c.output.name for c in consumers[t])
        bad = next((candidate for candidate in graph.ops
                    if candidate.output.name in down and of(candidate).built_gradient_order is None), None)
        read = set(down).union(*(ancestors[t.name] for t in op.inputs))
        for t in down:
            for c in consumers[t]:
                read.update(*(ancestors[i.name] for i in c.inputs))
        out[op.param.name] = out.get(op.param.name, frozenset()) | frozenset(read)
        if bad is not None:
            unsupported[op.param.name] = bad.kind
        else:
            unsupported.setdefault(op.param.name, None)
    return out, unsupported


def damping(derivation: Derivation, optimizer, steps: int = 3) -> Damping:
    d = replace(derivation, stated=tuple(dict.fromkeys(
        derivation.stated + (BUILT_FIRST_ORDER, MOMENTUM_NONCANCELLATION))))
    graph = d.graph
    geometry = param_geometry(graph)
    training = _evaluate(graph, d.scales, d.assumptions, d.evaluated_factors)
    at_init = _evaluate(graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT), d.evaluated_factors)
    on = onset_of(d, strict=False)
    reads, unsupported = _gradient_reads(graph)
    trained = [p for p, prm in graph.params.items() if prm.trainable and p in training.params]
    E = {p: training.params[p].grad for p in trained}
    G0 = {p: at_init.params[p].grad for p in trained}
    ref = {p: E[p].max(G0[p]) if optimizer.noise_powers(graph.params[p], geometry[p])[0] else E[p] for p in trained}
    degree = {p: optimizer.below_damping_degree(graph.params[p], geometry[p]) for p in trained}
    for p, value in degree.items():
        if value is None:
            raise RuntimeError(f"damping: {p} uses transform {optimizer.transform_for(graph.params[p], geometry[p])} "
                               "whose below-damping homogeneity degree is unsupported")
    full = {t: v for t, v in training.delta.items() if v is not None}
    history: dict[str, list[Step]] = {p: [] for p in trained}
    peak: dict[str, Mono] = {}
    least: dict[str, Mono] = {}               # smallest deficit so far per parameter (its accumulated updates')
    accumulated: dict[str, Mono] = {}         # accumulated change deficit per tensor
    changes = []
    for k in range(1, steps + 1):
        for p in trained:
            start = on.update[p]
            if start is None or k < start:
                history[p].append(Step(None, False, None, "structural_zero"))
                continue
            terms = [(G0[p], False)] if start == 1 else []
            built = [accumulated[t] for t in reads[p] if t in accumulated]
            if built and unsupported[p] is not None:
                history[p].append(Step(None, False, None, f"undetermined: {unsupported[p]} derivative order"))
                continue
            if built:
                terms.append((E[p] - reduce(Mono.min, built), True))
            if not terms:
                raise RuntimeError(f"damping: {p} updates from step {start} but nothing it reads has changed")
            g = mono_max(m for m, _ in terms)
            peak[p] = peak[p].max(g) if p in peak else g
            deficit = (ref[p] - peak[p]).max(ONE) * degree[p]
            uses_built = terms[-1][1] and g == terms[-1][0]
            history[p].append(Step(g, uses_built, deficit, "upper_bound" if uses_built else "exact"))
            least[p] = least[p].min(deficit) if p in least else deficit
        scales = dict(d.scales)
        for p in trained:
            s, deficit = d.scales[p], history[p][-1].deficit
            scales[p] = replace(s, mu=None if deficit is None else s.mu - deficit,
                                grown=s.grown - least[p] if p in least else s.grown)
        reading = d.assumptions.gradient_scale if accumulated else GradientScale.INIT
        evaluated = _derived_propagation(replace(d.assumptions, gradient_scale=reading, propagation=None),
                                         lambda a, scales=scales: _evaluate(graph, scales, a, d.evaluated_factors))
        step = {t: v if (c := on.change.get(t)) is not None and c <= k else None for t, v in evaluated.delta.items()}
        changes.append(step)
        for t, v in step.items():
            if v is not None and t in full:
                gap = (full[t] - v).max(ONE)
                accumulated[t] = accumulated[t].min(gap) if t in accumulated else gap
    return Damping(d, G0, E, history, changes)
