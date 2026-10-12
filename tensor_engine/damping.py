"""Damped steps: per parameter and step, how far its update falls below its derived size because its gradient does.

Each update is sized for the training-scale gradient E (Adam's eps, Muon's ||G|| + eps, SGD's lr track it). At step k
(gradient at theta_{k-1}) the gradient is a retained term, the init-scale reading G0 (from step 1 unless the onset is
later), plus a built term: the training reading's coherence, made by the changes of the tensors the gradient reads and
first order in their accumulated change (`BUILT_FIRST_ORDER`), so at E - C with C the smallest accumulated deficit of
those changes. Momentum and the bias-corrected moments weight g_1 .. g_k by Theta_k(1) factors, so a step linear below
its damping (`Transform.linear_below_damping`) has the deficit D_k = (ref - max_{i<=k} G_i)_+, ref = E (SGD: the peak
gradient its lr is sized by). Step k's changes are the derivation's with each update lowered by D_k, the onset's
structural zeros kept and the built shares re-derived from that step's gradient reading (init until something has
changed: one reading for the whole graph, an approximation where only part of it has built).

Exponents only: once the built term leads, whether the step leaves the linear regime depends on its constant against
eps_0, and at finite width the two terms cross at k - 1 ~ (a / beta) n^-(E - G0) (findings 2026-10-12).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import reduce

from .assumptions import GradientScale, Stated
from .exponents import ONE, Mono, mono_max
from .graph import Graph
from .nondegeneracy import onset_of
from .param_geometry import param_geometry
from .solve import Derivation, _derived_propagation, _evaluate

BUILT_FIRST_ORDER = Stated(
    "built gradient first order",
    "the part of a gradient that training builds (the training-scale reading's coherent sums and grown activations, "
    "absent at init) is first order in the accumulated changes of the tensors the gradient reads, at the training "
    "scale once any of them has changed by its derived size: no symmetry cancels the first-order term")


@dataclass(frozen=True)
class Step:
    """One optimizer step of one parameter: its gradient's leading exponent (None: structurally zero), whether that is
    the built term, and its update's deficit against the derived size (ONE: full; None: no update)."""
    grad: Mono | None
    built: bool
    deficit: Mono | None


@dataclass
class Damping:
    """``retained`` / ``training``: each trained parameter's init- and training-scale gradient. ``steps[p][k - 1]``:
    step k. ``change[k - 1][t]``: tensor t's change at step k (None: exactly zero)."""
    derivation: Derivation
    retained: dict[str, Mono]
    training: dict[str, Mono]
    steps: dict[str, list[Step]]
    change: list[dict[str, Mono | None]]
    stated: tuple[Stated, ...] = (BUILT_FIRST_ORDER,)

    def update(self, param: str, k: int) -> Mono | None:
        """The update's entry scale at step k (None: no update), on the power law the derivation was evaluated at."""
        deficit = self.steps[param][k - 1].deficit
        return None if deficit is None else self.derivation.scales[param].mu - deficit

    @property
    def damped(self) -> dict[str, list[int]]:
        """The steps at which each parameter's update is below its derived size."""
        out = {p: [k for k, s in enumerate(steps, 1) if s.deficit is not None and s.deficit != ONE]
               for p, steps in self.steps.items()}
        return {p: ks for p, ks in out.items() if ks}

    def __str__(self) -> str:
        lines = [f"{'param':14s} {'retained':12s} {'training':12s} steps: update deficit (gradient, * = built term)"]
        for p, steps in self.steps.items():
            cells = ["-" if s.deficit is None else f"{s.deficit} ({s.grad}{'*' if s.built else ''})" for s in steps]
            lines.append(f"{p:14s} {str(self.retained[p]):12s} {str(self.training[p]):12s} " + " | ".join(cells))
        return "\n".join(lines)


def _gradient_reads(graph: Graph) -> dict[str, frozenset[str]]:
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
    out: dict[str, frozenset[str]] = {}
    for op in graph.ops:
        if op.param is None:
            continue
        down, todo = set(), [op.output.name]
        while todo:
            t = todo.pop()
            if t not in down:
                down.add(t)
                todo.extend(c.output.name for c in consumers[t])
        read = set(down).union(*(ancestors[t.name] for t in op.inputs))
        for t in down:
            for c in consumers[t]:
                read.update(*(ancestors[i.name] for i in c.inputs))
        out[op.param.name] = out.get(op.param.name, frozenset()) | frozenset(read)
    return out


def damping(derivation: Derivation, optimizer, steps: int = 3) -> Damping:
    """The damped regime of every trained parameter over optimizer steps 1 .. ``steps`` under ``optimizer`` (the one
    the derivation was derived for)."""
    d, graph = derivation, derivation.graph
    geometry = param_geometry(graph)
    training = _evaluate(graph, d.scales, d.assumptions, d.evaluated_factors)
    at_init = _evaluate(graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT), d.evaluated_factors)
    on = onset_of(d, strict=False)
    reads = _gradient_reads(graph)
    trained = [p for p, prm in graph.params.items() if prm.trainable and p in training.params]
    E = {p: training.params[p].grad for p in trained}
    G0 = {p: at_init.params[p].grad for p in trained}
    ref = {p: E[p].max(G0[p]) if optimizer.noise_powers(graph.params[p], geometry[p])[0] else E[p] for p in trained}
    linear = {p: optimizer.linear_below_damping(graph.params[p], geometry[p]) for p in trained}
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
                history[p].append(Step(None, False, None))
                continue
            terms = [(G0[p], False)] if start == 1 else []
            built = [accumulated[t] for t in reads[p] if t in accumulated]
            if built:
                terms.append((E[p] - reduce(Mono.min, built), True))
            if not terms:
                raise RuntimeError(f"damping: {p} updates from step {start} but nothing it reads has changed")
            g = mono_max(m for m, _ in terms)
            peak[p] = peak[p].max(g) if p in peak else g
            deficit = (ref[p] - peak[p]).max(ONE) if linear[p] else ONE
            history[p].append(Step(g, terms[-1][1] and g == terms[-1][0], deficit))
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
