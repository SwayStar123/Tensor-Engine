"""Damped steps: per parameter and step, how far its update falls below its derived size because its gradient does.

The derivation sizes every update for its training-scale gradient E (`GradientScale.TRAINING`): Adam's eps, Muon's
||G|| + eps and SGD's lr track it. A gradient below E gives a smaller step through every update that is linear in the
gradient there (`Optimizer.linear_below_damping`: SGD, a normaliser below its damping), by the ratio.

Gradient series of a parameter at step k (taken at theta_{k-1}), exponents at fixed k as every axis grows:
  g_k = r + b_k,
  * r, the retained term: the init-scale reading G0 (`GradientScale.INIT`, independent terms add like a CLT), present
    from step 1 unless the gradient is structurally zero at init (`onset`);
  * b_k, the built term: the coherence the training reading assumes (aligned sums, activations at their trained size)
    is made by the changes of the tensors the gradient reads. It is first order in their accumulated change
    (`BUILT_FIRST_ORDER`): exponent E - C, C the smallest deficit of those accumulated changes, present from the step
    after the first of them changes, and growing linearly with the steps at a rate proportional to the lr.
Momentum and Adam's bias-corrected moments are sums of g_1 .. g_k with weights Theta_k(1) (second moment:
(1 - b2) b2^(k-i) / (1 - b2^k) >= (1 - b2) b2^(k-1)), so their exponent is the running max of the G_i (exact for the
second moment; for the first, no cancellation, the onset's genericity). The deficit at step k is
  D_k = (ref - max_{i<=k} G_i)_+,  ref = E for a damping (it tracks E), the peak gradient for SGD (its lr is sized by
  `ParamResult.grad_peak`); 0 for a step normalised whatever the gradient's size.
The changes at step k are the derivation's changes with each update lowered by its D_k (`solve._evaluate`), the
structural zeros of `onset` kept, and each contraction's built share (`provenance.derive_propagation`) re-derived from
that step's gradients: the init-scale reading until something has changed, the derivation's after (one reading for the
whole graph, an approximation where only part of it has built). Their accumulated deficits feed C at the next step.

Exact: these exponents under the stated assumptions. Not determined: the constants. Once the built term leads (in
exponents usually from step 2), the regime is set by its constant against the damping's (c / eps_0): below 1 the update
is still linear, damped by a constant, not an exponent. At finite width the retained and built terms are comparable
until n^delta (k - k_b + 1) lr ~ a / beta (delta = E - G0, a and beta their constants), so a width slope measured over
the first steps lies between the retained and the built exponents and rises with k and lr (findings 2026-10-12).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .assumptions import GradientScale, Stated
from .exponents import ONE, Mono, mono_max as _max
from .graph import Graph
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
        """The update's entry scale at step k (None: no update)."""
        deficit = self.steps[param][k - 1].deficit
        return None if deficit is None else self.derivation.params[param].mu - deficit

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
    """Per parameter, the tensors its loss gradient depends on: its uses' inputs, everything downstream of their
    outputs, and what the ops downstream read, with their ancestors."""
    consumers: dict[str, list] = {t: [] for t in graph.tensors}
    for op in graph.ops:
        for t in op.inputs:
            consumers[t.name].append(op)
    ancestors: dict[str, frozenset[str]] = {}
    for t in graph.tensors.values():
        if t.producer is None:
            ancestors[t.name] = frozenset({t.name})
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


def _positive(m: Mono) -> Mono:
    return m.max(ONE)


def damping(derivation: Derivation, optimizer, steps: int = 3) -> Damping:
    """The damped regime of every trained parameter over optimizer steps 1 .. ``steps`` (see the module docstring)."""
    from .nondegeneracy import onset_of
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
    peak: dict[str, Mono | None] = dict.fromkeys(trained)
    least: dict[str, Mono] = {}               # accumulated deficit per parameter (smallest so far)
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
                terms.append((E[p] - _min(built), True))
            g = _max(m for m, _ in terms)
            is_built = terms[-1][1] and g == terms[-1][0]
            peak[p] = g if peak[p] is None else peak[p].max(g)
            deficit = _positive(ref[p] - peak[p]) if linear[p] else ONE
            history[p].append(Step(g, is_built, deficit))
            least[p] = deficit if p not in least else least[p].min(deficit)
        scales = dict(d.scales)
        for p in trained:
            s, deficit = d.scales[p], history[p][-1].deficit
            scales[p] = replace(s, mu=None if deficit is None else s.mu - deficit,
                                grown=s.grown if p not in least else s.grown - least[p])
        reading = d.assumptions.gradient_scale if accumulated else GradientScale.INIT
        evaluated = _derived_propagation(replace(d.assumptions, gradient_scale=reading, propagation=None),
                                         lambda a, scales=scales: _evaluate(graph, scales, a, d.evaluated_factors))
        step = {t: v if (c := on.change.get(t)) is not None and c <= k else None for t, v in evaluated.delta.items()}
        changes.append(step)
        for t, v in step.items():
            if v is not None and t in full:
                gap = _positive(full[t] - v)
                accumulated[t] = gap if t not in accumulated else accumulated[t].min(gap)
    return Damping(d, G0, E, history, changes)


def _min(items: list[Mono]) -> Mono:
    out = items[0]
    for m in items[1:]:
        out = out.min(m)
    return out
