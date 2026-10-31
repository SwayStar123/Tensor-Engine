"""Gauge directions (`gauges`): joint positive rescalings theta_p -> c^(v_p) theta_p of trainable parameters (v
rational, not all zero) that leave the loss exactly invariant for every c > 0. By invariance sum_p v_p <theta_p,
grad_p L> = 0, so Q_v = sum_p v_p ||theta_p||^2 / eta_p (eta_p its lr) is conserved by gradient flow but restored by
nothing once steps are discrete (`linting` states the per-step drift); weight decay damps it, a fixed-radius manifold
pins v_p = 0.

Analysis from the ops' rules alone (`Primitive.rescaling`): a forward sweep gives each tensor its log-scale as a linear
form over the parameters' log-factors (one per parameter, shared by all its uses and layer copies) and collects the
rules' ties; a stream's start is tied to its block's output, which the next block reads. Pinned (log-factor 0): graph
and loss inputs, and the parameters that cannot carry a gauge: frozen, used detached (that use gets no gradient) or
through a value-changing map, column-limited (`Param.ball`) or kept on a fixed-radius manifold. Parameters the loss
ignores (`onset.invariant_params`, and ``ignored``) are projected out: any value of theirs keeps a direction exact.
The solutions, exact over the rationals, split into the components of their matroid; each is reported with a basis of
elementary directions (minimal supports), shortest first.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Iterable, Mapping

from .assumptions import Stated
from .graph import Graph, Op
from .lp import rref
from .primitives import of
from .primitives.base import PARAM

Form = dict[str, Fraction]          # a log-scale: parameter -> coefficient of its log-factor
LAYER, STREAM = "layer", "stream"   # a direction's scope (`Gauge.scopes`)


@dataclass(frozen=True)
class Gauge:
    """One component: its parameters (sorted), a basis of its directions (coprime integers), each direction's scope
    (`LAYER`: it moves no stream and holds in each layer's copy on its own; `STREAM`: it rescales a residual stream;
    None: neither) and what the rules it moves rest on."""
    params: tuple[str, ...]
    basis: tuple[dict[str, int], ...]
    scopes: tuple[str | None, ...]
    stated: tuple[Stated, ...]


def gauges(graph: Graph, optimizer, ignored: Iterable[str] = ()) -> list[Gauge]:
    """The loss's gauge directions under ``optimizer`` (its fixed-radius manifolds pin their parameters; ``ignored``:
    parameters the loss is known not to read, e.g. dead by liveness), one `Gauge` per component, by parameters."""
    from .onset import invariant_params
    from .param_geometry import param_geometry
    from .roles import blocks
    names = list(dict.fromkeys(op.param.name for op in graph.ops if op.param is not None))    # by first use
    geometry = param_geometry(graph)
    manifolds = {p: optimizer.manifold_for(prm, geometry[p]) for p, prm in graph.params.items()}
    constraints: list[Form] = [{p: Fraction(1)} for p, prm in graph.params.items()
                               if not prm.trainable or prm.ball is not None
                               or (manifolds[p] is not None and manifolds[p].fixed_radius)]
    forms: dict[str, Form] = {t.name: {} for t in graph.tensors.values() if t.producer is None}
    assumed: list[tuple[tuple[Stated, ...], Form]] = []     # what a rule rests on where this slot form is rescaled
    for op in graph.ops:
        rule = of(op).rescaling(op)
        slots: dict = {i: forms[t.name] for i, t in enumerate(op.inputs)}
        if op.param is not None:
            slots[PARAM] = {op.param.name: Fraction(1)}
            if _pinned_use(op):
                constraints.append(slots[PARAM])
        constraints += [_combine(tie, slots) for tie in rule.ties]
        forms[op.output.name] = _combine(rule.degrees, slots)
        assumed += [(statements, slots[s]) for s, statements in rule.stated.items()]
    streams = blocks(graph).values()
    constraints += [forms[t.name] for t in graph.loss_inputs]
    constraints += [_combine({0: 1, 1: -1}, {0: forms[b.stream.name], 1: forms[b.output.name]}) for b in streams]
    block_ops = {id(op) for b in streams for op in b.ops}
    # parameters read only inside the blocks, one copy per layer
    in_block = ({op.param.name for op in graph.ops if op.param is not None and id(op) in block_ops}
                - {op.param.name for op in graph.ops if op.param is not None and id(op) not in block_ops}
                - set(graph.depth_tied))
    basis = kernel([[form.get(p, Fraction(0)) for p in names] for form in constraints if form], len(names))
    ignored = set(ignored) | invariant_params(graph)        # any value of theirs will do: projected out, not pinned
    reduced, pivots = rref([[0 if p in ignored else x for p, x in zip(names, v)] for v in basis], len(names))
    found = []
    stream_forms = [forms[b.stream.name] for b in streams]

    def moves(row: list[Fraction]) -> bool:
        return any(_dot(form, dict(zip(names, row))) for form in stream_forms)

    for rows in _components(reduced[:len(pivots)]):
        vectors = [dict(zip(names, row)) for row in _elementary(rows, moves)]
        support = sorted(p for p in names if any(v[p] for v in vectors))
        if len(support) == 1 and all(d.extent == 1 for d in graph.params[support[0]].shape):
            continue        # one entry s alone: s dL/ds = 0 makes its gradient zero, so nothing drifts
        stated = {s: None for statements, form in assumed if any(_dot(form, v) for v in vectors) for s in statements}
        scopes = tuple(STREAM if any(_dot(form, v) for form in stream_forms) else
                       LAYER if streams and all(p in in_block for p, x in v.items() if x) else None for v in vectors)
        found.append(Gauge(tuple(support), tuple(_integral(v) for v in vectors), scopes, tuple(stated)))
    return sorted(found, key=lambda g: g.params)


def kernel(rows: list[list[Fraction]], n: int) -> list[list[Fraction]]:
    """A basis of {v in Q^n : row . v = 0 for every row}."""
    reduced, pivots = rref(rows, n)
    basis = []
    for free in (j for j in range(n) if j not in pivots):
        v = [Fraction(0)] * n
        v[free] = Fraction(1)
        for row, j in zip(reduced, pivots):
            v[j] = -row[free]
        basis.append(v)
    return basis


def _components(reduced: list[list[Fraction]]) -> list[list[list[Fraction]]]:
    """The reduced rows grouped by linked supports."""
    groups: list[tuple[set[int], list]] = []
    for row in reduced:
        support, rows = {j for j, x in enumerate(row) if x}, [row]
        for other in [g for g in groups if g[0] & support]:
            groups.remove(other)
            support |= other[0]
            rows = other[1] + rows
        groups.append((support, rows))
    return [rows for _, rows in groups]


def _elementary(rows: list[list[Fraction]], moves) -> list[list[Fraction]]:
    """A basis of the rows' span made of elementary vectors (minimal supports): the reduced rows under every rotation
    of the support's column order (each one elementary), kept greedily while independent, shortest first, then those
    that move no stream (``moves``), then smallest exponents, then by the columns' order (the parameters' first use),
    so names never break a tie."""
    n = len(rows[0])
    support = [j for j in range(n) if any(row[j] for row in rows)]
    candidates = {}
    for shift in range(len(support)):
        order = support[shift:] + support[:shift]
        reduced, pivots = rref([[row[j] for j in order] for row in rows], len(order))
        for row in reduced[:len(pivots)]:
            vector = [Fraction(0)] * n
            for j, x in zip(order, row):
                vector[j] = x
            scale = next(x for x in vector if x)
            candidates[tuple(x / scale for x in vector)] = None
    kept: list[list[Fraction]] = []
    for vector in sorted(candidates, key=lambda v: (sum(1 for x in v if x), moves(v), sum(map(abs, v)), v)):
        if len(rref(kept + [list(vector)], n)[1]) > len(kept):
            kept.append(list(vector))
        if len(kept) == len(rows):
            break
    return kept


def _pinned_use(op: Op) -> bool:
    """Whether the op reads its parameter detached or through a value-changing map (e.g. 1 + w)."""
    mapped = op.attrs.get("parameter_map")
    return bool(op.attrs.get("parameter_detached")) or (mapped is not None and mapped.value_changing)


def _combine(coefficients: Mapping, slots: Mapping) -> Form:
    """sum_s coefficients[s] * slots[s], without zero terms."""
    out: Form = {}
    for s, c in coefficients.items():
        for p, x in slots[s].items():
            out[p] = out.get(p, Fraction(0)) + c * x
    return {p: x for p, x in out.items() if x}


def _dot(form: Form, vector: Mapping[str, Fraction]) -> Fraction:
    return sum((c * vector[p] for p, c in form.items()), Fraction(0))


def _integral(vector: Mapping[str, Fraction]) -> dict[str, int]:
    """The direction as coprime integers, its first nonzero entry (in ``vector``'s order) positive, by name."""
    entries = {p: x for p, x in vector.items() if x}
    scale = lcm(*(x.denominator for x in entries.values()))
    ints = {p: int(x * scale) for p, x in entries.items()}
    common = gcd(*ints.values()) * (1 if next(iter(ints.values())) > 0 else -1)
    return {p: ints[p] // common for p in sorted(ints)}
