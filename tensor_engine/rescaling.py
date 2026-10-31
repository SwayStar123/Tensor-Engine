"""Gauge directions (`gauges`): joint positive rescalings theta_p -> c^(v_p) theta_p of trainable parameters (v
rational, not all zero) that leave the loss exactly invariant for every c > 0.

Invariance gives sum_p v_p <theta_p, grad_p L> = 0 (Euler), so Q_v = sum_p v_p ||theta_p||^2 is conserved by gradient
flow. A gradient step changes it by exactly sum_p v_p ||Delta theta_p||^2 (the cross term vanishes), any other update
(momentum, Adam, sign) by a first-order term as well, and nothing in the loss restores it: the scales along v drift with
the number of steps (for a one-signed v the norms grow under gradient descent: the effective-lr decay of scale-invariant
weights). Weight decay on every parameter of v damps the drift; a fixed-radius manifold (`Manifold.fixed_radius`) pins
v_p = 0.

Analysis, from the ops' rules alone (`Primitive.rescaling`): a forward sweep gives each tensor its log-scale as a linear
form over the parameters' log-factors and collects the rules' ties; a stream's start is tied to its block's output (what
the next block reads). Pinned (log-factor 0): graph inputs, loss inputs, and the parameters that cannot carry a gauge:
frozen, used detached (no gradient there) or through a value-changing map, column-limited (`Param.ball`), ignored by the
loss (`onset.invariant_params`: no gradient to drift with), kept on a fixed-radius manifold, or listed in ``pinned``. A
parameter used by several ops is one log-factor. The solutions, exact over the rationals, split into the components of
their matroid (parameters linked through the supports of a reduced basis; basis-independent), one `Gauge` each.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Iterable, Mapping

from .assumptions import Stated
from .graph import Graph, Op
from .primitives import of
from .primitives.base import PARAM

Form = dict[str, Fraction]          # a log-scale: parameter -> coefficient of its log-factor


@dataclass(frozen=True)
class Gauge:
    """One component: its parameters (sorted), a basis of its directions (coprime integers, from the reduced basis) and
    what the rules it moves rest on."""
    params: tuple[str, ...]
    basis: tuple[dict[str, int], ...]
    stated: tuple[Stated, ...]


def gauges(graph: Graph, optimizer=None, pinned: Iterable[str] = ()) -> list[Gauge]:
    """The loss's gauge directions, one `Gauge` per component (ordered by parameters); ``optimizer``: whose fixed-radius
    manifolds pin their parameters."""
    from .onset import invariant_params
    from .param_geometry import param_geometry
    from .roles import blocks
    names = sorted(graph.params)
    fixed = set(pinned) | invariant_params(graph)
    fixed |= {p for p, prm in graph.params.items() if not prm.trainable or prm.ball is not None}
    if optimizer is not None:
        geometry = param_geometry(graph)
        fixed |= {p for p in names
                  if getattr(optimizer.manifold_for(graph.params[p], geometry[p]), "fixed_radius", False)}
    constraints: list[Form] = [{p: Fraction(1)} for p in fixed if p in graph.params]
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
    constraints += [forms[t.name] for t in graph.loss_inputs]
    constraints += [_combine({0: 1, 1: -1}, {0: forms[b.stream.name], 1: forms[b.output.name]})
                    for b in blocks(graph).values()]
    basis = kernel([[form.get(p, Fraction(0)) for p in names] for form in constraints if form], len(names))
    reduced, _ = rref(basis, len(names))
    found = []
    for rows in _components(reduced):
        vectors = [dict(zip(names, row)) for row in rows]
        stated = {s: None for statements, form in assumed if any(_dot(form, v) for v in vectors) for s in statements}
        found.append(Gauge(tuple(p for p in names if any(v[p] for v in vectors)),
                           tuple(_integral(v) for v in vectors), tuple(stated)))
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


def rref(rows: list[list[Fraction]], n: int) -> tuple[list[list[Fraction]], list[int]]:
    """The nonzero rows of the reduced row echelon form of ``rows`` (n columns) and their pivot columns."""
    m = [[Fraction(x) for x in row] for row in rows]
    pivots: list[int] = []
    for col in range(n):
        r = next((i for i in range(len(pivots), len(m)) if m[i][col]), None)
        if r is None:
            continue
        k = len(pivots)
        m[k], m[r] = m[r], m[k]
        m[k] = [x / m[k][col] for x in m[k]]
        for i in range(len(m)):
            factor = m[i][col]
            if i != k and factor:
                m[i] = [a - factor * b for a, b in zip(m[i], m[k])]
        pivots.append(col)
    return m[:len(pivots)], pivots


def _components(reduced: list[list[Fraction]]) -> list[list[list[Fraction]]]:
    """The reduced rows grouped by linked supports (each group in pivot order)."""
    groups: list[tuple[set[int], list]] = []
    for row in reduced:
        support, rows = {j for j, x in enumerate(row) if x}, [row]
        for other in [g for g in groups if g[0] & support]:
            groups.remove(other)
            support |= other[0]
            rows = other[1] + rows
        groups.append((support, rows))
    return [sorted(rows, key=lambda row: next(j for j, x in enumerate(row) if x)) for _, rows in groups]


def _pinned_use(op: Op) -> bool:
    """Whether the op reads its parameter detached or through a value-changing map (e.g. 1 + w)."""
    return bool(op.attrs.get("parameter_detached")) or getattr(op.attrs.get("parameter_map"), "value_changing", False)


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
    """The direction as coprime integers (a reduced row: its first nonzero entry is positive)."""
    scale = lcm(*(x.denominator for x in vector.values() if x))
    ints = {p: int(x * scale) for p, x in vector.items() if x}
    common = gcd(*ints.values())
    return {p: x // common for p, x in ints.items()}
