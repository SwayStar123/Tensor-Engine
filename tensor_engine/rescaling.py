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

With multipliers as coordinates too, the same sweep tells where a derivation carries a fixed multiplier's difference
from the derived one in parameters' rules (`placements`): e.g. a tied head without a free multiplier, whose n^-1 the
final norm's gain and bias carry.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Iterable, Mapping

from .assumptions import Stated
from .exponents import ONE, Mono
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
    from .roles import blocks
    names, constraints, forms, assumed = _sweep(graph, optimizer)
    streams = blocks(graph).values()
    block_ops = {id(op) for b in streams for op in b.ops}
    # parameters read only inside the blocks, one copy per layer
    in_block = ({op.param.name for op in graph.ops if op.param is not None and id(op) in block_ops}
                - {op.param.name for op in graph.ops if op.param is not None and id(op) not in block_ops}
                - set(graph.depth_tied))
    reduced, _ = _projected(graph, names, constraints, ignored)
    found = []
    stream_forms = [forms[b.stream.name] for b in streams]

    def moves(row: list[Fraction]) -> bool:
        return any(_dot(form, dict(zip(names, row))) for form in stream_forms)

    for rows in _components(reduced):
        vectors = [dict(zip(names, row)) for row in _elementary(rows, moves)]
        support = sorted(p for p in names if any(v[p] for v in vectors))
        if len(support) == 1 and all(d.extent == 1 for d in graph.params[support[0]].shape):
            continue        # one entry s alone: s dL/ds = 0 makes its gradient zero, so nothing drifts
        stated = {s: None for statements, form in assumed if any(_dot(form, v) for v in vectors) for s in statements}
        scopes = tuple(STREAM if any(_dot(form, v) for form in stream_forms) else
                       LAYER if streams and all(p in in_block for p, x in v.items() if x) else None for v in vectors)
        found.append(Gauge(tuple(support), tuple(_integral(v) for v in vectors), scopes, tuple(stated)))
    return sorted(found, key=lambda g: g.params)


@dataclass(frozen=True)
class Placement:
    """Fixed multipliers (``sites``: op output -> (fixed, what a free one there derives)) whose difference the
    derivation carries in parameters' scales instead (``moved``: parameter -> its scale under the fixed multipliers
    over its scale under the derived ones, init and per-step change alike), an exact rescaling of the loss resting on
    ``stated``. Tensors returned beside the loss input that it rescales: ``returned``."""
    sites: dict[str, tuple[Mono, Mono]]
    moved: dict[str, Mono]
    returned: dict[str, Mono]
    stated: tuple[Stated, ...]


def placements(derivation, optimizer, ignored: Iterable[str] = ()) -> list[Placement]:
    """Where ``derivation`` (`derive_for` under ``optimizer``) carries fixed multipliers' scale in parameters' rules:
    its graph again with every fixed multiplier of a whole output freed (`Primitive.output_factor`), but those on a
    parameter's first use (there it duplicates the parameter's own scale; a later use is a tied one), derived again; one
    `Placement` per component of the loss's rescalings (the multipliers, fixed and free, as coordinates) the two
    derivations differ along. A difference that is no rescaling, or moves a read out of its regime
    (`Derivation.regimes`: a rescaling resting on a norm's eps dominance while the norm's input vanishes), is no
    placement: the fixed multipliers change the parameterization."""
    from .solve import derive_for
    graph = derivation.graph
    owners = {}         # a parameter's first use, whose multiplier its own scale duplicates
    for op in graph.ops:
        if op.param is not None:
            owners.setdefault(op.param.name, id(op))
    sites = [op for op in graph.ops if op.has_factor and not op.is_free_scale and of(op).output_factor
             and (op.param is None or owners[op.param.name] != id(op))]
    if not sites:
        return []
    fixed = {op.output.name: op.factor for op in sites}
    freed = copy.deepcopy(graph)
    for op in freed.ops:
        if op.output.name in fixed:
            op.attrs.update(factor=None, free_axes=None)
    free = derive_for(freed, optimizer, derivation.assumptions)
    if _vanishing(derivation) != _vanishing(free):
        return []               # a read changes regime: the rules differ beyond a rescaling
    multipliers = {**fixed, **derivation.factors}
    coordinates = [op for op in graph.ops if op.output.name in multipliers]
    if any(multipliers[op.output.name] != free.factors[op.output.name] and not of(op).output_factor
           for op in coordinates):
        return []               # a derived multiplier inside an op moves: not a coordinate of the sweep
    difference = {(FACTOR, name): factor - free.factors[name] for name, factor in multipliers.items()}
    for name, r in derivation.params.items():
        other = free.params[name]
        if (r.sigma is None) != (other.sigma is None) or (r.mu is None) != (other.mu is None):
            return []
        shifts = {a - b for a, b in ((r.sigma, other.sigma), (r.mu, other.mu)) if a is not None}
        if len(shifts) > 1 or not all(isinstance(m, Mono) for m in shifts):
            return []           # init and change move apart, or by an envelope: not a rescaling
        difference[name] = shifts.pop() if shifts else ONE
    names, constraints, forms, assumed = _sweep(graph, optimizer, [op for op in coordinates if of(op).output_factor])
    reduced, ignored = _projected(graph, names, constraints, ignored)
    difference = {key: m for key, m in difference.items() if m != ONE and key not in ignored}
    axes = sorted({axis for m in difference.values() for axis in m.axes})
    for axis in axes:
        row = [difference.get(key, ONE).get(axis) for key in names]
        if len(rref(reduced + [row], len(names))[1]) > len(reduced):
            return []           # not in the span of the loss's rescalings
    found = []
    for rows in _components(reduced):
        support = {key for j, key in enumerate(names) if any(row[j] for row in rows)}
        moved = {key: m for key, m in difference.items() if key in support}
        moved_sites = {key[1]: (fixed[key[1]], free.factors[key[1]]) for key in moved
                       if isinstance(key, tuple) and key[1] in fixed}
        if not moved_sites:
            continue
        scale = {axis: {key: m.get(axis) for key, m in moved.items()} for axis in axes}

        def rescaled(form: Form) -> Mono:
            return Mono.from_dict({axis: sum((c * scale[axis].get(key, 0) for key, c in form.items()), Fraction(0))
                                   for axis in axes})

        returned = {t.name: rescaled(forms[t.name]) for t in graph.return_inputs if t not in graph.loss_inputs}
        stated = dict.fromkeys(s for statements, form in assumed if rescaled(form) != ONE for s in statements)
        found.append(Placement(moved_sites, {key: m for key, m in moved.items() if isinstance(key, str)},
                               {name: m for name, m in returned.items() if m != ONE}, tuple(stated)))
    return found


def _vanishing(derivation) -> set:
    """The reads (`Derivation.regimes`) that vanish on some ray."""
    return {(read.op, read.tensor, read.what, read.ratio) for read, ray in derivation.regimes().items()
            if ray not in (None, "unknown")}


FACTOR = "factor"       # a multiplier's coordinate: (FACTOR, its op's output)


def _sweep(graph: Graph, optimizer, sites=()) -> tuple[list, list[Form], dict[str, Form], list]:
    """The forward sweep: the coordinates (parameters by first use, then the fixed multipliers of ``sites`` as
    (FACTOR, output)), the constraints on them, each tensor's form, and what the rules rest on, by slot form."""
    from .param_geometry import param_geometry
    names = list(dict.fromkeys(op.param.name for op in graph.ops if op.param is not None))    # by first use
    names += [(FACTOR, op.output.name) for op in sites]
    multiplied = {id(op) for op in sites}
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
        if id(op) in multiplied:        # the multiplier scales the whole output (`Primitive.output_factor`)
            forms[op.output.name][FACTOR, op.output.name] = Fraction(1)
        assumed += [(statements, slots[s]) for s, statements in rule.stated.items()]
    from .roles import blocks
    constraints += [forms[t.name] for t in graph.loss_inputs]
    constraints += [_combine({0: 1, 1: -1}, {0: forms[b.stream.name], 1: forms[b.output.name]})
                    for b in blocks(graph).values()]
    return names, constraints, forms, assumed


def _projected(graph: Graph, names: list, constraints: list[Form], ignored: Iterable[str]) -> tuple[list, set[str]]:
    """The reduced basis of the constraints' kernel with the parameters the loss ignores (`onset.invariant_params`,
    and ``ignored``) projected out (any value of theirs keeps a direction exact), and those parameters."""
    from .onset import invariant_params
    basis = kernel([[form.get(p, Fraction(0)) for p in names] for form in constraints if form], len(names))
    ignored = set(ignored) | invariant_params(graph)
    reduced, pivots = rref([[0 if p in ignored else x for p, x in zip(names, v)] for v in basis], len(names))
    return reduced[:len(pivots)], ignored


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
