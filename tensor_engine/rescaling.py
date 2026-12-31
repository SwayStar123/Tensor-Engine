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
ignores at every sign-keeping value (`onset.invariant_params` finite and exact: not under a norm's eps premise or
floored norm; and ``ignored``) are projected out: any such value keeps a direction exact (a locally constant one, e.g.
a top-1 router, is not: a finite move can re-select).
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
from itertools import product
from math import gcd, lcm, prod
from typing import Iterable, Mapping

from .assumptions import ParamIssue, Stated
from .exponents import ONE, Mono, is_mono
from .graph import Graph, Op, Tensor
from .lp import rref
from .onset import invariant_params
from .param_geometry import param_geometry
from .parameterization import parameterize
from .primitives import of
from .primitives.base import PARAM
from .roles import blocks
from .sde import Undetermined
from .errors import CertificateValidationError, DerivationError
from .solve import Unbounded, derive_for

Form = dict[str, Fraction]          # a log-scale: parameter -> coefficient of its log-factor
LAYER, STREAM = "layer", "stream"   # a direction's scope (`Gauge.scopes`)
MAX_HELD_COMBINATIONS = 16          # most held-use choices over tied parameters `placements` tries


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


def scale_invariant(graph: Graph, optimizer) -> set[str]:
    """The parameters the loss is exactly invariant under scaling alone, at every value (an exact one-parameter
    gauge: no stated reading, e.g. an eps-free norm of a linear map of it), in each copy: a direction that moves no
    stream holds in each layer's copy on its own (`LAYER`) or the parameter is one tensor. Each copy's gradient is
    orthogonal to it."""
    return {g.params[0] for g in gauges(graph, optimizer)
            if len(g.params) == 1 and not g.stated and STREAM not in g.scopes}


def absorbed(graph: Graph, constants: Mapping[tuple[Op, int], float]) -> dict[tuple[Op, int], Fraction]:
    """Constants on op outputs, (op, layer) -> c, moved exactly into parameter uses' multipliers by the ops' rules
    (`Primitive.rescaling`): an op of degree one in its own free parameter takes c there; otherwise each reader's free
    slot of degree k passes c^k on, into the reader's parameter where it takes it, else onto its output. Carried as
    exact rationals (`Fraction(c)`: the float's binary value), so a product is 1 only where it is exactly. The loss as a
    function of the stored parameters is unchanged, so are its gradients and every step. Refused where no exact move
    exists: a tied or pinned slot, a non-integer degree, one resting on a premise, a returned or loss tensor, a reader
    in another block."""
    in_block = {op: stream for stream, block in blocks(graph).items() for op in block.ops}
    observed = set(graph.loss_inputs) | set(graph.return_inputs)
    out: dict[tuple[Op, int], Fraction] = {}
    carried: dict[tuple[Tensor, int], Fraction] = {}     # an output carrying a constant on to its readers

    def place(op: Op, layer: int, c: Fraction) -> None:
        rule = of(op).rescaling(op)
        if PARAM in rule.homogeneous and not rule.stated.get(PARAM):
            out[op, layer] = out.get((op, layer), 1) * c
        elif op.output in observed:
            raise DerivationError(f"{op.output.name}: a constant on a returned or loss tensor has no parameter to move "
                                  "into")
        else:
            carried[op.output, layer] = carried.get((op.output, layer), 1) * c

    for (op, layer), c in constants.items():
        place(op, layer, Fraction(c))
    for op in graph.ops:
        for layer in sorted({layer for t, layer in carried if t in op.inputs}):
            rule, c = of(op).rescaling(op), Fraction(1)
            for slot, t in enumerate(op.inputs):
                if (t, layer) not in carried:
                    continue
                if in_block.get(op) != in_block.get(t.producer):
                    raise DerivationError(f"{op.output.name} reads {t.name}'s constant from another block")
                if slot not in rule.degrees or any(tie.get(slot) for tie in rule.ties):
                    raise DerivationError(f"{op.output.name}: its rescaling rule ties or pins the slot reading "
                                          f"{t.name}, so {t.name}'s constant does not move exactly")
                if rule.stated.get(slot):
                    raise DerivationError(f"{op.output.name}: moving {t.name}'s constant through it rests on "
                                          f"{rule.stated[slot][0].name}")
                if rule.degrees[slot].denominator != 1:
                    raise DerivationError(f"{op.output.name}: the slot reading {t.name} has degree "
                                          f"{rule.degrees[slot]}, whose power of a constant is not rational")
                c *= carried[t, layer] ** rule.degrees[slot]
            if c != 1:
                place(op, layer, c)
    return out


@dataclass(frozen=True)
class Rescalings:
    """The loss's exact rescalings of ``graph`` (`gauges`' span, fixed-radius manifolds aside: the derivation's LP does
    not see them), to test a move of each parameter by its scale (``moved``)."""
    names: list[str | tuple[str, str]]     # the coordinates (`_sweep`): parameters, and multipliers as (FACTOR, op)
    reduced: list[list[Fraction]]
    projected_out: set[str]
    stream_forms: list[Form]
    assumed: list[tuple[tuple[Stated, ...], Form]]     # what a rule rests on where this slot form is rescaled

    @staticmethod
    def of(graph: Graph) -> "Rescalings":
        names, constraints, forms, assumed = _sweep(graph, None)
        reduced, projected_out = _projected(graph, names, constraints, ())
        return Rescalings(names, reduced, projected_out, [forms[b.stream.name] for b in blocks(graph).values()],
                          assumed)

    def exact(self, moved: Mapping[str, Mono]) -> bool:
        """Whether the move leaves the loss exactly invariant along every axis: `spanned`, resting on nothing."""
        return self.spanned(moved) and not self.rests_on(moved)

    def spanned(self, moved: Mapping[str, Mono]) -> bool:
        """Whether the move lies in the rescalings' span along every axis: invariance under what `rests_on` gives."""
        return all(_spanned(self.reduced, [Fraction(0) if p in self.projected_out else moved.get(p, ONE).get(axis)
                                           for p in self.names]) for axis in _axes(moved))

    def moves_stream(self, moved: Mapping[str, Mono]) -> bool:
        """Whether the move rescales a residual stream (a `STREAM` direction)."""
        return any(_dot(form, {p: moved.get(p, ONE).get(axis) for p in form}) for form in self.stream_forms
                   for axis in _axes(moved))

    def rests_on(self, moved: Mapping[str, Mono]) -> tuple[Stated, ...]:
        """What the ops' rescaling identities rest on where the move rescales their slots (none: exact)."""
        return tuple(dict.fromkeys(s for statements, form in self.assumed for axis in _axes(moved)
                                   if _dot(form, {p: moved.get(p, ONE).get(axis) for p in form}) for s in statements))


def _axes(moved: Mapping[str, Mono]) -> set[str]:
    return {axis for m in moved.values() for axis in m.axes}


def _spanned(reduced: list[list[Fraction]], row: list[Fraction]) -> bool:
    """Whether ``row`` lies in the span of the ``reduced`` basis."""
    return len(rref(reduced + [row], len(row))[1]) == len(reduced)


@dataclass(frozen=True)
class Placement:
    """Fixed multipliers (``sites``: op output -> (fixed, what a free one there derives)) whose difference the
    derivation carries in parameters' rules instead (``moved``: parameter -> its scale under the fixed multipliers over
    its scale under the derived ones; its rules move with it), an exact rescaling of the loss resting on ``stated``.
    Tensors returned beside the loss input that it rescales: ``returned``."""
    sites: dict[str, tuple[Mono, Mono]]
    moved: dict[str, Mono]
    returned: dict[str, Mono]
    stated: tuple[Stated, ...]


@dataclass(frozen=True)
class Placed:
    """What `placements` finds: its placements, and the `NoPlacement`s of the held-use choices it could not decide."""
    placements: tuple[Placement, ...]
    undecided: tuple["NoPlacement", ...] = ()


@dataclass(frozen=True)
class NoPlacement:
    """Why `placements` finds none: ``decided``, the fixed multipliers change the parameterization (``reason``: how);
    else the analysis cannot tell (``reason``: what it cannot model)."""
    reason: str
    decided: bool


def placements(derivation, optimizer, ignored: Iterable[str] = ()) -> Placed | NoPlacement:
    """One `Placement` per component of the loss's rescalings (multipliers as coordinates) along which ``derivation``
    (`derive_for` under ``optimizer``) differs from its graph re-derived with its own arguments and every fixed
    whole-output multiplier (`Primitive.output_factor`) freed, except on a parameter's single use (there multiplier and
    scale trade: the parameterization's own gauge). A tied parameter whose uses all carry multipliers keeps one fixed,
    each in turn, its difference moved onto its uses; the choices that find placements must agree (`Placed.undecided`:
    those the analysis could not decide). A freed graph the solve leaves unbounded finds none, and one the engine
    refuses (`DerivationError`), an unsettled derivation on either side or more than `MAX_HELD_COMBINATIONS`
    held-use choices are undecided. A failed certificate is an error, not a refusal."""
    try:
        derivation._require_comparison_point()
    except DerivationError as error:
        return NoPlacement(str(error), False)
    graph = derivation.graph
    ops = graph.canonical_ops()
    uses: dict[str, list[Op]] = {}
    for op in ops:
        if op.param is not None:
            uses.setdefault(op.param.name, []).append(op)
    sites = [op for op in ops if op.has_factor and not op.is_free_scale and of(op).output_factor(op)
             and (op.param is None or len(uses[op.param.name]) > 1)]
    if not sites:
        return Placed(())
    fixed = {op.output.name: op.factor for op in sites}
    traded = {name: [op.output.name for op in ops] for name, ops in uses.items()
              if any(op.output.name in fixed for op in ops)
              and all(op.output.name in fixed or op.is_free_scale for op in ops)}
    choices = [[o for o in outputs if o in fixed] for outputs in traded.values()]
    count = prod(len(c) for c in choices)
    if count > MAX_HELD_COMBINATIONS:
        return NoPlacement(f"{count} choices of the held use of the tied parameters exceed {MAX_HELD_COMBINATIONS}",
                           False)
    outcomes = [_placed(derivation, optimizer, fixed, traded, set(kept), ignored) for kept in product(*choices)]
    found = [outcome for outcome in outcomes if not isinstance(outcome, NoPlacement)]
    if found:
        return Placed(tuple(found[0]), tuple(o for o in outcomes if isinstance(o, NoPlacement) and not o.decided)
                      ) if all(f == found[0] for f in found) else NoPlacement(
            "holding different uses of a tied parameter fixed finds different placements", False)
    return next((outcome for outcome in outcomes if not outcome.decided), outcomes[0])


def _placed(derivation, optimizer, fixed: dict[str, Mono], traded: dict[str, list[str]], kept: set[str],
            ignored: Iterable[str]) -> list[Placement] | NoPlacement:
    """`placements` with the multipliers of ``fixed`` but ``kept`` freed."""
    freed = copy.deepcopy(derivation.graph)
    for op in freed.ops:
        if op.output.name in fixed and op.output.name not in kept:
            op.attrs.update(factor=None, free_axes=None)
    try:
        free = derive_for(freed, optimizer, derivation.assumptions, *derivation.derived_with)
        free._require_comparison_point()    # no factors or regimes on an excluded graph or a last iterate
    except CertificateValidationError:
        raise
    except Unbounded as error:      # with these uses held, a multiplier trades with a scale: no parameterization
        return NoPlacement(f"holding {sorted(kept)} fixed: {error}", True)
    except DerivationError as error:
        return NoPlacement(f"holding {sorted(kept)} fixed, the freed graph is not derived: {error}", False)
    derived = {name: fixed[name] if name in kept else free.factors[name] for name in fixed}
    difference = _difference(derivation, free, optimizer, fixed, derived)
    if isinstance(difference, NoPlacement):
        return difference
    for name, outputs in traded.items():
        shift, difference[name] = difference[name], ONE
        for output in outputs:
            difference[FACTOR, output] += shift
            derived[output] = {**fixed, **derivation.factors}[output] - difference[FACTOR, output]
    return _report(derivation, fixed, derived, difference, ignored)


def _difference(derivation, free, optimizer, fixed: dict[str, Mono], derived: dict[str, Mono]) -> dict | NoPlacement:
    """Each coordinate's scale under the fixed multipliers over its scale under the derived ones (parameters, and
    multipliers as (FACTOR, output)), checked to move each parameter's init, change and rules together, and to leave
    every regime the derivation reports alone."""
    regime = _regime(free)
    moved = [what for what, values in _regime(derivation).items() if values != regime[what]]
    if moved:
        return NoPlacement(f"the {', '.join(moved)} differ", True)
    derived = {**derived, **{name: free.factors[name] for name in derivation.factors}}
    multipliers = {**fixed, **derivation.factors}
    for op in derivation.graph.ops:
        name = op.output.name
        if name in multipliers and multipliers[name] != derived[name] and not of(op).output_factor(op):
            return NoPlacement(f"the derived multiplier of {op.kind} {name!r} moves inside the op, which the sweep "
                               "does not model (`Primitive.output_factor`)", False)
    difference = {(FACTOR, name): factor - derived[name] for name, factor in multipliers.items()}
    rules, free_rules = parameterize(derivation, optimizer), parameterize(free, optimizer)
    refused = [(n, r.refused[0]) for found in (rules, free_rules) for n, r in found.items() if r.refused]
    if refused:
        return NoPlacement(f"{refused[0][0]}: its coefficients are not derived: {refused[0][1]}", False)
    for name, r in derivation.params.items():
        other = free.params[name]
        if (r.sigma is None) != (other.sigma is None) or (r.mu is None) != (other.mu is None):
            return NoPlacement(f"{name}: zero init or frozen in one derivation only", True)
        shifts = {a - b for a, b in ((r.sigma, other.sigma), (r.mu, other.mu)) if a is not None}
        if len(shifts) > 1 or not all(is_mono(m) for m in shifts):
            return NoPlacement(f"{name}: its init and change move apart", True)
        difference[name] = shifts.pop() if shifts else ONE
        moved = moved_rule(free_rules[name], difference[name], optimizer, r)
        unmoved = [field for field, value in moved.items() if getattr(rules[name], field) != value]
        if unmoved:
            return NoPlacement(f"{name}: its {', '.join(unmoved)} do not move with its scale", True)
    return difference


def moved_rule(rule, m: Mono, optimizer, r) -> dict:
    """``rule``'s coefficients for the parameter rescaled by ``m`` under ``optimizer``'s own step: the gradient moves by
    m^-1, so a step ~ g^e (`Optimizer.noise_powers`) moves by m^-e, and by m^w more for a step ~ |W|^w (its executed
    record's weight grade: a weight-relative or normalised sphere step); the lr makes up the rest to move the step by
    m, the damping (added to a quantity ~ g^p) moves by m^-p, and the coupled weight decay keeps lr * wd."""
    degree, damping = optimizer.noise_powers(r.param, r.geometry)
    (weight,) = {grade.weight for grade in optimizer.records_for(r.param, r.geometry)[0].grades}
    lr = m * (1 + degree - weight)

    def times(value, factor):
        return value if value is None or isinstance(value, Undetermined) else value + factor

    return {"multiplier": rule.multiplier, "init_std": times(rule.init_std, m), "lr": times(rule.lr, lr),
            "eps": times(rule.eps, ONE if damping is None else -m * damping),
            "weight_decay": times(rule.weight_decay, -lr), "one_minus_beta1": rule.one_minus_beta1,
            "one_minus_beta2": rule.one_minus_beta2}


def _report(derivation, fixed: dict[str, Mono], derived: dict[str, Mono], difference: dict,
            ignored: Iterable[str]) -> list[Placement] | NoPlacement:
    """The difference's components along the loss's rescalings, each moving a fixed multiplier, as `Placement`s. A
    fixed radius pins no scale here: it is its init's, which a placement moves with its rules (`moved_rule`)."""
    graph = derivation.graph
    coordinates = [op for op in graph.canonical_ops()
                   if (FACTOR, op.output.name) in difference and of(op).output_factor(op)]
    names, constraints, forms, assumed = _sweep(graph, None, coordinates)
    reduced, projected_out = _projected(graph, names, constraints, ignored)
    difference = {key: m for key, m in difference.items() if m != ONE and key not in projected_out}
    axes = sorted({axis for m in difference.values() for axis in m.axes})
    for axis in axes:
        if not _spanned(reduced, [difference.get(key, ONE).get(axis) for key in names]):
            return NoPlacement(f"the derivations differ along {axis} by no rescaling of the loss", True)
    found = []
    for rows in _components(reduced):
        support = {key for j, key in enumerate(names) if any(row[j] for row in rows)}
        moved = {key: m for key, m in difference.items() if key in support}
        sites = {key[1]: (fixed[key[1]], derived[key[1]]) for key in moved
                 if isinstance(key, tuple) and key[1] in fixed}
        if not sites:
            continue
        scale = {axis: {key: m.get(axis) for key, m in moved.items()} for axis in axes}

        def rescaled(form: Form) -> Mono:
            return Mono.from_dict({axis: sum((c * scale[axis].get(key, 0) for key, c in form.items()), Fraction(0))
                                   for axis in axes})

        returned = {t.name: rescaled(forms[t.name]) for t in graph.return_inputs if t not in graph.loss_inputs}
        stated = dict.fromkeys(s for statements, form in assumed if rescaled(form) != ONE for s in statements)
        found.append(Placement(sites, {key: m for key, m in moved.items() if isinstance(key, str)},
                               {name: m for name, m in returned.items() if m != ONE}, tuple(stated)))
    return found


def _regime(derivation) -> dict[str, set]:
    """What the derivation reports beyond its scales: the reads vanishing on some ray (`Derivation.regimes`), its
    issues, eps crossovers (`Derivation.eps_crossovers`) and own-row notes, the tensors that do not learn and the
    desiderata conflicts' rays."""
    return {"vanishing reads": {(read.op, read.tensor, read.what, read.ratio)
                                for read, ray in derivation.regimes().items() if ray not in (None, "unknown")},
            # a typed issue by its type and parameters (its text carries exponents a rescaling moves); others by text
            "issues": {(type(i), i.params) if isinstance(i, ParamIssue) else i for i in derivation.issues},
            "eps crossovers": derivation.eps_crossovers(),
            "own-row notes": set(derivation.assumed),
            "lazy tensors": set(derivation.lazy()),
            "desiderata conflicts": set(derivation.desiderata_conflicts)}


FACTOR = "factor"       # a multiplier's coordinate: (FACTOR, its op's output)


def _sweep(graph: Graph, optimizer, sites=()) -> tuple[list, list[Form], dict[str, Form], list]:
    """The forward sweep: the coordinates (parameters by first use, then the fixed multipliers of ``sites`` as
    (FACTOR, output)), the constraints on them, each tensor's form, and what the rules rest on, by slot form.
    ``optimizer`` None: no parameter is kept on a manifold."""
    names = list(dict.fromkeys(op.param.name for op in graph.canonical_ops() if op.param is not None))  # by first use
    names += [(FACTOR, op.output.name) for op in sites]
    multiplied = {id(op) for op in sites}
    geometry = param_geometry(graph)
    manifolds = {p: None if optimizer is None else optimizer.manifold_for(prm, geometry[p])
                 for p, prm in graph.params.items()}
    # frozen only: an untrained parameter is pinned already (used detached) or projected out (ignored, invariant)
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
    constraints += [forms[t.name] for t in graph.loss_inputs]
    constraints += [_combine({0: 1, 1: -1}, {0: forms[b.stream.name], 1: forms[b.output.name]})
                    for b in blocks(graph).values()]
    return names, constraints, forms, assumed


def _projected(graph: Graph, names: list, constraints: list[Form], ignored: Iterable[str]) -> tuple[list, set[str]]:
    """The reduced basis of the constraints' kernel with the parameters the loss ignores at every sign-keeping value
    (`onset.invariant_params` finite and exact, and ``ignored``) projected out (any such value keeps a direction
    exact), and those parameters. A constraint on them alone is dropped: an ignored parameter's pin (it is untrained)
    would pin what it is tied to."""
    projected_out = set(ignored) | invariant_params(graph, finite=True, exact=True)
    basis = kernel([[form.get(p, Fraction(0)) for p in names] for form in constraints
                    if form and not set(form) <= projected_out], len(names))
    reduced, pivots = rref([[0 if p in projected_out else x for p, x in zip(names, v)] for v in basis], len(names))
    return reduced[:len(pivots)], projected_out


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
    """Whether the op reads its parameter detached or through a value-changing map (`Op.value_mapped`)."""
    return bool(op.attrs.get("parameter_detached")) or op.value_mapped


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
