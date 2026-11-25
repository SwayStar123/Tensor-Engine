"""Each disjoint row slice of a parameter's output (a fused q, k, v projection) held to the maximality it would have as
its own parameter (`check`), and one step over the slices moving each by its transform's `calculus.RowBlocks` share
(`row_block_steps`)."""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial

from . import lineage, solve
from .assumptions import (EXACT_CANCELLATION, LOSS_INVARIANT_PARAMETER_BEYOND_SAMPLE, Assumptions, Check,
                          GradientScale, NotDerived, NotMaximal, Stated, entry_name, held, name_fields, with_held,
                          Unverifiable)
from .calculus import ManifoldPer, RowBlocks
from .exponents import ONE, Envelope, Mono, Scale, is_mono, mono_max
from .graph import Graph, Op, Tensor
from .lineage import whole
from .newton_schulz import ROW_BLOCK_SATURATION
from .primitives import of
from .provenance import ReadRegimes, backward_regimes_at, init_provenance, scoped, zero_set


@dataclass(frozen=True)
class Part:
    param: str      # the parameter it is a part of
    reader: str     # the slice reading its rows


@dataclass(frozen=True)
class Sliced:
    param: str
    root: int                   # index in the graph's ops of its use
    reason: str | None = None   # why it cannot be split (None: it can)


@dataclass(frozen=True)
class Copies:
    """Each split name's copies, parameters' and tensors' apart (a parameter may share a tensor's name)."""
    params: dict[str, list[str]] = field(default_factory=dict)
    tensors: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class Slices:
    """A graph's sliced parameters (`sliced`) and the split graph of the splittable ones (`split`; None: none)."""
    found: list[Sliced]
    graph: Graph | None = None
    parts: dict[str, Part] = field(default_factory=dict)
    copies: Copies = field(default_factory=Copies)


def slices_of(graph: Graph) -> Slices:
    found = sliced(graph)
    splittable = [s for s in found if s.reason is None]
    return Slices(found, *split(graph, splittable)) if splittable else Slices(found)


def check(d, slices: Slices | None = None, shifts: dict[str, dict[str, Scale]] | None = None
          ) -> tuple[list[NotMaximal | NotDerived], tuple[Stated, ...]]:
    """The issues of ``d``'s slices below their own maximum and the statement of the sliced parameters not checked.
    Unchecked is stated, not an issue: the rule stays maximal for its binding slice, only the others' bounds are
    unverified. ``shifts``: per parameter, each slice's update over its rule (`row_block_steps`; none: the rule)."""
    shifts = shifts or {}
    slices = slices or slices_of(d.graph)
    unchecked = [s for s in slices.found if s.reason is not None]
    stated = (Stated("slice maximality unchecked", "Each row slice of " + "; ".join(
        f"{s.param} ({s.reason})" for s in unchecked) + " is read as maximal under the parameter's one rule; "
        "only its binding slice is known to be.", unverifiable=Unverifiable.LIMIT),) if unchecked else ()
    try:
        below = below_maximum(d, slices.found, shifts, slices)
    except solve.Infeasible as error:
        names = tuple(dict.fromkeys(s.param for s in slices.found if s.reason is None))
        return [NotDerived(f"maximality check failed for the slices of {', '.join(names)}: {error}", names)], stated
    by_param: dict[str, list[str]] = {}
    for (part, kind, axis), (at, alone) in below.items():
        to = "without bound" if alone is None else f"to {axis}^{alone}"
        by_param.setdefault(part.param, []).append(
            f"the slice {part.reader} could raise its {'init' if kind == 'sigma' else 'update'} scale from "
            f"{axis}^{at} {to}")
    return [NotMaximal(f"{name}'s one rule binds only some of its row slices: {'; '.join(items)} (the rest held: "
                       f"what it would take as its own parameter){_moved(shifts.get(name))}", (name,),
                       f"split {name} into one parameter per slice (separate modules)")
            for name, items in by_param.items()], stated


def _moved(shift: dict[str, Scale] | None) -> str:
    if not shift:
        return ""
    return "; its one step moves " + ", ".join(f"{reader} by its rule times {delta}" for reader, delta in shift.items()
                                               if delta != ONE)


ROW_BLOCK_SPECTRA = Stated(
    "row-block spectra comparable",
    "A row-coupled step (Muon, Shampoo, SOAP, Newton-Schulz of Sign) over row slices whose gradients share one scale "
    "moves each at the parameter's rule: no slice's gradient (or its Sign) has a spectrum much narrower than the "
    "others', and under a relative row threshold (Balanced's tau) no slice's rows fall below it by a constant factor. "
    "Those are constants uniform along the scaling axes, which no finite build fixes (the Newton-Schulz band's finite "
    "part is `row_block_saturation`'s, where `row-block Newton-Schulz saturation` is stated).",
    unverifiable=Unverifiable.LIMIT)


GRADIENT_FREE_SLICE = Stated(
    "gradient-free slice",
    "A row slice of a fused parameter whose gradient is identically zero (stop-gradient, unread) takes no update: it "
    "is left out of the row-block comparison and its step moves none of its rows (weight decay, sized by its own rule, "
    "set aside: a whole-matrix retraction moving it violates this); the others' steps read their own slices.",
    check=Check("gradient_free_slice"))

LOSS_INVARIANT_SLICE = Stated(
    "loss-invariant slice",
    "A row slice of a fused parameter the loss is invariant to (`onset.invariances` on the split graph: a fused qkv "
    "bias's key slice, a shift of every score in a row, which the softmax removes) has a gradient zero up to rounding: "
    "its rows are derived dead (`Derivation.dead_rows`), outside the dense-support premise and the row-block "
    "comparison; its step is its rounding residue's, which moves no output (`exact cancellation` under a step not "
    "linear in the gradient). Checked at init: no entry of its rows' loss gradient is witnessed above its rounding.",
    check=Check("loss_invariant_slice"), remainder=LOSS_INVARIANT_PARAMETER_BEYOND_SAMPLE)


@dataclass
class RowBlockSteps:
    """What one step over each trained sliced parameter's row slices does (`row_block_steps`)."""
    # parameter -> slice -> its update over the rule (moved slices only)
    shifts: dict[str, dict[str, Scale]] = field(default_factory=dict)
    # parameter -> its smallest slice's gradient, at or above its eps size (`solve.size_eps` lowers it further)
    eps_gradients: dict[str, Mono | Envelope] = field(default_factory=dict)
    issues: list[NotDerived] = field(default_factory=list)      # the steps not derived, or moving a slice above its rule
    stated: tuple[Stated, ...] = ()
    param_stated: dict[str, tuple[Stated, ...]] = field(default_factory=dict)   # the statements each rests on


def row_block_steps(d, optimizer, slices: Slices | None = None) -> RowBlockSteps:
    """Each trained sliced parameter's one step over its row slices: its transform's `RowBlocks` share at the slices' own
    gradients. A damped own-row step's eps tracks the smallest slice's gradient, so damps none."""
    slices = slices or slices_of(d.graph)
    trained = [s for s in slices.found if d.params[s.param].mu is not None]
    steps_of = {s.param: optimizer.transform_for(d.params[s.param].param, d.params[s.param].geometry) for s in trained}
    coupled = [s for s in trained if not _scale_free(optimizer, d.params[s.param], steps_of[s.param])]
    # a step whose share reads the slices' gradients, which an unsplit parameter's slices do not give
    unchecked = [s for s in coupled if s.reason is not None]
    steps = RowBlockSteps()
    if unchecked:
        statement = Stated("row-block step unchecked", "The one step of " + "; ".join(
            f"{s.param} ({s.reason})" for s in unchecked) + " is read as moving each of its row slices at the "
            "parameter's rule, which holds when their gradients have one scale: an exponent along the scaling axes, "
            "which no finite build fixes (and its slices are not located to be read).", unverifiable=Unverifiable.LIMIT)
        _state(steps, statement, [s.param for s in unchecked])
    for name, relied in gradient_free_parts(slices).items():
        if (r := d.params.get(slices.parts[name].param)) is None or r.mu is None:
            continue
        cancels = () if relied is None or optimizer.gradient_linear(r.param, r.geometry) else (EXACT_CANCELLATION,)
        for statement in (GRADIENT_FREE_SLICE,) if relied is None else (LOSS_INVARIANT_SLICE, *relied, *cancels):
            _state(steps, statement, [r.param.name])
    shared = [s.param for s in trained if steps_of[s.param].row_blocks is RowBlocks.EQUAL] + [
        s.param for s in coupled if steps_of[s.param].row_blocks not in (RowBlocks.OWN, RowBlocks.POOLED)]
    for name, by_reader in _slice_gradients(d, optimizer, slices, {s.param for s in coupled if s.reason is None}, steps):
        r, transform = d.params[name], steps_of[name]
        share = transform.row_blocks
        gradients = [g for g, _ in by_reader.values()]
        if len(set(gradients)) == 1:
            continue
        # an envelope's order on every ray is exact (`Scale.le`), so the smallest and largest are read off it
        smallest = next((g for g in gradients if all(g.le(h) for h in gradients)), None)
        largest = next((g for g in gradients if all(h.le(g) for h in gradients)), None)
        fan_in, fan_out = r.geometry.read_fan_in, r.param.fan_out
        undamped = transform.eps(ONE, ONE, ONE) is None
        manifold = optimizer.manifold_for(r.param, r.geometry)
        if _whole_matrix(manifold):
            why = "its manifold's retraction couples them (not declared)"
        elif share is RowBlocks.THRESHOLD:
            why = _threshold(fan_out, by_reader)
        elif share is RowBlocks.OWN and smallest is not None and _reads_no_scale(transform):
            # each slice's step reads its own statistic, damped by none at or below the smallest: at the rule
            if not undamped:
                steps.eps_gradients[name] = smallest
            continue
        elif share is RowBlocks.OWN and undamped and largest is not None:
            why = _accepted(steps, name, {reader: transform.entry(g, fan_in, rows) - transform.entry(largest, fan_in,
                                                                                                    fan_out)
                                          for reader, (g, rows) in by_reader.items()})
        elif share in (RowBlocks.OWN, RowBlocks.POOLED) and not all(is_mono(g) for g in gradients):
            why = "an envelope among them, not ordered on every ray or read by a share that needs plain exponents"
        elif share in (RowBlocks.OWN, RowBlocks.POOLED):
            g_fused = damped_at = _axiswise(max, *gradients)
            if share is RowBlocks.OWN and not undamped:
                damped_at = steps.eps_gradients[name] = _axiswise(min, *gradients)
            shift = _own_shifts(transform, g_fused, damped_at, fan_in, fan_out, by_reader)
            why = shift if isinstance(shift, str) else _accepted(steps, name, shift)
        elif share not in (RowBlocks.SPANNED, RowBlocks.SPANNED_BAND, RowBlocks.RATIO):
            why = "its transform declares no share (`RowBlocks`)"
        elif largest is None and not all(is_mono(g) for g in gradients):
            why = "an envelope among them, not ordered on every ray"
        else:
            why = _spanned(steps, name, transform, largest, r, by_reader, manifold)
        if why is None:
            if name in shared and share is not RowBlocks.THRESHOLD:     # `ROW_BLOCK_SPECTRA` covers its constants
                shared.remove(name)
            continue
        listed = ", ".join(f"{reader} {g}" for reader, (g, _) in by_reader.items())
        steps.issues.append(NotDerived(f"coefficients not derived: {name}'s one {transform.name} step over slices of "
                                       f"unequal gradients ({listed}): {why}", (name,)))
    if shared:
        _state(steps, ROW_BLOCK_SPECTRA, shared)
    return steps


def row_steps_for(d, optimizer):
    """``d`` with its sliced parameters' row-block steps under ``optimizer``: ``d`` where derived with an optimizer or
    where the steps move a slice, size an eps or are not derived (coefficients `derive_for` gives, `row_steps_mismatch`
    refuses); else a copy stating their premises, as `solve.eps_sized_for` sizes an optimizer-free derivation's eps."""
    if d.row_steps is not None:
        return d
    with scoped(zero_set(d)):
        steps = row_block_steps(d, optimizer)
    if steps.shifts or steps.eps_gradients or steps.issues:
        return d
    out = copy.copy(d)
    out.row_steps = optimizer, steps
    out.stated = d.stated + steps.stated
    out.param_stated = dict(d.param_stated)
    for name, items in steps.param_stated.items():
        out.param_stated[name] = out.param_stated.get(name, ()) + items
    solve.reported(out)
    return out


def row_steps_mismatch(d, optimizer) -> str | None:
    """Why rendering ``d`` under ``optimizer`` would differ from deriving with it (moves, eps, issues or premises); an
    optimizer-free derivation whose steps only add premises is rendered with them (`row_steps_for`)."""
    d = row_steps_for(d, optimizer)
    if d.row_steps is not None and d.row_steps[0] == optimizer:
        return None
    with scoped(zero_set(d)):
        steps = row_block_steps(d, optimizer)
    held = RowBlockSteps() if d.row_steps is None else d.row_steps[1]
    same = (steps.shifts, steps.eps_gradients, steps.issues) == (held.shifts, held.eps_gradients, held.issues)
    if same and _premises_kept(d, steps, held):
        return None
    by = "no optimizer" if d.row_steps is None else d.row_steps[0].name
    found = [f"{name} moves its slices {shift}" for name, shift in steps.shifts.items()]
    found += [f"{name}'s eps sized at {g}" for name, g in steps.eps_gradients.items()]
    found += list(steps.issues) + sorted({s.name for name, items in steps.param_stated.items() for s in items
                                          if s not in d.param_stated.get(name, ())})
    found += sorted({f"{by}'s {s.name}" for name, items in held.param_stated.items() for s in items
                     if s not in steps.param_stated.get(name, ())})
    return (f"derived with {by}, whose step over its sliced parameters' row slices is not {optimizer.name}'s"
            f"{': ' + '; '.join(found) if found else ''}")


def _premises_kept(d, steps: RowBlockSteps, held: RowBlockSteps) -> bool:
    """Whether rendering ``d`` under ``steps`` states exactly its premises: each already on ``d`` for its parameter,
    and none of ``held``'s left over (``d`` does not say which of them only ``held`` added)."""
    if not set(held.stated) <= set(steps.stated) <= set(d.stated):
        return False
    return all(set(held.param_stated.get(name, ())) <= set(steps.param_stated.get(name, ()))
               <= set(d.param_stated.get(name, ())) for name in {*steps.param_stated, *held.param_stated})


def _accepted(steps: RowBlockSteps, name: str, shift: dict[str, Scale]) -> str | None:
    """Records ``name``'s slice shifts if none moves a slice above its rule (None), else why not derived."""
    if not all(delta.le(ONE) for delta in shift.values()):
        return f"a slice moves above its rule{_moved(shift)}"
    if any(delta != ONE for delta in shift.values()):
        steps.shifts[name] = shift
    return None


def _state(steps: RowBlockSteps, statement: Stated, params: list[str]) -> None:
    steps.stated = tuple(dict.fromkeys(steps.stated + (statement,)))
    for name in dict.fromkeys(params):
        steps.param_stated[name] = tuple(dict.fromkeys(steps.param_stated.get(name, ()) + (statement,)))


def gradient_free_parts(slices: Slices) -> dict[str, tuple[Stated, ...] | None]:
    """Each trainable slice no gradient reaches on the split graph (`onset.gradient_free`, or unread): None where its
    zero is exact (unread, or cut: `onset.gradient_cut`), else what the loss's invariance to it rests on."""
    g = slices.graph
    if g is None:
        return {}
    from .onset import eps_dominated, gradient_cut, gradient_free, invariances, loss_read     # cycle: onset imports solve
    unread = set(g.params) - loss_read(g)
    free = [name for name in slices.parts if g.params[name].trainable and name in gradient_free(g) | unread]
    exact = unread | gradient_cut(g)
    reliance = invariances(g, dominated=eps_dominated(g)).reliance if set(free) - exact else {}
    return {name: None if name in exact else tuple(reliance.get(name, ())) for name in free}


def dead_rows(graph: Graph, slices: Slices) -> dict[str, tuple[tuple[Fraction, Fraction], ...]]:
    """Per parameter, the rows of its gradient-free slices (`gradient_free_parts`) as fractions of its rows (its out
    dims, row-major), where its root's lineage locates the slice's (`_rows`); a part whose rows are not its root's
    (another out dims) or not located is left out."""
    free = gradient_free_parts(slices)
    if not free:
        return {}
    read = init_provenance(graph).lineage
    roots = {s.param: graph.params[s.param].out_dims for s in slices.found if s.reason is None}
    found: dict[str, tuple] = {}
    for name in free:
        part = slices.parts[name]
        root = next(r for r in roots if f"{r}@{part.reader}" in slices.parts)
        rows = _rows(read[part.reader].get(root))
        if rows is not None and graph.params[part.param].out_dims == roots[root]:
            found[part.param] = found.get(part.param, ()) + (rows,)
    return found


def _rows(pieces) -> tuple[Fraction, Fraction] | None:
    """The rows of its source one own piece covering a slice reads, as a fraction of them: a contiguous block of its
    frame (partial on the leading axis only, `lineage.regrouped`'s); None if not one such piece."""
    if pieces is None or len(pieces) != 1:
        return None
    (p,) = pieces
    if not p.own or p.axes is not None or p.repeats or p.frame.gathered or p.region != whole(p.region):
        return None
    if not p.image or p.image[1:] != whole(p.frame.dims[1:]):
        return None
    (i0, i1), (b0, b1) = p.image[0], p.frame.block
    return b0 + i0 * (b1 - b0), b0 + i1 * (b1 - b0)


def _split_evaluation(d, slices: Slices, gradient_scale: GradientScale | None) -> solve.Derivation:
    """``d``'s point on the split graph, each name followed by its copies (at ``gradient_scale`` if given)."""
    return solve.evaluated_copy(d, slices.graph, _aliased(d.assumptions, slices.copies, originals=False), slices.copies,
                                gradient_scale)


def _by_slice(slices: Slices, at: solve.Derivation) -> dict[str, Mono | None]:
    """Each slice's gradient in ``at``; None where no gradient reaches it."""
    return {name: at.params[name].grad if name in at.params else None for name in slices.parts}


def slice_gradients(d, gradient_scale: GradientScale | None = None, slices: Slices | None = None):
    """Each sliced parameter's slices' gradients (`_by_slice`), and ``regimes(params)``: the backward regimes
    the slices of ``params`` rest on (`_split_regimes`)."""
    slices = slices or slices_of(d.graph)
    if slices.graph is None:
        return {}, None
    evaluated = _split_evaluation(d, slices, gradient_scale)
    found: dict[str, list[Mono | None]] = {}
    for name, grad in _by_slice(slices, evaluated).items():
        if (param := slices.parts[name].param) in d.params:
            found.setdefault(param, []).append(grad)
    return found, partial(_split_regimes, slices, evaluated)


def _split_regimes(slices: Slices, evaluated: solve.Derivation, params) -> ReadRegimes:
    """The backward regimes of the slices of ``params`` in the split evaluation ``evaluated``, each on its parameter."""
    owner = {name: part.param for name, part in slices.parts.items()}
    return backward_regimes_at(slices.graph, evaluated.assumptions, evaluated.scales,
                               evaluated.assumptions.gradient_scale, [n for n in owner if owner[n] in params], owner)


def slice_steps(d, optimizer, slices: Slices | None = None) -> dict[str, list[Mono]]:
    """Each sliced parameter's slices' gradients at every step of the undamped onset recurrence on the split graph
    (`onset.orders`, aligned and not), a step before a slice's onset left out. Refused (`solve.DerivationError`) where
    the split graph's evaluation or either recurrence is, or one is cut before its fixed point."""
    slices = slices or slices_of(d.graph)
    if slices.graph is None:
        return {}
    from .onset import orders       # cycle: onset imports solve, which imports this module
    at = solve.evaluated_copy(d, slices.graph, _aliased(d.assumptions, slices.copies, originals=False), slices.copies)
    run = orders(at, optimizer, damping=False)
    if not run.bracketed:
        raise solve.DerivationError("the split graph's onset recurrence: a bracket refused or cut early")
    found: dict[str, list[Mono]] = {}
    for name, part in slices.parts.items():
        if part.param in d.params:
            found.setdefault(part.param, []).extend(
                step[name] for step in (*run.grad, *run.lower.grad) if step.get(name) is not None)
    return found


def _slice_gradients(d, optimizer, slices: Slices, coupled: set[str], steps: RowBlockSteps):
    """(parameter, {slice: (its gradient, its rows)}) of the ``coupled`` split parameters, at ``d``'s point on the
    split graph, a slice without a gradient left out; a step sized by the run's largest gradient
    (`Optimizer.sized_by_peak`) reads each slice's largest, init or training scale. Refused (`solve.Unsettled`) where
    the split graph's evaluation does not settle."""
    if not coupled:
        return []
    peaked = {name for name in coupled if optimizer.sized_by_peak(d.params[name].param, d.params[name].geometry)}
    readings = [(_split_evaluation(d, slices, None), coupled)]
    if peaked and d.assumptions.gradient_scale is GradientScale.TRAINING:
        readings.append((_split_evaluation(d, slices, GradientScale.INIT), peaked))
    for evaluated, params in readings:      # each split evaluation read rests on its own backward regimes
        regimes = _split_regimes(slices, evaluated, params)
        steps.stated = regimes.added_to(steps.stated)
        steps.param_stated = regimes.merged(steps.param_stated)
    at = _by_slice(slices, readings[0][0])
    at_init = _by_slice(slices, readings[1][0]) if len(readings) > 1 else None
    roots = {s.param: d.graph.ops[s.root].output for s in slices.found if s.param in coupled}
    blocks: dict[str, dict[str, tuple[Mono, Mono]]] = {}
    for name, part in slices.parts.items():
        if part.param not in roots:         # not coupled, or a use split with its root's (a bias)
            continue
        if (grad := at[name]) is None:      # no gradient: no step (`GRADIENT_FREE_SLICE`)
            continue
        if at_init is not None and part.param in peaked:
            grad = grad if at_init[name] is None else grad.max(at_init[name])
        rows = d.params[part.param].param.fan_out + d.graph.tensors[part.reader].size - roots[part.param].size
        blocks.setdefault(part.param, {})[part.reader] = grad, rows
    return list(blocks.items())


def _axiswise(pick, *monos: Mono) -> Mono:
    """``pick`` (min or max) of ``monos`` axis by axis: the scale the per-axis solves read."""
    if not all(is_mono(m) for m in monos):
        raise TypeError(f"axis-wise {pick.__name__} of envelopes {monos}: compare them before (`row_block_steps`)")
    return Mono.from_dict({axis: pick(m.get(axis) for m in monos) for axis in set().union(*(m.axes for m in monos))})


def _own_shifts(transform, g_fused: Mono, damped_at: Mono, fan_in: Mono, fan_out: Mono,
                blocks: dict[str, tuple[Mono, Mono]]) -> dict[str, Mono] | str:
    """Per slice of an own-row or pooled step: its entries over the fused step's. The one damping eps, sized at the
    gradient ``damped_at``, damps a slice whose own statistic (or the pooled one) falls below it: below damping the
    step is g^d / eps (``below_damping_degree`` d), so the slice loses (d - entry's degree) / eps's degree of the
    deficit. ``entry`` is affine in the gradient's exponent, so the use's multiplier cancels from each ratio."""
    probe = Mono.of(gradient=1)
    fused = transform.entry(g_fused, fan_in, fan_out)
    eps = transform.eps(damped_at, fan_in, fan_out)
    # pooled: a column's mean square over every row (the heaviest rows'), so every slice's step divides by one
    # statistic and keeps its gradient ratio whatever eps does; eps only decides whether that statistic is damped
    if transform.row_blocks is RowBlocks.POOLED:
        root = (_axiswise(max, *(g * 2 + rows for g, rows in blocks.values())) - fan_out) / 2
        statistic = {reader: transform.eps(root, ONE, ONE) for reader in blocks}
        base = {reader: g - root - fused for reader, (g, _) in blocks.items()}      # g / sqrt(V), degree 0
    else:
        statistic = {reader: transform.eps(g, fan_in, rows) for reader, (g, rows) in blocks.items()}
        base = {reader: transform.entry(g, fan_in, rows) - fused for reader, (g, rows) in blocks.items()}
    if eps is None:
        return base
    degree = transform.eps(probe, ONE, ONE).get("gradient")
    if not degree:
        return "its damping does not scale with the gradient (not derived)"
    power = (transform.below_damping_degree() - transform.entry(probe, ONE, ONE).get("gradient")) / degree
    return {reader: base[reader] - _axiswise(max, eps - statistic[reader], ONE) * power for reader in blocks}


def _threshold(fan_out: Mono, blocks: dict[str, tuple[Scale, Mono]]) -> str | None:
    """Report slices that fall a power below the mean row RMS on some ray."""
    if any(rows != fan_out for _, rows in blocks.values()):
        return "slices' row counts scale unlike the fused rows (not derived)"
    mean = mono_max(g + rows for g, rows in blocks.values()) - fan_out
    dropped = [reader for reader, (g, _) in blocks.items() if not mean.le(g)]
    if not dropped:
        return None
    verb = "takes" if len(dropped) == 1 else "take"
    return (f"{', '.join(dropped)} {verb} no step in the limit where the gradient is below the mean row RMS "
            "(zeroed by the relative row threshold tau)")


def _spanned(steps: RowBlockSteps, name: str, transform, g_fused: Scale | None, r,
             blocks: dict[str, tuple[Scale, Mono]], manifold) -> str | None:
    """Read a spectral share at its declared endpoint, or report its bracket."""
    weight = {reader: g * 2 + rows for reader, (g, rows) in blocks.items()}
    top = [reader for reader, w in weight.items() if all(v.le(w) for v in weight.values())]
    if g_fused is None or not top or len({blocks[reader] for reader in top}) > 1:
        return "no one slice is the largest in G^T G along every axis"
    fan_in, (g_top, rows) = r.geometry.read_fan_in, blocks[top[0]]
    if not is_mono(g_top):              # its ratios subtract its exponent from the others' envelopes
        return f"the largest's gradient {g_top} is an envelope (not derived)"
    fan_out = r.param.fan_out
    fused, lead = transform.entry(g_fused, fan_in, fan_out), transform.entry(g_top, fan_in, rows)
    lower = {reader: lead + g - g_top - fused for reader, (g, _) in blocks.items()}
    # Proportional rows keep zero padding from changing the Frobenius ratios.
    can_derive = manifold is None and all(n == fan_out for _, n in blocks.values())
    if can_derive and transform.row_blocks is RowBlocks.RATIO:
        return _accepted(steps, name, lower)
    upper = {reader: transform.entry(g, fan_in, n) - fused for reader, (g, n) in blocks.items()}
    if can_derive and transform.row_blocks is RowBlocks.SPANNED_BAND and transform.unit_rows(r.geometry):
        why = _accepted(steps, name, upper)
        if why is None:
            _state(steps, ROW_BLOCK_SATURATION, [name])
        return why
    bounds = "; ".join(f"{reader} moves by its rule times {lower[reader]} to {upper[reader]}"
                       for reader in blocks if reader not in top)
    return f"{bounds}, as far as {', '.join(top)}'s gradient spectrum covers the step's (not derived)"


def _whole_matrix(manifold) -> bool:
    """Whether a manifold reads every row at once (a per-row sphere keeps each row on its own)."""
    return manifold is not None and manifold.per is not ManifoldPer.ROW


def _reads_no_scale(transform) -> bool:
    """Whether its step's entries read neither the gradient's scale nor the rows' count (beyond its damping)."""
    probe = transform.entry(Mono.of(gradient=1), Mono.of(fan_in=1), Mono.of(fan_out=1))
    return not probe.get("gradient") and not probe.get("fan_out")


def _scale_free(optimizer, r, transform) -> bool:
    """Whether every row slice of ``r``'s parameter moves at its rule whatever the slices' gradients: no whole-matrix
    manifold, and a step that is the fused one's on each block (`RowBlocks.EQUAL`) or an undamped own-row one reading
    neither its gradient nor its rows (sign descent)."""
    if _whole_matrix(optimizer.manifold_for(r.param, r.geometry)):
        return False
    if transform.row_blocks is RowBlocks.EQUAL:
        return True
    return (transform.row_blocks is RowBlocks.OWN and transform.eps(Mono.of(gradient=1), ONE, ONE) is None
            and _reads_no_scale(transform))


def below_maximum(d, found: list[Sliced], shifts: dict[str, dict[str, Scale]] | None = None,
                  slices: Slices | None = None) -> dict[tuple[Part, str, str], tuple[Fraction, Fraction | None]]:
    """(slice, "sigma" or "mu", axis) -> (its exponent in ``d``, its update moved by its ``shifts``; its maximum alone,
    None: unbounded), for the slices of the splittable ``found`` (`sliced`) that could grow alone (``slices``: their
    split graph, if made). Raises `solve.Infeasible` if ``d``'s point is not."""
    if not any(s.reason is None for s in found):
        return {}
    slices = slices or Slices(found, *split(d.graph, [s for s in found if s.reason is None]))
    parts, copies = slices.parts, slices.copies
    moved = {name: shift for name, part in parts.items()
             if (shift := (shifts or {}).get(part.param, {}).get(part.reader)) is not None}
    found = solve.maxima_alone(d, slices.graph, _aliased(d.assumptions, copies), copies, set(parts), moved)
    return {(parts[v.owner], v.kind, axis): (at, alone) for (v, axis), (at, alone) in found.items()
            if alone is None or alone > at}


def sliced(graph: Graph) -> list[Sliced]:
    """The parameters whose uses' outputs reach two or more feature slices carrying their rows, each with why it
    cannot be split by them (`split`), if it cannot. Structural; lineage only for those that pass the rest."""
    readers, kept = _readers(graph), _kept(graph)
    uses = Counter(op.param.name for op in graph.ops if op.param is not None)
    roots: dict[str, list[int]] = {}         # each parameter's uses, by index in the ops, most upstream first
    index = {id(op): i for i, op in enumerate(graph.ops)}
    for op in graph.canonical_ops():
        if op.param is not None:
            roots.setdefault(op.param.name, []).append(index[id(op)])
    candidates = {}         # name -> its uses' indices, for those reaching two or more slices
    for name, at in roots.items():
        if len({t for i in at for t in _reached(readers, kept, graph.ops[i].output)}) >= 2:
            candidates[name] = at
    # a use on another's path to the slices (the bias after a projection) is split with it, not on its own
    on_path = {id(op) for at in candidates.values() for path in (_paths(readers, kept, graph.ops[at[0]].output) or ())
               for op in path[:-1]}
    found, pending = [], []
    for name, at in candidates.items():
        root = graph.ops[at[0]]
        if id(root) in on_path:
            continue
        if uses[name] > 1:
            found.append(Sliced(name, at[0], f"shared by {uses[name]} uses"))
        elif root.param.out_dims != root.output.dims:
            found.append(Sliced(name, at[0], "its output's features are not its rows"))
        elif _paths(readers, kept, root.output) is None:
            found.append(Sliced(name, at[0], "a reader on the way to its slices mixes rows or reads another input"))
        else:
            pending.append(Sliced(name, at[0]))
    if pending:
        read = init_provenance(graph).lineage
        for s in pending:
            paths = _paths(readers, kept, graph.ops[s.root].output)
            disjoint = _disjoint([read[path[-1].output.name].get(s.param) for path in paths])
            found.append(s if disjoint else replace(s, reason="its slices' rows are not known to be disjoint"))
    return found


def split(graph: Graph, splittable: list[Sliced]) -> tuple[Graph, dict[str, Part], Copies]:
    """A copy of ``graph`` where each slice of each ``splittable`` parameter has its own parameter ``param@slice``,
    copied with the ops between (``tensor@slice``); also each split name's copies."""
    g = copy.deepcopy(graph)
    parts: dict[str, Part] = {}
    copies = Copies()
    for root in [g.ops[s.root] for s in splittable]:        # resolved before any op list changes
        paths = _paths(_readers(g), _kept(g), root.output)
        tree = list(dict.fromkeys([root, *(op for path in paths for op in path[:-1])]))
        made: dict[tuple[int, int], Op] = {}                 # (id of a tree op, path index) -> its copy
        for i, path in enumerate(paths):
            previous, reader = None, path[-1].output.name
            for op in [root, *path[:-1]]:
                if (id(op), i) not in made:
                    made[id(op), i] = _copy(g, op, previous, reader)
                    if op.param is not None:
                        new = made[id(op), i].param = replace(op.param, name=f"{op.param.name}@{reader}")
                        g.params[new.name] = new
                        parts[new.name] = Part(op.param.name, reader)
                        copies.params.setdefault(op.param.name, []).append(new.name)
                    copies.tensors.setdefault(op.output.name, []).append(made[id(op), i].output.name)
                previous = made[id(op), i].output
            path[-1].inputs = (previous,)                    # the slice reads its own copy
        for op in tree:
            if op.param is not None:
                del g.params[op.param.name]
            del g.tensors[op.output.name]
        g.ops = [new for op in g.ops for new in ([made[k] for k in made if k[0] == id(op)] if op in tree else [op])]
    g.depth_tied |= {c for name in g.depth_tied for c in copies.params.get(name, ())}
    return g, parts, copies


def _readers(g: Graph) -> dict[str, list[Op]]:
    readers: dict[str, list[Op]] = {}
    for op in g.ops:
        for t in op.inputs:
            readers.setdefault(t.name, []).append(op)
    return readers


def _kept(g: Graph) -> set[str]:
    """Tensors read whole outside the ops (the loss, returned and unit tensors)."""
    return {t.name for t in g.loss_inputs + g.return_inputs + g.unit_tensors}


def _feature_slice(op: Op) -> bool:
    return bool(op.attrs.get("slice")) and "position_index" not in op.attrs


def _reached(readers: dict[str, list[Op]], kept: set[str], t: Tensor) -> set[str]:
    """The feature slices ``t`` reaches through ops carrying its feature coordinates (`Primitive.carried`)."""
    found, todo, seen = set(), [t], set()
    while todo:
        x = todo.pop()
        if x.name in seen or x.name in kept:
            continue
        seen.add(x.name)
        for op in readers.get(x.name, ()):
            if _feature_slice(op):
                found.add(op.output.name)
            elif x in of(op).carried(op):
                todo.append(op.output)
    return found


def _paths(readers: dict[str, list[Op]], kept: set[str], t: Tensor) -> list[list[Op]] | None:
    """The op paths from ``t`` to the feature slices reading it, through entry-preserving single-input ops whose
    parameter (if any) is indexed by their output's features; None if anything else reads it (or it is ``kept``)."""
    if t.name in kept:
        return None
    paths = []
    for op in readers.get(t.name, ()):
        if _feature_slice(op):
            paths.append([op])
            continue
        preserving = of(op).elementwise or of(op).keeps_entries(op)
        if not preserving or op.inputs != (t,) or (op.param is not None and op.param.out_dims != op.output.dims):
            return None
        below = _paths(readers, kept, op.output)
        if below is None:
            return None
        paths += [[op, *path] for path in below]
    return paths or None


def _disjoint(lineages: list) -> bool:
    """Whether the slices read disjoint boxes of the root's source (its rows): no two pieces' reads overlap
    (`lineage.read_overlap`; another frame over a shared block is unknown, not disjoint)."""
    if any(pieces is None for pieces in lineages):
        return False
    return not any(lineage.read_overlap(p, q) for i, a in enumerate(lineages) for b in lineages[i + 1:]
                   for p in a for q in b)


def _copy(g: Graph, op: Op, source: Tensor | None, reader: str) -> Op:
    """``op`` copied for the path to ``reader``, reading ``source`` (the previous copy; None: its own inputs)."""
    out = Tensor(f"{op.output.name}@{reader}", op.output.dims, None, op.output.encoding, op.output.layout)
    out.source = op.output.source               # a structural copy: the same random source
    made = Op(op.kind, op.inputs if source is None else (source,), out, op.param, dict(op.attrs), op.own_pairs)
    out.producer = made
    g.tensors[out.name] = out
    return made


def _aliased(assumptions: Assumptions, copies: Copies, originals: bool = True) -> Assumptions:
    """``assumptions`` with each name it holds (`name_fields`) followed by its copies'; without ``originals``, the
    copied names (gone from the split graph) are dropped. The init-coherent tensors are matched by random source, which
    a copy shares (`_copy`)."""
    def follow(entries, of):
        kept = entries if originals else tuple(e for e in entries if entry_name(e) not in of)
        return kept + tuple(c if isinstance(e, str) else (c, e[1]) for e in entries for c in of.get(entry_name(e), ()))

    for named in name_fields():
        value = held(assumptions, named.path)
        if value is not None and named.kind != "random":
            followed = follow(value, copies.params if named.kind == "param" else copies.tensors)
            if followed != value:
                assumptions = with_held(assumptions, named.path, followed)
    return assumptions
