"""Premise checks: each reads a stated assumption (`Stated.check`) on a `validate.ShippedModel` or a
`validate.UserModule` and gives a `validate.CheckReading`. A check validates; it sets no coefficient."""

from __future__ import annotations

import itertools
import math
from dataclasses import fields, is_dataclass, replace
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np
import torch
from scipy import stats
from torch.utils._pytree import tree_flatten

from . import provenance, roles
from .assumptions import (BALANCED_EXPOSURE, BOUNDED_RADIAL_SHARE, DECAY_PRODUCT, DECAY_STEP_STATIONARITY,
                          DENSE_GRADIENT_SUPPORT, EPS_ATTENUATED_ROWS, EXACT_CANCELLATION, EXACT_COPIES,
                          FIXED_NORM_GROUP_ENTRIES, GAUSSIAN_INPUTS, LOSS_INVARIANT_PARAMETER, MULTIPLIER_SCALE_BOUNDS,
                          NORM_EPS_DOMINANCE, RAW_SPHERE_ON_RADIUS, REPEATED_SELECTION, ROUTER_OWN_DESCENT,
                          SPREAD_SCORES, SYMMETRIC_ACT_INPUT, UNCORRELATED_COPY_GRADIENTS, UNCORRELATED_TERMS,
                          UNIFORM_IDS, UNREACHED_PARAMETER, USE_POSITIONS, USE_SUM_NONCANCELLATION, ZERO_PRODUCTS,
                          Check, GradientScale, Stated)
from .calculus import (BLOCK_SECOND_MOMENT, CAPPED_RANK_GRADIENT, DAMPING_ABOVE_ROUNDOFF, FULL_RANK_GRADIENT,
                       RANK_ONE_GRADIENT, SHARED_DAMPING, TANGENT_STEP, ManifoldStep, Transform, scaled_l2)
from .capture import CENTERED_REMAINDER
from .claims.attainment import InitStructure
from .claims.updates import NEWTON_SCHULZ_BAND
from .copies import computed
from .errors import DerivationError, FirstStepRefused, UnsupportedMeasurementError
from .effective_positions import SIGN_INDEPENDENCE
from .filter_transforms import ADEMAMIX_SLOW_BOUND
from .finite_width import DECLARED_DAMPING, SignAction, negligible_damping
from .frontend import REGULAR_PARAMETER_MAP
from .graph import AVERAGED, Dim, Graph, Op
from .input_set import further_uses
from .lipschitz import feature_axes, features_last, layout_of
from .liveness import LOSS_READS_ALL, Liveness
from .newton_schulz import (NEWTON_SCHULZ_LINEAR_GAIN, ORTHOGONAL_LINEAR_BRANCH, ROW_BLOCK_SATURATION,
                            SATURATED_BRANCH, orthogonal_saturated_branch)
from .nondegeneracy import zero_scale_params
from .norm_ball import NORM_BALL_INACTIVE, applies_ball
from .onset import onset, zero_at_init
from .param_geometry import LOOKUP_ENCODINGS, is_lookup_input, slice_bounds
from .parts import GRADIENT_FREE_SLICE, LOSS_INVARIANT_SLICE, gradient_free_parts, slices_of
from .precision.rounding import NORMAL_RANGE, rounding_noise
from .primitives import of
from .primitives.base import (OUTPUT, PARAM, Sums, UndeclaredSums, derived_factor, mapped_parameter,
                              sign_symmetric_draw, weight_std, weights_logits)
from .primitives.delta_rule import gate_laws
from .primitives.hyper_residual import FIXED_MIXING
from .primitives.mix import NONNEGATIVE_TERMS, TERM_MOMENTS
from .primitives.norm import NORM_STATISTIC_AT_MEAN, attenuated_rows, needed_entries
from .primitives.pool import Pool, blocks as pool_blocks
from .primitives.residual import UNCORRELATED_WRITES
from .primitives.route import Route, carried_selections, executed_selection
from .primitives.sinkhorn import BOUNDED_LOGITS
from .primitives.softmax import plain_rows
from .provenance import UNCORRELATED_COORDINATES, scoped, zero_set
from .relative import RELATIVE_WEIGHT_SCALE
from .rules import coherent_dims, ranked, summed_dims
from .sde import TrainingScale
from .solve import (BUFFERS_COINCIDE, COMMON_COPY_PART, COPY_COMMON_PREFIX, Derivation, buffered_updates,
                    upstream_params)
from .step_constants import step_constants
from .torch_ops import ENCODINGS, write_streams
from .torch_optim import EngineOptimizer
from .update_norms import DENSE_RANK_ONE_FACTOR, UPDATE_CLIPPING
from .validate import (BATCH, ERROR_RATE, NO_COPY, SEQ, SMALL_SIZES, CheckReading, GradientPass, ShippedModel,
                       Stepped, Use, UserModule, engine_slope, loss_positions, param_uses, repeats, t_ppf)


# what every check shares: the sites it binds and the seeds it reads

CHECKS: dict[Check, Callable] = {}      # each premise check's function, bound by `checks`


def checks(check: Check) -> Callable:
    """Bind the decorated function, named ``check.name``, as the one running ``check`` (`CHECKS`)."""
    def bind(function: Callable) -> Callable:
        if check in CHECKS or function.__name__ != check.name:
            raise ValueError(f"{function.__name__}: {check} is bound twice or named for another function")
        CHECKS[check] = function
        function.check = check
        return function
    return bind


def _executions(model: ShippedModel | UserModule, ops, seed: int) -> dict:
    """`model.executions` of ``ops`` at ``seed``; where the executor does not run them, the refusal for each."""
    try:
        return model.executions(ops, seed)
    except UnsupportedMeasurementError as error:
        return {op: str(error) for op in ops}


def _seeds(first_seed: int, seeds: int, sites) -> range:
    """The seeds a check reads: ``seeds`` from ``first_seed``, none where it has no ``sites`` to read."""
    return range(first_seed, first_seed + seeds) if sites else range(0)


def _per_seed(model: ShippedModel | UserModule, ops, seeds: int, first_seed: int,
              measure: Callable) -> tuple[dict[str, list], dict[str, str], dict[str, int]]:
    """(per op of ``ops`` by its output's name, each seed's ``measure(op, executions)`` of its executions; per op some
    seed left unread, the first reason: a refusal, no execution, or ``measure``'s why, a str; per op, the executions
    measured). A site some seed left unread keeps what the others read."""
    values: dict[str, list] = {op.output.name: [] for op in ops}
    unread: dict[str, str] = {}
    executions = dict.fromkeys(values, 0)
    for seed in _seeds(first_seed, seeds, ops):
        executed = _executions(model, ops, seed)
        for op in ops:
            runs = executed[op]
            found = runs if isinstance(runs, str) else measure(op, runs) if runs else "not executed"
            if isinstance(found, str):
                unread.setdefault(op.output.name, found)
            else:
                values[op.output.name].append(found)
                executions[op.output.name] += len(runs)
    return values, unread, executions


def _of(items, check: Check) -> tuple[Stated, ...]:
    """The statements of ``items`` ``check`` checks, each once."""
    return tuple(dict.fromkeys(s for s in items if s.check == check))


def op_premises(d: Derivation, check: Check) -> dict:
    """Per op whose rule states a premise ``check`` checks (`Primitive.stated`), those premises."""
    return {op: found for op in d.graph.ops if (found := _of(of(op).stated(op, d.assumptions), check))}


def sum_premises(d: Derivation, check: Check) -> dict:
    """Per op one of whose declared sums (`Primitive.accumulations`) rests on a premise ``check`` checks, those
    premises; an op whose sums are not declared at this derivation states none."""
    found = {}
    for op in d.graph.ops:
        try:
            sums = of(op).accumulations(op, d) if of(op).sums is Sums.DECLARED else ()
        except UndeclaredSums:
            continue
        if items := _of((s for acc in sums for s in acc.assumes), check):
            found[op] = items
    return found


def param_premises(d: Derivation, check: Check, stated: Mapping | None = None) -> dict[str, tuple[Stated, ...]]:
    """Per parameter of ``stated`` (default `Derivation.param_stated`) stating a premise ``check`` checks, by name,
    those premises."""
    return {name: found for name, items in sorted((d.param_stated if stated is None else stated).items())
            if (found := _of(items, check))}


def _named(premises: Mapping) -> dict[str, tuple[Stated, ...]]:
    """``premises`` keyed by op (its output's name) or parameter name, as a `CheckReading` binds its sites."""
    return {site if isinstance(site, str) else site.output.name: items for site, items in premises.items()}


def _zero_at_init(d: Derivation, names) -> dict[str, str]:
    """Per parameter of ``names`` whose gradient the graph zeroes at init (a zero-initialised read on its way to the
    loss, `onset`), why."""
    first = onset(d.graph, strict=False).update
    return {name: f"its gradient is structurally zero at init (`onset`: first update at step {first.get(name)})"
            for name in names if first.get(name) != 1}


def _exact(held: bool) -> tuple[float, ...]:
    """An exact read's margin: inf where it holds, else 0 (no statistic, so no null)."""
    return (math.inf if held else 0.0,)


def _layout(t, rank: int) -> tuple:
    """Executed ``t``'s layout at ``rank`` axes (`lipschitz.layout_of`; None: the executor's default, examples first,
    then its positions and copies, its dims trailing)."""
    return layout_of(t) or ("batch", *(None,) * (rank - len(t.dims) - 1), *t.dims)


FIRST_STEPS = 2         # the steps a first-steps check takes before its read


# exact reads at init: a site holds or not, or its margin over a rounding floor; no statistic, so no null

def _position_axis(t, rank: int) -> int | str:
    """The executed axis of ``t`` (``rank`` axes) holding its positions (`_layout`), or why there is no single one."""
    layout = _layout(t, rank)
    positions = [i for i, axis in enumerate(layout) if axis != "batch" and not isinstance(axis, Dim)]
    if len(layout) != rank or len(positions) != 1:
        axes = tuple(axis.name if isinstance(axis, Dim) else axis for axis in layout)
        return f"{t.name}: its executed layout {axes} places no single position axis to lead its vanishing rows"
    return positions[0]


def _smallest_ratio(op, executions, attenuated: bool) -> tuple[float | str, int, int, int] | str:
    """(the smallest ratio of a read row's normalising moment to its epsilon over ``executions`` of ``op``, inf for a
    zero epsilon, or why no row is read; the rows sampled outside the excluded; those not read: a moment at most the
    statistic's rounding floor, exactly zero for an uncentred one; with ``attenuated`` (it states
    `EPS_ATTENUATED_ROWS`), the rows excluded: those at the leading positions its input's producer declares vanishing,
    `norm.attenuated_rows`, along its input's position axis, `_position_axis`), or why none is read (a non-finite
    epsilon, no position axis located). A non-finite moment raises."""
    ratios, rows, zero, excluded = [], 0, 0, 0
    for xs, w, ctx in executions:
        try:
            found = of(op).eps_statistic(op, xs, w, ctx)
        except UnsupportedMeasurementError as error:
            return str(error)
        if found is None:
            raise AssertionError(f"{op.output.name}: op kind {op.kind!r} states norm eps dominance but executes "
                                 "no epsilon statistic (`Primitive.eps_statistic`)")
        moment, eps, floor = found
        if not math.isfinite(eps):
            return f"a non-finite epsilon {eps}"
        if not torch.isfinite(moment).all():
            raise FloatingPointError(f"{op.output.name}: a non-finite row moment at init")
        vanishing = torch.zeros_like(moment, dtype=torch.bool)
        if attenuated and (lead := attenuated_rows(op, ctx)):
            if isinstance(axis := _position_axis(op.inputs[0], moment.dim()), str):
                return axis
            vanishing.narrow(axis, 0, min(lead, moment.shape[axis])).fill_(True)
        excluded += int(vanishing.sum())
        read = (moment > floor) & ~vanishing
        rows += moment.numel() - int(vanishing.sum())
        zero += int(((moment <= floor) & ~vanishing).sum())
        if read.any():
            ratios.append(math.inf if eps == 0 else (moment[read].min() / eps).item())
    if ratios:
        return min(ratios), rows, zero, excluded
    if excluded and not rows:
        return (f"every sampled row lies at the leading positions its input's producer declares vanishing, read under "
                f"{EPS_ATTENUATED_ROWS.name!r}"), rows, zero, excluded
    return "no row with a moment above its rounding floor executed", rows, zero, excluded


@checks(NORM_EPS_DOMINANCE.check)
def norm_eps_dominance(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.NORM_EPS_DOMINANCE` checked at init: per op stating it, each seed's smallest ratio of a sampled
    row's normalising moment to its epsilon (`_smallest_ratio`; the claim's eps <= ms holds at 1); an op whose
    sampled rows include zero ones (data-dependent: not the claim's) is partial; rows read under
    `EPS_ATTENUATED_ROWS` are left out and counted (``excluded``), an op all of whose rows are is unmeasured; one whose
    inputs as executed are no evidence about the user's data (`model.undeclared`) is unmeasured. It validates; it sets
    no coefficient."""
    d = model.derivation
    premises = op_premises(d, NORM_EPS_DOMINANCE.check)
    stating = list(premises)
    unmeasured = {op.output.name: why for op in stating if (why := model.undeclared(op)) is not None}
    ops = [op for op in stating if op.output.name not in unmeasured]
    attenuated = [op for op in ops if EPS_ATTENUATED_ROWS in of(op).stated(op, d.assumptions)]
    margins: dict[str, list[float]] = {op.output.name: [] for op in ops}
    zero_rows = {op.output.name: [0, 0] for op in ops}
    excluded = {op.output.name: 0 for op in ops}
    for seed in _seeds(first_seed, seeds, ops):
        executed = _executions(model, ops, seed)
        if unread := [op.output.name for op in ops if op not in executed]:
            raise ValueError(f"{type(model).__name__}.executions returned nothing for {', '.join(unread)}")
        for op in ops:
            found = executed[op]
            reading = found if isinstance(found, str) else _smallest_ratio(op, found, op in attenuated)
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
                continue
            ratio, rows, zero, left = reading
            if isinstance(ratio, str):
                unmeasured.setdefault(op.output.name, ratio)
            else:
                margins[op.output.name].append(ratio)
            excluded[op.output.name] += left
            zero_rows[op.output.name][0] += zero
            zero_rows[op.output.name][1] += rows
    partial = {name: f"{zero} of {rows} sampled rows have a zero moment (at most its rounding floor)"
               for name, (zero, rows) in zero_rows.items() if zero}
    left = {name: f"{count} rows at the leading positions its input's producer declares vanishing, read under "
                  f"{EPS_ATTENUATED_ROWS.name!r}" for name, count in excluded.items() if count}
    return CheckReading(NORM_EPS_DOMINANCE.check, _named(premises), margins, unmeasured, partial, excluded=left,
                        reads={name: rows - zero for name, (zero, rows) in zero_rows.items()})


@checks(FIXED_NORM_GROUP_ENTRIES.check)
def fixed_norm_group_entries(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`assumptions.FIXED_NORM_GROUP_ENTRIES` read exactly: per op stating it on the trainable parameters upstream of
    it (`Primitive.upstream_stated`), per execution, the entries its statistic sums over (`over`) in its executed input
    over the fewest its backward reads as present (`norm.needed_entries`; holds at 1). The group's extent is fixed, so
    the base build's count is every build's."""
    d = model.derivation
    check = FIXED_NORM_GROUP_ENTRIES.check
    premises = {op: found for op in d.graph.ops if upstream_params(list(op.inputs)) & d.params.keys()
                and (found := _of(of(op).upstream_stated(op, d, model.optimizer), check))}
    executed = _executions(model, list(premises), seed) if premises else {}
    margins, unmeasured = {}, {}
    for op in premises:
        if isinstance(runs := executed[op], str):
            unmeasured[op.output.name] = runs
        else:
            margins[op.output.name] = tuple(op.attrs["over"].entries(tuple(xs[0].shape)) / needed_entries(op)
                                            for xs, _, _ in runs)
    return CheckReading(check, _named(premises), margins, unmeasured,
                        reads={name: len(found) for name, found in margins.items()})


def _coincidence(values: list[torch.Tensor]) -> float | str:
    """The first layer's buffer's rounding (one unit roundoff of its largest entry) over the largest difference of
    another layer's from it (inf: equal), or why there is none to compare."""
    if len(values) < 2:
        return f"{len(values)} block read: no two to compare"
    first = values[0].double()
    if any(v.shape != first.shape for v in values[1:]):
        return 0.0
    diff = max(float((v.double() - first).abs().max()) for v in values[1:])
    rounding = torch.finfo(values[0].dtype).eps / 2 * float(first.abs().max())
    return math.inf if diff <= rounding else rounding / diff


@checks(BUFFERS_COINCIDE)
def buffers_coincide(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`per-layer buffers coincide` (`solve._buffers_coincide`) read exactly where stated: per buffered update, its
    writes' per-layer buffers (`model.buffers`), each layer's against the first's to one rounding (`_coincidence`,
    holds at 1). Fixed buffers: no step moves them. Deeper builds are its remainder's."""
    d = model.derivation
    stated = _of(d.stated, BUFFERS_COINCIDE)
    updates = buffered_updates(d.graph, d.assumptions) if stated else []
    feeding = {u: [o for o in d.graph.ops if "buffer" in o.attrs
                   and any(roles.depends_on(w, o.output) for w in u.inputs[1:])] for u in updates}
    read = model.buffers(list(dict.fromkeys(o for ops in feeding.values() for o in ops)), seed) if updates else {}
    margins, unmeasured, reads = {}, {}, {}
    for update, ops in feeding.items():
        found = [read[o] if isinstance(read[o], str) else _coincidence(read[o]) for o in ops]
        if why := next((f for f in found if isinstance(f, str)), None):
            unmeasured[update.output.name] = why
        margins[update.output.name] = tuple(f for f in found if not isinstance(f, str))
        reads[update.output.name] = sum(len(read[o]) for o, f in zip(ops, found) if not isinstance(f, str))
    return CheckReading(BUFFERS_COINCIDE, dict.fromkeys((u.output.name for u in updates), stated), margins, unmeasured,
                        reads=reads)


@checks(UNREACHED_PARAMETER.check)
def unreached_parameter(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`assumptions.UNREACHED_PARAMETER` read exactly on the module as run (`model.run`): per unreached parameter,
    every returned tensor is bitwise unchanged when every entry of each of its module parameters is shifted by +1.0
    (one move: a read the shift happens to leave unchanged passes this half), and the gradient of the returned
    tensors' sum reaches none of them (None or zero). Moving it changing a returned tensor refutes; with no returned
    tensor or none of its parameters requiring grad the gradient half is vacuous, so a parameter the move leaves
    unchanged is unmeasured. The shipped model builds the graph without it: unmeasured."""
    premises = param_premises(model.derivation, UNREACHED_PARAMETER.check, model.derivation.unstepped)
    names = list(premises)
    base = model.run(seed) if names else None
    if isinstance(base, str):
        return CheckReading(UNREACHED_PARAMETER.check, premises, unmeasured=dict.fromkeys(names, base))
    margins, unmeasured, failures = {}, {}, {}
    module, returned = base or (None, ())
    floating = [t for t in returned if t.is_floating_point() and t.requires_grad]
    for name in names:
        def own(module, name=name) -> list:
            return [p for n, p in module.named_parameters(remove_duplicate=False)
                    if model.traced.engine_name(n) == name]

        def moved(module, own=own):
            with torch.no_grad():
                for p in own(module):
                    p.add_(1.0)
        if not (leaves := own(module)):
            unmeasured[name] = "no module parameter maps to it"
            continue
        changed = model.run(seed, moved)[1]
        unchanged = len(changed) == len(returned) and all(
            a.shape == b.shape and torch.equal(a, b) for a, b in zip(returned, changed))
        graded = [p for p in leaves if p.requires_grad]
        if unchanged and not (floating and graded):
            unmeasured[name] = ("no returned tensor requires grad" if not floating else
                                "none of its module parameters requires grad") + ": its gradient is not read"
            continue
        grads = torch.autograd.grad(sum(t.sum() for t in floating), graded, allow_unused=True, retain_graph=True) \
            if unchanged else ()
        unread = all(g is None or not g.any() for g in grads)
        margins[name] = _exact(unchanged and unread)
        if not (unchanged and unread):
            failures[name] = ("moving it changes a returned tensor" if not unchanged
                              else "the returned tensors' gradient reaches it")
    return CheckReading(UNREACHED_PARAMETER.check, premises, margins, unmeasured, failures=failures,
                        reads=dict.fromkeys(margins, len(returned)))


def _regular(stored: torch.Tensor, factor: torch.Tensor, op) -> str | None:
    """Why one layer's value-mapped parameter of ``op`` breaks its premise at init (None: it holds): its entries one
    constant c, the traced one (`Param.constant`, where the derivation reads its map), its executed multiplier
    ``factor`` one, f and f' finite and nonzero at c (`primitives.base.mapped_parameter`)."""
    flat, parameter_map = stored.reshape(-1).double(), op.attrs["parameter_map"]
    if not flat.numel() or not torch.equal(flat, flat[:1].expand_as(flat)):
        return "its entries are not one constant"
    if float(flat[0]) != op.param.constant:
        return f"its entries are {float(flat[0]):g}, not the traced constant {op.param.constant:g}"
    if not torch.equal(factor, torch.ones_like(factor)):
        return f"its executed multiplier is {float(factor.reshape(-1)[0]):g}, not one"
    value, derivative = mapped_parameter(parameter_map, float(flat[0]))
    if not (math.isfinite(value) and math.isfinite(derivative) and value and derivative):
        return f"f = {value:g}, f' = {derivative:g} at its constant {float(flat[0]):g}"
    return None


@checks(REGULAR_PARAMETER_MAP)
def regular_parameter_map(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`regular map of a constant parameter` read exactly at init on the base build: per op reading its parameter
    through a value-changing map (`Op.value_mapped`), every layer's stored copy holds its traced constant, its executed
    multiplier is one and the map's f and f' are finite and nonzero there (`_regular`). Steps: its remainder's."""
    d = model.derivation
    stated = _of(d.stated, REGULAR_PARAMETER_MAP)
    ops = [op for op in d.graph.ops if op.value_mapped] if stated else []
    read = model.parameters(ops, seed) if ops else {}
    margins, unmeasured, failures, reads = {}, {}, {}, {}
    for op in ops:
        if isinstance(layers := read[op], str) or not layers:
            unmeasured[op.output.name] = layers or "no layer's stored copy is read"
            continue
        broken = [why for stored, factor in layers if (why := _regular(stored, factor, op))]
        margins[op.output.name], reads[op.output.name] = _exact(not broken), len(layers)
        if broken:
            failures[op.output.name] = broken[0]
    return CheckReading(REGULAR_PARAMETER_MAP, dict.fromkeys((op.output.name for op in ops), stated), margins,
                        unmeasured, failures=failures, reads=reads)


def _lead_count(y: torch.Tensor, t) -> int:
    """Executed ``t``'s entries per example off its features (its batch the first axis)."""
    features = {y.dim() + a for a in feature_axes(t)}
    return math.prod(y.shape[a] for a in range(1, y.dim()) if a not in features)


@checks(USE_POSITIONS.check)
def use_positions(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`assumptions.USE_POSITIONS` read exactly at the base build: per parameter stating it, every execution of each
    of its uses sits at as many positions per example (its output's entries off its features, `_lead_count`) as the
    returned instance of each loss input it reaches averages over (`loss_positions`); holds at 1. Other sizes are its
    remainder's. A mean loss the shipped executor refuses (loss inputs of different counts) is unmeasured."""
    d = model.derivation
    premises = param_premises(d, USE_POSITIONS.check)
    graph, stating = d.graph, list(premises)
    if not stating:
        return CheckReading(USE_POSITIONS.check, {})
    uses = {name: param_uses(graph, name) for name in stating}
    # a loss input no op produces (a graph input) is reached by no use
    upstream = {t: {o.output for o in Graph.upstream_ops((t,))} for t in graph.loss_inputs if t.producer is not None}
    asked = list(dict.fromkeys([op for found in uses.values() for op in found] + [t.producer for t in upstream]))
    found = model.gradients(asked, [], seed, backward=False)

    def counts(op, read) -> list[int] | str:
        runs = found.uses[op]
        if isinstance(runs, str) or not runs:
            return runs or "not executed"
        with torch.no_grad():
            return [read(use.run(list(use.inputs))) for use in runs]
    losses = {t: counts(t.producer, lambda y, t=t: loss_positions(t, y, y.shape[0])) for t in upstream}
    margins, unmeasured, failures, reads = {}, {}, {}, {}
    for name, param_ops in uses.items():
        off, compared = [], 0
        for op in param_ops:        # every use is read: one unread keeps what the others refute
            used = counts(op, lambda y, op=op: _lead_count(y, op.output))
            for t in (t for t in upstream if op.output in upstream[t]):
                if why := next((r for r in (used, losses[t]) if isinstance(r, str)), None):
                    unmeasured.setdefault(name, why)
                    continue
                compared += len(used)
                off += [f"{op.output.name} sits at {n} positions per example, {t.name} averages over "
                        f"{losses[t][-1]}" for n in used if n != losses[t][-1]]
        if not compared:
            unmeasured.setdefault(name, "none of its uses reaches a loss input: no positions compared")
        margins[name], reads[name] = _exact(not off), compared
        if off:
            failures[name] = off[0]
    return CheckReading(USE_POSITIONS.check, premises, margins, unmeasured, failures=failures, reads=reads)


def _vanishing_entry(multiplier: torch.Tensor) -> str | None:
    """Why an executed multiplier breaks `MULTIPLIER_SCALE_BOUNDS` (None: every entry nonzero and finite)."""
    if not multiplier.isfinite().all():
        return f"{int((~multiplier.isfinite()).sum())} non-finite entries"
    return f"{int((multiplier == 0).sum())} zero entries" if (multiplier == 0).any() else None


@checks(MULTIPLIER_SCALE_BOUNDS.check)
def nonzero_multipliers(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`MULTIPLIER_SCALE_BOUNDS` read exactly at init on the base build: per op stating it, each execution's
    entrywise multiplier (the op run on an all-ones input with its used parameter and context) nonzero and finite
    (`_vanishing_entry`). A module's executions carry no used parameter or context: unmeasured. Other sizes and
    steps are its remainder's."""
    premises = op_premises(model.derivation, MULTIPLIER_SCALE_BOUNDS.check)
    executed = _executions(model, list(premises), seed) if premises else {}
    margins, unmeasured, failures, reads = {}, {}, {}, {}
    for op in premises:
        name, runs = op.output.name, executed[op]
        if isinstance(runs, str) or not runs:
            unmeasured[name] = runs or "not executed"
        elif any(ctx is None for _, _, ctx in runs):
            unmeasured[name] = "its executions carry no used parameter or context: no multiplier is formed"
        else:
            broken = [why for xs, w, ctx in runs
                      if (why := _vanishing_entry(of(op).run(op, [torch.ones_like(xs[0])], w, ctx)))]
            margins[name], reads[name] = _exact(not broken), len(runs)
            if broken:
                failures[name] = broken[0]
    return CheckReading(MULTIPLIER_SCALE_BOUNDS.check, _named(premises), margins, unmeasured, failures=failures,
                        reads=reads)


def _sinkhorn_margin(op, executions) -> float:
    """1 / (4 exp(8 H) eps) over ``executions`` of the Sinkhorn ``op``, H its largest sampled |logit| (inf at eps = 0,
    0 for a non-finite logit)."""
    eps = op.attrs["eps"]
    h = max(xs[0].double().abs().max().item() for xs, _, _ in executions)
    if not math.isfinite(h):
        return 0.0
    return math.inf if eps == 0 else math.exp(-(math.log(4 * eps) + 8 * h))


@checks(BOUNDED_LOGITS.check)
def bounded_sinkhorn_logits(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`sinkhorn.BOUNDED_LOGITS` checked at init: per Sinkhorn stating it, each seed's `_sinkhorn_margin` (claims.
    SINKHORN_EXECUTED's 4 exp(8 H) eps <= 1 at 1). Exact on the sampled logits: no statistic. Read where the logits are
    evidence about the user's data (`model.undeclared`)."""
    premises = op_premises(model.derivation, BOUNDED_LOGITS.check)
    unmeasured = {op.output.name: why for op in premises if (why := model.undeclared(op)) is not None}
    margins, unread, reads = _per_seed(model, [op for op in premises if op.output.name not in unmeasured], seeds,
                                       first_seed, _sinkhorn_margin)
    return CheckReading(BOUNDED_LOGITS.check, _named(premises), margins, unmeasured | unread, reads=reads)


def first_step_constants(model: ShippedModel | UserModule):
    """The `step_constants.StepConstants` of ``model``'s first step at the base build, `BATCH` x `SEQ`, or why there
    are none (its constants refused, no optimizer given)."""
    if model.optimizer is None:
        return "no optimizer given: the first step is not composed"
    try:
        return step_constants(model.engine_model(SEQ), model.optimizer, betas=model.stepping.base_betas, batch=BATCH,
                              seq_len=SEQ)
    except FirstStepRefused as error:
        return f"the first-step constants are refused: {error}"


def first_step_premises(model: ShippedModel | UserModule, check: Check) -> dict[str, tuple[Stated, ...]] | str:
    """Per op whose first-step rule states a premise ``check`` checks (`StepConstants.rules_sites`), by its output's
    name, those premises; or why the first step states none (`first_step_constants`)."""
    constants = first_step_constants(model)
    if isinstance(constants, str):
        return constants
    found: dict[str, tuple[Stated, ...]] = {}
    for stated, sites in constants.rules_sites.items():
        if stated.check == check:
            for site in sites:
                found[site] = found.get(site, ()) + (stated,)
    return found


def _first_step_reading(model: ShippedModel | UserModule, check: Check, measure: Callable, seeds: int,
                        first_seed: int) -> CheckReading:
    """Per op whose first-step rule states ``check``'s premise (`first_step_premises`), each seed's ``measure(op,
    executions)`` of its executions at init: a margin, or why none is read. Read where its inputs are evidence about
    the user's data (`model.undeclared`)."""
    premises = first_step_premises(model, check)
    if isinstance(premises, str):
        return CheckReading(check, {})
    ops = {op.output.name: op for op in model.derivation.graph.ops if op.output.name in premises}
    unmeasured = {name: why for name, op in ops.items() if (why := model.undeclared(op)) is not None}
    margins, unread, reads = _per_seed(model, [op for name, op in ops.items() if name not in unmeasured], seeds,
                                       first_seed, measure)
    return CheckReading(check, premises, margins, unmeasured | unread, reads=reads)


def _zero_row_margin(op, executions) -> float:
    """gap eps / (q E m) over the sampled rows of the norm ``op``'s ``executions``: q the share whose statistic m is
    at most its rounding floor (a row at the zero atom), gap = Var m / (E m + eps)^2 its Jensen gap; inf with no such
    row, 0 at eps = 0 with one, NaN for a non-finite statistic."""
    found = [of(op).eps_statistic(op, xs, w, ctx) for xs, w, ctx in executions]
    m = torch.cat([moment.flatten() for moment, _, _ in found])
    zero = torch.cat([(moment <= floor).flatten() for moment, _, floor in found])
    eps = found[0][1]
    if not torch.isfinite(m).all():
        return math.nan
    q, mean = zero.double().mean().item(), m.mean().item()
    if q == 0:
        return math.inf
    gap = m.var().item() / (mean + eps) ** 2
    return gap * eps / (q * mean)


@checks(NORM_STATISTIC_AT_MEAN.check)
def norm_statistic_at_mean(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`norm.NORM_STATISTIC_AT_MEAN` checked at init: per norm whose first-step rule states it, each seed's
    `_zero_row_margin` over its sampled rows (the statement's q E m / (eps + f) <= Jensen gap for the zero atom, f =
    0). Exact on the sampled rows: no statistic."""
    return _first_step_reading(model, NORM_STATISTIC_AT_MEAN.check, _zero_row_margin, seeds, first_seed)


def _copy_break(x: torch.Tensor, tensor, axes) -> str | None:
    """Why the executed ``tensor`` ``x`` is not bitwise one copy along its copy ``axes`` (positions in its dims; None:
    it is)."""
    x = features_last(x, tensor)
    for k in sorted(axes):
        axis = x.dim() - len(tensor.dims) + k
        if not torch.equal(x, x.narrow(axis, 0, 1).expand_as(x)):
            return f"its copies along {tensor.dims[k].name} differ"
    return None


@checks(EXACT_COPIES.check)
def bitwise_copies(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`EXACT_COPIES` read exactly at init on the base build: per tensor computed from identical copies
    (`copies.computed`), its every execution, read as an input of an op reading it, bitwise one copy along its copy
    axes (`_copy_break`). Other steps, shapes and kernels are its remainder's."""
    d = model.derivation
    stated = _of(d.stated, EXACT_COPIES.check)
    found = computed(d.graph) if stated else {}
    readers = {name: next((op for op in d.graph.ops if d.graph.tensors[name] in op.inputs), None) for name in found}
    executed = _executions(model, list(dict.fromkeys(op for op in readers.values() if op is not None)), seed)
    margins, unmeasured, failures, reads = {}, {}, {}, {}
    for name, axes in found.items():
        tensor, op = d.graph.tensors[name], readers[name]
        runs = "no op reads it" if op is None else executed[op]
        if isinstance(runs, str) or not runs:
            unmeasured[name] = runs or "not executed"
            continue
        broken = [why for xs, _, _ in runs if (why := _copy_break(xs[op.inputs.index(tensor)], tensor, axes))]
        margins[name], reads[name] = _exact(not broken), len(runs)
        if broken:
            failures[name] = broken[0]
    return CheckReading(EXACT_COPIES.check, dict.fromkeys(found, stated), margins, unmeasured, failures=failures,
                        reads=reads)


def _clipped_column(op, stored: torch.Tensor, factor: torch.Tensor) -> str | None:
    """Why the effective table ``factor * stored`` read by the ball's lookup ``op`` has a column its ball clips (its
    p-norm above the radius; columns along the axis `norm_ball.renorm` renormalises), or None."""
    ball, parameter_map = op.param.ball, op.attrs.get("parameter_map")
    matrix = (factor * stored).double().movedim(-1 if parameter_map is None else parameter_map.axes[-1], -1)
    norm = float(torch.linalg.vector_norm(matrix.reshape(-1, matrix.shape[-1]), ball.p, dim=0).max())
    return None if norm <= ball.radius else f"a column's {ball.p:g}-norm {norm:.4g} is above the radius {ball.radius:g}"


@checks(NORM_BALL_INACTIVE)
def norm_ball_inactive(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`norm_ball.NORM_BALL_INACTIVE` read exactly at init on the base build: per table stating it (its statement's
    site), every stored copy of every lookup applying its ball, times the factor its use multiplies it by, has no
    column its ball clips (`_clipped_column`). Training and other sizes are its remainder's."""
    d = model.derivation
    stated = _of(d.stated, NORM_BALL_INACTIVE)
    premises = {name: found for name in d.graph.params
                if (found := tuple(s for s in stated if s.statement.startswith(f"{name}: ")))}
    lookups = {name: [op for op in d.graph.ops if op.param is not None and op.param.name == name and applies_ball(op)]
               for name in premises}
    read = model.parameters([op for ops in lookups.values() for op in ops], seed) if premises else {}
    margins, unmeasured, failures, reads = {}, {}, {}, {}
    for name, ops in lookups.items():
        copies = [read[op] for op in ops]
        if why := "no lookup applies its ball" if not ops else next((c for c in copies if isinstance(c, str)), None):
            unmeasured[name] = why          # the lookups read keep what they refute
        found = [(op, stored, factor) for op, layers in zip(ops, copies) if not isinstance(layers, str)
                 for stored, factor in layers]
        broken = [why for op, stored, factor in found if (why := _clipped_column(op, stored, factor))]
        margins[name], reads[name] = _exact(not broken), len(found)
        if broken:
            failures[name] = broken[0]
    return CheckReading(NORM_BALL_INACTIVE, premises, margins, unmeasured, failures=failures, reads=reads)


# gradient reads at init: what the loss's backward reaches, witnessed above the rounding of a float32 pass

def _support(found: GradientPass, low: GradientPass, name: str, lookups, cotangents: torch.Generator) -> dict | str:
    """Per stored copy of parameter ``name``: (its coordinates witnessed nonzero, those required: every one, or for a
    column lookup's those its ``lookups`` reach for a random cotangent), or why none is read. Witnessed: nonzero in the
    float64 pass ``found`` and within its own size of the float32 pass ``low``: an analytically zero coordinate holds
    only its pass's rounding error, ~2^29 times larger in float32, so its two values differ by about the larger."""
    stored, rounded = found.stored[name], low.stored[name]
    if isinstance(stored, str) or isinstance(rounded, str):
        return stored if isinstance(stored, str) else rounded
    if unreached := [label for label, leaf in stored if leaf.grad is None]:
        return f"no gradient reached {unreached[0]}"
    nonzero = {label: ((torch.zeros_like(leaf.grad) if coarse.grad is None else coarse.grad.to(leaf.grad.dtype))
                       - leaf.grad).abs() < leaf.grad.abs() for (label, leaf), (_, coarse) in zip(stored, rounded)}
    if not lookups:
        return {label: (seen, torch.ones_like(seen)) for label, seen in nonzero.items()}
    reached = {label: torch.zeros_like(seen) for label, seen in nonzero.items()}
    for op in lookups:
        if isinstance(uses := found.uses[op], str):
            return uses
        for use in uses:
            if use.grad is None:
                return f"{op.output.name}: no loss gradient reaches it"
            cotangent = torch.randn(use.grad.shape, generator=cotangents, dtype=use.grad.dtype).to(use.grad.device)
            for label, grad in zip(reached, found.contribution(name, use, cotangent)):
                reached[label] |= grad != 0
    return {label: (nonzero[label], reached[label]) for label in nonzero}


def _dead_mask(param, rows: tuple, shape, transposed: bool = False) -> torch.Tensor | str:
    """The coordinates of a stored copy of ``param`` (of ``shape``; ``transposed``: a matrix stored (fan-in, fan-out))
    in its ``rows`` (fractions of its out dims, row-major: `Derivation.dead_rows`), or why they are not located."""
    shape = tuple(shape)[::-1] if transposed else tuple(shape)
    if transposed and len(shape) != 2 or len(shape) != len(param.shape):
        return f"its {len(shape)} stored axes are not the parameter's {len(param.shape)}"
    at = len(param.group_dims)      # stored group + out + in (`Param.shape`)
    size = math.prod(shape[at:at + len(param.out_dims)])
    mask = torch.zeros(math.prod(shape[:at]), size, math.prod(shape[at + len(param.out_dims):]), dtype=torch.bool)
    for part in rows:
        lo, hi = slice_bounds(part, size, f"{param.name}: ")
        mask[:, lo:hi] = True
    mask = mask.reshape(shape)
    return mask.T if transposed else mask


def _without_dead(param, rows: tuple, support: dict, transposed: bool) -> dict | str:
    """`_support`'s reading with the coordinates in ``param``'s dead ``rows`` (`_dead_mask`) not required."""
    if not rows:
        return support
    out = {}
    for label, (seen, required) in support.items():
        dead = _dead_mask(param, rows, seen.shape, transposed)
        if isinstance(dead, str):
            return f"{label}: {dead}"
        out[label] = seen, required & ~dead
    return out


def _zero_inputs(executed: Mapping, reading: Mapping) -> str | None:
    """Why the dense graph inputs the ops of ``reading`` (op -> those inputs' indices) read in their ``executed``
    executions are not shown free of exact zeros; None: they are."""
    for op, indices in reading.items():
        if isinstance(runs := executed[op], str):
            return f"its dense inputs are not read: {runs}"
        if zero := [op.inputs[i].name for xs, _, _ in runs for i in indices if (xs[i] == 0).any()]:
            return f"dense input {zero[0]} holds exact zeros"
    return None


def _rate_bound(reads: torch.Tensor, zeros: torch.Tensor, level: float) -> float | None:
    """An upper confidence bound at ``level`` on the per-seed rate p of exact zeros, read at the coordinates witnessed
    nonzero at some seed (``reads`` seeds read, ``zeros`` of them zero), so corrected for that selection: the largest
    p whose zero total given a nonzero, the sum of Z | Z < s for Z ~ Binomial(s, p), is at most ``level`` likely to
    fall to the observed one (its normal approximation; bisection: mean - z sd rises with p); None: none witnessed."""
    witnessed = reads > zeros
    s, z = reads[witnessed].double(), float(zeros[witnessed].sum())
    if not len(s):
        return None
    k = float(stats.norm.isf(level))
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        kept = 1 - p ** s
        mean = (s * p - s * p ** s) / kept
        square = (s * p * (1 - p) + (s * p) ** 2 - s ** 2 * p ** s) / kept
        lo, hi = (p, hi) if float(mean.sum()) - k * float((square - mean ** 2).sum()) ** 0.5 <= z else (lo, p)
    return lo


def _chance_tail(reads: np.ndarray, rate: float, missing: int) -> float:
    """The chance that at least ``missing`` coordinates are zero at every seed they were read (``reads``: per
    coordinate, its seeds read), each zero at a seed independently at ``rate``: one binomial per read count, their
    distributions convolved below ``missing``."""
    below = np.ones(1)
    for s, n in zip(*np.unique(reads, return_counts=True)):
        below = np.convolve(below, stats.binom.pmf(np.arange(missing), n, rate ** s))[:missing]
    return max(0.0, 1.0 - float(below.sum()))


def _deciding(required: int, missing: int, rate: float, level: float, read: int) -> str:
    """The fewest seeds beyond ``read`` at which ``missing`` of ``required`` coordinates zero at each would be below
    ``level`` by chance at ``rate``."""
    if rate >= 1:
        return "no number of seeds decides"

    def decides(s):
        return _chance_tail(np.full(required, s), rate, missing) < level
    lo, hi = read, read + 1
    while not decides(hi):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        lo, hi = (lo, (lo + hi) // 2) if decides((lo + hi) // 2) else ((lo + hi) // 2, hi)
    return f"{hi} seeds decide"


@checks(DENSE_GRADIENT_SUPPORT.check)
def dense_gradient_support(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.DENSE_GRADIENT_SUPPORT` checked at init (`_dense_support`)."""
    return _dense_support(model, DENSE_GRADIENT_SUPPORT, seeds, first_seed, model.derivation.dead_rows)


@checks(BLOCK_SECOND_MOMENT.check)
def block_second_moment(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.BLOCK_SECOND_MOMENT` checked at init: each Adam-mini block's coordinates, as `_dense_support`."""
    return _dense_support(model, BLOCK_SECOND_MOMENT, seeds, first_seed, {})


def _dense_support(model: ShippedModel | UserModule, stated: Stated, seeds: int, first_seed: int,
                   dead: Mapping) -> CheckReading:
    """``stated`` read as a dense gradient support at init: per parameter stating it, the coordinates of its stored
    copies witnessed nonzero at some seed (`_support`) must cover the required ones (none in its ``dead`` rows, which
    neither the seeds nor liveness's proof read: `_without_dead`, `_proof`). Law-free: a witness stands against
    a structural zero under every input law; a seed whose dense inputs hold exact zeros (`_zero_inputs`) is read only
    where they are declared data, a zero there being possibly the data's (``stated``'s remainder). A
    refutation needs a proof: liveness (`Liveness.proved`: the derived demand, or an exact invariance) shows
    coordinates dead on the same build (`model.live`), which refutes whatever the seeds showed, its margin the share
    not proved dead. Coordinates zero at every seed with no proof are partial: within chance under the null that every
    coordinate is zero at a seed independently at one common rate, the chance of as many (`_chance_tail`) at that
    rate's upper bound (`_rate_bound` of the witnessed ones; the model's pooled where a parameter has none) at least
    the level, `ERROR_RATE` split over the parameters, half of it the bound's, naming the seeds that decide
    (`_deciding`); beyond chance, an init's, the data's or a cancellation's zero the graph does not make. A parameter whose gradient the graph zeroes at init (a
    zero-initialised read on its way to the loss, `onset`) is unmeasured."""
    d = model.derivation
    premises = param_premises(d, stated.check)
    unmeasured = _zero_at_init(d, premises)
    params = [name for name in premises if name not in unmeasured]
    lookups = {name: param_uses(d.graph, name) for name in params
               if d.params[name].geometry.gradient_support == "columns"}
    reading = {op: found for op in d.graph.ops if (found := [i for i, t in enumerate(op.inputs) if t.producer is None
                                                             and ENCODINGS[t.encoding].build is None])}
    counts: dict[str, dict] = {name: {} for name in params}    # per stored copy: (seeds required at, of them zero)
    zero_inputs = None                                          # why some seed's inputs were not free of zeros
    cotangents = torch.Generator().manual_seed(first_seed)
    for seed in _seeds(first_seed, seeds, params):
        zeros = _zero_inputs(model.executions(list(reading), seed), reading) if reading else None
        zero_inputs = zeros or zero_inputs
        if zeros is not None and not model.inputs_are_data:
            continue
        found = model.gradients([op for ops in lookups.values() for op in ops], params, seed, torch.float64)
        low = model.gradients([], params, seed, torch.float32)
        for name in params:
            if name in unmeasured:
                continue
            support = _support(found, low, name, lookups.get(name, ()), cotangents)
            if not isinstance(support, str):
                support = _without_dead(d.graph.params[name], dead.get(name, ()), support, name in model.transposed)
            if isinstance(support, str):
                unmeasured[name] = support
                continue
            for label, (seen, required) in support.items():
                reads, zeros = counts[name].get(label, (0, 0))
                counts[name][label] = (reads + required, zeros + (required & ~seen))
    unmeasured |= {name: f"{zero_inputs} at every seed, and the inputs are not declared data: a zero there may be "
                         "the data's" for name in params if name not in unmeasured and zero_inputs and not counts[name]}
    flat = {name: [torch.cat([c[k].flatten() for c in counts[name].values()]) for k in (0, 1)]
            for name in params if name not in unmeasured and counts[name]}
    level = ERROR_RATE / max(len(flat), 1) / 2       # the rate's bound and the tail's chance, each
    pooled = _rate_bound(*(torch.cat([f[k] for f in flat.values()]) for k in (0, 1)), level) if flat else None
    margins, partial, failures, observed = {}, {}, {}, {}
    # a proof of a coordinate the seeds witnessed would contradict them: only zeros at every seed, or a parameter
    # some seed left unread, need one
    unread = [name for name in params if name in unmeasured]
    live = model.live() if unread or any(((r > 0) & (z == r)).any() for r, z in flat.values()) else None
    for name in unread:             # a proof refutes whatever the seeds read
        if (proof := _proof(live, d.graph.params[name], dead.get(name, ()))) is not None:
            margins[name], observed[name] = (1 - proof[0] / proof[1],), proof[1]
            failures[name] = proof[2]
    for name, (reads, zeros) in flat.items():
        required, missing = int((reads > 0).sum()), int(((reads > 0) & (zeros == reads)).sum())
        rate = _rate_bound(reads, zeros, level)
        rate = pooled if rate is None else rate
        seen = None
        if missing:
            label, at = next((label, at) for label, (r, z) in counts[name].items()
                             if len(at := ((r > 0) & (z == r)).nonzero()))
            seen = (f"{missing} of {required} required coordinates zero at every seed (first: {label} at "
                    f"{tuple(at[0].tolist())}), on {model.inputs_read}"
                    + ("" if zero_inputs is None else f", declared data; {zero_inputs}"))
        proof = _proof(live, d.graph.params[name], dead.get(name, ()))
        observed[name] = required if proof is None else proof[1]
        if proof is not None and _contradicted(live, counts[name], proof[0], missing, name in lookups):
            raise AssertionError(f"{name}: the seeds witness nonzero coordinates liveness proves dead ({proof[2]})")
        if proof is not None:       # a proof refutes whatever the seeds showed
            margins[name] = (1 - proof[0] / proof[1],)
            failures[name] = proof[2] if seen is None else f"{seen}; {proof[2]}"
        elif not required:
            unmeasured[name] = "no required coordinate executed"
        elif missing and rate is None:
            unmeasured[name] = "no coordinate on the model is witnessed nonzero: no rate of chance zeros to read"
        elif missing and (chance := _chance_tail(reads[reads > 0].numpy(), rate, missing)) >= level:
            margins[name] = (1.0,)
            partial[name] = (f"{missing} of {required} required coordinates zero at every seed, within chance: zeros "
                             f"at {rate:.3g} per seed (the rate's bound) give as many with chance {chance:.3g}; "
                             + _deciding(required, missing, rate, level, int(reads.max())))
        elif missing:               # no proof from the graph: the init's zeros, the data's or a cancellation's
            margins[name] = (1.0,)
            partial[name] = f"{seen}; not proved dead ({live if isinstance(live, str) else 'liveness'})"
        else:
            margins[name] = (1.0,)
    return CheckReading(stated.check, premises, margins, unmeasured, partial, failures, reads=observed)


def _contradicted(live: Liveness, counts: Mapping, dead: int, missing: int, lookup: bool) -> bool:
    """Whether a coordinate ``live`` proves dead was witnessed nonzero: per stored copy where its label is a liveness
    key (the shipped model's), among the required coordinates; else (a module's labels) by count, a necessary check
    only (more proved than zero at every seed), except for a lookup, which requires only the columns its seeds reach."""
    shared = [label for label in counts if label in live.params]
    if not shared:
        return not lookup and dead > missing
    return any((live.proved(label) & (reads > 0) & (zeros < reads)).any()
               for label in shared for reads, zeros in [counts[label]])


def _proof(live: Liveness | str | None, param, rows: tuple) -> tuple[int, int, str] | None:
    """How many of ``param``'s coordinates (over its copies) ``live`` proves dead outside its derived dead ``rows``
    (`_dead_mask`), of how many, and which and why; None: none (or no liveness run: ``live`` None or why not)."""
    if not isinstance(live, Liveness):
        return None
    masks = {key: live.proved(key) for key in live.params if key.rsplit("__", 1)[0] == param.name}
    if rows:
        masks = {key: mask & ~dead if isinstance(dead := _dead_mask(param, rows, mask.shape), torch.Tensor) else mask
                 for key, mask in masks.items()}
    dead = {key: int(mask.sum()) for key, mask in masks.items()}
    if not any(dead.values()):
        return None
    key = next(key for key, count in dead.items() if count)
    total = sum(mask.numel() for mask in masks.values())
    # an invariance's zero is a cancellation: the coordinates are dead in exact arithmetic only
    cancelled = any((mask & live.invariant[key]).any() for key, mask in masks.items() if key in live.invariant)
    return sum(dead.values()), total, (f"liveness proves {sum(dead.values())} of {total} coordinates dead ({key}: "
                                       + "; ".join(str(cut) for cut in live.reasons.get(key, ())) + ")"
                                       + (f"; assumes: {EXACT_CANCELLATION.name}" if cancelled else ""))


def radial_floor(entries: int, dtype: torch.dtype, sums: int = 2) -> float:
    """The rounding floor of an exactly radial u's tangential fraction over ``entries`` recorded in ``dtype`` (unit
    roundoff r): its ``sums`` sums over the statistic (the projection's two dot products, a centred one's two means
    too: sums n r, Higham), its quotient, scaling and difference (3 r), and u's entrywise formation (input over
    statistic, gain, consumer's backward: 3 r)."""
    return (sums * entries + 6) * torch.finfo(dtype).eps / 2


def _radial_margin(op, uses) -> tuple[float, int, str | None]:
    """(the smallest tangential fraction over its `radial_floor` among the statistics of ``uses`` of ``op`` with a
    nonzero output gradient, inf with none; the statistics read; why some use is not read, None: every one is)."""
    smallest, statistics, unread = math.inf, 0, None
    for use in uses:
        if use.grad is None:
            unread = "no loss gradient reaches its output"
            continue
        found = of(op).tangential_fraction(op, use)
        if found is None:
            raise NotImplementedError(f"{op.output.name}: op kind {op.kind!r} states bounded radial share but executes "
                                      "no tangential fraction (`Primitive.tangential_fraction`)")
        fraction, entries, sums = found
        read = fraction[~fraction.isnan()]
        statistics += len(read)
        if len(read):
            smallest = min(smallest, read.min().item() / radial_floor(entries, use.grad.dtype, sums))
    return smallest, statistics, unread


@checks(BOUNDED_RADIAL_SHARE.check)
def bounded_radial_share(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.BOUNDED_RADIAL_SHARE` checked at init: per op stating it, each seed's smallest tangential fraction
    of a sampled statistic's output gradient over its rounding floor (`_radial_margin`); a structurally radial gradient
    (a consumer reading only the output's magnitude) sits at the floor and refutes. Law-free: a tangential part above
    the floor is a witness that what follows reads the output's direction under every input law. A statistic with a
    zero output gradient holds exactly (its backward is zero, as the rule reads it)."""
    premises = op_premises(model.derivation, BOUNDED_RADIAL_SHARE.check)
    ops = list(premises)
    margins: dict[str, list[float]] = {op.output.name: [] for op in ops}
    unmeasured, reads = {}, dict.fromkeys(margins, 0)
    for seed in _seeds(first_seed, seeds, ops):
        found = model.gradients(ops, (), seed)
        for op in ops:
            if isinstance(uses := found.uses[op], str):
                unmeasured.setdefault(op.output.name, uses)
                continue
            smallest, statistics, unread = _radial_margin(op, uses)
            if unread is not None:
                unmeasured.setdefault(op.output.name, unread)
            if statistics:
                margins[op.output.name].append(smallest)
                reads[op.output.name] += statistics
            else:
                unmeasured.setdefault(op.output.name, "no statistic with a nonzero output gradient executed")
    return CheckReading(BOUNDED_RADIAL_SHARE.check, _named(premises), margins, unmeasured, reads=reads)


def _use_gradient(found: GradientPass, name: str, ops) -> list[torch.Tensor] | str:
    """Per stored copy of parameter ``name``, its loss gradient summed over its uses ``ops``' contributions
    (`GradientPass.contribution`; a frozen copy is made to require grad for it), or why none is read (no executed
    use among them)."""
    stored = found.stored[name]
    if isinstance(stored, str) or not stored:
        return stored or NO_COPY
    for _, leaf in stored:
        leaf.requires_grad_(True)
    total, read = [torch.zeros_like(leaf) for _, leaf in stored], False
    for op in ops:
        if isinstance(uses := found.uses[op], str):
            return uses
        for use in uses:
            if use.grad is None:
                return f"{op.output.name}: no loss gradient reaches its output"
            total, read = [t + g for t, g in zip(total, found.contribution(name, use))], True
    return total if read else "no executed use carries a loss gradient to it"


@checks(LOSS_INVARIANT_PARAMETER.check)
def loss_invariant_parameter(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.LOSS_INVARIANT_PARAMETER` checked at init: per parameter held unstepped on it, no entry of its
    loss gradient over its uses (`_use_gradient`) witnessed nonzero at any seed (nonzero in float64 and within its own
    size of the float32 pass's, `_support`'s witness); exact. The gradient, not a finite move (which may re-select a
    router), so it reads the local invariance the statement claims. An invariance resting on other premises
    (`onset.invariant_reliance`: a normaliser's eps dominance) leaves their residue in the gradient: unmeasured, as on
    a module's surrogate loss (`model.surrogate`) or where the model holds no copy of it (one zero at init, its op
    dropped)."""
    d = model.derivation
    premises = param_premises(d, LOSS_INVARIANT_PARAMETER.check, d.unstepped)
    names = list(premises)
    own = (LOSS_INVARIANT_PARAMETER, LOSS_INVARIANT_PARAMETER.remainder)
    relied = {name: [s.name for s in d.unstepped[name] if s not in own] for name in names}
    why = model.surrogate()
    unmeasured = dict.fromkeys(names, why) if why is not None else {
        name: f"its invariance rests on {', '.join(found)}, whose residue its gradient carries"
        for name, found in relied.items() if found}
    ops = {name: param_uses(d.graph, name) for name in names if name not in unmeasured}
    margins: dict[str, list[float]] = {name: [] for name in ops}
    failures, reads = {}, dict.fromkeys(ops, 0)
    for seed in _seeds(first_seed, seeds, ops):
        high, low = (model.gradients([op for found in ops.values() for op in found], list(ops), seed, dtype)
                     for dtype in (torch.float64, torch.float32))
        for name, uses in ops.items():
            grads = [_use_gradient(found, name, uses) for found in (high, low)]
            if unread := next((g for g in grads if isinstance(g, str)), None):
                unmeasured.setdefault(name, unread)
                continue
            seen = sum(int(((g32.to(g64.dtype) - g64).abs() < g64.abs()).sum()) for g64, g32 in zip(*grads))
            nonfinite = sum(int((~torch.isfinite(g)).sum()) for g in grads[0])
            margins[name].append(_exact(not seen and not nonfinite)[0])
            reads[name] += sum(g.numel() for g in grads[0])
            if seen or nonfinite:
                failures.setdefault(name, f"seed {seed}: {seen} entries of its loss gradient witnessed nonzero, "
                                          f"{nonfinite} non-finite")
    return CheckReading(LOSS_INVARIANT_PARAMETER.check, premises, margins, unmeasured, failures=failures, reads=reads)


@checks(LOSS_INVARIANT_SLICE.check)
def loss_invariant_slice(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`parts.LOSS_INVARIANT_SLICE` checked at init: per parameter stating it, no entry of its loss gradient in the
    rows the derivation derives dead (`_dead_mask`) witnessed nonzero at any seed (`_support`'s witness); exact. An
    invariance resting on other premises (the cross-entropy's shift, a normaliser's eps dominance) is unmeasured, as
    in `loss_invariant_parameter`; one resting on none is the graph's own, so a module's surrogate loss reads it."""
    d = model.derivation
    premises = param_premises(d, LOSS_INVARIANT_SLICE.check)
    names = list(premises)
    slices = slices_of(d.graph)
    relied = {slices.parts[part].param: found for part, found in gradient_free_parts(slices).items() if found}
    unmeasured = {name: f"its invariance rests on {', '.join(s.name for s in relied[name])}, whose residue its "
                        "gradient carries" for name in names if name in relied}
    unmeasured |= {name: "its dead rows are not located" for name in names
                   if name not in d.dead_rows and name not in unmeasured}
    params = [name for name in names if name not in unmeasured]
    margins: dict[str, list[float]] = {name: [] for name in params}
    failures, reads = {}, dict.fromkeys(params, 0)
    for seed in _seeds(first_seed, seeds, params):
        high, low = (model.gradients([], params, seed, dtype) for dtype in (torch.float64, torch.float32))
        for name in params:
            support = _support(high, low, name, (), None)
            dead = support if isinstance(support, str) else {
                label: _dead_mask(d.graph.params[name], d.dead_rows[name], seen.shape, name in model.transposed)
                for label, (seen, _) in support.items()}
            if missing := dead if isinstance(dead, str) else next((m for m in dead.values() if isinstance(m, str)),
                                                                   None):
                unmeasured.setdefault(name, missing)
                continue
            if not any(mask.any() for mask in dead.values()):
                unmeasured.setdefault(name, "no stored entry lies in its dead rows")
                continue
            seen = sum(int((support[label][0] & mask).sum()) for label, mask in dead.items())
            margins[name].append(_exact(not seen)[0])
            reads[name] += sum(int(mask.sum()) for mask in dead.values())
            if seen:
                failures.setdefault(name, f"seed {seed}: {seen} entries of its dead rows' loss gradient witnessed "
                                          "nonzero")
    return CheckReading(LOSS_INVARIANT_SLICE.check, premises, margins, unmeasured, failures=failures, reads=reads)


@checks(LOSS_READS_ALL.check)
def loss_reads_all(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`liveness.LOSS_READS_ALL` checked at init: per loss input and returned tensor (by its producer), the finite
    entries of its returned instance (the producer's last execution) witnessed with a nonzero loss gradient at some
    seed: nonzero in float64 and within its own size of the float32 pass's (`_support`'s witness); margin the share
    witnessed. The loss is the declared one, so a gradient at its rounding is an entry it does not read; on a module's
    surrogate loss (`model.surrogate`) unmeasured."""
    graph = model.derivation.graph
    sites = list(dict.fromkeys(t.producer for t in (*graph.loss_inputs, *graph.return_inputs)
                               if t.producer is not None))
    why = model.surrogate()
    unmeasured = {} if why is None else {op.output.name: why for op in sites}
    ops = [op for op in sites if op.output.name not in unmeasured]
    read: dict = {}         # op -> (its finite entries, those witnessed at some seed, non-finite entries, entries)
    for seed in _seeds(first_seed, seeds, ops):
        passes = [model.gradients(ops, (), seed, dtype) for dtype in (torch.float64, torch.float32)]
        for op in ops:          # every seed is read: one unread at a seed keeps what the others refute
            name = op.output.name
            if why := next((p.uses[op] or "it is not executed" for p in passes
                            if isinstance(p.uses[op], str) or not p.uses[op]), None):
                unmeasured.setdefault(name, why)
                continue
            high, low = (p.uses[op][-1] for p in passes)
            if high.grad is None or low.grad is None:
                unmeasured.setdefault(name, "no loss gradient reaches its returned instance")
                continue
            with torch.no_grad():
                finite = torch.isfinite(high.run(list(high.inputs)))
            seen = finite & ((low.grad.to(high.grad.dtype) - high.grad).abs() < high.grad.abs())
            before = read.get(op, (torch.zeros_like(finite), torch.zeros_like(finite), 0, 0))
            read[op] = (before[0] | finite, before[1] | seen, before[2] + int((~finite).sum()),
                        before[3] + finite.numel())
    # the seeds read decide a site some seed left unread too: what they refute stands
    margins, partial_entries, failures, reads = {}, {}, {}, {}
    for op, (finite, seen, nonfinite, entries) in read.items():
        total, missing = int(finite.sum()), int((finite & ~seen).sum())
        margins[op.output.name], reads[op.output.name] = ((total - missing) / total,) if total else (), total
        if nonfinite:
            partial_entries[op.output.name] = f"{nonfinite} of {entries} returned entries non-finite: not read"
        if missing:
            at = tuple((finite & ~seen).nonzero()[0].tolist())
            failures[op.output.name] = (f"{missing} of {total} finite entries carry no loss gradient above their "
                                        f"rounding at any seed (first: {at})")
    return CheckReading(LOSS_READS_ALL.check, dict.fromkeys((op.output.name for op in sites), (LOSS_READS_ALL,)),
                        margins, unmeasured, partial_entries, failures, reads=reads)


def _remainder_margin(op, use: Use) -> float | str:
    """N ||b|| ||mu|| / ||R||_F over one execution of the linear ``op`` (positions j its input's lead rows,
    `_input_rows`; the multiplier k cancels): inf where R = 0 with a nonzero mean part, or why none is read."""
    if use.grad is None:
        return "no loss gradient reaches its output"
    x = _input_rows(op, use.inputs[0]).double()
    y = use.grad.reshape(-1, math.prod(use.grad.shape[use.grad.dim() - len(op.output.dims):])).double()
    mu, b = x.mean(0), y.mean(0)
    mean = len(x) * b.norm().item() * mu.norm().item()
    rest = torch.linalg.matrix_norm(y.T @ (x - mu)).item()
    if mean == rest == 0:
        return "its gradient is zero: no decomposition to read"
    return math.inf if rest == 0 else mean / rest


@checks(CENTERED_REMAINDER.check)
def centred_remainder(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`capture.CENTERED_REMAINDER` checked at init: per parameter whose capture certificate states it (rule B, one
    plain linear use), each seed's smallest `_remainder_margin` over its executions. Exact on the sampled batches. The
    cotangents are the loss's and the inputs the data's: read only where the loss is the user's (`model.surrogate`)
    and the use's inputs are evidence about the user's data (`model.undeclared`)."""
    d = model.derivation
    premises = {name: found for name, c in sorted(d.capture.items())
                if (found := _of(c.stated, CENTERED_REMAINDER.check))}
    uses = {name: param_uses(d.graph, name) for name in premises}
    unmeasured = {name: why for name, ops in uses.items()
                  if (why := model.surrogate() or (None if len(ops) == 1 else f"{len(ops)} uses, not rule B's one")
                      or model.undeclared(ops[0])) is not None}
    read = {name: ops[0] for name, ops in uses.items() if name not in unmeasured}
    margins: dict[str, list[float]] = {name: [] for name in read}
    reads = dict.fromkeys(read, 0)
    for seed in _seeds(first_seed, seeds, read):
        found = model.gradients(list(read.values()), [], seed)
        for name, op in read.items():
            runs = found.uses[op]
            readings = ([runs] if isinstance(runs, str) else
                        [_remainder_margin(op, use) for use in runs] or ["not executed"])
            if unread := next((r for r in readings if isinstance(r, str)), None):
                unmeasured.setdefault(name, unread)         # the executions read keep what they refute
            if read_here := [r for r in readings if not isinstance(r, str)]:
                margins[name].append(min(read_here))
                reads[name] += len(read_here)
    return CheckReading(CENTERED_REMAINDER.check, premises, margins, unmeasured, reads=reads)


# the gradient's rank and spectrum at init (`calculus.FULL_RANK_GRADIENT` and its kin)

def _matrix(model: ShippedModel | UserModule, name: str, label: str, stored: torch.Tensor) -> torch.Tensor | str:
    """Stored copy ``label`` of matrix parameter ``name``'s gradient ``stored`` as its (fan-out, fan-in) matrix, or why
    it is not read as one."""
    param = model.derivation.graph.params[name]
    if param.group_dims:
        return "a stack of member matrices: each member's outer-product terms are not counted"
    if name in model.transposed:
        return stored.T if stored.dim() == 2 else f"{label}: stored transposed in {stored.dim()} axes"
    if stored.dim() != len(param.shape):
        return f"{label}: its {stored.dim()} stored axes are not the parameter's {len(param.shape)}"
    return stored.reshape(math.prod(stored.shape[:len(param.out_dims)]), -1)


def _gradient_matrices(model, name: str, passes: Sequence[GradientPass]) -> tuple[list[tuple], str | None] | str:
    """(per stored copy of parameter ``name`` read: its label, its gradient matrix (`_matrix`, float64) in each of
    ``passes``; why some copy is not read, None: every one is: no gradient reached it, a zero or non-finite one), or
    why none is stored."""
    copies = [found.stored[name] for found in passes]
    if why := next((c for c in copies if isinstance(c, str)), None):
        return why
    if not all(copies):
        return NO_COPY
    out, unread = [], None
    for found in zip(*copies):
        label = found[0][0]
        if any(leaf.grad is None for _, leaf in found):
            unread = unread or f"no gradient reached {label}"
            continue
        matrices = [_matrix(model, name, label, leaf.grad.detach().double()) for _, leaf in found]
        why = next((m for m in matrices if isinstance(m, str)), None) or (
            f"{label}: its gradient is zero: no spectrum to read" if not matrices[0].any() else
            f"{label}: its gradient is not finite: no spectrum to read" if not all(m.isfinite().all() for m in matrices)
            else None)
        if why is not None:
            unread = unread or why
            continue
        out.append((label, *matrices))
    return out, unread


def _input_rows(op, x: torch.Tensor) -> torch.Tensor:
    """One use's executed input ``x`` as the inputs of its outer-product terms, one per row: an id per entry, else
    its features' entries per lead position."""
    if not x.is_floating_point():
        return x.reshape(-1, 1)
    return x.reshape(-1, math.prod(x.shape[x.dim() - len(op.inputs[0].dims):]))


def _distinct_terms(found: GradientPass, name: str, ops) -> dict[str, int] | str:
    """Per stored copy of parameter ``name``: the distinct inputs of the outer-product terms its gradient sums over its
    uses by ``ops`` (`_input_rows` of each use reaching the copy; terms of one input sum to one), or why they are not
    counted (a use whose terms are not one per input row: `input_set.further_uses`)."""
    rows: dict[str, dict] = {label: {} for label, _ in found.stored[name]}     # label -> row width -> input rows
    for op in ops:
        if not of(op).applies_matrix or len(op.inputs) != 1 or further_uses(op) != []:
            return f"{op.output.name}: its use's outer-product terms are not one per input row"
        if isinstance(uses := found.uses[op], str):
            return uses
        for use in uses:
            if use.grad is None:
                continue
            x = _input_rows(op, use.inputs[0])
            for label, grad in zip(rows, found.contribution(name, use)):
                if grad.any():
                    rows[label].setdefault(x.shape[1], []).append(x)
    return {label: sum(len(torch.unique(torch.cat(xs), dim=0)) for xs in widths.values())
            for label, widths in rows.items()}


# a rounding floor between the float64 pass's error and the float32 pass's: their geometric mean, 2^14.5 from each
ROUNDING_FLOOR = math.sqrt(torch.finfo(torch.float64).eps / torch.finfo(torch.float32).eps)


def _rounding_ratios(high: torch.Tensor, low: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(``high``'s singular values (the float64 pass's), its rounding floor over each, inf at an exact zero): below 1
    it is witnessed nonzero. The error is absolute: by Weyl each singular value of the float64 gradient is within
    ||E||_2 of the exact one's, E its rounding, ~(u64 / u32) ||low - high||_2 (the float32 pass's distance, rounding
    scaling with the unit roundoff); the floor is ||low - high||_2 `ROUNDING_FLOOR`, far above an analytically zero
    value's ||E||_2 and far below a tail value s_i ~ u32 s_1, which a per-value comparison with the float32 pass reads
    as zero."""
    s = torch.linalg.svdvals(high)
    floor = torch.linalg.matrix_norm(low.to(high.dtype) - high, 2) * ROUNDING_FLOOR
    return s, torch.where(s > 0, floor / s, math.inf)


def _spectrum_unread(model: ShippedModel | UserModule, stating: Sequence[str]) -> dict[str, str]:
    """Per parameter of ``stating`` whose gradient's spectrum is not the loss's at init, why (`_spectrum_check`)."""
    if (why := model.surrogate()) is not None:
        return dict.fromkeys(stating, why)
    return _zero_at_init(model.derivation, stating)


def _spectrum_check(model: ShippedModel | UserModule, stated: Stated, seeds: int, first_seed: int, read: Callable,
                    terms: bool = False) -> CheckReading:
    """``stated`` checked at init per parameter stating it: each seed's gradient matrices of its stored copies in
    float64 and float32 (`_gradient_matrices`) read by ``read(name, copies, counted)`` to a (margin, failure) or why
    it is unmeasured; ``counted``: with ``terms``, each copy's distinct input rows (`_distinct_terms`), else None. The
    spectrum is the loss's backward's: on a module's surrogate loss (`model.surrogate`) unmeasured, as is a parameter
    whose gradient the graph zeroes at init (`onset`) or that executes a zero gradient."""
    d = model.derivation
    premises = param_premises(d, stated.check)
    stating = list(premises)
    unmeasured = _spectrum_unread(model, stating)
    params = [name for name in stating if name not in unmeasured]
    ops = {name: param_uses(d.graph, name) for name in params} if terms else {}
    margins: dict[str, list[float]] = {name: [] for name in params}
    failures, reads = {}, dict.fromkeys(params, 0)
    for seed in _seeds(first_seed, seeds, params):
        passes = [model.gradients([op for found in ops.values() for op in found], params, seed, torch.float64),
                  model.gradients([], params, seed, torch.float32)]
        for name in params:     # every seed and copy is read: one unread keeps what the others refute
            found = _gradient_matrices(model, name, passes)
            copies, unread = ([], found) if isinstance(found, str) else found
            if unread is not None:
                unmeasured.setdefault(name, unread)
            if not copies:
                continue
            counted = _distinct_terms(passes[0], name, ops[name]) if terms else None
            reading = counted if isinstance(counted, str) else read(name, copies, counted)
            if isinstance(reading, str):
                unmeasured.setdefault(name, reading)
                continue
            margin, why = reading
            margins[name].append(margin)
            reads[name] += len(copies)
            if not margin >= 1:
                failures.setdefault(name, why)
    return CheckReading(stated.check, premises, margins, unmeasured, failures=failures, reads=reads)


def _rank_reach(model: ShippedModel | UserModule, full: bool) -> Callable:
    """The reading of a gradient reaching its counted rank: min(fan_in, fan_out), a centred side one below its size
    (`ParamGeometry.centred`) (``full``; unmeasured where its distinct input rows T fall below the fans, the premise's
    R >= fans not instantiated), else min(T, fans); margin the singular values witnessed (`_rounding_ratios`) over
    it."""
    def read(name, copies, counted):
        centred = model.derivation.params[name].geometry.centred
        side = None if centred is None else centred[0]
        worst = (math.inf, "")
        for label, high, low in copies:
            fans, t = min(high.shape[0] - (side == "out"), high.shape[1] - (side == "in")), counted[label]
            if full and t < fans:
                return (f"{label}: {t} distinct input rows per step at the base build, below its fans' {fans}: "
                        "the full rank is out of reach there")
            need = fans if full else min(t, fans)
            if not need:
                return f"{label}: no outer-product term reaches it"
            seen = int((_rounding_ratios(high, low)[1] < 1).sum())
            worst = min(worst, (seen / need, f"{label}: {seen} of its counted rank {need} singular values above "
                                             "their rounding"), key=lambda m: m[0])
        return worst
    return read


@checks(FULL_RANK_GRADIENT.check)
def full_rank_gradient(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.FULL_RANK_GRADIENT` checked at init (`_rank_reach`)."""
    return _spectrum_check(model, FULL_RANK_GRADIENT, seeds, first_seed, _rank_reach(model, True), terms=True)


@checks(CAPPED_RANK_GRADIENT.check)
def capped_rank_gradient(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.CAPPED_RANK_GRADIENT` and `calculus.RANK_READING` checked at init (`_rank_reach`): a cap's base value
    is unspecified and a read rank's counts bound it above, so the reading is the largest counted rank the executed
    counts allow."""
    return _spectrum_check(model, CAPPED_RANK_GRADIENT, seeds, first_seed, _rank_reach(model, False), terms=True)


def _second_at_floor(name, copies, counted):
    """Margin: the second singular value's rounding ratio (`_rounding_ratios`), at least 1 at or below its floor (0
    above a zero floor); a matrix of one row or column has no second singular value: unmeasured."""
    found = []
    for label, high, low in copies:
        s, ratios = _rounding_ratios(high, low)
        if len(s) < 2:
            return f"{label}: a {tuple(high.shape)} matrix has no second singular value"
        found.append((ratios[1].item(), label, s[1].item()))
    margin, label, second = min(found)
    return margin, f"{label}: its second singular value {second:.3g} is above its rounding floor {second * margin:.3g}"


@checks(RANK_ONE_GRADIENT.check)
def rank_one_gradient(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.RANK_ONE_GRADIENT` checked at init (`_second_at_floor`)."""
    return _spectrum_check(model, RANK_ONE_GRADIENT, seeds, first_seed, _second_at_floor)


def _transform_stating(transform, stated: Stated):
    """The innermost transform ``transform`` holds (itself included) whose assumptions include ``stated``."""
    for f in fields(transform) if is_dataclass(transform) else ():
        inner = getattr(transform, f.name)
        if isinstance(inner, Transform) and stated in inner.assumes:
            return _transform_stating(inner, stated)
    return transform


def _factor_margins(copies, tau: float, side: str) -> tuple[float, str] | str:
    """The smaller of `DENSE_RANK_ONE_FACTOR`'s two margins over ``copies`` of a rank-one gradient a b^T (the leading
    singular pair, the float32 pass's aligned to it): the share of the last-normalised factor's entries witnessed
    nonzero (above its largest entry's distance to the float32 pass's times `ROUNDING_FLOOR`, the absolute floor
    `_rounding_ratios` reads), and the other factor's smallest entry over tau x its mean magnitude; or why the gradient
    has no such factors (its second singular value witnessed, `_rounding_ratios`)."""
    found = []
    for label, high, low in copies:
        (u, s, vh), (ul, sl, vhl) = torch.linalg.svd(high), torch.linalg.svd(low.to(high.dtype))
        if len(s) > 1 and _rounding_ratios(high, low)[1][1] < 1:
            return f"{label}: not rank one at the base build ({RANK_ONE_GRADIENT.name}): no factors a b^T to read"
        sign = torch.sign(u[:, 0] @ ul[:, 0])
        a, b, a_low, b_low = u[:, 0] * s[0], vh[0], ul[:, 0] * sl[0] * sign, vhl[0] * sign
        (last, last_low), other = ((b, b_low), a) if side == "in" else ((a, a_low), b)
        kept = int((last.abs() > (last_low - last).abs().max() * ROUNDING_FLOOR).sum())
        smallest = (other.abs().min() / (tau * other.abs().mean())).item()
        found += [(kept / len(last), f"{label}: {len(last) - kept} of {len(last)} entries of its last-normalised "
                                     "factor at their rounding"),
                  (smallest, f"{label}: its other factor's smallest entry is {smallest:.3g} x tau x its mean")]
    return min(found, key=lambda m: m[0])


@checks(DENSE_RANK_ONE_FACTOR.check)
def dense_rank_one_factor(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`update_norms.DENSE_RANK_ONE_FACTOR` checked at init (`_factor_margins`), at the tau and side of the transform
    stating it."""
    def read(name, copies, counted):
        owner = _transform_stating(model.transform(name), DENSE_RANK_ONE_FACTOR)
        return _factor_margins(copies, owner.tau, owner.side)
    return _spectrum_check(model, DENSE_RANK_ONE_FACTOR, seeds, first_seed, read)


def _linear_margin(name, copies, counted):
    """Margin: a^-K over the largest Frobenius-normalised singular value s_1 / ||G||_F (at least 1 / sqrt(r))."""
    found = [((torch.linalg.matrix_norm(high) / torch.linalg.matrix_norm(high, 2)).item() / NEWTON_SCHULZ_LINEAR_GAIN,
              label) for label, high, _ in copies]
    margin, label = min(found)
    return margin, (f"{label}: s_1 / ||G||_F = {1 / (margin * NEWTON_SCHULZ_LINEAR_GAIN):.3g}, above a^-K = "
                    f"{1 / NEWTON_SCHULZ_LINEAR_GAIN:.3g}")


@checks(ORTHOGONAL_LINEAR_BRANCH.check)
def orthogonal_linear_branch(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`newton_schulz.ORTHOGONAL_LINEAR_BRANCH` checked at init (`_linear_margin`): it holds only where the counted
    rank exceeds a^(2K), so on a base build below that it refutes by arithmetic, which is the reading."""
    return _spectrum_check(model, ORTHOGONAL_LINEAR_BRANCH, seeds, first_seed, _linear_margin)


def _slice_rows(graph, name: str, rows: int) -> dict[str, range] | str:
    """Per row slice of parameter ``name`` (by its reader, `parts.slices_of`), its rows of the ``rows`` of a stored
    copy's matrix: the reader's selected range of the coordinates its path carries from the parameter's one out dim
    (as `parts.split` reads them), or why they are not located."""
    param, found = graph.params[name], {}
    for part in (p for p in slices_of(graph).parts.values() if p.param == name):
        reader = graph.tensors[part.reader].producer
        if len(param.out_dims) != 1 or tuple(reader.inputs[0].dims) != param.out_dims:
            return f"slice {part.reader}: it selects no range of {name}'s one out dim"
        if "select" not in reader.attrs or 0 not in reader.attrs["select"]:
            return f"slice {part.reader}: it selects no range of {name}'s rows"
        lo, hi = (bound * rows for bound in reader.attrs["select"][0])
        if lo.denominator != 1 or hi.denominator != 1:
            return f"slice {part.reader}: its range is not whole rows of {rows}"
        found[part.reader] = range(int(lo), int(hi))
    return found or "no row slice is located"


@checks(ROW_BLOCK_SATURATION.check)
def row_block_saturation(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`newton_schulz.ROW_BLOCK_SATURATION` checked at init: per parameter stating it, per stored copy and row slice
    (`_slice_rows`), the slice gradient's k-th singular value (k its rows; zero past its columns: full row rank) over
    the fused gradient's ||G||_F, over delta; eps, a tuned base constant, is the remainder's. Unread as
    `_spectrum_check`'s."""
    delta = float(NEWTON_SCHULZ_BAND.value("delta"))

    def read(name, copies, counted):
        worst = (math.inf, "")
        for label, g, _ in copies:
            slices = _slice_rows(model.derivation.graph, name, g.shape[0])
            if isinstance(slices, str):
                return slices
            for reader, rows in slices.items():
                s = torch.linalg.svdvals(g[rows.start:rows.stop])
                t = (s[len(rows) - 1].item() if len(rows) <= len(s) else 0.0) / torch.linalg.matrix_norm(g).item()
                worst = min(worst, (t / delta, f"{label}: slice {reader}'s {len(rows)}-th singular value over ||G||_F "
                                               f"is {t:.3g}, below delta = {delta}"), key=lambda m: m[0])
        return worst
    return _spectrum_check(model, ROW_BLOCK_SATURATION, seeds, first_seed, read)


# stepped reads: the executed steps from init, their groups, states and iterates

def _stepped_reading(model: ShippedModel | UserModule, check: Check, premises: Mapping, measure: Callable, *,
                     seeds: int, first_seed: int, dtype: torch.dtype | None = None) -> CheckReading:
    """Per parameter of ``premises``, each seed's ``measure(name, copies)`` of its copies over one executed step
    (`ShippedModel.step`): (a margin, why it fails where below 1, else why some of it is not read, None: all is; the
    observations it rests on), or why none is read. The step is the loss's: on a module's surrogate loss
    (`model.surrogate`) unmeasured, as is a parameter with no stored copy."""
    if (why := model.surrogate()) is not None:
        return CheckReading(check, premises, unmeasured=dict.fromkeys(premises, why))
    margins: dict[str, list[float]] = {name: [] for name in premises}
    unmeasured, partial_reads, failures, reads = {}, {}, {}, dict.fromkeys(premises, 0)
    for seed in _seeds(first_seed, seeds, premises):
        for name, copies in model.step(list(premises), seed, dtype).items():
            reading = copies if isinstance(copies, str) else measure(name, copies) if copies else NO_COPY
            if isinstance(reading, str):
                unmeasured.setdefault(name, reading)
                continue
            margin, note, observed = reading
            margins[name].append(margin)
            reads[name] += observed
            if note is not None:
                (failures if not margin >= 1 else partial_reads).setdefault(name, f"seed {seed}: {note}")
    return CheckReading(check, premises, margins, unmeasured, partial_reads, failures, reads=reads)


def _least(copies, measure: Callable) -> str | tuple[float, str | None, int]:
    """(the least margin ``measure(copy)`` gives over ``copies`` (a (margin, why it fails) each, or why it is not
    read), with its why where below 1; the copies read). A copy not read leaves the reading its reason, unless a read
    copy refutes: what it refutes stands."""
    worst, read, unread = (math.inf, None), 0, None
    for copy in copies:
        found = measure(copy)
        if isinstance(found, str):
            unread = unread or found
            continue
        read += 1
        worst = min(worst, found, key=lambda m: -math.inf if math.isnan(m[0]) else m[0])     # a NaN margin refutes
    if not worst[0] >= 1:
        return worst[0], worst[1], read
    return (worst[0], None, read) if unread is None and read else unread or "no copy is read"


def _eigenbasis_states(state: dict):
    """The rotated steps' states in a parameter's optimizer state (a wrapper's or a stacked member's nested in it)."""
    if "QL" in state:
        yield state
    for value in state.values():
        for inner in value if isinstance(value, list) else (value,):
            if isinstance(inner, dict):
                yield from _eigenbasis_states(inner)


def _clusters(statistic: torch.Tensor, k: int, eps: float, roundoff: float) -> torch.Tensor:
    """Per pair of the ``k`` largest eigenvalues of the symmetric ``statistic`` (ascending, as eigh orders its
    eigenvectors), whether both lie in one cluster the eigensolver does not resolve: a chain of gaps within its
    eigenvalues' backward error, n ``roundoff`` ||statistic + eps I||_2 (Weyl), above that error from zero (a cluster
    at zero is a null space, whose entries are roundoff whatever its basis)."""
    values = torch.linalg.eigvalsh(statistic.double())[-k:]
    floor = len(statistic) * roundoff * (float(values.abs().max()) + eps)
    cluster = torch.cat([torch.ones(1, dtype=torch.bool), values.diff() > floor]).cumsum(0)
    resolved = values > floor
    return (cluster[:, None] == cluster[None, :]) & resolved[:, None] & resolved[None, :]


def _roundoff_margin(copies: list[Stepped]) -> str | tuple[float, str | None, int]:
    """(the smallest eps over the largest off-diagonal rotated gradient entry read, |Q_L^T G Q_R| = sqrt(v / (1 -
    beta2)) at the first step: what the step adds eps to; why some entries are not read). Its diagonal pairs L's and
    R's k-th largest eigenvectors, k <= the smaller fan (eigh's ascending columns); every other entry is roundoff,
    null spaces included, but within a cluster of singular values the eigensolver does not resolve (`_clusters`, on L
    and on R) the eigenspace has no unique basis: its block off the diagonal is rotation freedom, not read. A zero
    rotated diagonal is a zero gradient, nothing to read; a non-finite entry refutes. Its observations: the entries
    read; a copy not read leaves the reading its reason, unless a read one refutes."""
    smallest, free, entries, observed, unread = math.inf, 0, 0, 0, None
    for copy in copies:
        states = list(_eigenbasis_states(copy.state))
        if not states or copy.group is None or not all("L" in state and "R" in state for state in states):
            unread = unread or f"{copy.label}: its executed step keeps no eigenbasis with its statistics"
            continue
        for state in states:
            rotated = (state["v"] / (1 - state["v_beta_product"])).sqrt()
            if not rotated.isfinite().all():
                return 0.0, f"{copy.label}: its rotated second moment is not finite", rotated.numel()
            rows, cols = rotated.shape
            k = min(rows, cols)
            diagonal = (torch.arange(rows - k, rows), torch.arange(cols - k, cols))
            if not rotated[diagonal].any():
                unread = unread or f"{copy.label}: its gradient is zero: no rotated entry to read"
                continue
            roundoff = torch.finfo(state["QL"].dtype).eps / 2
            unresolved = (_clusters(state["L"], k, copy.group["eps"], roundoff)
                          | _clusters(state["R"], k, copy.group["eps"], roundoff))
            unresolved.fill_diagonal_(False)
            read = torch.ones_like(rotated, dtype=torch.bool)
            read[rows - k:, cols - k:] = ~unresolved
            read[diagonal] = False
            free, entries = free + int(unresolved.sum()), entries + rotated.numel() - k
            peak = float(rotated[read].max()) if read.any() else 0.0
            smallest = min(smallest, math.inf if peak == 0 else copy.group["eps"] / peak)     # no roundoff: exact
            observed += int(read.sum())
    if unread is not None and smallest >= 1:
        return unread
    return smallest, (f"{free} of {entries} off-diagonal entries lie within unresolved clusters of singular values: "
                      "rotation freedom, not read" if free else None), observed


@checks(DAMPING_ABOVE_ROUNDOFF.check)
def damping_above_roundoff(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0,
                           dtype: torch.dtype | None = None) -> CheckReading:
    """`DAMPING_ABOVE_ROUNDOFF` checked on one executed step from init (in ``dtype``, the eigenbasis's working dtype
    following it): per parameter stating it, each seed's `_roundoff_margin`. Exact: no statistic, the floor is the
    executed roundoff itself."""
    return _stepped_reading(model, DAMPING_ABOVE_ROUNDOFF.check,
                            param_premises(model.derivation, DAMPING_ABOVE_ROUNDOFF.check),
                            lambda _, copies: _roundoff_margin(copies), seeds=seeds, first_seed=first_seed, dtype=dtype)


def _normal_margin(copies: list[Stepped], fmt) -> str | tuple[float, str | None, int]:
    """The smallest of min nonzero |w + Δ| / min_normal and max / max |w + Δ| over the copies (0 at a non-finite
    stepped value), or why none is read."""
    if all(copy.after.isfinite().all() and not copy.after.any() for copy in copies):
        return "every stepped value is zero"

    def measure(copy):
        if not copy.after.isfinite().all():
            return 0.0, f"{copy.label}: a stepped value is not finite"
        x = copy.after.abs().double()
        nonzero = x[x != 0]
        return (min(nonzero.min().item() / float(fmt.min_normal), float(fmt.max) / nonzero.max().item())
                if len(nonzero) else math.inf), None
    return _least(copies, measure)


@checks(NORMAL_RANGE.check)
def normal_range(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`NORMAL_RANGE` checked on one executed step from init: per record `precision.rounding_noise` states it on in
    the model's storage format (`Stepping.storage`; None: no record), each seed's `_normal_margin` of its parameter's
    stepped values in that format. Exact. Which records state it does not depend on the training scale: the
    identity's is read."""
    d, fmt, check = model.derivation, model.stepping.storage, NORMAL_RANGE.check
    if fmt is not None and model.optimizer is None:
        return CheckReading(check, {name: (NORMAL_RANGE,) for name, r in d.params.items() if r.mu is not None},
                            unmeasured={name: "no optimizer given: its rounding records are not derived"
                                        for name, r in d.params.items() if r.mu is not None})
    noise = {} if fmt is None else rounding_noise(d, model.optimizer, TrainingScale(), fmt)
    premises = {name: found for name, record in sorted(noise.items()) if (found := _of(record.assumes, check))}
    return _stepped_reading(model, check, premises, lambda name, copies: _normal_margin(copies, noise[name].format),
                            seeds=seeds, first_seed=first_seed)


def _free_slice_margin(graph, name: str, readers: Sequence[str], copies: list[Stepped]
                       ) -> str | tuple[float, str | None, int]:
    """Exact (`_exact`): the rows of parameter ``name``'s declared gradient-free slices ``readers`` (`_slice_rows`;
    each stacked member's, `EngineOptimizer.members`) unchanged by the step; an executed gradient nonzero on those rows
    contradicts the graph's proof (`parts.gradient_free_parts`, exact) and refutes. A copy no gradient reaches is read
    only where the slices cover its every row: the graph proves the whole copy gradient-free, so the step's skipping
    it is the slices' own zero (held); else the step reads nothing of the slices (unmeasured). Per copy, as `_least`
    reads them."""
    def measure(copy):
        if copy.group is None:
            return f"{copy.label}: in no param group: not stepped"
        members, rows = EngineOptimizer.members(copy.group, copy.before)
        slices = _slice_rows(graph, name, rows)
        if isinstance(slices, str):
            return slices
        free = torch.zeros(rows, dtype=torch.bool)
        for reader in readers:
            free[slices[reader].start:slices[reader].stop] = True
        if copy.grad is None and not free.all():
            return f"{copy.label}: no gradient reached it, which the graph proves of its gradient-free slices only"
        if copy.grad is not None and (carrying := int(copy.grad.reshape(members, rows, -1)[:, free].ne(0).any(-1)
                                                     .sum())):
            return 0.0, f"{carrying} rows of its declared gradient-free slices carry an executed gradient"
        moved = int((copy.after - copy.before).reshape(members, rows, -1)[:, free].ne(0).any(-1).sum())
        return _exact(not moved)[0], f"{moved} rows of its gradient-free slices moved by the step"
    return _least(copies, measure)


@checks(GRADIENT_FREE_SLICE.check)
def gradient_free_slice(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`GRADIENT_FREE_SLICE` checked on one executed step from init without weight decay (the decay rule's, which
    the statement sets aside): per parameter stating it, each seed's `_free_slice_margin` of its declared
    gradient-free slices. Exact: a gradient-free row takes no update at all."""
    d = model.derivation
    undecayed = replace(model, stepping=replace(model.stepping, base_weight_decay=None))
    slices, free = slices_of(d.graph), {}
    for part, relied in gradient_free_parts(slices).items():
        if relied is None:          # an exact zero; a loss invariance is `loss_invariant_slice`'s
            free.setdefault(slices.parts[part].param, []).append(slices.parts[part].reader)

    def measure(name, copies):
        return _free_slice_margin(d.graph, name, free[name], copies) if name in free else \
            "no gradient-free slice of it is declared"
    return _stepped_reading(undecayed, GRADIENT_FREE_SLICE.check, param_premises(d, GRADIENT_FREE_SLICE.check),
                            measure, seeds=seeds, first_seed=first_seed)


def _state_tensors(state):
    """The floating tensors of an optimizer state (nested dicts and lists included)."""
    for value in state.values() if isinstance(state, dict) else state:
        if isinstance(value, (dict, list, tuple)):
            yield from _state_tensors(value)
        elif isinstance(value, torch.Tensor) and value.is_floating_point():
            yield value


def _zero_product_margin(copies: list[Stepped]) -> str | tuple[float, str | None, int]:
    """Exact (`_exact`): every copy's loss gradient exactly zero, and its executed optimizer state (every floating
    tensor) and stepped values finite: the saddle, not NaN. A copy no gradient reaches is not read."""
    def measure(c):
        if c.grad is None:
            return f"{c.label}: no loss gradient reaches it"
        if c.grad.any():
            return 0.0, f"{c.label}: its loss gradient is not exactly zero"
        if not all(bool(t.isfinite().all()) for t in _state_tensors(c.state)):
            return 0.0, f"{c.label}: its optimizer state is not finite"
        if not c.after.isfinite().all():
            return 0.0, f"{c.label}: a stepped value is not finite"
        return math.inf, None
    return _least(copies, measure)


@checks(ZERO_PRODUCTS.check)
def exact_zero_products(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0,
                        dtype: torch.dtype | None = None) -> CheckReading:
    """`assumptions.ZERO_PRODUCTS` checked on one executed step from init (in ``dtype``; None: float64): per parameter
    stating it, each seed's `_zero_product_margin`. Exact: the saddle holds or the state is not finite."""
    return _stepped_reading(model, ZERO_PRODUCTS.check, param_premises(model.derivation, ZERO_PRODUCTS.check),
                            lambda _, copies: _zero_product_margin(copies), seeds=seeds, first_seed=first_seed,
                            dtype=dtype)


def _decay_failure(stated: Stated, group: dict) -> str | None:
    """Why one copy's rendered ``group`` breaks ``stated`` on its executed keep = 1 - lr wd (None: it holds):
    stationarity needs 0 < lr wd < 1 under decoupled decay, a resonance is keep exactly 0 there."""
    product = group["lr"] * group["weight_decay"]
    decoupled = bool(group["weight_decay"]) and not group["gradient_coupled_l2"]
    if stated == DECAY_STEP_STATIONARITY:
        return None if decoupled and 0 < product < 1 else f"lr wd = {product:g}, decoupled: {decoupled}"
    return "lr wd = 1: keep 1 - lr wd is 0" if decoupled and 1 - product == 0 else None


@checks(DECAY_PRODUCT)
def decay_product(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`DECAY_STEP_STATIONARITY` (per parameter whose rule states it) and `RESONANT_BASE_CONSTANTS` (per ranking op
    stating it, on the parameters its ranked scores are computed from) read exactly on the param groups `model.step`
    renders at ``model.stepping`` (`_decay_failure`). No base weight decay given leaves stationarity unmeasured and
    a resonance absent. Exact: the rendered constants are what every step executes."""
    d = model.derivation
    by_rule = {name: found for name, rule in sorted(model.rules.items()) if (found := _of(rule.assumes, DECAY_PRODUCT))}
    by_op = op_premises(d, DECAY_PRODUCT)
    computing = {**{name: [name] for name in by_rule},
                 **{op.output.name: sorted(upstream_params([ranked(op)]) & d.params.keys()) for op in by_op}}
    premises = {**by_rule, **_named(by_op)}
    stepped = model.step(sorted({name for names in computing.values() for name in names}), seed) if premises else {}
    margins, unmeasured, failures, reads = {}, {}, {}, {}
    for site, items in premises.items():
        if DECAY_STEP_STATIONARITY in items and model.stepping.base_weight_decay is None:
            unmeasured[site] = "no base weight decay given: the rendered groups apply none"
            continue
        copies = [found for name in computing[site] for found in ([stepped[name]] if isinstance(stepped[name], str)
                                                                  else stepped[name] or [NO_COPY])]
        if not copies:
            unmeasured[site] = "no trainable parameter computes its ranked scores"
            continue
        if why := next((c if isinstance(c, str) else f"{c.label}: in no param group" for c in copies
                        if isinstance(c, str) or c.group is None), None):
            unmeasured[site] = why          # the groups read keep what they refute
        grouped = [c for c in copies if not isinstance(c, str) and c.group is not None]
        broken = [f"{c.label}: {why}" for c in grouped for s in items if (why := _decay_failure(s, c.group))]
        margins[site], reads[site] = _exact(not broken), len(grouped)
        if broken:
            failures[site] = broken[0]
    return CheckReading(DECAY_PRODUCT, premises, margins, unmeasured, failures=failures, reads=reads)


def _relative_margin(copies: list[Stepped]) -> str | tuple[float, str | None, int]:
    """RMS(W_0) / RMS(W_1 - W_0), the smallest over the copies (inf where the step did not move it); a zero init has
    no scale to keep: unread."""
    def measure(copy):
        init = copy.before.double().pow(2).mean().sqrt().item()
        moved = (copy.after - copy.before).double().pow(2).mean().sqrt().item()
        if init == 0:
            return f"{copy.label}: a zero init has no scale to keep"
        return (math.inf if moved == 0 else init / moved,
                f"{copy.label}: the step moves it by {moved:.3g} RMS, its init's {init:.3g}")
    return _least(copies, measure)


@checks(RELATIVE_WEIGHT_SCALE.check)
def relative_step_scale(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`relative.RELATIVE_WEIGHT_SCALE` checked on one executed step from init (`_relative_margin`). Exact."""
    return _stepped_reading(model, RELATIVE_WEIGHT_SCALE.check,
                            param_premises(model.derivation, RELATIVE_WEIGHT_SCALE.check),
                            lambda _, copies: _relative_margin(copies), seeds=seeds, first_seed=first_seed)


def _slow_moment_margin(copies: list[Stepped]) -> str | tuple[float, str | None, int]:
    """beta2 / beta3^2 at each copy's executed group, beta3 the slow EMA's past its warmup (its largest), the smallest
    over the copies; a second moment other than the per-entry one, or beta2 outside (0, 1), is not read."""
    def measure(copy):
        if copy.group is None:
            return f"{copy.label}: in no param group: not stepped"
        owner = _transform_stating(copy.group["transform"], ADEMAMIX_SLOW_BOUND)
        beta1, beta2 = copy.group["betas"]
        if owner.inner.moment != "entry":
            return f"{copy.label}: its {owner.inner.moment} second moment: beta3^2 < beta2 does not bound the slow term"
        if not 0 < beta2 < 1:
            return f"{copy.label}: beta2 = {beta2} is outside (0, 1)"
        beta3 = owner.mixture(owner.warmup, beta1)[1]
        return (math.inf if beta3 == 0 else beta2 / beta3 ** 2,
                f"{copy.label}: beta3^2 = {beta3 ** 2:.6g} is at least beta2 = {beta2}")
    return _least(copies, measure)


@checks(ADEMAMIX_SLOW_BOUND.check)
def ademamix_slow_moment_bound(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`filter_transforms.ADEMAMIX_SLOW_BOUND` checked on the groups one executed step from init runs
    (`_slow_moment_margin`). Exact: the betas are configuration, so one seed reads them."""
    return _stepped_reading(model, ADEMAMIX_SLOW_BOUND.check,
                            param_premises(model.derivation, ADEMAMIX_SLOW_BOUND.check),
                            lambda _, copies: _slow_moment_margin(copies), seeds=1, first_seed=seed)


def _tangent_margin(copies: list[Stepped]) -> str | tuple[float, str | None, int]:
    """The smallest tangent share over its floor, max(the projection's modelled rounding, the gradient's dtype unit
    roundoff), that the executed tangent steps recorded (`tangent.steepest`; a stacked member's each), or why none is
    read: a copy with no loss gradient, or one zero (its tangent part is exactly zero: nothing to step)."""
    def measure(copy):
        if copy.grad is None or not copy.grad.any():
            return f"{copy.label}: its loss gradient is zero: no tangent part to read"
        states = copy.state.get("members", [copy.state])
        if not all("tangent_share" in state for state in states):
            return f"{copy.label}: its executed step is no tangent step"
        floor_dtype = torch.finfo(copy.grad.dtype).eps / 2
        floors = [max(state["tangent_rounding"], floor_dtype) for state in states]
        return min(((state["tangent_share"] / floor, f"{copy.label}: tangent share {state['tangent_share']:.3g} below "
                                                     f"its floor {floor:.3g}") for state, floor in zip(states, floors)),
                   key=lambda m: m[0], default=(math.inf, None))
    return _least(copies, measure)


@checks(TANGENT_STEP.check)
def tangent_share(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.TANGENT_STEP` checked on one executed step from init (`_tangent_margin`). Exact on the executed
    step."""
    return _stepped_reading(model, TANGENT_STEP.check, param_premises(model.derivation, TANGENT_STEP.check),
                            lambda _, copies: _tangent_margin(copies), seeds=seeds, first_seed=first_seed)


def _sphere_norms(leaf: torch.Tensor, group: dict) -> torch.Tensor:
    """The norms a sphere group retracts ``leaf`` to (`EngineOptimizer._retract`: per member, per matrix or row)."""
    members, rows = EngineOptimizer.members(group, leaf)
    view = leaf.detach().double().reshape(members, rows, -1)
    return torch.stack([EngineOptimizer._norms(m, group["per"], group["side"]).flatten() for m in view])


def _radius_margin(init: torch.Tensor, iterates: Sequence[torch.Tensor], group: dict) -> tuple[float, str | None]:
    """(the rounding floor over the largest |norm / radius - 1| of the ``iterates`` (a radius 0: its norm itself),
    radius the init's norm as ``group`` retracts it; why it fails where below 1). Floor: the retraction's one rounding
    per entry and each norm's sum over its entries (n r each, Higham)."""
    radius = _sphere_norms(init, group)
    floor = (init.numel() // radius.numel() + 2) * torch.finfo(init.dtype).eps
    worst, at = 0.0, 0
    for step, x in enumerate(iterates, 1):
        norms = _sphere_norms(x, group)
        off = torch.where(radius > 0, (norms / torch.where(radius > 0, radius, 1) - 1).abs(), norms)
        if not torch.isfinite(off).all():
            return 0.0, f"its iterate after step {step} is not finite"
        if (found := off.max().item()) > worst:
            worst, at = found, step
    margin = math.inf if worst == 0 else floor / worst
    return margin, (f"after step {at} a norm is off its radius by {worst:.3g} (relative), past rounding {floor:.3g}"
                    if margin < 1 else None)


@checks(RAW_SPHERE_ON_RADIUS.check)
def sphere_iterates_on_radius(model: ShippedModel | UserModule, *, seeds: int = 2, first_seed: int = 0,
                              steps: int = FIRST_STEPS) -> CheckReading:
    """`assumptions.RAW_SPHERE_ON_RADIUS` read exactly over ``steps`` steps from init at the user's stepping: per
    parameter stating it, per stored copy, its iterate after each step against its init norm as its executed sphere
    group retracts it (`_radius_margin`). Exact to rounding: no statistic. On a module's surrogate loss unmeasured."""
    premises = param_premises(model.derivation, RAW_SPHERE_ON_RADIUS.check)
    if (why := model.surrogate()) is not None:
        return CheckReading(RAW_SPHERE_ON_RADIUS.check, premises, unmeasured=dict.fromkeys(premises, why))
    names = list(premises)
    margins: dict[str, list[float]] = {name: [] for name in names}
    unmeasured, failures, reads = {}, {}, dict.fromkeys(names, 0)
    for seed in _seeds(first_seed, seeds, names):
        first = model.step(names, seed)
        later = [model.gradients([], names, seed, steps=t).stored for t in range(1, steps + 1)]
        for name in names:
            copies = first[name]
            if isinstance(copies, str) or not copies:
                unmeasured.setdefault(name, copies or NO_COPY)
                continue
            for copy in copies:     # every copy is read: one unread keeps what the others refute
                if copy.group is None or not copy.group["sphere"]:
                    unmeasured.setdefault(name, f"{copy.label}: not in a sphere group")
                    continue
                iterates = [None if isinstance(found[name], str) else dict(found[name]).get(copy.label)
                            for found in later]
                if any(x is None for x in iterates):
                    unmeasured.setdefault(name, f"{copy.label}: not stored after every step")
                    continue
                margin, note = _radius_margin(copy.before, iterates, copy.group)
                margins[name].append(margin)
                reads[name] += len(iterates)
                if note is not None:
                    failures.setdefault(name, f"seed {seed}, {copy.label}: {note}")
    unmeasured |= {name: f"no iterate is read over {steps} steps" for name, found in margins.items()
                   if found and not reads[name] and name not in unmeasured}
    return CheckReading(RAW_SPHERE_ON_RADIUS.check, premises, margins, unmeasured, failures=failures, reads=reads)


def _route_weights(op, scores: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The route ``op``'s weights on its selected members ``index`` at ``scores`` (`torch_ops.route`, unscaled)."""
    w = scores.gather(-1, index)
    return w / w.sum(-1, keepdim=True) if op.attrs["normalize"] else w


def _unread_selection(op, ctx) -> str | None:
    """Why route ``op``'s executed selection is not read off its recorded inputs (`route.executed_selection`): on a
    module (``ctx`` None) it selects on its scores plus a bias its executions do not record. None: it is read."""
    if ctx is None and op.attrs["selection_bias"]:
        return "the module selects on its scores plus a bias its executions do not record"
    return None


def descent_products(op, before: Use, after: Use) -> tuple[torch.Tensor, int]:
    """(per sampled position keeping its selection over the step, each selected member's dw_e <g, v_e - u>: dw the
    weights' change from ``before`` to ``after`` (one route execution at init and after the step, same inputs), g the
    init's output gradient, u the weighted output where the weights are normalised, else 0; the positions read)."""
    scores, values, grad = (x.double() for x in (before.inputs[0], before.inputs[1], before.grad))
    index = executed_selection(op, before.inputs, before.ctx)
    kept = (executed_selection(op, after.inputs, after.ctx).sort(-1).values == index.sort(-1).values).all(-1)
    weights = _route_weights(op, scores, index)
    dw = _route_weights(op, after.inputs[0].double(), index) - weights
    lead = scores.dim() - 1
    flat = values.reshape(*values.shape[:lead + 1], -1)
    chosen = flat.gather(lead, index.unsqueeze(-1).expand(*index.shape, flat.shape[-1]))      # (..., k, D)
    if op.attrs["normalize"]:
        chosen = chosen - (weights.unsqueeze(-1) * chosen).sum(-2, keepdim=True)
    products = dw * (chosen * grad.reshape(*grad.shape[:lead], 1, -1)).sum(-1)
    return products[kept].reshape(-1, index.shape[-1]), int(kept.sum())


def _mixed_signs(products: torch.Tensor) -> int:
    """The positions (rows of ``products``) whose products take both signs beyond float64 rounding (64 eps of the
    position's largest)."""
    floor = 64 * torch.finfo(torch.float64).eps * products.abs().amax(-1, keepdim=True)
    return int(((products > floor).any(-1) & (products < -floor).any(-1)).sum())


@checks(ROUTER_OWN_DESCENT.check)
def router_own_descent(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.ROUTER_OWN_DESCENT` read exactly over the first executed step: per route stating it, each seed's
    products (`descent_products`, its init and stepped executions on the seed's inputs) one-signed at every position
    read (`_mixed_signs`): margin inf, else 0. Positions whose selection the step changes are out of the premise
    (excluded). On a
    module's surrogate loss unmeasured, as is a route read where its inputs are no evidence of the user's data."""
    premises = op_premises(model.derivation, ROUTER_OWN_DESCENT.check)
    names = {op.output.name: op for op in premises}
    if (why := model.surrogate()) is not None:
        return CheckReading(ROUTER_OWN_DESCENT.check, _named(premises), unmeasured=dict.fromkeys(names, why))
    unmeasured = {name: why for name, op in names.items() if (why := model.undeclared(op)) is not None}
    read = [op for name, op in names.items() if name not in unmeasured]
    margins: dict[str, list[float]] = {op.output.name: [] for op in read}
    failures, dropped, reads = {}, {op.output.name: [0, 0] for op in read}, {op.output.name: 0 for op in read}
    for seed in _seeds(first_seed, seeds, read):
        passes = [model.gradients(read, [], seed, steps=steps).uses for steps in (0, 1)]
        for op in read:
            name, (before, after) = op.output.name, (found[op] for found in passes)
            if isinstance(before, str) or isinstance(after, str) or not before or before[0].grad is None:
                unmeasured.setdefault(name, before if isinstance(before, str) else
                                      after if isinstance(after, str) else "no loss gradient reaches it")
                continue
            if (why := _unread_selection(op, before[0].ctx)) is not None:
                unmeasured.setdefault(name, why)
                continue
            for b, a in zip(before, after):
                products, kept = descent_products(op, b, a)
                dropped[name][0] += b.inputs[0][..., 0].numel() - kept
                dropped[name][1] += b.inputs[0][..., 0].numel()
                reads[name] += kept
                mixed = _mixed_signs(products)
                margins[name].append(0.0 if mixed else math.inf)
                if mixed:
                    failures.setdefault(name, f"seed {seed}: {mixed} of {kept} positions mix signs")
    excluded = {name: f"{lost} of {total} positions change their selection over the step"
                for name, (lost, total) in dropped.items() if lost}
    unmeasured |= {name: "every sampled position changes its selection over the step: none is read"
                   for name, found in margins.items() if found and not reads[name] and name not in unmeasured}
    return CheckReading(ROUTER_OWN_DESCENT.check, _named(premises), margins, unmeasured, failures=failures,
                        excluded=excluded, reads=reads)


def _recording(owner: Transform, log: list) -> Transform:
    """``owner`` executing as itself, appending each call's (gradient, weight, betas, eps) to ``log``."""
    recording = replace(owner)    # an instance attribute, not a subclass: subclasses register as transforms

    def execute(g, state, t, betas, eps, *, weight=None):
        log.append((g, weight, betas, eps))
        return type(owner).execute(recording, g, state, t, betas, eps, weight=weight)
    object.__setattr__(recording, "execute", execute)
    return recording


def _swapped(node, owner: Transform, new: Transform):
    """The transform tree ``node`` with ``owner`` (by identity) replaced by ``new``."""
    if node is owner:
        return new
    if not is_dataclass(node):
        return node
    changed = {f.name: found for f in fields(node) if f.init and isinstance(value := getattr(node, f.name), Transform)
               and (found := _swapped(value, owner, new)) is not value}
    return replace(node, **changed) if changed else node


def _step_reads(copy: Stepped) -> tuple[torch.Tensor, torch.Tensor] | str:
    """(the gradient and weight ``copy``'s group's transform reads in its first step from init, as
    `EngineOptimizer.step` runs it: decoupled decay on the weight, coupled L2 on the gradient), or why it runs none."""
    group = copy.group
    if group is None:
        return f"{copy.label}: in no param group: not stepped"
    if copy.grad is None:
        return f"{copy.label}: no loss gradient reaches it"
    if group["step"] == ManifoldStep.TANGENT.value:
        return f"{copy.label}: a tangent step runs the transform's filter alone, not its step"
    grad, weight, decay = copy.grad, copy.before, group["weight_decay"]
    if decay and group["gradient_coupled_l2"]:
        grad = grad + decay * weight
    elif decay:
        weight = weight * (1 - group["lr"] * decay)
    return grad, weight


def _first_inputs(copy: Stepped, stated: Stated) -> tuple[Transform, list[tuple]] | str:
    """(the transform of ``copy``'s group stating ``stated`` (`_transform_stating`), the (gradient, weight, betas, eps)
    of each of its executions in the copy's first step from init), or why none is read: the group's step replayed on a
    fresh state, which the first step's is, per member (`_step_reads`), the owner recording its own inputs."""
    read = _step_reads(copy)
    if isinstance(read, str):
        return read
    group, (grad, weight) = copy.group, read
    owner = _transform_stating(group["transform"], stated)
    if stated not in owner.assumes:
        return f"{copy.label}: its group's transform {group['transform'].name} does not state it"
    log = []
    top = _swapped(group["transform"], owner, _recording(owner, log))
    members, rows = EngineOptimizer.members(group, copy.before)
    for g, w in zip(grad.reshape(members, rows, -1), weight.reshape(members, rows, -1)):
        top.execute(g, {}, 1, group["betas"], group.get("eps"), weight=w)
    return (owner, log) if log else f"{copy.label}: its group's step does not execute {owner.name}"


def _first_step_check(model: ShippedModel | UserModule, stated: Stated, measure: Callable, seeds: int,
                      first_seed: int) -> CheckReading:
    """``stated`` checked on one executed step from init, per parameter stating it: each seed's smallest
    ``measure(owner, inputs, label)`` over its copies' replayed inputs (`_first_inputs`), a (margin, why it fails) or
    why it is not read. A parameter whose gradient the graph zeroes at init (`_zero_at_init`) takes no first step to
    read."""
    def read_copy(copy):
        found = _first_inputs(copy, stated)
        return found if isinstance(found, str) else measure(*found, copy.label)
    premises = param_premises(model.derivation, stated.check)
    zero = _zero_at_init(model.derivation, premises)
    return _stepped_reading(model, stated.check, premises,
                            lambda name, copies: zero.get(name) or _least(copies, read_copy), seeds=seeds,
                            first_seed=first_seed)


def _in_branch(owner, inputs, label):
    """Margin: the fewest singular directions of a member's Newton-Schulz input with t = s / (||M||_F + eps) >= delta
    (at least one holds)."""
    delta, counts = float(NEWTON_SCHULZ_BAND.value("delta")), []
    for g, _, betas, eps in inputs:
        m = owner.filtered(g, {}, betas).double()
        counts.append(int((torch.linalg.svdvals(m) / (torch.linalg.matrix_norm(m) + (eps or 0.0)) >= delta).sum()))
    return min(counts), f"{label}: a member's Newton-Schulz input has no singular direction at t >= {delta}"


@checks(SATURATED_BRANCH)
def saturated_newton_schulz_branch(model: ShippedModel | UserModule, *, seeds: int = 3,
                                   first_seed: int = 0) -> CheckReading:
    """`newton_schulz.orthogonal_saturated_branch` checked on one executed step from init (`_in_branch`). Exact."""
    return _first_step_check(model, orthogonal_saturated_branch(), _in_branch, seeds, first_seed)


def _clip_margin(owner, inputs, label):
    """Margin: d over the largest RMS of a member's inner update (inf at a zero update)."""
    rms = max(float(scaled_l2(owner._inner_step(g, {}, 1, betas, eps, w), mean=True)[1]) for g, w, betas, eps in inputs)
    return (math.inf if rms == 0 else owner.d / rms), f"{label}: its inner update's RMS {rms:.3g} exceeds d = {owner.d}"


@checks(UPDATE_CLIPPING.check)
def clip_inactive(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`update_norms.UPDATE_CLIPPING` checked on one executed step from init (`_clip_margin`). Exact."""
    return _first_step_check(model, UPDATE_CLIPPING, _clip_margin, seeds, first_seed)


_ADDS = frozenset({torch.add, torch.Tensor.add, torch.Tensor.add_, torch.Tensor.__add__, torch.Tensor.__radd__,
                   torch.Tensor.__iadd__})


_SCALINGS = frozenset({torch.mul, torch.Tensor.mul, torch.Tensor.__mul__, torch.Tensor.__rmul__, torch.div,
                       torch.Tensor.div, torch.Tensor.__truediv__})


class DampingTrace(torch.Tensor):
    """A group's eps as a step's own code executes it: each (quantity, term) where the code adds the term, eps or a
    multiple of it, to a quantity is appended to ``added``; a multiple stays traced, anything else is untraced."""
    added: list

    @staticmethod
    def of(eps: float, added: list) -> DampingTrace:
        traced = torch.Tensor._make_subclass(DampingTrace, torch.tensor(float(eps), dtype=torch.float64))
        traced.added = added
        return traced

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        added = next(a.added for a in tree_flatten((args, kwargs or {}))[0] if isinstance(a, DampingTrace))
        if func in _ADDS and len(args) == 2 and all(isinstance(a, torch.Tensor) for a in args):
            terms = [a for a in args if isinstance(a, DampingTrace)]
            if len(terms) == 1:        # recorded before an in-place add changes the quantity
                quantity = next(a for a in args if not isinstance(a, DampingTrace))
                added.append((quantity.detach().clone(), terms[0].as_subclass(torch.Tensor).detach().clone()))
        with torch._C.DisableTorchFunctionSubclass():
            out = func(*args, **(kwargs or {}))
        if func in _SCALINGS and isinstance(out, torch.Tensor):
            out = out.as_subclass(DampingTrace)
            out.added = added
        return out


def _rms(x: torch.Tensor) -> float:
    return x.double().pow(2).mean().sqrt().item()


def _guard_margin(owner, inputs, label):
    """Margin: the smallest RMS of a quantity the owner's executed step adds eps to (`DampingTrace`) over that of the
    term added, both where the term is nonzero (eps I: a Gram's diagonal)."""
    worst = math.inf
    for g, w, betas, eps in inputs:
        if not eps:
            return f"{label}: its group has no eps"
        added = []
        owner.execute(g, {}, 1, betas, DampingTrace.of(eps, added), weight=w)
        if not added:
            return f"{label}: its step adds eps to nothing"
        for quantity, term in added:
            quantity, term = torch.broadcast_tensors(quantity, term)
            size = _rms(quantity[term != 0])
            if size == 0:
                return f"{label}: a quantity its step damps is zero: nothing to guard"
            worst = min(worst, size / _rms(term[term != 0]))
    return worst, f"{label}: eps exceeds the RMS of a quantity its step adds it to"


@checks(SHARED_DAMPING.check)
def damping_guard(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.SHARED_DAMPING` checked on one executed step from init (`_guard_margin`, every quantity the step's own
    code adds eps to). Exact."""
    return _first_step_check(model, SHARED_DAMPING, _guard_margin, seeds, first_seed)


# The statistical checks: each is one multiplicity family, its tests on one model sharing `ERROR_RATE` split
# Bonferroni (`_level`); its sampling units are independent draws (seeds, those with distinct data where data repeat);
# where it does not reject, its power at its stated alternative must reach POWER, else the site is inconclusive.

NULL_DRAWS = 20000          # fixed-seed draws of a Monte-Carlo null


POWER_DRAWS = 400           # fixed-seed samples of a test's alternative, each tested on 20 / level null draws


EXACT_FLIPS = 12            # up to this many units a sign-flip power enumerates every flip


POWER = 0.8                 # a statistical check's least power at its alternative: below it, inconclusive


ALTERNATIVE = 1.5           # each check's alternative: the second moment its premise sets, times this


# a `mean_test`'s seeds: n values at its alternative have chance (1 / ALTERNATIVE)^n under a two-point null, 3e-4 at 20
MEAN_SEEDS = 20


# a `mean_test`'s shares of its largest stake, averaged: the full grows fastest, the half survives a seed at its bound
STAKES = (0.5, 1.0)


KEY_AXIS = 2                # of executed scores and weights, (batch, queries, keys, *dims) (`softmax.softmax`)


class Randomisation(NamedTuple):
    """A randomisation test: its ``observed`` statistic, ``null(rng, n)`` giving n null statistics over ``units``
    entries each (a NaN one: a draw the sampling would not keep), and ``power(level)``, its chance to reject at
    ``level`` against its stated alternative, each alternative sample tested against its own null."""
    observed: float
    null: Callable
    units: int
    power: Callable

    def p_value(self, level: float) -> float:
        """Its one-sided Monte-Carlo p-value over the null draws it takes at ``level``."""
        return _p_value(self.observed, _draws(self.null, _null_draws(level), self.units))


def _level(tests: int) -> float:
    """A statistical check's per-test level: `ERROR_RATE` split Bonferroni over its ``tests`` on one model."""
    return ERROR_RATE / max(tests, 1)


def _null_draws(level: float, least: int = NULL_DRAWS) -> int:
    return max(least, math.ceil(20 / level))      # its smallest p well below the level


def _draws(draw: Callable, total: int, units: int) -> np.ndarray:
    """``total`` statistics ``draw(rng, n)`` gives n at a time over ``units`` entries each, NaNs dropped: fixed-seed,
    in chunks."""
    rng, chunk = np.random.default_rng(0), max(1, 2 ** 22 // max(units, 1))
    found = np.concatenate([np.asarray(draw(rng, min(chunk, total - start)), dtype=np.float64)
                            for start in range(0, total, chunk)])
    return found[~np.isnan(found)]


def _p_value(observed: float, found: np.ndarray) -> float:
    """The one-sided Monte-Carlo p-value of ``observed`` among null statistics ``found``."""
    return (1 + int((found >= observed).sum())) / (1 + found.size)


def _tested(tests: Mapping) -> tuple[dict, dict]:
    """(per key of ``tests`` (key -> its `Randomisation`), its margin p / level, the family's level over the tests
    (`_level`); per key not rejected at a power below `POWER`, why)."""
    level = _level(len(tests))
    margins, inconclusive = {}, {}
    for key, test in tests.items():
        p = test.p_value(level)
        margins[key] = p / level
        if p >= level and (power := test.power(level)) < POWER:
            inconclusive[key] = _underpowered(test, power, level)
    return margins, inconclusive


def _low_power(power: float, level: float) -> str:
    """Why a non-rejection at ``power`` below `POWER` is inconclusive."""
    return (f"not rejected at power {power:.2f} below {POWER} against its alternative (x{ALTERNATIVE}) at the level "
            f"{level:.3g}")


def _underpowered(test, power: float, level: float) -> str:
    """Why ``test``'s non-rejection is inconclusive; for a `MeanTest` whose seeds cannot reach ``level`` (each at its
    most favourable bound), the seeds that would, or that none would."""
    why = _low_power(power, level)
    if not isinstance(test, MeanTest) or (least := _least_p(test, test.units)) < level:
        return why
    if (need := _seeds_needed(test, level)) is None:
        return f"{why}; no seed's bounds allow a bet that grows: no seed count reaches the level"
    return f"{why}; {test.units} seeds reach p {least:.2g} at best, {need} would"


def _growth(test) -> float:
    """The fastest per-seed growth a bet on ``test``'s bounds allows: upper / -lower at a seed's upper bound, and for a
    two-sided test -lower / upper at its lower one, over the seeds; 0 where no bet grows (no lower < 0 < upper)."""
    ratios = [r for lo, hi in test.bounds if lo < 0 < hi for r in (hi / -lo, -lo / hi)[:test.sides]]
    return max(ratios, default=0.0)


def _least_p(test, seeds: int) -> float:
    """``test``'s p over ``seeds`` seeds each at the bound where its bet grows fastest (`_growth`): the least that
    many seeds reach (`_betting_p` in closed form)."""
    ratio = _growth(test)
    with np.errstate(over="ignore"):
        capital = np.mean([np.exp(seeds * np.log1p(share * ratio)) for share in STAKES])
    return float(min(1.0, test.sides / capital))


def _seeds_needed(test, level: float) -> int | None:
    """The fewest seeds at which `_least_p` is below ``level`` (bisected: it falls with the seeds), more than
    ``test``'s own; None where no bet grows. Finite otherwise: the full stake's capital alone, (1 + growth)^n / 2,
    passes sides / level by ``most`` (one seed spare for rounding)."""
    if not (ratio := _growth(test)) > 0:
        return None
    low, most = test.units, math.floor(math.log(2 * test.sides / level) / math.log1p(ratio)) + 2
    while most - low > 1:
        mid = (low + most) // 2
        low, most = (low, mid) if _least_p(test, mid) < level else (mid, most)
    return most


def _shown(tests: Mapping, what: str) -> tuple[dict, dict, dict]:
    """For tests whose null is their premise's failure (a rejection shows ``what``): per key of ``tests``, its margin
    level / p (at least 1: a non-rejection refutes nothing), the family's level over the tests (`_level`); per key not
    rejected at a power of at least `POWER`, why it is not shown (partial); per key not rejected below it, why
    (inconclusive)."""
    level = _level(len(tests))
    margins, partial, inconclusive = {}, {}, {}
    for key, test in tests.items():
        p = test.p_value(level)
        margins[key] = (max(level / p, 1.0),)
        if p < level:
            continue
        if (power := test.power(level)) < POWER:
            inconclusive[key] = _underpowered(test, power, level)
        else:
            partial[key] = (f"{what} not shown on {test.units} seeds with distinct data: p = {p:.3g} not below the "
                            f"level {level:.3g}")
    return margins, partial, inconclusive


def _by_site(margins: Mapping, inconclusive: Mapping, keys: Mapping, units: Mapping) -> tuple[dict, dict, dict]:
    """(per site of ``keys`` (site -> the test keys it rests on), the least margin of its tests read; per site one of
    whose tests is inconclusive, why; per site, the most units (seeds) a test of it read, ``units`` per key)."""
    out, why, reads = {}, {}, {}
    for site, found in keys.items():
        if read := [k for k in found if k in margins]:
            out[site], reads[site] = (min(margins[k] for k in read),), max(units[k] for k in read)
            if causes := [inconclusive[k] for k in read if k in inconclusive]:
                why[site] = "; ".join(dict.fromkeys(causes))
    return out, why, reads


def _signs(rng, *shape) -> np.ndarray:
    return rng.choice((-1.0, 1.0), shape)


def sign_flip_test(values, shifts, sides: int) -> Randomisation:
    """The `Randomisation` of independent seeds' ``values`` under independent sign flips of each, sign-symmetric about 0
    under the null: exact where the premise is that symmetry, never a test of a mean alone (a skewed zero-mean law
    rejects far above the level; `mean_test` is that test). The sum (``sides`` 1) or its size (2). Its alternative:
    each value's deviation from their mean (the seeds' own spread) sign-flipped at random and shifted by its
    ``shifts``, each sample tested against every flip of itself (`EXACT_FLIPS`, else as many random ones)."""
    v, shift = np.asarray(values, dtype=np.float64), np.asarray(shifts, dtype=np.float64)
    fold = np.abs if sides == 2 else np.asarray

    def power(level):
        rng = np.random.default_rng(1)
        exact = v.size <= EXACT_FLIPS
        flips = (np.array(list(itertools.product((1.0, -1.0), repeat=v.size))) if exact else
                 _signs(rng, 2 ** EXACT_FLIPS, v.size))
        drawn = _signs(rng, POWER_DRAWS, v.size) * (v - v.mean()) + shift
        beyond = (fold(drawn @ flips.T) >= fold(drawn.sum(1))[:, None]).sum(1)
        p = beyond / len(flips) if exact else (1 + beyond) / (1 + len(flips))     # exact: the identity is a flip
        return float((p < level).mean())
    return Randomisation(float(fold(v.sum())), lambda rng, n: fold(_signs(rng, n, v.size) @ v), v.size, power)


def _stake(bound: np.ndarray) -> np.ndarray:
    """The largest stake -1 / bound a bet against values reaching ``bound`` allows (none at a bound of 0)."""
    return np.divide(-1.0, bound, out=np.zeros_like(bound), where=bound != 0)


def _betting_p(x: np.ndarray, lower: np.ndarray, upper: np.ndarray, sides: int) -> np.ndarray:
    """Per row of seeds' statistics ``x`` (each within its [``lower``, ``upper``] about 0), `MeanTest`'s p-value."""
    x = np.clip(x, lower, upper)

    def capital(stake):         # the mean of the half and the full stake's capitals
        with np.errstate(divide="ignore", over="ignore"):
            return np.mean([np.exp(np.log1p(share * x * stake).sum(-1)) for share in STAKES], axis=0)
    found = capital(_stake(lower)) if sides == 1 else np.maximum(capital(_stake(lower)), capital(_stake(upper)))
    return np.minimum(1.0, sides / found)


class MeanTest(NamedTuple):
    """An exact test that independent seeds' ``values``, each within its ``bounds`` about 0, have mean at most 0
    (``sides`` 1) or 0 (2): p = sides over the capital of `STAKES` of the largest bet the bounds allow (Markov). Its
    alternative: ``deviations`` (None: the values' about their mean) sign-flipped at random, each shifted by its
    ``shifts``."""
    values: tuple
    bounds: tuple
    shifts: tuple
    sides: int
    deviations: tuple | None = None

    @property
    def units(self) -> int:
        return len(self.values)

    def p_value(self, level: float) -> float:
        """Its p-value (exact: ``level`` sets no draws)."""
        lower, upper = np.asarray(self.bounds, dtype=np.float64).T
        return float(_betting_p(np.asarray(self.values, dtype=np.float64), lower, upper, self.sides))

    def power(self, level: float) -> float:
        lower, upper = np.asarray(self.bounds, dtype=np.float64).T
        v = np.asarray(self.values, dtype=np.float64)
        spread = v - v.mean() if self.deviations is None else np.asarray(self.deviations, dtype=np.float64)
        drawn = _signs(np.random.default_rng(1), POWER_DRAWS, v.size) * spread + np.asarray(self.shifts)
        return float((_betting_p(drawn, lower, upper, self.sides) < level).mean())


def mean_test(values, bounds, shifts, sides: int, deviations=None) -> MeanTest:
    """`MeanTest` of ``values`` within ``bounds`` (a (lower, upper) per value, to float64 rounding)."""
    if any(not lo <= 0 <= hi or not lo - 1e-9 * (1 + abs(v)) <= v <= hi + 1e-9 * (1 + abs(v))
           for v, (lo, hi) in zip(values, bounds)):
        raise ValueError(f"seed statistics {values} outside their bounds {bounds} about 0")
    return MeanTest(tuple(values), tuple(bounds), tuple(shifts), sides,
                    None if deviations is None else tuple(deviations))


def _pattern(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the counts of ``ids``' distinct ids in order of first occurrence, its equality pattern: each entry's id's rank
    in that order, in ``ids``' shape)."""
    _, first, inverse, counts = np.unique(ids.ravel(), return_index=True, return_inverse=True, return_counts=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return counts[order].astype(np.float64), rank[inverse.ravel()].reshape(ids.shape)


def _ordered_sample(rng, n: int, k: int, size: int) -> np.ndarray:
    """n uniform ordered samples of ``k`` distinct ids of ``size``: the first k of a random permutation."""
    keys = rng.random((n, size))
    top = np.argpartition(keys, k - 1, axis=1)[:, :k]
    return np.take_along_axis(top, np.argsort(np.take_along_axis(keys, top, 1), axis=1), 1)


def _cross_collisions(labels: Sequence, counts: Sequence, size: int) -> np.ndarray:
    """Per row of the draws' ``labels`` ((n, k_s) each: their id blocks' labels, of ``counts`` entries each), the
    collisions between draws sum_{s<r} C_s . C_r, C_s draw s's id counts over ``size``."""
    n = labels[0].shape[0]
    rows = np.arange(n)[:, None] * size
    drawn = [np.bincount((rows + found).ravel(), np.broadcast_to(c, found.shape).ravel(), n * size).reshape(n, size)
             for found, c in zip(labels, counts)]
    return ((sum(drawn) ** 2).sum(-1) - sum((c ** 2).sum(-1) for c in drawn)) / 2


def _relabelled(batches: Sequence, size: int) -> tuple[float, Callable]:
    """(the cross-draw collisions of ``batches``, their null: each draw's distinct ids a uniform ordered sample
    without replacement for its pattern, two draws of one pattern kept distinct)."""
    counts, patterns = zip(*(_pattern(np.asarray(ids)) for ids in batches))
    observed = _cross_collisions([np.asarray(ids).reshape(1, -1) for ids in batches],
                                 [np.ones(np.asarray(ids).size) for ids in batches], size)
    twins = [(s, r) for s, r in itertools.combinations(range(len(batches)), 2)
             if patterns[s].shape == patterns[r].shape and (patterns[s] == patterns[r]).all()]

    def null(rng, n):
        labels = [_ordered_sample(rng, n, len(c), size) for c in counts]
        out = _cross_collisions(labels, counts, size)
        for s, r in twins:
            out[(labels[s] == labels[r]).all(1)] = np.nan
        return out
    return float(observed[0]), null


def collision_test(batches: Sequence, size: int) -> Randomisation:
    """The `Randomisation` of the cross-draw collisions sum_{s<r} #{(i, j): ids_s[i] = ids_r[j]} (a skewed law raises
    them) of independent draws ``batches`` (each its ids as executed) over ids of ``size``, conditional on each draw's
    equality pattern (`_pattern`): under the null each draw's law is invariant under relabelling the ids (uniform i.i.d.
    ids, windows of a uniform stream, a deduplicated batch of either), so its distinct ids are a uniform ordered sample
    without replacement, and two draws of one pattern are kept distinct (`uniform_ids` deduplicates repeats). Its
    alternative relabels each distinct id i.i.d. from a law of size // 2 ids weighted 1 + a and the rest 1 - a, a^2 =
    ALTERNATIVE - 1 (two ids coincide ALTERNATIVE times as often), keeping each draw's dependence."""
    observed, null = _relabelled(batches, size)
    patterns = [_pattern(np.asarray(ids)) for ids in batches]
    a = math.sqrt(ALTERNATIVE - 1)
    law = np.where(np.arange(size) < size // 2, 1 + a, 1 - a)

    def power(level):
        rng, rejected = np.random.default_rng(1), 0
        for _ in range(POWER_DRAWS):
            drawn = [rng.choice(size, len(c), p=law / law.sum())[rank] for c, rank in patterns]
            found, drawn_null = _relabelled(drawn, size)
            rejected += _p_value(found, _draws(drawn_null, _null_draws(level, 0), size * len(drawn))) < level
        return rejected / POWER_DRAWS
    return Randomisation(observed, null, size * len(batches), power)


def _lookup_reads(premises: Mapping) -> dict:
    """Per op of ``premises``, the indices of the id inputs it reads under `UNIFORM_IDS`
    (`param_geometry.LOOKUP_ENCODINGS`)."""
    return {op: [i for i, t in enumerate(op.inputs)
                 if is_lookup_input(t) and UNIFORM_IDS in LOOKUP_ENCODINGS[t.encoding].stated] for op in premises}


@checks(UNIFORM_IDS.check)
def uniform_ids(model: ShippedModel | UserModule, *, seeds: int = 5, first_seed: int = 0) -> CheckReading:
    """`assumptions.UNIFORM_IDS` checked at init: per op stating it, per id input it reads, the distinct batches
    executed over the seeds (once per forward: a graph input; a batch repeated at another seed is one draw, not two),
    each an independent draw as executed (its windows and repeats kept), against draws whose law is invariant under
    relabelling the ids (`collision_test`: the draws' collisions with each other, given each one's own pattern); margin
    p / level; fewer than two draws is inconclusive. The ids are the law itself: read only where they are declared
    data."""
    if seeds < 1:
        raise ValueError(f"uniform_ids reads the ids of at least 1 seed, not {seeds}")
    premises = op_premises(model.derivation, UNIFORM_IDS.check)
    reads = _lookup_reads(premises)
    unmeasured = {op.output.name: "it reads no id input" for op, found in reads.items() if not found}
    if not model.inputs_are_data:
        unmeasured |= {op.output.name: "ids are not declared data" for op in reads}
    ops = [op for op in reads if op.output.name not in unmeasured]
    pooled: dict[str, tuple[int, list]] = {}       # id input -> (its size, its ids at each seed)
    for seed in _seeds(first_seed, seeds, ops):
        executed = _executions(model, ops, seed)
        read = set()
        for op in ops:
            runs = executed[op]
            for i in reads[op]:     # every seed is read: one unread at a seed keeps what the others refute
                t = op.inputs[i]
                if isinstance(runs, str) or not runs:
                    unmeasured.setdefault(op.output.name, runs or "not executed")
                elif t.name not in read:        # once per forward: a graph input
                    x = runs[0][0][i]
                    try:
                        ids = ENCODINGS[t.encoding].ids(x).cpu().numpy()
                    except UnsupportedMeasurementError as error:
                        unmeasured.setdefault(op.output.name, str(error))
                        continue
                    read.add(t.name)
                    size = math.prod(x.shape[x.dim() - len(t.dims):])      # its dims trail the batch and positions
                    batches = pooled.setdefault(t.name, (size, []))[1]
                    if not repeats(ids, batches):
                        batches.append(ids)
    # every input read at some seed is tested: a site unread at another seed keeps what its read inputs refute
    tested = {op.output.name: found for op in ops if (found := {op.inputs[i].name for i in reads[op]} & pooled.keys())}
    margins, inconclusive = _tested({t: collision_test(batches, size) for t, (size, batches) in pooled.items()})
    margins, inconclusive, reads = _by_site(margins, inconclusive, tested,
                                            {t: len(batches) for t, (_, batches) in pooled.items()})
    return CheckReading(UNIFORM_IDS.check, _named(premises), margins, unmeasured, tested=True,
                        inconclusive=inconclusive, reads=reads)


def _normaliser(op) -> tuple | None:
    """(the op normalising the logits behind the weights ``op`` states spread for, the logits' input index): ``op``
    where its logits are one of its inputs (a pool's, input 1), else its weights' producer; None if neither."""
    if isinstance(of(op), Pool):
        return op, 1
    for o in (op, *(t.producer for t in op.inputs if weights_logits(t) is not None)):
        logits = of(o).logits(o)
        if found := [i for i, t in enumerate(o.inputs) if t is logits]:
            return o, found[0]
    return None


def _score_rows(op, i: int, xs, w, ctx) -> tuple[torch.Tensor, torch.Tensor, float] | str:
    """(the scores of one execution of the normalising ``op`` (logits input ``i``) per weight row along `KEY_AXIS`,
    the keys it weights, the predicted mean square's bias part), or why they are not formed. A pool's: its biased
    logits over each block's slots (`pool.blocks`), every slot holding one; else input ``i``, the keys ``op`` weights
    on all-zero scores, a masked logit (-inf where its keys are restricted upstream) kept."""
    if op.param is not None and w is None:
        return f"{op.output.name}: its parameter as used is not recorded"
    scores = xs[i].double()
    if isinstance(of(op), Pool):
        if ctx is None:
            return f"{op.output.name}: its block size as executed is not recorded"
        _, z = pool_blocks(xs[0], scores, ctx.size(op.attrs["block"]), None if w is None else w.detach().double(),
                           op.attrs["overlap"])
        return z, ~torch.isneginf(z), 0.0 if w is None else weight_std(op, ctx) ** 2
    hidden = torch.isneginf(scores) & (not plain_rows(op.inputs[i]))
    return scores, of(op).run(op, [*xs[:i], torch.where(hidden, -math.inf, 0.0), *xs[i + 1:]], w, ctx) > 0, 0.0


def _row_variances(op, i: int, executions, rms) -> np.ndarray | str:
    """Per weight row of the normalising ``op``'s executions (logits input ``i``, `_score_rows`) with two or more
    unmasked keys, or a non-finite unmasked score: its scores' variance over the unmasked keys (unbiased) over the
    predicted mean square (``rms`` at that execution's layer squared, plus a bias's) (0 / 0 reads 0; NaN for a
    non-finite score); or why none is read."""
    if isinstance(rms, str) or len(rms) not in (1, len(executions)):
        return rms if isinstance(rms, str) else f"{len(executions)} executions of {len(rms)} predicted layers"
    out = []
    for (xs, w, ctx), layer_rms in zip(executions, rms if len(rms) > 1 else rms * len(executions)):
        rows = _score_rows(op, i, xs, w, ctx)
        if isinstance(rows, str):
            return rows
        scores, unmasked, bias = rows
        finite = unmasked & scores.isfinite()
        nonfinite = (unmasked & ~finite).any(KEY_AXIS)
        keys = unmasked.sum(KEY_AXIS)
        mean = torch.where(finite, scores, 0.0).sum(KEY_AXIS, keepdim=True) / keys.clamp(min=1).unsqueeze(KEY_AXIS)
        variance = (torch.where(finite, scores - mean, 0.0) ** 2).sum(KEY_AXIS) / (keys - 1).clamp(min=1)
        ratio = torch.where(variance == 0, 0.0, variance / (layer_rms ** 2 + bias))     # one key: weight 1
        out.append(torch.where(nonfinite, math.nan, ratio)[(keys >= 2) | nonfinite].cpu().numpy())
    return np.concatenate(out)


def _predicted_rms(model, scores: torch.Tensor, name: str, cache: dict) -> list | str:
    """``model.predicted_rms`` of tensor ``name`` at the (batch, positions) ``scores`` executed at, or why there is
    none; ``cache``: each shape's predictions, filled as read."""
    shape = tuple(scores.shape[:2])
    if shape not in cache:
        try:
            cache[shape] = model.predicted_rms(shape[1], shape[0])
        except (NotImplementedError, DerivationError) as error:
            cache[shape] = f"no predicted score RMS: {error}"
    found = cache[shape]
    return found if isinstance(found, str) else found[name]


@checks(SPREAD_SCORES)
def spread_attention(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS,
                     first_seed: int = 0) -> CheckReading:
    """`assumptions.SPREAD_ATTENTION` and `pool.SPREAD_POOLING` checked at init: per op stating either, each seed's
    mean over sampled rows (a pool's: blocks and channels) of the scores' within-row variance over their predicted mean
    square (`_row_variances`; 1 for i.i.d. scores at the predicted RMS, less where rows share a part), against a mean
    of at most 1 over the seeds, every seed counted (`mean_test`, one-sided, exact for every law of a ratio at least 0;
    alternative: a mean `ALTERNATIVE`); margin p / level: the seeds are
    the independent units and their own spread the noise, since the engine predicts no finite-width score law beyond
    the mean square. A row with a non-finite unmasked score refutes. Read where the logits are evidence about the
    user's data (`model.undeclared`)."""
    if seeds < 1:
        raise ValueError(f"spread_attention reads the scores of at least 1 seed, not {seeds}")
    premises = op_premises(model.derivation, SPREAD_SCORES)
    stating = list(premises)
    normalising = {op: _normaliser(op) for op in stating}
    unmeasured = {op.output.name: ("it reads no weights normalised from logits" if found is None else
                                   model.undeclared(found[0])) for op, found in normalising.items()}
    unmeasured = {name: why for name, why in unmeasured.items() if why is not None}
    sites = [op for op in stating if op.output.name not in unmeasured]
    ops = list(dict.fromkeys(normalising[op] for op in sites))
    means: dict[tuple, list[float]] = {found: [] for found in ops}
    nonfinite = dict.fromkeys(ops, 0)
    why: dict[tuple, str] = {}
    predicted: dict[tuple[int, int], Mapping | str] = {}
    for seed in _seeds(first_seed, seeds, ops):
        executed = _executions(model, [op for op, _ in ops], seed)
        for op, i in ops:
            runs = executed[op]
            rows = (runs if isinstance(runs, str) else "not executed" if not runs else
                    _row_variances(op, i, runs, _predicted_rms(model, runs[0][0][i], op.inputs[i].name, predicted)))
            if isinstance(rows, str) or not rows.size:
                why.setdefault((op, i), rows if isinstance(rows, str) else "no row with two unmasked keys executed")
            else:
                means[op, i].append(float(rows.mean()))
                nonfinite[op, i] += int(np.isnan(rows).sum())
    # the seeds read bound a normaliser some seed left unread too: what they refute stands
    margins, inconclusive = _tested({found: mean_test([m - 1 for m in read], [EXCESS_OVER_ONE] * len(read),
                                                      [ALTERNATIVE - 1] * len(read), 1)
                                     for found, read in means.items() if read and not nonfinite[found]})
    margins |= {found: 0.0 for found in ops if nonfinite[found]}
    for site in sites:
        if (why_not := why.get(normalising[site])) is not None:
            unmeasured.setdefault(site.output.name, why_not)
    failures = {site.output.name: f"{nonfinite[normalising[site]]} sampled rows hold a non-finite unmasked score"
                for site in sites if nonfinite[normalising[site]]}
    return CheckReading(SPREAD_SCORES, _named(premises),
                        {site.output.name: (margins[normalising[site]],) for site in sites
                         if normalising[site] in margins}, unmeasured, failures=failures, tested=True,
                        inconclusive={site.output.name: inconclusive[normalising[site]] for site in sites
                                      if normalising[site] in inconclusive},
                        reads={site.output.name: len(means[normalising[site]]) for site in sites})


def _unit_axes(op, grad: torch.Tensor) -> tuple[int, tuple[int, ...]] | str:
    """(the example axis of ``op``'s output as executed, the axes its units index: its positions and broadcast copies,
    each output dim its parameter does not carry), from its layout (`_layout`), or why they are not located."""
    layout = _layout(op.output, grad.dim())
    if len(layout) != grad.dim() or layout.count("batch") != 1 or any(dim not in layout for dim in op.output.dims):
        return f"{op.output.name}: its layout {layout} places no single example axis and its dims"
    return layout.index("batch"), tuple(i for i, axis in enumerate(layout) if axis != "batch" and (
        axis not in op.output.dims or axis not in op.param.shape))


def _entry_cotangents(grad: torch.Tensor, axes: Sequence[int], held: Sequence[tuple[int, int]] = ()):
    """Lazily, ``grad`` masked to one entry of each of its ``axes`` (and to the entry ``held`` gives, as (axis,
    index) pairs), one cotangent per entry: they partition its slice."""
    for at in itertools.product(*(range(grad.shape[a]) for a in axes)):
        index = [slice(None)] * grad.dim()
        for a, i in (*held, *zip(axes, at)):
            index[a] = i
        cotangent = torch.zeros_like(grad)
        cotangent[tuple(index)] = grad[tuple(index)]
        yield cotangent


def _gram(vectors) -> np.ndarray | None:
    """The Gram matrix of the nonzero ones of ``vectors`` (None: none is)."""
    units = [v for v in vectors if v.any()]
    return ((v := torch.stack(units)) @ v.T).cpu().numpy() if units else None


def _use_grams(found: GradientPass, name: str, ops) -> list[np.ndarray] | str:
    """Per example, the Gram matrix of parameter ``name``'s gradient contributions (`GradientPass.contribution`) from
    the units of its uses by ``ops`` carrying a nonzero one: one pool of its positions, broadcast copies and ops
    (`_entry_cotangents`); or why none is read."""
    if isinstance(found.stored[name], str):
        return found.stored[name]
    reads = []
    for op in ops:
        if isinstance(uses := found.uses[op], str):
            return uses
        for use in uses:
            if use.grad is not None:
                if isinstance(axes := _unit_axes(op, use.grad), str):
                    return axes
                reads.append((use, axes))
    if not reads:
        return "no use carries a loss gradient"
    if len(examples := {use.grad.shape[axes[0]] for use, axes in reads}) > 1:
        return f"its uses execute different example counts {sorted(examples)}"
    grams = [_gram(torch.cat([c.flatten() for c in found.contribution(name, use, cotangent)]).double()
                   for use, (example, units) in reads
                   for cotangent in _entry_cotangents(use.grad, units, [(example, b)])) for b in range(examples.pop())]
    return [g for g in grams if g is not None] or "its gradient is zero at every unit read"


def coherence(grams: Sequence) -> float:
    """The excess coherence sum_b (1' G_b 1 - tr G_b) / sum_b tr G_b of one seed's per-example Gram matrices ``grams``
    of its units' contributions: ||sum_u g_u||^2 / sum_u ||g_u||^2 - 1 pooled over its examples, centred at 0 for
    uncorrelated contributions (where their sign is independent of their norms, stated with the premise), raised by
    aligned ones."""
    return float(sum(g.sum() - np.trace(g) for g in grams) / sum(np.trace(g) for g in grams))


@checks(USE_SUM_NONCANCELLATION.check)
def use_sum_noncancellation(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS,
                            first_seed: int = 0) -> CheckReading:
    """`assumptions.USE_SUM_NONCANCELLATION` checked at init: per parameter stating it, its gradient split per example
    into its units' contributions (`_use_grams`), each seed with distinct data one independent unit (its examples
    share the init: `coherence`, within [-1, U - 1] for U units per example), against seeds' coherences of mean at
    most 0 (`mean_test`, one-sided, exact for every law within those bounds; alternative: a coherence `ALTERNATIVE` -
    1); margin level / p. Its null is the premise's failure (`_shown`): a non-rejection does not show the alignment
    (partial), never refutes it. The contributions' law is the data's and the loss's (random targets cancel): read only
    where inputs and targets are declared data and the loss is the user's (`model.surrogate`). A parameter with one
    unit per example sums nothing at the base build: unmeasured."""
    if seeds < 1:
        raise ValueError(f"use_sum_noncancellation reads the gradients of at least 1 seed, not {seeds}")
    d = model.derivation
    premises = param_premises(d, USE_SUM_NONCANCELLATION.check)
    stating = list(premises)
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = {} if why is None else {name: why for name in stating}
    params = [name for name in stating if name not in unmeasured]
    ops = {name: param_uses(d.graph, name) for name in params}
    grams: dict[str, list[list[np.ndarray]]] = {name: [] for name in params}     # per seed read, its examples'
    pooled: list[tuple] = []        # each pooled seed's data
    for seed in _seeds(first_seed, seeds, params):
        found = model.gradients([op for found in ops.values() for op in found], params, seed)
        if repeats(found.data, pooled):
            continue                # its examples are a pooled seed's again: not independent of them
        pooled.append(found.data)
        for name in params:         # every seed is read: one unread keeps what the others show
            reading = _use_grams(found, name, ops[name])
            if isinstance(reading, str):
                unmeasured.setdefault(name, reading)
            else:
                grams[name].append(reading)
    single = [name for name in params if grams[name] and all(len(g) == 1 for seed in grams[name] for g in seed)]
    for name in single:
        unmeasured.setdefault(name, "one unit per example carries a gradient: the base build sums none")
    tests = {name: mean_test([coherence(seed) for seed in found], [coherence_bounds(seed) for seed in found],
                             [ALTERNATIVE - 1] * len(found), 1) for name, found in grams.items()
             if found and name not in single}
    margins, partial, inconclusive = _shown(tests, "alignment")
    return CheckReading(USE_SUM_NONCANCELLATION.check, premises, margins, unmeasured, partial,
                        inconclusive=inconclusive, reads={name: test.units for name, test in tests.items()})


def _coordinate_correlations(x: torch.Tensor, t, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """`_correlations` of executed ``t``'s coordinates along its ``axis`` over the sampled rows, one block per entry
    of its other feature axes."""
    axes = [x.dim() + a for a in feature_axes(t)]
    others = [a for a in axes if a != axes[axis]]
    rows = [a for a in range(x.dim()) if a not in axes]
    return _correlations(x.double().permute(*others, *rows, axes[axis]).reshape(
        math.prod(x.shape[a] for a in others), -1, x.shape[axes[axis]]))


def _correlations(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(per block of ``x`` (blocks, rows, K), the correlation matrix over its rows of its K coordinates, its diagonal
    zeroed; per block, which coordinates are nonzero over its rows). A zero coordinate has no correlation to read: its
    entries are 0 and `_unread_pairs` reports it."""
    gram = x.transpose(1, 2) @ x
    scale = gram.diagonal(dim1=1, dim2=2).sqrt()
    outer = scale[:, :, None] * scale[:, None, :]
    found = torch.where(outer > 0, gram / outer.clamp(min=torch.finfo(gram.dtype).tiny), 0.0)
    found.diagonal(dim1=1, dim2=2).zero_()
    return found.cpu().numpy(), (scale > 0).cpu().numpy()


def _unread_pairs(live: np.ndarray) -> tuple[str, bool] | None:
    """Why some correlations ``live`` (per seed and block, which of K coordinates are nonzero over the sampled rows)
    marks are not read, and whether none is (no block holds two nonzero coordinates); None: all are."""
    if live.all():
        return None
    if not (live.sum(-1) >= 2).any():
        return "no block holds two coordinates nonzero over the sampled rows: no correlation is read", True
    k, m = live.shape[-1], live.sum(-1)
    unread, total = int((k * (k - 1) - m * (m - 1)).sum()) // 2, k * (k - 1) // 2 * m.size
    return (f"{unread} of {total} pair readings (a seed's block) have a coordinate zero over its sampled rows: not "
            "read; a pair is tested on the seeds reading it, one no seed reads not at all"), False


def pair_tests(correlations, live) -> dict:
    """Per coordinate pair (i < j) of K, the `mean_test` of its per-seed correlation (``correlations`` (seeds, blocks,
    K, K): its mean over the seed's blocks where both are nonzero (``live``, per seed, block and coordinate), within
    [-1, 1]) against a mean of 0, two-sided, over the seeds reading it (`_unread_pairs` reports the rest; a pair read
    on few seeds is its own, possibly underpowered, test), the seed the unit (its blocks share its init); alternative:
    a correlation `ALTERNATIVE` - 1, the pair's sum's second moment times ALTERNATIVE. The premise zeroes the cross
    moment, not the correlation's mean: exact where the numerator's sign is independent of the norms (stated with the
    premise)."""
    c, live = np.asarray(correlations, dtype=np.float64), np.asarray(live)
    tests = {}
    for i, j in itertools.combinations(range(c.shape[-1]), 2):
        both = live[..., i] & live[..., j]
        if (read := both.any(1)).any():
            per_seed = (c[..., i, j] * both).sum(1)[read] / both.sum(1)[read]
            tests[i, j] = mean_test(per_seed, [COSINE] * per_seed.size, [ALTERNATIVE - 1] * per_seed.size, 2)
    return tests


def row_flip(reader, slot: int, dims: Sequence[Dim], module: bool) -> str | None:
    """Why a sign flip of one entry along ``dims`` of input ``slot`` of op ``reader`` is an exact init symmetry negating
    that entry alone (None: not derived): its producer applies a matrix (linear in it) whose rows those dims index, its
    law invariant under a row's sign flip, not tied (a depth-tied matrix reaches its own inputs through earlier
    layers), read by no input of the producer, no other input of ``reader`` nor its parameter, and ``reader`` reads
    the entry at that slot alone. On a ``module`` the law is its traced one."""
    t = reader.inputs[slot]
    op = t.producer
    if op is None or not of(op).applies_matrix(op) or op.value_mapped or not sign_symmetric_draw(op) or op.param.tied:
        return None
    name, rows = op.param.name, op.param.in_dims if of(op).param_transposed(op) else op.param.out_dims
    others = [x for i, x in enumerate(reader.inputs) if i != slot]
    if (not set(dims) <= set(rows) or reader.inputs.count(t) != 1 or name in upstream_params(list(op.inputs))
            or name in upstream_params(others) or (reader.param is not None and reader.param.name == name)):
        return None
    law = op.param.init_law
    if module and law != "normal":
        return None
    return (f"{t.name} = {name} applied, {f'its traced {law!r} init' if module else 'the engine draw'} invariant under "
            f"a row's sign flip, which negates its entries along {', '.join(d.name for d in dims)} alone")


# a pair test's seeds: at a correlation 1/2 its capital (1.25^n + 1.5^n) / 2 is 2.2e5 at 32, a level down to 1e-5
PAIR_SEEDS = 32


@checks(UNCORRELATED_COORDINATES.check)
def uncorrelated_coordinates(model: ShippedModel | UserModule, *, seeds: int = PAIR_SEEDS,
                             first_seed: int = 0) -> CheckReading:
    """`provenance.UNCORRELATED_COORDINATES` checked at init: per op stating it, per operand it reads so
    (`provenance.rotated_reads`), held exactly where a row's sign flip is a symmetry of the operand's init law
    (`row_flip`), else its coordinates' correlation matrices along the read axis over the sampled rows, per seed and
    per execution and entry of its other feature axes (`_coordinate_correlations`), each pair's seed means of mean 0
    (`pair_tests`; a copy correlates two coordinates fully at every seed); margin p / level over every pair tested, an
    op's the least of its operands'. Read where the inputs are evidence about the user's data (`model.undeclared`)."""
    if seeds < 1:
        raise ValueError(f"uncorrelated_coordinates reads the correlations of at least 1 seed, not {seeds}")
    d, graph = model.derivation, model.derivation.graph
    stated = _of(d.stated, UNCORRELATED_COORDINATES.check)
    with scoped(zero_set(d)):
        reads = provenance.rotated_reads(graph, zero_set(d)) if stated else []
    ops = {r.op: graph.tensors[r.op].producer for r in reads}
    unmeasured = {name: why for name, op in ops.items() if (why := model.undeclared(op)) is not None}
    module = isinstance(model, UserModule)
    flips = {r: row_flip(ops[r.op], r.operand, [ops[r.op].inputs[r.operand].dims[r.axis]], module) for r in reads}
    derived = {name: "; ".join(why for r, why in flips.items() if r.op == name) for name in ops
               if all(flips[r] for r in reads if r.op == name)}
    reads = [r for r in reads if r.op not in unmeasured and not flips[r]]
    blocks: dict = {(r.op, r.operand): [] for r in reads}
    for seed in _seeds(first_seed, seeds, reads):
        executed = _executions(model, [ops[r.op] for r in reads], seed)
        for r in reads:
            runs, t = executed[ops[r.op]], ops[r.op].inputs[r.operand]
            if isinstance(runs, str) or not runs:
                unmeasured.setdefault(r.op, runs or "not executed")
            else:
                read = [_coordinate_correlations(xs[r.operand], t, r.axis) for xs, _, _ in runs]
                blocks[r.op, r.operand].append(tuple(np.concatenate(found) for found in zip(*read)))
    tests, partial_reads = _correlation_tests(blocks, unmeasured)
    margins, inconclusive, reads = _by_site(*_tested(tests), _keys(tests), {key: tests[key].units for key in tests})
    return CheckReading(UNCORRELATED_COORDINATES.check, dict.fromkeys(ops, stated), margins, unmeasured,
                        partial_reads, tested=True, inconclusive=inconclusive, reads=reads,
                        derived={name: why for name, why in derived.items() if name not in unmeasured})


def _correlation_tests(blocks: Mapping, unmeasured: dict) -> tuple[dict, dict]:
    """(per (site, key, i, j) of ``blocks`` (per (site, key) its seeds' (correlations, nonzero coordinates),
    `_correlations`), its pair's `pair_tests` over the seeds read; per site some of whose correlations are not read
    (`_unread_pairs`), why). A site some seed left unread is tested on the others (what they refute stands); one with no
    correlation read is not (``unmeasured`` gets why); seeds of different shapes are tested per shape."""
    tests, partial_reads = {}, {}
    for (name, key), found in blocks.items():
        if not found:
            continue
        for shape in dict.fromkeys(c.shape for c, _ in found):      # each shape its seeds' own test
            c, live = (np.stack(part) for part in zip(*(f for f in found if f[0].shape == shape)))
            if (unread := _unread_pairs(live)) is not None and unread[1]:
                unmeasured.setdefault(name, unread[0])
                continue
            if unread is not None:
                partial_reads.setdefault(name, unread[0])
            tests |= {(name, key, shape, *pair): test for pair, test in pair_tests(c, live).items()}
    return tests, partial_reads


def _keys(tests: Mapping) -> dict[str, list]:
    """Per site of ``tests`` (keyed by site first), its keys."""
    out: dict[str, list] = {}
    for key in tests:
        out.setdefault(key[0], []).append(key)
    return out


def _write_cosines(op, executions) -> tuple[list[float], int, int]:
    """(per execution of the normalised residual ``op``, the mean over its sampled rows with a nonzero write and stream
    of the cosine of its write (input 1) with its stream (input 0); the sampled rows, those with a zero write or
    stream: not read)."""
    out, rows, zero = [], 0, 0
    for xs, _, _ in executions:
        x, b = (features_last(v.double(), t).flatten(v.dim() - len(t.dims)) for v, t in zip(xs, op.inputs))
        norms = x.norm(dim=-1) * b.norm(dim=-1)
        read = norms > 0
        rows, zero = rows + read.numel(), zero + int((~read).sum())
        if read.any():
            out.append(((x * b).sum(-1)[read] / norms[read]).mean().item())
    return out, rows, zero


@checks(UNCORRELATED_WRITES.check)
def uncorrelated_writes(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS,
                        first_seed: int = 0) -> CheckReading:
    """`residual.UNCORRELATED_WRITES` checked at init: per op whose sums state it, each seed's mean cosine of its write
    with its stream over its executions' sampled rows (`_write_cosines`), within [-1, 1], against seeds of mean 0
    (`mean_test`, two-sided, exact for every law within those bounds: a write aligned or anti-aligned with the stream
    refutes; alternative: a mean cosine `ALTERNATIVE` - 1, the sum's second moment at equal norms times ALTERNATIVE);
    margin p / level. The seed is the unit: its executions share its init and inputs. Read where the inputs are
    evidence about the user's data (`model.undeclared`)."""
    if seeds < 1:
        raise ValueError(f"uncorrelated_writes reads the writes of at least 1 seed, not {seeds}")
    premises = sum_premises(model.derivation, UNCORRELATED_WRITES.check)
    unmeasured = {op.output.name: why for op in premises if (why := model.undeclared(op)) is not None}
    read, unread, _ = _per_seed(model, [op for op in premises if op.output.name not in unmeasured], seeds, first_seed,
                                _write_cosines)
    counted = {name: (sum(z for _, _, z in found), sum(r for _, r, _ in found)) for name, found in read.items()}
    partial_rows = {name: f"{zero} of {rows} sampled rows have a zero write or stream: not read"
                    for name, (zero, rows) in counted.items() if zero}
    cosines = {name: [float(np.mean(c)) for c, _, _ in found if c] for name, found in read.items()}  # per seed read
    # a site some seed left unread is tested on the others: what they refute stands
    margins, inconclusive = _tested({name: mean_test(found, [COSINE] * len(found), [ALTERNATIVE - 1] * len(found),
                                                     2) for name, found in cosines.items() if found})
    return CheckReading(UNCORRELATED_WRITES.check, _named(premises), {name: (m,) for name, m in margins.items()},
                        unmeasured | unread, partial_rows, tested=True, inconclusive=inconclusive,
                        reads={name: len(cosines[name]) for name in margins})


def copy_excess(grams: Sequence) -> float:
    """sum_b (1' G_b 1 / tr G_b - 1) over one seed's per-execution Gram matrices ``grams`` of its copies' gradients:
    each execution's ||sum_k g_k||^2 / sum_k ||g_k||^2 - 1, centred at 0 for uncorrelated copies whose signs are
    independent of their norms (stated with the premise), raised by a common part, lowered by opposed copies."""
    return float(sum(g.sum() / np.trace(g) - 1 for g in grams))


COSINE = (-1.0, 1.0)                    # a cosine's, or a correlation's, bounds
EXCESS_OVER_ONE = (-1.0, math.inf)      # a nonnegative statistic's excess over a mean of 1


def coherence_bounds(grams: Sequence) -> tuple[float, float]:
    """`coherence`'s bounds over one seed's ``grams``: [-1, U - 1] for U units of its largest example."""
    return -1.0, max(map(len, grams)) - 1.0


def excess_bounds(grams: Sequence) -> tuple[float, float]:
    """`copy_excess`'s bounds over ``grams``: each execution's ratio lies in [0, K] for its K copies."""
    return -float(len(grams)), float(sum(len(g) - 1 for g in grams))


def _summed_contribution(found: GradientPass, op, use: Use, cotangent: torch.Tensor) -> torch.Tensor:
    """What ``cotangent`` at ``op``'s output adds to the gradient its copy sum forms (flattened): its parameter's
    (`GradientPass.contribution`), else its input's."""
    if op.param is not None:
        return torch.cat([g.flatten() for g in found.contribution(op.param.name, use, cotangent)]).double()
    with torch.enable_grad():
        xs = [x.detach().requires_grad_(i == 0) for i, x in enumerate(use.inputs)]
        return torch.autograd.grad(use.run(xs), xs[0], cotangent)[0].flatten().double()


def _copy_grams(found: GradientPass, op, axes: tuple[int, ...]) -> list[np.ndarray] | str:
    """Per execution of ``op`` carrying a loss gradient, the Gram matrix of its copies' contributions to the gradient
    its copy sum forms (`_summed_contribution`; a copy: one entry of its output ``axes``), those with a nonzero one;
    or why none is read."""
    uses = found.uses[op]
    if isinstance(uses, str):
        return uses
    if op.param is not None and isinstance(found.stored[op.param.name], str):
        return found.stored[op.param.name]
    grams = [_gram(_summed_contribution(found, op, use, cotangent) for cotangent in _entry_cotangents(
        use.grad, [use.grad.dim() + feature_axes(op.output)[k] for k in axes])) for use in uses if use.grad is not None]
    return [g for g in grams if g is not None] or "its copies' gradients are zero at every execution read"


def _copy_sites(d: Derivation) -> dict:
    """Per sum over copies read as a CLT sum at init (`provenance.copy_sums`: neither identical nor a bound, over a
    growing count, not read coherent at the training scale) that a parameter stating `UNCORRELATED_COPY_GRADIENTS`
    reads (`provenance.copy_sum_readers`), its summing op -> (the sum's output axes, those parameters)."""
    stating = param_premises(d, UNCORRELATED_COPY_GRADIENTS.check)
    training = d.assumptions.gradient_scale == GradientScale.TRAINING
    with scoped(zero_set(d)):
        sums = provenance.copy_sums(d.graph)
    return {d.graph.tensors[c.site].producer: (c.axes, readers)
            for c in sums if not c.identical and c.bound is None and c.count.powers and not (training and c.common)
            and (readers := provenance.copy_sum_readers(d.graph, c.site) & stating.keys())}


@checks(UNCORRELATED_COPY_GRADIENTS.check)
def uncorrelated_copy_gradients(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS,
                                first_seed: int = 0) -> CheckReading:
    """`assumptions.UNCORRELATED_COPY_GRADIENTS` checked at init: per parameter stating it, per sum over copies it reads
    (`_copy_sites`), each seed's excess of its executions' copy sums over uncorrelated copies (`copy_excess` of
    `_copy_grams`, within `excess_bounds`), against seeds of mean 0 (`mean_test`, two-sided, exact for every law within
    those bounds; alternative: an excess `ALTERNATIVE` - 1 per execution): the seed is the unit, its copies sharing its
    draw; margin p / level, a parameter's the least of its sums'. A parameter reading no such sum is unmeasured. The
    copies' law is the data's and the loss's: read only where inputs and targets are declared data and the loss is the
    user's (`model.surrogate`)."""
    if seeds < 1:
        raise ValueError(f"uncorrelated_copy_gradients reads the gradients of at least 1 seed, not {seeds}")
    d = model.derivation
    premises, sites = param_premises(d, UNCORRELATED_COPY_GRADIENTS.check), _copy_sites(d)
    sums = {name: [op for op, (_, readers) in sites.items() if name in readers] for name in premises}
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = {name: why or "it reads no sum over copies read as a CLT sum at init"
                  for name, found in sums.items() if why is not None or not found}
    ops = [op for op in sites if why is None]
    grams: dict = {op: [] for op in ops}        # per seed read, its executions' Gram matrices
    unread: dict = {}       # summing op -> why some seed did not read it
    params = sorted({op.param.name for op in ops if op.param is not None})
    for seed in _seeds(first_seed, seeds, ops):
        found = model.gradients(ops, params, seed)
        for op in ops:      # every seed is read: one unread keeps what the others refute
            reading = _copy_grams(found, op, sites[op][0])
            if isinstance(reading, str):
                unread.setdefault(op, reading)
            else:
                grams[op].append(reading)
    # a sum some seed left unread is tested on the others: what they refute stands
    tests = {op: mean_test([copy_excess(g) for g in found], [excess_bounds(g) for g in found],
                           [(ALTERNATIVE - 1) * len(g) for g in found], 2) for op, found in grams.items() if found}
    margins, inconclusive = _tested(tests)
    for name, found in sums.items():
        for op in found:
            if (why_not := unread.get(op)) is not None:
                unmeasured.setdefault(name, f"{op.output.name}: {why_not}")
    margins, inconclusive, reads = _by_site(margins, inconclusive, sums, {op: test.units for op, test in tests.items()})
    return CheckReading(UNCORRELATED_COPY_GRADIENTS.check, premises, margins, unmeasured, tested=True,
                        inconclusive=inconclusive, reads=reads)


@checks(COMMON_COPY_PART)
def common_copy_part(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS, first_seed: int = 0,
                     steps: int = FIRST_STEPS) -> CheckReading:
    """`solve._copy_stated` checked after ``steps`` steps at the user's stepping: per sum over copies stating it, each
    seed with distinct data one independent unit, its excess over uncorrelated copies (`copy_excess` of `_copy_grams`,
    within `excess_bounds`), against seeds of mean at most 0 (`mean_test`, one-sided, exact for every law within those
    bounds; alternative: an excess `ALTERNATIVE` - 1 per execution); margin level / p. Its null is the premise's
    failure (`_shown`): a non-rejection does not show the common part (partial), never refutes it. Read only where
    inputs and targets are declared data and the loss is the user's (`model.surrogate`)."""
    if seeds < 1:
        raise ValueError(f"common_copy_part reads the gradients of at least 1 seed, not {seeds}")
    d = model.derivation
    with scoped(zero_set(d)):
        axes = {c.site: c.axes for c in provenance.copy_sums(d.graph)}
    premises = {s.name[len(COPY_COMMON_PREFIX):]: (s,) for s in _of(d.stated, COMMON_COPY_PART)}
    ops = {op.output.name: op for op in d.graph.ops if op.output.name in premises}
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = dict.fromkeys(premises, why) if why is not None else {}
    read = [op for name, op in ops.items() if name not in unmeasured]
    grams: dict[str, list] = {op.output.name: [] for op in read}   # per seed read, its executions' Gram matrices
    params = sorted({op.param.name for op in read if op.param is not None})
    pooled: list = []       # each pooled seed's data
    for seed in _seeds(first_seed, seeds, read):
        found = model.gradients(read, params, seed, steps=steps)
        if repeats(found.data, pooled):
            continue        # its data are a pooled seed's again: not independent of it
        pooled.append(found.data)
        for op in read:     # every seed is read: one unread keeps what the others show
            reading = _copy_grams(found, op, axes[op.output.name])
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
            else:
                grams[op.output.name].append(reading)
    tests = {name: mean_test([copy_excess(g) for g in found], [excess_bounds(g) for g in found],
                             [(ALTERNATIVE - 1) * len(g) for g in found], 1) for name, found in grams.items() if found}
    margins, partial, inconclusive = _shown(tests, f"common part after {steps} steps")
    return CheckReading(COMMON_COPY_PART, premises, margins, unmeasured, partial, inconclusive=inconclusive,
                        reads={name: test.units for name, test in tests.items()})


def _scatter_grams(found: GradientPass, op) -> tuple[list[np.ndarray], int] | str:
    """(per execution of position selection ``op`` carrying a loss gradient, the Gram matrix of its output positions'
    contributions to its input's gradient (`_summed_contribution`), those with a nonzero one; the table's largest
    multiplicity at the executed extent), or why none is read."""
    uses = found.uses[op]
    if isinstance(uses, str):
        return uses
    axis, index = op.attrs["position_index"]
    if not (read := [use for use in uses if use.grad is not None]):
        return "no execution carries a loss gradient"
    if (most := max(int(np.bincount(np.arange(use.inputs[0].shape[axis])[index]).max()) for use in read)) == 1:
        return "its table repeats no position at the executed extent: no scatter accumulates"
    grams = [g for use in read if (g := _gram(_summed_contribution(found, op, use, c)
                                              for c in _entry_cotangents(use.grad, [axis]))) is not None]
    return (grams, most) if grams else "its copies' gradients are zero at every execution read"


def scatter_bounds(grams: Sequence, most: int) -> tuple[float, float]:
    """The negated `copy_excess`'s bounds over one seed's ``grams`` at a table's largest multiplicity ``most``: each
    execution's scatter ratio lies in [0, most] (Cauchy-Schwarz)."""
    return (1.0 - most) * len(grams), float(len(grams))


@checks(REPEATED_SELECTION.check)
def selection_noncancellation(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS,
                              first_seed: int = 0) -> CheckReading:
    """`assumptions.REPEATED_SELECTION` checked at init: per position selection stating it, each seed with distinct data
    one independent unit, its executions' scatter excess (`copy_excess` of `_scatter_grams`: ||sum_k g_k||^2 /
    sum_k ||g_k||^2 - 1 over its output positions' contributions, within [-1, r - 1] per execution for the table's
    largest multiplicity r: Cauchy-Schwarz), against seeds of mean at least 0, the copies not cancelling (`mean_test`
    of its negation, one-sided, exact for every law within those bounds; alternative: the scatter's square
    1 / `ALTERNATIVE` of the copies'); margin p / level. Read only where inputs and targets are declared data and the
    loss is the user's (`model.surrogate`)."""
    if seeds < 1:
        raise ValueError(f"selection_noncancellation reads the gradients of at least 1 seed, not {seeds}")
    d = model.derivation
    premises = op_premises(d, REPEATED_SELECTION.check)
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = {op.output.name: why for op in premises} if why is not None else {}
    read = [op for op in premises if op.output.name not in unmeasured]
    found_grams: dict = {op: [] for op in read}     # per seed read, (its executions' Gram matrices, multiplicity)
    pooled: list = []
    for seed in _seeds(first_seed, seeds, read):
        found = model.gradients(read, [], seed)
        if repeats(found.data, pooled):
            continue        # its data are a pooled seed's again: not independent of it
        pooled.append(found.data)
        for op in read:     # every seed is read: one unread keeps what the others refute
            reading = _scatter_grams(found, op)
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
            else:
                found_grams[op].append(reading)
    tests = {op.output.name: mean_test([-copy_excess(g) for g, _ in found], [scatter_bounds(g, r) for g, r in found],
                                       [(1 - 1 / ALTERNATIVE) * len(g) for g, _ in found], 1)
             for op, found in found_grams.items() if found}
    margins, inconclusive = _tested(tests)
    return CheckReading(REPEATED_SELECTION.check, _named(premises), {name: (m,) for name, m in margins.items()},
                        unmeasured, tested=True, inconclusive=inconclusive,
                        reads={name: test.units for name, test in tests.items()})


def term_sites(d: Derivation, check: Check) -> dict:
    """Per op whose rules, or one of whose declared sums (`Primitive.accumulations`), state one of ``check``'s
    premises, those premises."""
    rules, sums = op_premises(d, check), sum_premises(d, check)
    return {op: _of((*rules.get(op, ()), *sums.get(op, ())), check) for op in d.graph.ops if op in rules or op in sums}


def _executed_terms(found: GradientPass, op, use: Use, slot, axes: tuple[int, ...]) -> torch.Tensor:
    """``use``'s terms of ``op``'s sum (`Primitive.summed_terms`), stacked first: the output's entries along ``axes``
    (`OUTPUT`), else the output from one entry along ``axes`` of the input or stored parameter ``slot`` alone (the
    other entries zeroed, each stored copy alike), per entry."""
    with torch.no_grad():
        if slot == OUTPUT:
            y = use.run(list(use.inputs))
            return y.movedim(tuple(y.dim() + a for a in axes), tuple(range(len(axes)))).flatten(0, len(axes) - 1)
        held = [leaf for _, leaf in found.stored[op.param.name]] if slot == PARAM else []
        kept = [leaf.detach().clone() for leaf in held]
        x = held[0] if held else use.inputs[slot]
        terms = []
        try:
            for index in itertools.product(*(range(x.shape[a]) for a in axes)):
                entry = [slice(None)] * x.dim()
                for a, i in zip(axes, index):
                    entry[x.dim() + a] = i

                def alone(v):
                    out = torch.zeros_like(v)
                    out[tuple(entry)] = v[tuple(entry)]
                    return out
                for leaf, value in zip(held, kept):
                    leaf.copy_(alone(value))
                inputs = list(use.inputs) if held else [alone(v) if i == slot else v for i, v in enumerate(use.inputs)]
                terms.append(use.run(inputs))
        finally:
            for leaf, value in zip(held, kept):
                leaf.copy_(value)
        return torch.stack(terms)


def _term_correlations(terms: torch.Tensor, t) -> tuple[np.ndarray, np.ndarray]:
    """`_correlations` of ``terms`` ((K, *t's executed shape)) over the sampled rows, one block per entry of executed
    ``t``'s features."""
    axes = [terms.dim() + a for a in feature_axes(t)]
    rows = [a for a in range(1, terms.dim()) if a not in axes]
    return _correlations(terms.double().permute(*axes, *rows, 0).reshape(
        math.prod(terms.shape[a] for a in axes), -1, terms.shape[0]))


def _term_flip(op, located, module: bool) -> str | None:
    """Why flipping one term of ``op``'s sum (`Primitive.summed_terms`: (slot, axes)) is an exact init symmetry
    negating that term alone (None: not derived): ``op`` applies a matrix (linear in its one input and its parameter)
    and the slice is of its parameter (its draw invariant under a row's or column's sign flip, read by no input) or
    of its input (`row_flip`)."""
    slot, axes = located
    if slot == OUTPUT or not of(op).applies_matrix(op) or len(op.inputs) != 1:
        return None
    if slot != PARAM:
        t = op.inputs[slot]
        return row_flip(op, slot, [t.dims[len(t.dims) + a] for a in axes], module)
    if not sign_symmetric_draw(op) or op.param.tied or op.param.name in upstream_params(list(op.inputs)) or (
            module and op.param.init_law != "normal"):
        return None
    return f"{op.output.name} is linear in {op.param.name}, whose slice's sign flip negates its term alone"


@checks(UNCORRELATED_TERMS)
def uncorrelated_terms(model: ShippedModel | UserModule, *, seeds: int = PAIR_SEEDS,
                       first_seed: int = 0) -> CheckReading:
    """The init orthogonality of a sum's terms checked at init (`term_sites`): per op stating it, held where a slice's
    sign flip is an init symmetry negating its term alone (`_term_flip`); else the terms its primitive locates
    (`Primitive.summed_terms`) executed through the shipped op (`_executed_terms`), their correlation matrices over the
    sampled rows per seed, execution and output entry (`_term_correlations`), each pair's seed means of mean 0
    (`pair_tests`; within one seed rows and blocks share the init); margin p / level over every pair, an op's the least
    of its sums' (one per term count). An op read coherent at init along every summed dim
    (`rules.coherent_dims`) takes nothing orthogonal, and along some its orthogonal part is not separated: either is
    unmeasured. Read on the forward alone, where the inputs are evidence about the user's data (`model.undeclared`)."""
    if seeds < 1:
        raise ValueError(f"uncorrelated_terms reads the correlations of at least 1 seed, not {seeds}")
    d = model.derivation
    premises = term_sites(d, UNCORRELATED_TERMS)
    sites, unmeasured, derived = {}, {}, {}
    for op in premises:
        coherent = set(coherent_dims(op, d.assumptions)) - {AVERAGED}
        located = of(op).summed_terms(op)
        if coherent and coherent >= {dim.name for dim in summed_dims(op)}:
            why = "read coherent at init along every summed dim: it takes nothing orthogonal to read"
        elif (why := model.undeclared(op)) is None and coherent:
            why = f"read coherent along {', '.join(sorted(coherent))}: its orthogonal part is not separated"
        if why is None and located is None:
            why = "its primitive locates no terms (`Primitive.summed_terms`)"
        if why is None and located[0] == PARAM and op.value_mapped:
            why = "its parameter is read through a value-changing map: the output is not linear in it"
        if why is None and (flip := _term_flip(op, located, isinstance(model, UserModule))):
            derived[op.output.name] = flip
        elif why is None:
            sites[op] = located
        else:
            unmeasured[op.output.name] = why
    blocks: dict[tuple[str, int], list] = {}
    params = sorted({op.param.name for op, (slot, _) in sites.items() if slot == PARAM})
    for seed in _seeds(first_seed, seeds, sites):
        found = model.gradients(list(sites), params, seed, backward=False)
        drawn = {}
        for op, (slot, axes) in sites.items():
            uses = found.uses[op]
            stored = found.stored[op.param.name] if slot == PARAM else None
            why = next((r for r in (uses, stored) if isinstance(r, str)), None if uses else "not executed")
            if why is None and slot == PARAM and not stored:
                why = NO_COPY
            if why is not None:
                unmeasured.setdefault(op.output.name, why)
                continue
            for use in uses:
                c = _term_correlations(_executed_terms(found, op, use, slot, axes), op.output)
                drawn.setdefault((op.output.name, c[0].shape[-1]), []).append(c)
        for key, found_blocks in drawn.items():
            blocks.setdefault(key, []).append(tuple(np.concatenate(part) for part in zip(*found_blocks)))
    tests, partial_reads = _correlation_tests(blocks, unmeasured)
    margins, inconclusive, reads = _by_site(*_tested(tests), _keys(tests), {key: tests[key].units for key in tests})
    return CheckReading(UNCORRELATED_TERMS, _named(premises), margins, unmeasured, partial_reads, tested=True,
                        inconclusive=inconclusive, reads=reads, derived=derived)


def _unexecuted(found: GradientPass, op, slot) -> str | None:
    """Why ``found`` holds no execution of ``op`` to take its terms from (at ``slot``, `Primitive.summed_terms`); None:
    it does."""
    uses = found.uses[op]
    stored = found.stored[op.param.name] if slot == PARAM else None
    why = next((r for r in (uses, stored) if isinstance(r, str)), None if uses else "not executed")
    return NO_COPY if why is None and slot == PARAM and not stored else why


def _located_terms(model: ShippedModel | UserModule, op) -> tuple | str:
    """The terms of ``op``'s sum its primitive locates (`Primitive.summed_terms`), or why they are not read: inputs that
    are no evidence about the user's data (`model.undeclared`); a parameter read through a value-changing map (the
    output is not linear in it)."""
    located = of(op).summed_terms(op)
    if (why := model.undeclared(op)) is not None:
        return why
    if located is None:
        return "its primitive locates no terms (`Primitive.summed_terms`)"
    if located[0] == PARAM and op.value_mapped:
        return "its parameter is read through a value-changing map: the output is not linear in it"
    return located


def _sites(model: ShippedModel | UserModule, premises) -> tuple[dict, dict]:
    """(per op of ``premises`` whose terms are read, their (slot, axes); per op not, why: `_located_terms`)."""
    sites, unmeasured = {}, {}
    for op in premises:
        found = _located_terms(model, op)
        (unmeasured if isinstance(found, str) else sites)[op] = found
    return sites, {op.output.name: why for op, why in unmeasured.items()}


def _cross_moments(found: GradientPass, op, slot, axes: tuple[int, ...]) -> tuple[float, float, int] | str:
    """(the negated summed cross moments -(sum_{i != j} mean u_i u_j), the terms' second moments sum_i mean u_i^2, K)
    of ``op``'s K terms (`_executed_terms`), the means over every execution's output entries (the output's mean
    square reads them so), or why none is read. The first lies within [-(K - 1), 1] times the second: y^2 >= 0 and
    (sum_i u_i)^2 <= K sum_i u_i^2 entrywise."""
    if (why := _unexecuted(found, op, slot)) is not None:
        return why
    u = torch.cat([_executed_terms(found, op, use, slot, axes).double().flatten(1) for use in found.uses[op]], 1)
    gram = u @ u.T / u.shape[1]
    diagonal = float(gram.diagonal().sum())
    return -(float(gram.sum()) - diagonal), diagonal, u.shape[0]


def cross_test(seeds: Sequence[tuple[float, float, int]]) -> MeanTest:
    """The `mean_test` of seeds' (negated cross moments c, term second moments D > 0 at some seed, K)
    (`_cross_moments`) weighted as the raw moments weigh them: each c over the seeds' largest D, M, within
    [-(K - 1), 1], one-sided against a mean at most 0, one stake for every seed (a draw counts by its D; a stake per
    seed's own bound would weigh a negligible draw like a dominant one). Exact given the D's: M is then fixed and the
    seeds independent, each c of mean at most 0 given its own D under the premise. Its alternative, given the D's too:
    E[c | D] = (1 - 1 / `ALTERNATIVE`) D (E y^2 = sum_i E u_i^2 / ALTERNATIVE), each seed's share c / D about their
    mean times D / M its spread."""
    c, energy, terms = (np.array(part, dtype=np.float64) for part in zip(*seeds))
    weight, read = energy / energy.max(), energy > 0
    share = np.divide(c, energy, out=np.zeros_like(c), where=read)
    return mean_test(c / energy.max(), [(-(k - 1.0), 1.0) for k in terms], (1 - 1 / ALTERNATIVE) * weight, 1,
                     (share - share[read].mean()) * weight)


# a share within [-3, 1] (four terms) needs about 64 seeds to reach its alternative at D / M = 1; the bet's exponent
# scales with the draws' mean D / M, and 96 reach it down to a mean of 2/3
NONNEGATIVE_SEEDS = 96


@checks(NONNEGATIVE_TERMS.check)
def nonnegative_terms(model: ShippedModel | UserModule, *, seeds: int = NONNEGATIVE_SEEDS,
                      first_seed: int = 0) -> CheckReading:
    """`primitives.mix.NONNEGATIVE_TERMS` checked at init: per op stating it (`_located_terms`), each seed's summed
    raw cross moments and term second moments (`_cross_moments`), the negated cross moments tested to have mean at
    most 0 weighted by the draws' second moments (`cross_test`): under the premise each draw's is at most 0 given its
    second moments. It refutes the energy-weighted sum only: a violation on low-energy draws that high-energy ones
    outweigh reads underpowered or not rejected. A seed whose terms are all zero counts with weight 0; every seed so, or
    a site of one term (no cross moment): unmeasured."""
    if seeds < 1:
        raise ValueError(f"nonnegative_terms reads at least 1 seed, not {seeds}")
    d = model.derivation
    premises = term_sites(d, NONNEGATIVE_TERMS.check)
    sites, unmeasured = _sites(model, premises)
    params = sorted({op.param.name for op, (slot, _) in sites.items() if slot == PARAM})
    moments: dict = {op: [] for op in sites}
    for seed in _seeds(first_seed, seeds, sites):
        found = model.gradients(list(sites), params, seed, backward=False)
        for op, (slot, axes) in sites.items():
            reading = _cross_moments(found, op, slot, axes)
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
            else:
                moments[op].append(reading)
    tests = {}
    for op, found in moments.items():
        if any(terms < 2 for *_, terms in found):
            unmeasured.setdefault(op.output.name, "one term: no cross moment")
        elif found and not any(energy for _, energy, _ in found):
            unmeasured.setdefault(op.output.name, "every term zero at every seed read")
        elif found:
            tests[op.output.name] = cross_test(found)
    margins, inconclusive, reads = _by_site(*_tested(tests), {name: [name] for name in tests},
                                            {name: test.units for name, test in tests.items()})
    return CheckReading(NONNEGATIVE_TERMS.check, _named(premises), margins, unmeasured, tested=True,
                        inconclusive=inconclusive, reads=reads)


WIDER = 4       # the wider build's width ratio over the base build (`term_moments`)


SLOPE_ALTERNATIVE = math.log(ALTERNATIVE) / (2 * math.log(WIDER))     # a term second moment ALTERNATIVE off at WIDER


def mean_slopes(base: np.ndarray, wide: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per term (``base`` / ``wide``: seeds x terms, its mean squares at the base build and at `WIDER` times its
    width, the same seed paired), (the RMS log-log slope of its population mean squares, log(mean wide / mean base)
    / (2 log WIDER), its delta-method standard error over the paired seeds; non-finite where a mean is zero)."""
    n, scale = base.shape[0], 2 * math.log(WIDER)
    mb, mw = base.mean(0), wide.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.log(mw / mb) / scale
        cov = ((base - mb) * (wide - mw)).sum(0) / (n - 1)
        var = base.var(0, ddof=1) / mb ** 2 + wide.var(0, ddof=1) / mw ** 2 - 2 * cov / (mb * mw)
        return slope, np.sqrt(np.maximum(var, 0.0) / n) / scale


def slope_margin(error: float, se: float, n: int, level: float) -> tuple[float, float]:
    """(margin (allowance + k se) / |error| of a slope ``error`` (the term's `mean_slopes` less the derived slope) at
    standard error ``se`` over ``n`` seeds, k Student t's 1 - level / 2 quantile: below 1 beyond the finite-size
    allowance `validate.SMALL_SIZES` on either side at ``level``; 0 for a non-finite error, inf for a zero one; its
    power at ``level`` against an error `SLOPE_ALTERNATIVE` beyond the allowance at ``se`` (noncentral t), 1 where the
    interval excludes that alternative, 0 at no spread (no variance read: inconclusive)). The delta method and normal
    seed means make it exact; an approximation otherwise."""
    if not np.isfinite(error):
        return 0.0, 1.0
    k = t_ppf(1 - level / 2, n - 1)
    reach = SMALL_SIZES + k * se
    margin = reach / abs(error) if error else math.inf
    if se == 0:
        return margin, 0.0
    if abs(error) + k * se < SMALL_SIZES + SLOPE_ALTERNATIVE:
        return margin, 1.0
    return margin, float(stats.nct.sf(k, n - 1, SLOPE_ALTERNATIVE / se))


def op_margin(base: np.ndarray, wide: np.ndarray, derived: float, level: float) -> tuple[float, float]:
    """An op's (margin, power): the least `slope_margin` and the least power over its terms' `mean_slopes` less the
    ``derived`` slope (``base`` / ``wide``: seeds x terms)."""
    slopes, ses = mean_slopes(base, wide)
    found = [slope_margin(float(e), float(se), base.shape[0], level) for e, se in zip(slopes - derived, ses)]
    return min(m for m, _ in found), min(p for _, p in found)


def _term_moments(found: GradientPass, op, slot, axes: tuple[int, ...]) -> np.ndarray | str:
    """Per term of ``op``'s sum (`_executed_terms`), its mean square over every execution's output entries, or why none
    is read."""
    if (why := _unexecuted(found, op, slot)) is not None:
        return why
    terms = torch.cat([_executed_terms(found, op, use, slot, axes).double().flatten(1) for use in found.uses[op]], 1)
    return (terms ** 2).mean(1).cpu().numpy()


@checks(TERM_MOMENTS.check)
def term_moments(model: ShippedModel | UserModule, *, seeds: int = 16, first_seed: int = 0) -> CheckReading:
    """`primitives.mix.TERM_MOMENTS` checked at init at two widths: per op stating it (`_located_terms`), each term's
    mean square (`_term_moments`) at the base build and at `WIDER` times its width (`model.scaled`), the seeds paired,
    gives the RMS slope of its population mean squares along width (`mean_slopes`), less the derived slope of the
    statement's term: the op's multiplier times the product of its operands at their init scales (`derived_factor`,
    `Derivation.forward`). Margin and power `op_margin`, the family's level over the terms read (`_level`); not
    rejected below `POWER`: inconclusive. Null: independent operands at the derived scales, whose slope error is 0 up
    to subleading finite-size terms, which the allowance admits. A seed zero at both widths counts in the means; a term
    zero at both widths at every seed is not read (partial; every term: unmeasured); one zero at one width only
    refutes."""
    if seeds < 2:
        raise ValueError(f"term_moments compares the seeds' spread: at least 2 seeds, not {seeds}")
    d = model.derivation
    premises = term_sites(d, TERM_MOMENTS.check)
    wide = model.scaled({"width": WIDER})
    grows = any(dim.size.get("width") for dim in d.graph.dims.values())
    sites, unmeasured = {}, {}
    for op in premises:
        found = ("no dim grows with width: one build" if not grows else wide if isinstance(wide, str)
                 else _located_terms(model, op))
        if isinstance(found, str):
            unmeasured[op.output.name] = found
        else:
            sites[op] = found
    params = sorted({op.param.name for op, (slot, _) in sites.items() if slot == PARAM})
    moments: dict = {op: [] for op in sites}        # per op, per seed: its terms' (base, wide) mean squares
    derived = {op: engine_slope(sum((d.forward[x.name] for x in op.inputs), derived_factor(op, d)), "width", (1, WIDER))
               for op in sites}
    for seed in _seeds(first_seed, seeds, sites):
        found = [build.gradients(list(sites), params, seed, backward=False) for build in (model, wide)]
        for op, (slot, axes) in sites.items():
            pair = tuple(_term_moments(f, op, slot, axes) for f in found)
            why = next((m for m in pair if isinstance(m, str)), None)
            if why is None and pair[0].shape != pair[1].shape:
                why = f"the builds execute {pair[0].size} and {pair[1].size} terms"
            if why is None:
                moments[op].append(pair)
            else:
                unmeasured.setdefault(op.output.name, why)
    read, partial = {}, {}
    for op, found in moments.items():
        if len(found) < 2:
            unmeasured.setdefault(op.output.name, f"{len(found)} of {seeds} seeds read: no spread to compare")
            continue
        base, widened = (np.array(part) for part in zip(*found))
        zero = (base.sum(0) == 0) & (widened.sum(0) == 0)
        if zero.all():
            unmeasured.setdefault(op.output.name, "every term zero at both widths at every seed: none read")
            continue
        if zero.any():
            partial[op.output.name] = f"{int(zero.sum())} of {zero.size} terms zero at both widths at every seed"
        read[op] = base[:, ~zero], widened[:, ~zero]
    level = _level(sum(b.shape[1] for b, _ in read.values()))
    margins, inconclusive = {}, {}
    for op, (base, widened) in read.items():
        margin, power = op_margin(base, widened, derived[op], level)
        margins[op.output.name] = (margin,)
        if margin >= 1 and power < POWER:
            inconclusive[op.output.name] = _low_power(power, level)
    return CheckReading(TERM_MOMENTS.check, _named(premises), margins, unmeasured, partial, tested=True,
                        inconclusive=inconclusive, reads={op.output.name: len(moments[op]) for op in read})


def load_dispersion(index: torch.Tensor, members: int) -> float:
    """sum_e (c_e - P k / N)^2 / (P k (1 - k / N)) of one execution's selections ``index`` (..., k) of ``members``
    (N): c_e member e's count over its P positions. Its mean is 1 where every member is selected with probability
    k / N independently across positions, whatever the joint law within a position; 0 where k = N."""
    k = index.shape[-1]
    if k >= members:
        return 0.0
    rows = index.reshape(-1, k)
    expected = rows.shape[0] * k / members
    counts = torch.bincount(rows.flatten(), minlength=members).double()
    return float(((counts - expected) ** 2).sum() / (expected * members * (1 - k / members)))


def _exposure_routes(d: Derivation, premises: Mapping) -> dict[str, list | str]:
    """Per site of ``premises`` stating `BALANCED_EXPOSURE`, the routes whose selections it rests on: a route op its
    own; a parameter, the routes its uses carry (`route.carried_selections`); or why none is read."""
    out: dict[str, list | str] = {}
    for site in premises:
        if isinstance(site, str):
            uses = [op for op in param_uses(d.graph, site) if "support_over" in op.attrs]
            routes = [carried_selections(d.graph, op.attrs["support_over"]).get(id(op.output)) for op in uses]
            found = list(dict.fromkeys(r for r in routes if isinstance(r, Op)))
            out[site] = found or "no route carries its uses' selection"
        else:
            out[site.output.name] = [site] if site.kind == Route.kind else (
                f"a {site.kind}'s selection: its members are not one fixed set across positions, not read")
    return out


@checks(BALANCED_EXPOSURE.check)
def balanced_exposure(model: ShippedModel | UserModule, *, seeds: int = 48, first_seed: int = 0) -> CheckReading:
    """`assumptions.BALANCED_EXPOSURE` checked at init: per site stating it (a route; a parameter, its uses' routes,
    `_exposure_routes`), each seed's mean over its route's executions of their load dispersion (`load_dispersion` of
    `route.executed_selection`), against a mean of at most 1 over the seeds, every seed counted (`mean_test`,
    one-sided, exact for every law of a dispersion at least 0; margin p / level): the
    seed is the unit, its selector drawn with its init, its positions with the data; alternative: a mean
    `ALTERNATIVE`. Unequal selection probabilities given the selector (a finite vocabulary, a shared-mean input) raise
    it, as does a selection shared across a sequence's positions. Read where the scores are evidence about the user's
    data (`model.undeclared`) and the selection is read off them (`_unread_selection`)."""
    if seeds < 1:
        raise ValueError(f"balanced_exposure reads the selections of at least 1 seed, not {seeds}")
    d = model.derivation
    premises = {**op_premises(d, BALANCED_EXPOSURE.check), **param_premises(d, BALANCED_EXPOSURE.check)}
    routes = _exposure_routes(d, premises)
    unmeasured = {}
    for site, found in routes.items():
        why = found if isinstance(found, str) else next(filter(None, map(model.undeclared, found)), None)
        if why is not None:
            unmeasured[site] = why
    read = list(dict.fromkeys(op for site, found in routes.items() if site not in unmeasured for op in found))

    def measure(op, runs):          # its executions' mean
        if why := _unread_selection(op, runs[0][2]):
            return why
        return float(np.mean([load_dispersion(executed_selection(op, xs, ctx), xs[0].shape[-1])
                              for xs, _, ctx in runs]))
    dispersion, unread, _ = _per_seed(model, read, seeds, first_seed, measure)
    # a route some seed left unread is tested on the others: what they refute stands
    tested, powerless = _tested({name: mean_test([x - 1 for x in found], [EXCESS_OVER_ONE] * len(found),
                                                 [ALTERNATIVE - 1] * len(found), 1)
                                 for name, found in dispersion.items() if found})
    margins, inconclusive, reads = {}, {}, {}
    for site, found in routes.items():
        if site in unmeasured:
            continue
        for name in (op.output.name for op in found):
            if name in unread:
                unmeasured.setdefault(site, f"{name}: {unread[name]}")
        if named := [op.output.name for op in found if op.output.name in tested]:
            margins[site] = (min(tested[name] for name in named),)
            reads[site] = sum(len(dispersion[name]) for name in named)
            if causes := [powerless[name] for name in named if name in powerless]:
                inconclusive[site] = "; ".join(dict.fromkeys(causes))
    return CheckReading(BALANCED_EXPOSURE.check, _named(premises), margins, unmeasured, tested=True,
                        inconclusive=inconclusive, reads=reads)


def paired_asymmetry(op, executions) -> float:
    """(E phi(z)^2 - E phi(-z)^2) / (E phi(z)^2 + E phi(-z)^2) over the executions of the activation ``op`` at its
    sampled inputs z: what a lower bound pairing phi(z) with phi(-z) reads; odd under z -> -z (0 where both vanish)."""
    sides = [sum(of(op).run(op, [sign * xs[0].double()], w, ctx).pow(2).sum().item() for xs, w, ctx in executions)
             for sign in (1.0, -1.0)]
    total = sum(sides)
    return 0.0 if total == 0 else (sides[0] - sides[1]) / total


@checks(SYMMETRIC_ACT_INPUT.check)
def symmetric_act_input(model: ShippedModel | UserModule, *, seeds: int = 10, first_seed: int = 0) -> CheckReading:
    """`assumptions.SYMMETRIC_ACT_INPUT` checked at init: per activation the derivation states it at
    (`attainment.InitStructure.readings`), each seed's `paired_asymmetry`, against seeds sign-symmetric about 0
    (`sign_flip_test`, two-sided): exact, as the premise is a symmetry in law, not a moment: a pre-activation z
    symmetric in law over the init and data has the seed's whole sample z =d -z, and the statistic is odd in z;
    alternative: one side's second moment `ALTERNATIVE` times the other's; margin p / level. Read where the inputs are
    evidence about the user's data (`model.undeclared`)."""
    if seeds < 1:
        raise ValueError(f"symmetric_act_input reads the activations of at least 1 seed, not {seeds}")
    d = model.derivation
    ops = (InitStructure(d.graph, *zero_at_init(d.graph, zero_scale_params(d))).readings().get(SYMMETRIC_ACT_INPUT, ())
           if SYMMETRIC_ACT_INPUT in d.stated else ())
    premises = {op.output.name: (SYMMETRIC_ACT_INPUT,) for op in ops}
    unmeasured = {op.output.name: why for op in ops if (why := model.undeclared(op)) is not None}
    asymmetry, unread, _ = _per_seed(model, [op for op in ops if op.output.name not in unmeasured], seeds,
                                     first_seed, paired_asymmetry)
    shift = (ALTERNATIVE - 1) / (ALTERNATIVE + 1)
    # a site some seed left unread is tested on the others: what they refute stands
    margins, inconclusive = _tested({name: sign_flip_test(found, [shift] * len(found), 2)
                                     for name, found in asymmetry.items() if found})
    return CheckReading(SYMMETRIC_ACT_INPUT.check, premises, {name: (m,) for name, m in margins.items()},
                        unmeasured | unread, tested=True, inconclusive=inconclusive,
                        reads={name: len(asymmetry[name]) for name in margins})


def block_write_cosine(op, executions) -> float | str:
    """The mean over pairs of blocks (``op``'s executions, one per block) and their sampled positions with nonzero
    writes of the cosine of the two blocks' writes c (x) b (`torch_ops.write_streams` of its inputs 2 and 3), or why
    none is read."""
    lead = executions[0][0][2].dim() - len(op.inputs[2].dims)
    writes = [write_streams(xs[2].double(), xs[3].double()).flatten(lead) for xs, _, _ in executions]
    cosines = []
    for a, b in itertools.combinations(writes, 2):
        norms = a.norm(dim=-1) * b.norm(dim=-1)
        if (read := norms > 0).any():
            cosines.append(((a * b).sum(-1)[read] / norms[read]).mean().item())
    return float(np.mean(cosines)) if cosines else "fewer than two blocks with a nonzero write executed"


@checks(FIXED_MIXING.check)
def writes_across_blocks(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS,
                         first_seed: int = 0) -> CheckReading:
    """`hyper_residual.FIXED_MIXING` checked at init: per op stating it (its rules or its depth sum), each seed's mean
    cosine of its blocks' writes (`block_write_cosine`), within [-1, 1], against seeds of mean 0 (`mean_test`,
    two-sided, exact for every law within those bounds; alternative: the L blocks' sum's second moment at equal norms
    times `ALTERNATIVE`); margin p / level. Read where the inputs are evidence about the user's data
    (`model.undeclared`)."""
    if seeds < 1:
        raise ValueError(f"writes_across_blocks reads the writes of at least 1 seed, not {seeds}")
    d = model.derivation
    premises = _named(op_premises(d, FIXED_MIXING.check)) | _named(sum_premises(d, FIXED_MIXING.check))
    ops = [op for op in d.graph.ops if op.output.name in premises]
    unmeasured = {op.output.name: why for op in ops if (why := model.undeclared(op)) is not None}

    def measure(op, runs):          # (its cosine, its blocks)
        found = block_write_cosine(op, runs)
        return found if isinstance(found, str) else (found, len(runs))
    read, unread, _ = _per_seed(model, [op for op in ops if op.output.name not in unmeasured], seeds, first_seed,
                                measure)
    # a site some seed left unread is tested on the others: what they refute stands
    margins, inconclusive = _tested({
        name: mean_test([c for c, _ in found], [COSINE] * len(found),
                        [(ALTERNATIVE - 1) / (found[-1][1] - 1)] * len(found), 2)
        for name, found in read.items() if found})
    return CheckReading(FIXED_MIXING.check, premises, {name: (m,) for name, m in margins.items()},
                        unmeasured | unread, tested=True, inconclusive=inconclusive,
                        reads={name: len(read[name]) for name in margins})


# a dense input's law against the i.i.d. Gaussian one its premises state (`GAUSSIAN_INPUTS`): a parametric Monte-Carlo
# test per statistic of a sample (seeds, batch, positions, features) in units of the stated RMS. The stated law's
# entries are independent, so a null draw is a whole sample, drawn through the statistic's exact sufficient law where
# it has one (chi^2, Wishart)
GAUSSIAN_ABS = math.sqrt(2 / math.pi)       # E|x| / RMS of a Gaussian


SAMPLE_AXES = (1, 2, 3, 4)


LAW_SEEDS = 4               # the seeds whose distinct samples a law test pools


def _log_size(ratio: np.ndarray) -> np.ndarray:
    return np.abs(np.log(ratio))


def _scale(x: np.ndarray) -> np.ndarray:
    return _log_size((x * x).mean(axis=SAMPLE_AXES))


def _scale_null(rng, n: int, shape) -> np.ndarray:
    entries = math.prod(shape)
    return _log_size(rng.chisquare(entries, n) / entries)


def _anisotropy_of(gram: np.ndarray) -> np.ndarray:
    """||p S / tr S - I||_F^2 of second-moment matrices S (n, p, p)."""
    p = gram.shape[-1]
    return ((gram * (p / np.trace(gram, axis1=1, axis2=2))[:, None, None] - np.eye(p)) ** 2).sum(axis=(1, 2))


def _anisotropy(x: np.ndarray) -> np.ndarray:
    """`_anisotropy_of` the features' uncentred second moments over the rows."""
    rows = x.reshape(len(x), -1, x.shape[-1])
    return _anisotropy_of(np.einsum("nrp,nrq->npq", rows, rows))


def _anisotropy_null(rng, n: int, shape) -> np.ndarray:
    """Over Wishart(I_p, rows) Grams (Bartlett: L L', L lower triangular, chi^2 diagonal, normal below it)."""
    p, rows = shape[-1], math.prod(shape[:-1])
    lower = np.tril(rng.standard_normal((n, p, p)), -1)
    lower[:, np.arange(p), np.arange(p)] = np.sqrt(rng.chisquare(rows - np.arange(p), (n, p)))
    return _anisotropy_of(lower @ lower.transpose(0, 2, 1))


def _abs_ratio(x: np.ndarray) -> np.ndarray:
    return np.abs(np.abs(x).mean(axis=SAMPLE_AXES) / np.sqrt((x * x).mean(axis=SAMPLE_AXES)) - GAUSSIAN_ABS)


def _kurtosis(x: np.ndarray) -> np.ndarray:
    square = x * x
    return np.abs((square * square).mean(axis=SAMPLE_AXES) / square.mean(axis=SAMPLE_AXES) ** 2 - 3)


def _position_sums(x: np.ndarray) -> np.ndarray:
    """|log| of a sequence's sum over its positions' second moment over the positions' own (1 for independent ones)."""
    return _log_size((x.sum(axis=3) ** 2).sum(axis=(1, 2, 3)) / (x * x).sum(axis=SAMPLE_AXES))


def _position_sums_null(rng, n: int, shape) -> np.ndarray:
    """Per sequence and feature, the sum's square is T chi^2_1 and the rest of its positions' squares chi^2_(T-1)."""
    sums, positions = math.prod(shape) // shape[2], shape[2]
    along = rng.chisquare(sums, n)
    return _log_size(positions * along / (along + rng.chisquare(sums * (positions - 1), n)))


def _entries_null(measure: Callable) -> Callable:
    return lambda rng, n, shape: measure(rng.standard_normal((n, *shape)))


def _anisotropic(rng, shape) -> np.ndarray:
    """Half the features (at least one) at `ALTERNATIVE` times the variance."""
    x = rng.standard_normal(shape)
    x[..., :max(shape[-1] // 2, 1)] *= math.sqrt(ALTERNATIVE)
    return x


def _mixed(rng, shape) -> np.ndarray:
    """A Gaussian scale mixture of unit variance whose fourth moment is `ALTERNATIVE` times the Gaussian's."""
    return rng.standard_normal(shape) * np.sqrt(1 + math.sqrt(ALTERNATIVE - 1) * _signs(rng, *shape))


def _position_correlated(rng, shape) -> np.ndarray:
    """Unit-variance positions, equicorrelated so that a sequence's sum has `ALTERNATIVE` times its independent second
    moment."""
    rho = (ALTERNATIVE - 1) / max(shape[3] - 1, 1)
    shared = rng.standard_normal((*shape[:3], 1, shape[4]))
    return math.sqrt(1 - rho) * rng.standard_normal(shape) + math.sqrt(rho) * shared


class LawTest(NamedTuple):
    measure: Callable           # samples (n, *shape) -> their statistics
    null: Callable              # (rng, n, shape) -> n statistics under i.i.d. standard normal entries
    alternative: Callable       # (rng, (n, *shape)) -> n samples of its alternative


def _scaled(rng, shape) -> np.ndarray:
    return math.sqrt(ALTERNATIVE) * rng.standard_normal(shape)


LAW_TESTS = {"scale": LawTest(_scale, _scale_null, _scaled),
             "anisotropy": LawTest(_anisotropy, _anisotropy_null, _anisotropic),
             "abs": LawTest(_abs_ratio, _entries_null(_abs_ratio), _mixed),
             "kurtosis": LawTest(_kurtosis, _entries_null(_kurtosis), _mixed),
             "positions": LawTest(_position_sums, _position_sums_null, _position_correlated)}


SCALE_FREE = ("anisotropy", "abs", "kurtosis")      # what `channel_law.ISOTROPIC_SOURCE` states of a source


def law_test(data: np.ndarray, statistic: str) -> Randomisation:
    """The `Randomisation` of ``statistic`` (`LAW_TESTS`) on ``data`` (seeds, batch, positions, features), in units of
    the stated RMS, against i.i.d. standard normal entries; its power at the statistic's alternative."""
    test = LAW_TESTS[statistic]

    def draw(rng, n):
        return test.null(rng, n, data.shape)

    def power(level):
        found = np.sort(_draws(draw, _null_draws(level), data.size))
        drawn = test.measure(test.alternative(np.random.default_rng(1), (POWER_DRAWS, *data.shape)))
        beyond = found.size - np.searchsorted(found, drawn, side="left")
        return float(((1 + beyond) / (1 + found.size) < level).mean())
    return Randomisation(float(test.measure(data[None])[0]), draw, data.size, power)


def _gate_sources(op) -> list[str]:
    """The dense inputs whose features a gate's channel law reads (`delta_rule.gate_laws`: the reads stating
    `ISOTROPIC_SOURCE`)."""
    return sorted({law.origin for law in gate_laws(op).values() if law is not None and (law.fan_ins or law.sphere)})


def input_laws(model: ShippedModel | UserModule) -> dict[str, tuple[Stated, float | str]]:
    """Per dense input whose first-step constants state its law for `GAUSSIAN_INPUTS` (`StepConstants.input_stated`):
    (that statement, its RMS, or why its law is no i.i.d. one); none where there are none (`first_step_constants`)."""
    constants = first_step_constants(model)
    if isinstance(constants, str):
        return {}
    laws = constants.input_laws
    return {name: (stated, laws[name].rms if laws[name].rho == 0 and not laws[name].rho_across else
                   f"its stated law correlates uses (rho {laws[name].rho:g}): no i.i.d. null")
            for name, stated in constants.input_stated.items() if stated.check == GAUSSIAN_INPUTS}


def _input_samples(model: ShippedModel | UserModule, names, seeds: int, first_seed: int) -> tuple[dict, dict]:
    """(per input of ``names`` read: its distinct values over the seeds read, (seeds, batch, positions, features), as
    the first op reading it executes it; per input some seed left unread, or none reads (no evidence about the user's
    data: `model.undeclared`), why)."""
    graph = model.derivation.graph
    readers = {name: next(op for op in graph.ops if graph.tensors[name] in op.inputs) for name in names}
    unread = {name: why for name, op in readers.items() if (why := model.undeclared(op)) is not None}
    samples: dict[str, list] = {name: [] for name in readers if name not in unread}
    for seed in _seeds(first_seed, seeds, samples):
        executed = _executions(model, [readers[name] for name in samples], seed)
        for name in samples:
            op, runs = readers[name], executed[readers[name]]
            if isinstance(runs, str) or not runs:
                unread.setdefault(name, runs or "not executed")
                continue
            x = runs[0][0][op.inputs.index(graph.tensors[name])].detach().double()
            if not repeats(value := x.reshape(*x.shape[:2], -1).numpy(), samples[name]):
                samples[name].append(value)
    return {name: np.stack(values) for name, values in samples.items() if values}, unread


@checks(GAUSSIAN_INPUTS)
def gaussian_inputs(model: ShippedModel | UserModule, *, seeds: int = LAW_SEEDS, first_seed: int = 0) -> CheckReading:
    """`GAUSSIAN_INPUTS` checked on declared data at the base build: per dense input whose first-step constants state
    it i.i.d. Gaussian at RMS r (`StepConstants.input_stated`) every `LAW_TESTS` statistic in units of r, per op
    whose gate reads a source isotropic (`channel_law.ISOTROPIC_SOURCE`) the `SCALE_FREE` ones on that source: one
    family over the distinct (input, statistic) tests, on the seeds' distinct batches pooled (the null's entries are
    independent)."""
    laws, gates = input_laws(model), op_premises(model.derivation, GAUSSIAN_INPUTS)
    scales = {name: rms for name, (_, rms) in laws.items() if not isinstance(rms, str)}
    keys = ({name: [(name, s) for s in LAW_TESTS] for name in scales}
            | {op.output.name: [(source, s) for source in _gate_sources(op) for s in SCALE_FREE] for op in gates})
    samples, unread = _input_samples(model, {source for found in keys.values() for source, _ in found}, seeds,
                                     first_seed)
    tests = {(source, s): law_test(samples[source] / scales.get(source, 1.0), s)
             for found in keys.values() for source, s in found if source in samples}
    # a source some seed left unread is tested on the others: what they refute stands
    margins, inconclusive, reads = _by_site(*_tested(tests), keys, {key: len(samples[key[0]]) for key in tests})
    unmeasured = ({name: rms for name, (_, rms) in laws.items() if isinstance(rms, str)}
                  | {site: unread[source] for site, found in keys.items() for source, _ in found if source in unread})
    return CheckReading(GAUSSIAN_INPUTS, _named({name: (stated,) for name, (stated, _) in laws.items()} | gates),
                        margins, unmeasured, tested=True,
                        inconclusive={site: cause for site, cause in inconclusive.items() if site not in unmeasured},
                        reads=reads)


# a sign read's step-one law (`finite_width.declare`): stated on the reads its declared crossovers name

def crossover_premises(d: Derivation, check: Check) -> dict[str, tuple[Stated, ...]]:
    """Per read some crossover of which rests on a premise ``check`` checks (`Crossover.under`: a declared first-step
    law, `finite_width.declare`), by its output's name, those premises."""
    found: dict[str, tuple[Stated, ...]] = {}
    for crossovers in d.crossovers.values():
        for c in crossovers:
            if items := _of(c.under, check):
                found[c.tensor] = tuple(dict.fromkeys(found.get(c.tensor, ()) + items))
    return found


def _batched(t, x: torch.Tensor) -> torch.Tensor | str:
    """Executed ``t``'s value ``x`` as (examples, uses per example, features), or why its layout places no leading
    example axis."""
    layout = _layout(t, x.dim())
    if len(layout) != x.dim() or layout[0] != "batch" or layout.count("batch") != 1:
        return f"{t.name}: its executed layout places no leading example axis"
    return x.double().reshape(x.shape[0], -1, math.prod(x.shape[x.dim() - len(t.dims):]))


def half_cosine(cotangents: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]) -> float | None:
    """<G_1, G_2> / (||G_1|| ||G_2||) pooled over executions, G_h = sum_u d_u x_u^T over half h of the examples (each
    (examples, uses, features)): mean 0 where the cotangents are independent of sign-symmetric inputs (flipping one
    half's inputs negates it), raised by a mean gradient; None where a half's is zero."""
    inner = first = second = 0.0
    for d, x in zip(cotangents, inputs):
        half = len(x) // 2
        g1, g2 = (torch.einsum("buo,bui->oi", d[part], x[part]) for part in (slice(None, half), slice(half, None)))
        inner += float((g1 * g2).sum())
        first += float(g1.square().sum())
        second += float(g2.square().sum())
    return None if first * second == 0 else inner / math.sqrt(first * second)


def _sign_reads(found: GradientPass, op) -> tuple[list, list, torch.Tensor] | str:
    """(per execution of read ``op`` carrying a loss gradient, its cotangents and inputs as (examples, uses, features)
    (`_batched`); their input rows), or why none is read."""
    uses = found.uses[op]
    if isinstance(uses, str):
        return uses
    cotangents, inputs = [], []
    for use in uses:
        if use.grad is None:
            continue
        if not use.inputs[0].is_floating_point():
            return f"{op.inputs[0].name}: its input is ids, no Gaussian coordinates"
        d, x = _batched(op.output, use.grad), _batched(op.inputs[0], use.inputs[0])
        if isinstance(d, str) or isinstance(x, str):
            return d if isinstance(d, str) else x
        if d.shape[:2] != x.shape[:2]:
            return f"{op.output.name}: its output's uses are not its input's"
        cotangents.append(d)
        inputs.append(x)
    if not cotangents:
        return "no execution carries a loss gradient"
    return cotangents, inputs, torch.cat([x.reshape(-1, x.shape[-1]) for x in inputs])


@checks(SIGN_INDEPENDENCE)
def cotangent_sign_independence(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS,
                                first_seed: int = 0) -> CheckReading:
    """`effective_positions.SIGN_LAW` and `finite_width.FIRST_STEP_SIGN_LAW` checked at init on declared data and loss
    (`model.surrogate`): per read stating them, its distinct input rows over `LAW_SEEDS` seeds by the `SCALE_FREE`
    `law_test`s, and per seed with distinct data its `half_cosine` against mean at most 0 (`mean_test`, one-sided,
    within `COSINE`; alternative: a mean gradient's square (`ALTERNATIVE` - 1) times the rest's): one family, margin
    p / level."""
    if seeds < 1:
        raise ValueError(f"cotangent_sign_independence reads the gradients of at least 1 seed, not {seeds}")
    d = model.derivation
    premises = crossover_premises(d, SIGN_INDEPENDENCE)
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = dict.fromkeys(premises, why) if why is not None else {}
    read = [op for op in d.graph.ops if op.output.name in premises and op.output.name not in unmeasured]
    cosines: dict[str, list[float]] = {op.output.name: [] for op in read}
    rows: dict[str, list[torch.Tensor]] = {op.output.name: [] for op in read}
    pooled: list = []
    for seed in _seeds(first_seed, seeds, read):
        found = model.gradients(read, [], seed)
        if repeats(found.data, pooled):
            continue        # its data are a pooled seed's again: not independent of it
        pooled.append(found.data)
        for op in read:     # every seed is read: one unread keeps what the others refute
            reading = _sign_reads(found, op)
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
                continue
            if len(rows[op.output.name]) < LAW_SEEDS:
                rows[op.output.name].append(reading[2])
            if (cosine := half_cosine(*reading[:2])) is not None:
                cosines[op.output.name].append(cosine)
    for name, found in cosines.items():
        if rows[name] and not found:
            unmeasured.setdefault(name, "no seed's two half-batches both carry a gradient: no cross moment is read")
    tests = {(name, s): law_test(torch.unique(torch.cat(found), dim=0).numpy()[None, None], s)
             for name, found in rows.items() if found for s in SCALE_FREE}
    tests |= {(name, "cross"): mean_test(found, [COSINE] * len(found), [1 - 1 / ALTERNATIVE] * len(found), 1)
              for name, found in cosines.items() if found}
    keys = {name: [key for key in tests if key[0] == name] for name in premises}
    margins, inconclusive, reads = _by_site(*_tested(tests), keys, {key: test.units for key, test in tests.items()})
    return CheckReading(SIGN_INDEPENDENCE, premises, margins, unmeasured, tested=True, inconclusive=inconclusive,
                        reads=reads)


def _mean_square(copies) -> tuple[float, float] | str:
    """(the mean square of the moving rows' entries of ``copies``' first-step gradients, as their transform reads them
    (`_step_reads`: the loss gradient plus, under coupled L2, the decay times the weight; a member's out rows), their
    groups' one eps), or why none is read."""
    squares = entries = 0.0
    eps = {copy.group.get("eps") or 0.0 for copy in copies if copy.group is not None}
    if len(eps) > 1:
        return f"its copies step at several eps {sorted(eps)}: no one u to read"
    for copy in copies:
        read = _step_reads(copy)
        if isinstance(read, str):
            return read
        members, rows = EngineOptimizer.members(copy.group, copy.before)
        g = read[0].double().reshape(members * rows, -1)
        moving = g[g.any(1)]
        squares, entries = squares + float(moving.square().sum()), entries + moving.numel()
    return (squares / entries, eps.pop()) if entries else "its gradient is zero: no row to read"


def _positions(d: Derivation, name: str) -> list[float]:
    """The 1/P_eff values the step-one crossovers of read ``name`` carry (`finite_width._declared`'s count)."""
    return sorted({1 / b.base for found in d.crossovers.values() for c in found if c.tensor == name
                   and c.damping is not None for b in c.base if b.input == SignAction.reads and b.base is not None})


@checks(DECLARED_DAMPING)
def declared_damping(model: ShippedModel | UserModule, *, seeds: int = MEAN_SEEDS, first_seed: int = 0) -> CheckReading:
    """`finite_width.damping_premise` checked on the first step from init at the base build: per read stating it, the
    u its crossovers carry (`Crossover.damping`) and each seed's mean square m of its parameter's moving gradient
    entries (`_mean_square`). For u > 0: u^2 m / eps^2 - 1 against seeds of mean at most 0 (`mean_test`, one-sided,
    within `EXCESS_OVER_ONE`; alternative: m `ALTERNATIVE` times (eps / u)^2), margin p / level. For u = 0 (the sign
    limit), each seed's `negligible_damping` at its crossover's P_eff (the certified interval's end the crossover is
    derived at, `finite_width._declared`) over eps / sqrt(m). A zero eps is read exactly
    (`derived` where u is zero too). The
    gradient's law is the data's and the loss's: read only where inputs and targets are declared data and the loss is
    the user's (`model.surrogate`)."""
    if seeds < 1:
        raise ValueError(f"declared_damping reads the step of at least 1 seed, not {seeds}")
    d = model.derivation
    premises = crossover_premises(d, DECLARED_DAMPING)
    dampings = {name: sorted({c.damping for found in d.crossovers.values() for c in found
                              if c.tensor == name and c.damping is not None}) for name in premises}
    params = {op.output.name: op.param.name for op in d.graph.ops if op.output.name in premises and op.param}
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = dict.fromkeys(premises, why) if why is not None else {}
    for name, found in dampings.items():
        if name not in params:
            unmeasured.setdefault(name, "it reads no parameter: no step to read")
        elif len(found) != 1:
            unmeasured.setdefault(name, f"its crossovers are declared at dampings {found}: no one u to read")
        elif found == [0.0] and len(_positions(d, name)) != 1:
            unmeasured.setdefault(name, f"its crossovers read P_eff at {_positions(d, name)}: no one meeting to read")
    read = [name for name in premises if name not in unmeasured]
    squares: dict[str, list[float]] = {name: [] for name in read}
    exact: dict[str, list[float]] = {name: [] for name in read}
    undamped: dict[str, int] = dict.fromkeys(read, 0)      # seeds read at eps = 0
    for seed in _seeds(first_seed, seeds, read):
        stepped = model.step(sorted({params[name] for name in read}), seed)
        for name in read:
            (u,), copies = dampings[name], stepped[params[name]]
            if isinstance(copies, str) or not copies:
                unmeasured.setdefault(name, copies or NO_COPY)
                continue
            found = _mean_square(copies)
            if isinstance(found, str):
                unmeasured.setdefault(name, found)
                continue
            square, eps = found
            if eps == 0:
                undamped[name] += 1
                exact[name].append(math.inf if u == 0 else 0.0)
            elif u == 0:
                exact[name].append(negligible_damping(_positions(d, name)[0]) / (eps / math.sqrt(square)))
            else:
                squares[name].append(u * u * square / eps ** 2 - 1)
    tests = {name: mean_test(found, [EXCESS_OVER_ONE] * len(found), [ALTERNATIVE - 1] * len(found), 1)
             for name, found in squares.items() if found}
    margins, inconclusive = _tested(tests)
    held = {name: "eps and the declared u are both zero: no row is damped" for name, found in exact.items()
            if found and undamped[name] == len(found) and dampings[name] == [0.0]}
    return CheckReading(DECLARED_DAMPING, premises, {name: (m,) for name, m in margins.items()} | {
                            name: tuple(found) for name, found in exact.items() if found and name not in held},
                        unmeasured, tested=True, inconclusive=inconclusive,
                        reads={name: test.units for name, test in tests.items()} | {
                            name: len(found) for name, found in exact.items() if found and name not in held},
                        derived=held)
