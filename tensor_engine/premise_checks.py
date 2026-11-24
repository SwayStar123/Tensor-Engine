"""Premise checks: each reads a stated assumption (`Stated.check`) on a `validate.ShippedModel` or a
`validate.UserModule` and gives a `validate.CheckReading`. A check validates; it sets no coefficient."""

from __future__ import annotations

import itertools
import math
from dataclasses import fields, is_dataclass, replace
from functools import partial
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from scipy import stats

from . import provenance, roles
from .assumptions import (BOUNDED_RADIAL_SHARE, DENSE_GRADIENT_SUPPORT, EPS_ATTENUATED_ROWS, EXACT_CANCELLATION,
                          FIXED_NORM_GROUP_ENTRIES, LOSS_INVARIANT_PARAMETER, NORM_EPS_DOMINANCE, SPREAD_ATTENTION,
                          UNCORRELATED_COPY_GRADIENTS, UNCORRELATED_TERMS, UNIFORM_IDS, UNREACHED_PARAMETER,
                          USE_POSITIONS, USE_SUM_NONCANCELLATION, ZERO_PRODUCTS, Check, GradientScale, Stated)
from .calculus import (BLOCK_SECOND_MOMENT, CAPPED_RANK_GRADIENT, DAMPING_ABOVE_ROUNDOFF, FULL_RANK_GRADIENT,
                       RANK_ONE_GRADIENT, Transform)
from .claims.updates import NEWTON_SCHULZ_BAND
from .errors import UnsupportedMeasurementError
from .frontend import REGULAR_PARAMETER_MAP
from .graph import AVERAGED, Graph
from .input_set import further_uses
from .lipschitz import feature_axes, features_last, layout_of
from .liveness import LOSS_READS_ALL, Liveness
from .newton_schulz import NEWTON_SCHULZ_LINEAR_GAIN, ORTHOGONAL_LINEAR_BRANCH, ROW_BLOCK_SATURATION
from .onset import onset
from .param_geometry import LOOKUP_ENCODINGS, is_lookup_input, slice_bounds
from .parts import GRADIENT_FREE_SLICE, LOSS_INVARIANT_SLICE, gradient_free_parts, slices_of
from .precision.rounding import NORMAL_RANGE, rounding_noise
from .primitives import of
from .primitives.base import OUTPUT, PARAM, Sums, UndeclaredSums, weights_logits
from .primitives.residual import UNCORRELATED_WRITES
from .primitives.softmax import plain_rows
from .provenance import UNCORRELATED_COORDINATES, scoped, zero_set
from .rules import coherent_dims, summed_dims
from .sde import TrainingScale
from .solve import BUFFERS_COINCIDE, Derivation, _buffered_updates
from .torch_optim import EngineOptimizer
from .update_norms import DENSE_RANK_ONE_FACTOR
from .validate import (ERROR_RATE, NO_COPY, CheckReading, GradientPass, ShippedModel, Stepped, Use, UserModule,
                       _loss_positions, _repeats, t_ppf)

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


def _smallest_ratio(op, executions, attenuated: bool) -> tuple[float, int, int, int] | str:
    """(the smallest ratio of a read row's normalising moment to its epsilon over ``executions`` of ``op``, inf for a
    zero epsilon; the rows sampled; those not read: a moment at most the statistic's rounding floor, exactly zero for
    an uncentred one; with ``attenuated`` (it states `EPS_ATTENUATED_ROWS`), those at the leading positions its input's
    producer declares vanishing, `norm.attenuated_rows`), or why there is none (a non-finite epsilon). A non-finite
    moment raises."""
    from .primitives.norm import attenuated_rows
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
        if attenuated and (lead := attenuated_rows(op, ctx)):  # the executed axis after the batch holds the positions
            vanishing[:, :min(lead, moment.shape[1])] = True
        excluded += int(vanishing.sum())
        read = (moment > floor) & ~vanishing
        rows += moment.numel() - int(vanishing.sum())
        zero += int(((moment <= floor) & ~vanishing).sum())
        if read.any():
            ratios.append(math.inf if eps == 0 else (moment[read].min() / eps).item())
    if not ratios:
        return "no row with a moment above its rounding floor executed"
    return min(ratios), rows, zero, excluded


@checks(NORM_EPS_DOMINANCE.check)
def norm_eps_dominance(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.NORM_EPS_DOMINANCE` checked at init: per op stating it, each seed's smallest ratio of a sampled
    row's normalising moment to its epsilon (`_smallest_ratio`; the claim's eps <= ms holds at 1); an op whose
    sampled rows include zero ones (data-dependent: not the claim's) is partial; rows read under
    `EPS_ATTENUATED_ROWS` are left out and counted (``excluded``); one whose inputs as executed are no
    evidence about the user's data (`model.undeclared`) is unmeasured. It validates; it sets no coefficient."""
    d = model.derivation
    stating = [op for op in d.graph.ops if NORM_EPS_DOMINANCE in of(op).stated(op, d.assumptions)]
    unmeasured = {op.output.name: why for op in stating if (why := model.undeclared(op)) is not None}
    ops = [op for op in stating if op.output.name not in unmeasured]
    attenuated = [op for op in ops if EPS_ATTENUATED_ROWS in of(op).stated(op, d.assumptions)]
    margins: dict[str, list[float]] = {op.output.name: [] for op in ops}
    zero_rows = {op.output.name: [0, 0] for op in ops}
    excluded = {op.output.name: 0 for op in ops}
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        executed = _executions(model, ops, seed)
        if unread := [op.output.name for op in ops if op not in executed]:
            raise ValueError(f"{type(model).__name__}.executions returned nothing for {', '.join(unread)}")
        for op in ops:
            found = executed[op]
            reading = found if isinstance(found, str) else _smallest_ratio(op, found, op in attenuated)
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
            else:
                ratio, rows, zero, left = reading
                margins[op.output.name].append(ratio)
                excluded[op.output.name] += left
                zero_rows[op.output.name][0] += zero
                zero_rows[op.output.name][1] += rows
    partial = {name: f"{zero} of {rows} sampled rows have a zero moment (at most its rounding floor)"
               for name, (zero, rows) in zero_rows.items() if zero}
    left = {name: f"{count} rows at the leading positions its input's producer declares vanishing, read under "
                  f"{EPS_ATTENUATED_ROWS.name!r}" for name, count in excluded.items() if count}
    return CheckReading({name: tuple(found) for name, found in margins.items() if found}, unmeasured, partial,
                        excluded=left)



def _executions(model: ShippedModel | UserModule, ops, seed: int) -> dict:
    """`model.executions` of ``ops`` at ``seed``; where the executor does not run them, the refusal for each."""
    try:
        return model.executions(ops, seed)
    except UnsupportedMeasurementError as error:
        return {op: str(error) for op in ops}


def _params_stating(d: Derivation, stated: Stated) -> list[str]:
    return sorted(name for name, items in d.param_stated.items() if stated in items)


def _zero_at_init(d: Derivation, names) -> dict[str, str]:
    """Per parameter of ``names`` whose gradient the graph zeroes at init (a zero-initialised read on its way to the
    loss, `onset`), why."""
    first = onset(d.graph, strict=False).update
    return {name: f"its gradient is structurally zero at init (`onset`: first update at step {first.get(name)})"
            for name in names if first.get(name) != 1}


def param_uses(graph, name: str) -> list:
    """The ops reading parameter ``name`` its gradient flows through (not a detached read)."""
    return [op for op in graph.ops if op.param is not None and op.param.name == name
            and not op.attrs.get("parameter_detached")]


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
    at = param.shape.index(param.out_dims[0])
    if tuple(param.shape[at:at + len(param.out_dims)]) != tuple(param.out_dims):
        return "its rows are not contiguous stored axes"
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


def _zero_rate(reads: torch.Tensor, zeros: torch.Tensor) -> float | None:
    """The per-seed rate p of exact zeros at the coordinates witnessed nonzero at some seed (``reads`` seeds read,
    ``zeros`` of them zero), corrected for that selection: the p at which their zero counts given a nonzero,
    E[Z | Z < s] for Z ~ Binomial(s, p), sum to the observed ones (bisection: it rises with p); None: none witnessed."""
    witnessed = reads > zeros
    s, z = reads[witnessed].double(), zeros[witnessed].double()
    if not len(s):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        lo, hi = (p, hi) if float(((s * p - s * p ** s) / (1 - p ** s)).sum()) < float(z.sum()) else (lo, p)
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
    coordinate is zero at a seed independently at one common rate, plugged in as known (`_zero_rate` of the witnessed
    ones; the model's pooled rate where a parameter has none), the chance of as many (`_chance_tail`) at least
    `ERROR_RATE` split over the parameters, naming the seeds that decide (`_deciding`); beyond chance, an init's, the
    data's or a cancellation's zero the graph does not make. A parameter whose gradient the graph zeroes at init (a
    zero-initialised read on its way to the loss, `onset`) is unmeasured."""
    from .torch_ops import ENCODINGS
    d = model.derivation
    stating = _params_stating(d, stated)
    unmeasured = _zero_at_init(d, stating)
    params = [name for name in stating if name not in unmeasured]
    lookups = {name: param_uses(d.graph, name) for name in params
               if d.params[name].geometry.gradient_support == "columns"}
    reading = {op: found for op in d.graph.ops if (found := [i for i, t in enumerate(op.inputs) if t.producer is None
                                                             and ENCODINGS[t.encoding].build is None])}
    counts: dict[str, dict] = {name: {} for name in params}    # per stored copy: (seeds required at, of them zero)
    zero_inputs = None                                          # why some seed's inputs were not free of zeros
    cotangents = torch.Generator().manual_seed(first_seed)
    for seed in range(first_seed, first_seed + seeds) if params else ():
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
    pooled = _zero_rate(*(torch.cat([f[k] for f in flat.values()]) for k in (0, 1))) if flat else None
    level = ERROR_RATE / max(len(flat), 1)
    margins, partial, failures = {}, {}, {}
    # a proof of a coordinate the seeds witnessed would contradict them: only zeros at every seed need one
    live = model.live() if any(((r > 0) & (z == r)).any() for r, z in flat.values()) else None
    for name, (reads, zeros) in flat.items():
        required, missing = int((reads > 0).sum()), int(((reads > 0) & (zeros == reads)).sum())
        rate = _zero_rate(reads, zeros)
        rate = pooled if rate is None else rate
        seen = None
        if missing:
            label, at = next((label, at) for label, (r, z) in counts[name].items()
                             if len(at := ((r > 0) & (z == r)).nonzero()))
            seen = (f"{missing} of {required} required coordinates zero at every seed (first: {label} at "
                    f"{tuple(at[0].tolist())}), on {model.inputs_read}"
                    + ("" if zero_inputs is None else f", declared data; {zero_inputs}"))
        proof = _proof(live, d.graph.params[name], dead.get(name, ()))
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
                             f"at {rate:.3g} per seed give as many with chance {chance:.3g}; "
                             + _deciding(required, missing, rate, level, int(reads.max())))
        elif missing:               # no proof from the graph: the init's zeros, the data's or a cancellation's
            margins[name] = (1.0,)
            partial[name] = f"{seen}; not proved dead ({live if isinstance(live, str) else 'liveness'})"
        else:
            margins[name] = (1.0,)
    return CheckReading(margins, unmeasured, partial, failures)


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


def radial_floor(entries: int, dtype: torch.dtype) -> float:
    """The rounding floor of an exactly radial u's tangential fraction over ``entries`` recorded in ``dtype`` (unit
    roundoff r): the projection's two dot products (2n r, Higham), its quotient, scaling and difference (3 r), and u's
    entrywise formation (input over statistic, gain, consumer's backward: 3 r)."""
    return (2 * entries + 6) * torch.finfo(dtype).eps / 2


def _radial_margin(op, uses) -> float | str:
    """The smallest tangential fraction over its `radial_floor` among the statistics of ``uses`` of ``op`` with a
    nonzero output gradient, or why there is none."""
    smallest = math.inf
    for use in uses:
        if use.grad is None:
            return "no loss gradient reaches its output"
        found = of(op).tangential_fraction(op, use)
        if found is None:
            raise NotImplementedError(f"{op.output.name}: op kind {op.kind!r} states bounded radial share but executes "
                                      "no tangential fraction (`Primitive.tangential_fraction`)")
        fraction, entries = found
        read = fraction[~fraction.isnan()]
        if len(read):
            smallest = min(smallest, read.min().item() / radial_floor(entries, use.grad.dtype))
    return "no statistic with a nonzero output gradient executed" if smallest == math.inf else smallest


@checks(BOUNDED_RADIAL_SHARE.check)
def bounded_radial_share(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.BOUNDED_RADIAL_SHARE` checked at init: per op stating it, each seed's smallest tangential fraction
    of a sampled statistic's output gradient over its rounding floor (`_radial_margin`); a structurally radial gradient
    (a consumer reading only the output's magnitude) sits at the floor and refutes. Law-free: a tangential part above
    the floor is a witness that what follows reads the output's direction under every input law. A statistic with a
    zero output gradient holds exactly (its backward is zero, as the rule reads it)."""
    d = model.derivation
    ops = [op for op in d.graph.ops if BOUNDED_RADIAL_SHARE in of(op).stated(op, d.assumptions)]
    margins: dict[str, list[float]] = {op.output.name: [] for op in ops}
    unmeasured = {}
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        found = model.gradients(ops, (), seed)
        for op in ops:
            uses = found.uses[op]
            reading = uses if isinstance(uses, str) else _radial_margin(op, uses)
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
            else:
                margins[op.output.name].append(reading)
    return CheckReading({name: tuple(found) for name, found in margins.items() if found}, unmeasured)

NULL_DRAWS = 20000          # fixed-seed draws of a Monte-Carlo null
KEY_AXIS = 2                # of executed scores and weights, (batch, queries, keys, *dims) (`softmax.softmax`)


def _collisions(ids: np.ndarray) -> np.ndarray:
    """Per row of ``ids``, the pairs of its entries holding one id, sum_i n_i (n_i - 1) / 2."""
    ids = np.sort(ids, axis=-1)
    index = np.broadcast_to(np.arange(ids.shape[-1]), ids.shape)
    starts = np.ones(ids.shape, dtype=bool)
    starts[..., 1:] = ids[..., 1:] != ids[..., :-1]
    return (index - np.maximum.accumulate(np.where(starts, index, 0), axis=-1)).sum(-1)


def _p_value(observed: float, draw: Callable, units: int, draws: int) -> float:
    """The one-sided p-value of ``observed`` among ``draws`` null statistics, ``draw(rng, n)`` giving n of them over
    ``units`` entries each: fixed-seed Monte Carlo, drawn in chunks."""
    rng, beyond = np.random.default_rng(0), 0
    chunk = max(1, 2 ** 22 // max(units, 1))
    for start in range(0, draws, chunk):
        beyond += int((draw(rng, min(chunk, draws - start)) >= observed).sum())
    return (1 + beyond) / (1 + draws)


def collision_p_value(ids, size: int, draws: int = NULL_DRAWS) -> float:
    """The one-sided p-value of the collision count of ``ids`` (a skewed law raises it) under as many ids i.i.d.
    uniform over ``size`` (`_p_value`)."""
    ids = np.asarray(ids).ravel()
    return _p_value(_collisions(ids), lambda rng, n: _collisions(rng.integers(0, size, (n, ids.size))), ids.size,
                    draws)


def _lookup_reads(d) -> dict:
    """Per op stating `UNIFORM_IDS`, the indices of the id inputs it reads under it (`param_geometry.LOOKUP_ENCODINGS`)."""
    return {op: [i for i, t in enumerate(op.inputs)
                 if is_lookup_input(t) and UNIFORM_IDS in LOOKUP_ENCODINGS[t.encoding].stated]
            for op in d.graph.ops if UNIFORM_IDS in of(op).stated(op, d.assumptions)}


@checks(UNIFORM_IDS.check)
def uniform_ids(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.UNIFORM_IDS` checked at init: per op stating it, per id input it reads, the distinct batches
    executed over the seeds (once per forward: a graph input; a batch repeated at another seed is one draw, not two),
    pooled over batches and positions, against as many uniform ids (`collision_p_value`); margin p / level,
    `ERROR_RATE` split over the inputs tested. Where even one id throughout would not reach p below the level, the
    sample cannot reject: unmeasured. The ids are the law itself: read only where they are declared data. Power grows
    with the ids pooled: ids uniform over 64 of 4096 (a 64x skew) confirmed 3 of 20 times on 12 ids (batch 1, 4
    positions, 3 seeds)."""
    from .torch_ops import ENCODINGS
    if seeds < 1:
        raise ValueError(f"uniform_ids reads the ids of at least 1 seed, not {seeds}")
    reads = _lookup_reads(model.derivation)
    unmeasured = {op.output.name: "it reads no id input" for op, found in reads.items() if not found}
    if not model.inputs_are_data:
        unmeasured |= {op.output.name: "ids are not declared data" for op in reads}
    ops = [op for op in reads if op.output.name not in unmeasured]
    pooled: dict[str, tuple[int, list]] = {}       # id input -> (its size, its ids at each seed)
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        executed = _executions(model, ops, seed)
        read = set()
        for op in ops:
            runs = executed[op]
            for i in reads[op] if op.output.name not in unmeasured else ():
                t = op.inputs[i]
                if isinstance(runs, str) or not runs:
                    unmeasured[op.output.name] = runs or "not executed"
                elif t.name not in read:        # once per forward: a graph input
                    x = runs[0][0][i]
                    try:
                        ids = ENCODINGS[t.encoding].ids(x).cpu().numpy()
                    except UnsupportedMeasurementError as error:
                        unmeasured[op.output.name] = str(error)
                        continue
                    read.add(t.name)
                    size = math.prod(x.shape[x.dim() - len(t.dims):])      # its dims trail the batch and positions
                    batches = pooled.setdefault(t.name, (size, []))[1]
                    if not _repeats(ids, batches):
                        batches.append(ids)
    tested = {op.output.name: {op.inputs[i].name for i in reads[op]} for op in ops if op.output.name not in unmeasured}
    inputs = set().union(*tested.values())
    level = ERROR_RATE / max(len(inputs), 1)
    p, unreachable = {}, {}
    for t in inputs:
        ids, size = np.concatenate(pooled[t][1]), pooled[t][0]
        p[t] = collision_p_value(ids, size)
        if (least := collision_p_value(np.zeros_like(ids), size)) >= level:
            unreachable[t] = (f"the sample cannot reject: {len(ids)} ids all one id would have p {least:.3g}, not "
                              f"below the level {level:.3g}")
    unmeasured |= {name: unreachable[t] for name, found in tested.items() for t in sorted(found) if t in unreachable}
    return CheckReading({name: (min(p[t] for t in found) / level,) for name, found in tested.items()
                         if name not in unmeasured}, unmeasured)



def _normaliser(op) -> tuple | None:
    """(the op normalising the logits behind the weights ``op`` states spread for, the logits' input index): ``op``
    where its logits are one of its inputs, else its weights' producer; None if neither."""
    for o in (op, *(t.producer for t in op.inputs if weights_logits(t) is not None)):
        logits = of(o).logits(o)
        if found := [i for i, t in enumerate(o.inputs) if t is logits]:
            return o, found[0]
    return None


def _row_variances(op, i: int, executions, rms) -> np.ndarray | str:
    """Per sampled row of the normalising ``op``'s executions (logits input ``i``) with two or more unmasked keys, or a
    non-finite unmasked score: its scores' variance over the unmasked keys (unbiased) over the predicted mean square
    ``rms`` at that execution's layer (0 / 0 reads 0; NaN for a non-finite score); or why none is read. Unmasked: the
    keys ``op`` weights on all-zero scores, a masked logit (-inf where its keys are restricted upstream) kept."""
    if isinstance(rms, str) or len(rms) not in (1, len(executions)):
        return rms if isinstance(rms, str) else f"{len(executions)} executions of {len(rms)} predicted layers"
    restricted = not plain_rows(op.inputs[i])
    out = []
    for (xs, w, ctx), layer_rms in zip(executions, rms if len(rms) > 1 else rms * len(executions)):
        if op.param is not None and w is None:
            return f"{op.output.name}: its parameter as used is not recorded"
        scores = xs[i].double()
        hidden = (scores == -math.inf) & restricted
        unmasked = of(op).run(op, [*xs[:i], torch.where(hidden, -math.inf, 0.0), *xs[i + 1:]], w, ctx) > 0
        finite = unmasked & scores.isfinite()
        nonfinite = (unmasked & ~finite).any(KEY_AXIS)
        keys = unmasked.sum(KEY_AXIS)
        mean = torch.where(finite, scores, 0.0).sum(KEY_AXIS, keepdim=True) / keys.clamp(min=1).unsqueeze(KEY_AXIS)
        variance = (torch.where(finite, scores - mean, 0.0) ** 2).sum(KEY_AXIS) / (keys - 1).clamp(min=1)
        ratio = torch.where(variance == 0, 0.0, variance / layer_rms ** 2)     # one key: weight 1
        out.append(torch.where(nonfinite, math.nan, ratio)[(keys >= 2) | nonfinite].cpu().numpy())
    return np.concatenate(out)


def _predicted_rms(model, scores: torch.Tensor, name: str, cache: dict) -> list | str:
    """``model.predicted_rms`` of tensor ``name`` at the (batch, positions) ``scores`` executed at, or why there is
    none; ``cache``: each shape's predictions, filled as read."""
    shape = tuple(scores.shape[:2])
    if shape not in cache:
        try:
            cache[shape] = model.predicted_rms(shape[1], shape[0])
        except NotImplementedError as error:
            cache[shape] = f"no predicted score RMS: {error}"
    found = cache[shape]
    return found if isinstance(found, str) else found[name]


@checks(SPREAD_ATTENTION.check)
def spread_attention(model: ShippedModel | UserModule, *, seeds: int = 5, first_seed: int = 0) -> CheckReading:
    """`assumptions.SPREAD_ATTENTION` checked at init: per op stating it, each seed's mean over sampled rows of the
    scores' within-row variance over their predicted mean square (`_row_variances`; 1 for i.i.d. scores at the
    predicted RMS, less where rows share a part), against 1 across seeds (`_log_mean_margin`), `ERROR_RATE` split over
    the distinct normalisers: the seeds' own spread is the noise, since the engine predicts no finite-width score law
    beyond the mean square. A row with a non-finite unmasked score refutes. Read where the logits are evidence about
    the user's data (`model.undeclared`). Power: the bound sits t_{1 - level, seeds - 1} / sqrt(seeds) seed sds of the
    log ratio below its mean (one normaliser: 1.69 at 3 seeds, 0.95 at the default 5); a 2x score variance at one
    layer of the shipped transformer is refuted 10 of 10 times at 5 seeds, 4 of 10 at 3."""
    if seeds < 2:
        raise ValueError(f"spread_attention compares the seeds' spread: at least 2 seeds, not {seeds}")
    d = model.derivation
    stating = [op for op in d.graph.ops if SPREAD_ATTENTION in of(op).stated(op, d.assumptions)]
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
    for seed in range(first_seed, first_seed + seeds) if ops else ():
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
    level = ERROR_RATE / max(len(ops), 1)
    margins = {found: why.get(found) or _log_mean_margin(np.array(read), level) for found, read in means.items()}
    unmeasured |= {site.output.name: found for site in sites if isinstance(found := margins[normalising[site]], str)}
    failures = {site.output.name: f"{nonfinite[normalising[site]]} sampled rows hold a non-finite unmasked score"
                for site in sites if nonfinite[normalising[site]]}
    return CheckReading({site.output.name: (margins[normalising[site]],) for site in sites
                         if site.output.name not in unmeasured}, unmeasured, failures=failures)


def _log_mean_margin(ratios: np.ndarray, level: float) -> float | str:
    """exp(-b / 2), b the one-sided Student-t lower bound at ``level`` on the mean log of the seeds' mean-square
    ``ratios``: at least 1 where E[ratio] <= 1 is not rejected (E log <= log E; on the log the seeds' spread is not
    proportional to the scale); 0 for a non-finite ratio, inf where every ratio is zero (constant scores: uniform
    weights). Zero ratios among others are dropped (the smallest: dropping them only raises the bound); with fewer
    than two left, why there is no bound."""
    if not np.isfinite(ratios).all():
        return 0.0
    if not ratios.any():
        return math.inf
    logs = np.log(ratios[ratios > 0])
    if len(logs) < 2:
        return f"{len(ratios) - len(logs)} of {len(ratios)} seeds have constant scores: too few others to bound"
    k = t_ppf(1 - level, len(logs) - 1)
    return math.exp(-(logs.mean() - k * logs.std(ddof=1) / math.sqrt(len(logs))) / 2)



def _unit_axes(op, grad: torch.Tensor) -> tuple[int, tuple[int, ...]] | str:
    """(the example axis of ``op``'s output as executed, the axes its units index: its positions and broadcast copies,
    each output dim its parameter does not carry), from its layout (`lipschitz.layout_of`; None: the executor's
    default, examples first and its dims trailing), or why they are not located."""
    layout = layout_of(op.output)
    if layout is None:
        layout = ("batch", *(None,) * (grad.dim() - len(op.output.dims) - 1), *op.output.dims)
    if len(layout) != grad.dim() or layout.count("batch") != 1 or any(dim not in layout for dim in op.output.dims):
        return f"{op.output.name}: its layout {layout} places no single example axis and its dims"
    return layout.index("batch"), tuple(i for i, axis in enumerate(layout) if axis != "batch" and (
        axis not in op.output.dims or axis not in op.param.shape))


def _unit_cotangents(grad: torch.Tensor, axes: tuple[int, tuple[int, ...]], example: int):
    """Lazily, one cotangent per unit of example ``example``: ``grad`` masked to one entry of each unit axis
    (``axes``: `_unit_axes`); the units of every example partition it."""
    at_example, units = axes
    for at in itertools.product(*(range(grad.shape[a]) for a in units)):
        index = [slice(None)] * grad.dim()
        index[at_example] = example
        for a, i in zip(units, at):
            index[a] = i
        cotangent = torch.zeros_like(grad)
        cotangent[tuple(index)] = grad[tuple(index)]
        yield cotangent


def _use_grams(found: GradientPass, name: str, ops) -> list[np.ndarray] | str:
    """Per example, the Gram matrix of parameter ``name``'s gradient contributions (`GradientPass.contribution`) from
    the units of its uses by ``ops`` carrying a nonzero one: one pool of its positions, broadcast copies and ops
    (`_unit_cotangents`); or why none is read."""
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
    grams = []
    for b in range(examples.pop()):
        units = [g for use, axes in reads for cotangent in _unit_cotangents(use.grad, axes, b)
                 if (g := torch.cat([c.flatten() for c in found.contribution(name, use, cotangent)]).double()).any()]
        if units:
            grams.append(((v := torch.stack(units)) @ v.T).cpu().numpy())
    return grams or "its gradient is zero at every unit read"


def coherence_p_value(grams: Sequence, draws: int = NULL_DRAWS) -> float:
    """The one-sided p-value of the pooled coherence sum_b 1' G_b 1 / sum_b tr G_b of per-example Gram matrices
    ``grams`` (positively aligned units raise it) under independent sign flips of every unit, the randomisation null
    of independent sign-symmetric contributions (the trace is invariant; `_p_value`)."""
    grams = [np.asarray(g, dtype=np.float64) for g in grams]

    def draw(rng, n):
        return sum(((signs := rng.choice((-1.0, 1.0), (n, len(g)))) @ g * signs).sum(-1) for g in grams)
    return _p_value(sum(g.sum() for g in grams), draw, sum(len(g) for g in grams), draws)


@checks(USE_SUM_NONCANCELLATION.check)
def use_sum_noncancellation(model: ShippedModel | UserModule, *, seeds: int = 3,
                            first_seed: int = 0) -> CheckReading:
    """`assumptions.USE_SUM_NONCANCELLATION` checked at init: per parameter stating it, its gradient split per example
    into its units' contributions (`_use_grams`), pooled over the examples of the seeds whose data differ, against
    independent sign-symmetric units (`coherence_p_value`); margin level / p, `ERROR_RATE` split over the parameters
    read. Where that null is not rejected the alignment is not shown at these seeds (partial), not refuted: a
    coherent part below the test's power reads the same. The contributions' law is the data's and the loss's (random
    targets cancel): read only where inputs and targets are declared data and the loss is the user's
    (`model.surrogate`). A parameter with one unit per example sums nothing at the base build: unmeasured."""
    if seeds < 1:
        raise ValueError(f"use_sum_noncancellation reads the gradients of at least 1 seed, not {seeds}")
    d = model.derivation
    stating = _params_stating(d, USE_SUM_NONCANCELLATION)
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = {} if why is None else {name: why for name in stating}
    params = [name for name in stating if name not in unmeasured]
    ops = {name: param_uses(d.graph, name) for name in params}
    grams: dict[str, list[np.ndarray]] = {name: [] for name in params}
    pooled: list[tuple] = []        # each pooled seed's data
    for seed in range(first_seed, first_seed + seeds) if params else ():
        found = model.gradients([op for found in ops.values() for op in found], params, seed)
        if _repeats(found.data, pooled):
            continue                # its examples are a pooled seed's again: not independent of them
        pooled.append(found.data)
        for name in params:
            if name in unmeasured:
                continue
            reading = _use_grams(found, name, ops[name])
            if isinstance(reading, str):
                unmeasured[name] = reading
            else:
                grams[name] += reading
    for name in params:
        if name not in unmeasured and all(len(g) == 1 for g in grams[name]):
            unmeasured[name] = "one use per example: the base build sums none"
    read = [name for name in params if name not in unmeasured]
    level = ERROR_RATE / max(len(read), 1)
    draws = max(NULL_DRAWS, math.ceil(20 / level))      # its smallest p well below the level
    margins, partial = {}, {}
    for name in read:
        p = coherence_p_value(grams[name], draws)
        margins[name] = (max(level / p, 1.0),)
        if p > level:
            partial[name] = (f"alignment not shown on {len(grams[name])} examples of {len(pooled)} seeds with "
                             f"distinct data: p = {p:.3g} above the level {level:.3g}")
    return CheckReading(margins, unmeasured, partial)



def _sign_flip_margins(tests: Mapping, sides: int) -> tuple[dict, dict]:
    """(per key of ``tests`` (key -> (its p-value at a number of Monte-Carlo draws, its sign degrees of freedom)),
    its margin p / level, `ERROR_RATE` split over the tests; where even the most extreme sample (p at least ``sides``
    / 2^dof) cannot reach the level, why not)."""
    level = ERROR_RATE / max(len(tests), 1)
    draws = max(NULL_DRAWS, math.ceil(20 / level))     # its smallest p well below the level
    margins, unreachable = {}, {}
    for key, (p_value, dof) in tests.items():
        if (least := sides * 2.0 ** -dof) >= level:
            unreachable[key] = (f"the sample cannot reject: {dof} sign flips give p at least {least:.3g}, not below "
                                f"the level {level:.3g}")
        else:
            margins[key] = p_value(draws) / level
    return margins, unreachable


def _coordinate_correlations(x: torch.Tensor, t, axis: int) -> np.ndarray:
    """Per entry of executed ``t``'s other feature axes, the correlation matrix over the sampled rows of its
    coordinates along its ``axis``, its diagonal zeroed (an all-zero coordinate correlates with nothing)."""
    axes = [x.dim() + a for a in feature_axes(t)]
    others = [a for a in axes if a != axes[axis]]
    rows = [a for a in range(x.dim()) if a not in axes]
    return _correlations(x.double().permute(*others, *rows, axes[axis]).reshape(
        math.prod(x.shape[a] for a in others), -1, x.shape[axes[axis]]))


def _correlations(x: torch.Tensor) -> np.ndarray:
    """Per block of ``x`` (blocks, rows, K), the correlation matrix over its rows of its K coordinates, its diagonal
    zeroed (an all-zero coordinate correlates with nothing)."""
    gram = x.transpose(1, 2) @ x
    scale = gram.diagonal(dim1=1, dim2=2).sqrt()
    outer = scale[:, :, None] * scale[:, None, :]
    found = torch.where(outer > 0, gram / outer.clamp(min=torch.finfo(gram.dtype).tiny), 0.0)
    found.diagonal(dim1=1, dim2=2).zero_()
    return found.cpu().numpy()


def coordinate_p_value(correlations, draws: int = NULL_DRAWS) -> float:
    """The one-sided p-value of sum_b ||sum_s C_sb||_F^2 over off-diagonal correlation matrices C_sb (seed s, block
    b: an execution's entry of the other feature axes) under independent sign flips of each seed's coordinates in each
    block, the randomisation null of independent sign-symmetric coordinates (`_p_value`). Its cross-seed products
    have mean ||E C_b||_F^2: a correlation of either sign raises it, so one side tests both."""
    c = np.asarray(correlations, dtype=np.float64)

    def draw(rng, n):
        signs = rng.choice((-1.0, 1.0), (n, *c.shape[:-1]))
        return (np.einsum("nsbi,nsbj,sbij->nbij", signs, signs, c) ** 2).sum((1, 2, 3))
    return _p_value((c.sum(0) ** 2).sum(), draw, c.size, draws)


@checks(UNCORRELATED_COORDINATES.check)
def uncorrelated_coordinates(model: ShippedModel | UserModule, *, seeds: int = 3,
                             first_seed: int = 0) -> CheckReading:
    """`provenance.UNCORRELATED_COORDINATES` checked at init: per op stating it, per operand it reads so
    (`provenance.rotated_reads`), its coordinates' correlation matrices along the read axis over the sampled rows, per
    seed and per execution and entry of its other feature axes (`_coordinate_correlations`), against independent
    sign-symmetric coordinates (`coordinate_p_value`; a copy correlates two coordinates fully in every seed); margin
    p / level, `ERROR_RATE` split over the operands read, an op's the least of its operands'. Seeds are the
    independent draws: within one, rows share the init, so its correlations are compared only across seeds. Read
    where the inputs are evidence about the user's data (`model.undeclared`)."""
    if seeds < 2:
        raise ValueError(f"uncorrelated_coordinates compares correlations across seeds: at least 2, not {seeds}")
    d, graph = model.derivation, model.derivation.graph
    with scoped(zero_set(d)):
        reads = provenance.rotated_reads(graph, zero_set(d))
    ops = {r.op: graph.tensors[r.op].producer for r in reads}
    unmeasured = {name: why for name, op in ops.items() if (why := model.undeclared(op)) is not None}
    reads = [r for r in reads if r.op not in unmeasured]
    blocks: dict = {(r.op, r.operand): [] for r in reads}
    for seed in range(first_seed, first_seed + seeds) if reads else ():
        executed = _executions(model, [ops[r.op] for r in reads], seed)
        for r in reads:
            runs, t = executed[ops[r.op]], ops[r.op].inputs[r.operand]
            if isinstance(runs, str) or not runs:
                unmeasured.setdefault(r.op, runs or "not executed")
            else:
                blocks[r.op, r.operand].append(np.concatenate([_coordinate_correlations(xs[r.operand], t, r.axis)
                                                               for xs, _, _ in runs]))
    tests = {}
    for (name, i), found in blocks.items():
        if name in unmeasured:
            continue
        if len({c.shape for c in found}) > 1:
            unmeasured[name] = f"its seeds execute different shapes {sorted({c.shape for c in found})}"
            continue
        c = np.stack(found)
        tests[name, i] = (partial(coordinate_p_value, c), c.shape[0] * c.shape[1] * (c.shape[-1] - 1))
    margins, unreachable = _sign_flip_margins(tests, 1)
    unmeasured |= {name: why for (name, _), why in unreachable.items()}
    return CheckReading({name: (min(m for (n, _), m in margins.items() if n == name),)
                         for name in dict.fromkeys(n for n, _ in margins) if name not in unmeasured}, unmeasured)



def sign_flip_p_value(values, draws: int = NULL_DRAWS) -> float:
    """The two-sided p-value of |sum values| under independent sign flips of each value (`_p_value`)."""
    v = np.asarray(values, dtype=np.float64)
    return _p_value(abs(v.sum()), lambda rng, n: np.abs(rng.choice((-1.0, 1.0), (n, v.size)) @ v), v.size, draws)


def _write_cosines(op, executions) -> list[float]:
    """Per execution of the normalised residual ``op``, the mean over its sampled rows with a nonzero write and stream
    of the cosine of its write (input 1) with its stream (input 0)."""
    out = []
    for xs, _, _ in executions:
        x, b = (features_last(v.double(), t).flatten(v.dim() - len(t.dims)) for v, t in zip(xs, op.inputs))
        norms = x.norm(dim=-1) * b.norm(dim=-1)
        if (read := norms > 0).any():
            out.append(((x * b).sum(-1)[read] / norms[read]).mean().item())
    return out


def _sums_stating(d: Derivation, assumption: Stated) -> list:
    """The ops one of whose declared sums (`Primitive.accumulations`) rests on ``assumption``; an op whose sums are
    not declared at this derivation states none."""
    found = []
    for op in d.graph.ops:
        try:
            if of(op).sums is Sums.DECLARED and any(assumption in s.assumes for s in of(op).accumulations(op, d)):
                found.append(op)
        except UndeclaredSums:
            continue
    return found


@checks(UNCORRELATED_WRITES.check)
def uncorrelated_writes(model: ShippedModel | UserModule, *, seeds: int = 5, first_seed: int = 0) -> CheckReading:
    """`residual.UNCORRELATED_WRITES` checked at init: per op whose sums state it, each seed's and execution's mean
    cosine of its write with its stream over the sampled rows (`_write_cosines`), against independent sign-symmetric
    means (`sign_flip_p_value`, two-sided: a write aligned or anti-aligned with the stream refutes); margin p / level,
    `ERROR_RATE` split over the ops read. Within one execution rows share the init, so the units are executions.
    Read where the inputs are evidence about the user's data (`model.undeclared`)."""
    if seeds < 1:
        raise ValueError(f"uncorrelated_writes reads the writes of at least 1 seed, not {seeds}")
    ops = _sums_stating(model.derivation, UNCORRELATED_WRITES)
    unmeasured = {op.output.name: why for op in ops if (why := model.undeclared(op)) is not None}
    ops = [op for op in ops if op.output.name not in unmeasured]
    cosines: dict[str, list[float]] = {op.output.name: [] for op in ops}
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        executed = _executions(model, ops, seed)
        for op in ops:
            runs = executed[op]
            if isinstance(runs, str) or not runs:
                unmeasured.setdefault(op.output.name, runs or "not executed")
            else:
                cosines[op.output.name] += _write_cosines(op, runs)
    tests = {name: (partial(sign_flip_p_value, found), len(found)) for name, found in cosines.items()
             if name not in unmeasured}
    margins, unreachable = _sign_flip_margins(tests, 2)
    return CheckReading({name: (m,) for name, m in margins.items()}, unmeasured | unreachable)



def copy_p_value(grams: Sequence, draws: int = NULL_DRAWS) -> float:
    """The two-sided p-value of sum_b (1' G_b 1 / tr G_b - 1), the copies' excess ||sum_k g_k||^2 / sum_k ||g_k||^2
    - 1 summed over per-execution Gram matrices ``grams`` of their gradients, under independent sign flips of every
    copy, the randomisation null of independent sign-symmetric copies' gradients (`_p_value`)."""
    grams = [np.asarray(g, dtype=np.float64) / np.trace(g) for g in grams]

    def draw(rng, n):
        return np.abs(sum(((signs := rng.choice((-1.0, 1.0), (n, len(g)))) @ g * signs).sum(-1) - 1 for g in grams))
    return _p_value(abs(sum(g.sum() - 1 for g in grams)), draw, sum(map(len, grams)), draws)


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
    grams = []
    for use in (use for use in uses if use.grad is not None):
        at = [use.grad.dim() + feature_axes(op.output)[k] for k in axes]
        units = []
        for index in itertools.product(*(range(use.grad.shape[a]) for a in at)):
            entry = [slice(None)] * use.grad.dim()
            for a, i in zip(at, index):
                entry[a] = i
            cotangent = torch.zeros_like(use.grad)
            cotangent[tuple(entry)] = use.grad[tuple(entry)]
            if (g := _summed_contribution(found, op, use, cotangent)).any():
                units.append(g)
        if units:
            grams.append(((v := torch.stack(units)) @ v.T).cpu().numpy())
    return grams or "its copies' gradients are zero at every execution read"


def _copy_sites(d: Derivation) -> dict:
    """Per sum over copies read as a CLT sum at init (`provenance.copy_sums`: neither identical nor a bound, over a
    growing count, not read coherent at the training scale) that a parameter stating `UNCORRELATED_COPY_GRADIENTS`
    reads (`provenance.copy_sum_readers`), its summing op -> the sum's output axes."""
    stating = set(_params_stating(d, UNCORRELATED_COPY_GRADIENTS))
    training = d.assumptions.gradient_scale == GradientScale.TRAINING
    with scoped(zero_set(d)):
        sums = provenance.copy_sums(d.graph)
    return {d.graph.tensors[c.site].producer: c.axes for c in sums
            if not c.identical and c.bound is None and c.count.powers and not (training and c.common)
            and provenance.copy_sum_readers(d.graph, c.site) & stating}


@checks(UNCORRELATED_COPY_GRADIENTS.check)
def uncorrelated_copy_gradients(model: ShippedModel | UserModule, *, seeds: int = 5,
                                first_seed: int = 0) -> CheckReading:
    """`assumptions.UNCORRELATED_COPY_GRADIENTS` checked at init: per sum over copies its stating parameters read
    (`_copy_sites`), each seed's and execution's Gram matrix of the copies' contributions to the summed gradient
    (`_copy_grams`), against independent sign-symmetric copies (`copy_p_value`, two-sided: a common part raises
    ||sum_k g_k||^2 / sum_k ||g_k||^2 above 1, opposed copies lower it); margin p / level, `ERROR_RATE` split over the
    sums read. The copies' law is the data's and the loss's: read only where inputs and targets are declared data and
    the loss is the user's (`model.surrogate`)."""
    if seeds < 1:
        raise ValueError(f"uncorrelated_copy_gradients reads the gradients of at least 1 seed, not {seeds}")
    sites = _copy_sites(model.derivation)
    why = "inputs and targets are not declared data" if not model.inputs_are_data else model.surrogate()
    unmeasured = {} if why is None else {op.output.name: why for op in sites}
    ops = [op for op in sites if op.output.name not in unmeasured]
    grams: dict[str, list[np.ndarray]] = {op.output.name: [] for op in ops}
    params = sorted({op.param.name for op in ops if op.param is not None})
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        found = model.gradients(ops, params, seed)
        for op in ops:
            if op.output.name in unmeasured:
                continue
            reading = _copy_grams(found, op, sites[op])
            if isinstance(reading, str):
                unmeasured[op.output.name] = reading
            else:
                grams[op.output.name] += reading
    tests = {name: (partial(copy_p_value, found), sum(len(g) - 1 for g in found)) for name, found in grams.items()
             if name not in unmeasured}
    margins, unreachable = _sign_flip_margins(tests, 2)
    return CheckReading({name: (m,) for name, m in margins.items()}, unmeasured | unreachable)



def term_p_value(correlations, draws: int = NULL_DRAWS) -> float:
    """The one-sided p-value of sum_b ||sum_s C_sb||_F^2 over off-diagonal correlation matrices C_sb of K terms (seed
    s, block b) under independent sign flips of each seed's terms, one per term over all its blocks (a term's sign is
    its own random source's, shared by its coordinates), the randomisation null of independent sign-symmetric terms
    (`_p_value`). A correlation of either sign raises it."""
    c = np.asarray(correlations, dtype=np.float64)
    cross = np.einsum("sbij,rbij->srij", c, c)

    def draw(rng, n):
        signs = rng.choice((-1.0, 1.0), (n, c.shape[0], c.shape[-1]))
        flips = signs[:, :, :, None] * signs[:, :, None, :]
        return np.einsum("nsij,nrij,srij->n", flips, flips, cross)
    return _p_value(cross.sum(), draw, c.shape[0] * c.shape[-1] ** 2, draws)


def _term_sites(d: Derivation) -> list:
    """The ops whose rules, or one of whose declared sums (`Primitive.accumulations`), state one of
    `uncorrelated_terms`' assumptions."""
    def states(op) -> bool:
        if any(s.check == UNCORRELATED_TERMS for s in of(op).stated(op, d.assumptions)):
            return True
        try:
            return of(op).sums is Sums.DECLARED and any(s.check == UNCORRELATED_TERMS
                                                        for found in of(op).accumulations(op, d) for s in found.assumes)
        except UndeclaredSums:
            return False
    return [op for op in d.graph.ops if states(op)]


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


def _term_correlations(terms: torch.Tensor, t) -> np.ndarray:
    """Per entry of executed ``t``'s features, the correlation matrix of ``terms`` ((K, *t's executed shape)) over the
    sampled rows (`_correlations`)."""
    axes = [terms.dim() + a for a in feature_axes(t)]
    rows = [a for a in range(1, terms.dim()) if a not in axes]
    return _correlations(terms.double().permute(*axes, *rows, 0).reshape(
        math.prod(terms.shape[a] for a in axes), -1, terms.shape[0]))


@checks(UNCORRELATED_TERMS)
def uncorrelated_terms(model: ShippedModel | UserModule, *, seeds: int = 8, first_seed: int = 0) -> CheckReading:
    """The init orthogonality of a sum's terms checked at init (`_term_sites`): per op stating it, the terms its
    primitive locates (`Primitive.summed_terms`) executed through the shipped op (`_executed_terms`), their correlation
    matrices over the sampled rows per seed, execution and output entry (`_term_correlations`), against independent
    sign-symmetric terms across the seeds (`term_p_value`; within one seed rows share the init); margin p / level,
    `ERROR_RATE` split over the sums read, an op's the least of its sums' (one per term count). Exact where each
    term's sign is its own random source's (a member's or a tap's weight, an odd entry of sign-symmetric data); an
    approximation where later terms read earlier ones (a depth stack's entries). An op read coherent at init along
    every summed dim (`rules.coherent_dims`) takes nothing orthogonal and is not read; along some, its orthogonal
    part is not separated: unmeasured. Read where the inputs are evidence about the user's data (`model.undeclared`)."""
    if seeds < 2:
        raise ValueError(f"uncorrelated_terms compares correlations across seeds: at least 2, not {seeds}")
    d = model.derivation
    sites, unmeasured = {}, {}
    for op in _term_sites(d):
        coherent = set(coherent_dims(op, d.assumptions)) - {AVERAGED}
        if coherent and coherent >= {dim.name for dim in summed_dims(op)}:
            continue
        located = of(op).summed_terms(op)
        if (why := model.undeclared(op)) is None and coherent:
            why = f"read coherent along {', '.join(sorted(coherent))}: its orthogonal part is not separated"
        if why is None and located is None:
            why = "its primitive locates no terms (`Primitive.summed_terms`)"
        if why is None and located[0] == PARAM and op.value_mapped:
            why = "its parameter is read through a value-changing map: the output is not linear in it"
        if why is None:
            sites[op] = located
        else:
            unmeasured[op.output.name] = why
    blocks: dict[tuple[str, int], list] = {}
    params = sorted({op.param.name for op, (slot, _) in sites.items() if slot == PARAM})
    for seed in range(first_seed, first_seed + seeds) if sites else ():
        found = model.gradients(list(sites), params, seed)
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
                drawn.setdefault((op.output.name, c.shape[-1]), []).append(c)
        for key, found_blocks in drawn.items():
            blocks.setdefault(key, []).append(np.concatenate(found_blocks))
    tests = {}
    for (name, k), found in blocks.items():
        if name in unmeasured:
            continue
        if len(found) != seeds or len({c.shape for c in found}) > 1:
            unmeasured[name] = f"its seeds execute different shapes {sorted({c.shape for c in found})}"
            continue
        tests[name, k] = (partial(term_p_value, np.stack(found)), (seeds - 1) * (k - 1))
    margins, unreachable = _sign_flip_margins(tests, 1)
    unmeasured |= {name: why for (name, _), why in unreachable.items()}
    return CheckReading({name: (min(m for (n, _), m in margins.items() if n == name),)
                         for name in dict.fromkeys(n for n, _ in margins) if name not in unmeasured}, unmeasured)



# exact reads of the base build at init: a site holds (margin inf) or not (0); no statistic, so no null

def _exact(held: bool) -> tuple[float, ...]:
    return (math.inf if held else 0.0,)


@checks(FIXED_NORM_GROUP_ENTRIES.check)
def fixed_norm_group_entries(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`assumptions.FIXED_NORM_GROUP_ENTRIES` read exactly: per op stating it (`Primitive.group_entries`), per
    execution, the entries one statistic sums over in its executed input over the fewest its backward reads as present
    (holds at 1). The group's extent is fixed, so the base build's count is every build's."""
    d = model.derivation
    groups = {op: found for op in d.graph.ops if (found := of(op).group_entries(op, d.graph)) is not None}
    executed = _executions(model, list(groups), seed) if groups else {}
    margins, unmeasured = {}, {}
    for op, (reduction, needed) in groups.items():
        if isinstance(runs := executed[op], str):
            unmeasured[op.output.name] = runs
        else:
            margins[op.output.name] = tuple(reduction.entries(tuple(xs[0].shape)) / needed for xs, _, _ in runs)
    return CheckReading(margins, unmeasured)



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
    updates = _buffered_updates(d.graph, d.assumptions) if any(s.check == BUFFERS_COINCIDE for s in d.stated) else []
    feeding = {u: [o for o in d.graph.ops if "buffer" in o.attrs
                   and any(roles.depends_on(w, o.output) for w in u.inputs[1:])] for u in updates}
    read = model.buffers(list(dict.fromkeys(o for ops in feeding.values() for o in ops)), seed) if updates else {}
    margins, unmeasured = {}, {}
    for update, ops in feeding.items():
        found = [read[o] if isinstance(read[o], str) else _coincidence(read[o]) for o in ops]
        if why := next((f for f in found if isinstance(f, str)), None):
            unmeasured[update.output.name] = why
        else:
            margins[update.output.name] = tuple(found)
    return CheckReading(margins, unmeasured)



@checks(UNREACHED_PARAMETER.check)
def unreached_parameter(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`assumptions.UNREACHED_PARAMETER` read exactly on the module as run (`model.run`): per unreached parameter,
    every returned tensor is bitwise unchanged when every entry of each of its module parameters is shifted by +1.0
    (one move: a read the shift happens to leave unchanged passes this half), and the gradient of the returned
    tensors' sum reaches none of them (None or zero). Moving it changing a returned tensor refutes; with no returned
    tensor or none of its parameters requiring grad the gradient half is vacuous, so a parameter the move leaves
    unchanged is unmeasured. The shipped model builds the graph without it: unmeasured."""
    names = sorted(n for n, stated in model.derivation.unstepped.items() if UNREACHED_PARAMETER in stated)
    base = model.run(seed) if names else None
    if isinstance(base, str):
        return CheckReading({}, dict.fromkeys(names, base))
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
    return CheckReading(margins, unmeasured, failures=failures)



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
    names = sorted(n for n, stated in d.unstepped.items() if LOSS_INVARIANT_PARAMETER in stated)
    own = (LOSS_INVARIANT_PARAMETER, LOSS_INVARIANT_PARAMETER.remainder)
    relied = {name: [s.name for s in d.unstepped[name] if s not in own] for name in names}
    why = model.surrogate()
    unmeasured = dict.fromkeys(names, why) if why is not None else {
        name: f"its invariance rests on {', '.join(found)}, whose residue its gradient carries"
        for name, found in relied.items() if found}
    ops = {name: param_uses(d.graph, name) for name in names if name not in unmeasured}
    margins: dict[str, list[float]] = {name: [] for name in ops}
    failures = {}
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        high, low = (model.gradients([op for found in ops.values() for op in found], list(ops), seed, dtype)
                     for dtype in (torch.float64, torch.float32))
        for name, uses in ops.items():
            grads = [_use_gradient(found, name, uses) for found in (high, low)]
            if unread := next((g for g in grads if isinstance(g, str)), None):
                unmeasured.setdefault(name, unread)
                continue
            seen = sum(int(((g32.to(g64.dtype) - g64).abs() < g64.abs()).sum()) for g64, g32 in zip(*grads))
            margins[name].append(_exact(not seen)[0])
            if seen:
                failures.setdefault(name, f"seed {seed}: {seen} entries of its loss gradient witnessed nonzero")
    return CheckReading({name: tuple(found) for name, found in margins.items() if name not in unmeasured},
                        unmeasured, failures=failures)



@checks(LOSS_INVARIANT_SLICE.check)
def loss_invariant_slice(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`parts.LOSS_INVARIANT_SLICE` checked at init: per parameter stating it, no entry of its loss gradient in the
    rows the derivation derives dead (`_dead_mask`) witnessed nonzero at any seed (`_support`'s witness); exact. An
    invariance resting on other premises (the cross-entropy's shift, a normaliser's eps dominance) is unmeasured, as
    in `loss_invariant_parameter`; one resting on none is the graph's own, so a module's surrogate loss reads it."""
    d = model.derivation
    names = _params_stating(d, LOSS_INVARIANT_SLICE)
    slices = slices_of(d.graph)
    relied = {slices.parts[part].param: found for part, found in gradient_free_parts(slices).items() if found}
    unmeasured = {name: f"its invariance rests on {', '.join(s.name for s in relied[name])}, whose residue its "
                        "gradient carries" for name in names if name in relied}
    unmeasured |= {name: "its dead rows are not located" for name in names
                   if name not in d.dead_rows and name not in unmeasured}
    params = [name for name in names if name not in unmeasured]
    margins: dict[str, list[float]] = {name: [] for name in params}
    failures = {}
    for seed in range(first_seed, first_seed + seeds) if params else ():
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
            seen = sum(int((support[label][0] & mask).sum()) for label, mask in dead.items())
            margins[name].append(_exact(not seen)[0])
            if seen:
                failures.setdefault(name, f"seed {seed}: {seen} entries of its dead rows' loss gradient witnessed "
                                          "nonzero")
    return CheckReading({name: tuple(found) for name, found in margins.items() if name not in unmeasured},
                        unmeasured, failures=failures)


def _regular(stored: torch.Tensor, factor: torch.Tensor, parameter_map) -> str | None:
    """Why one layer's value-mapped parameter breaks its premise at init (None: it holds): its entries one constant
    c, its executed multiplier ``factor`` one, f and f' finite and nonzero at c (`primitives.base.mapped_parameter`)."""
    from .primitives.base import mapped_parameter
    flat = stored.reshape(-1).double()
    if not flat.numel() or not torch.equal(flat, flat[:1].expand_as(flat)):
        return "its entries are not one constant"
    if not torch.equal(factor, torch.ones_like(factor)):
        return f"its executed multiplier is {float(factor.reshape(-1)[0]):g}, not one"
    value, derivative = mapped_parameter(parameter_map, float(flat[0]))
    if not (math.isfinite(value) and math.isfinite(derivative) and value and derivative):
        return f"f = {value:g}, f' = {derivative:g} at its constant {float(flat[0]):g}"
    return None


@checks(REGULAR_PARAMETER_MAP)
def regular_parameter_map(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`regular map of a constant parameter` read exactly at init on the base build: per op reading its parameter
    through a value-changing map (`Op.value_mapped`), every layer's stored copy holds one constant, its executed
    multiplier is one and the map's f and f' are finite and nonzero there (`_regular`). Steps: its remainder's."""
    d = model.derivation
    stated = any(s.check == REGULAR_PARAMETER_MAP for s in d.stated)
    ops = [op for op in d.graph.ops if op.value_mapped] if stated else []
    read = model.parameters(ops, seed) if ops else {}
    margins, unmeasured, failures = {}, {}, {}
    for op in ops:
        if isinstance(layers := read[op], str):
            unmeasured[op.output.name] = layers
            continue
        broken = [why for stored, factor in layers if (why := _regular(stored, factor, op.attrs["parameter_map"]))]
        margins[op.output.name] = _exact(not broken)
        if broken:
            failures[op.output.name] = broken[0]
    return CheckReading(margins, unmeasured, failures=failures)



@checks(LOSS_READS_ALL.check)
def loss_reads_all(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`liveness.LOSS_READS_ALL` checked at init: per loss input and returned tensor (by its producer), the finite
    entries of its returned instance (the producer's last execution) witnessed with a nonzero loss gradient at some
    seed: nonzero in float64 and within its own size of the float32 pass's (`_support`'s witness); margin the share
    witnessed. The loss is the declared one, so a gradient at its rounding is an entry it does not read; on a module's
    surrogate loss (`model.surrogate`) unmeasured."""
    graph = model.derivation.graph
    ops = list(dict.fromkeys(t.producer for t in (*graph.loss_inputs, *graph.return_inputs) if t.producer is not None))
    why = model.surrogate()
    unmeasured = {} if why is None else {op.output.name: why for op in ops}
    ops = [op for op in ops if op.output.name not in unmeasured]
    read: dict = {}         # op -> (its finite entries, those witnessed) at some seed
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        passes = [model.gradients(ops, (), seed, dtype) for dtype in (torch.float64, torch.float32)]
        for op in ops:
            name = op.output.name
            if name in unmeasured:
                continue
            if why := next((p.uses[op] or "it is not executed" for p in passes
                            if isinstance(p.uses[op], str) or not p.uses[op]), None):
                unmeasured[name] = why
                continue
            high, low = (p.uses[op][-1] for p in passes)
            if high.grad is None or low.grad is None:
                unmeasured[name] = "no loss gradient reaches its returned instance"
                continue
            with torch.no_grad():
                finite = torch.isfinite(high.run(list(high.inputs)))
            seen = finite & ((low.grad.to(high.grad.dtype) - high.grad).abs() < high.grad.abs())
            before = read.get(op, (torch.zeros_like(finite), torch.zeros_like(finite)))
            read[op] = (before[0] | finite, before[1] | seen)
    margins, failures = {}, {}
    for op, (finite, seen) in read.items():
        if op.output.name in unmeasured:
            continue
        total, missing = int(finite.sum()), int((finite & ~seen).sum())
        margins[op.output.name] = ((total - missing) / total,) if total else ()
        if missing:
            at = tuple((finite & ~seen).nonzero()[0].tolist())
            failures[op.output.name] = (f"{missing} of {total} finite entries carry no loss gradient above their "
                                        f"rounding at any seed (first: {at})")
    return CheckReading(margins, unmeasured, failures=failures)



def _lead_count(y: torch.Tensor, t) -> int:
    """Executed ``t``'s entries per example off its features (its batch the first axis)."""
    features = {y.dim() + a for a in feature_axes(t)}
    return math.prod(y.shape[a] for a in range(1, y.dim()) if a not in features)


@checks(USE_POSITIONS.check)
def use_positions(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`assumptions.USE_POSITIONS` read exactly at the base build: per parameter stating it, every execution of each
    of its uses sits at as many positions per example (its output's entries off its features, `_lead_count`) as the
    returned instance of each loss input it reaches averages over (`_loss_positions`); holds at 1. Other sizes are its
    remainder's. A mean loss the shipped executor refuses (loss inputs of different counts) is unmeasured."""
    d = model.derivation
    graph, stating = d.graph, _params_stating(d, USE_POSITIONS)
    if not stating:
        return CheckReading({}, {})
    uses = {name: param_uses(graph, name) for name in stating}
    # a loss input no op produces (a graph input) is reached by no use
    upstream = {t: {o.output for o in Graph.upstream_ops((t,))} for t in graph.loss_inputs if t.producer is not None}
    asked = list(dict.fromkeys([op for found in uses.values() for op in found] + [t.producer for t in upstream]))
    found = model.gradients(asked, [], seed)

    def counts(op, read) -> list[int] | str:
        runs = found.uses[op]
        if isinstance(runs, str) or not runs:
            return runs or "not executed"
        with torch.no_grad():
            return [read(use.run(list(use.inputs))) for use in runs]
    losses = {t: counts(t.producer, lambda y, t=t: _loss_positions(t, y, y.shape[0])) for t in upstream}
    margins, unmeasured, failures = {}, {}, {}
    for name, param_ops in uses.items():
        off, compared = [], False
        for op in param_ops:
            used = counts(op, lambda y, op=op: _lead_count(y, op.output))
            for t in (t for t in upstream if op.output in upstream[t]):
                if why := next((r for r in (used, losses[t]) if isinstance(r, str)), None):
                    unmeasured[name] = why
                    break
                compared = True
                off += [f"{op.output.name} sits at {n} positions per example, {t.name} averages over "
                        f"{losses[t][-1]}" for n in used if n != losses[t][-1]]
            if name in unmeasured:
                break
        if name not in unmeasured and not compared:
            unmeasured[name] = "none of its uses reaches a loss input: no positions compared"
        elif name not in unmeasured:
            margins[name] = _exact(not off)
            if off:
                failures[name] = off[0]
    return CheckReading(margins, unmeasured, failures=failures)



# ----- the gradient's rank and spectrum at init (`calculus.FULL_RANK_GRADIENT` and its kin) --------------------------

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


def _gradient_matrices(model, name: str, passes: Sequence[GradientPass]) -> list[tuple] | str:
    """Per stored copy of parameter ``name``: (its label, its gradient matrix (`_matrix`, float64) in each of
    ``passes``), or why none is read."""
    copies = [found.stored[name] for found in passes]
    if why := next((c for c in copies if isinstance(c, str)), None):
        return why
    if not all(copies):
        return NO_COPY
    out = []
    for found in zip(*copies):
        label = found[0][0]
        if any(leaf.grad is None for _, leaf in found):
            return f"no gradient reached {label}"
        matrices = [_matrix(model, name, label, leaf.grad.detach().double()) for _, leaf in found]
        if why := next((m for m in matrices if isinstance(m, str)), None):
            return why
        out.append((label, *matrices))
    return out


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
    stating = _params_stating(d, stated)
    unmeasured = _spectrum_unread(model, stating)
    params = [name for name in stating if name not in unmeasured]
    ops = {name: param_uses(d.graph, name) for name in params} if terms else {}
    margins: dict[str, list[float]] = {name: [] for name in params}
    failures = {}
    for seed in range(first_seed, first_seed + seeds) if params else ():
        passes = [model.gradients([op for found in ops.values() for op in found], params, seed, torch.float64),
                  model.gradients([], params, seed, torch.float32)]
        for name in params:
            if name in unmeasured:
                continue
            copies = _gradient_matrices(model, name, passes)
            if not isinstance(copies, str) and (zero := next((c[0] for c in copies if not c[1].any()), None)):
                copies = f"{zero}: its gradient is zero: no spectrum to read"
            counted = _distinct_terms(passes[0], name, ops[name]) if terms and not isinstance(copies, str) else None
            reading = next((r for r in (copies, counted) if isinstance(r, str)), None) or read(name, copies, counted)
            if isinstance(reading, str):
                unmeasured[name] = reading
                continue
            margin, why = reading
            margins[name].append(margin)
            if not margin >= 1:
                failures.setdefault(name, why)
    return CheckReading({name: tuple(found) for name, found in margins.items() if name not in unmeasured},
                        unmeasured, failures=failures)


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
    """`calculus.CAPPED_RANK_GRADIENT` checked at init (`_rank_reach`): a cap's base value is unspecified, so the
    reading is the largest counted rank the executed counts allow."""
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
        lo, hi = (bound * rows for bound in reader.attrs.get("select", {}).get(0, (0, 1)))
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



def _stepped_reading(model: ShippedModel | UserModule, sites, measure: Callable, *, seeds: int, first_seed: int,
                     dtype: torch.dtype | None = None) -> CheckReading:
    """Per site (a parameter), each seed's ``measure(site, copies)`` of its copies over one executed step
    (`ShippedModel.step`): a margin, or why none is read. The step is the loss's: on a module's surrogate loss
    (`model.surrogate`) unmeasured, as is a site with no stored copy."""
    if (why := model.surrogate()) is not None:
        return CheckReading({}, dict.fromkeys(sites, why))
    margins: dict[str, list[float]] = {name: [] for name in sites}
    unmeasured = {}
    for seed in range(first_seed, first_seed + seeds) if sites else ():
        for name, copies in model.step(sites, seed, dtype).items():
            reading = copies if isinstance(copies, str) else measure(name, copies) if copies else NO_COPY
            if isinstance(reading, str):
                unmeasured.setdefault(name, reading)
            else:
                margins[name].append(reading)
    return CheckReading({name: tuple(found) for name, found in margins.items() if found}, unmeasured)


def _eigenbasis_states(state: dict):
    """The rotated steps' states in a parameter's optimizer state (a wrapper's or a stacked member's nested in it)."""
    if "QL" in state:
        yield state
    for value in state.values():
        for inner in value if isinstance(value, list) else (value,):
            if isinstance(inner, dict):
                yield from _eigenbasis_states(inner)


def _roundoff_margin(copies: list[Stepped]) -> float | str:
    """The smallest eps over the largest off-diagonal rotated gradient entry, |Q_L^T G Q_R| = sqrt(v / (1 - beta2)) at
    the first step: what the step adds eps to. Its diagonal pairs L's and R's k-th largest eigenvectors, k <= the
    smaller fan (eigh's ascending columns); every other entry is roundoff, null spaces included. Assumes distinct
    singular values: a repeated one's eigenspace has no unique basis, so its block off the diagonal is not roundoff
    and refutes."""
    smallest = math.inf
    for copy in copies:
        states = list(_eigenbasis_states(copy.state))
        if not states or copy.group is None:
            return "its executed step keeps no eigenbasis"
        for state in states:
            off = (state["v"] / (1 - state["v_beta_product"])).sqrt()
            rows, cols = off.shape
            k = min(rows, cols)
            off[torch.arange(rows - k, rows), torch.arange(cols - k, cols)] = 0
            peak = off.max().item()
            smallest = min(smallest, math.inf if peak == 0 else copy.group["eps"] / peak)     # no roundoff: exact
    return smallest


@checks(DAMPING_ABOVE_ROUNDOFF.check)
def damping_above_roundoff(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0,
                           dtype: torch.dtype | None = None) -> CheckReading:
    """`DAMPING_ABOVE_ROUNDOFF` checked on one executed step from init (in ``dtype``, the eigenbasis's working dtype
    following it): per parameter stating it, each seed's `_roundoff_margin`. Exact: no statistic, the floor is the
    executed roundoff itself."""
    return _stepped_reading(model, _params_stating(model.derivation, DAMPING_ABOVE_ROUNDOFF),
                            lambda _, copies: _roundoff_margin(copies), seeds=seeds, first_seed=first_seed, dtype=dtype)



def _normal_margin(copies: list[Stepped], fmt) -> float | str:
    """The smallest of min nonzero |w + Δ| / min_normal and max / max |w + Δ| over the copies, or why none is read."""
    smallest = math.inf
    for copy in copies:
        x = copy.after.abs().double()
        if len(nonzero := x[x != 0]):
            smallest = min(smallest, nonzero.min().item() / float(fmt.min_normal),
                           float(fmt.max) / nonzero.max().item())
    return "every stepped value is zero" if smallest == math.inf else smallest


@checks(NORMAL_RANGE.check)
def normal_range(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`NORMAL_RANGE` checked on one executed step from init: per record `precision.rounding_noise` states it on in
    the model's storage format (`Stepping.storage`; None: no record), each seed's `_normal_margin` of its parameter's
    stepped values in that format. Exact. Which records state it does not depend on the training scale: the
    identity's is read."""
    d, fmt = model.derivation, model.stepping.storage
    if fmt is not None and model.optimizer is None:
        return CheckReading({}, {name: "no optimizer given: its rounding records are not derived"
                                 for name, r in d.params.items() if r.mu is not None})
    noise = {} if fmt is None else rounding_noise(d, model.optimizer, TrainingScale(), fmt)
    stating = {name: record.format for name, record in noise.items() if NORMAL_RANGE in record.assumes}
    return _stepped_reading(model, list(stating), lambda name, copies: _normal_margin(copies, stating[name]),
                            seeds=seeds, first_seed=first_seed)



def _free_rows_margin(copies: list[Stepped]) -> float | str:
    """Exact (`_exact`): every row (`EngineOptimizer.members`', a stacked member's each) the loss gradient leaves
    exactly zero, the gradient-free slice's among them, unchanged by the step."""
    free, moved = 0, False
    for copy in copies:
        members, rows = EngineOptimizer.members(copy.group, copy.before)
        grad = torch.zeros_like(copy.before) if copy.grad is None else copy.grad
        zero = grad.reshape(members * rows, -1).abs().amax(1) == 0
        moved |= bool((copy.after - copy.before).reshape(members * rows, -1)[zero].any())
        free += int(zero.sum())
    return _exact(not moved)[0] if free else "no row of it has an exactly zero loss gradient"


@checks(GRADIENT_FREE_SLICE.check)
def gradient_free_slice(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`GRADIENT_FREE_SLICE` checked on one executed step from init without weight decay (the decay rule's, which
    the statement sets aside): per parameter stating it, each seed's `_free_rows_margin`. Exact: a gradient-free row
    takes no update at all."""
    undecayed = replace(model, stepping=replace(model.stepping, base_weight_decay=None))
    return _stepped_reading(undecayed, _params_stating(model.derivation, GRADIENT_FREE_SLICE),
                            lambda _, copies: _free_rows_margin(copies), seeds=seeds, first_seed=first_seed)



def _zero_product_margin(copies: list[Stepped]) -> float | str:
    """Exact (`_exact`): every copy's loss gradient exactly zero and every stepped value finite; a copy no gradient
    reaches is not read."""
    if unread := next((c.label for c in copies if c.grad is None), None):
        return f"{unread}: no loss gradient reaches it"
    return _exact(all(not c.grad.any() and bool(torch.isfinite(c.after).all()) for c in copies))[0]


@checks(ZERO_PRODUCTS.check)
def exact_zero_products(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0,
                        dtype: torch.dtype | None = None) -> CheckReading:
    """`assumptions.ZERO_PRODUCTS` checked on one executed step from init (in ``dtype``; None: float64): per parameter
    stating it, each seed's `_zero_product_margin`. Exact: the saddle holds or the state is not finite."""
    return _stepped_reading(model, _params_stating(model.derivation, ZERO_PRODUCTS),
                            lambda _, copies: _zero_product_margin(copies), seeds=seeds, first_seed=first_seed,
                            dtype=dtype)
