"""Range: where a stored tensor's entries leave a format's window (overflow, subnormal precision, flush to zero).

Entry-RMS exponents come from the derivation and the gauge: stored weight, gradient and update are the effective ones
divided by (gradient: times) the multiplier. The RMS-to-extreme relation is the stated entry law (`GAUSSIAN_ENTRIES`);
thresholds are the format's round-to-nearest-even boundaries (`formats`); tolerated event rates are the caller's.
Whole-tensor windows require a full-support entry law; a conditional law without an occupancy law is refused.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import reduce
from statistics import NormalDist

from scipy.integrate import quad

from ..assumptions import GAUSSIAN_ENTRIES, Stated
from ..calculus import MomentStatistic, Optimizer
from ..errors import DerivationError
from ..exponents import ONE, Mono, Scale, is_mono, mono_max, mono_min
from ..formats import BlockScaled, Format, floor_log2
from ..param_geometry import support_premises
from ..parameterization import Gauge, MultiplierFree
from ..sde import (B, TrainingScale, Undetermined, entrywise_batch_law, parameter_schedules,
                   row_premises, step_root_moment, sums_batch)
from ..onset import Orders, gradient_rests, orders
from ..solve import Derivation
from .quantity import Open, Quantity, monomial, scheduled, weight_scale

READOUT_ENTRIES = Stated(
    "readout entries", "The Gaussian entry law (overflow, subnormal and flush fractions are its tails) is also applied "
    "to the readout's tensors (the loss gradient, softmax minus one-hot, and what is affine in it), where it does not "
    "hold.")
INSTANTANEOUS_SQUARE = Stated(
    "instantaneous second moment", "A running second moment's scale exponent and support are read from one step's "
    "statistic of squared gradients (a fan's mean or sum). Temporal averaging can narrow its spread and widen its "
    "support. This exponent approximation supplies no entry law or numerical event rates: the temporal law and "
    "clock are not derived (`Stored.law`), even for one undamped square per spatial entry.")
MEAN_LOSS = Stated(
    "mean loss", "The loss is the mean over the step's B tokens: backward tensors carry 1/B on the derivation's "
    "per-token scale, and a parameter gradient's batch/token factor is the root second moment of its minibatch mean "
    "(`TrainingScale.moments`).")
EMPTY = "the format's window is empty at these rates: no scale keeps the tensor in range"
ZERO_INIT = Undetermined("zero init: the entries are exact zeros at init")
_LAW = NormalDist()


def _support_law(name: str) -> Undetermined:
    return Undetermined(f"sparse-support-range: {name}: the entry law is conditional on active support; its base "
                        "fraction and occupancy law are not derived, so whole-tensor event rates are undetermined")


def beyond(t: float) -> float:
    """Fraction of entries with |x| > t * rms."""
    return math.erfc(t / math.sqrt(2))


def within(t: float) -> float:
    """Fraction of entries with |x| < t * rms."""
    return math.erf(t / math.sqrt(2))


def beyond_quantile(rate: float) -> float:
    """The t with ``beyond(t) == rate``."""
    return -_LAW.inv_cdf(rate / 2)


def within_quantile(rate: float) -> float:
    """The t with ``within(t) == rate``."""
    return _LAW.inv_cdf((1 + rate) / 2)


class Kind(Enum):
    ACTIVATION = "activation"
    BACKWARD = "backward"                  # loss gradient of an activation
    WEIGHT = "weight"                      # stored weight
    EFFECTIVE_WEIGHT = "effective weight"  # multiplier * stored weight (materialised by `codegen`'s parametrisation)
    GRADIENT = "gradient"                  # gradient of the stored weight
    UPDATE = "update"                      # stored weight's change per step
    SECOND_MOMENT = "second moment"        # a stored statistic of g^2 of the stored gradient (`INSTANTANEOUS_SQUARE`)


class Regime(Enum):
    INIT = "init"
    TRAINED = "trained"     # the derivation's training scale (weights: init or accumulated updates, the larger)
    PEAK = "peak"           # a gradient's largest reading over its run (onset's recurrence, both brackets)
    LOW = "low"             # its smallest


@dataclass(frozen=True)
class Stored:
    """A stored tensor: its law variable's RMS exponent on active support; entries there are that variable to power."""
    name: str
    kind: Kind
    regime: Regime
    rms: Scale | Undetermined     # a piecewise scale stays an envelope; a crossing reads it as `Undetermined`
    param: str | None = None      # the parameter whose op reads or makes it
    power: int = 1
    open: Open | None = None      # axes its exponent is undetermined along (`Quantity.open`)
    assumes: tuple[Stated, ...] = ()    # what its exponent rests on (the entry laws apart)
    # exponent of the active share, not its base fraction; inactive entries read no square (zeros, or eps if damped)
    support: Mono | Undetermined = ONE
    law: Undetermined | None = None     # why its entries do not follow the stated law to ``power`` (no event rates)

    @property
    def range_law(self) -> Undetermined | None:
        """Why whole-tensor event rates cannot be read from the conditional entry law."""
        if self.law is not None:
            return self.law
        if isinstance(self.support, Undetermined):
            return self.support
        return _support_law(self.name) if self.support != ONE else None

    @property
    def key(self) -> tuple[Kind, str, Regime]:
        return self.kind, self.name, self.regime

    @property
    def loss_scaled(self) -> bool:
        """Linear in the loss gradient, so a loss scale multiplies it (v is built from unscaled gradients)."""
        return self.kind in (Kind.BACKWARD, Kind.GRADIENT)


Key = tuple[Kind, str, Regime]


def _times(*factors: Scale | Undetermined) -> Scale | Undetermined:
    """The product of scale exponents, or the first undetermined factor."""
    for factor in factors:
        if isinstance(factor, Undetermined):
            return factor
    return sum(factors, Mono())


def _stored(name: str, kind: Kind, regime: Regime, rms: Scale | Undetermined, factor: Mono | Undetermined,
            axes, assumes: tuple[Stated, ...], power: int = 1, label: str | None = None,
            support: Mono | Undetermined = ONE, law: Undetermined | None = None) -> Stored:
    """A parameter's stored tensor of exponent ``rms`` times a schedule ``factor`` along ``axes`` (`scheduled`);
    ``label``: which of its several tensors of a kind."""
    q = scheduled(rms, factor, axes)
    row = name if label is None else f"{name} {label}"
    return (Stored(row, kind, regime, q, name, power, assumes=assumes, support=support, law=law)
            if isinstance(q, Undetermined) else Stored(row, kind, regime, q.exponent, name, power, q.open, assumes,
                                                       support, law))


def _moment_law(name: str, s: MomentStatistic) -> Undetermined:
    """Why a running statistic has no calibrated entry law, even with one square per spatial entry."""
    if s.damped:
        return Undetermined(f"{name}: eps inside its {s.label} floors each entry (g^2 + eps), which the square of the "
                            "gradient law puts mass below; its event rates are not derived")
    if s.counts != (1, 1) or s.read != ONE or s.terms != ONE:
        return Undetermined(f"{name}: its {s.label} {'averages' if s.mean else 'sums'} {s.read} read squares of "
                            f"{s.terms} (base {s.counts}), a block law, not one square's; its event rates are not "
                            "derived")
    return Undetermined(f"temporal-second-moment-law: {name}: its running {s.label} averages squares across steps; "
                        "the temporal law and clock are not derived, so its event rates are undetermined")


def _moment(name: str, regime: Regime, s: MomentStatistic, gradient: Mono | Undetermined, batch: Mono | Undetermined,
            eps: Mono | Undetermined | None, axes, assumes: tuple[Stated, ...], label: str | None,
            input_law: Undetermined | None) -> Stored:
    """The row of statistic ``s`` of the stored ``gradient`` (times its schedule ``batch``), eps (in g^2's units, with
    its own schedule) inside it where it is damped there."""
    law = input_law or _moment_law(name, s)
    if not s.damped:
        v = gradient if isinstance(gradient, Undetermined) else s.scale(gradient, None)
        return _stored(name, Kind.SECOND_MOMENT, regime, v, batch, axes, assumes, 2, label, s.support, law)
    open_part = next((x for x in (gradient, batch, eps) if isinstance(x, Undetermined)), None)
    v = (Undetermined(f"{name}: eps sits inside its second moment beside g^2, whose leading term is open: "
                      f"{open_part.reason}") if open_part is not None else s.scale(gradient + batch, eps))
    return _stored(name, Kind.SECOND_MOMENT, regime, v, Mono(), axes, assumes, 2, label, s.support, law)


def stored_tensors(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                   training: TrainingScale | Mapping[str, TrainingScale] | None = None
                   ) -> tuple[tuple[Stored, ...], tuple[Stated, ...]]:
    """Every stored tensor of ``d`` under ``gauge`` and ``optimizer``, and the assumptions the exponents rest on.
    Without ``training`` no exponent carries batch or tokens.

    Activations: at init, plus a trained row where training changes the scale (`Derivation.trained`). Backward
    tensors: the derivation's (training) scale. Weights: at init (a zero init is an `Undetermined` row) and trained
    (`ParamScales.trained`). Gradients and v: trained, plus `_transient` rows (step 1, the run's largest and smallest
    readings). Updates: mu, with the schedule's step RMS (`ScheduleExponents.update`) along batch and tokens; an
    undetermined schedule leaves those axes open (`Stored.open`). Frozen parameters have no gradient, update or v. A
    parameter's rows rest on its premises (`Derivation.param_stated`); a trained gradient order resting on the
    training-built alignment (`onset.gradient_rests`) states it too."""
    stated = [GAUSSIAN_ENTRIES, READOUT_ENTRIES]
    per_token, loss = Mono(), ()
    if training is not None:
        if not sums_batch(d.graph):
            stated.append(MEAN_LOSS)
            per_token, loss = -B, (MEAN_LOSS,)
    producers = {op.output.name: op.param.name for op in d.graph.ops if op.param is not None}
    out = []
    for name, scale in d.forward.items():
        out.append(Stored(name, Kind.ACTIVATION, Regime.INIT, scale, producers.get(name)))
        trained = d.trained(name)
        if trained != scale:
            out.append(Stored(name, Kind.ACTIVATION, Regime.TRAINED, trained,
                              producers.get(name)))
    rests = gradient_rests(d, optimizer)
    for name, scale in d.forward.items():
        if d.grad.get(name) is not None and d.graph.tensors[name].producer is not None:
            aligned = (rests.stated,) if name in rests.tensors else ()
            out.append(Stored(name, Kind.BACKWARD, Regime.TRAINED, d.grad[name] + per_token, producers.get(name),
                              assumes=loss + aligned))
            stated += aligned
    schedules = {} if training is None else parameter_schedules(d, optimizer, training)
    try:
        run = orders(d, optimizer)
        cut = None if run.bracketed else "a bracket is refused or cut before its fixed point"
    except DerivationError as error:
        cut = error
    if cut is not None:
        run = Undetermined(f"the run's transient gradients are not derived: onset's recurrence ({cut})")
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        over_alpha = alpha if isinstance(alpha, Undetermined) else -alpha
        effective = {Regime.INIT: ZERO_INIT if r.sigma is None else r.sigma, Regime.TRAINED: weight_scale(d, name)}
        for regime, scale in effective.items():
            out.append(Stored(name, Kind.EFFECTIVE_WEIGHT, regime, scale, name))
            out.append(Stored(name, Kind.WEIGHT, regime, _times(scale, over_alpha), name))
        if r.mu is None:         # frozen or untrained: no step
            continue
        batch, step, axes, moments, schedule, rows = Mono(), Mono(), (), (), (), ()
        if name in schedules:
            s = schedules[name]
            group = training[name] if isinstance(training, Mapping) else training
            b, read, error = step_root_moment(d.graph, group, s)
            batch, rows = entrywise_batch_law(d, name, b, error)
            step, axes = s.update, s.axes
            moments, schedule = (*loss, *read), s.assumes
            stated += [*read, *rows, *s.assumes]
        memory = row_premises(d, name) if rows else ()      # statistics: admitted with the gradient, on memory
        dense = support_premises(r.geometry)       # what the rows reading full or column support rest on
        premises = d.param_stated.get(name, ())
        moments = (*moments, *dense, *premises)
        schedule = (*schedule, *rows, *premises)     # a step reads the per-step gradient (`SDE_STEP_RMS`)
        stated += [*dense, *premises]
        grads = {Regime.TRAINED: (r.grad, (rests.stated,) if name in rests.params else ())}
        grads |= {regime: (g, () if isinstance(run, Undetermined) or regime is Regime.INIT else run.stated)
                  for regime, g in _transient(name, r.grad, run).items()}
        stated += [s for _, extra in grads.values() for s in extra]
        statistics = optimizer.second_moment_statistics_for(r.param, r.geometry)
        eps = None
        if not isinstance(statistics, str) and any(s.damped for s in statistics):
            eps = alpha if isinstance(alpha, Undetermined) else optimizer.eps(r, alpha)
            eps = _times(eps, schedules[name].eps) if name in schedules else eps
        for regime, (grad, extra) in grads.items():
            stored_grad = _times(grad, alpha)
            assumes, averaged = (*moments, *rows, *extra), (*moments, *memory, *extra)
            # A constant support exponent does not establish dense support either (e.g. a fixed vocabulary).
            input_law = (_support_law(name) if r.geometry.lookup_only else
                         None if r.geometry.gradient_support == "full" else
                         Undetermined(f"{name}: no primitive-declared full gradient support; its "
                                      "whole-tensor entry law is not derived"))
            support = (input_law if r.geometry.gradient_support is None and not r.geometry.lookup_only else
                       r.geometry.read_fan_in - r.geometry.fan_in)
            out.append(_stored(name, Kind.GRADIENT, regime, stored_grad, batch, axes, assumes,
                               support=support, law=input_law))
            if isinstance(statistics, str):
                v = Undetermined(f"{name}: {statistics}; its scale and entry law are not derived")
                out.append(_stored(name, Kind.SECOND_MOMENT, regime, v, batch, axes, averaged, power=2,
                                   support=v, law=v))
                continue
            for s in statistics:
                label = s.label if len(statistics) > 1 else None
                out.append(_moment(name, regime, s, stored_grad, batch, eps, axes, averaged, label, input_law))
        if statistics and not isinstance(statistics, str):
            stated.append(INSTANTANEOUS_SQUARE)
        out.append(_stored(name, Kind.UPDATE, Regime.TRAINED, _times(r.mu, over_alpha), step, axes, schedule))
    return tuple(out), tuple(dict.fromkeys(stated))


def _transient(name: str, trained: Scale, run: Orders | Undetermined) -> dict[Regime, Scale | Undetermined]:
    """A parameter's gradient rows beside its trained one: at init (onset's step 1) where it differs, and the largest
    and smallest reading of every step of both brackets where neither of those two is it (the peak a gradient-linear
    lr is sized at, `ParamResult.grad_peak`, among them); all undetermined where the recurrence is."""
    if isinstance(run, Undetermined):
        return dict.fromkeys((Regime.INIT, Regime.PEAK, Regime.LOW), run)
    first = run.grad[0].get(name)
    known = [g for g in (trained, first) if g is not None]
    readings = known + [g for out in (run, run.lower) for step in out.grad if (g := step.get(name)) is not None]
    if first is None:       # no order at step 1: an exact zero (upstream of a zero-init layer), or a name not run
        rows = {Regime.INIT: ZERO_INIT if name in run.grad[0] else Undetermined(f"{name}: no init gradient order")}
    else:
        rows = {} if first == trained else {Regime.INIT: first}
    for regime, extreme in ((Regime.PEAK, lambda a, b: a.max(b)), (Regime.LOW, lambda a, b: a.min(b))):
        if (value := reduce(extreme, readings)) not in known:
            rows[regime] = value
    return rows


def at_regime(tensors, regime: Regime) -> tuple[Stored, ...]:
    """The rows that coexist in ``regime``: each tensor's row of that regime, else the one equal to it there
    (`stored_tensors` gives a row per regime only where they differ; a gradient's extreme is then its init or trained
    row). A backward tensor is read at the training scale only, so it has none outside TRAINED (`unread`)."""
    groups: dict[tuple[Kind, str], dict[Regime, Stored]] = {}
    for t in tensors:
        groups.setdefault((t.kind, t.name), {})[t.regime] = t
    chosen = set()
    for (kind, _), rows in groups.items():
        if regime in rows:
            row = rows[regime]
        elif kind is Kind.BACKWARD:
            continue
        else:
            row = rows.get(Regime.TRAINED, rows.get(Regime.INIT))
            if regime in (Regime.PEAK, Regime.LOW) and Regime.INIT in rows and Regime.TRAINED in rows:
                first, trained = rows[Regime.INIT].rms, row.rms
                if not isinstance(first, Undetermined) and not isinstance(trained, Undetermined):
                    if (mono_max if regime is Regime.PEAK else mono_min)([first, trained]) == first:
                        row = rows[Regime.INIT]
        if row is not None:
            chosen.add(row.key)
    return tuple(t for t in tensors if t.key in chosen)


def unread(tensors, regime: Regime) -> tuple[Stored, ...]:
    """The loss-scaled rows with no reading in ``regime``."""
    read = {(t.kind, t.name) for t in at_regime(tensors, regime)}
    return tuple(t for t in tensors if t.loss_scaled and (t.kind, t.name) not in read)


def no_reading(regime: Regime) -> str:
    return (f"backward tensors have no {regime.value} reading (their derived scale is the training one), so a shared "
            f"{regime.value} window is not decided")


# ----- windows ---------------------------------------------------------------------------------

class Threshold(Enum):
    OVERFLOW = "overflow"
    SUBNORMAL = "subnormal"     # below the smallest normal: rounds to a subnormal or zero (precision loss)
    FLUSH = "flush"             # rounds to zero


@dataclass(frozen=True)
class Window:
    """Law-variable RMS bounds: above ``overflow`` more than the overflow rate of entries overflow; below the others
    more than the underflow rate are subnormal / flushed."""
    overflow: float
    subnormal: float
    flush: float

    def bound(self, threshold: Threshold) -> float:
        return {Threshold.OVERFLOW: self.overflow, Threshold.SUBNORMAL: self.subnormal,
                Threshold.FLUSH: self.flush}[threshold]

    @property
    def empty(self) -> bool:
        """No RMS (so no scale) keeps both rates: the format's range is narrower than the law's spread."""
        return self.overflow < self.subnormal


def window(fmt: Format, power: int, overflow_rate: float, underflow_rate: float) -> Window:
    """Bounds for the entry law alone; a Stored row also needs its whole-tensor support law."""
    tail, inner = beyond_quantile(overflow_rate), within_quantile(underflow_rate)
    root = 1 / power
    return Window(float(fmt.overflow) ** root / tail, float(fmt.normal) ** root / inner,
                  float(fmt.flush) ** root / inner)


@dataclass(frozen=True)
class Fractions:
    """Fractions of entries the law predicts beyond each threshold."""
    overflow: float
    subnormal: float     # below the smallest normal (subnormal or zero)
    flush: float


def fractions(fmt: Format, rms: float, power: int = 1) -> Fractions:
    """Event fractions within the entry law of RMS ``rms``; excludes any inactive-support mixture."""
    root = 1 / power
    return Fractions(beyond(float(fmt.overflow) ** root / rms), within(float(fmt.normal) ** root / rms),
                     within(float(fmt.flush) ** root / rms))


# ----- crossings -------------------------------------------------------------------------------

@dataclass(frozen=True)
class RangeCrossing:
    """The size along ``axis`` (other axes at their base) where ``tensor`` meets ``threshold`` of ``format``; None
    with ``why`` when it cannot be evaluated. A size below the base means the tensor is past the bound at the base."""
    tensor: Stored
    format: str
    axis: str
    threshold: Threshold
    size: float | None
    why: str | None = None


def crossings(tensors, fmt: Format, base: Mapping[Key, float], base_sizes: Mapping[str, float],
              overflow_rate: float, underflow_rate: float) -> tuple[RangeCrossing, ...]:
    """Per tensor and axis it moves along: the overflow crossing if it grows, the subnormal and flush crossings if it
    shrinks. ``base``: law-variable RMS at the base sizes, by `Stored.key` (missing: size None)."""
    out = []
    for t in tensors:
        rms = monomial(t.rms, f"{t.name}: {t.kind.value} RMS")
        if isinstance(rms, Undetermined):
            out.extend(RangeCrossing(t, fmt.name, axis, threshold, None, rms.reason)
                       for axis in base_sizes for threshold in Threshold)
            continue
        law = t.range_law
        if law is not None:
            out.extend(RangeCrossing(t, fmt.name, axis, threshold, None, law.reason)
                       for axis in base_sizes for threshold in Threshold)
            continue
        bounds = window(fmt, t.power, overflow_rate, underflow_rate)
        if bounds.empty:
            out.extend(RangeCrossing(t, fmt.name, axis, threshold, None, EMPTY)
                       for axis in base_sizes for threshold in Threshold)
            continue
        quantity = Quantity(rms, base.get(t.key), t.open)
        opened = t.open.axes if t.open else frozenset()
        for axis in sorted((rms.axes | opened) & base_sizes.keys()):
            if axis in opened:
                out.extend(RangeCrossing(t, fmt.name, axis, threshold, None, t.open.why.reason)
                           for threshold in Threshold)
                continue
            toward = (Threshold.OVERFLOW,) if rms.get(axis) > 0 else (Threshold.SUBNORMAL, Threshold.FLUSH)
            for threshold in toward:
                size = quantity.crossing(bounds.bound(threshold), axis, base_sizes[axis])
                why = ("no base RMS supplied" if size is None else
                       "past the bound at the base already" if size < base_sizes[axis] else None)
                out.append(RangeCrossing(t, fmt.name, axis, threshold, size, why))
    return tuple(out)


def fixed_scale(tensors, fmt: Format, placement: float, overflow_rate: float,
                underflow_rate: float) -> dict[Key, float]:
    """Each tensor's RMS after a per-tensor scale fixed at the base point puts it at log-position ``placement`` of its
    window (0: the subnormal bound, 1: the overflow bound): `crossings` of these bases are its drift out of ``fmt``.
    Needs no base value, as the scale absorbs it. A tensor whose window is empty or whose entry law is not derived
    (`Stored.range_law`, including unknown support mixtures) gets none (`crossings` reports it)."""
    out = {}
    for t in tensors:
        if t.range_law is not None:
            continue
        bounds = window(fmt, t.power, overflow_rate, underflow_rate)
        if not bounds.empty:
            out[t.key] = bounds.subnormal * (bounds.overflow / bounds.subnormal) ** placement
    return out


# ----- loss scaling ----------------------------------------------------------------------------

@dataclass(frozen=True)
class LossScale:
    """Loss scales keeping a group's loss-scaled tensors in [subnormal bound, overflow bound] at ``ratios``: the
    window [low, high] (empty if low > high; None: undetermined), and per axis the size where low meets high
    as it grows (None: never along it, or undetermined). ``why`` names an unproved whole-tensor entry law."""
    group: str | None              # a parameter, or None for one scale shared by every group
    low: float | None
    high: float | None
    closes: tuple[tuple[str, float | None], ...]
    why: str | None = None


def loss_scale(tensors, fmt: Format, base: Mapping[Key, float], ratios: Mapping[str, float],
               base_sizes: Mapping[str, float], overflow_rate: float, underflow_rate: float, regime: Regime,
               group: str | None = None) -> LossScale:
    """The AMP loss scale S multiplies the loss gradient and so every backward tensor and stored gradient (until
    unscaled before the optimizer step); weights, updates and v (accumulated from unscaled gradients) are untouched.
    Only the rows of one ``regime`` coexist (`at_regime`): init and trained gradients are never in one step. A member
    with no reading in it (`unread`) refuses the window.
    Loss-scaled tensors are linear in the loss gradient (power 1), so S multiplies their law RMS. A member open along
    an axis (`Stored.open`) leaves the window None where ``ratios`` move that axis, and no closing size along it.
    An unproved entry law or support mixture refuses the entire group's window with ``why``."""
    members = [t for t in at_regime(tensors, regime) if t.loss_scaled and (group is None or t.param == group)]
    empty = not members
    members = [t for t in members if t.rms != ZERO_INIT]       # exact zeros are in every window
    missing = [t for t in unread(tensors, regime) if group is None or t.param == group]
    if empty and not missing:
        raise ValueError(f"no loss-scaled tensor in group {group}")
    if any(t.power != 1 for t in members):
        raise ValueError("a loss-scaled tensor is linear in the loss gradient: power 1")
    laws = tuple(dict.fromkeys(t.range_law.reason for t in members if t.range_law is not None))
    if laws or missing:
        why = (*laws, *((no_reading(regime),) if missing else ()))
        return LossScale(group, None, None, tuple((axis, None) for axis in base_sizes), "; ".join(why))
    if any(not is_mono(t.rms) or t.key not in base for t in members):              # no single power law
        return LossScale(group, None, None, tuple((axis, None) for axis in base_sizes))
    opened = frozenset().union(*(t.open.axes for t in members if t.open))
    bounds = {t.key: window(fmt, 1, overflow_rate, underflow_rate) for t in members}
    quantity = {t.key: Quantity(t.rms, base[t.key]) for t in members}
    low = high = None
    if all(ratios.get(axis, 1) == 1 for axis in opened):
        low = max((bounds[t.key].subnormal / quantity[t.key].at(ratios) for t in members), default=0.0)
        high = min((bounds[t.key].overflow / quantity[t.key].at(ratios) for t in members), default=math.inf)
    closes = []
    for axis in base_sizes:
        if axis in opened:
            closes.append((axis, None))
            continue
        sizes = []
        for small in members:
            for large in members:
                # S >= sub_small / rms_small and S <= over_large / rms_large meet where rms_large / rms_small reaches
                # over_large / sub_small
                ratio = Quantity(large.rms - small.rms, base[large.key] / base[small.key])
                if ratio.exponent.get(axis) > 0:
                    sizes.append(ratio.crossing(bounds[large.key].overflow / bounds[small.key].subnormal, axis,
                                                base_sizes[axis]))
        closes.append((axis, min(sizes, default=None)))
    return LossScale(group, low, high, tuple(closes))


# ----- block scaling (MX) ----------------------------------------------------------------------

def block_fractions(fmt: BlockScaled, rms: float) -> Fractions:
    """Predicted fractions of a block-scaled tensor's entries that clamp at the element max (overflow), become
    subnormal or flush, by quadrature over the block amax under the entry law, for the conversion recipe of
    `BlockScaled` (round-to-nearest-even, clamping). Refuses an RMS whose bulk needs a shared exponent outside E8M0's
    range, where that recipe is not specified (`docs/papers/mx.md`)."""
    k, e = fmt.block, fmt.element
    lo, hi = floor_log2(Fraction(rms / 64)), floor_log2(Fraction(rms * 16)) + 1
    if lo - e.emax < fmt.scale_min_exponent or hi - e.emax > fmt.scale_max_exponent:
        raise DerivationError(f"rms {rms:g}: the block amax needs shared exponents outside "
                              f"[{fmt.scale_min_exponent}, {fmt.scale_max_exponent}]")

    def cdf(t: float) -> float:
        return within(t / rms)

    def density(m: float) -> float:
        return math.sqrt(2 / math.pi) / rms * math.exp(-0.5 * (m / rms) ** 2)

    def scale(m: float) -> float:
        return 2.0 ** (floor_log2(Fraction(m)) - e.emax)

    def integrate(f) -> float:
        # over the amax bulk [rms / 64, 16 rms] (outside: probability below 1e-50), split at the powers of two
        edges = [0.0] + [2.0 ** j for j in range(lo, hi + 1)]
        return sum(quad(f, a, b, limit=200)[0] for a, b in zip(edges, edges[1:]))

    # the amax m has density k F(m)^(k-1) f(m); given it, the other k-1 entries are i.i.d. with cdf F / F(m) on [0, m],
    # so a fraction (k-1)/k of entries is non-maximal and lands in (a, b) with probability (F(b) - F(a)) / F(m)
    def others(band):
        return (k - 1) * integrate(lambda m: cdf(m) ** (k - 2) * density(m) * band(m))

    def clamps(m):
        return m >= scale(m) * float(e.overflow)

    maximal = integrate(lambda m: cdf(m) ** (k - 1) * density(m) * clamps(m))
    overflow = maximal + others(lambda m: max(cdf(m) - cdf(scale(m) * float(e.overflow)), 0.0))
    subnormal = others(lambda m: cdf(min(scale(m) * float(e.normal), m)))
    flush = others(lambda m: cdf(min(scale(m) * float(e.flush), m)))
    return Fractions(overflow, subnormal, flush)
