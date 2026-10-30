"""`lint`'s precision checks: the four analyses' exponents against a run's number formats (`Precision`).

Findings are base-free: exponents and format constants only. A crossing size needs base values, which the analyses'
own calls take (named in each fix). Each check is per coordinate axis, not per ray: B^-1 D grows along tokens although
it is flat on the fixed-steps ray. A ValueError from an analysis (e.g. an inconsistent sum declaration) propagates: it
is an engine bug or an inconsistent graph declaration (e.g. declared uses fewer than a statistic's terms), not a
property of the model, so it never becomes an unchecked finding. An axis whose range bound is past 2^63 is left out of
the bound, and a finding with no reachable axis is dropped: no int64-indexed axis reaches it (`MAX_AXIS_BINADES`).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from ..claims import ROUND_NEAREST_STALL
from ..exponents import Mono, Scale
from ..findings import Finding, upstream_params
from ..formats import FP32, Format
from ..parameterize import Gauge, MultiplierFree
from ..primitives.base import UndeclaredSums
from ..sde import Undetermined
from .accumulation import Rounding, op_errors
from .quantity import Open
from .range import ZERO_INIT, Kind, Regime, at_regime, stored_tensors
from .rounding import rounding_noise
from .stagnation import DOMINANT_PART, STEP_SCALE, fixes, ratio

UNCHECKED = "precision unchecked"
WEIGHT_KINDS = (Kind.WEIGHT, Kind.EFFECTIVE_WEIGHT, Kind.UPDATE)     # an update is applied in the weights' format
MAX_AXIS_BINADES = 63  # log2 of the largest int64 index: no axis grows further


@dataclass(frozen=True)
class Precision:
    """The number formats a run uses, for `lint`'s precision checks (exponents only; crossing sizes need base values in
    the analyses' own calls)."""
    weights: Format                         # stored weights and their updates
    tensors: Format                         # stored activations, backward tensors, gradients
    accumulator: Format | None = None       # the sums', rounding to nearest; None: not checked (kernels: mostly fp32)
    rounding: Rounding = Rounding.NEAREST   # of the weight update
    gauge: Gauge = MultiplierFree()         # the multiplier placement the stored tensors follow
    moments: Format | None = None           # Adam's v; None: ``tensors``

    def __post_init__(self):
        object.__setattr__(self, "rounding", Rounding(self.rounding))
        for name in ("weights", "tensors", "accumulator", "moments"):
            value = getattr(self, name)
            if not isinstance(value, Format) and not (value is None and name in ("accumulator", "moments")):
                raise TypeError(f"{name}: {value!r} is not a `Format`; lint checks per-tensor formats (MX: "
                                "`precision.range.block_fractions`)")


def precision_findings(d, optimizer, training, precision: Precision) -> list[Finding]:
    """The precision findings of the derivation ``d`` under ``optimizer`` and ``training`` (None: no batch, tokens)."""
    upstream = cache(lambda tensor: upstream_params(d.graph, tensor))
    items = _range(d, optimizer, training, precision, upstream)
    stochastic = precision.rounding == Rounding.STOCHASTIC
    if not stochastic:
        items += _stagnation(d, optimizer, training, precision.weights)
    elif training is not None:
        items += _rounding(d, optimizer, training, precision.weights)
    if precision.accumulator is not None:
        items += _accumulation(d, precision.accumulator, upstream)
    if training is None:
        checked = "range" if stochastic else "stagnation, range"
        items.append((UNCHECKED, (), f"{checked}: no training scale, so batch and tokens are not checked"
                      + ("; rounding: weighed against the batch noise, so not checked at all" if stochastic else ""),
                      "not checked along batch or tokens", "pass training= (a `TrainingScale`)", ()))
    grouped: dict[tuple, set[str]] = {}
    for kind, params, *rest in items:
        grouped.setdefault((kind, *rest), set()).update(params)
    return [Finding(kind, tuple(sorted(params)), reason, scaling, fix, assumes)
            for (kind, reason, scaling, fix, assumes), params in grouped.items()]


def _along(exponent: Scale, sign: int) -> list[str]:
    return sorted(axis for axis in exponent.axes if exponent.get(axis) * sign > 0)


def _powers(scale: Scale) -> dict[str, Fraction]:
    """The power along each axis alone (a piecewise scale's: the one it approaches far along that axis)."""
    return {axis: scale.get(axis) for axis in sorted(scale.axes) if scale.get(axis)}


def _unchecked(analysis: str, params, why: Undetermined | Open) -> tuple:
    fix = "resolve the undetermined exponent the reason names"
    if isinstance(why, Open):       # an open schedule axis
        axes = ", ".join(sorted(why.axes))
        return UNCHECKED, params, f"{analysis}: {axes}: {why.why.reason}", f"not checked along {axes}", fix, ()
    return UNCHECKED, params, f"{analysis}: {why.reason}", "not checked", fix, ()


def _binades(fmt: Format) -> float:
    """W: the binades between the normal boundary and overflow."""
    return math.log2(fmt.overflow) - math.log2(fmt.normal)


def _stagnation(d, optimizer, training, fmt: Format) -> list[tuple]:
    stall = ROUND_NEAREST_STALL.value("stall")
    kept = [f.name for f in fixes(fmt) if f.bound is None or f.bound < stall * fmt.unit_roundoff]
    fix = "; ".join(kept) + "; sizes: `precision.stagnation.stagnation` with base RMS values"
    own = (DOMINANT_PART,) + ((STEP_SCALE,) if training is not None else ())
    items = []
    for name, (quantity, assumes) in ratio(d, optimizer, training).items():
        if isinstance(quantity, Undetermined):
            items.append(_unchecked("stagnation", (name,), quantity))
            continue
        if quantity.open:
            items.append(_unchecked("stagnation", (name,), quantity.open))
        shrinking = _along(quantity.exponent, -1)
        if shrinking:
            items.append(("stagnation", (name,), f"the stored step shrinks against the weight: in {fmt.name} "
                          f"(u = 2^-{fmt.significand_bits}) entries stall once |step| < {stall} u|w| (`ROUND_NEAREST_STALL`)",
                          f"step / weight RMS like {quantity.exponent}, shrinking along {', '.join(shrinking)}", fix,
                          own + assumes))
    return items


def _rounding(d, optimizer, training, fmt: Format) -> list[tuple]:
    fix = ("fp32 master weights or a format with more significand bits" if fmt.significand_bits <
           FP32.significand_bits else "a format with more significand bits (the bound scales with u)")
    items = []
    for name, record in rounding_noise(d, optimizer, training, fmt).items():
        exponents = record.exponents
        if isinstance(exponents, Undetermined):
            items.append(_unchecked("rounding", (name,), exponents))
            continue
        small, large, opens = exponents
        items += [_unchecked("rounding", (name,), opened) for opened in opens]
        growing = sorted(axis for axis in small.axes & large.axes - frozenset().union(*(o.axes for o in opens))
                         if min(small.get(axis), large.get(axis)) > 0)
        if growing:
            items.append(("rounding", (name,), f"stochastic rounding in {fmt.name} is growing against the batch "
                          "noise: its variance bound min(2u|W||step|, u^2 |W|^2) over the batch diffusion grows",
                          f"bound like min({small}, {large}), growing along {', '.join(growing)}",
                          f"{fix}; sizes: `RoundingNoise.crossings` with base values", record.assumes))
    return items


def _range(d, optimizer, training, precision: Precision, upstream) -> list[tuple]:
    tensors, _ = stored_tensors(d, optimizer, precision.gauge, training)
    stored = {t.key: t for t in tensors}
    items, rows, shapes = [], {}, {}
    for t in tensors:
        params = (t.param,) if t.param else upstream(t.name)
        what = f"range ({t.kind.value} entries, {t.regime.value})"
        if isinstance(t.rms, Undetermined):
            if t.rms != ZERO_INIT:     # exact zeros are in every format's range
                items.append(_unchecked(what, params, t.rms))
            continue
        if t.open:
            items.append(_unchecked(what, params, t.open))
        if t.kind is Kind.EFFECTIVE_WEIGHT and str(stored[Kind.WEIGHT, t.name, t.regime].rms) == str(t.rms):
            continue     # a unit multiplier: the stored weight itself
        entries = t.rms * t.power
        if not _powers(entries):
            continue
        if t.kind in WEIGHT_KINDS:
            fmt = precision.weights
        elif t.kind is Kind.SECOND_MOMENT:
            fmt = precision.moments or precision.tensors
        else:
            fmt = precision.tensors
        shapes[str(entries)] = entries     # an envelope compares by identity: key on its text
        rows.setdefault((t.kind, fmt, str(entries), t.assumes, t.name, t.param, params), set()).add(t.regime)
    groups = {}     # one finding per (kind, format, entries, assumes) and the regimes each tensor has them in
    for (kind, fmt, entries, assumes, name, param, params), regimes in rows.items():
        owners, unowned = groups.setdefault((kind, fmt, entries, assumes, frozenset(regimes)), (set(), set()))
        owners.update(params)
        if param is None:
            unowned.add(name)
    for (kind, fmt, text, assumes, regimes), (params, unowned) in groups.items():
        entries, width = shapes[text], _binades(fmt)
        reach = {axis: width / abs(p) for axis, p in _powers(entries).items() if width / abs(p) <= MAX_AXIS_BINADES}
        if not reach:
            continue
        toward = []
        for end, sign in (("overflow", 1), ("underflow", -1)):
            axes = [axis for axis in _along(entries, sign) if axis in reach]
            if axes:
                toward.append(f"toward {end} along {', '.join(axes)}")
        bound = ", ".join(f"2^{size:.1f} along {axis}" for axis, size in reach.items())
        if not isinstance(entries, Mono):     # the slope nears its far power only past the pieces' kink
            bound = f"{bound} once each axis's far power holds (piecewise)"
        when = ", ".join(r.value for r in Regime if r in regimes)
        items.append(("range", tuple(sorted(params)), f"stored {kind.value} entries ({when}) drift: a scale fixed at "
                      f"the base holds them in {fmt.name} over at most {width:.1f} binades (between the normal "
                      "boundary and overflow)"
                      + (f"; tensors of no parameter: {', '.join(sorted(unowned))}" if unowned else ""),
                      f"entries like {entries}: {'; '.join(toward)}; out of any fixed scale within a size ratio of "
                      f"{bound}",
                      "a per-tensor scale that follows the exponent (or a gauge that removes it), or a wider-range "
                      "format; sizes: `precision.range.crossings` with base RMS values", assumes))
    return items + _loss_scale(tensors, precision.tensors, upstream)


def _loss_scale(tensors, fmt: Format, upstream) -> list[tuple]:
    """One loss scale shared by every group: its window closes along an axis the loss-scaled tensors of one regime
    (`at_regime`) spread along."""
    width = _binades(fmt)
    items = []
    for regime in Regime:
        scaled = [t for t in at_regime(tensors, regime) if t.loss_scaled and not isinstance(t.rms, Undetermined)]
        if regime is Regime.TRAINED or any(t.regime is regime for t in scaled):     # else: the trained rows again
            items += _shared_scale(scaled, regime, fmt, width, upstream)
    return items


def _shared_scale(scaled, regime: Regime, fmt: Format, width: float, upstream) -> list[tuple]:
    items = []
    for axis in sorted(set().union(*(t.rms.axes for t in scaled))):
        members = [t for t in scaled if not (t.open and axis in t.open.axes)]     # open ones: unchecked in `_range`
        if not members:
            continue
        powers: dict[str | None, list[Fraction]] = {}
        for t in members:
            powers.setdefault(t.param, []).append(t.rms.get(axis))
        every = [p for group in powers.values() for p in group]
        spread = max(every) - min(every)
        if not spread or width / spread > MAX_AXIS_BINADES:
            continue
        # one vote per group holding a single power: the plurality power leaves zero spread once the fewest groups
        # are removed, so blame is minimal; a tie blames every group (conservative)
        votes = Counter(p[0] for p in powers.values() if max(p) == min(p)).most_common()
        common = votes[0][0] if votes and (len(votes) == 1 or votes[0][1] > votes[1][1]) else None
        off = [g for g, p in powers.items() if common is None or set(p) != {common}]
        params = {g for g in off if g is not None}
        if None in off:     # tensors of no parameter: the parameters upstream of them
            params.update(q for t in members if t.param is None for q in upstream(t.name))
        named = sorted(g for g in powers if g is not None)     # tensors of no parameter have no per-group scale
        flat = [g for g in named if max(powers[g]) == min(powers[g])]
        loose = [g for g in named if max(powers[g]) != min(powers[g])]
        if flat:
            fix = (f"per-group loss scales (`precision.range.loss_scale(group=...)`) keep {', '.join(flat)} open"
                   + (f", not {', '.join(loose)} (their own powers spread: per-tensor scales)" if loose else "")
                   + ("; the tensors of no parameter need per-tensor scales" if None in off else ""))
        else:
            fix = "no group's own window stays open: per-tensor scales or a wider-range format"
        unowned = sorted({t.name for t in members if t.param is None})
        assumes = tuple(dict.fromkeys(a for t in members for a in t.assumes))
        items.append(("range", tuple(sorted(params)), f"one loss scale shared by every group ({regime.value}): its "
                      f"window in {fmt.name} is at most {width:.1f} binades wide and closes as the loss-scaled "
                      "tensors spread apart"
                      + (f"; tensors of no parameter: {', '.join(unowned)}" if unowned else ""),
                      f"their powers along {axis} span {min(every)} to {max(every)}: closed within a size ratio of "
                      f"2^{width / spread:.1f}", fix, assumes))
    return items


def _accumulation(d, fmt: Format, upstream) -> list[tuple]:
    t = fmt.significand_bits
    fix = ("an fp32 accumulator" if t < FP32.significand_bits else
           "pairwise (tree) summation: a term meets about log2 K roundings, not up to K (`docs/papers/higham_mary.md`)")
    items, errors = [], []
    for op in d.graph.ops:
        try:
            errors += op_errors(d, op, fmt, Rounding.NEAREST)
        except UndeclaredSums as error:
            items.append((UNCHECKED, upstream(op.output.name), f"accumulation: {error}",
                          f"{op.output.name}'s sums not checked", "declare the primitive's sums "
                          "(`Primitive.accumulations`)", ()))
    for e in errors:
        if not _along(e.sum.length, 1):
            continue
        swamps = (f"round to nearest may swamp a typical term from K = 2^{Fraction(t) / e.rho}, surely from "
                  f"2^{Fraction(t + 1) / e.rho}" if e.rho is not None else f"swamping: {e.why}")
        items.append(("accumulation", upstream(e.op),
                      f"{e.sum.what} sums of K terms in a {fmt.name} accumulator (u = 2^-{t}): relative error "
                      f"u K^(1/2) rms, u K worst; {swamps}",
                      f"K like {e.sum.length}", f"{fix}; sizes: `AccumulationError.breaks` with base lengths",
                      e.stated))
    return items
