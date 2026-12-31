"""`lint`'s precision checks: the four analyses' exponents against a run's number formats (`Precision`).

Findings are base-free: exponents and format constants only. A crossing size needs base values, which the analyses'
own calls take (named in each fix; a piecewise scale has none). Each check is per coordinate axis, not per ray: B^-1 D
grows along tokens although it is flat on the fixed-steps ray. A piecewise scale is also read on each set of its axes
growing together whose power is no sum of its parts' (`_rays`). A ValueError from an analysis (e.g. an inconsistent
sum declaration) propagates: it is an engine bug or an inconsistent graph declaration (e.g. declared uses fewer than a
statistic's terms), not a property of the model, so it never becomes an unchecked finding. An axis whose range bound is
past 2^63 is left out of the bound, and a finding with no reachable axis is dropped: no int64-indexed axis reaches it
(`MAX_AXIS_BINADES`).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations

from ..assumptions import Stated
from ..claims import ROUND_NEAREST_STALL, STOCHASTIC_ROUNDING_VARIANCE
from ..compounding import vanishes
from ..exponents import Scale, is_mono
from ..findings import Finding, nearest_params
from ..formats import FP32, FP64, Format
from ..grades import Formed
from ..parameterization import Gauge, MultiplierFree, parameterize
from ..primitives import of
from ..primitives.base import UndeclaredSums
from ..sde import Undetermined
from .accumulation import Rounding, op_errors
from .quantity import Open
from .range import ZERO_INIT, Kind, Regime, at_regime, no_reading, stored_tensors, unread
from .rounding import rounding_noise
from .stagnation import DOMINANT_PART, STEP_SCALE, fixes, ratio

UNCHECKED = "precision unchecked"
WEIGHT_KINDS = (Kind.WEIGHT, Kind.EFFECTIVE_WEIGHT, Kind.UPDATE)     # an update is applied in the weights' format
MAX_AXIS_BINADES = 63  # log2 of the largest int64 index: no axis grows further
PIECEWISE = "no sizes: a crossing size needs one power law, and the scale is piecewise"
AUTOCAST_CAST = Stated(
    "autocast casts contraction weights", "A matrix product or convolution reads its weight, and the bias fused into "
    "its kernel (`nn.Linear`), cast to the tensors' format (torch autocast); an index, elementwise or norm read keeps "
    "the stored format.")


@dataclass(frozen=True)
class Precision:
    """The number formats a run uses, for `lint`'s precision checks (exponents only; crossing sizes need base values in
    the analyses' own calls)."""
    weights: Format                         # stored weights and their updates
    tensors: Format                         # activations, backward tensors, gradients and contractions' weight reads
    accumulator: Format | None = None       # the sums', rounding to nearest; None: not checked (kernels: mostly fp32)
    rounding: Rounding = Rounding.NEAREST   # of the weight update
    gauge: Gauge = MultiplierFree()         # the multiplier placement the stored tensors follow
    state: Format | None = None             # optimizer state, where eps is added; None: ``weights`` (torch's)
    eps: float | None = None                # the optimizer's eps at the base sizes; None: not checked

    def __post_init__(self):
        object.__setattr__(self, "rounding", Rounding(self.rounding))
        if self.eps is not None and not 0 <= self.eps < math.inf:
            raise ValueError(f"eps {self.eps} is not finite and >= 0")
        for name in ("weights", "tensors", "accumulator", "state"):
            value = getattr(self, name)
            if not isinstance(value, Format) and not (value is None and name in ("accumulator", "state")):
                raise TypeError(f"{name}: {value!r} is not a `Format`; lint checks per-tensor formats (MX: "
                                "`precision.range.block_fractions`)")


def precision_findings(d, optimizer, training, precision: Precision) -> list[Finding]:
    """The precision findings of the derivation ``d`` under ``optimizer`` and ``training`` (None: no batch, tokens)."""
    upstream = cache(lambda tensor: nearest_params(d.graph, tensor))
    items = _range(d, optimizer, training, precision, upstream)
    items += _eps(d, optimizer, training, precision)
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


Ray = tuple[str, ...]     # axes growing together at one rate


def _rays(scale: Scale) -> dict[Ray, Fraction]:
    """The power along each axis alone (`Envelope.get`) and, for a piecewise scale, along each set of axes growing
    together whose power is no sum of two parts' (max(L1^-1, L2^-1): 0 along either depth alone, -1 along both)."""
    if is_mono(scale):
        return {(axis,): power for axis, power in scale.powers}
    axes = sorted(scale.axes)
    power = cache(lambda ray: scale.at(dict.fromkeys(ray, Fraction(1))))
    rays = {(axis,): power((axis,)) for axis in axes}
    for size in range(2, len(axes) + 1):
        for ray in combinations(axes, size):
            splits = (part for k in range(1, size) for part in combinations(ray, k))
            if all(power(part) + power(tuple(a for a in ray if a not in part)) != power(ray) for part in splits):
                rays[ray] = power(ray)
    return rays


def _label(ray: Ray) -> str:
    return ray[0] if len(ray) == 1 else f"{', '.join(ray[:-1])} and {ray[-1]} together"


def _along(exponent: Scale, sign: int, keep=lambda ray: True) -> str:
    """Where ``exponent`` moves with ``sign`` (axes alone, then joint rays with their power; empty: nowhere)."""
    rays = {ray: p for ray, p in _rays(exponent).items() if p * sign > 0 and keep(ray)}
    alone = [ray[0] for ray in rays if len(ray) == 1]
    parts = [f"along {', '.join(sorted(alone))}"] if alone else []
    return "; ".join(parts + [f"along {_label(ray)} (power {p})" for ray, p in rays.items() if len(ray) > 1])


def _sizes(pointer: str, *scales: Scale) -> str:
    """The fix's pointer to the call that sizes a crossing, which needs one power law."""
    return f"sizes: {pointer}" if all(is_mono(s) for s in scales) else PIECEWISE


def _unchecked(analysis: str, params, why: Undetermined | Open,
               fix: str = "resolve the undetermined exponent the reason names") -> tuple:
    if isinstance(why, Open):       # an open schedule axis
        axes = ", ".join(sorted(why.axes))
        return UNCHECKED, params, f"{analysis}: {axes}: {why.why.reason}", f"not checked along {axes}", fix, ()
    return UNCHECKED, params, f"{analysis}: {why.reason}", "not checked", fix, ()


def _binades(fmt: Format) -> float:
    """W: the binades between the normal boundary and overflow."""
    return math.log2(fmt.overflow) - math.log2(fmt.normal)


def _stagnation(d, optimizer, training, fmt: Format) -> list[tuple]:
    stall = ROUND_NEAREST_STALL.value("stall")
    kept = "; ".join(f.name for f in fixes(fmt) if f.bound is None or f.bound < stall * fmt.unit_roundoff)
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
            sizes = _sizes("`precision.stagnation.stagnation` with base RMS values", quantity.exponent)
            items.append(("stagnation", (name,), f"the stored step shrinks against the weight: in {fmt.name} "
                          f"(u = 2^-{fmt.significand_bits}) entries stall once |step| < {stall} u|w| "
                          "(`ROUND_NEAREST_STALL`)",
                          f"step / weight RMS like {quantity.exponent}, shrinking {shrinking}", f"{kept}; {sizes}",
                          own + assumes))
    return items


def _rounding(d, optimizer, training, fmt: Format) -> list[tuple]:
    fix = ("fp32 master weights or a format with more significand bits" if fmt.significand_bits <
           FP32.significand_bits else "a format with more significand bits (the bound scales with u)")
    linear, square = (STOCHASTIC_ROUNDING_VARIANCE.value(c) for c in ("linear", "square"))
    bound = f"min({linear}u|W||step|, {'' if square == 1 else square}u^2 |W|^2)"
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
            sizes = _sizes("`RoundingNoise.crossings` with base values", small, large)
            items.append(("rounding", (name,), f"stochastic rounding in {fmt.name} is growing against the batch "
                          f"noise: its variance bound {bound} over the batch diffusion grows",
                          f"bound like min({small}, {large}), growing along {', '.join(growing)}",
                          f"{fix}; {sizes}", record.assumes))
    return items


def _range(d, optimizer, training, precision: Precision, upstream) -> list[tuple]:
    tensors, _ = stored_tensors(d, optimizer, precision.gauge, training)
    stored = {t.key: t for t in tensors}
    cast = cache(lambda: {op.param.name for op in d.graph.ops if op.param is not None
                          and (op.param.kernel_bias or of(op).casts_param(op))})
    items, rows = [], {}
    for t in tensors:
        params = (t.param,) if t.param else upstream(t.name)
        what = f"range ({t.kind.value} entries, {t.regime.value})"
        if isinstance(t.rms, Undetermined):
            if t.rms != ZERO_INIT:     # exact zeros are in every format's range
                items.append(_unchecked(what, params, t.rms))
            continue
        if t.open:
            items.append(_unchecked(what, params, t.open))
        if t.range_law is not None:
            items.append(_unchecked(what, params, t.range_law,
                                    "derive the whole-tensor entry and support law before choosing scales"))
            continue
        entries = t.rms * t.power
        if not any(_rays(entries).values()):
            continue
        label = f"stored {t.kind.value}"
        reads = [(label, precision.weights if t.kind in WEIGHT_KINDS else precision.tensors, t.assumes)]
        if t.kind is Kind.EFFECTIVE_WEIGHT:     # what the forward reads
            if stored[Kind.WEIGHT, t.name, t.regime].rms == t.rms:
                reads = []      # a unit multiplier: the stored weight itself
            if precision.weights not in (precision.tensors, FP64) and t.param in cast():     # fp64 is never cast
                reads.append(("autocast weight copy", precision.tensors, (*t.assumes, AUTOCAST_CAST)))
        for label, fmt, assumes in reads:
            rows.setdefault((label, fmt, entries, assumes, t.name, t.param, params), set()).add(t.regime)
    groups = {}     # one finding per (kind, format, entries) and the regimes each tensor has them in
    for (label, fmt, entries, assumes, name, param, params), regimes in rows.items():
        owners, unowned, read = groups.setdefault((label, fmt, entries, frozenset(regimes)), (set(), set(), {}))
        owners.update(params)
        read.update(dict.fromkeys(assumes))     # the members' premises, each once: a finding rests on all of them
        if param is None:
            unowned.add(name)
    for (label, fmt, entries, regimes), (params, unowned, read) in groups.items():
        assumes = tuple(read)
        width = _binades(fmt)
        reach = {ray: width / abs(p) for ray, p in _rays(entries).items()
                 if p and width / abs(p) <= MAX_AXIS_BINADES}
        if not reach:
            continue
        toward = []
        for end, sign in (("overflow", 1), ("underflow", -1)):
            where = _along(entries, sign, lambda ray: ray in reach)
            if where:
                toward.append(f"toward {end} {where}")
        bound = ", ".join(f"2^{size:.1f} along {_label(ray)}" for ray, size in reach.items())
        if not is_mono(entries):              # unit piece constants: along a ray the slope is its power from the base
            bound += " (piecewise: with unequal piece constants these powers hold only past the kink)"
        when = ", ".join(r.value for r in Regime if r in regimes)
        sizes = _sizes("`precision.range.crossings` with base RMS values", entries)
        items.append(("range", tuple(sorted(params)), f"{label} entries ({when}) drift: a scale fixed at "
                      f"the base holds them in {fmt.name} over at most {width:.1f} binades (between the normal "
                      "boundary and overflow)"
                      + (f"; tensors of no parameter: {', '.join(sorted(unowned))}" if unowned else ""),
                      f"entries like {entries}: {'; '.join(toward)}; out of any fixed scale within a size ratio of "
                      f"{bound}",
                      "a per-tensor scale that follows the exponent (or a gauge that removes it), or a wider-range "
                      f"format; {sizes}", assumes))
    return items + _loss_scale(tensors, precision.tensors, upstream)


def _eps(d, optimizer, training, precision: Precision) -> list[tuple]:
    """eps against the format its sum is formed in (`compounding.vanishes`): a zero denominator plus an eps of at most
    half the smallest subnormal is zero."""
    state = precision.state or precision.weights
    damped = {}
    for name, r in d.params.items():
        if r.mu is not None:
            quantities = optimizer.transform_for(r.param, r.geometry).damped_quantities
            if quantities:     # each at least fp32 where declared so (`grades.Formed`)
                damped[name] = [FP32 if formed is Formed.FLOAT32 and state.significand_bits < FP32.significand_bits
                                else state for _, formed in quantities]
    if not damped:
        return []
    if precision.eps is None:
        narrow = tuple(sorted(n for n, fmts in damped.items() if any(f.min_normal > FP32.min_normal
                                                                    for f in fmts)))
        return [(UNCHECKED, narrow, f"eps: no base eps given, so its sum in the {state.name} state is not checked",
                 "not checked", "pass `Precision(eps=...)`, the optimizer's eps at the base sizes", ())] if narrow else []
    rules = parameterize(d, optimizer, precision.gauge, training)
    items = []
    for name, fmts in damped.items():
        rule = rules.get(name)
        if rule is None:
            continue
        for fmt in dict.fromkeys(fmts):
            tiny = fmt.min_subnormal
            floor = f"half the smallest subnormal of {fmt.name} (2^{math.log2(tiny) - 1:.0f})"
            if vanishes(precision.eps, tiny):
                items.append(("range", (name,), f"eps = {precision.eps:g} at the base is at most {floor}: a zero "
                              "denominator stays zero (0 / 0)", "already at the base sizes",
                              "a wider optimizer state format or a larger eps", ()))
                continue
            if rule.refused:
                items.append(_unchecked("eps", (name,), Undetermined(rule.refused[0])))
                continue
            if rule.eps is None:
                continue
            if isinstance(rule.eps, Undetermined):
                items.append(_unchecked("eps", (name,), rule.eps))
                continue
            margin = math.log2(precision.eps) - math.log2(tiny) + 1
            reach = {ray: margin / -p for ray, p in _rays(rule.eps).items()
                     if p < 0 and margin / -p <= MAX_AXIS_BINADES}
            if reach:
                if not is_mono(rule.eps):
                    bound_note = " (piecewise: past the kink)"
                else:
                    bound_note = ""
                bound = ", ".join(f"2^{size:.1f} along {_label(ray)}" for ray, size in reach.items())
                items.append(("range", (name,), f"eps = {precision.eps:g} shrinks to {floor}, where a zero "
                              "denominator stays zero (0 / 0)", f"eps like {rule.eps}: vanishes within a size ratio of "
                              f"{bound}{bound_note}", "a wider optimizer state format or a larger eps", tuple(rule.assumes)))
    return items


def _loss_scale(tensors, fmt: Format, upstream) -> list[tuple]:
    """One loss scale shared by every group: its window closes along an axis the loss-scaled tensors of one regime
    (`at_regime`) spread along."""
    width = _binades(fmt)
    items = []
    for regime in Regime:
        rows = [t for t in at_regime(tensors, regime) if t.loss_scaled and t.rms != ZERO_INIT]
        refused = {t.param for t in rows if t.range_law is not None or isinstance(t.rms, Undetermined)}
        scaled = [t for t in rows if t.param not in refused]
        # else the trained rows again
        if regime is Regime.TRAINED or any(t.regime is regime and t.loss_scaled for t in tensors):
            missing = unread(tensors, regime)
            items += _shared_scale(scaled, regime, fmt, width, upstream, refused, missing)
            if missing:
                params = sorted(set().union(*({t.param} if t.param else set(upstream(t.name)) for t in missing)))
                items.append((UNCHECKED, tuple(params), f"loss scale ({regime.value}): {no_reading(regime)}",
                              "not checked", "read the window at the training scale", ()))
    return items


def _shared_scale(scaled, regime: Regime, fmt: Format, width: float, upstream, refused=(), missing=()
                  ) -> list[tuple]:
    items = []
    alone = sorted(set().union(*(t.rms.axes for t in scaled)))
    joint = sorted({ray for t in scaled for ray in _rays(t.rms) if len(ray) > 1}, key=lambda ray: (len(ray), ray))
    for ray in [(axis,) for axis in alone] + joint:
        members = [t for t in scaled if not (t.open and t.open.axes & set(ray))]     # open ones: unchecked in `_range`
        if not members:
            continue
        powers: dict[str | None, list[Fraction]] = {}
        for t in members:
            powers.setdefault(t.param, []).append(t.rms.at(dict.fromkeys(ray, Fraction(1))))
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
        # tensors of no parameter have no per-group scale; a group with a row open along the ray has no checked one
        partial = sorted({t.param for t in scaled if t.param is not None and t.open and t.open.axes & set(ray)})
        named = sorted(g for g in powers if g is not None and g not in partial)
        flat = [g for g in named if max(powers[g]) == min(powers[g])]
        loose = [g for g in named if max(powers[g]) != min(powers[g])]
        if flat:
            piecewise = not all(is_mono(t.rms) for t in members if t.param in flat)
            fix = (f"per-group loss scales{'' if piecewise else ' (`precision.range.loss_scale(group=...)`)'} keep "
                   f"{', '.join(flat)} open"
                   + (f", not {', '.join(loose)} (their own powers spread: per-tensor scales)" if loose else "")
                   + ("; the tensors of no parameter need per-tensor scales" if None in off else "")
                   + (f"; {PIECEWISE}" if piecewise else ""))
        else:
            fix = "no group's own window stays open: per-tensor scales or a wider-range format"
        if partial:
            fix += f"; {', '.join(partial)} not checked along {_label(ray)} (rows open there)"
        if refused:
            labels = sorted(g if g is not None else "tensors of no parameter" for g in refused)
            fix += f"; {', '.join(labels)} unchecked (entry law not derived)"
        if missing:
            fix += f"; backward tensors not checked ({regime.value}: no reading)"
        unowned = sorted({t.name for t in members if t.param is None})
        assumes = tuple(dict.fromkeys(a for t in members for a in t.assumes))
        scope = "checked groups" if refused else "every group"
        items.append(("range", tuple(sorted(params)), f"one loss scale shared by {scope} ({regime.value}): its "
                      f"window in {fmt.name} is at most {width:.1f} binades wide and closes as the loss-scaled "
                      "tensors spread apart"
                      + (f"; tensors of no parameter: {', '.join(unowned)}" if unowned else ""),
                      f"their powers along {_label(ray)} span {min(every)} to {max(every)}: closed within a size "
                      f"ratio of 2^{width / spread:.1f}", fix, assumes))
    return items


def _swamped(t: int, bound: str, rho: Fraction) -> Fraction | str:
    """log2 K where a term can move (``bound`` "move") or is absorbed ("stall"): |result| / |term|
    = K^rho reaches 2^t / c for c = `ROUND_NEAREST_STALL`'s ``bound`` (exact for a power-of-two c)."""
    c = ROUND_NEAREST_STALL.value(bound)
    log2 = math.log2(c)
    if log2.is_integer() and Fraction(2) ** int(log2) == c:
        return (t - int(log2)) / rho
    return f"{(t - log2) / rho:.3g}"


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
        swamps = (f"round to nearest may swamp a typical term from K = 2^{_swamped(t, 'move', e.rho)}, swamps it from "
                  f"2^{_swamped(t, 'stall', e.rho)}" if e.rho is not None else f"swamping: {e.why}")
        items.append(("accumulation", upstream(e.op),
                      f"{e.sum.what} sums of K terms in a {fmt.name} accumulator (u = 2^-{t}): relative error "
                      f"u K^(1/2) rms, u K worst; {swamps}",
                      f"K like {e.sum.length}", f"{fix}; sizes: the `error` and `swamping` crossings with base lengths",
                      e.stated))
    return items
