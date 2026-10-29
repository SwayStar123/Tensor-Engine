"""`lint`'s precision checks: the four analyses' exponents against a run's number formats (`Precision`).

Findings are base-free: exponents and format constants only. A crossing size needs base values, which the analyses'
own calls take (named in each fix).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from ..exponents import Mono
from ..formats import Format
from ..parameterize import Gauge, MultiplierFree
from ..sde import Undetermined
from .accumulation import Rounding, gain_fraction, op_errors
from .quantity import Open
from .range import ZERO_INIT, Kind, stored_tensors
from .rounding import rounding_noise
from .stagnation import fixes, ratio

if TYPE_CHECKING:
    from ..lint import Finding

STATE = "state the assumption the reason names (`Assumptions`, `TrainingScale`)"
WEIGHT_KINDS = (Kind.WEIGHT, Kind.EFFECTIVE_WEIGHT, Kind.UPDATE)


@dataclass(frozen=True)
class Precision:
    """The number formats a run uses, for `lint`'s precision checks (exponents only; crossing sizes need base values in
    the analyses' own calls)."""
    weights: Format                         # stored weights and their updates
    tensors: Format                         # stored activations, backward tensors, gradients, Adam's v
    accumulator: Format | None = None       # the sums', rounding to nearest; None: not checked (kernels: mostly fp32)
    rounding: Rounding = Rounding.NEAREST   # of the weight update
    gauge: Gauge = MultiplierFree()         # the multiplier placement the stored tensors follow


def findings(d, optimizer, training, precision: Precision) -> list[Finding]:
    """The precision findings of the derivation ``d`` under ``optimizer`` and ``training`` (None: no batch, tokens)."""
    from ..lint import Finding      # here: importing `tensor_engine.lint` first would shadow the package's `lint`
    items = _range(d, optimizer, training, precision)
    if precision.rounding == Rounding.NEAREST:
        items += _stagnation(d, optimizer, training, precision.weights)
    elif training is None:
        items.append(("unchecked", (), "rounding: stochastic rounding is weighed against the batch noise, which needs "
                      "a training scale", "not checked", "pass training= (a `TrainingScale`)"))
    else:
        items += _rounding(d, optimizer, training, precision.weights)
    if precision.accumulator is not None:
        items += _accumulation(d, precision.accumulator)
    if training is None:
        checked = "range" if precision.rounding == Rounding.STOCHASTIC else "stagnation, range"
        items.append(("unchecked", (), f"{checked}: no training scale, so batch and tokens are not checked",
                      "not checked along batch or tokens", "pass training= (a `TrainingScale`)"))
    grouped: dict[tuple[str, str, str, str], set[str]] = {}
    for kind, params, reason, scaling, fix in items:
        grouped.setdefault((kind, reason, scaling, fix), set()).update(params)
    return [Finding(kind, tuple(sorted(params)), reason, scaling, fix)
            for (kind, reason, scaling, fix), params in grouped.items()]


def _along(exponent: Mono, sign: int) -> list[str]:
    return sorted(axis for axis in exponent.axes if exponent.get(axis) * sign > 0)


def _unchecked(analysis: str, params, why: Undetermined | Open) -> tuple:
    if isinstance(why, Open):
        axes = ", ".join(sorted(why.axes))
        return "unchecked", params, f"{analysis}: {axes}: {why.why.reason}", f"not checked along {axes}", STATE
    return "unchecked", params, f"{analysis}: {why.reason}", "not checked", STATE


def _binades(fmt: Format) -> str:
    """The format's dynamic range overflow / smallest normal, in binades."""
    return f"{math.log2(fmt.overflow) - math.log2(fmt.normal):.1f}"


def _stagnation(d, optimizer, training, fmt: Format) -> list[tuple]:
    fix = "; ".join(f.name for f in fixes(fmt)) + "; sizes: `precision.stagnation.stagnation` with base RMS values"
    items = []
    for name, (quantity, _) in ratio(d, optimizer, training).items():
        if isinstance(quantity, Undetermined):
            items.append(_unchecked("stagnation", (name,), quantity))
            continue
        if quantity.open:
            items.append(_unchecked("stagnation", (name,), quantity.open))
        shrinking = _along(quantity.exponent, -1)
        if shrinking:
            items.append(("stagnation", (name,), f"the stored step shrinks against the weight: in {fmt.name} "
                          f"(u = 2^-{fmt.significand_bits}) entries stall once |step| < u|w|/2",
                          f"step / weight RMS like {quantity.exponent}, shrinking along {', '.join(shrinking)}", fix))
    return items


def _rounding(d, optimizer, training, fmt: Format) -> list[tuple]:
    items = []
    for name, record in rounding_noise(d, optimizer, training, fmt).items():
        exponents = record.exponents
        if isinstance(exponents, Undetermined):
            items.append(_unchecked("rounding", (name,), exponents))
            continue
        small, large = exponents
        growing = sorted(axis for axis in small.axes & large.axes if min(small.get(axis), large.get(axis)) > 0)
        if growing:
            items.append(("rounding", (name,), f"stochastic rounding in {fmt.name} outgrows the batch noise: its "
                          "variance bound min(2u|W||step|, u^2 |W|^2) over the batch diffusion grows",
                          f"bound like min({small}, {large}), growing along {', '.join(growing)}",
                          "fp32 master weights or a format with more significand bits; sizes: "
                          "`RoundingNoise.crossings` with base values"))
    return items


def _range(d, optimizer, training, precision: Precision) -> list[tuple]:
    from ..lint import _upstream_params
    tensors, _ = stored_tensors(d, optimizer, precision.gauge, training)
    stored = {t.key: t for t in tensors}
    items, regimes = [], {}
    for t in tensors:
        params = (t.param,) if t.param else _upstream_params(d.graph, t.name)
        what = f"range ({t.kind.value} entries, {t.regime.value})"
        if isinstance(t.rms, Undetermined):
            if t.rms != Undetermined(ZERO_INIT):     # exact zeros are in every format's range
                items.append(_unchecked(what, params, t.rms))
            continue
        if t.open:
            items.append(_unchecked(what, params, t.open))
        if t.kind is Kind.EFFECTIVE_WEIGHT and stored[Kind.WEIGHT, t.name, t.regime].rms == t.rms:
            continue     # a unit multiplier: the stored weight itself
        entries = t.rms * t.power
        if entries.powers:
            fmt = precision.weights if t.kind in WEIGHT_KINDS else precision.tensors
            regimes.setdefault((t.kind, params, fmt, entries), []).append(t.regime.value)
    for (kind, params, fmt, entries), regime in regimes.items():
        toward = [f"toward {end} along {', '.join(axes)}"
                  for end, axes in (("overflow", _along(entries, 1)), ("underflow", _along(entries, -1))) if axes]
        items.append(("range", params, f"stored {kind.value} entries ({', '.join(dict.fromkeys(regime))}) drift: a "
                      f"scale fixed at the base holds them in {fmt.name} over at most {_binades(fmt)} binades "
                      "(overflow / smallest normal)",
                      f"entries like {entries}: {'; '.join(toward)}",
                      "a per-tensor scale that follows the exponent (or a gauge that removes it), or a wider-range "
                      "format; sizes: `precision.range.crossings` with base RMS values"))
    return items + _loss_scale(tensors, precision.tensors)


def _loss_scale(tensors, fmt: Format) -> list[tuple]:
    """One loss scale shared by every group: its window closes along an axis the loss-scaled tensors spread along."""
    scaled = [t for t in tensors if t.loss_scaled and isinstance(t.rms, Mono)]
    items = []
    for axis in sorted(set().union(*(t.rms.axes for t in scaled))):
        members = [t for t in scaled if not (t.open and axis in t.open.axes)]     # open ones: unchecked in `_range`
        powers: dict[str | None, list[Fraction]] = {}
        for t in members:
            powers.setdefault(t.param, []).append(t.rms.get(axis))
        every = [p for group in powers.values() for p in group]
        if max(every) == min(every):
            continue
        kept = tuple(sorted(group for group, p in powers.items() if group is not None and max(p) == min(p)))
        fix = ("per-group loss scales (`precision.range.loss_scale(group=...)`) keep the named groups' windows open"
               if kept else "no group's own window stays open: per-tensor scales or a wider-range format")
        items.append(("range", kept, f"one loss scale shared by every group: its window in {fmt.name} is at most "
                      f"{_binades(fmt)} binades wide and closes as the loss-scaled tensors spread apart",
                      f"their powers along {axis} span {min(every)} to {max(every)}", fix))
    return items


def _accumulation(d, fmt: Format) -> list[tuple]:
    from ..lint import _upstream_params
    items, errors = [], []
    for op in d.graph.ops:
        try:
            errors += op_errors(d, op, fmt, Rounding.NEAREST)
        except NotImplementedError as error:
            items.append(("unchecked", _upstream_params(d.graph, op.output.name), f"accumulation: {error}",
                          f"{op.output.name}'s sums not checked", "declare the primitive's sums "
                          "(`Primitive.accumulations`)"))
    for e in errors:
        if not _along(e.sum.length, 1):
            continue
        rho, why = gain_fraction(e.sum.gain, e.sum.length)
        swamps = (f"round to nearest swamps a typical term from K = 2^{Fraction(fmt.significand_bits) / rho}"
                  if rho is not None else f"swamping: {why}")
        items.append(("accumulation", _upstream_params(d.graph, e.op),
                      f"{e.sum.what} sums of K terms in a {fmt.name} accumulator (u = 2^-{fmt.significand_bits}): "
                      f"relative error u K^(1/2) rms (mean-independent rounding), u K worst; {swamps}",
                      f"K like {e.sum.length}",
                      "an fp32 accumulator; sizes: `AccumulationError.breaks` with base lengths"))
    return items
