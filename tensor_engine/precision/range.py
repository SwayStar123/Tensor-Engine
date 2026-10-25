"""Range: where a stored tensor's entries leave a format's window (overflow, subnormal precision, flush to zero).

Entry-RMS exponents come from the derivation and the gauge: stored weight, gradient and update are the effective ones
divided by (gradient: times) the multiplier. The RMS-to-extreme relation is the stated entry law (`GAUSSIAN_ENTRIES`);
thresholds are the format's round-to-nearest-even boundaries (`formats`); tolerated event rates are the caller's.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from statistics import NormalDist

from scipy.integrate import quad

from ..assumptions import Stated
from ..calculus import Optimizer
from ..exponents import Envelope, Mono
from ..formats import BlockScaled, Format, floor_log2
from ..parameterize import Rule
from ..sde import B, D, TrainingScale, Undetermined, parameter_exposures
from ..solve import Derivation
from .quantity import Quantity

GAUSSIAN_ENTRIES = Stated(
    "gaussian entries", "Each stored tensor's entries are i.i.d. N(0, rms^2) (Adam's v: squares of such gradient "
    "entries, no credit for its time average): overflow, subnormal and flush fractions and the extreme of n entries "
    "are this law's tails.")
MEAN_LOSS = Stated(
    "mean loss", "The loss is the mean over the step's B tokens: backward tensors carry 1/B on the derivation's "
    "per-token scale, and a parameter gradient's batch/token factor is the root second moment of its minibatch mean "
    "(`TrainingScale.moments`).")
_LAW = NormalDist()
EMPTY = "the format's window is empty at these rates: no scale keeps the tensor in range"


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


def extreme_rate(n: int) -> float:
    """The tail rate whose quantile is the median of the largest |x| / rms over n entries."""
    return -math.expm1(-math.log(2) / n)


class Kind(Enum):
    ACTIVATION = "activation"
    BACKWARD = "backward"                  # loss gradient of an activation
    WEIGHT = "weight"                      # stored weight at init
    EFFECTIVE_WEIGHT = "effective weight"  # multiplier * stored weight (materialised by `codegen`'s parametrisation)
    GRADIENT = "gradient"                  # gradient of the stored weight
    UPDATE = "update"                      # stored weight's change per step
    SECOND_MOMENT = "second moment"        # Adam's v ~ g^2 of the stored gradient


@dataclass(frozen=True)
class Stored:
    """A stored tensor: the exact exponent of its law variable's RMS; its entries are that variable to ``power``."""
    name: str
    kind: Kind
    rms: Mono | Undetermined
    param: str | None = None      # the parameter whose op reads or makes it
    power: int = 1

    @property
    def key(self) -> tuple[Kind, str]:
        return self.kind, self.name

    @property
    def loss_scaled(self) -> bool:
        """Linear in the loss gradient, so a loss scale multiplies it (v is built from unscaled gradients)."""
        return self.kind in (Kind.BACKWARD, Kind.GRADIENT)


def _mono(scale, what: str) -> Mono | Undetermined:
    if isinstance(scale, Undetermined):
        return scale
    if isinstance(scale, Envelope):
        return Undetermined(f"{what} is piecewise ({scale}); a crossing needs a monomial")
    return scale


def stored_tensors(d: Derivation, rules: Mapping[str, Rule], optimizer: Optimizer,
                   training: TrainingScale | Mapping[str, TrainingScale] | None = None
                   ) -> tuple[tuple[Stored, ...], tuple[Stated, ...]]:
    """Every stored tensor of ``d`` rendered by ``rules`` (`parameterize` with the same optimizer and training), and
    the assumptions the exponents rest on. Without ``training`` no exponent carries batch or tokens."""
    stated = [GAUSSIAN_ENTRIES]
    per_token = Mono()
    if training is not None:
        stated.append(MEAN_LOSS)
        per_token = -B
    readers = {op.output.name: op.param.name for op in d.graph.ops if op.param is not None}
    out = []
    for name, scale in d.forward.items():
        out.append(Stored(name, Kind.ACTIVATION, scale, readers.get(name)))
        if d.grad.get(name) is not None and d.graph.tensors[name].producer is not None:
            out.append(Stored(name, Kind.BACKWARD, d.grad[name] + per_token, readers.get(name)))
    exposures = parameter_exposures(d.graph)
    for name, r in d.params.items():
        rule = rules[name]
        alpha = _mono(rule.multiplier, "multiplier")
        if r.sigma is not None:
            out.append(Stored(name, Kind.EFFECTIVE_WEIGHT, r.sigma, name))
            out.append(Stored(name, Kind.WEIGHT, _mono(rule.init_std, "init std"), name))
        if rule.lr is None:
            continue
        batch = Mono()
        if training is not None:
            if isinstance(training, Mapping) and name not in training:
                raise ValueError(f"{name}: missing batch/duration assumptions")
            scale = training[name] if isinstance(training, Mapping) else training
            exposure = exposures[name].scale
            _, b, dominance, error = scale.moments(batch=B + exposure, tokens=D + exposure, require_first=False)
            stated.append(dominance)
            batch = Undetermined(error) if error else b
        open_factors = [x for x in (alpha, batch) if isinstance(x, Undetermined)]
        grad = open_factors[0] if open_factors else alpha + r.grad + batch
        out.append(Stored(name, Kind.GRADIENT, grad, name))
        if optimizer.second_moment_normalised(r.param, r.geometry):
            out.append(Stored(name, Kind.SECOND_MOMENT, grad, name, power=2))
        out.append(Stored(name, Kind.UPDATE, _update(r, rule, optimizer, alpha), name))
    return tuple(out), tuple(dict.fromkeys(stated))


def _update(r, rule: Rule, optimizer: Optimizer, alpha) -> Mono | Undetermined:
    """Stored change per step: the effective one (mu) scaled by the schedule's lr factor, over the multiplier."""
    if isinstance(alpha, Undetermined):
        return alpha
    lr = _mono(rule.lr, "lr")
    return lr if isinstance(lr, Undetermined) else r.mu + (lr - optimizer.lr(r, alpha)) - alpha


# ----- windows ---------------------------------------------------------------------------------

class Threshold(Enum):
    OVERFLOW = "overflow"
    SUBNORMAL = "subnormal"     # precision loss below the smallest normal
    FLUSH = "flush"             # rounds to zero


@dataclass(frozen=True)
class Window:
    """Law-variable RMS bounds: above ``overflow`` more than the overflow rate of entries overflow; below the others
    more than the underflow rate are subnormal / flushed."""
    overflow: float
    subnormal: float
    flush: float

    def bound(self, threshold: Threshold) -> float:
        return getattr(self, threshold.value)

    @property
    def empty(self) -> bool:
        """No RMS (so no scale) keeps both rates: the format's range is narrower than the law's spread."""
        return self.overflow < self.subnormal


def window(fmt: Format, power: int, overflow_rate: float, underflow_rate: float) -> Window:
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
    """Predicted event fractions for a tensor whose law variable has RMS ``rms``."""
    root = 1 / power
    return Fractions(beyond(float(fmt.overflow) ** root / rms), within(float(fmt.normal) ** root / rms),
                     within(float(fmt.flush) ** root / rms))


# ----- crossings -------------------------------------------------------------------------------

@dataclass(frozen=True)
class RangeCrossing:
    """The size along ``axis`` (other axes at their base) where ``tensor`` meets ``threshold`` of ``format``; None
    with ``why`` when it cannot be evaluated."""
    tensor: Stored
    format: str
    axis: str
    threshold: Threshold
    size: float | None
    why: str | None = None


def crossings(tensors, fmt: Format, base: Mapping[tuple[Kind, str], float], base_sizes: Mapping[str, float],
              overflow_rate: float, underflow_rate: float) -> tuple[RangeCrossing, ...]:
    """Per tensor and axis it moves along: the overflow crossing if it grows, the subnormal and flush crossings if it
    shrinks. ``base``: law-variable RMS at the base sizes, by `Stored.key` (missing: size None)."""
    out = []
    for t in tensors:
        if isinstance(t.rms, Undetermined):
            out.extend(RangeCrossing(t, fmt.name, axis, threshold, None, t.rms.reason)
                       for axis in base_sizes for threshold in Threshold)
            continue
        bounds = window(fmt, t.power, overflow_rate, underflow_rate)
        if bounds.empty:
            out.extend(RangeCrossing(t, fmt.name, axis, threshold, None, EMPTY)
                       for axis in base_sizes for threshold in Threshold)
            continue
        quantity = Quantity(t.rms, base.get(t.key))
        for axis in sorted(t.rms.axes & base_sizes.keys()):
            toward = (Threshold.OVERFLOW,) if t.rms.get(axis) > 0 else (Threshold.SUBNORMAL, Threshold.FLUSH)
            for threshold in toward:
                size = quantity.crossing(bounds.bound(threshold), axis, base_sizes[axis])
                out.append(RangeCrossing(t, fmt.name, axis, threshold, size,
                                         None if size is not None else "no base RMS supplied"))
    return tuple(out)


def fixed_scale(tensors, fmt: Format, placement: float, overflow_rate: float,
                underflow_rate: float) -> dict[tuple[Kind, str], float]:
    """Each tensor's RMS after a per-tensor scale fixed at the base point puts it at log-position ``placement`` of its
    window (0: the subnormal bound, 1: the overflow bound): `crossings` of these bases are its drift out of ``fmt``.
    Needs no base value, as the scale absorbs it. A tensor whose window is empty gets none (`crossings` reports it)."""
    out = {}
    for t in tensors:
        bounds = window(fmt, t.power, overflow_rate, underflow_rate)
        if not bounds.empty:
            out[t.key] = bounds.subnormal * (bounds.overflow / bounds.subnormal) ** placement
    return out


# ----- loss scaling ----------------------------------------------------------------------------

@dataclass(frozen=True)
class LossScale:
    """Loss scales keeping a group's loss-scaled tensors in [subnormal bound, overflow bound] at ``ratios``: the
    window [low, high] (empty if low > high; None: a base RMS is missing), and per axis the size where low meets high
    as it grows (None: never along it, or a base missing)."""
    group: str | None              # a parameter, or None for one scale shared by every group
    low: float | None
    high: float | None
    closes: tuple[tuple[str, float | None], ...]


def loss_scale(tensors, fmt: Format, base: Mapping[tuple[Kind, str], float], ratios: Mapping[str, float],
               base_sizes: Mapping[str, float], overflow_rate: float, underflow_rate: float,
               group: str | None = None) -> LossScale:
    """The AMP loss scale S multiplies the loss gradient and so every backward tensor and stored gradient (until
    unscaled before the optimizer step); weights, updates and v (accumulated from unscaled gradients) are untouched."""
    members = [t for t in tensors if t.loss_scaled and (group is None or t.param == group)]
    if not members:
        raise ValueError(f"no loss-scaled tensor in group {group}")
    if any(isinstance(t.rms, Undetermined) or t.key not in base for t in members):
        return LossScale(group, None, None, tuple((axis, None) for axis in base_sizes))
    bounds = {t.key: window(fmt, t.power, overflow_rate, underflow_rate) for t in members}
    quantity = {t.key: Quantity(t.rms, base[t.key]) for t in members}
    low = max(bounds[t.key].subnormal / quantity[t.key].at(ratios) for t in members)
    high = min(bounds[t.key].overflow / quantity[t.key].at(ratios) for t in members)
    closes = []
    for axis in base_sizes:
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
    subnormal or flush, by quadrature over the block amax under the entry law. The shared scale's E8M0 range is
    `block_scale_range`."""
    k, e = fmt.block, fmt.element

    def cdf(t: float) -> float:
        return within(t / rms)

    def density(m: float) -> float:
        return math.sqrt(2 / math.pi) / rms * math.exp(-0.5 * (m / rms) ** 2)

    def scale(m: float) -> float:
        return 2.0 ** (floor_log2(Fraction(m)) - e.emax)

    # the amax m has density k F(m)^(k-1) f(m); given it, the other k-1 entries are i.i.d. with cdf F / F(m) on [0, m],
    # so a fraction (k-1)/k of entries is non-maximal and lands in (a, b) with probability (F(b) - F(a)) / F(m)
    def others(band):
        return (k - 1) * _integrate(lambda m: cdf(m) ** (k - 2) * density(m) * band(m), rms)

    def clamps(m):
        return m >= scale(m) * float(e.overflow)

    maximal = _integrate(lambda m: cdf(m) ** (k - 1) * density(m) * clamps(m), rms)
    overflow = maximal + others(lambda m: max(cdf(m) - cdf(scale(m) * float(e.overflow)), 0.0))
    subnormal = others(lambda m: cdf(min(scale(m) * float(e.normal), m)))
    flush = others(lambda m: cdf(min(scale(m) * float(e.flush), m)))
    return Fractions(overflow, subnormal, flush)


def _integrate(f, rms: float) -> float:
    """Integral over the amax, split at every power of two in its bulk so the floor in the scale is not crossed."""
    lo, hi = floor_log2(Fraction(rms / 64)), floor_log2(Fraction(rms * 16)) + 1
    edges = [0.0] + [2.0 ** j for j in range(lo, hi + 1)]
    return sum(quad(f, a, b, limit=200)[0] for a, b in zip(edges, edges[1:]))


def block_scale_range(fmt: BlockScaled) -> tuple[float, float]:
    """Block amax range the E8M0 scale can represent: below it the scale cannot shrink, above it cannot grow."""
    return 2.0 ** (fmt.scale_min_exponent + fmt.element.emax), 2.0 ** (fmt.scale_max_exponent + fmt.element.emax + 1)
