"""Conformance: measure the scales the engine derives, in torch, and compare exponents.

The engine's exponents are claims about a real computation. This runs a graph through `GraphModel`
at several sizes along one scaling axis and fits, for every tensor and parameter, the log-log slope
of
  * forward:  RMS of each tensor at init (`Derivation.forward`);
  * grad:     RMS of the loss gradient w.r.t. each tensor (`Derivation.grad`);
  * param:    RMS of the gradient w.r.t. each *stored* parameter (multiplier + `ParamResult.grad`);
  * delta:    RMS change of each tensor after one optimizer step with the engine's rules
              (`Derivation.delta`);
and reports where the measured slope and the engine's exponent disagree. It is a validation of the
theory (an experiment), never an input to a derivation.

Conventions matching the engine's: the step is the mean loss's (over the batch and the loss's positions,
`torch_model.loss_fn`; on a user's module, `_ModuleRecorder.loss`), the mean over a parameter's uses the rules assume
(`rules.param_activation`) wherever a parameter is used once per loss position; tensor gradients are reported on the
loss summed over the batch and positions (`Derivation.grad`, O(1) per output entry); base_eps is relative to the
position-summed loss's gradient at the run's base seq (`BASE_EPS`, held as positions grow), so the step runs
base_eps / seq; block tensors are averaged over layers.
A slope and its standard error come from the seeds (`fit`); finite sizes bias slopes from the exponent, which the gate
(`off`) admits as a stated allowance.
"""
from __future__ import annotations

import itertools
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from contextlib import contextmanager
from functools import cache, cached_property, partial
from types import MappingProxyType
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import special, stats

from . import roles
from .assumptions import (BOUNDED_RADIAL_SHARE, CHECKS, DENSE_GRADIENT_SUPPORT, NORM_EPS_DOMINANCE, SPREAD_ATTENTION,
                          UNIFORM_IDS, USE_SUM_NONCANCELLATION, GradientScale, Stated)
from .bounds import LOWER, UPPER, Bound, bounds, rank_one_lifts
from .calculus import ManifoldStep, MemoryClass, Optimizer
from .cubic_response import cubic_response, purity
from .errors import UnsupportedMeasurementError
from .exponents import ONE, Mono, is_mono
from .init_law import InitLaw
from .linear_filter import Filter
from .linear_lag import SLOPE_TOLERANCE
from .lipschitz import layout_of
from .newton_schulz import Orthogonaliser
from .onset import gradient_tracked, onset
from .orthogonalised_mean import Regime, bbp_threshold, expected_step, filtered_state, polar_error_bound
from .orthogonalised_mean import Spectrum as FilteredSpectrum
from .param_geometry import LOOKUP_ENCODINGS, ParamGeometry, is_lookup_input
from .parameterization import Gauge, MultiplierFree, parameterize
from .primitives import of
from .primitives.base import weights_logits
from .primitives.softmax import plain_rows
from .rules import reselects
from .primitives.keymask import objective
from .provenance import backward_regimes_at, scoped, zero_set
from .response_correction import response_conditions
from .sde import TrainingScale, parameter_schedules
from .solve import Derivation, derive_for, evaluate_resolved
from .torch_model import AxisRatios, GraphModel, Shape, _Params, param_groups
from .torch_ops import selection_chooser
from .torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
from .frontend import (_MULTIPLIERS, _symbolic_trace, child_path, set_multiplier_values, stack_member, stack_stream,
                       stream_inputs)
from .fused_reference import REFERENCES


@dataclass(frozen=True)
class Unobservable:
    """A quantity of a fused op's internals (``Traced.unobservable``) that ``allow_unobservable`` reports, not
    raises."""
    axis: str
    quantity: str
    name: str
    op: str              # the engine op producing the tensor
    reason: str


class HeldSelection:
    """While active, the i-th top-k selection (`torch_ops.select`: keymask, route) of a pass reuses the one the first
    pass drew for it (call order), so the measured passes hold selections fixed as `keymask.SELECTION_FIXED` assumes
    and the derivation's `held_reading` reads them. `rewind` ends a pass,
    as does leaving the block; a pass whose call count differs from the first pass's (data-dependent control flow,
    recomputation) raises."""

    def __init__(self):
        self.masks, self.calls, self.first_pass, self.scope = [], 0, None, None

    def __enter__(self):
        self.scope = selection_chooser(self.mask)
        self.scope.__enter__()
        return self

    def __exit__(self, *exc):
        self.scope.__exit__(*exc)
        if exc[0] is None:
            self.rewind()

    def rewind(self):
        if self.first_pass is None:
            self.first_pass = self.calls
        elif self.calls != self.first_pass:
            raise RuntimeError(f"a pass made {self.calls} top-k selections, the first pass {self.first_pass}")
        self.calls = 0

    def mask(self, draw):
        if self.calls == len(self.masks):
            if self.first_pass is not None:
                raise RuntimeError("a pass made more top-k selections than the first pass")
            self.masks.append(draw())
        self.calls += 1
        return self.masks[self.calls - 1]


class ModuleConformance(dict):
    """``{axis: [Check]}`` of `module_conformance`, plus the `Unobservable` quantities it listed and the parameters it
    checked unchanged (``unstepped``)."""

    def __init__(self):
        super().__init__()
        self.unobservable: list[Unobservable] = []
        self.unstepped: dict = {}       # the derivation's unstepped parameters (`Derivation.unstepped`): held fixed


# Finite-size allowance (`off`): how far a slope at a case's small sizes may sit from its exponent (subleading terms).
SMALL_SIZES = 0.25
# Bounds the rate of failing a correct engine through a test rejecting: split Bonferroni over a run's tests (`n_tests`,
# `gate`); per run, so a suite of runs fails some correct check more often. It does not cover failing to reject (power,
# 1 - POWER per test) or a check failing as underpowered. A deviation's "seen" is a powered point estimate beyond the
# allowance (`stale`), not a test at this rate.
ERROR_RATE = 0.05


@cache
def t_ppf(q: float, df: int) -> float:
    """Student t's ``q`` quantile at ``df`` degrees of freedom, cached: the gates ask a few of them many times."""
    return float(stats.t.ppf(q, df))


@cache
def t_isf(q: float, df: int) -> float:
    """Student t's upper ``q`` quantile, cached as `t_ppf`."""
    return float(stats.t.isf(q, df))


@dataclass(frozen=True)
class Deviation:
    """A known deviation of a measured slope that no derived bound (`bounds`) allows: open on ``side`` in every run of
    its case or test (UPPER: below the exponent, LOWER: above), its closed side gated as a bound's, and seen (beyond the
    allowance on its side) in at least one of those runs (`stale`). ``axis``: only along that axis. ``rests_on``: only
    in runs whose derivation states that assumption (`Check.stated`), the deviation being its failure.
    Gated two-sided: ``offset`` (a known offset: within the allowance of engine + offset) or ``cap`` (the open side
    gated at the exponent -/+ cap). A cap set at a measured size, held-out seeds rounded up, is a regression
    tripwire, not a bound: nothing derives it."""
    quantity: str
    name: str
    side: str
    why: str
    axis: str | None = None
    rests_on: Stated | None = None
    offset: float | None = None
    cap: float | None = None

    def __post_init__(self):
        if self.side not in (UPPER, LOWER):
            raise ValueError(f"deviation {self.quantity} {self.name}: side {self.side!r}, not {UPPER!r} or {LOWER!r}")
        if self.offset is not None and self.cap is not None:
            raise ValueError(f"deviation {self.quantity} {self.name}: an offset or a cap, not both")
        if self.offset is not None and (self.offset == 0 or (self.offset < 0) != (self.side == UPPER)):
            raise ValueError(f"deviation {self.quantity} {self.name}: offset {self.offset} not on its {self.side} side")
        if self.cap is not None and self.cap <= 0:
            raise ValueError(f"deviation {self.quantity} {self.name}: cap {self.cap} not positive")

    @property
    def bounded(self) -> bool:
        return self.offset is not None or self.cap is not None


@dataclass(frozen=True)
class Check:
    quantity: str        # forward / grad / param / delta
    name: str            # tensor or parameter name
    engine: float        # the engine's exponent along the axis
    measured: float      # fitted log-log slope
    se: float = math.nan            # its standard error over the seeds (`fit`; NaN: fewer than two seeds)
    seeds: int = 0
    bound: Bound | None = None      # the side on which the engine's exponent is only a bound (`bounds`)
    floor: float | None = None      # an upper bound's attained part's slope (`Bound.floor`): gated from below
    expected: Deviation | None = None
    stated: tuple[Stated, ...] = ()     # the assumptions of the derivation compared (`Derivation.stated`)
    undetermined: str | None = None     # why the derivation has no exponent over the range (engine NaN); never passes
    uncalibrated: str | None = None     # finite-window null missing: measurement only, no agreement/separation gate

    @property
    def error(self) -> float:
        return self.measured - self.engine

    @property
    def side(self) -> str | None:
        """The one side the gate is open on: an unbounded deviation's, else a derived bound's (None: two-sided)."""
        if self.expected is not None:
            return None if self.expected.bounded else self.expected.side
        return self.bound.side if self.bound else None

    def _require_calibrated(self) -> None:
        if self.uncalibrated is not None:
            raise ValueError(f"{self.quantity} {self.name}: uncalibrated: {self.uncalibrated}; no gate")

    def band(self, allowance: float) -> tuple[float, float]:
        """The error's (low, high) at a finite-size ``allowance``, before the margin: shifted by a deviation's offset,
        widened to its cap on its side, open on a one-sided gate's side."""
        self._require_calibrated()
        dev = self.expected
        if dev is not None and dev.offset is not None:
            return dev.offset - allowance, dev.offset + allowance
        if dev is not None and dev.cap is not None:
            if dev.cap < allowance:
                raise ValueError(f"deviation {dev.quantity} {dev.name}: cap {dev.cap} below the allowance {allowance}")
            return (-dev.cap, allowance) if dev.side == UPPER else (-allowance, dev.cap)
        return (-math.inf if self.side == UPPER else -allowance, math.inf if self.side == LOWER else allowance)

    def margin(self, level: float, seeds: int | None = None) -> float:
        """k se at ``seeds`` (default: the check's), k the Student-t quantile at ``level`` with n - 1 degrees of
        freedom, one-sided for a bound or a deviation."""
        self._require_calibrated()
        n = seeds or self.seeds
        if n < 2:
            raise ValueError(f"{self.quantity} {self.name}: fewer than two seeds give no standard error, so no gate")
        return t_ppf(self._quantile(level), n - 1) * self.se * math.sqrt(self.seeds / n)

    def _quantile(self, level: float) -> float:
        return 1 - level / (1 if self.side else 2)

    def seeds_needed(self, allowance: float, level: float) -> int | None:
        """None if k se is within ``allowance`` (powered), else the seeds the power rule needs at this spread."""
        self._require_calibrated()
        if not math.isfinite(self.se):
            raise ValueError(f"{self.quantity} {self.name}: no finite standard error, so no seed count")
        if not allowance > 0:
            raise ValueError(f"{self.quantity} {self.name}: allowance {allowance}: no seed count brings k se within it")
        if self.margin(level) <= allowance:
            return None
        # t > z at any finite df, so every n up to (z se / allowance)^2 S misses: the scan starts there (less 1e-9 for
        # the float bound's rounding)
        bound = stats.norm.ppf(self._quantile(level)) * self.se / allowance
        if bound > math.sqrt(2 ** 53 / self.seeds):     # before squaring: a tiny allowance overflows the square
            raise ValueError(f"{self.quantity} {self.name}: allowance {allowance} needs more than 2^53 seeds")
        start = max(self.seeds + 1, math.floor(bound ** 2 * self.seeds * (1 - 1e-9)))
        while True:    # `margin` at each n from start up, a block of at most `SCAN_BLOCK` counts at a time
            n = np.arange(start, start + min(start, SCAN_BLOCK))
            hits = np.flatnonzero(stats.t.ppf(self._quantile(level), n - 1) * self.se * np.sqrt(self.seeds / n)
                                  <= allowance)
            if hits.size:
                count = int(n[hits[0]])
                while self.margin(level, count) > allowance:
                    count += 1
                while count > self.seeds + 1 and self.margin(level, count - 1) <= allowance:
                    count -= 1
                return count
            start = int(n[-1]) + 1

    def failure(self, allowance: float, level: float) -> str | None:
        """Why the check fails at a finite-size ``allowance`` plus its margin (`margin`) on a closed side; None if it
        passes. A NaN slope fails; an upper bound's floor is gated from below the same way, whatever else is open."""
        margin = self.margin(level)       # fewer than two seeds raise: no gate
        if math.isnan(self.error) or math.isnan(self.se):
            return f"{self}: NaN slope"
        low, high = self.band(allowance)
        if self.error < low - margin or self.error > high + margin:
            return str(self)
        if self.floor is not None and self.measured < self.floor - allowance - margin:
            return f"{self}: below its attained floor {self.floor:+.2f}"
        return None

    def seen(self, allowance: float, level: float) -> bool:
        """Whether the check is powered at ``level`` (`seeds_needed`) and its point estimate beyond ``allowance`` on the
        open side: an underpowered run sees nothing."""
        self._require_calibrated()
        side = self.expected.side if self.expected else None
        beyond = self.error < -allowance if side == UPPER else side == LOWER and self.error > allowance
        return beyond and self.seeds_needed(allowance, level) is None

    def __str__(self) -> str:
        if self.undetermined is not None:
            return f"{self.quantity:7s} {self.name:16s} UNDETERMINED measured {self.measured:+.2f}: {self.undetermined}"
        dev, side = self.expected, ""
        if dev is not None:
            size = (f", offset {dev.offset:+.2f}" if dev.offset is not None
                    else f", cap {dev.cap:.2f}" if dev.cap is not None else "")
            side = f" ({dev.side} deviation{size})"
        elif self.bound is not None:
            side = f" ({self.bound.side} bound)" + (f" [`{self.bound.stated.name}`]" if self.bound.stated else "")
        return (f"{self.quantity:7s} {self.name:16s} engine {self.engine:+.2f} measured {self.measured:+.2f} "
                f"se {self.se:.3f}{side}" + (f" (uncalibrated: {self.uncalibrated})" if self.uncalibrated else ""))


def n_tests(checks: Sequence[Check]) -> int:
    """The tests ``checks`` run: one each, two for a floored check (its floor is a second test)."""
    return sum(1 if c.floor is None else 2 for c in checks)


def gate(checks: Sequence[Check], allowance: float, level: float | None = None) -> tuple[list[str], list[str]]:
    """The checks failing at a finite-size ``allowance`` (`Check.failure`, underpowered or not), and, of the others, the
    underpowered ones (k se above the allowance: their noise would hide a deviation it admits) with the seeds the power
    rule needs; k from ``level`` (default ERROR_RATE split over the tests, `n_tests`, `Check.margin`). An upper bound's
    floor is a second one-sided test at the same level, so it counts in that split."""
    level = ERROR_RATE / max(n_tests(checks), 1) if level is None else level
    failing, underpowered = [], []
    for c in checks:
        if (f := c.failure(allowance, level)) is not None:
            failing.append(f)
        elif (n := c.seeds_needed(allowance, level)) is not None:
            underpowered.append(f"{c}: underpowered, k se {c.margin(level):.2f} > allowance {allowance:.2f}: "
                                f"needs ~{n} seeds")
    return failing, underpowered


def off(checks: Sequence[Check], allowance: float) -> list[str]:
    """Every check `gate` fails, underpowered ones included."""
    failing, underpowered = gate(checks, allowance)
    return failing + underpowered


def fired(checks: Sequence[Check], allowance: float) -> list[str]:
    """The failures only (`gate`): what a test that a mutant is detected asserts, so noise cannot pass it."""
    return gate(checks, allowance)[0]


def expect(checks: Sequence[Check], deviations: Sequence[Deviation], axis: str) -> list[Check]:
    """New checks: ``checks`` with each `Deviation` that applies along ``axis`` (and to the check's derivation:
    `Deviation.rests_on`) attached; one naming no check raises (a misspelt expectation), as does one on a derived
    bound's side (the derivation already allows it)."""
    by_key = {(c.quantity, c.name): c for c in checks}
    for dev in deviations:
        if dev.axis not in (None, axis):
            continue
        check = by_key.get((dev.quantity, dev.name))
        if check is None:
            raise ValueError(f"deviation {dev.quantity} {dev.name}: no such check along {axis}")
        if dev.rests_on is not None and dev.rests_on not in check.stated:
            continue
        if check.bound is not None and check.bound.side == dev.side:
            raise ValueError(f"deviation {dev.quantity} {dev.name}: the derivation marks it ({check.bound.why})")
        by_key[dev.quantity, dev.name] = replace(check, expected=dev)
    return list(by_key.values())


def stale(runs: Sequence[Sequence[Check]], deviations: Sequence[Deviation], allowance: float) -> list[Deviation]:
    """The deviations seen (`Check.seen`, at each run's `gate` level) in none of ``runs`` (checks with the deviations
    attached, `expect`)."""
    seen = {c.expected for checks in runs for c in checks
            if c.expected is not None and c.seen(allowance, ERROR_RATE / max(n_tests(checks), 1))}
    return [dev for dev in deviations if dev not in seen]


@dataclass(frozen=True)
class ConformanceCase:
    """How to measure one primitive (`Primitive.conformance_case`): a small graph using it, measured by `conformance`
    along each of ``axes`` under each optimizer of ``optimizers`` (names from `calculus.transform_named`, so the case
    holds no torch objects), gated by `gate` at a stated finite-size ``allowance``, with the known deviations the
    derivation does not mark (``deviations``, each seen in some run: `stale`; built on use, as a derived offset needs a
    derivation, which `functools.cache` keeps). ``kwargs`` go to `conformance` (base sizes, ratios, batch, seq, seeds,
    gradient_scale, ...)."""
    graph: object                                   # () -> Graph
    allowance: float
    axes: tuple[str, ...] = ("width",)
    optimizers: tuple[str, ...] = ("adam", "muon")
    kwargs: tuple = ()                              # ((key, value), ...) for `conformance`
    deviations: Callable[[], tuple[Deviation, ...]] = tuple     # built on use (no deviations: `tuple`)

    def measure(self, axis: str, optimizer) -> list[Check]:
        """One run's checks, the deviations along ``axis`` attached."""
        graph = self.graph()
        checks = conformance(graph, optimizer, axis, **dict(self.kwargs))
        got, expected = measured(checks), expected_quantities(graph)
        if not expected:
            raise ValueError("a conformance case must have at least one expected quantity")
        if got != expected:
            raise ValueError(f"missing {expected - got}, unexpected {got - expected}")
        return expect(checks, self.deviations(), axis)


# A stated margin over a need measured on one seed set, not derived: the need scales with the slopes' variance, whose
# estimate from S seeds has relative sd sqrt(2 / (S - 1)) (0.43 at 12); a 95% chi-square upper bound on it,
# (S - 1) / chi2_0.05(S - 1), would be 2.4x at 12 seeds (1.46x at 48). A run left underpowered still fails (`off`).
POWER_MARGIN = 1.25
SCAN_BLOCK = 1 << 16    # `Check.seeds_needed`'s counts per vectorised step (memory, not the result)


def powered_seeds(needed: int) -> int:
    """The seeds a case runs: the power rule's minimum (`Check.seeds_needed`) times POWER_MARGIN."""
    return math.ceil(POWER_MARGIN * needed)


def _ratios(axis: str, ratio: float) -> dict:
    """Every scaling axis at 1 except ``axis``."""
    return AxisRatios({axis: float(ratio)})


# The base eps relative to the position-summed loss's gradient at the run's base seq (calibrated at batch 1 x 1
# position, findings 2026-10-02), i.e. base_eps / seq on the mean loss, times each rule's eps exponent. Small enough to
# leave every rule's damped quantity alone, but well above float32's unit roundoff (1.2e-7) relative to it: a damping
# below the arithmetic's noise is not resolved. SOAP at a rank-one gradient needs it: the float32 gradient is rank one
# only to ~1e-7 relative and the rotation adds ~1e-7 ||G||_F per coordinate; Adam in the rotated basis makes every such
# noise coordinate above eps O(1) or larger, so at eps / ||G||_F ~ 1e-13 the step is dense and huge.
BASE_EPS = 1e-4
DEFAULT_RATIOS = (1, 2, 4)
STACK_RATIOS = (2, 4, 8)        # a stack's ratios of a base depth of 1: from 2 blocks (`module_conformance`)
# a measurement's sequences per step and positions per sequence at the base, unless given
BATCH, SEQ = 4, 16


def _finite_reading(value: float, quantity: str) -> float:
    """``value``, or a refusal naming ``quantity``: a measurement never returns NaN or infinity."""
    if not math.isfinite(value):
        raise UnsupportedMeasurementError(f"{quantity} measured {value}")
    return value


def _rms(xs, likes=None) -> float:
    """RMS over a tensor's entries (block tensors: averaged over layers), leaving out the entries that are -inf in
    ``likes`` (default: the tensors themselves): a key mask's masked scores are not part of its scale (`keymask`)."""
    def ms(x, like) -> float:
        x = x.detach().double()[~torch.isneginf(like.detach())]
        return x.pow(2).mean().item() if x.numel() else 0.0
    return math.sqrt(float(np.mean([ms(x, y) for x, y in zip(xs, xs if likes is None else likes)])))


def _change(after, before):
    """``after - before`` with -inf where either is -inf (`_rms` leaves those out): a key mask's masked scores do not
    move, and ``-inf - -inf`` would be NaN. (Other -inf tensors are left out the same way.)"""
    masked = torch.isneginf(after) | torch.isneginf(before)
    return torch.where(masked, after.new_tensor(-math.inf), after - before)


def _positions(seq: int, positions: Mono, ratios) -> int:
    """The number of positions executed: ``seq`` scaled by how the positions grow."""
    return int(round(seq * positions.value(ratios)))


def _inputs(graph, shape: Shape, batch: int, T: int) -> dict:
    """A random value of every graph input, drawn from its encoding (`torch_ops.ENCODINGS`) in graph order: ids
    uniform over the first dim of an input built from ids (one-hot), the position index, unit Gaussian dense
    features."""
    from .torch_ops import ENCODINGS
    values = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        build = ENCODINGS[t.encoding].build
        if build is None:
            values[t.name] = torch.randn(batch, T, *(shape.size(graph, d.name) for d in t.dims))
            continue
        size = shape.size(graph, t.dims[0].name)
        from_ids = ENCODINGS[t.encoding].from_ids
        ids = torch.randint(0, size, (batch, T)) if from_ids else torch.zeros(batch, T, dtype=torch.long)
        values[t.name] = build(ids, size)
    return values


def _classes(graph, shape: Shape) -> int:
    """The number of classes of the cross-entropy loss: the size of the loss input's (single) feature dim."""
    (logits,) = graph.loss_inputs
    if len(logits.dims) != 1:
        raise UnsupportedMeasurementError(f"cross-entropy over {logits.name}'s {len(logits.dims)} feature dims")
    return shape.size(graph, logits.dims[0].name)


def _objective(t, y, targets, batch: int):
    """The loss of one loss input ``t`` (executed value ``y``), summed over positions and averaged over the batch:
    cross-entropy over its classes (its one feature dim) against ``targets`` (uniform random classes, drawn now if
    None; the first positions if ``y`` has fewer, e.g. after a `pool`), or, for a pairwise (batch, queries, keys,
    *dims) tensor such as a top-k selector's scores (`keymask.objective`), cross-entropy over the keys against a
    uniform random visible (finite) key per row (rows without one are left out)."""
    if y.dim() == 3 + len(t.dims):
        rows = y.movedim(2, -1).reshape(-1, y.shape[2])
        finite = torch.isfinite(rows)
        keep = finite.any(dim=1)
        rows, finite = rows[keep], finite[keep]
        chosen = torch.multinomial(finite.double(), 1).squeeze(1)
        return F.cross_entropy(rows, chosen, reduction="sum") / batch
    if len(t.dims) != 1:
        raise UnsupportedMeasurementError(f"cross-entropy over {t.name}'s {len(t.dims)} feature dims")
    if targets is None:
        targets = torch.randint(0, y.shape[-1], y.shape[:2])
    expected = y.shape[:-1]
    if targets.ndim != len(expected) or any(have < want for have, want in zip(targets.shape, expected)):
        raise ValueError(f"targets shape {tuple(targets.shape)} cannot label logits prefix {tuple(expected)}")
    targets = targets[tuple(slice(0, size) for size in expected)]
    return F.cross_entropy(y.reshape(-1, y.shape[-1]), targets.reshape(-1), reduction="sum") / batch


def _loss_positions(t, y, batch: int) -> int:
    """The positions T of loss input ``t`` (executed value ``y``) the mean runs over: a pairwise input's queries, else
    its lead (non-feature) entries per sequence (1 without a position axis, e.g. after a `position_reduce`)."""
    lead = y.dim() - len(t.dims)
    return y.shape[1] if lead == 3 else math.prod(y.shape[:lead]) // batch


def _mean_loss(graph, logits, targets, batch: int):
    """The mean loss: the sum of every loss input's `_objective` over the loss inputs' common position count T
    (`_loss_positions`), so the step averages each parameter's uses (`rules.param_activation`). Loss inputs of different
    position counts raise: the T that rescales tensor gradients to the summed loss's would be ambiguous."""
    counts = {_loss_positions(t, y, batch) for t, y in zip(graph.loss_inputs, logits)}
    if len(counts) != 1:
        raise UnsupportedMeasurementError(f"a mean loss over loss inputs of different position counts {sorted(counts)}: "
                                          "the count rescaling tensor gradients to the summed loss is ambiguous")
    return sum(_objective(t, y, targets, batch) for t, y in zip(graph.loss_inputs, logits)) / counts.pop()


def at_measurement(graph, base: Mapping[str, int], base_depth: Mapping[str, int], *, batch: int, seq: int):
    """A copy of ``graph`` with a measurement's base counts declared: each dim's ``base`` size (a fixed dim's exact
    extent must agree), each route's exposure re-derived at them (`route.rebase_routes`), each stream's ``base_depth``
    blocks, each matrix use's outer-product terms per step (its input's executed lead entries, `_lead_entries`, times
    its `input_set.further_uses`' base sizes; none recorded where they cannot be counted). A rank "auto" is then read
    at the measured counts (`calculus.read_rank`, which refuses an unknown one)."""
    from .input_set import further_uses
    from .primitives.route import Route, rebase_routes, reference_top
    for d in graph.dims.values():
        d.validate_extent(base[d.name])
    mono_tops = {op.output.name: reference_top(op) for op in graph.ops
                 if op.kind == Route.kind and op.attrs["top_dim"] is None}
    g = deepcopy(graph, {id(d): replace(d, base_size=base[d.name]) for d in graph.dims.values()})
    rebase_routes(g, mono_tops)
    g.base_depths = dict(base_depth)
    g.base_uses = {}
    for op in g.ops:
        if op.param is not None and of(op).applies_matrix and len(op.inputs) == 1:
            further = further_uses(op)
            entries = _lead_entries(g, op.inputs[0], batch, seq)
            if further is not None and entries is not None:
                g.base_uses[op.output.name] = entries * math.prod(d.base_size for d in further)
    return g


def _lead_entries(graph, x, batch: int, seq: int) -> int | None:
    """The entries per feature slot of ``x`` `GraphModel` executes at the base: the product of its physical layout's
    lead (non-feature) axes, each its stored integer extent (`_stored_lead`) or else "batch" ``batch``, the sequence
    (`Graph.seq`) ``seq``, a dim its base size, an exact extent itself. None where an axis has no count at the base,
    or for pairwise scores whose keys have their own count expression."""
    from .graph import Dim, Graph, count_value
    from .primitives.base import pairwise_contractions
    if x.physical_layout is None:       # GraphModel's documented default (`torch_model`, `lipschitz.layout_of`)
        if any(of(op).position_map(op).changes for op in Graph.upstream_ops((x,))):
            return None                 # an unrecorded layout after a position change: its count is not the default's
        contractions = pairwise_contractions(x)
        if any("position_count" in op.attrs for op in contractions):
            return None
        return batch * seq * (seq if contractions else 1)
    lead = _lead(x)
    if lead is None:
        return None

    def size_of(axis):
        if isinstance(axis, str) and axis == "batch":
            return batch
        if is_mono(axis) and axis == graph.seq:
            return seq
        if isinstance(axis, Dim):
            return axis.base_size
        if isinstance(axis, int) and not isinstance(axis, bool):
            return axis
        return None

    def leaf(atom):
        if (size := size_of(atom)) is None:
            raise _Uncounted
        return size

    count = 1
    for axis, extent in zip(lead, _stored_lead(x, lead)):
        try:
            size = extent if isinstance(extent, int) and not isinstance(extent, bool) else (
                count_value(axis, leaf) if isinstance(axis, tuple) else size_of(axis))
        except _Uncounted:
            return None
        if size is None:
            return None
        count *= size
    return count


class _Uncounted(Exception):
    """A lead axis whose extent expression has an atom with no count at the base."""


def _lead(x) -> tuple | None:
    """The lead (non-feature) axes of ``x``'s physical layout; None without a layout or one not ending in its dims."""
    layout = x.physical_layout
    if layout is None or len(layout) < len(x.dims) or tuple(layout[len(layout) - len(x.dims):]) != x.dims:
        return None
    return tuple(layout[:len(layout) - len(x.dims)])


def _stored_lead(x, lead: tuple) -> tuple:
    """The storage extents of ``lead`` the tensor that introduced it records (`physical_shape`): the nearest one up
    ``x``'s first-input chain of tensors with the same lead axes; None per axis where none records them (a graph
    input's own axes). A recorded shape is that tensor's `Tensor.physical_layout` (or one of its length), whose lead
    is ``lead``, so it has ``lead``'s length."""
    t = x
    while t.producer is not None and "physical_shape" not in t.producer.attrs:
        if not t.producer.inputs or _lead(t.producer.inputs[0]) != lead:
            break
        t = t.producer.inputs[0]
    stored = None if t.producer is None else t.producer.attrs.get("physical_shape")
    return (None,) * len(lead) if stored is None else tuple(stored[:len(lead)])


def counted_uses(d: Derivation, optimizer, lifted) -> dict[str, ParamGeometry]:
    """The parameters whose rules rest on their declared use count (`ParamGeometry.uses`): a first-step lift (one use,
    `bounds.rank_one_lifts`) or a rank read off the counts (`calculus.read_rank`: a reading with a uses term; the
    full-rank premise's checks only the distinct-input cap). A routed member's count is its routing share, which no
    one executed step reproduces: refused."""
    def reads_uses(r) -> bool:
        reading = optimizer.rank_reading(r.param, r.geometry)
        return reading is not None and any(term.input == "uses" for term in reading.terms)
    out = {name: r.geometry for name, r in d.params.items()
           if name in lifted or (r.mu is not None and r.param.is_matrix and r.geometry.base_uses is not None
                                 and reads_uses(r))}
    if routed := sorted(name for name, g in out.items() if any(share is not None for share in g.routed)):
        raise UnsupportedMeasurementError(f"{', '.join(routed)}: use-count: a routed member's rank rests on its "
                                          "routing share of the step's uses, which one executed step does not show")
    return out


def _expected_uses(counted: dict[str, ParamGeometry], ratios: Mapping[str, float]) -> dict[str, int]:
    """Each counted parameter's declared outer-product terms per step at these axis ratios."""
    return {name: round(g.base_uses * g.uses.value({axis: ratios.get(axis, 1.0) for axis in g.uses.axes}))
            for name, g in counted.items()}


def _repeats(value, seen) -> bool:
    """Whether ``value`` (a tensor or array, or a tuple of them) equals one of ``seen`` exactly, shape included."""
    def same(a, b):
        if isinstance(a, tuple):
            return len(a) == len(b) and all(map(same, a, b))
        return a.shape == b.shape and bool((a == b).all())
    return any(same(value, other) for other in seen)


def _distinct_inputs(graph, x, values, executions: int, reason: str) -> int:
    """The distinct inputs a depth-tied use's ``executions`` read, counted on the recorded values: one per execution,
    or a stream's (its start, then each earlier layer's block output), or one computed before the block (read by
    every layer)."""
    xs = values(x)
    if x.producer is not None and of(x.producer).stream_role == "start" and len(xs) != executions:
        out = roles.blocks(graph)[x.name].output
        try:
            xs = [*xs[:1], *values(out)[:executions - 1]]
        except (KeyError, ValueError, UnsupportedMeasurementError) as exc:
            raise UnsupportedMeasurementError(reason + f"incomplete execution records for {out.name}") from exc
    if len(xs) not in (1, executions):
        raise UnsupportedMeasurementError(reason + f"{len(xs)} recorded inputs for {executions} executions")
    distinct = []
    for value in xs:
        if not _repeats(value, distinct):
            distinct.append(value)
    return len(distinct)


def _verify_use_counts(graph, expected: Mapping[str, int], values, size, *, first: bool) -> frozenset[str]:
    """Check each declared use count (`counted_uses`) against the gradient-contributing inputs and executions, copies
    included; a depth-tied use counts each distinct input its executions recorded (the same input at every layer sums
    to one layer's outer products). The count holds at every step (`roles.layer_varying`). Returns the parameters not
    compared: at the ``first`` step, a shortfall exactly explained by uses whose layers' inputs coincide at init
    (`roles.init_coincident`: zero writes, equal untied copies), each recording one distinct input where the count
    reads one per execution; any other mismatch raises."""
    from .input_set import further_uses

    held = roles.containing(graph)
    uncounted = set()
    for name, declared in expected.items():
        total, explained = 0, 0         # explained: the coincident uses read at one input per execution
        for op in graph.ops:
            if op.param is None or op.param.name != name or op.attrs.get("parameter_detached"):
                continue
            reason = f"{name}: use-count: "
            if not of(op).applies_matrix or len(op.inputs) != 1 or (further := further_uses(op)) is None:
                raise UnsupportedMeasurementError(reason + "the executed outer-product count is not derived")
            x = op.inputs[0]
            try:
                xs = values(x)
                executions = len(values(op.output))
            except (KeyError, ValueError, UnsupportedMeasurementError) as exc:
                raise UnsupportedMeasurementError(reason + f"incomplete execution records for {op.output.name}") from exc
            features = math.prod(size(dim) for dim in x.dims)
            copies = math.prod(size(dim) for dim in further)
            counts = []
            for value in xs:
                if not value.is_floating_point() or value.numel() % features:
                    raise UnsupportedMeasurementError(reason + "the executed input's feature slots cannot be counted")
                counts.append(value.numel() // features * copies)
            if not executions or not counts or len(set(counts)) != 1:
                raise UnsupportedMeasurementError(reason + f"inconsistent executed counts {counts}")
            tied = name in graph.depth_tied
            distinct = _distinct_inputs(graph, x, values, executions, reason) if tied else 1
            streams = held.get(id(op), [])
            coincident = tied and len(streams) == 1 and id(op) in roles.init_coincident(graph, streams[0])
            total += counts[0] * distinct
            explained += counts[0] * (executions if first and coincident and distinct == 1 else distinct)
        if total != declared and explained == declared:
            uncounted.add(name)
        elif total != declared:
            raise ValueError(f"{name}: use-count: executed {total} outer-product terms per step; the derivation "
                             f"declares {declared}")
    return frozenset(uncounted)


def measure(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, *, seq: int = SEQ, batch: int = BATCH,
            base_lr: float = 1e-3, base_eps: float = BASE_EPS, base_betas: tuple[float, float] = DEFAULT_BETAS,
            seeds: int = 3, assumptions=None,
            init_independent_of=("depth",), derivation: Derivation | None = None, positions: Mono = ONE,
            gauge: Gauge = MultiplierFree(), edit_rules: Callable[[dict], dict] | None = None, step: int = 1,
            seed_offset: int = 0, init_law: InitLaw | str = InitLaw.GAUSSIAN):
    """Per ratio along ``axis``: every quantity at each seed (an RMS; a parameter gradient's mean square, `_POWER`).
    Returns (derivation, rules, {ratio: {(quantity, name): (value per seed, ...)}}, `Executed`).

    ``gauge``: how the derivation is rendered (`parameterize`). ``edit_rules``: maps the rendered rules to the ones run
    (e.g. one weight's init changed to test a rule against the derived one).

    ``positions``: how the number of positions executed grows with the axes (``seq`` at the base), e.g.
    ``Mono.of(seq=1)`` along a sequence-length axis; default fixed. Every graph input is drawn from its encoding
    (`_inputs`) and the loss is cross-entropy against uniform random classes of the loss input (`_classes`), averaged
    over the batch and positions; with several loss inputs (an auxiliary objective, `Graph.loss`), the sum of each
    one's (`_mean_loss`). ``step`` selects the optimizer update to measure: preceding updates use deterministic fresh
    batches, and the reported forward, gradients and delta use one fresh batch immediately before and after the
    selected update. ``init_law``: how the random parameters are drawn (`init_law`). ``base_eps``: as the module
    docstring's; ``base_betas``: the optimizer's (`param_groups`). Without a ``derivation`` it derives and runs the
    graph at the measurement's counts (`at_measurement`). The declared use count of every parameter whose rules rest
    on it (a first-step lift, a rank read off the counts: `counted_uses`) is checked against the recorded matrix
    inputs at every size and seed; mismatched or uncountable executed uses raise."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("measurement requires a positive integer selected step")
    kwargs = {} if assumptions is None else {"assumptions": assumptions}
    if derivation is None:
        graph = at_measurement(graph, base, base_depth, batch=batch, seq=seq)
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of, **kwargs)
    graph = d.graph             # what the derivation steps: the dead ops and the unstepped parameters do not execute
    first = optimizer if step == 1 and positions.get(axis) == 0 else None
    lifted = rank_one_lifts(d, axis, first) if first is not None else {}
    counted = counted_uses(d, optimizer, lifted)
    rules = parameterize(d, optimizer, gauge)
    if edit_rules is not None:
        rendered = frozenset(rules)         # before the edit: it may change ``rules`` in place
        rules = edit_rules(rules)
        if not isinstance(rules, dict):
            raise ValueError(f"edit_rules must return the rules dict, got {type(rules).__name__}")
        if rules.keys() != rendered:
            raise ValueError(f"edit_rules changed the rule keys: dropped {sorted(map(str, rendered - rules.keys()))}, "
                             f"added {sorted(map(str, rules.keys() - rendered))}")
    out, executed = {}, {}
    for ratio in ratios:
        shape = Shape(base, _ratios(axis, ratio), base_depth)
        T = executed[ratio] = _positions(seq, positions, shape.ratios)
        acc: dict[tuple[str, str], list[float]] = {}
        for seed in range(seed_offset, seed_offset + seeds):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape, init_law=init_law)
            single = len(graph.loss_inputs) == 1 and len(graph.loss_inputs[0].dims) == 1
            opt = EngineOptimizer(param_groups(model, base_lr, base_eps / seq, optimizer=optimizer,
                                               base_betas=base_betas))

            def batch_and_targets():
                inputs = _inputs(graph, shape, batch, T)
                targets = torch.randint(0, _classes(graph, shape), (batch, T)) if single else None
                return inputs, targets

            for _ in range(1, step):
                inputs, targets = batch_and_targets()
                opt.zero_grad()
                logits, _ = model(None, inputs=inputs)
                _mean_loss(graph, logits, targets, batch).backward()
                opt.step()

            inputs, targets = batch_and_targets()
            # the passes before and after the step reuse one top-k selection; the preceding updates do not
            with HeldSelection() as held:
                opt.zero_grad()
                masks = _rng_states()                   # the after-step forward redraws the same random ops (dropout)
                logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
                _mean_loss(graph, logits, targets, batch).backward()
                if uncounted := _verify_use_counts(graph, _expected_uses(counted, shape.ratios),
                                                   lambda t: [inputs[t.name]] if t.producer is None else rec[t.name],
                                                   lambda dim: shape.size(graph, dim.name), first=step == 1):
                    raise UnsupportedMeasurementError(
                        f"{', '.join(sorted(uncounted))}: use-count: fewer executed outer-product terms at the first "
                        "step than declared for every step, the layers' inputs coinciding at init "
                        "(`roles.init_coincident`); measure a later step")
                # the mean's batch x T, rescaling tensor gradients to the summed loss's
                count = batch * _loss_positions(graph.loss_inputs[0], logits[0], batch)
                for name, xs in rec.items():
                    acc.setdefault(("forward", name), []).append(_rms(xs))
                    if all(x.grad is not None for x in xs):
                        acc.setdefault(("grad", name), []).append(count * _rms([x.grad for x in xs], xs))
                layers: dict[str, list[float]] = {}     # a block parameter's mean square per layer, averaged per seed
                for key, p in model.params.items():
                    if p.grad is not None:
                        layers.setdefault(key.rsplit("__", 1)[0], []).append(p.grad.pow(2).mean().item())
                for name, ms in layers.items():
                    acc.setdefault(("param", name), []).append(float(np.mean(ms)))
                before = {n: [x.detach().clone() for x in xs] for n, xs in rec.items()}
                opt.step()
                _set_rng_states(masks)
                held.rewind()
                with torch.no_grad():
                    _, rec2 = model(None, record=True, inputs=inputs)
            for name, xs in rec2.items():
                # entries masked (-inf) before or after the step are left out of the change
                diffs = [torch.where(torch.isneginf(a) | torch.isneginf(b), float("-inf"), a - b)
                         for a, b in zip(xs, before[name])]
                acc.setdefault(("delta", name), []).append(_rms(diffs))
        out[ratio] = {k: tuple(v) for k, v in acc.items()}
    x = np.log(np.array(ratios, dtype=float))
    if positions.get(axis) != 0:   # the executed (rounded) positions, in units of the axis
        x = np.log(np.array([executed[r] for r in ratios], dtype=float)) / float(positions.get(axis))
    return d, rules, out, Executed(tuple(x), first)


@dataclass(frozen=True)
class Executed:
    """What `measure` ran: each ratio's log size fitted over (the executed positions' along a positions axis), and the
    executed optimizer where the update compared is the first at the derivation's use counts (None: a later one, or
    positions growing along the axis; `bounds.rank_one_lifts` reads each parameter's `ParamGeometry.uses`)."""
    x: tuple[float, ...]
    first_step: Optimizer | None


def conformance(graph, optimizer, axis: str, ratios=DEFAULT_RATIOS, base: dict | None = None,
                base_depth: dict | None = None, gradient_scale: GradientScale | str = GradientScale.TRAINING,
                step: int = 1, **kwargs) -> list[Check]:
    """Compare engine exponents with measured GraphModel slopes along one axis.

    Args:
        graph: Hand-built structural graph to execute.
        optimizer: Descriptor used for derivation and executed updates.
        axis: Scaling axis varied by ``ratios``.
        ratios: At least three scale ratios used for slope fitting.
        base: Base sizes for width-like dimensions.
        base_depth: Base sizes for depth axes.
        gradient_scale: Init-independent or training-correlated gradient assumption.
        step: The optimizer update measured (:func:`measure`'s); it selects the crossovers that bound it.
        **kwargs: CPU measurement options accepted by :func:`measure`.

    Returns:
        A check for every measured tensor and parameter quantity; one measured across a crossover of its derived
        exponent (`Derivation.crossed_along`, at the measured ``step``) is undetermined (`Check.undetermined`), not
        compared.

    Assumptions:
        Measurements execute :class:`torch_model.GraphModel`; comparison uses the
        graph's primitive rules and the explicitly selected gradient-scale assumption.

    Gradients are measured at init. ``gradient_scale="init"`` compares them with the engine's init-scale
    gradients (sums over independent terms, CLT), read off the shipped scales; the default "training" scale assumes
    training has correlated those sums, which a measurement at init cannot confirm. Stream starts are recorded
    literally, whereas onset models a typical layer including earlier residual updates: freezing the stream input
    can raise unexpected zero RMS for its delta (see ``expected_quantities``)."""
    d, rules, data, executed = measure(graph, optimizer, axis, ratios, base, base_depth or {}, step=step, **kwargs)
    return _checks(d.graph, d, rules, axis, ratios, data, gradient_scale, executed, step=step)


# A parameter gradient's seeds hold mean squares (its point is the RMS of their mean); every other quantity's an RMS.
_POWER = {"param": 2}


def seed_mean(quantity: str, values) -> float:
    """A measured quantity's value at one ratio over its seeds (`measure`): their mean RMS (a parameter gradient's: the
    RMS of their mean square)."""
    return float(np.mean(values)) ** (1 / _POWER.get(quantity, 1))


class Fit(NamedTuple):
    slope: float        # the seeds' mean slope
    se: float           # its standard error (n - 1 degrees of freedom: `Check.margin`)


def seed_slopes(x, seeds, power: int) -> np.ndarray:
    """Each seed's least-squares slope of log(value) / power over ``x`` (``seeds``: ratios x seeds; the seeds are paired
    across ratios, as `measure` draws them)."""
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return (w[:, None] * np.log(np.asarray(seeds, dtype=float))).sum(axis=0) / power


def fit(x, seeds, power: int) -> Fit:
    """The seeds' slopes' (`seed_slopes`) mean with its standard error. One seed gives the standard error NaN
    (`Check.margin` refuses it). A mean of logs, so Jensen-shifted from the log of the seeds' mean value (measured:
    findings_log 2026-11-05)."""
    slopes = seed_slopes(x, seeds, power)
    se = float(slopes.std(ddof=1) / math.sqrt(len(slopes))) if len(slopes) > 1 else math.nan
    return Fit(float(slopes.mean()), se)


def held_reading(d: Derivation) -> Derivation:
    """``d`` with every top-k selection held over the step (`Assumptions.held_selection`), as the measured step
    executes them (`HeldSelection`): the held evaluation's change rows (exponent, attainment, unsoundness, crossovers,
    streams, own part) and statements; its forward, gradient and parameter rows stay ``d``'s, since the steps before
    the measured one re-select freely."""
    # the flag is read only by a ranking rule's flip term (`route.FLIP`): without a route that can re-select, d is held
    if d.assumptions.held_selection or not any(map(reselects, d.graph.ops)):
        return d
    assumptions = replace(d.assumptions, held_selection=True)
    with scoped(zero_set(d)):
        held = evaluate_resolved(d.graph, d.scales, assumptions, d.evaluated_factors)
        free = evaluate_resolved(d.graph, d.scales, d.assumptions, d.evaluated_factors)
    dropped = set(free.stated) - set(held.stated)

    def changes(field: str) -> dict:
        """``d``'s rows of ``field``, its change rows' evaluated part replaced by the held evaluation's (what derive
        added beyond its evaluation, e.g. a rank reading's crossovers, kept)."""
        mine, base, theirs = (getattr(e, field) for e in (d, free, held))
        added = {k: tuple(x for x in v if x not in base.get(k, ())) for k, v in mine.items() if k[0] == "delta"}
        delta = {k: tuple(dict.fromkeys(theirs.get(k, ()) + added.get(k, ()))) for k in added.keys() | theirs.keys()}
        return {k: v for k, v in mine.items() if k[0] != "delta"} | {k: v for k, v in delta.items() if v}

    return replace(d, assumptions=assumptions, delta=held.delta, attained_delta=held.attained_delta,
                   unattained_delta=held.unattained_delta, own=held.own,
                   streams=held.streams, unsound=changes("unsound"), crossovers=changes("crossovers"),
                   stated=tuple(s for s in d.stated if s not in dropped)
                   + tuple(s for s in held.stated if s not in d.stated), reach={})


def _checks(graph, d, rules, axis, ratios, data, gradient_scale, executed: Executed, *, step: int) -> list[Check]:
    """Fit measurements (``data``: {ratio: {key: per-seed values}}) and compare them with a derivation (shared by both
    torch executors); each check carries the side on which the derivation's exponent is only a bound (`bounds`).
    ``step``: the last optimizer step the measured change covers (`Derivation.crossed_along`). The measured passes hold
    the measured step's top-k selections (`HeldSelection`), so the change rows are the derivation's `held_reading`; the
    gradient and parameter rows read ``d`` itself (the steps before re-select freely, the gradient pass is the first
    draw)."""
    keys = set(data[ratios[0]])
    for ratio in ratios:
        if set(data[ratio]) != keys:
            raise ValueError(f"quantities not measured at every ratio {tuple(ratios)} along {axis}: "
                             f"ratio {ratio}, missing {keys - set(data[ratio])}, extra {set(data[ratio]) - keys}")
    grads = d
    gradient_regimes = ()
    # the other reading keeps the derivation's `assumptions.propagation` fixed point (as solve.py, step_damping.py)
    if gradient_scale != d.assumptions.gradient_scale:
        with scoped(zero_set(d)):
            other = replace(d.assumptions, gradient_scale=GradientScale(gradient_scale))
            grads = evaluate_resolved(graph, d.scales, other, d.evaluated_factors)
            gradient_regimes = backward_regimes_at(graph, d.assumptions, d.scales, other.gradient_scale, d.params).flat
    d = held_reading(d)
    x = np.array(executed.x)
    structural_zero = _structural_zeros(graph)
    ray = {axis: Fraction(1)}
    unsound = {k: v for source, kinds in ((d, ("forward", "delta")), (grads, ("grad", "param")))
               for k, v in source.unsound_along(ray).items() if k[0] in kinds}
    crossed = d.crossed_along(axis, ratios, step=step, tolerance=SMALL_SIZES)
    one_sided = bounds(d, grads, axis, executed.first_step)
    checks = []
    for key in data[ratios[0]]:
        quantity, name = key
        seeds = [data[r][key] for r in ratios]
        if len({len(v) for v in seeds}) != 1:
            raise ValueError(f"{quantity} {name}: a different number of seeds at each ratio along {axis}")
        if not all(math.isfinite(y) and y >= 0 for v in seeds for y in v):
            raise UnsupportedMeasurementError(f"{quantity} {name}: non-finite or negative RMS {seeds} along {axis}")
        ys = [float(np.mean(v)) for v in seeds]
        if any(y == 0 for y in ys):
            # only a zero the engine predicts (`onset`: zero-initialised parameters) is left out, and only if it is
            # exactly zero at every ratio
            if all(y == 0 for y in ys) and structural_zero(quantity, name):
                continue
            raise ValueError(f"{quantity} {name}: unexpected zero RMS {ys} along {axis}")
        if any(y == 0 for v in seeds for y in v):
            raise UnsupportedMeasurementError(f"{quantity} {name}: a seed's RMS is zero, so it has no log-slope: "
                                              f"{seeds} along {axis}")
        f = fit(x, seeds, _POWER.get(quantity, 1))
        if quantity == "forward":
            producer = graph.tensors[name].producer if name in graph.tensors else None
            if producer is not None and producer.param is not None and producer.param.zero_init:
                continue        # by convention the engine reports a zero-init parameter's grown size
            m = d.forward.get(name)
        elif quantity == "grad":
            m = grads.grad.get(name)
        elif quantity == "delta":
            m = d.delta.get(name)
        else:
            r = grads.params.get(name)
            m = None if r is None else rules[name].multiplier + r.grad
        if m is None:
            raise ValueError(f"{quantity} {name}: the derivation has no exponent to compare with")
        if key in unsound:
            checks.append(Check(quantity, name, math.nan, f.slope, f.se, len(seeds[0]), undetermined=(
                f"its derived exponent rests on rule requirements violated along {axis}, so bounds nothing: "
                f"{[v.issue for v in unsound[key]]}")))
            continue
        if key in crossed:
            checks.append(Check(quantity, name, math.nan, f.slope, f.se, len(seeds[0]), undetermined=(
                f"measured across a crossover of its derived exponent, so it has none over ratios {tuple(ratios)}: "
                f"{'; '.join(map(str, crossed[key]))}")))
            continue
        engine = engine_slope(m, axis, ratios)
        bound, floor = one_sided.get(key), None
        if bound is not None and bound.floor is not None:
            floor = engine_slope(bound.floor, axis, ratios)
            if floor >= engine:
                bound, floor = None, None       # its attained part leads over these ratios: two-sided here
        stated = d.stated + (gradient_regimes if quantity in ("grad", "param") else ())
        checks.append(Check(quantity, name, engine, f.slope, f.se, len(seeds[0]), bound, floor,
                            stated=tuple(dict.fromkeys(stated))))
    return checks


def engine_slope(m, axis, ratios) -> float:
    """The engine's slope over the measured range (an envelope's slope can vary along the axis)."""
    return float(np.polyfit(np.log(np.array(ratios, dtype=float)),
                            [math.log(m.value(_ratios(axis, r))) for r in ratios], 1)[0])


class _ModuleRecorder(torch.fx.Interpreter):
    """Execute the user's FX graph, retaining every node's floating value (``values``) and other tensor (``ids``). Nodes
    at ``reference_positions`` execute their reference path (forward and backward; `fused_reference`), checked equal
    to the fused op in float64 at each pass, and their intermediates are retained under ``(node, role)``.
    ``keep_values``: every node's value stays in ``env`` (`rerun`)."""

    def __init__(self, model, inputs, stacks, reference_positions=frozenset(), keep_values=False):
        super().__init__(_symbolic_trace(model, inputs), garbage_collect_values=not keep_values)
        self.reference_positions = reference_positions
        self.values = {}
        self.ids = {}
        self.objectives = []        # nodes marked `objective`: auxiliary loss terms (the graph's loss inputs)
        self.returned = []          # the nodes the module returns
        self.positions = _node_positions(self.module, stacks)
        self.blocks = {prefix: [] for prefix in stacks}             # per stack, its blocks in execution order
        for node in self.module.graph.nodes:
            if (found := _block_of(node, stacks)) is not None and found[1] not in self.blocks[found[0]]:
                self.blocks[found[0]].append(found[1])
        self.stream_inputs = stream_inputs(self.module.graph.nodes, lambda n: _block_of(n, stacks))

    def rows(self, roles_at) -> tuple[int, int]:
        """(batch, positions) of the loss values (``roles_at``: a structural position's `Traced.loss_roles`); a
        pairwise input's positions are its queries."""
        rows = set()
        for name in self.returned + self.objectives:
            roles = roles_at.get(self.positions[name])
            x = self.values[name]
            if roles is None or len(roles) != x.dim():
                raise UnsupportedMeasurementError(f"{name}: no traced axis roles for its {x.dim()} axes (pairwise scores in a recorded "
                                 "executor order or with flattened keys, or a tuple / duplicate return)")
            rows.add(tuple(math.prod(size for size, r in zip(x.shape, roles) if r == role)
                           for role in ("batch", "pos")))
        if len(rows) != 1:
            raise UnsupportedMeasurementError(f"a mean loss over loss values of different (batch, positions) {sorted(rows)}: "
                                              "the count rescaling tensor gradients to the summed loss is ambiguous")
        return rows.pop()

    def loss(self, roles_at):
        """The mean loss (`_mean_loss`'s convention) over the batch and positions (`rows`) of the summed returned values
        plus every auxiliary objective's visible entries (O(1) sensitivity each, as the graph puts them among its loss
        inputs); a mask's -inf scores carry no loss."""
        batch, positions = self.rows(roles_at)
        total = (sum(self.values[name].sum() for name in self.returned)
                 + sum((x := self.values[name])[~torch.isneginf(x)].sum() for name in self.objectives))
        return total / (batch * positions)

    def stream_nodes(self, prefix: str) -> list[str]:
        """The node of the stream value entering each block of stack ``prefix``, in execution order."""
        blocks = self.blocks[prefix]
        nodes = [self.stream_inputs.get((prefix, block)) for block in blocks]
        if missing := [block for block, node in zip(blocks, nodes) if node is None or node.name not in self.values]:
            raise UnsupportedMeasurementError(f"stack {prefix!r}: no floating stream value is identified entering "
                                              f"blocks {missing}")
        return [node.name for node in nodes]

    def streams(self, prefix: str) -> list:
        """The stream value entering each block of stack ``prefix``, in execution order."""
        return [self.values[name] for name in self.stream_nodes(prefix)]

    def rerun(self, output: str, replaced: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Node ``output`` recomputed from the nodes ``replaced`` (name -> value): the nodes between them, and the
        parameter-only nodes those read, run again; every other node read is held at its recorded value, detached.
        Needs a recorder built with ``keep_values``."""
        graph = list(self.module.graph.nodes)
        reads_data, between, needed = set(), set(replaced), {output}
        for node in graph:
            inputs = {n.name for n in node.all_input_nodes}
            if node.op == "placeholder" or inputs & reads_data:
                reads_data.add(node.name)
            if inputs & between:
                between.add(node.name)
        for node in reversed(graph):
            if node.name in needed and node.name not in replaced:
                needed.update(n.name for n in node.all_input_nodes)
        recorded, self.env = self.env, {}
        try:
            for node in graph:
                if node.name not in needed:
                    continue
                if node.name in replaced:
                    self.env[node] = replaced[node.name]
                elif node.name in between or node.name not in reads_data:
                    self.env[node] = torch.fx.Interpreter.run_node(self, node)
                else:
                    held = recorded[node]
                    self.env[node] = held.detach() if isinstance(held, torch.Tensor) else held
            return self.env[next(node for node in graph if node.name == output)]
        finally:
            self.env = recorded

    def run_reference(self, node):
        run = REFERENCES[node.op, node.target].run
        args, kwargs = self.fetch_args_kwargs_from_env(node)
        self.check_reference(node, run, args, kwargs)
        value, internals = run(*args, **kwargs)
        for role, x in internals.items():
            if x.requires_grad:
                x.retain_grad()
            self.values[node.name, role] = x
        return value

    def check_reference(self, node, run, args, kwargs):
        """Check the reference equals the fused op in value and in one random-cotangent vector-Jacobian product, on
        float64 copies."""
        leaves = []

        def double(x):
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                leaves.append(x.detach().double().requires_grad_())
                return leaves[-1]
            return x

        args, kwargs = torch.utils._pytree.tree_map(double, (args, kwargs))
        with torch.enable_grad():
            fused = getattr(self, node.op)(node.target, args, kwargs)
            value = run(*args, **kwargs)[0]
            cotangent = torch.randn(fused.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
            fused_grads, grads = (torch.autograd.grad(out, leaves, cotangent.to(out.device), materialize_grads=True)
                                  for out in (fused, value))
        for what, got, want in [("value", value, fused), *(("vector-Jacobian product", g, f)
                                                           for g, f in zip(grads, fused_grads))]:
            torch.testing.assert_close(got, want, msg=lambda message, what=what: (
                f"{node.name}: the reference path's {what} differs from the fused op's: {message}"))

    def run_node(self, node):
        value = (self.run_reference(node) if self.positions[node.name] in self.reference_positions
                 else super().run_node(node))
        if node.target is objective:
            self.objectives.append(node.name)
        if node.op == "output":
            out = node.args[0]
            items = list(out) if isinstance(out, (tuple, list)) else [out]
            if not items or not all(isinstance(n, torch.fx.Node) and n.name in self.values for n in items):
                raise UnsupportedMeasurementError("the user's module must return a tensor or a sequence of tensors")
            self.returned = [n.name for n in items]
            return value
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if node in self.stream_inputs.values() and not value.requires_grad and torch.is_grad_enabled():
                value = value.detach().requires_grad_().clone()    # a stream's gradient is read where it enters
            if value.requires_grad:
                value.retain_grad()
            self.values[node.name] = value
        elif isinstance(value, torch.Tensor) and not value.is_complex():
            self.ids[node.name] = value
        return value


def _block_of(node, stacks):
    """(stack, block) of the repeated block FX ``node`` lies in, None outside every block (``stacks``:
    `Traced.stack_outside`)."""
    return next((member for path in node.meta.get("nn_module_stack", {})
                 if (member := stack_member(stacks, path)) is not None), None)


def _node_positions(gm, stacks):
    """Structural FX positions: outside-stack order, or order within each repeated block (``stacks``:
    `Traced.stack_outside`)."""
    positions, outside, block_counts, block_ops = {}, 0, {}, {}
    for node in gm.graph.nodes:
        found = _block_of(node, stacks)
        if found is None:
            positions[node.name] = ("outside", outside)
            outside += 1
        else:
            index = block_counts.get(found, 0)
            positions[node.name] = ("stack", found[0], index)
            block_counts[found] = index + 1
            target, head = str(node.target), child_path(*found) + "."
            if target.startswith(head):
                target = child_path(found[0], "*.") + target[len(head):]
            block_ops.setdefault(found, []).append((node.op, target))
    for prefix in stacks:
        blocks = [(block, ops) for (candidate, block), ops in block_ops.items() if candidate == prefix]
        if blocks and any(ops != blocks[0][1] for _, ops in blocks[1:]):
            summary = {block: [op for op, _ in ops] for block, ops in blocks}
            raise UnsupportedMeasurementError(f"stack {prefix!r}: blocks differ in node count or op sequence: {summary}")
    return positions


def _recorded_nodes(recorder, name, position) -> list[str]:
    """The FX nodes at one structural position, across every repeated block; at a stack's stream, the node entering
    each block."""
    if position[0] == "stream":
        return recorder.stream_nodes(position[1])
    selected = [node for node, candidate in recorder.positions.items() if candidate == position]
    if not selected:
        raise UnsupportedMeasurementError(f"{name}: traced tensor has no FX node at structural position {position}")
    return selected


def _recorded_values(recorder, name, position, role=None):
    """Floating values at one structural position, across every repeated block: the nodes' values, or with ``role``
    their reference path's intermediate of that role; at a stack's stream, the value entering each block."""
    selected = _recorded_nodes(recorder, name, position)
    if role is not None:
        if missing := [node for node in selected if (node, role) not in recorder.values]:
            raise UnsupportedMeasurementError(f"reference path for {missing[0]} produced no role {role}")
        return [recorder.values[node, role] for node in selected]
    non_tensors = [node for node in selected if node not in recorder.values]
    if non_tensors:
        raise UnsupportedMeasurementError(f"{name}: FX nodes {non_tensors} did not produce floating tensors")
    return [recorder.values[node] for node in selected]


def _structural_position(traced, base_positions, name):
    """(where engine tensor ``name`` is recorded, its role on its node's reference path or None): its stack's stream,
    or its traced FX node's structural position (``base_positions``: `_node_positions` of the base build)."""
    prefix = next((prefix for prefix in traced.stacks if stack_stream(prefix) == name), None)
    if prefix is not None and name in traced.graph.tensors:
        return ("stream", prefix), None
    node, role = traced.internal_nodes.get(name, (traced.tensor_nodes.get(name, traced.layout_nodes.get(name)), None))
    if node is None:
        raise UnsupportedMeasurementError(f"{name}: no traced FX node records it")
    if node not in base_positions:
        raise UnsupportedMeasurementError(f"{name}: traced FX node {node!r} is absent from the base build (a "
                                          "rewrite of the trace, e.g. a refolded convolution, renamed it)")
    return base_positions[node], role


def _initialised(model, example: Callable, traced, d: Derivation, rules, scale: Mapping[str, float], device,
                 init_law: InitLaw | str):
    """The user's ``model`` at ``scale`` initialised by ``rules`` with its multipliers set, and its example inputs."""
    set_multiplier_values({name: d.factors[name].value(traced.ratios(scale))
                           for name in traced.multiplier_names if name in d.graph.tensors})
    traced.init_(model, rules, scale, init_law=init_law)
    traced.apply_multipliers(model, rules, scale, d.factors)
    return model, tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in example(model))


def _module_measure(build: Callable, example: Callable, traced, d: Derivation, rules, optimizer, axis: str,
                    ratios, *, base_lr: float, base_eps: float, base_betas: tuple[float, float], seeds: int,
                    steps: int, device, stack_sizes: Mapping[str, int], first_seed: int = 0,
                    init_law: InitLaw | str = InitLaw.GAUSSIAN):
    """Measure one scaling axis on fresh instances of the user's module, the other stack axes at ``stack_sizes``:
    `measure`'s data and `Executed`."""
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed_scale = {name: value for name, value in traced.bases.items() if name not in traced.build_axes}

    def build_at(values):
        return build(**values) if traced.build_with_keywords else build(values["width"])

    base_model = build_at(base)
    base_positions = _node_positions(_symbolic_trace(base_model, example(base_model)), traced.stack_outside)
    streams = [stack_stream(prefix) for prefix in traced.stacks if stack_stream(prefix) in traced.graph.tensors]
    positions = {name: _structural_position(traced, base_positions, name)      # engine tensor -> (position, role)
                 for name in [*traced.layout_nodes, *traced.tensor_nodes, *traced.internal_nodes, *streams]
                 if name in d.graph.tensors}
    reference_positions = frozenset(position for position, role in positions.values() if role is not None)
    roles_at = {base_positions[node]: roles for node, roles in traced.loss_roles.items()}
    counted = counted_uses(d, optimizer, rank_one_lifts(d, axis, optimizer) if steps == 1 else {})
    eps = None                  # base_eps / T at the first ratio's build, then held (as `measure`'s base seq)
    out, rows = {}, set()
    previous_multipliers = dict(_MULTIPLIERS)
    try:
        for ratio in ratios:
            values = {name: value * (ratio if name == axis else 1) for name, value in base.items()}
            values.update({name: size for name, size in stack_sizes.items() if name != axis})
            values[axis] = round(values[axis])
            acc: dict[tuple[str, str], list[float]] = {}
            for seed in range(first_seed, first_seed + seeds):
                # every pass of this model reuses the first pass's top-k selections
                with HeldSelection() as held:
                    torch.manual_seed(seed)
                    scale = {**fixed_scale, **values}
                    model, inputs = _initialised(build_at(values).to(device), example, traced, d, rules, scale,
                                                 device, init_law)
                    traced.hold_modes(model.eval())
                    recorder = _ModuleRecorder(model, inputs, traced.stack_outside, reference_positions)
                    recorder.run(*inputs)
                    recorder.loss(roles_at).backward()
                    batch, T = recorder.rows(roles_at)
                    rows.add(batch * T)
                    eps = base_eps / T if eps is None else eps
                    recorded = {}
                    for name, (position, role) in positions.items():
                        xs = _recorded_values(recorder, name, position, role)
                        recorded[name] = xs
                        if ("forward", name) not in traced.unobservable:
                            acc.setdefault(("forward", name), []).append(_rms(xs))
                        if ("grad", name) not in traced.unobservable and all(x.grad is not None for x in xs):
                            acc.setdefault(("grad", name), []).append(batch * T * _rms([x.grad for x in xs], xs))
                    before = {name: [x.detach().clone() for x in xs] for name, xs in recorded.items()}
                    groups = traced.param_groups(model, rules, scale, base_lr, eps, optimizer=optimizer,
                                                 base_betas=base_betas)
                    opt = EngineOptimizer(groups)
                    held_fixed = {name: p.detach().clone() for name, p in model.named_parameters()
                                  if traced.engine_name(name) in d.unstepped}
                    for step in range(steps):
                        opt.zero_grad()
                        held.rewind()
                        traced.hold_modes(model.train())
                        stepper = _ModuleRecorder(model, inputs, traced.stack_outside, reference_positions)
                        stepper.run(*inputs)
                        stepper.loss(roles_at).backward()
                        if counted:
                            def input_values(t):
                                position, role = _structural_position(traced, base_positions, t.name)
                                return _recorded_values(stepper, t.name, position, role)

                            ratios_now = traced.ratios(scale)
                            # traced modules tie no depth (`trace`), so no use's inputs coincide at init
                            _verify_use_counts(d.graph, _expected_uses(counted, ratios_now), input_values,
                                               lambda dim: round(dim.base_size * dim.size.value(ratios_now)),
                                               first=False)
                        if step == 0:
                            layers: dict[str, list[float]] = {}     # per engine parameter, averaged per seed
                            for torch_name, p in model.named_parameters():
                                if p.grad is not None and traced.engine_name(torch_name) not in d.unstepped:
                                    layers.setdefault(traced.engine_name(torch_name), []).append(
                                        p.grad.pow(2).mean().item())
                            for name, ms in layers.items():
                                acc.setdefault(("param", name), []).append(float(np.mean(ms)))
                        opt.step()
                    changed = [name for name, p in model.named_parameters() if name in held_fixed
                               and not torch.equal(p, held_fixed[name])]
                    if changed:
                        raise ValueError(f"unstepped parameters {changed} moved: the optimizer groups must leave them "
                                         "out")
                    held.rewind()
                    traced.hold_modes(model.eval())
                    with torch.no_grad():
                        after = _ModuleRecorder(model, inputs, traced.stack_outside, reference_positions)
                        after.run(*inputs)
                    for name, (position, role) in positions.items():
                        xs = _recorded_values(after, name, position, role)
                        if len(xs) != len(before[name]):
                            raise ValueError(f"{name}: depth-stack recording changed across the optimizer step")
                        if ("delta", name) not in traced.unobservable:
                            change = _rms([_change(x, y) for x, y in zip(xs, before[name])])
                            acc.setdefault(("delta", name), []).append(change)
            out[ratio] = {key: tuple(v) for key, v in acc.items()}
    finally:
        _MULTIPLIERS.clear()
        _MULTIPLIERS.update(previous_multipliers)
    first = optimizer if steps == 1 and len(rows) == 1 else None
    return out, Executed(tuple(np.log(np.array(ratios, dtype=float))), first)


def module_conformance(build: Callable, example: Callable, traced, derivation: Derivation, rules: Mapping,
                       optimizer, ratios: Sequence[float] | Mapping[str, Sequence[float]] = DEFAULT_RATIOS, *,
                       base_lr: float = 1e-3, base_eps: float = BASE_EPS, base_betas: tuple[float, float] = DEFAULT_BETAS,
                       seeds: int = 3, first_seed: int = 0, steps: int = 1, device="cpu",
                       gradient_scale: GradientScale | str = GradientScale.TRAINING,
                       allow_unobservable: bool = False,
                       init_law: InitLaw | str = InitLaw.GAUSSIAN) -> ModuleConformance:
    """Measure forward, gradient, and update slopes across traced axes.

    ``ratios``: ratios of the trace's base size for every axis, or a mapping of the axes that differ (the rest use
    ``DEFAULT_RATIOS``); a stack needs at least 2 blocks (from a base depth of 1, e.g. ``STACK_RATIOS``), and sits
    at its smallest size while another axis is measured. The first block of any stack has no in-stack update upstream:
    an O(1/L) share of the block average.
    Probes run in eval mode; steps run in training mode; a module whose mode selects its traced function (BatchNorm's
    statistics) runs in its traced mode throughout (`Traced.hold_modes`). With multiple steps, delta is cumulative and
    comparison uses a one-step prediction. Top-k selections (keys, routes) are held fixed through the measured passes
    (`HeldSelection`). A fused op's internals (SDPA scores, a broadcast matmul operand) are measured on its
    reference path (`fused_reference`): the measured passes execute it, forward and backward, checked equal to the fused
    op in float64 at each pass (value and one random-cotangent vector-Jacobian product). Quantities neither an FX node
    nor a reference observes (``Traced.unobservable``: SDPA with dropout, nn.MultiheadAttention's scores) fail
    explicitly, or with ``allow_unobservable`` are listed in the result's ``unobservable``; any other missing quantity
    always fails. ``init_law``: how `Traced.init_` draws the random parameters. ``base_betas``: the executed steps'
    (`Traced.param_groups`). Seeds run from ``first_seed``.
    """
    if steps < 1:
        raise ValueError("module conformance requires at least one optimizer step")
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError("module conformance requires a positive integer seed count")
    axes = list(traced.build_axes)
    if not axes:
        raise ValueError("the trace has no scaling axes")
    if isinstance(ratios, Mapping) and set(ratios) - set(axes):
        raise ValueError(f"ratios for unknown axes {sorted(set(ratios) - set(axes))}; the trace's axes: {axes}")
    executed_sizes = {}
    for axis in axes:
        axis_ratios = ratios.get(axis, DEFAULT_RATIOS) if isinstance(ratios, Mapping) else ratios
        if len(axis_ratios) < 3:
            raise ValueError(f"{axis}: module conformance requires at least three size ratios")
        base_size = traced.bases[axis]
        sizes = [base_size * ratio for ratio in axis_ratios]
        if any(not math.isfinite(size) or size <= 0 for size in sizes):
            raise ValueError(f"{axis}: ratios produce non-finite or non-positive dimensions {sizes}")
        rounded = [round(size) for size in sizes]
        if any(not math.isclose(size, integer, rel_tol=1e-12, abs_tol=1e-12) for size, integer in zip(sizes, rounded)):
            raise ValueError(f"{axis}: ratios produce fractional dimensions {sizes}")
        # any discrete block sampling carries an O(1/L) within-block phase bias, so every block is averaged; but a
        # one-block stack has no in-stack update upstream of its first block, so its scale is not a layer's
        if axis in traced.stacks.values() and min(rounded) < 2:
            raise ValueError(f"{axis}: the smallest stack has {min(rounded)} block: a one-block stack has no in-stack "
                             f"update upstream of its first block; measure stacks from 2 blocks (ratios of the base "
                             f"size {base_size}, the smallest at least {2 / base_size:g})")
        executed_sizes[axis] = rounded
    stack_sizes = {axis: min(executed_sizes[axis]) for axis in set(traced.stacks.values()) & set(axes)}
    result = ModuleConformance()
    result.unstepped = dict(derivation.unstepped)
    for axis in axes:
        base_size = traced.bases[axis]
        executed_ratios = tuple(size / base_size for size in executed_sizes[axis])
        data, executed = _module_measure(build, example, traced, derivation, rules, optimizer, axis, executed_ratios,
                                         base_lr=base_lr, base_eps=base_eps, base_betas=base_betas, seeds=seeds,
                                         first_seed=first_seed, steps=steps, device=device, stack_sizes=stack_sizes,
                                         init_law=init_law)
        result[axis] = _checks(derivation.graph, derivation, rules, axis, executed_ratios, data, gradient_scale,
                               executed, step=steps)
        got, expected = measured(result[axis]), expected_quantities(derivation.graph)
        missing = expected - got
        hidden = missing & set(traced.unobservable)
        if missing - hidden or (hidden and not allow_unobservable):
            raise UnsupportedMeasurementError(f"{axis}: module measurement missing {sorted(missing)}")
        result.unobservable += [
            Unobservable(axis, quantity, name, derivation.graph.tensors[name].producer.kind,
                         traced.unobservable[quantity, name])
            for quantity, name in sorted(hidden)]
        if not result[axis]:
            raise ValueError(f"{axis}: module conformance produced no checks")
    return result


def expected_quantities(graph) -> set[tuple[str, str]]:
    """Measurable outputs and trainable parameter gradients, excluding first-step structural zeros.

    Autograd tracks an output only if a differentiable path connects it to a trainable parameter.
    Primitive backward-zero rules with nonzero inputs identify those paths without naming op kinds.
    ``tracks`` is forward requires_grad reachability from trainable parameters, distinct from onset's loss-side
    ``grad``.
    Stream starts stand for a typical layer in onset, but are recorded literally: a frozen stream input
    can therefore be expected to change yet have zero measured delta, making conformance fail loudly.
    """
    tracks = gradient_tracked(graph)
    outputs = [t for t in graph.tensors.values() if t.producer is not None]
    forward = {t.name for t in outputs if t.producer.param is None or not t.producer.param.zero_init}
    candidates = ({("forward", name) for name in forward}
                  | {("grad", t.name) for t in outputs if tracks[t.name]}
                  | {("delta", t.name) for t in outputs}
                  | {("param", name) for name, p in graph.params.items() if p.trainable})
    zero = _structural_zeros(graph)
    return {key for key in candidates if not zero(*key)}


def measured(checks: list[Check]) -> set[tuple[str, str]]:
    """The quantities represented by conformance checks."""
    return {(c.quantity, c.name) for c in checks}


def compare(graph, derivation: Derivation, axis: str, ratios, data, rules=None, *, step: int,
            first_step: Optimizer | None) -> list[Check]:
    """`_checks` for another executor's forward / grad / delta RMS ({ratio: {(quantity, name): [value per seed]}}) of
    the change through optimizer step ``step``, and parameter gradients given the rendered ``rules``, against the
    derivation at its own gradient scale; fitted over log ``ratios``. The data must come from passes holding the
    measured step's selections (`HeldSelection`), as `_checks` reads the change rows held. ``first_step``:
    the executed optimizer where the update compared is the first at the derivation's use counts (`Executed`)."""
    params = sorted(name for ratio in ratios for quantity, name in data[ratio] if quantity == "param")
    if params and rules is None:
        raise ValueError(f"compare: parameter rows {params} need the rules' multipliers; pass the rendered rules")
    executed = Executed(tuple(np.log(np.array(ratios, dtype=float))), first_step)
    return _checks(graph, derivation, rules, axis, ratios, data, derivation.assumptions.gradient_scale, executed,
                   step=step)


def _structural_zeros(graph):
    """Whether onset predicts a measurement identically zero at the first step."""
    o = onset(graph, strict=False)
    first = {"forward": lambda n: o.nonzero[n] != 0, "grad": lambda n: o.grad[n] != 1,
             "delta": lambda n: o.change[n] != 1, "param": lambda n: o.update[n] != 1}
    return lambda quantity, name: first[quantity](name)


def measure_noise_layers(model: GraphModel, inputs: dict, names=None,
                         pairs: int = 2) -> dict[str, list[tuple[float, float]]]:
    """Mask noise and signal of every recorded tensor, per layer (a block's tensors have one entry per layer, any other
    tensor one): ``{name: [(noise_rms, signal_rms), ...]}``.

    Signal: the RMS of the eval-mode (no dropout) forward at the model's current parameters. Noise: the RMS of the
    difference of two training-mode forwards (independent fresh masks) at the same parameters and inputs, divided by
    sqrt(2) (so it is the RMS of one forward's deviation from the other's mean if the two deviate independently),
    over ``pairs`` independent pairs (mean squares averaged). No gradients, no training; the model's training flag is
    restored. ``names``: restrict to these tensors. With no dropout op the noise is exactly 0 (the null)."""
    was_training = model.training
    try:
        with torch.no_grad():
            model.eval()
            _, rec = model(None, record=True, inputs=inputs)
            names = list(rec) if names is None else list(names)
            signal = {n: [_rms([x]) ** 2 for x in rec[n]] for n in names}
            model.train()
            noise = {n: [0.0] * len(rec[n]) for n in names}
            for _ in range(pairs):
                _, a = model(None, record=True, inputs=inputs)
                _, b = model(None, record=True, inputs=inputs)
                for n in names:
                    for layer, (x, y) in enumerate(zip(a[n], b[n])):
                        noise[n][layer] += _rms([x - y], [x]) ** 2 / 2 / pairs
    finally:
        model.train(was_training)
    return {n: [(math.sqrt(_finite_reading(v, f"{n}'s noise mean square")),
                 math.sqrt(_finite_reading(s, f"{n}'s signal mean square"))) for v, s in zip(noise[n], signal[n])]
            for n in names}


def measure_noise(model: GraphModel, inputs: dict, names=None, pairs: int = 2,
                  layers: str = "mean") -> dict[str, tuple[float, float]]:
    """`measure_noise_layers` reduced to one ``(noise_rms, signal_rms)`` per tensor. ``layers``: "mean" (the RMS over
    a block tensor's layers, as `measure` averages them) or "last" (the last layer's: for a residual stream, the final
    stream)."""
    out = {}
    for name, per_layer in measure_noise_layers(model, inputs, names, pairs).items():
        if layers == "last":
            out[name] = per_layer[-1]
        elif layers == "mean":
            out[name] = tuple(math.sqrt(np.mean([v[i] ** 2 for v in per_layer])) for i in (0, 1))
        else:
            raise ValueError(f"layers must be 'mean' or 'last', not {layers!r}")
    return out


# ----- checks of stated assumptions (`Stated.check`): each reads a `ShippedModel` or a `UserModule`, gives a `CheckReading`

@dataclass(frozen=True)
class CheckReading:
    """A check's reading of one assumption on one model: per site it covers (an op by its output, or a parameter by
    name), its margins, each seed's or one over the seeds (the assumption holds on the site where every margin is at
    least 1); ``unmeasured``: the sites it could not read (at some seed), and why; ``partial``: measured sites some of
    whose sampled rows it could not read, and why; ``failures``: where a refuted site fails, when the check says. Every
    site the check covers is in ``margins`` or ``unmeasured``; one given no margin is unmeasured. Read-only once
    built."""
    margins: Mapping[str, tuple[float, ...]]
    unmeasured: Mapping[str, str]
    partial: Mapping[str, str] = field(default_factory=dict)
    failures: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        empty = {name: "no observation" for name, found in self.margins.items() if not found}
        frozen = {"margins": {name: tuple(found) for name, found in self.margins.items() if found},
                  "unmeasured": {**self.unmeasured, **empty}, "partial": dict(self.partial),
                  "failures": dict(self.failures)}
        for name, value in frozen.items():
            object.__setattr__(self, name, MappingProxyType(value))

    @property
    def observations(self) -> int:
        """The margins read, over ops and seeds."""
        return sum(map(len, self.margins.values()))

    @property
    def refuted(self) -> tuple[str, ...]:
        return tuple(name for name, found in self.margins.items()
                     if any(not margin >= 1 for margin in found))       # a NaN margin refutes

    @property
    def confirmed(self) -> bool:
        """Some op measured, every op on every sampled row, none refuted: the assumption holds on this model."""
        return bool(self.margins) and not self.refuted and not self.unmeasured and not self.partial


class Use(NamedTuple):
    """One execution of an op in a `GradientPass`, in the executor's layout: its ``inputs`` (detached), the loss's
    gradient at its output (None: none reaches it); ``run``: inputs -> output with its parameter attached to its stored
    copies, all else held; ``w`` / ``ctx``: its used parameter (detached) and context, None on a module."""
    inputs: tuple
    grad: torch.Tensor | None
    run: Callable
    w: torch.Tensor | None = None
    ctx: object = None


@dataclass(frozen=True)
class GradientPass:
    """One seed's forward and mean-loss backward at the base build at init. ``uses``: per op asked for, its executions'
    `Use`s in order, or why none is read. ``stored``: per parameter asked for, its stored copies as (label, leaf), each
    ``.grad`` the loss's gradient over every use (None: none reached it), or why none is read. ``data``: the pass's
    graph inputs as drawn or given (whether two seeds read the same examples)."""
    uses: Mapping
    stored: Mapping
    data: tuple = ()

    def contribution(self, param: str, use: Use, cotangent: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Per stored copy of ``param``, the gradient ``use`` alone gives it (its inputs held) for its loss gradient,
        or ``cotangent`` in its place; zero on a copy it does not read. Over every use of ``param`` these sum to the
        copies' ``.grad`` wherever each of its uses is a recorded op execution."""
        leaves = [leaf for _, leaf in self.stored[param]]
        cotangent = use.grad if cotangent is None else cotangent
        if cotangent is None:
            raise ValueError(f"{param}: the use carries no loss gradient and no cotangent is given")
        with torch.enable_grad():
            grads = torch.autograd.grad(use.run(list(use.inputs)), leaves, cotangent, allow_unused=True)
        return [torch.zeros_like(leaf) if g is None else g for leaf, g in zip(leaves, grads)]


@dataclass(frozen=True)
class ShippedModel:
    """The shipped model (`GraphModel`) of ``derivation`` at its base build at init, on random batches of ``data``'s
    laws: each dim's declared ``base_size`` updated by ``base``, ``base_depth`` blocks (None: the graph's).
    ``data`` and ``init_law`` are the user's, which the derivation does not record: by default uniform tokens and
    targets (`DataLaw`) and Gaussian entries (the law the init claims are proved for). ``inputs_are_data``: the user
    declares the drawn inputs (standard normal dense entries, ids i.i.d. from ``data``) their data; otherwise a check
    reads only what does not depend on their law (`law_free`)."""
    derivation: Derivation
    optimizer: object
    base: Mapping[str, int] | None = None
    base_depth: Mapping[str, int] | None = None
    batch: int = BATCH
    seq: int = SEQ
    data: object = None
    init_law: InitLaw | str = InitLaw.GAUSSIAN
    inputs_are_data: bool = False
    training: TrainingScale | Mapping[str, TrainingScale] | None = None     # the user's rules' (`parameterize`'s)
    inputs_read = "drawn inputs (standard normal dense entries, ids i.i.d. from the data law)"     # named by a refutation

    def _base_build(self) -> tuple[dict, Mapping] | str:
        """(each dim's base size, each block's base depth), or why there is no base build."""
        graph = self.derivation.graph
        base = {d.name: d.base_size for d in graph.dims.values() if d.base_size is not None} | dict(self.base or {})
        base_depth = self.base_depth if self.base_depth is not None else graph.base_depths
        missing = [d for d in graph.dims if d not in base] + [s for s in roles.blocks(graph) if s not in base_depth]
        if missing:     # the build sizes every dim and block, not only the checked ops' own
            return f"no base build: no base size for {', '.join(missing)}"
        return base, base_depth

    def _built(self, seed: int) -> tuple[GraphModel, dict] | str:
        """The base model at ``seed`` and a batch of inputs, or why there is no base build."""
        build = self._base_build()
        if isinstance(build, str):
            return build
        base, base_depth = build
        independent = self.derivation.derived_with[0] if self.derivation.derived_with else ()
        return _model_and_inputs(self.derivation.graph, self.optimizer, base, {}, batch=self.batch, seq=self.seq,
                                 seed=seed, base_depth=base_depth, data=self.data, derivation=self.derivation,
                                 init_independent_of=independent, init_law=self.init_law)

    def _taped(self, seed: int, run, dtype: torch.dtype | None = None) -> tuple | str:
        """(the tape of ``run(model, inputs)`` at the base build at ``seed``, in ``dtype`` (None: float64): (op, layer,
        inputs, output) per execution, the model), or why there is none."""
        built = self._built(seed)
        if isinstance(built, str):
            return built
        model, inputs = built
        if dtype is not None:
            model, inputs = model.to(dtype), {name: x.to(dtype) for name, x in inputs.items()}
        model.tape = []
        try:
            run(model, inputs)
        except UnsupportedMeasurementError as error:   # an op the executor does not run
            return f"the shipped model does not execute: {error}"
        finally:
            tape, model.tape = model.tape, None
        return tape, model

    def executions(self, ops, seed: int) -> dict:
        """Per op of ``ops``: its executions at ``seed``, (inputs, used parameter, ctx) each, or why none is read."""
        def forward(model, inputs):
            with torch.no_grad():
                model(None, inputs=inputs)
        taped = self._taped(seed, forward)
        if isinstance(taped, str):
            return {op: taped for op in ops}
        tape, model = taped
        return {op: [(xs, None if op.param is None else model.used_parameter(op, layer), model.ctx)
                     for found, layer, xs, _ in tape if found is op] for op in ops}

    def gradients(self, ops, params, seed: int, dtype: torch.dtype | None = None) -> GradientPass:
        """The `GradientPass` at ``seed`` (in ``dtype``; None: float64), on random targets from ``data``: a use runs
        `GraphModel.execute`; a parameter's stored copies are the model's, one per layer (one for a depth-tied one)."""
        graph, drawn = self.derivation.graph, {}

        def run(model, inputs):
            drawn.update(inputs)
            _record_pass(graph, model, inputs, batch=self.batch, seq=self.seq, data=self.data)
        taped = self._taped(seed, run, dtype)
        if isinstance(taped, str):
            return GradientPass({op: taped for op in ops}, {name: taped for name in params})
        tape, model = taped
        uses = {op: [Use(tuple(x.detach() for x in xs), out.grad, partial(model.execute, op, layer=layer),
                         None if op.param is None else model.used_parameter(op, layer).detach(), model.ctx)
                     for found, layer, xs, out in tape if found is op] for op in ops}
        return GradientPass(uses, {name: [(key, p) for key, p in model.params.items()
                                          if key.rsplit("__", 1)[0] == name] for name in params},
                            tuple(drawn[name] for name in sorted(drawn)))

    def undeclared(self, op) -> str | None:
        """Why ``op``'s inputs as executed are no evidence about the user's data (`law_free`); None: they are."""
        return None if self.inputs_are_data else law_free(self.derivation.graph, op)

    def surrogate(self) -> str | None:
        """Why the loss a `GradientPass` backpropagates is not the user's; None: it is (the cross-entropy on targets
        from ``data``)."""
        return None

    def predicted_rms(self, seq: int, batch: int) -> dict:
        """`GraphModel.predicted_rms` at the base build (read after `executions` found one)."""
        base, base_depth = self._base_build()
        d = self.derivation
        model = GraphModel(d.graph, d, parameterize(d, self.optimizer), Shape(base, _ratios_of({}), base_depth),
                           init_law=self.init_law)
        return model.predicted_rms(seq, batch=batch)

    def assumes(self) -> dict[str, tuple[Stated, ...]]:
        """Each stepped parameter's batch / duration assumptions under ``training`` (`sde.parameter_schedules`, at the
        groups' `DEFAULT_BETAS`); none without it."""
        if self.training is None:
            return {}
        return {name: s.assumes for name, s in
                parameter_schedules(self.derivation, self.optimizer, self.training, base_betas=DEFAULT_BETAS).items()}

    def minibatch_gradients(self, seed: int, batches: int, eps: float) -> tuple[list[dict], dict] | str:
        """The optimizer's param groups (`torch_model.param_groups`, base lr 1, ``eps``, `DEFAULT_BETAS`) of the base
        model at ``seed`` and, per group name, ``batches`` independent minibatch gradients of its parameter at init
        (stacked), or why none is read: inputs whose law the user has not declared (`law_free` on the loss inputs)."""
        graph = self.derivation.graph
        if why := next(filter(None, (self.undeclared(t.producer) for t in graph.loss_inputs)), None):
            return why
        built = self._built(seed)
        if isinstance(built, str):
            return built
        model, _ = built
        groups = param_groups(model, 1.0, eps, optimizer=self.optimizer, base_betas=DEFAULT_BETAS)
        params = [group["params"][0] for group in groups]
        drawn = []
        for _ in range(batches):
            logits, _ = model(None, inputs=_draw_inputs(model, self.batch, self.seq, self.data))
            targets = _draw_targets(self.data, self.batch, self.seq, logits[0].shape[-1])
            loss = _mean_loss(graph, logits, targets, self.batch)
            drawn.append(torch.autograd.grad(loss, params, allow_unused=True))
        return groups, {group["name"]: None if found[0] is None else torch.stack(found)
                        for group, found in zip(groups, zip(*drawn))}


@dataclass(frozen=True)
class UserModule:
    """The user's module at the trace's base build, initialised by ``rules`` (a fresh instance per seed), on its own
    example inputs: an op's tensors are read at the FX nodes the trace maps them to (`module_conformance`'s), each
    permuted into the executor's layout (`Traced.executed_layouts`); no used parameter or ctx is read (None). A tracing
    example is no data law: ``inputs_are_data`` as `ShippedModel`'s. ``optimizer``: the descriptor ``rules`` were
    derived for, which the checks that execute its steps (`minibatch_gradients`) need."""
    build: Callable
    example: Callable
    traced: object
    derivation: Derivation
    rules: Mapping
    optimizer: object = None
    device: str = "cpu"
    init_law: InitLaw | str = InitLaw.GAUSSIAN
    inputs_are_data: bool = False
    inputs_read = "the module's example inputs"

    undeclared = ShippedModel.undeclared

    def surrogate(self) -> str | None:
        """Why the loss a `GradientPass` backpropagates (`_ModuleRecorder.loss`: the returned values' mean) is not the
        user's: a returned value with feature axes (logits, not a loss) or none located; None: it is."""
        if found := [node for node, roles in self.traced.loss_roles.items() if "feat" in roles]:
            return f"the module returns {found[0]} with feature axes: the backward reads a surrogate, not its loss"
        return None if self.traced.loss_roles else "no returned value is located: the backward reads no loss"

    def predicted_rms(self, seq: int, batch: int) -> dict:
        """`GraphModel.predicted_rms` of the traced graph at the trace's base build (`Traced.engine_model`); for a
        tensor computed from a parameter the module keeps at its own init (`Traced.kept_init`), why it predicts none."""
        model = self.traced.engine_model(dict(self.traced.bases), self.rules, self.derivation, self.init_law)
        found = model.predicted_rms(seq, batch=batch)
        kept, graph = self.traced.kept_init(), self.traced.graph
        for name in found if kept else ():
            producer = graph.tensors[name].producer
            upstream = () if producer is None else _executed_upstream(graph, producer)
            if read := [o.param.name for o in upstream if o.param is not None and o.param.name in kept]:
                found[name] = f"{read[0]}: {kept[read[0]]}"
        return found

    def assumes(self) -> dict[str, tuple[Stated, ...]]:
        """As `ShippedModel.assumes`: each stepped parameter's, from ``rules``."""
        return {name: rule.assumes for name, rule in self.rules.items() if rule.lr is not None}

    def minibatch_gradients(self, seed: int, batches: int, eps: float) -> tuple[list[dict], dict] | str:
        """As `ShippedModel.minibatch_gradients` for the module in float64 in its traced modes (`Traced.hold_modes`),
        its groups from `Traced.param_groups` named ``<engine parameter>__<k>``; the ``batches`` batches are the user's
        own ``example`` draws under the seed's RNG, the loss the trace's mean loss over their returned values
        (`_ModuleRecorder.loss`, its O(1) sensitivity per output, not the shipped model's random-target loss). Or why
        none is read: no ``optimizer``, inputs whose law is not declared, no traced roles for the loss."""
        if self.optimizer is None:
            return "no optimizer declared on the module: its groups' transforms are the optimizer's"
        if why := next(filter(None, (self.undeclared(t.producer) for t in self.derivation.graph.loss_inputs)), None):
            return why
        roles_at = {self._base_positions[node]: roles for node, roles in self.traced.loss_roles.items()}
        scale = dict(self.traced.bases)
        previous_multipliers = dict(_MULTIPLIERS)
        try:
            torch.manual_seed(seed)
            model, _ = _initialised(self._build().double().to(self.device), self.example, self.traced,
                                    self.derivation, self.rules, scale, self.device, self.init_law)
            self.traced.hold_modes(model.train())
            groups = self.traced.param_groups(model, self.rules, scale, 1.0, eps, optimizer=self.optimizer,
                                              base_betas=DEFAULT_BETAS)
            counts: dict[str, int] = {}
            for group in groups:
                name = self.traced.engine_name(group["name"])
                group["name"] = f"{name}__{counts.get(name, 0)}"
                counts[name] = counts.get(name, 0) + 1
            params = [group["params"][0] for group in groups]
            drawn = []
            for _ in range(batches):
                inputs = tuple(x.to(self.device, torch.float64 if x.is_floating_point() else x.dtype)
                               if isinstance(x, torch.Tensor) else x for x in self.example(model))
                recorder = _ModuleRecorder(model, inputs, self.traced.stack_outside)
                recorder.run(*inputs)
                try:
                    loss = recorder.loss(roles_at)
                except (NotImplementedError, ValueError) as error:
                    return str(error)
                drawn.append(torch.autograd.grad(loss, params, allow_unused=True))
        finally:
            _MULTIPLIERS.clear()
            _MULTIPLIERS.update(previous_multipliers)
        return groups, {group["name"]: None if found[0] is None else torch.stack(found)
                        for group, found in zip(groups, zip(*drawn))}

    def _build(self):
        base = {name: self.traced.bases[name] for name in self.traced.build_axes}
        return self.build(**base) if self.traced.build_with_keywords else self.build(base["width"])

    @cached_property
    def _base_positions(self) -> dict:
        model = self._build()
        return _node_positions(_symbolic_trace(model, self.example(model)), self.traced.stack_outside)

    def _located(self, tensors) -> list | str:
        """Per tensor of ``tensors``: (its structural position, its executed layout), or why one is not located; an id
        input (`Traced.integer_inputs`): ("ids", its FX node's position), None."""
        found = []
        for t in tensors:
            if (node := self.traced.integer_inputs.get(t.name)) is not None:
                if node not in self._base_positions:
                    return f"{t.name}: its ids' FX node {node!r} is absent from the base build"
                found.append((("ids", self._base_positions[node]), None))
                continue
            try:
                position, role = _structural_position(self.traced, self._base_positions, t.name)
            except UnsupportedMeasurementError as error:
                return str(error)
            if role is not None:
                return (f"{t.name}: an intermediate ({role}) of a fused node's reference path, not a tensor the "
                        "module records")
            layout = self.traced.executed_layouts.get(t.name)
            if layout is None:
                return f"{t.name}: no recorded layout maps its module tensor to the executed one"
            found.append((position, layout))
        return found

    def _recorded(self, seed: int, backward: bool, dtype: torch.dtype | None = None):
        """(a fresh instance at ``seed`` run on its example, cast to ``dtype`` (None: as built), its recorder, the
        marker multipliers it ran with); with ``backward`` the mean loss's backward has run (`_ModuleRecorder.loss`;
        why not, where its loss is not located) and every node keeps its value (`_ModuleRecorder.rerun`)."""
        with _held_multipliers():
            torch.manual_seed(seed)
            model, inputs = _initialised(self._build().to(self.device), self.example, self.traced, self.derivation,
                                         self.rules, dict(self.traced.bases), self.device, self.init_law)
            if dtype is not None:
                model = model.to(dtype)
                inputs = tuple(x.to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point() else x
                               for x in inputs)
            multipliers = dict(_MULTIPLIERS)
            self.traced.hold_modes(model.eval())
            recorder = _ModuleRecorder(model, inputs, self.traced.stack_outside, keep_values=backward)
            with torch.set_grad_enabled(backward):
                recorder.run(*inputs)
            if backward:
                roles_at = {self._base_positions[node]: roles for node, roles in self.traced.loss_roles.items()}
                try:
                    loss = recorder.loss(roles_at)
                except (ValueError, NotImplementedError) as error:
                    return f"no loss located on the module: {error}"
                loss.backward()
        return model, recorder, multipliers

    @staticmethod
    def _nodes(recorder, tensors, found) -> list[tuple[str, ...]] | str:
        """Per execution, the FX node of each of ``tensors`` (``found``: their `_located`; an id input's: the node
        holding its ids), or why they are not read."""
        try:
            nodes = [[n for n, at in recorder.positions.items() if at == position[1] and n in recorder.ids]
                     if layout is None else _recorded_nodes(recorder, t.name, position)
                     for t, (position, layout) in zip(tensors, found)]
        except UnsupportedMeasurementError as error:
            return str(error)
        if unread := [t.name for t, names in zip(tensors, nodes) if not names]:
            return f"{unread[0]}: no integer FX node at its position recorded its ids"
        dense = [(t, names, layout) for t, names, (_, layout) in zip(tensors, nodes, found) if layout is not None]
        if missing := [n for _, names, _ in dense for n in names if n not in recorder.values]:
            raise ValueError(f"FX nodes {missing} did not produce floating tensors")
        if ranked := [t.name for t, names, layout in dense
                      if any(recorder.values[n].dim() != len(layout) for n in names)]:
            return f"{ranked[0]}: a module tensor's rank differs from its recorded layout's"
        if len({len(names) for names in nodes}) > 1:
            counts = ", ".join(f"{t.name} {len(names)}" for t, names in zip(tensors, nodes))
            return f"its tensors are recorded at different numbers of executions ({counts})"
        return list(zip(*nodes))

    def _value(self, recorder, t, node: str, layout) -> torch.Tensor:
        """Tensor ``t`` as executed from FX ``node``: its value in the executor's layout, or an id input's encoding
        (`torch_ops.ENCODINGS`) of the ids it holds."""
        if layout is not None:
            return _executed(recorder.values[node], layout)
        from .torch_ops import ENCODINGS
        return ENCODINGS[t.encoding].build(recorder.ids[node].long(), self.traced.base_sizes[t.dims[0].name])

    def executions(self, ops, seed: int) -> dict:
        """As `ShippedModel.executions`."""
        located = {op: self._located(op.inputs) for op in ops}
        _, recorder, _ = self._recorded(seed, backward=False)
        out = {}
        for op, found in located.items():
            nodes = found if isinstance(found, str) else self._nodes(recorder, op.inputs, found)
            out[op] = nodes if isinstance(nodes, str) else [
                (tuple(self._value(recorder, t, n, layout) for t, n, (_, layout) in zip(op.inputs, names, found)),
                 None, None) for names in nodes]
        return out

    def gradients(self, ops, params, seed: int, dtype: torch.dtype | None = None) -> GradientPass:
        """The `GradientPass` at ``seed`` (in ``dtype``; None: as built) on the module's mean loss over its returned
        values (`_ModuleRecorder.loss`): a use reruns the FX nodes from its inputs' to its output's
        (`_ModuleRecorder.rerun`); a parameter's stored copies are the module's parameters the trace maps to it
        (`Traced.engine_name`), one per block in a stack."""
        located = {op: self._located((*op.inputs, op.output)) for op in ops}
        recorded = self._recorded(seed, backward=True, dtype=dtype)
        if isinstance(recorded, str):
            return GradientPass({op: recorded for op in ops}, {name: recorded for name in params})
        model, recorder, multipliers = recorded
        uses = {}
        for op, found in located.items():
            nodes = found if isinstance(found, str) else self._nodes(recorder, (*op.inputs, op.output), found)
            if isinstance(nodes, str):
                uses[op] = nodes
                continue
            layouts = [layout for _, layout in found]
            uses[op] = [Use(tuple(self._value(recorder, t, n, layout).detach()
                                  for t, n, layout in zip(op.inputs, names, layouts)),
                            None if (g := recorder.values[names[-1]].grad) is None else _executed(g, layouts[-1]),
                            partial(_rerun, recorder, multipliers, names, layouts)) for names in nodes]
        stored = {name: [(n, p) for n, p in model.named_parameters() if self.traced.engine_name(n) == name]
                  or "no module parameter maps to it" for name in params}
        placeholders = [n.name for n in recorder.module.graph.nodes if n.op == "placeholder"]
        return GradientPass(uses, stored, tuple(recorder.values.get(n, recorder.ids.get(n)) for n in placeholders))


def _executed(x: torch.Tensor, layout: tuple[int, ...]) -> torch.Tensor:
    """A module tensor permuted into the executor's layout (``layout``: each torch axis's executed axis)."""
    return x.permute(sorted(range(len(layout)), key=layout.__getitem__))


@contextmanager
def _held_multipliers(values: Mapping | None = None):
    """Within it the marker multipliers are ``values`` (None: as they are); restored on leaving."""
    previous = dict(_MULTIPLIERS)
    if values is not None:
        _MULTIPLIERS.clear()
        _MULTIPLIERS.update(values)
    try:
        yield
    finally:
        _MULTIPLIERS.clear()
        _MULTIPLIERS.update(previous)


def _rerun(recorder, multipliers, names, layouts, xs) -> torch.Tensor:
    """A module use's output (node ``names[-1]``) rerun from inputs ``xs`` at nodes ``names[:-1]``, in the executor's
    layout (``layouts``); an id input's ids (layout None) are held."""
    replaced = {n: x.permute(layout) for n, x, layout in zip(names, xs, layouts) if layout is not None}
    with _held_multipliers(multipliers):
        return _executed(recorder.rerun(names[-1], replaced), layouts[-1])


def _executed_upstream(graph, op) -> list:
    """``op`` and the ops its inputs are computed from at any executed block: a repeated block's ops count upstream of
    the stream it writes (`roles.blocks`), so of whatever reads that stream or the block's tensors."""
    from .graph import Graph
    found = {id(o): o for o in (op, *Graph.upstream_ops(tuple(op.inputs)))}
    pending = list(roles.blocks(graph).values())
    while reached := [b for b in pending if id(b.stream) in {id(t) for o in found.values() for t in o.inputs}
                      or any(id(o) in found for o in b.ops)]:
        for block in reached:
            pending.remove(block)
            inputs = tuple(t for o in block.ops for t in o.inputs)
            found |= {id(o): o for o in (*block.ops, *Graph.upstream_ops(inputs))}
    return list(found.values())


def law_free(graph, op) -> str | None:
    """None where ``op``'s inputs at init depend on one graph input at most, ids each selecting its own position's rows
    (``op`` and every op upstream at any executed block position-wise: `PositionMap.rows`) or a position index; else
    why a drawn law decides them: a dense input, several inputs (ids, position indices: their joint law), or an op
    mixing positions of ids."""
    from .torch_ops import ENCODINGS
    upstream = _executed_upstream(graph, op)
    leaves = {t.name: ENCODINGS[t.encoding] for o in upstream for t in o.inputs if t.producer is None}
    if dense := sorted(name for name, enc in leaves.items() if enc.build is None):
        return f"reads dense input {', '.join(dense)}, whose law is not declared"
    if len(leaves) > 1:
        return f"reads inputs {', '.join(sorted(leaves))} together, whose joint law is not declared"
    ids = [name for name, enc in leaves.items() if enc.from_ids]
    if ids and (mixing := [o.output.name for o in upstream if of(o).position_map(o).rows is None]):
        return f"{', '.join(mixing)} mixes positions of ids {ids[0]}, whose joint law is not declared"
    return None


def _smallest_ratio(op, executions) -> tuple[float, int, int] | str:
    """(the smallest ratio of a read row's normalising moment to its epsilon over ``executions`` of ``op``, inf for a
    zero epsilon; the rows sampled; those not read: a moment at most the statistic's rounding floor, exactly zero for
    an uncentred one), or why there is none (a non-finite epsilon). A non-finite moment raises."""
    ratios, rows, zero = [], 0, 0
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
        read = moment > floor
        rows += moment.numel()
        zero += int((~read).sum())
        if read.any():
            ratios.append(math.inf if eps == 0 else (moment[read].min() / eps).item())
    if not ratios:
        return "no row with a moment above its rounding floor executed"
    return min(ratios), rows, zero


def norm_eps_dominance(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.NORM_EPS_DOMINANCE` checked at init: per op stating it, each seed's smallest ratio of a sampled
    row's normalising moment to its epsilon (`_smallest_ratio`; the claim's eps <= ms holds at 1); an op whose
    sampled rows include zero ones (data-dependent: not the claim's) is partial; one whose inputs as executed are no
    evidence about the user's data (`model.undeclared`) is unmeasured. It validates; it sets no coefficient."""
    d = model.derivation
    stating = [op for op in d.graph.ops if NORM_EPS_DOMINANCE in of(op).stated(op, d.assumptions)]
    unmeasured = {op.output.name: why for op in stating if (why := model.undeclared(op)) is not None}
    ops = [op for op in stating if op.output.name not in unmeasured]
    margins: dict[str, list[float]] = {op.output.name: [] for op in ops}
    zero_rows = {op.output.name: [0, 0] for op in ops}
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        try:
            executed = model.executions(ops, seed)
        except UnsupportedMeasurementError as error:
            executed = {op: str(error) for op in ops}
        if unread := [op.output.name for op in ops if op not in executed]:
            raise ValueError(f"{type(model).__name__}.executions returned nothing for {', '.join(unread)}")
        for op in ops:
            found = executed[op]
            reading = found if isinstance(found, str) else _smallest_ratio(op, found)
            if isinstance(reading, str):
                unmeasured.setdefault(op.output.name, reading)
            else:
                ratio, rows, zero = reading
                margins[op.output.name].append(ratio)
                zero_rows[op.output.name][0] += zero
                zero_rows[op.output.name][1] += rows
    partial = {name: f"{zero} of {rows} sampled rows have a zero moment (at most its rounding floor)"
               for name, (zero, rows) in zero_rows.items() if zero}
    return CheckReading({name: tuple(found) for name, found in margins.items() if found}, unmeasured, partial)


norm_eps_dominance.checks = CHECKS[norm_eps_dominance.__name__]


FD_STEP = 1e-6              # `susceptibility`'s central-difference step, relative to each noise draw's Frobenius norm
CHUNK = 1 << 18             # `_paired`'s largest vmapped batch, in matrix entries
DEGENERATE = math.sqrt(torch.finfo(torch.float64).eps)   # a unit-scale probe this short has no direction: dropped
RITZ_TOL = 1e-3             # `_ritz`: a least Ritz pair converges at a residual this far below the largest |Ritz value|
AUTOGRAD_AGREEMENT = 1e-4   # the operator's least Ritz value against its finite difference, relative to max |value|
SPIKE_QUANTILE = 2.0234     # `_fitted`: the Tracy-Widom (beta = 1) 99% quantile of a white Wishart's top eigenvalue
RAY_FLOOR = 1e-4            # `Law.ray`: the floor's rms share of the spikes' below which the ray limit stands alone
DAMPING_RISK = (0.1, 2.0)   # eps_0 where J's sign is least stable (P82 referee): flagged, never gated
RESIDUAL_FLOOR = 1e-6       # `_fitted`: each entry's residual variance at least this share of their mean
PROOF_BOUND = ("tr Sigma <= n tr(Sigma-hat) / chi^2_n(level) at Gaussian batches, the one-direction law's bound; its "
               "extremality over weighted sums of chi^2_n is unproved, checked numerically for two weights at n in "
               "3..63")
FITTED_LAW = ("the fitted law F F^T + diag(r): the batches' spikes, the rest independent across entries at its "
              "per-entry residual variances (estimates with batches - 1 degrees of freedom)")
RADIAL_NODES = 16           # `Law.draws`: Gauss-Laguerre nodes of the ray estimator's radius
DIVIDED = 1e-4              # `_divided`: below this separation a divided difference is the mean of f' (Gauss-Legendre)
NUMERICAL = ("numerical: Lanczos on a pilot average, its error the split halves, not certified (P93's certificate "
             "concludes at no affordable sample count: referee P91-P93)")
HELD_SECOND_MOMENT = (
    "its running second moment held at its running mean over the law's draws (bias-corrected), the momentum read at "
    "its stationary filter's law: at zero mean d E[v] / d mu = 0, so J = E d_m S(m, v); v's fluctuation and the "
    "current gradient's (1 - beta2) share in it are neglected (an approximation that shrinks with beta2's window)")


class Susceptibility(NamedTuple):
    """One probe direction H's mean susceptibility q = <J H, H> / |H|^2 and its standard error, both times the noise's
    Frobenius RMS sqrt(tr Sigma) (J scales as the inverse noise for a 0-homogeneous step): scale-free numbers."""
    probe: str
    q: float
    se: float

    @property
    def z(self) -> float:
        return self.q / self.se


class Law(NamedTuple):
    """A centred Gaussian law of one matrix's noise, vec G = F w + sqrt(r) o z (w, z standard; vec row-major), Sigma =
    F F^T + diag(r): ``spikes`` F (entries x k) and the ``floor`` r, each entry's variance off them (a float: the same
    for every entry). ``ray``: read by the ray estimator G = r F w (w uniform on S^(k-1), r ~ chi_k), the floor
    dropped: pathwise DS has infinite variance at k = 2, eps = 0 (P93 (16), (19), refereed)."""
    spikes: torch.Tensor
    floor: torch.Tensor | float = 0.0
    ray: bool = False

    @property
    def residual(self) -> torch.Tensor:
        """r, per entry."""
        return torch.as_tensor(self.floor, dtype=self.spikes.dtype).expand(len(self.spikes))

    @property
    def rms(self) -> float:
        """sqrt(tr Sigma)."""
        return math.sqrt(self.spikes.square().sum().item() + self.residual.sum().item())

    @property
    def participation(self) -> float:
        """tr(Sigma)^2 / tr(Sigma^2)."""
        r = self.residual
        square = ((self.spikes.T @ self.spikes).square().sum() + 2 * (r * self.spikes.square().sum(1)).sum()
                  + r.square().sum())
        return self.rms ** 4 / square.item()

    @property
    def basis(self) -> torch.Tensor:
        """Orthonormal columns spanning F's."""
        return torch.linalg.qr(self.spikes).Q if self.spikes.shape[1] else self.spikes

    @property
    def diagonal(self) -> torch.Tensor:
        """diag Sigma = sum_k F_k^2 + r."""
        return self.spikes.square().sum(1) + self.residual

    def columns(self):
        """Columns C_i with sum_i C_i C_i^T = Sigma (F's, then sqrt(r_i) e_i), lazily, and their count."""
        entries, root = len(self.spikes), self.residual.sqrt()
        unit = torch.eye(1, entries, dtype=self.spikes.dtype)
        floor = (root[i] * unit.roll(i, 1)[0] for i in range(entries) if root[i] > 0)
        return (*self.spikes.T, *floor), self.spikes.shape[1] + int((root > 0).sum())

    def draws(self, count: int, shape, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """``count`` independent draws, each a weighted set of points (count, nodes, *shape) with weights (nodes,):
        one point of the law; or the ray estimator's radii r_i of F w at weights e_k1 c_i r_i, c_i the Gauss-Laguerre
        weights of chi_k's density over r (alpha = (k - 3) / 2 in u = r^2 / 2), e_k1 = E[1 / chi_k], so that
        E_r[DS(r X)] = e_k1 sum_i c_i r_i DS(r_i X), exact where r DS(r X) is constant in r (eps = 0)."""
        k = self.spikes.shape[1]
        w = torch.randn(count, k, generator=generator, dtype=self.spikes.dtype)
        if self.ray:
            u, c = special.roots_genlaguerre(RADIAL_NODES, (k - 3) / 2)
            radius = torch.from_numpy(np.sqrt(2 * u))
            inverse = math.exp(math.lgamma((k - 1) / 2) - math.lgamma(k / 2)) / math.sqrt(2)
            directions = (w / w.norm(dim=1, keepdim=True)) @ self.spikes.T
            points = radius[None, :, None] * directions[:, None]
            return points.view(count, RADIAL_NODES, *shape), torch.from_numpy(inverse * c / c.sum()) * radius
        g = w @ self.spikes.T
        if (self.residual > 0).any():
            g = g + self.residual.sqrt() * torch.randn(count, len(self.spikes), generator=generator, dtype=g.dtype)
        return g.view(count, 1, *shape), torch.ones(1, dtype=g.dtype)


def _edge(samples: int, dimensions: int) -> float:
    """A white Wishart's (``samples`` in ``dimensions``) top eigenvalue's `SPIKE_QUANTILE` point over ``samples``:
    (mu + q sigma) / n, mu = (sqrt(n - 1) + sqrt(p))^2, sigma = (sqrt(n - 1) + sqrt(p)) (1 / sqrt(n - 1) +
    1 / sqrt(p))^(1/3) (Johnstone 2001)."""
    root = math.sqrt(samples - 1) + math.sqrt(dimensions)
    spread = root * (1 / math.sqrt(samples - 1) + 1 / math.sqrt(dimensions)) ** (1 / 3)
    return (root ** 2 + SPIKE_QUANTILE * spread) / samples


def _fitted(factor: torch.Tensor, dof: int) -> Law:
    """The law the check reads, fitted to the sample covariance factor F-hat (``dof`` degrees of freedom; the
    minibatches' rank-dof surrogate is not the law): its eigen-directions above the floor's noise edge as spikes F,
    and on each entry the residual variance diag(Sigma-hat - F F^T) (``dof`` degrees of freedom, so the low-variance
    entries an indefinite J may rest on are kept), at least `RESIDUAL_FLOOR` of its mean so the law is full rank. Edge:
    a spike takes one of the dof sample dimensions, so with k of them the rest is read as a white Wishart of dof - k
    samples in entries - k dimensions at its mean variance lambda = (tr - tr F F^T) / (entries - k), its eigenvalues
    over lambda below `_edge`; k is iterated to a fixed point. It assumes the rest independent across entries at
    those variances (`FITTED_LAW`): the batches resolve no correlation below the edge. Ray-read where k >= 2 and the
    floor's rms is at most `RAY_FLOOR` of the spikes' (at 1e-2 the ray limit is 6.4 rms off, at 1e-4 0.16: P92 (3.1),
    refereed)."""
    entries = len(factor)
    u, s, _ = torch.linalg.svd(factor, full_matrices=False)
    eig, total = s.square(), s.square().sum().item()
    k, seen = 0, set()
    while k not in seen:
        seen.add(k)
        floor = max(total - eig[:k].sum().item(), 0.0) / (entries - k) if k < entries else 0.0
        if not floor or dof - k < 2:
            break
        k = int((eig > _edge(dof - k, entries - k) * floor).sum())
    spikes = u[:, :k] * s[:k]
    residual = (factor.square().sum(1) - spikes.square().sum(1)).clamp_min(0)
    residual = residual.clamp_min(RESIDUAL_FLOOR * residual.mean().item()) if residual.sum() > 0 else residual
    ray = k >= 2 and math.sqrt(residual.sum().item()) <= RAY_FLOOR * spikes.norm().item()
    return Law(spikes, residual, ray)


STEIN_CUTOFF = 6.0          # `per_entry`: its scores truncated at |Z| <= this many standard deviations


class Kronecker(NamedTuple):
    """An independent-entry law in rotated bases, G = U (sd o Z) V^T with Z standard: K-FAC Sigma = A (x) C has U, V
    A's and C's eigenbases and sd^2 = a c^T (identities: independent entries). ``estimated``: fitted to the batches
    (`_kronecker`); the certificate does not carry the factors' estimation error."""
    sd: torch.Tensor
    rows: torch.Tensor | None = None
    cols: torch.Tensor | None = None
    estimated: bool = False

    @property
    def rms(self) -> float:
        return self.sd.square().sum().sqrt().item()

    def rotate(self, x: torch.Tensor, back: bool = False) -> torch.Tensor:
        """U x V^T (``back``: U^T x V)."""
        rows, cols = (self.rows if self.rows is not None else torch.eye(len(self.sd), dtype=x.dtype),
                      self.cols if self.cols is not None else torch.eye(self.sd.shape[1], dtype=x.dtype))
        return rows.T @ x @ cols if back else rows @ x @ cols.T


class PerEntry(NamedTuple):
    """`per_entry`'s reading of one matrix: the least diagonal j_ij times the law's rms and its entry, the margin
    min_ij j_ij / r_ij (at least 1: every entry certified positive; at most -1: one refuted; NaN on estimated
    factors, which certify nothing), its draws, whether its factors were estimated and the factor ``scale`` its
    declared law was rescaled by to the batches' trace."""
    least: float
    entry: tuple[int, int]
    margin: float
    draws: int
    estimated: bool
    scale: float = 1.0


def per_entry(step: Callable, bound: float, law: Kronecker, *, draws: int, generator: torch.Generator,
              error_rate: float = ERROR_RATE) -> PerEntry:
    """P116 (28)'s per-entry check (referee round 2: `kfac_cert.py`) of a bi-orthogonally equivariant step S
    (`Transform.singular_value_rules`) under an independent-entry law in rotated bases: sign flips of the rotated rows
    and columns keep the law and commute with S, so J is diagonal there (P116 (8)) and its least eigenvalue is the
    least j_ij = E[Z_ij S'_ij] / sd_ij (Stein; S' = U^T S(G) V), all mn of them from one evaluation of S per draw.
    Scores truncated at |Z| <= `STEIN_CUTOFF` = T: bias at most M sqrt(2 / pi) e^(-T^2 / 2) / sd_ij for |S'_ij| <= M
    = ``bound`` (the map's operator bound); radius r_ij the empirical Bernstein bound (Maurer-Pontil) on the scores'
    sample variance V_ij and range b_ij = 2 M T / sd_ij, sqrt(2 V_ij l / N) + 7 b_ij l / (3 (N - 1)) + bias, l =
    log(2 mn / ``error_rate``): every entry within its radius at once with probability 1 - ``error_rate``. A check,
    never an assumption: K-FAC laws can be negative. Cost: ``draws`` evaluations of S, no Lanczos."""
    shape = law.sd.shape
    total, squares, done = torch.zeros(shape, dtype=law.sd.dtype), torch.zeros(shape, dtype=law.sd.dtype), 0
    batched = torch.func.vmap(step)
    while done < draws:
        z = torch.randn(min(max(1, CHUNK // law.sd.numel()), draws - done), *shape, generator=generator,
                        dtype=law.sd.dtype)
        scores = z * (z.abs() <= STEIN_CUTOFF) * law.rotate(batched(law.rotate(law.sd * z)), back=True) / law.sd
        total, squares, done = total + scores.sum(0), squares + scores.square().sum(0), done + len(z)
    mean = total / draws
    variance = (squares / draws - mean.square()).clamp_min(0) * draws / (draws - 1)
    level = math.log(2 * law.sd.numel() / error_rate)
    bias = bound * math.sqrt(2 / math.pi) * math.exp(-STEIN_CUTOFF ** 2 / 2) / law.sd
    radius = (2 * variance * level / draws).sqrt() + 7 * 2 * bound * STEIN_CUTOFF / law.sd * level / (3 * (draws - 1)) \
        + bias
    least = int(mean.argmin())
    return PerEntry(mean.flatten()[least].item() * law.rms, divmod(least, shape[1]), (mean / radius).min().item(),
                    draws, law.estimated)


def _variance_band(dof: int, entries: int, error_rate: float = ERROR_RATE) -> tuple[float, float]:
    """The factors [chi^2_dof(a) / dof, chi^2_dof(1 - a) / dof], a = ``error_rate`` / (2 ``entries``): under Gaussian
    batches every entry's sample variance over its true one lies within them at once with probability 1 -
    ``error_rate`` (two-sided, union over the entries). It is the per-entry tests' power: a law off by less is not
    told from the batches."""
    tail = error_rate / (2 * entries)
    return stats.chi2.ppf(tail, dof) / dof, stats.chi2.isf(tail, dof) / dof


def _rejected(law: Kronecker, factor: torch.Tensor, dof: int, error_rate: float = ERROR_RATE) -> str | None:
    """Why the batches (sample covariance factor ``factor``, ``dof`` degrees of freedom) reject ``law``: some entry's
    sample variance over the law's (diag of U (sd^2) V^T squared, row-major) outside `_variance_band` at
    ``error_rate``; None: they do not."""
    rows = law.rows if law.rows is not None else torch.eye(len(law.sd), dtype=law.sd.dtype)
    cols = law.cols if law.cols is not None else torch.eye(law.sd.shape[1], dtype=law.sd.dtype)
    implied = rows.square() @ law.sd.square() @ cols.square().T
    ratio = factor.square().sum(1) / implied.flatten()
    low, high = _variance_band(dof, len(ratio), error_rate)
    if not ((ratio >= low) & (ratio <= high)).all():
        worst = int((ratio.log().abs()).argmax())
        return (f"the batches reject its law: entry {divmod(worst, law.sd.shape[1])} has sample variance "
                f"{ratio[worst].item():.3g} times the law's, outside [{low:.2f}, {high:.2f}] (Gaussian, {dof} degrees "
                "of freedom, every entry)")
    return None


def _kronecker(factor: torch.Tensor, dof: int, shape) -> Kronecker | None:
    """The batches' law as K-FAC, where they do not reject it: the nearest Kronecker product s A (x) C (unit A, C;
    Van Loan-Pitsianis, by alternating A ~ sum_b G_b C G_b^T, C ~ sum_b G_b^T A G_b over the factor's columns G_b)
    of the sample covariance, kept where its residual |Sigma-hat - s A (x) C|_F^2 is within the sample covariance's
    own error under that K-FAC law, E |Sigma-hat - Sigma|_F^2 = ((tr Sigma)^2 + tr Sigma^2) / dof (Gaussian), with a
    three-standard-deviation allowance (1 + 3 sqrt(2 / dof), a heuristic chi-square spread), and where every entry's
    implied variance passes `_rejected`. Weak where the batches are few against the entries (variances resolved only
    within `_variance_band`): a reading on it reports, never certifies."""
    columns = factor.T.reshape(-1, *shape)
    a, c = torch.eye(shape[0], dtype=factor.dtype), torch.eye(shape[1], dtype=factor.dtype)
    for _ in range(50):
        c = (columns.transpose(-2, -1) @ a @ columns).sum(0)
        c = c / c.norm()
        a = (columns @ c @ columns.transpose(-2, -1)).sum(0)
        scale, a = a.norm().item(), a / a.norm()
    residual = (factor.T @ factor).square().sum().item() - scale ** 2
    trace, square = scale * a.trace().item() * c.trace().item(), scale ** 2
    if residual > (trace ** 2 + square) / dof * (1 + 3 * math.sqrt(2 / dof)):
        return None
    (row_values, rows), (col_values, cols) = torch.linalg.eigh(a), torch.linalg.eigh(c)
    variance = (scale * row_values[:, None] * col_values[None]).clamp_min(DEGENERATE * scale * row_values.max()
                                                                         * col_values.max())
    law = Kronecker(variance.sqrt(), rows, cols, estimated=True)
    return None if _rejected(law, factor, dof) else law


def _paired(fn: Callable, points: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """fn(R, h) for every direction h (stacked first) and point R, vmapped in batches of at most `CHUNK` entries:
    (directions, points, *fn's shape)."""
    batched = torch.func.vmap(fn)
    pairs = torch.arange(len(directions) * len(points))
    found = [batched(points[i % len(points)], directions[i // len(points)])
             for i in pairs.split(max(1, CHUNK // points[0].numel()))]
    return torch.cat(found).view(len(directions), len(points), *found[0].shape[1:])


def _difference(step: Callable) -> Callable:
    """(R, h) -> <S(R + t h) - S(R - t h), h> / 2t, t = `FD_STEP` |R|."""
    def quotient(r, h):
        t = FD_STEP * r.norm()
        return ((step(r + t * h) - step(r - t * h)) * h).sum() / (2 * t)
    return quotient


def _symmetric(step: Callable) -> Callable:
    """(R, h) -> sym DS(R) h, half the sum of a jvp and a vjp through ``step``."""
    return lambda r, h: (torch.func.jvp(step, (r,), (h,))[1] + torch.func.vjp(step, r)[1](h)[0]) / 2


def _divided(f: Callable, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """f[x, y] = (f(x) - f(y)) / (x - y); within `DIVIDED` the mean of f' over [y, x] (8-node Gauss-Legendre, f' by a
    complex step: f a real-analytic numpy map)."""
    x, y = np.broadcast_arrays(x, y)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    inside = (x + y)[..., None] / 2 + (x - y)[..., None] / 2 * nodes
    mean = np.imag(f(inside + 1e-30j)) / 1e-30 @ weights / 2
    close = np.abs(x - y) <= DIVIDED
    return np.where(close, mean, (f(x) - f(y)) / np.where(close, 1.0, x - y))


def _one_svd(f: Callable, eps: float, scale: float, points: torch.Tensor) -> Callable:
    """rows (D, *shape) -> (D, points, *shape): sym DS(G) H at each point G of S(G) = Phi(scale G), Phi(X) =
    U f(t) V^T with t = s / (|X|_F + eps), from one SVD per point (P93 Thms 1-2, refereed): sym DPhi(X) H = (T H -
    (v <u, H> + u <v, H>) / 2) / (|X|_F + eps), u = X / |X|_F, v = T X / (|X|_F + eps), T H = U (D_s o sym H' + D_a o
    skew H') V^T + (I - U U^T) H V diag(f[t, 0]) V^T, H' = U^T H V, D_s = f[t_i, t_j], D_a = f[t_i, -t_j]
    (`_divided`)."""
    wide = points.shape[-2] < points.shape[-1]
    x = scale * (points.transpose(-2, -1) if wide else points)
    norm = x.flatten(1).norm(dim=1)[:, None, None]
    total = norm + eps
    u, t, vh = torch.linalg.svd(x / total, full_matrices=False)
    tables = [(_divided(f, p[:, None], p[None]), _divided(f, p[:, None], -p[None]), _divided(f, p, 0 * p))
              for p in t.numpy()]
    sym, skew, ratio = (torch.from_numpy(np.stack(table)) for table in zip(*tables))
    v = vh.transpose(-2, -1)

    def spectral(h):
        inner = u.transpose(-2, -1) @ h @ v
        rest = h @ v - u @ (u.transpose(-2, -1) @ (h @ v))
        return u @ (sym * (inner + inner.transpose(-2, -1)) / 2 + skew * (inner - inner.transpose(-2, -1)) / 2) @ vh \
            + (rest * ratio[:, None]) @ vh

    along, image = x / norm, spectral(x / total)

    def apply(rows):
        out = []
        for chunk in rows.split(max(1, CHUNK // points[0].numel() // len(points))):
            h = (chunk.transpose(-2, -1) if wide else chunk)[:, None]
            found = scale * (spectral(h) - (image * (along * h).sum((-2, -1), keepdim=True)
                                            + along * (image * h).sum((-2, -1), keepdim=True)) / 2) / total
            out.append(found.transpose(-2, -1) if wide else found)
        return torch.cat(out)
    return apply


def susceptibility(step: Callable, law: Law, probes: Mapping[str, torch.Tensor], *, draws: int,
                   generator: torch.Generator) -> list[Susceptibility]:
    """Each probe's `Susceptibility` for the map ``step`` of one matrix under ``law``: the mean over ``draws``
    independent draws (`Law.draws`) of their weighted <S(R + tH) - S(R - tH), H> / (2t |H|^2), t = `FD_STEP` |R|,
    with common random numbers across sides and probes; the SE is the draws' (a CLT reading). Drawn in blocks of at
    most 64 `CHUNK` entries, so a large matrix's draws are never all held at once."""
    directions = torch.stack([h / h.norm() for h in probes.values()])
    found = []
    for count in torch.arange(draws).split(max(1, 64 * CHUNK // directions[0].numel())):
        points, weights = law.draws(len(count), directions.shape[1:], generator)
        quotients = _paired(_difference(step), points.flatten(0, 1), directions).view(len(directions), len(count), -1)
        found.append(quotients @ weights * law.rms)
    quotients = torch.cat(found, 1)
    return [Susceptibility(name, q.mean().item(), q.std().item() / math.sqrt(draws))
            for name, q in zip(probes, quotients)]


class Ritz(NamedTuple):
    """`_ritz`'s search: Ritz values (ascending) and vectors (rows, unit), the largest residual |A y - theta y| of its
    least pairs, the directions its Krylov space spans and whether that residual is below `RITZ_TOL` max |theta|."""
    values: torch.Tensor
    vectors: torch.Tensor
    residual: float
    spanned: int
    converged: bool


def _orthonormal(block: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Orthonormal rows spanning ``block``'s unit rows with ``basis``'s span removed (twice); degenerate ones dropped."""
    block = block / block.norm(dim=1, keepdim=True).clamp_min(torch.finfo(block.dtype).tiny)
    for _ in range(2):
        block = block - (block @ basis.T) @ basis
    u, s, _ = torch.linalg.svd(block.T, full_matrices=False)
    return u[:, s > DEGENERATE].T


def _ritz(apply: Callable, start: torch.Tensor, project: Callable, budget: int, count: int) -> Ritz:
    """Block Lanczos (Rayleigh-Ritz, full reorthogonalisation) for the ``count`` least eigenpairs of the symmetric map
    ``apply`` (on rows, vec row-major) restricted to ``project``'s image (an orthogonal projector): from ``start``,
    each block the last one's image, until those Ritz pairs converge, the space is invariant, or ``budget`` directions
    are applied."""
    basis = start.new_zeros(0, start.shape[1])
    images = basis
    block = _orthonormal(project(start), basis)
    while True:
        block = block[:budget - len(basis)]
        image = project(apply(block))
        basis, images = torch.cat([basis, block]), torch.cat([images, image])
        compressed = basis @ images.T
        values, vectors = torch.linalg.eigh((compressed + compressed.T) / 2)
        least = vectors[:, :count].T
        residual = (least @ images - values[:count, None] * (least @ basis)).norm(dim=1).max().item()
        converged = residual <= RITZ_TOL * values.abs().max().item()
        block = _orthonormal(image, basis)
        if converged or not len(block) or len(basis) >= budget:
            return Ritz(values, vectors.T @ basis, residual, len(basis), converged or not len(block))


def _space(weight: torch.Tensor, group: dict) -> tuple[Callable, int]:
    """The orthogonal projector (on rows, vec row-major) onto the directions ``group``'s step moves ``weight`` along
    (tangent to its sphere where it keeps one), and their dimension."""
    if not group["sphere"]:
        return (lambda h: h), weight.numel()
    dims = (1 if group["side"] == "in" else 0,) if group["per"] == "row" else (0, 1)
    tangent = torch.func.vmap(lambda h: (h - weight * (h * weight).sum(dims, keepdim=True)
                                         / (weight * weight).sum(dims, keepdim=True)).flatten())
    return (lambda rows: tangent(rows.view(-1, *weight.shape))), weight.numel() - weight.sum(dims, keepdim=True).numel()


def _state_noise(group: dict, betas) -> tuple[float, float]:
    """(sigma, c): ``group``'s executed filtered state is sigma G under its betas' stationary filter on white gradient
    noise G (sigma^2 its `Filter.power_sum`(2)), and c g at a fresh state's first step at ``betas`` (its leading tap);
    each over the bias correction where the transform divides by its filter's partial sum (`dc_gain`; h_0)."""
    transform = group["transform"]
    stationary = transform.momentum_filter(group["betas"])
    sigma = math.sqrt(stationary.power_sum(2))
    if transform.bias_corrected:
        return sigma / stationary.dc_gain, 1.0
    return sigma, transform.momentum_filter(betas)(0)


def executed_step(optimizer: EngineOptimizer, group: dict, weight: torch.Tensor, law: Law) -> Callable | str:
    """The map from one (rows, cols) gradient noise draw G of ``weight`` to ``group``'s executed update direction
    (`EngineOptimizer._direction`: its transform, then its sphere's normalisation) at its stationary filtered state
    sigma G (`_state_noise`), or why it is not the step's readout of the filtered momentum. A linear filter's state is
    c mu + sigma G, so its susceptibility is c / sigma times J at eps / sigma (P82, refereed, Thm 13): this map's J has
    that sign. It is read from a fresh state at gradient (sigma / c) G, c the fresh state's tap. With a running second
    moment: its statistics held at their running means over ``law`` (`HELD_SECOND_MOMENT`): where they are sums of
    single entries' squares (`Transform.moment_of_squares`) one step at beta2 = 0 on sqrt(diag Sigma) (`Law.diagonal`),
    else the running mean over `Law.columns`; the momentum read by betas (0, 1); checked to carry nothing from one step's
    gradient to the next."""
    if group["constraint"] is not None or group["step"] == ManifoldStep.TANGENT.value:
        return f"its {group['constraint'] or 'tangent'} step's executed map is not read"
    radius = optimizer._norms(weight, group["per"], group["side"]) if group["sphere"] else None
    rest = group["betas"][2:]
    held_second = group["transform"].keeps_second_moment
    try:
        sigma, c = _state_noise(group, (0.0, 1.0, *rest) if held_second else group["betas"])
    except UnsupportedMeasurementError as error:
        return str(error)
    scale = sigma / c
    if not held_second:
        return lambda g: optimizer._direction(group, {"t": 1, "radius": radius}, scale * g, weight)
    held = {"t": 0, "radius": radius}
    if group["transform"].moment_of_squares:      # sums of single entries' squares: diag Sigma is all they hold
        held["t"] = 1
        optimizer._direction(group | {"betas": (0.0, 0.0, *rest)}, held, law.diagonal.sqrt().view(weight.shape),
                             weight)
    else:
        columns, count = law.columns()
        for i, column in enumerate(columns, 1):      # sum_i C_i C_i^T: the law's moments
            held["t"] = i
            optimizer._direction(group | {"betas": (0.0, 1 - 1 / i, *rest)}, held,
                                 math.sqrt(count) * column.view(weight.shape), weight)
    reading = group | {"betas": (0.0, 1.0, *rest)}

    def read(g, state):
        state["t"] = held["t"] + 1
        return optimizer._direction(reading, state, scale * g, weight)

    # a copy of the held state lifted to g's vmap / autograd level, so the transform may update it in place
    step = lambda g: read(g, {k: v + 0 * g.sum() if torch.is_tensor(v) else v for k, v in held.items()})
    first, second = (torch.randn(weight.shape, generator=torch.Generator().manual_seed(i), dtype=weight.dtype)
                     for i in range(2))
    carried = {k: v.clone() if torch.is_tensor(v) else v for k, v in held.items()}
    read(first, carried)
    if not torch.equal(read(second, carried), step(second)):
        return (f"transform {group['transform']}: betas (0, 1) do not hold its state (a step carries its gradient to the "
                "next), so its second moment is not held at its running mean")
    return step


def _operator(group: dict, step: Callable) -> tuple[Callable, Callable | None]:
    """(points -> rows -> sym DS at each point, the declared singular-value rules where it reads them): P93's one-SVD
    operator (`_one_svd`) where ``group``'s executed step is exactly its transform's U f(s / (|G|_F + eps)) V^T
    (`Transform.singular_value_rules`, no sphere), autograd through ``step`` otherwise (`_symmetric`)."""
    rules = group["transform"].singular_value_rules()
    if rules is None or group["sphere"]:
        return (lambda points: lambda rows: _paired(_symmetric(step), points, rows)), None
    sigma = _state_noise(group, group["betas"])[0]
    return (lambda points: _one_svd(rules.singular_value_map, group["eps"], sigma, points)), rules


class Spectrum(NamedTuple):
    """`mean_susceptibility`'s least eigenpair of sym J on one matrix (`NUMERICAL`): Lanczos on its pilot average under
    the fitted law (``law``: how it was read), the least Ritz value and its vector's Rayleigh quotients on each half of
    the draws (their spread its error), all times the law's rms, and the vector (``witness``, a matrix: the probe
    "least 1")."""
    matrix: str
    law: str
    least: float
    halves: tuple[float, float]
    witness: torch.Tensor


def _searched(step: Callable, operator: Callable, law: Law, probes: dict, shape, project: Callable, dim: int, *,
              least: int, pilot: int, iterations: int, generator: torch.Generator
              ) -> tuple[dict, list[str], tuple[float, tuple[float, float], torch.Tensor]]:
    """`mean_susceptibility`'s probes of one matrix: ``probes`` and the ``least`` Ritz vectors of `_ritz` (at most
    ``iterations`` directions, started from the probes) on the pilot average of sym DS (``operator``) over ``pilot``
    draws of ``law`` (common across iterations); with why the search does not cover the space (empty: its least Ritz
    pairs converged with a positive least value) and its least value, halves and vector (`Spectrum`). Raises
    `UnsupportedMeasurementError` where the operator does not differentiate the executed step: an autograd error, or a
    least Ritz value off its finite difference on the same draws."""
    points, weights = law.draws(pilot, shape, generator)
    flat = points.flatten(0, 1)
    count = max(least, 1)
    try:
        at = operator(flat)

        def per_draw(rows):
            found = at(rows.view(-1, *shape)).reshape(len(rows), pilot, len(weights), -1)
            return found.transpose(-2, -1) @ weights
        search = _ritz(lambda rows: per_draw(rows).mean(1), torch.stack([h.flatten() for h in probes.values()]),
                       project, iterations, count)
    except RuntimeError as error:
        raise UnsupportedMeasurementError(f"its executed step is not differentiable by autograd ({error})") from error
    scale = search.values.abs().max().item()
    witness = search.vectors[0]
    difference = (_paired(_difference(step), flat, witness.view(1, *shape)).view(pilot, -1) @ weights).mean().item()
    if not abs(difference - search.values[0].item()) <= AUTOGRAD_AGREEMENT * scale:
        raise UnsupportedMeasurementError(
            f"its operator's least Ritz value {search.values[0].item():.4g} is not its finite difference "
            f"{difference:.4g}: the operator does not differentiate its executed step")
    quotients = per_draw(witness[None])[0] @ witness
    halves = tuple(half.mean().item() * law.rms for half in quotients.chunk(2))
    probes |= {f"least {i + 1}": v.view(shape) for i, v in enumerate(search.vectors[:least])}
    unchecked = []
    if not search.converged:
        unchecked.append(f"least Ritz pairs unconverged (residual {search.residual:.1e}, largest |value| {scale:.1e}); "
                         f"unchecked: {dim - search.spanned} of {dim} directions")
    elif not search.values[0] > 0:
        unchecked.append(f"the pilot estimate's least Ritz value {search.values[0].item() * law.rms:.3g} is not "
                         "positive, so positive probes do not confirm (more pilot draws tell J from pilot noise)")
    return probes, unchecked, (search.values[0].item() * law.rms, halves, witness.view(shape))


def _principal(gradients: torch.Tensor, count: int) -> list[torch.Tensor]:
    """The innovations' ``count`` top principal directions (unit matrices of the gradients' shape)."""
    innovations = (gradients - gradients.mean(0)).flatten(1)
    directions = torch.linalg.svd(innovations.T, full_matrices=False).U
    return [directions[:, i].view(gradients.shape[1:]) for i in range(count)]


def _probes(gradients: torch.Tensor, principal: int, random: int, generator: torch.Generator) -> dict:
    """The force direction (the mean gradient over the gradients' Frobenius RMS: no longer than 1), the innovations'
    ``principal`` top principal directions and ``random`` Gaussian ones, each a matrix of the gradients' shape."""
    shape = gradients.shape[1:]
    rms = gradients.flatten(1).norm(dim=1).square().mean().sqrt()
    return ({"force": gradients.mean(0) / rms}
            | {f"principal {i + 1}": h for i, h in enumerate(_principal(gradients, principal))}
            | {f"random {i + 1}": (h := torch.randn(shape, generator=generator, dtype=gradients.dtype)) / h.norm()
               for i in range(random)})


@dataclass(frozen=True)
class SusceptibilityReading(CheckReading):
    """`mean_susceptibility`'s reading: its margins, plus per parameter each seed's smallest-z probe, the probes it
    dropped as degenerate (``dropped``: why), the approximations its executed steps rest on (``approximated``), the
    parameters confirmed by proof without sampling (``proved``: why), and per seed and matrix read its fitted law's
    participation ratio tr(Sigma)^2 / tr(Sigma^2) (``participation``, a risk flag only: generic rank-2 laws are
    indefinite, the 513 x 513 counterexample's ratio is ~10^3), its executed relative damping eps_0 (``damping``),
    its numerical least eigenpair (``spectra``, `Spectrum`), its per-entry reading (``entrywise``, `PerEntry`: the
    decision on a declared law, a report on estimated factors) and the family-wise error rate its decisions spend
    (``family``), and the law each sampled reading rests on (``assumed``: `FITTED_LAW`, never silent)."""
    smallest: Mapping[str, tuple[Susceptibility, ...]] = field(default_factory=dict)
    dropped: Mapping[str, str] = field(default_factory=dict)
    approximated: Mapping[str, str] = field(default_factory=dict)
    proved: Mapping[str, str] = field(default_factory=dict)
    participation: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    damping: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    spectra: Mapping[str, tuple[Spectrum, ...]] = field(default_factory=dict)
    entrywise: Mapping[str, tuple[PerEntry, ...]] = field(default_factory=dict)
    assumed: Mapping[str, str] = field(default_factory=dict)
    family: float = 0.0

    @property
    def damping_risk(self) -> dict[str, tuple[float, ...]]:
        """Per parameter, its eps_0 readings inside `DAMPING_RISK`: a flag beside the decision, never a gate."""
        low, high = DAMPING_RISK
        return {name: risky for name, values in self.damping.items()
                if (risky := tuple(v for v in values if low <= v <= high))}

    def __post_init__(self):
        super().__post_init__()
        for name in ("smallest", "participation", "damping", "spectra", "entrywise"):
            object.__setattr__(self, name, MappingProxyType({k: tuple(v) for k, v in getattr(self, name).items()}))
        for name in ("dropped", "approximated", "assumed", "proved"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def _relative_damping(group: dict, law: Law) -> float | None:
    """eps_0: ``group``'s eps over the RMS of the state it damps under ``law``: a held second moment's root, the
    entries' RMS sqrt(tr Sigma / entries); else the stationary filtered state's Frobenius RMS sigma sqrt(tr Sigma)
    (`_state_noise`). None: undamped."""
    if group.get("eps") is None:
        return None
    if group["transform"].keeps_second_moment:
        return group["eps"] / (law.rms / math.sqrt(len(law.spikes)))
    return group["eps"] / (_state_noise(group, group["betas"])[0] * law.rms)


def _unit_margin(readings: list[Susceptibility], level: float) -> tuple[float, Susceptibility]:
    """A unit's probe decision at its ``level``: its least z / z_crit, z_crit the one-sided Bonferroni critical z over
    its probes (at least 1: every probe significantly positive; at most -1: one significantly negative), and the
    probe it rests on."""
    critical = float(stats.norm.isf(level / len(readings)))
    least = min(readings, key=lambda r: r.z)
    return least.z / critical, least


def mean_susceptibility(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0, batches: int = 32,
                        draws: int = 1000, pilot: int = 128, principal: int = 2, random: int = 2, least: int = 2,
                        iterations: int = 256, eps: float = DEFAULT_EPS,
                        kronecker: Mapping[str, Kronecker] = MappingProxyType({}), entries: int = 10000
                        ) -> SusceptibilityReading:
    """The premises of a positive definite mean susceptibility J = E DS(G) (`Monotonicity.premise`) checked at the base
    shape: per stepped parameter assuming one (`model.assumes`), per seed, on every layer and stack member, its
    executed step S at its stationary filtered state and executed eps (`executed_step`, base eps ``eps``) in its whole
    (tangent, on a sphere) space, under the law fitted to its ``batches`` minibatch gradients at init (`_fitted`:
    spikes over a per-entry floor; zero mean: the weak force). That is the estimand because the premise names the
    full-rank law of the filtered noise, of which the batches resolve the spikes and each entry's variance; it assumes
    the rest independent across entries at those variances, stated on every sampled reading (``assumed``).
    - Error rate: one family-wise correction over everything the reading decides. Each unit (parameter, seed, layer
      or stack member) gets `ERROR_RATE` / U, U the units read; within a unit its probes share it by Bonferroni, a
      per-entry check spends it on the union over its entries, the proof on its one bound (``family``: the total).
    - Proof: where the executed step is its transform's declared singular-value map (`_operator`) and a lower
      confidence bound on eps_0 is at least the map's `universal_damping`, sym J is PSD for any centred law (P92
      (9.8), refereed): confirmed without sampling (``proved``; margin that bound / the floor). The bound reads tr
      Sigma's upper bound n tr(Sigma-hat) / chi^2_n(unit level), n = batches - 1: the one-direction law's. That this
      is the heaviest lower tail of n tr(Sigma-hat) / tr Sigma, a sum of chi^2_n with weights the eigenvalue shares,
      is unproved (Szekely-Bakirov 2003 cover weighted chi^2_1 forms, not this repeated-weight family): checked
      numerically for two weights at n in 3..63 (`PROOF_BOUND`). It assumes Gaussian batches: a member whose batches
      fail `_non_gaussian` is sampled instead. The only law-free rule.
    - Per-entry check (`per_entry`, ``entries`` draws): for such a step on a parameter whose law the caller declares
      independent-entry or K-FAC (``kronecker``: its rotated law per parameter, rescaled to the batches' trace so it
      is read at the executed damping; `PerEntry.scale`), the decision, in place of the probes (margin
      `PerEntry.margin`); on factors estimated from the batches where they do not reject K-FAC
      (`_kronecker`), reported only (``entrywise``, no margin), since the certificate does not carry their error. A
      declaration the batches reject entry by entry (`_rejected`) is refused (``unmeasured``).
    - Probes (`_searched`): the force, ``principal`` principal directions of the innovations, ``random`` Gaussian
      ones and the ``least`` Ritz vectors of block Lanczos (`_ritz`, full reorthogonalisation, at most ``iterations``
      steps t) on the pilot average of sym DS over ``pilot`` draws N of the law (P93's one-SVD operator for a
      declared singular-value map, autograd otherwise), its least pair reported with its split-half error
      (``spectra``, `NUMERICAL`). Converged, its least Ritz pairs are eigenpairs of the pilot average within
      `RITZ_TOL`; confirmation also needs the least value positive. Unconverged (unchecked directions counted) or
      with a non-positive least value, the parameter is ``partial`` (it may refute, never confirm). An operator off
      the executed step's finite difference is ``unmeasured``.
    - Decision: every probe read by `susceptibility` (finite differences through the executed step) on fresh draws:
      kept, since the Lanczos value is the pilot draws' selection and its halves are not independent of it. A
      unit's margin is its smallest z / z_crit, z = q / SE, z_crit its probes' one-sided Bonferroni critical z at its
      level; a seed's is its units' least: at least 1 where every unit is (confirmed), at most -1 where one is
      (refuted). An undecided seed gives no margin: ``partial`` (``unmeasured`` if none decides). Probes too short to
      have a direction are dropped.
    - Reported, not gated: the fitted law's participation ratio and the executed eps_0 (J's sign is not monotone in
      eps_0, with negative windows up to 66.7 on one rank-2 law: P92, refereed), read at the executed eps only;
      eps_0 inside `DAMPING_RISK` flagged (``damping_risk``).
    Cost per matrix: N SVDs (or autograd's N jvp and vjp per Lanczos step) and N (k + t) operator applications, plus
    2 ``draws`` (probes) executed steps; at 1000 x 1000, N = 64, t = 60, about 37 CPU-minutes (referee P91-P93). It
    validates; it sets no coefficient."""
    premises = set(mean_susceptibility.checks)
    stating = [name for name, assumed in model.assumes().items() if premises & {s.name for s in assumed}]
    smallest: dict[str, list[Susceptibility]] = {name: [] for name in stating}
    reported: dict[str, dict[str, list]] = {kind: {name: [] for name in stating}
                                            for kind in ("participation", "damping", "spectra", "entrywise")}
    unmeasured: dict[str, str] = {}
    partial: dict[str, list[str]] = {name: [] for name in stating}
    dropped: dict[str, str] = {}
    approximated: dict[str, str] = {}
    assumed: dict[str, str] = {}
    proved: dict[str, int] = {name: 0 for name in stating}
    margins: dict[str, list[float]] = {}
    level, spent = None, 0
    for seed in range(first_seed, first_seed + seeds) if stating else ():
        found = model.minibatch_gradients(seed, batches, eps)
        if isinstance(found, str):
            unmeasured |= {name: found for name in stating}
            break
        groups, gradients = found
        optimizer = EngineOptimizer(groups)
        generator = torch.Generator().manual_seed(seed)
        if level is None:       # the units: every parameter's layers and stack members on every seed
            units = seeds * sum(optimizer._members(g, g["params"][0])[0] for g in optimizer.param_groups
                                if g["name"].rsplit("__", 1)[0] in stating)
            level = ERROR_RATE / max(units, 1)
        for name in stating:
            unit_margins, candidates = [], []
            for group in (g for g in optimizer.param_groups if g["name"].rsplit("__", 1)[0] == name):
                p, drawn = group["params"][0], gradients[group["name"]]
                if drawn is None:
                    unmeasured.setdefault(name, f"{group['name']}: no gradient reaches it")
                    continue
                members, rows = optimizer._members(group, p)
                for weight, member in zip(p.detach().view(members, rows, -1),
                                          drawn.view(batches, members, rows, -1).unbind(1)):
                    factor = (member - member.mean(0)).flatten(1).T / math.sqrt(batches - 1)
                    if not factor.norm() > 0:
                        unmeasured.setdefault(name, f"{group['name']}: its minibatch gradients do not vary")
                        continue
                    law = _fitted(factor, batches - 1)
                    step = executed_step(optimizer, group, weight, law)
                    if isinstance(step, str):
                        unmeasured.setdefault(name, f"{group['name']}: {step}")
                        continue
                    if group["transform"].keeps_second_moment:
                        approximated.setdefault(name, f"{group['name']}: {HELD_SECOND_MOMENT}")
                    reported["participation"][name].append(law.participation)
                    relative = _relative_damping(group, law)
                    if relative is not None:
                        reported["damping"][name].append(relative)
                    operator, rules = _operator(group, step)
                    if rules is not None and rules.universal_damping is not None and relative is not None \
                            and _non_gaussian(member) is None:
                        lower = relative * math.sqrt(stats.chi2.ppf(level, batches - 1) / (batches - 1))
                        if lower >= rules.universal_damping:
                            unit_margins.append(lower / rules.universal_damping)
                            proved[name] += 1
                            spent += 1
                            continue
                    if rules is not None and rules.operator_bound is not None:
                        declared = kronecker.get(name)
                        if declared is not None:
                            declared = declared._replace(sd=declared.sd * (law.rms / declared.rms))
                            if (why := _rejected(declared, factor, batches - 1, level)) is not None:
                                unmeasured.setdefault(name, f"{group['name']}: declared Kronecker law refused: {why}")
                                continue
                        entrywise = declared or _kronecker(factor, batches - 1, member.shape[1:])
                        if entrywise is not None:
                            found_entry = per_entry(step, rules.operator_bound, entrywise, draws=entries,
                                                    generator=generator, error_rate=level)
                            if declared is not None:
                                found_entry = found_entry._replace(scale=law.rms / kronecker[name].rms)
                                unit_margins.append(found_entry.margin)
                                spent += 1
                            else:
                                low, high = _variance_band(batches - 1, factor.shape[0])
                                found_entry = found_entry._replace(margin=math.nan)
                                approximated.setdefault(name, (
                                    f"{group['name']}: a per-entry reading on K-FAC factors estimated from "
                                    f"{batches} batches, which resolve entry variances only within [{low:.2f}, "
                                    f"{high:.2f}] times: reported, no margin, not a certificate"))
                            reported["entrywise"][name].append(found_entry)
                            if declared is not None:
                                continue
                    project, dim = _space(weight, group)
                    probes = {k: project(h.flatten()[None])[0].view(h.shape)
                              for k, h in _probes(member, principal, random, generator).items()}
                    for k in [k for k, h in probes.items() if not h.norm() > DEGENERATE]:
                        dropped.setdefault(name, f"{group['name']}: probe {k} has norm {probes.pop(k).norm():.1e}, "
                                                 "no direction")
                    try:
                        probes, unchecked, (lowest, halves, witness) = _searched(
                            step, operator, law, probes, member.shape[1:], project, dim, least=least, pilot=pilot,
                            iterations=iterations, generator=generator)
                    except UnsupportedMeasurementError as error:
                        unmeasured.setdefault(name, f"{group['name']}: {error}")
                        continue
                    how = (f"ray rank {law.spikes.shape[1]}" if law.ray else
                           f"{law.spikes.shape[1]} spikes + per-entry floor (mean {law.residual.mean().item():.2e})")
                    assumed.setdefault(name, f"{group['name']}: {FITTED_LAW}")
                    reported["spectra"][name].append(Spectrum(group["name"], how, lowest, halves, witness))
                    partial[name] += [f"{group['name']}: {why}" for why in unchecked]
                    margin, least_read = _unit_margin(susceptibility(step, law, probes, draws=draws,
                                                                     generator=generator), level)
                    unit_margins.append(margin)
                    candidates.append((margin, least_read))
                    spent += 1
            if candidates:
                smallest[name].append(min(candidates, key=lambda c: c[0])[1])
            if unit_margins:
                if not -1 < (least_margin := min(unit_margins)) < 1:
                    margins.setdefault(name, []).append(least_margin)
                else:
                    partial[name].append(f"seed {seed} undecided: least unit margin {least_margin:.2f} within +-1 (no "
                                         "unit significantly negative, one not significantly positive)")
    why = {name: "; ".join(dict.fromkeys(risks)) for name, risks in partial.items() if risks}
    return SusceptibilityReading(
        margins, {name: w for name, w in why.items() if name not in margins} | unmeasured,
        {name: w for name, w in why.items() if name in margins},
        smallest={name: found for name, found in smallest.items() if found}, dropped=dropped,
        approximated=approximated, assumed=assumed,
        proved={name: f"{count} unit(s) with eps_0's lower confidence bound at least its singular-value map's "
                      "universal damping: sym J is PSD for any centred law (P92 (9.8), refereed), not sampled; the "
                      f"bound: {PROOF_BOUND}"
                for name, count in proved.items() if count},
        family=spent * (level or 0.0),
        **{kind: {name: values for name, values in found.items() if values} for kind, found in reported.items()})


mean_susceptibility.checks = CHECKS[mean_susceptibility.__name__]


def _filtered_dominance(drawn: torch.Tensor, filter_: Filter) -> tuple[torch.Tensor, torch.Tensor]:
    """Per entry of ``drawn`` (stacked minibatch gradients), the filtered state's mean-to-noise ratio and its standard
    error: the mean is `Filter.dc_gain` times the gradients' mean, the noise SD sqrt(`Filter.power_sum`(2)) times
    their SD (white per-step noise), so the ratio is that of the gradients times the filter's amplification
    gain / sqrt(sum h^2). The gradient ratio |m| / s has the Gaussian delta-method variance 1 / B + (m / s)^2 / (2 (B - 1))
    for B draws. Every entry must vary across the draws (`mean_dominance` reads one that does not as unmeasured)."""
    batches = len(drawn)
    mean, sd = drawn.mean(0).abs(), drawn.std(0)
    ratio = mean / sd
    se = torch.sqrt(1 / batches + ratio.square() / (2 * (batches - 1)))
    return filter_.amplification * ratio, filter_.amplification * se


GAUSSIAN_LEVEL = 1e-3       # `_non_gaussian`: the rate at which Gaussian batches are refused, per group and seed


def _non_gaussian(drawn: torch.Tensor, error_rate: float = GAUSSIAN_LEVEL) -> str | None:
    """Why the batches ``drawn`` (stacked minibatch gradients) reject Gaussian innovations, which `_filtered_dominance`'s
    delta-method error assumes: some entry's Grubbs statistic max_b |g_b - mean| / s beyond its two-sided critical
    value (B - 1) / sqrt(B) sqrt(t^2 / (B - 2 + t^2)), t the Student-t point at ``error_rate`` / (2 B entries)
    (Bonferroni over entries and draws). Sparse or heavy-tailed batches (one draw carrying an entry's spread) fail it;
    None: they pass."""
    batches, entries = drawn.shape[0], drawn[0].numel()
    t = float(stats.t.isf(error_rate / (2 * batches * entries), batches - 2))
    critical = (batches - 1) / math.sqrt(batches) * math.sqrt(t * t / (batches - 2 + t * t))
    flat = drawn.flatten(1)
    grubbs = (flat - flat.mean(0)).abs().max(0).values / flat.std(0)
    if (grubbs > critical).any():
        return (f"its batches reject Gaussian innovations ({int((grubbs > critical).sum())} entries with a Grubbs "
                f"statistic above {critical:.2f}: one draw carries their spread), so the ratio's error is not read")
    return None


def _dominance_margin(ratio: torch.Tensor, se: torch.Tensor, critical: float) -> float | None:
    """The smallest entry's lower confidence bound of its ratio (``critical`` standard errors) where every entry's is at
    least 1 (dominance: confirmed, margin >= 1); the smallest upper bound where some entry's is below 1 (refuted, margin
    < 1); None where neither holds (undecided)."""
    if ((ratio - critical * se) >= 1).all():
        return (ratio - critical * se).min().item()
    if ((ratio + critical * se) < 1).any():
        return (ratio + critical * se).min().item()
    return None


def mean_dominance(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0, batches: int = 32,
                   eps: float = DEFAULT_EPS) -> CheckReading:
    """`sde.FIXED_MEAN_DOMINATED_RESPONSE`'s per-entry dominance at the base shape and batch: per stepped parameter
    stating it (`model.assumes`), per seed, every entry of every layer and stack member of its ``batches`` minibatch
    gradients at init (`model.minibatch_gradients`) gives the ratio of the group's filtered momentum state's mean to its
    noise SD (`_filtered_dominance`, the filter `calculus.Transform.momentum_filter` at the group's betas). The
    assumption holds on a seed where every entry's ratio exceeds 1 (the mean dominates) beyond the one-sided Bonferroni
    critical z at `ERROR_RATE` over every entry read: its margin is the smallest entry's lower confidence bound
    (`_dominance_margin`), at least 1 where confirmed, and below 1 where some entry's upper bound is (an entry with a zero
    mean refutes). An undecided seed gives no margin: its parameter is ``partial`` (``unmeasured`` if no seed decides).
    The 1 is the minimal ordering of mean over noise; the stated linearisation's error (sigma_step / A)^2 is not
    bounded by it. The error rests on Gaussian innovations: a group whose batches do not vary or reject them
    (`_non_gaussian`) is ``unmeasured``. It validates; it sets no coefficient."""
    premises = set(mean_dominance.checks)
    stating = [name for name, assumed in model.assumes().items() if premises & {s.name for s in assumed}]
    read: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {name: [] for name in stating}
    unmeasured: dict[str, str] = {}
    entries = 0
    for seed in range(first_seed, first_seed + seeds) if stating else ():
        found = model.minibatch_gradients(seed, batches, eps)
        if isinstance(found, str):
            unmeasured |= {name: found for name in stating}
            break
        groups, gradients = found
        for name in stating:
            ratios, ses = [], []
            for group in (g for g in groups if g["name"].rsplit("__", 1)[0] == name):
                drawn = gradients[group["name"]]
                if drawn is None:
                    unmeasured.setdefault(name, f"{group['name']}: no gradient reaches it")
                    continue
                try:
                    filter_ = group["transform"].momentum_filter(group["betas"])
                except UnsupportedMeasurementError as error:
                    unmeasured.setdefault(name, f"{group['name']}: {error}")
                    continue
                if not (steady := int((drawn.std(0) == 0).sum())) == 0:
                    unmeasured.setdefault(name, f"{group['name']}: its minibatch gradients do not vary ({steady} "
                                                "entries without spread: their noise is not read)")
                    continue
                if (why := _non_gaussian(drawn)) is not None:
                    unmeasured.setdefault(name, f"{group['name']}: {why}")
                    continue
                ratio, se = _filtered_dominance(drawn, filter_)
                ratios.append(ratio.flatten())
                ses.append(se.flatten())
            if ratios:
                read[name].append((torch.cat(ratios), torch.cat(ses)))
                entries += len(read[name][-1][0])
    critical = float(stats.norm.isf(ERROR_RATE / max(entries, 1)))
    margins: dict[str, list[float]] = {}
    undecided: dict[str, str] = {}
    for name, found in read.items():
        decisions = [_dominance_margin(ratio, se, critical) for ratio, se in found]
        if decided := [d for d in decisions if d is not None]:
            margins[name] = decided
        if (open_ := decisions.count(None)):
            undecided[name] = (f"{open_} of {len(found)} seeds undecided: no entry's ratio is significantly below 1, "
                               f"one not significantly above it (z {critical:.2f})")
    return CheckReading(margins, {name: why for name, why in undecided.items() if name not in margins} | unmeasured,
                        {name: why for name, why in undecided.items() if name in margins})


mean_dominance.checks = CHECKS[mean_dominance.__name__]


REGIME_TOLERANCE = 0.1      # phi_k this close to Phi(M)_k: the delta method's regime (adopted, not fitted)
FORCE_SHARE = 0.9           # the force-weighted share of M's directions that must be in it (adopted, not fitted)
FAMILY_POWER = 0.5          # `sde.ISO_HORIZON`: along the family the per-step ratio A / sigma_step moves as (B/D)^1/2
FAMILY_LIMIT = 1e4          # `_family`: the crossover is searched within B/D times [1 / this, this] of the base
FAMILY_STEPS = 6            # `_family`: bisections in log(B/D): the crossover within a factor 1e4^(2^-7) ~ 1.07
SHIFT_STEP = 0.05           # `_family`: Delta's central difference in log(B/D)
IID_EQUIVALENT = (
    "the filtered noise read as iid Gaussian (`orthogonalised_mean` covers iid only; not whitened, since neither "
    "readout commutes with a non-orthogonal map): on the confirming end at an upper bound of ||Sigma||_op per entry, "
    "an iid law dominating the noise's in Loewner order, on the refuting end at a lower bound of the mean variance "
    "tr Sigma / (n m); conservative on both ends where dominance falls as the noise grows in Loewner order and as it "
    "spreads from iid to anisotropic at a fixed trace (spikes and an uneven floor raise the bulk's edge): assumed, not "
    "proved. The point estimate (``share``, the family) reads the mean variance, so it is anti-conservative under "
    "such a law")
BAND_READING = (
    "M's singular values within dc_gain ||G-bar - G||_op of the estimate's (Weyl); at Gaussian batches ||G-bar - "
    "G||_op <= sqrt(||Sigma||_op / K) (sqrt n + sqrt m + t) (Sudakov-Fernique, then Gaussian concentration), "
    "||Sigma||_op <= lambda_max(Sigma-hat) (K - 1) / chi^2_(K-1) (its top direction's quadratic form) and tr Sigma "
    "above a Laurent-Massart tail bound (weights at most ||Sigma||_op); the regimes are read at the band's two ends "
    "with every singular value at the same end (all low, or all high), so each direction's regime is taken as set by "
    "its own singular value, the others' moves within the band ignored, and as constant between the ends where both "
    "agree: not proved, and the quintic's value at the mean ripples")


class SpectralRegime(NamedTuple):
    """`spectral_mean_dominance`'s reading of one matrix: its decided regime (None: undecided), the force-weighted
    share of M's directions in the dominant regime at the point estimate and its bands under `BAND_READING`
    (``bands``), M's largest singular value over the BBP threshold (detectability, not the regime: the polar response
    there is 2 / pi), ``anisotropy`` (the ||Sigma||_op bound over the mean variance: how far the confirming end's noise
    sits above the point estimate's), and along the iso-horizon family at the point estimate (`_family`): the
    ``crossover``, the factor on B/D from the base at which the dominant share crosses `FORCE_SHARE` (None: not within
    `FAMILY_LIMIT`, or not searched), whether it was searched (``searched``: only for a monotone map, whose share is
    monotone along the family; the quintic's response oscillates), and the local exponent shift Delta = d log(1 /
    Phi-bar) / d log(B/D) at the base (Phi-bar `OrthogonalisedStep.weighted_response`; 0 mean-dominant, -1/2
    noise-dominant: the unified lr (B/D) / Phi-bar moves as (B/D)^(1 + Delta), reported, not shipped); ``span``: the
    declared axis ranges' max / min B/D (1: none), so a crossover within [1 / span, span] lies inside them;
    ``error_bound``: the largest estimated P125 Cor 10 bound on |phi_k - its equivalent| at the point estimate
    (`polar_error_bound`, for the polar factor's constant singular-value map; None for the quintic, whose (7.3) is
    not evaluated)."""
    matrix: str
    regime: Regime | None
    share: float
    bands: tuple[float, float]
    above_threshold: float
    anisotropy: float
    crossover: float | None
    searched: bool
    shift: float
    span: float
    error_bound: float | None


@dataclass(frozen=True)
class SpectralReading(CheckReading):
    """`spectral_mean_dominance`'s reading: its margins, plus per parameter read each seed's and matrix's
    `SpectralRegime` (``regimes``), the parameters read for their regime only that it could not read, and why
    (``unread``), the approximations its readings rest on (``assumed``) and the family-wise error rate its decisions
    spend (``family``)."""
    regimes: Mapping[str, tuple[SpectralRegime, ...]] = field(default_factory=dict)
    unread: Mapping[str, str] = field(default_factory=dict)
    assumed: Mapping[str, str] = field(default_factory=dict)
    family: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "regimes", MappingProxyType({k: tuple(v) for k, v in self.regimes.items()}))
        for name in ("unread", "assumed"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


class NoiseBounds(NamedTuple):
    """`_noise_bounds` of one matrix: its minibatch mean G-bar, at Gaussian batches an upper bound ``top`` on
    ||Sigma||_op, ``error`` on ||G-bar - G||_op and a lower bound ``trace`` on tr Sigma (`BAND_READING`), and the
    estimate tr Sigma-hat (``estimate``)."""
    mean: torch.Tensor
    top: float
    error: float
    trace: float
    estimate: float


def _noise_bounds(member: torch.Tensor, level: float) -> NoiseBounds:
    """`NoiseBounds` from K minibatch gradients ``member`` (K, n, m), jointly at ``level`` (a third to each bound)."""
    batches, rows, cols = member.shape
    dof, third = batches - 1, level / 3
    mean = member.mean(0)
    deviations = (member - mean).flatten(1) / math.sqrt(dof)
    top = torch.linalg.matrix_norm(deviations, 2).item() ** 2 * dof / stats.chi2.ppf(third, dof)
    error = math.sqrt(top / batches) * (math.sqrt(rows) + math.sqrt(cols) + math.sqrt(2 * math.log(1 / third)))
    estimate = deviations.square().sum().item()
    slack = top * math.log(1 / third) / dof        # (K - 1) tr Sigma-hat <= its mean + 2 |w|_2 sqrt(x) + 2 |w|_inf x
    trace = (math.sqrt(estimate - slack) - math.sqrt(slack)) ** 2 if estimate > 4 * slack else 0.0
    return NoiseBounds(mean, top, error, trace, estimate)


class SpectralBand(NamedTuple):
    """`_spectral_band`'s dominant share bands (``low``, ``high``), the noise-dominant share's lower band (``noise``),
    the point estimate's filtered state (``point``) and its `NoiseBounds` (``bounds``)."""
    low: float
    high: float
    noise: float
    point: FilteredSpectrum
    bounds: NoiseBounds


def _share(inside: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    """The force-weighted share of the directions ``inside`` a regime, banded below: theirs at ``low``, the rest's at
    ``high``; 1 where no force lies outside."""
    kept, rest = float(low[inside].sum()), float(high[~inside].sum())
    return 1.0 if rest == 0 else kept / (kept + rest)


def _in(step, regime: Regime) -> np.ndarray:
    return np.array([found is regime for found in step.regimes(REGIME_TOLERANCE)])


def _spectral_band(member: torch.Tensor, filt: Filter, orthogonaliser: Orthogonaliser, level: float,
                   noise_bounds: Callable | None = None) -> SpectralBand:
    """One matrix's dominant-share bands at ``level`` from its minibatch gradients ``member`` (K, n, m): M = dc_gain
    G-bar through ``filt`` at each end of its singular-value band (`BAND_READING`), the low end over iid noise at the
    ||Sigma||_op bound, the high end at the mean variance's lower bound (`IID_EQUIVALENT`; where tr Sigma is not
    bounded away from 0, every direction possibly dominant), read by `orthogonalised_mean.expected_step`.
    ``noise_bounds``: `_noise_bounds` (a parameter so a test can break it)."""
    _, rows, cols = member.shape
    bounds = (noise_bounds or _noise_bounds)(member, level)
    theta = torch.linalg.svdvals(bounds.mean).numpy()
    low = expected_step(filtered_state(filt, math.sqrt(bounds.top), 1, np.clip(theta - bounds.error, 0, None), rows,
                                       cols), orthogonaliser)
    highs = filt.dc_gain * (theta + bounds.error)
    if bounds.trace > 0:
        high = expected_step(filtered_state(filt, math.sqrt(bounds.trace / (rows * cols)), 1, theta + bounds.error,
                                            rows, cols), orthogonaliser)
        dominant, noise = _in(high, Regime.MEAN_DOMINANT), _in(high, Regime.NOISE_DOMINANT)
    else:
        dominant, noise = highs > 0, np.zeros(len(highs), dtype=bool)
    lows, low_dominant = low.spectrum.theta, _in(low, Regime.MEAN_DOMINANT)
    return SpectralBand(_share(low_dominant & dominant, lows, highs),
                        1 - _share(~(low_dominant | dominant), lows, highs),
                        _share(_in(low, Regime.NOISE_DOMINANT) & noise, lows, highs),
                        filtered_state(filt, math.sqrt(bounds.estimate / (rows * cols)), 1, theta, rows, cols), bounds)


def _decision(band: SpectralBand) -> tuple[float | None, Regime | None]:
    """(margin, regime): confirmed mean-dominant where the share's lower band is at least `FORCE_SHARE` (margin that
    band over it); refuted where its upper band is below (margin likewise), noise-dominant where the noise share's
    lower band reaches `FORCE_SHARE`, crossover otherwise; (None, None): undecided."""
    if band.low >= FORCE_SHARE:
        return band.low / FORCE_SHARE, Regime.MEAN_DOMINANT
    if band.high < FORCE_SHARE:
        return band.high / FORCE_SHARE, Regime.NOISE_DOMINANT if band.noise >= FORCE_SHARE else Regime.CROSSOVER
    return None, None


def _family(point: FilteredSpectrum, orthogonaliser: Orthogonaliser) -> tuple[float, float | None, bool, float]:
    """The point estimate's dominant share at the base, its crossover along the iso-horizon family (M scaled by
    (B/D)^`FAMILY_POWER` at fixed noise), searched by bisection only for a monotone map (its share is monotone along
    the family; else None, not searched), and Delta (`SpectralRegime`)."""
    def step(log_ratio):
        return expected_step(replace(point, theta=point.theta * math.exp(FAMILY_POWER * log_ratio)), orthogonaliser)

    def dominant(found) -> float:
        return _share(_in(found, Regime.MEAN_DOMINANT), found.spectrum.theta, found.spectrum.theta)
    share = dominant(step(0.0))
    shift = (math.log(step(-SHIFT_STEP).weighted_response) - math.log(step(SHIFT_STEP).weighted_response)) / (
        2 * SHIFT_STEP)
    if not orthogonaliser.rules.monotonicity.monotone:
        return share, None, False, shift
    side = share >= FORCE_SHARE
    near, far = 0.0, math.log(FAMILY_LIMIT) * (-1 if side else 1)
    if (dominant(step(far)) >= FORCE_SHARE) == side:
        return share, None, True, shift
    for _ in range(FAMILY_STEPS):
        middle = (near + far) / 2
        near, far = (middle, far) if (dominant(step(middle)) >= FORCE_SHARE) == side else (near, middle)
    return share, math.exp((near + far) / 2), True, shift


def _span(model: ShippedModel | UserModule, name: str) -> float:
    """The declared axis ranges' max / min B/D for ``name`` (1: none; a traced module records no training scale)."""
    training = model.training if isinstance(model, ShippedModel) else None
    training = training[name] if isinstance(training, Mapping) else training
    ranges = {axis: (low, high) for axis, low, high in (training.axis_ranges if training is not None else ())}
    (b_low, b_high), (d_low, d_high) = ranges.get("batch", (1, 1)), ranges.get("tokens", (1, 1))
    return b_high * d_high / (b_low * d_low)


def _unreadable(member: torch.Tensor) -> str | None:
    """Why one matrix's minibatch gradients give no band: an entry without spread, or batches rejecting Gaussian
    innovations (`_non_gaussian`), on which the bounds rest."""
    if steady := int((member.std(0) == 0).sum()):
        return f"its minibatch gradients do not vary ({steady} entries without spread: their noise is not read)"
    return _non_gaussian(member)


def spectral_mean_dominance(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0,
                            batches: int = 1024, eps: float = DEFAULT_EPS) -> SpectralReading:
    """`sde.SPECTRAL_MEAN_DOMINATED_RESPONSE` checked at the base shape and batch, with margins for each parameter
    stating it (`model.assumes`) and a regime (``regimes``) for it and every other fixed-memory parameter there:
    per seed and matrix whose executed transform has a singular-value map `orthogonalised_mean` reads, its
    ``batches`` minibatch gradients at init, through the group's executed momentum filter at its betas, decided by
    `_decision` on `_spectral_band`. A seed's margin is its matrices' least where all confirm or one refutes, else the
    parameter is ``partial``; a matrix whose batches are unreadable (`_unreadable`) or whose equivalent fails is
    ``unmeasured`` (``unread`` for a regime-only one). Error rate: `ERROR_RATE` / U per matrix and seed, U those read
    over all seeds (``family``: the total). The family reading (`_family`) is reported, not gated; every reading rests
    on `IID_EQUIVALENT` and `BAND_READING` (``assumed``). The mean's error falls as 1 / sqrt(K) against a threshold
    the filter's amplification shrinks, hence the large default. It certifies the stationary filtered state (the
    filter's amplification sum h / sqrt(sum h^2), 5.74 at Nesterov 0.95), not the run's first steps from a zero
    state, whose H_t / sqrt(V_t) starts at 1 (P125 Prop 1; `run_dominance` reads them). It validates; it sets no
    coefficient."""
    premises, params = set(spectral_mean_dominance.checks), model.derivation.params
    assumes = {name: {s.name for s in assumed} for name, assumed in model.assumes().items()}
    stating = [name for name, assumed in assumes.items() if premises & assumed]
    read = stating + [name for name in assumes if name not in stating and model.optimizer.rule_data_for(
        params[name].param, params[name].geometry).memory_class is MemoryClass.FIXED]
    regimes: dict[str, list[SpectralRegime]] = {name: [] for name in read}
    unmeasured: dict[str, str] = {}
    unread: dict[str, str] = {}
    partial: dict[str, list[str]] = {name: [] for name in stating}
    margins: dict[str, list[float]] = {}

    def refuse(name: str, why: str):
        (unmeasured if name in stating else unread).setdefault(name, why)
    drawn = []
    for seed in range(first_seed, first_seed + seeds) if read else ():
        found = model.minibatch_gradients(seed, batches, eps)
        if isinstance(found, str):
            for name in read:
                refuse(name, found)
            break
        groups, gradients = found
        optimizer = EngineOptimizer(groups)
        readable = {}
        for group in (g for g in optimizer.param_groups if g["name"].rsplit("__", 1)[0] in read):
            name, rules = group["name"].rsplit("__", 1)[0], group["transform"].singular_value_rules()
            orthogonaliser = next((o for o in Orthogonaliser if rules is not None and o.rules is rules), None)
            if orthogonaliser is None or gradients[group["name"]] is None:
                refuse(name, f"{group['name']}: " + ("no gradient reaches it" if orthogonaliser is not None else
                                                     "its step declares no singular-value map `orthogonalised_mean` "
                                                     "reads"))
                continue
            try:
                readable[group["name"]] = name, orthogonaliser, group["transform"].momentum_filter(group["betas"])
            except UnsupportedMeasurementError as error:
                refuse(name, f"{group['name']}: {error}")
        drawn.append((seed, optimizer, gradients, readable))
    units = sum(optimizer._members(g, g["params"][0])[0] for _, optimizer, _, readable in drawn
                for g in optimizer.param_groups if g["name"] in readable)
    level, spent = ERROR_RATE / max(units, 1), 0
    for seed, optimizer, gradients, readable in drawn:
        unit_margins: dict[str, list[float | None]] = {}
        for group in (g for g in optimizer.param_groups if g["name"] in readable):
            name, orthogonaliser, filt = readable[group["name"]]
            members, rows = optimizer._members(group, group["params"][0])
            for member in gradients[group["name"]].double().view(batches, members, rows, -1).unbind(1):
                spent += 1
                why = _unreadable(member)
                if why is None:
                    try:
                        band = _spectral_band(member, filt, orthogonaliser, level)
                        share, crossover, searched, shift = _family(band.point, orthogonaliser)
                        error_bound = (float(polar_error_bound(band.point).max()) if orthogonaliser is
                                       Orthogonaliser.EXACT_POLAR else None)
                    except ArithmeticError as error:
                        why = str(error)
                if why is not None:
                    refuse(name, f"{group['name']}: {why}")
                    continue
                margin, regime = _decision(band)
                point, bounds = band.point, band.bounds
                regimes[name].append(SpectralRegime(
                    group["name"], regime, share, (band.low, band.high),
                    float(point.theta.max()) / bbp_threshold(point.rows, point.cols, point.noise),
                    bounds.top * point.rows * point.cols / bounds.estimate, crossover, searched, shift,
                    _span(model, name), error_bound))
                if name in stating:
                    unit_margins.setdefault(name, []).append(margin)
        for name, found in unit_margins.items():
            decided = [m for m in found if m is not None]
            if decided and (min(decided) < 1 or len(decided) == len(found)):
                margins.setdefault(name, []).append(min(decided))
            else:
                partial[name].append(f"seed {seed}: {len(found) - len(decided)} of {len(found)} matrices read "
                                     f"undecided (share bands across {FORCE_SHARE}), none refuting")
    why = {name: "; ".join(risks) for name, risks in partial.items() if risks}
    return SpectralReading(
        margins, {name: w for name, w in why.items() if name not in margins} | unmeasured,
        {name: w for name, w in why.items() if name in margins},
        regimes={name: found for name, found in regimes.items() if found}, unread=unread,
        assumed={name: f"{IID_EQUIVALENT}; {BAND_READING}" for name, found in regimes.items() if found},
        family=spent * level)


spectral_mean_dominance.checks = CHECKS[spectral_mean_dominance.__name__]


# ----- the √(B/D) rule's nonlinearity at a layer's own law: `response_correction` (b) and (c) -------------------------

class Response(NamedTuple):
    """`response_nonlinearity`'s reading of one matrix: the mean gradient's purity tau(e) = sum s^4 of its normalised
    spectrum, kappa(e) (`cubic_response` at the layer's shape) and kappa(e) d, the 10% window rho s_10 =
    sqrt(0.1 / |kappa|) / sqrt(d), the batches' per-sample per-entry A / sigma (``ratio``), (b)'s worst exponent
    shift Delta_1 and whether (b) and (c) hold (`response_correction.response_conditions`)."""
    matrix: str
    tau: float
    kappa: float
    kappa_d: float
    window: float
    ratio: float
    shift: float
    nonlinearity: bool
    self_induced: bool | None


@dataclass(frozen=True)
class ResponseReading(CheckReading):
    """`response_nonlinearity`'s reading: its margins (theta / |Delta_1|, at least 1 where (b) holds) plus each seed's
    and matrix's numbers (``responses``)."""
    responses: Mapping[str, tuple[Response, ...]] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "responses", MappingProxyType({k: tuple(v) for k, v in self.responses.items()}))


def _mean_ratio(member: torch.Tensor, batch: int) -> tuple[torch.Tensor, float] | str:
    """(the mean gradient, the per-sample per-entry A / sigma) of one matrix's ``member`` minibatch gradients, each
    the mean of ``batch`` samples: |mean|^2 less its sampling bias tr(Sigma-hat) / B over d, against the entries' mean
    minibatch variance times ``batch`` (per-sample noise, iid samples): an estimate. Or why it is not read."""
    batches, entries = len(member), member[0].numel()
    mean, variance = member.mean(0), member.var(0)
    signal = mean.square().sum().item() - variance.sum().item() / batches
    if not signal > 0:
        return (f"its mean gradient is not resolved from the noise ({batches} batches: |mean|^2 within its sampling "
                "bias)")
    return mean, math.sqrt(signal / entries / (variance.mean().item() * batch))


def response_nonlinearity(model: ShippedModel, *, seeds: int = 3, first_seed: int = 0, batches: int = 32,
                          samples: int = 20000, eps: float = DEFAULT_EPS) -> ResponseReading:
    """`response_correction`'s (b) initial-SNR nonlinearity and (c) self-induced SNR at each layer's own law, for each
    parameter whose schedule attached them (`model.assumes`): per seed and matrix of its ``batches`` minibatch
    gradients at init, the mean gradient's direction e and purity tau(e) (`cubic_response.purity`), kappa(e) at the
    matrix's own shape (`cubic_response`, at most ``samples`` draws, so bounded at any shape; numerical), kappa(e) d
    and the window rho s_10, and (b) and (c) (`response_correction.response_conditions` at tau(e)) with the declared
    training scale's ranges and scaling but its A / sigma at the ranges' least-tokens corner the batches'
    (`_mean_ratio`: the filtered initial SNR^2 rho^2 |H x0|^2 / sigma^2 read as rho^2 d r^2 B, an estimate). A seed's margin is theta / |Delta_1| over its
    matrices' worst (at least 1 where (b) holds, below 1 where it fails); (c) is a diagnostic, reported, not a margin.
    It needs the model's training scale (a traced module's rules do not carry it: unmeasured). It validates; it sets
    no coefficient."""
    premises = set(response_nonlinearity.checks)
    stating = [name for name, assumed in model.assumes().items() if premises & {s.name for s in assumed}]
    responses: dict[str, list[Response]] = {name: [] for name in stating}
    margins: dict[str, list[float]] = {}
    unmeasured: dict[str, str] = {}
    if stating and not isinstance(model, ShippedModel):
        return ResponseReading({}, {name: "its training scale is not recorded with the module's rules"
                                    for name in stating})
    schedules = parameter_schedules(model.derivation, model.optimizer, model.training, base_betas=DEFAULT_BETAS) \
        if stating else {}
    for seed in range(first_seed, first_seed + seeds) if stating else ():
        found = model.minibatch_gradients(seed, batches, eps)
        if isinstance(found, str):
            unmeasured |= {name: found for name in stating}
            break
        groups, gradients = found
        optimizer = EngineOptimizer(groups)
        for name in stating:
            r = model.derivation.params[name]
            data = model.optimizer.rule_data_for(r.param, r.geometry)
            rules = data.transform.singular_value_rules()
            training = model.training[name] if isinstance(model.training, Mapping) else model.training
            shifts = []
            for group in (g for g in optimizer.param_groups if g["name"].rsplit("__", 1)[0] == name):
                p, drawn = group["params"][0], gradients[group["name"]]
                if drawn is None or rules is None:
                    unmeasured.setdefault(name, f"{group['name']}: " + ("no gradient reaches it" if drawn is None else
                                                                        "its step declares no singular-value map"))
                    continue
                members, rows = optimizer._members(group, p)
                for member in drawn.view(batches, members, rows, -1).unbind(1):
                    read = _mean_ratio(member, model.batch)
                    if isinstance(read, str):
                        unmeasured.setdefault(name, f"{group['name']}: {read}")
                        continue
                    mean, ratio = read
                    m, n = mean.shape
                    cubic = cubic_response(rules.singular_value_map, m, n, samples=samples)
                    tau = purity(mean.numpy())
                    conditions = response_conditions(data.momentum_filter(DEFAULT_BETAS), cubic, training,
                                                     schedules[name].exposure, tau=tau, ratio=ratio)
                    if len(conditions) < 2 or conditions[1].holds is None:
                        unmeasured.setdefault(name, f"{group['name']}: {conditions[-1].reading}")
                        continue
                    nonlinear, induced = conditions[1], (conditions[2] if len(conditions) > 2 else None)
                    responses[name].append(Response(
                        group["name"], tau, cubic.kappa(tau), cubic.kappa(tau) * cubic.size, cubic.window(tau), ratio,
                        nonlinear.worst, nonlinear.holds, None if induced is None else induced.holds))
                    shifts.append(nonlinear.worst)
            if shifts:
                worst = max(map(abs, shifts))
                margins.setdefault(name, []).append(math.inf if worst == 0 else SLOPE_TOLERANCE / worst)
    return ResponseReading(margins, unmeasured, responses={k: v for k, v in responses.items() if v})


response_nonlinearity.checks = CHECKS[response_nonlinearity.__name__]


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


def dense_gradient_support(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.DENSE_GRADIENT_SUPPORT` checked at init: per parameter stating it, the coordinates of its stored
    copies witnessed nonzero at some seed (`_support`) must cover the required ones; its one margin is the share
    covered. Law-free: a witness stands against a structural zero under every input law; a seed whose dense inputs
    hold exact zeros (`_zero_inputs`) is read only where they are declared data, a zero there being possibly the
    data's (`DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE`). A coordinate zero at every seed it was read is refuted where
    chance cannot explain it: under the null that every coordinate is zero at a seed independently at one common rate,
    plugged in as known (`_zero_rate` of the witnessed ones; the model's pooled rate where a parameter has none), the
    chance of as many such coordinates (`_chance_tail`) is below `ERROR_RATE` split over the parameters; otherwise the
    parameter is partial, naming the seeds that decide (`_deciding`). Power: with no chance zeros (the default models)
    one structural zero refutes at any seeds. A parameter whose gradient the graph zeroes at init (a zero-initialised
    read on its way to the loss, `onset`) is unmeasured."""
    from .torch_ops import ENCODINGS
    d = model.derivation
    stating = sorted(name for name, items in d.param_stated.items() if DENSE_GRADIENT_SUPPORT in items)
    first = onset(d.graph, strict=False).update
    unmeasured = {name: f"its gradient is structurally zero at init (`onset`: first update at step {first.get(name)})"
                  for name in stating if first.get(name) != 1}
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
    for name, (reads, zeros) in flat.items():
        required, missing = int((reads > 0).sum()), int(((reads > 0) & (zeros == reads)).sum())
        rate = _zero_rate(reads, zeros)
        rate = pooled if rate is None else rate
        if not required:
            unmeasured[name] = "no required coordinate executed"
        elif missing and rate is None:
            unmeasured[name] = "no coordinate on the model is witnessed nonzero: no rate of chance zeros to read"
        elif missing and (chance := _chance_tail(reads[reads > 0].numpy(), rate, missing)) >= level:
            margins[name] = (1.0,)
            partial[name] = (f"{missing} of {required} required coordinates zero at every seed, within chance: zeros "
                             f"at {rate:.3g} per seed give as many with chance {chance:.3g}; "
                             + _deciding(required, missing, rate, level, int(reads.max())))
        else:
            margins[name] = (1 - missing / required,)
            if missing:
                label, at = next((label, at) for label, (r, z) in counts[name].items()
                                 if len(at := ((r > 0) & (z == r)).nonzero()))
                failures[name] = (f"{missing} of {required} required coordinates zero at every seed (first: {label} "
                                  f"at {tuple(at[0].tolist())}), on {model.inputs_read}"
                                  + ("" if zero_inputs is None else f", declared data; {zero_inputs}"))
    return CheckReading(margins, unmeasured, partial, failures)


dense_gradient_support.checks = CHECKS[dense_gradient_support.__name__]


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


bounded_radial_share.checks = CHECKS[bounded_radial_share.__name__]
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
        try:
            executed = model.executions(ops, seed)
        except UnsupportedMeasurementError as error:
            executed = {op: str(error) for op in ops}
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


uniform_ids.checks = CHECKS[uniform_ids.__name__]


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
        try:
            executed = model.executions([op for op, _ in ops], seed)
        except UnsupportedMeasurementError as error:
            executed = {op: str(error) for op, _ in ops}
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


spread_attention.checks = CHECKS[spread_attention.__name__]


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
    stating = sorted(name for name, items in d.param_stated.items() if USE_SUM_NONCANCELLATION in items)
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


use_sum_noncancellation.checks = CHECKS[use_sum_noncancellation.__name__]


# ----- first-step response: the measured counterpart of `step_constants` ---------------------------------------------

@dataclass
class StepMeasure:
    """One seed's first step, measured: per parameter use (name, layer) the first-order loss decrease per unit base lr
    (``gain`` = <G, -dW> / eta, exact), the gradient's l1 norm and squared Frobenius norm, the step's Frobenius norm
    per unit lr; per group of parameters the function-space change of the logits for a step of that group alone:
    ``aligned`` (the part along -dL/df, per unit lr, divided by |dL/df|), ``rms`` (RMS of the whole change over
    positions and logits, per unit lr); and the loss gradient's mean square per logit."""
    gain: dict
    grad_l1: dict
    grad_f2: dict
    step_fro: dict
    aligned: dict
    rms: dict
    loss_gradient_ms: float


def _draw_inputs(model, batch: int, T: int, data=None) -> dict:
    """A random batch of ``model``'s graph inputs (float64) at its shape: dense inputs standard normal, token inputs
    i.i.d. from ``data.tokens`` (uniform by default), position indices as the encoding builds them; one position axis
    each, of its recorded extent at the shape (`Context.input_extents`), else ``T``."""
    from .torch_ops import ENCODINGS
    graph, shape, ctx = model.graph, model.shape, model.ctx
    inputs = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        enc = ENCODINGS[t.encoding]
        size = shape.size(graph, t.dims[0].name)
        extents = ctx.input_extents(t.name)
        if len(extents) > 1:
            raise UnsupportedMeasurementError(f"{t.name}: drawn inputs have one position axis, not {len(extents)} ({extents})")
        positions = extents[0] if extents else T
        if enc.build is None:
            inputs[t.name] = torch.randn(batch, positions, *(shape.size(graph, dim.name) for dim in t.dims),
                                         dtype=torch.float64)
        elif enc.from_ids:
            p = None if data is None or data.tokens is None else torch.as_tensor(data.tokens, dtype=torch.float64)
            ids = (torch.randint(0, size, (batch, positions)) if p is None else
                   torch.multinomial(p, batch * positions, True).view(batch, positions))
            inputs[t.name] = enc.build(ids, size).double()
        else:
            inputs[t.name] = enc.build(torch.zeros(batch, positions, dtype=torch.long), size).double()
    return inputs


def _rng_states() -> tuple:
    """The global RNG state of the CPU and of every CUDA device (what `torch.random.fork_rng` saves)."""
    return torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []


def _set_rng_states(states: tuple) -> None:
    cpu, cuda = states
    torch.set_rng_state(cpu)
    if cuda:
        torch.cuda.set_rng_state_all(cuda)


def _model_and_inputs(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int,
                      base_depth: dict | None, data, derivation: Derivation | None, init_independent_of,
                      init_law: InitLaw | str = InitLaw.GAUSSIAN):
    """The shipped model (`GraphModel`, float64) at one shape, seeded, and a random batch from ``data``'s laws."""
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of)
    shape = Shape(base, _ratios_of(ratios), base_depth or {})
    torch.default_generator.manual_seed(int(seed))     # see `measure_signals_batched`
    model = GraphModel(graph, d, parameterize(d, optimizer), shape, init_law=init_law).double()
    return model, _draw_inputs(model, batch, seq, data)


def _record_pass(graph, model, inputs, *, batch: int, seq: int, data):
    """One recorded forward and backward pass on random targets (``data``'s laws; the mean loss, `_mean_loss`):
    (logits, recording, loss input), the recording holding every activation with its gradient."""
    (logits,), rec = model(None, record=True, retain_grad=True, inputs=inputs)
    (t_out,) = graph.loss_inputs
    _mean_loss(graph, [logits], _draw_targets(data, batch, seq, logits.shape[-1]), batch).backward()
    return logits, rec, t_out


def _backward_pass(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int,
                   base_depth: dict | None, data, derivation: Derivation | None, init_independent_of,
                   init_law: InitLaw | str = InitLaw.GAUSSIAN):
    """`_model_and_inputs` and one `_record_pass`: (model, inputs, logits, recording, loss input)."""
    model, inputs = _model_and_inputs(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                      base_depth=base_depth, data=data, derivation=derivation,
                                      init_independent_of=init_independent_of, init_law=init_law)
    return (model, inputs, *_record_pass(graph, model, inputs, batch=batch, seq=seq, data=data))


def _draw_targets(data, batch: int, seq: int, classes: int) -> torch.Tensor:
    """Random (batch, seq) targets from ``data.targets`` (uniform over ``classes`` by default)."""
    if data is None or data.targets is None:
        return torch.randint(0, classes, (batch, seq))
    law = torch.as_tensor(data.targets, dtype=torch.float64)
    return torch.multinomial(law, batch * seq, True).view(batch, seq)


def measure_signals(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                    base_depth: dict | None = None, data=None, derivation: Derivation | None = None,
                    init_independent_of=("depth",)) -> dict[str, list[np.ndarray]]:
    """The backward signals of one pass (`_backward_pass`): for every tensor with a position axis, per layer, the loss
    gradient with respect to it as a (batch, positions, features) array."""
    _, _, _, rec, _ = _backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                        base_depth=base_depth, data=data, derivation=derivation,
                                        init_independent_of=init_independent_of)
    return {name: [x.grad.detach().numpy() for x in values
                   if x.grad is not None and x.dim() == 2 + len(graph.tensors[name].dims)]
            for name, values in rec.items()}


def measure_signals_batched(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int,
                            seeds: Sequence[int], base_depth: dict | None = None, data=None,
                            derivation: Derivation | None = None,
                            init_independent_of=("depth",)) -> dict[str, list[np.ndarray]]:
    """`measure_signals` at every seed of ``seeds`` in one forward and backward vectorised over the seeds
    (`torch.func.vmap` of the shipped `GraphModel`, its parameters, inputs and targets stacked): per name and layer a
    (seed, batch, positions, features) array. Seed s's parameters, inputs and targets are drawn exactly as
    `measure_signals` draws them at seed s; only the batched arithmetic differs (float64 round-off). A forward that
    draws (dropout) raises (vmap's randomness="error"), as does a loss that draws its targets (`_objective`'s pairwise
    inputs)."""
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of)
    # one pass: which outputs `measure_signals` reports, their shapes and the class count
    _, _, logits, rec, _ = _backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seeds[0],
                                             base_depth=base_depth, data=data, derivation=d,
                                             init_independent_of=init_independent_of)
    signals = [(name, layer, x.shape) for name, values in rec.items() for layer, x in enumerate(values)
               if x.grad is not None and x.dim() == 2 + len(graph.tensors[name].dims)]
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape(base, _ratios_of(ratios), base_depth or {}))
    drawn = []
    for seed in seeds:                              # `_backward_pass`'s draws, in its order
        torch.default_generator.manual_seed(int(seed))    # the CPU's alone: a caller's CUDA draws stay as they are
        params = model.initial_params()
        inputs = _draw_inputs(model, batch, seq, data)
        drawn.append((params, inputs, _draw_targets(data, batch, seq, logits.shape[-1])))
    model.double()
    params = {f"params.{key.replace('.', _Params.DOT)}": torch.stack([p[key] for p, _, _ in drawn]).detach().double()
              for key in drawn[0][0]}
    inputs = {name: torch.stack([x[name] for _, x, _ in drawn]) for name in drawn[0][1]}
    targets = torch.stack([t for _, _, t in drawn])
    probes = {(name, layer): torch.zeros(len(drawn), *shape, dtype=torch.float64) for name, layer, shape in signals}

    def loss(params, inputs, targets, probes):
        model.probes = probes
        (logits,), _ = torch.func.functional_call(model, params, (None,), {"inputs": inputs})
        return _mean_loss(graph, [logits], targets, batch)
    try:
        grads = torch.func.vmap(torch.func.grad(loss, argnums=3))(params, inputs, targets, probes)
    finally:
        model.probes = {}
    out = {name: [] for name in rec}
    for name, layer, _ in signals:
        out[name].append(grads[name, layer].numpy())
    return out


def measure_spectra(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                    base_depth: dict | None = None, data=None, derivation: Derivation | None = None,
                    init_independent_of=("depth",)):
    """The probe of `assumptions.SpectralProbe`: one forward and backward pass of the shipped model (`GraphModel`,
    float64, the loss of `measure_first_step`), recording for every tensor with a position axis the eigenvalues of the
    second-moment matrix of its feature vectors over the batch's uses (activations, and loss gradients with respect to
    them), for the tensors with at most as many features as the batch has uses."""
    from .assumptions import SpectralProbe
    _, _, _, rec, _ = _backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                        base_depth=base_depth, data=data, derivation=derivation,
                                        init_independent_of=init_independent_of)

    def eigenvalues(x):
        """None when the batch has fewer uses than features: the sample covariance then has zero eigenvalues that the
        population's need not (the spectrum is not identified), and the engine keeps the flat default."""
        flat = x.detach().reshape(batch * seq, -1)
        if flat.shape[0] < flat.shape[1]:
            return None
        if not bool(torch.isfinite(flat).all()):
            raise UnsupportedMeasurementError("the spectral probe's features are non-finite")
        return (torch.linalg.svdvals(flat) ** 2 / flat.shape[0]).numpy()
    forward, backward = {}, {}
    for name, values in rec.items():
        tensor = graph.tensors[name]
        for layer, x in enumerate(values):
            if x.dim() != 2 + len(tensor.dims):          # not (batch, positions, *features): a pairwise tensor
                continue
            for table, tensor_ in ((forward, x), (backward, x.grad)):
                spectrum = None if tensor_ is None else eigenvalues(tensor_)
                if spectrum is not None:
                    table[(name, layer)] = spectrum
    return SpectralProbe(forward, backward)


def measure_first_step(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                       base_depth: dict | None = None, groups: Mapping[str, Sequence[str]] | None = None,
                       eta: float = 1e-6, base_eps: float = DEFAULT_EPS,
                       base_betas: tuple[float, float] = DEFAULT_BETAS, data=None, derivation: Derivation | None = None,
                       init_independent_of=("depth",), init_law: InitLaw | str = InitLaw.GAUSSIAN) -> StepMeasure:
    """Measure the first optimizer step of a graph at one shape with the shipped path (`GraphModel`,
    `EngineOptimizer`), in float64 on the mean loss (as `measure`'s step). ``data``: the data's laws
    (`assumptions.DataLaw`: the tokens' unigram law and the targets' law, default uniform); ``groups``: group name ->
    engine parameter names, whose function-space steps are measured (one group stepped at a time). ``eta``: the base
    lr of the measured steps, small enough that the loss is linear in it (the gains are then its first-order
    coefficients). ``base_eps``: the optimizer's damping (times each rule's eps exponent); ``base_betas``: its betas
    (an uncorrected moment's first step reads them). ``init_law``: as `measure`'s."""
    model, inputs = _model_and_inputs(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                      base_depth=base_depth, data=data, derivation=derivation,
                                      init_independent_of=init_independent_of, init_law=init_law)
    masks = _rng_states()
    logits, rec, t_out = _record_pass(graph, model, inputs, batch=batch, seq=seq, data=data)
    dl = rec[t_out.name][0].grad.detach()
    keys = {key: p for key, p in model.params.items() if p.grad is not None}
    grads = {key: p.grad.detach().clone() for key, p in keys.items()}

    def step(active):
        saved = {key: p.detach().clone() for key, p in keys.items()}
        pgroups = param_groups(model, eta, base_eps, optimizer=optimizer, base_betas=base_betas)
        for g in pgroups:
            if g["name"] not in active:
                g["lr"] = 0.0
        EngineOptimizer(pgroups).step()
        _set_rng_states(masks)                      # the same dropout masks as the recorded forward
        with torch.no_grad():
            (after,), _ = model(None, inputs=inputs)
        moved = {key: saved[key] - p.detach() for key, p in keys.items()}
        with torch.no_grad():
            for key, p in keys.items():
                p.copy_(saved[key])
        return moved, after.detach()
    moved, _ = step(set(keys))
    split = lambda key: tuple([key.rsplit("__", 1)[0], int(key.rsplit("__", 1)[1])])  # noqa: E731
    gain = {split(k): float((grads[k] * moved[k]).sum()) / eta for k in keys}
    l1 = {split(k): float(grads[k].abs().sum()) for k in keys}
    f2 = {split(k): float(grads[k].pow(2).sum()) for k in keys}
    fro = {split(k): float(moved[k].norm()) / eta for k in keys}
    aligned, rms = {}, {}
    before = logits.detach()
    dl_norm = float(dl.norm())
    _finite_reading(dl_norm, "the loss gradient's norm")
    if groups and dl_norm == 0:
        raise UnsupportedMeasurementError("the first step's aligned change is undefined at a zero loss gradient")
    for name, params in (groups or {}).items():
        active = {k for k in keys if k.rsplit("__", 1)[0] in set(params)}
        _, after = step(active)
        df = (after - before) / eta
        aligned[name] = float(-(df * dl).sum()) / dl_norm
        rms[name] = float(df.pow(2).mean().sqrt())
    for table, quantity in ((gain, "gain"), (l1, "gradient l1 norm"), (f2, "gradient squared norm"),
                            (fro, "step norm"), (aligned, "aligned change"), (rms, "function-space step RMS")):
        for key, value in table.items():
            _finite_reading(value, f"the first step's {quantity} of {key}")
    return StepMeasure(gain, l1, f2, fro, aligned, rms, _finite_reading(float(dl.pow(2).mean()), "the loss gradient"))


def _ratios_of(ratios: Mapping) -> dict:
    out = AxisRatios()
    out.update(ratios)
    return out
