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
from dataclasses import dataclass, field, fields, is_dataclass, replace
from fractions import Fraction
from contextlib import contextmanager
from functools import cache, cached_property, partial
from types import MappingProxyType
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize
from scipy import stats

from . import provenance, roles
from .assumptions import (BOUNDED_RADIAL_SHARE, CHECKS, DENSE_GRADIENT_SUPPORT, EXACT_CANCELLATION,
                          FIXED_NORM_GROUP_ENTRIES, LOSS_INVARIANT_PARAMETER, NORM_EPS_DOMINANCE, SPREAD_ATTENTION,
                          UNCORRELATED_COPY_GRADIENTS, UNIFORM_IDS, UNREACHED_PARAMETER, USE_POSITIONS,
                          USE_SUM_NONCANCELLATION, ZERO_PRODUCTS, GradientScale, Stated)
from .bounds import LOWER, UPPER, Bound, bounds, rank_one_lifts
from .calculus import (BLOCK_SECOND_MOMENT, CAPPED_RANK_GRADIENT, DAMPING_ABOVE_ROUNDOFF, FULL_RANK_GRADIENT,
                       RANK_ONE_GRADIENT, Optimizer, Transform)
from .claims.updates import NEWTON_SCHULZ_BAND
from .errors import UnsupportedMeasurementError
from .exponents import ONE, Mono, is_mono
from .formats import Format
from .graph import AVERAGED, Graph
from .init_law import InitLaw
from .input_set import further_uses
from .lipschitz import feature_axes, features_last, layout_of
from .liveness import Liveness, Unexecuted, executed, liveness
from .newton_schulz import NEWTON_SCHULZ_LINEAR_GAIN, ORTHOGONAL_LINEAR_BRANCH, ROW_BLOCK_SATURATION
from .onset import gradient_tracked, onset
from .param_geometry import LOOKUP_ENCODINGS, ParamGeometry, is_lookup_input, slice_bounds
from .parameterization import Gauge, MultiplierFree, parameterize
from .parts import GRADIENT_FREE_SLICE, LOSS_INVARIANT_SLICE, gradient_free_parts, slices_of
from .precision.rounding import NORMAL_RANGE, rounding_noise
from .primitives import of
from .primitives.base import OUTPUT, PARAM, Sums, UndeclaredSums, weights_logits
from .primitives.residual import UNCORRELATED_WRITES
from .primitives.softmax import plain_rows
from .rules import coherent_dims, reselects, summed_dims
from .sde import TrainingScale
from .primitives.keymask import objective
from .provenance import backward_regimes_at, scoped, zero_set
from .solve import Derivation, _buffered_updates, derive_for, evaluate_resolved, profiled_reads
from .torch_model import AxisRatios, GraphModel, Shape, _Params, param_groups
from .torch_ops import selection_chooser
from .torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
from .update_norms import DENSE_RANK_ONE_FACTOR
from .frontend import (_MULTIPLIERS, _symbolic_trace, child_path, original_parameter_name, set_multiplier_values,
                       stack_member, stack_stream, stream_inputs)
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
    derived: bool = False       # its offset computed from the derivation: a prediction, else a known miss

    def __post_init__(self):
        if self.side not in (UPPER, LOWER):
            raise ValueError(f"deviation {self.quantity} {self.name}: side {self.side!r}, not {UPPER!r} or {LOWER!r}")
        if self.derived and self.offset is None:
            raise ValueError(f"deviation {self.quantity} {self.name}: derived, but no offset")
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


def misses(checks: Sequence[Check], allowance: float, level: float | None = None) -> list[str]:
    """`gate`'s failures, underpowered ones included (unresolved, so not passed): what `verification.failed` charges."""
    return [*itertools.chain(*gate(checks, allowance, level))]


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
class Miss:
    """A known engine miss along ``axis``: measured exponents there disagree with the derivation's beyond what any
    `Deviation` records (``why``: the mismatches measured and their stated cause). Its runs do not calibrate the fuzz
    gate's band (`experiments.fuzz.gate.calibration_runs`); the conformance gate is unchanged."""
    axis: str
    why: str


@dataclass(frozen=True)
class ConformanceCase:
    """How to measure one primitive (`Primitive.conformance_case`): a small graph using it, measured by `conformance`
    along each of ``axes`` under each optimizer of ``optimizers`` (names from `calculus.transform_named`, so the case
    holds no torch objects), gated by `gate` at a stated finite-size ``allowance``, with the known deviations the
    derivation does not mark (``deviations``, each seen in some run: `stale`; built on use, as a derived offset needs a
    derivation, which `functools.cache` keeps) and its known engine misses (``misses``). ``kwargs`` go to
    `conformance` (base sizes, ratios, batch, seq, seeds, gradient_scale, ...)."""
    graph: object                                   # () -> Graph
    allowance: float
    axes: tuple[str, ...] = ("width",)
    optimizers: tuple[str, ...] = ("adam", "muon")
    kwargs: tuple = ()                              # ((key, value), ...) for `conformance`
    deviations: Callable[[], tuple[Deviation, ...]] = tuple     # built on use (no deviations: `tuple`)
    misses: tuple[Miss, ...] = ()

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


def _expected_objective(t, y, law: torch.Tensor, batch: int):
    """`_objective` integrated exactly over its target, which the data law draws independently of the inputs: a class
    cross-entropy against ``law`` (over the first ``len(law)`` classes), a pairwise one against a uniform visible key."""
    if y.dim() == 3 + len(t.dims):
        rows = y.movedim(2, -1).reshape(-1, y.shape[2])
        finite = torch.isfinite(rows)
        keep = finite.any(dim=1)
        rows, finite = rows[keep], finite[keep]
        logp = torch.log_softmax(rows, -1).where(finite, torch.zeros_like(rows))
        return -(logp.sum(1) / finite.sum(1)).sum() / batch
    if len(t.dims) != 1:
        raise UnsupportedMeasurementError(f"cross-entropy over {t.name}'s {len(t.dims)} feature dims")
    if y.shape[-1] < len(law):
        raise ValueError(f"a target law over {len(law)} classes for {t.name}'s {y.shape[-1]}")
    return -(torch.log_softmax(y, -1)[..., :len(law)] * law.to(y.dtype)).sum() / batch


def _loss_positions(t, y, batch: int) -> int:
    """The positions T of loss input ``t`` (executed value ``y``) the mean runs over: a pairwise input's queries, else
    its lead (non-feature) entries per sequence (1 without a position axis, e.g. after a `position_reduce`)."""
    lead = y.dim() - len(t.dims)
    return y.shape[1] if lead == 3 else math.prod(y.shape[:lead]) // batch


def _mean(graph, logits, batch: int, objective):
    """The sum of every loss input's ``objective`` over the loss inputs' common position count T (`_loss_positions`),
    so the step averages each parameter's uses (`rules.param_activation`). Loss inputs of different position counts
    raise: the T that rescales tensor gradients to the summed loss's would be ambiguous."""
    counts = {_loss_positions(t, y, batch) for t, y in zip(graph.loss_inputs, logits)}
    if len(counts) != 1:
        raise UnsupportedMeasurementError(f"a mean loss over loss inputs of different position counts {sorted(counts)}: "
                                          "the count rescaling tensor gradients to the summed loss is ambiguous")
    return sum(objective(t, y) for t, y in zip(graph.loss_inputs, logits)) / counts.pop()


def mean_loss(graph, logits, targets, batch: int):
    """The mean loss (`_mean`) of every loss input's `_objective`."""
    return _mean(graph, logits, batch, lambda t, y: _objective(t, y, targets, batch))


def expected_loss(graph, logits, law: torch.Tensor, batch: int):
    """`mean_loss` with each objective's target integrated exactly (`_expected_objective`; ``law`` the targets')."""
    return _mean(graph, logits, batch, lambda t, y: _expected_objective(t, y, law, batch))


def at_measurement(graph, base: Mapping[str, int], base_depth: Mapping[str, int], *, batch: int, seq: int):
    """A copy of ``graph`` with a measurement's base counts declared: each dim's ``base`` size (a fixed dim's exact
    extent must agree), each route's exposure re-derived at them (`route.rebase_routes`), each stream's ``base_depth``
    blocks, each matrix use's outer-product terms per step (its input's executed lead entries, `_lead_entries`, times
    its `input_set.further_uses`' base sizes; none recorded where they cannot be counted). A rank "auto" is then read
    at the measured counts (`calculus.read_rank`, which refuses an unknown one)."""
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
    (`Graph.seq`) ``seq``, a traced input's axis its recorded base extent, a dim its base size, an exact extent itself.
    None where an axis has no count at the base, or for pairwise scores whose keys have their own count expression."""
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
        if isinstance(axis, tuple) and axis[0] == "input" and axis[1:] in graph.position_extents:
            return graph.position_extents[axis[1:]][0]      # a traced input's axis: its base extent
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
    one's (`mean_loss`). ``step`` selects the optimizer update to measure: preceding updates use deterministic fresh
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
    earliest = earliest_layer(graph)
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
                mean_loss(graph, logits, targets, batch).backward()
                opt.step()

            inputs, targets = batch_and_targets()
            # the passes before and after the step reuse one top-k selection; the preceding updates do not
            with HeldSelection() as held:
                opt.zero_grad()
                masks = _rng_states()                   # the after-step forward redraws the same random ops (dropout)
                logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
                mean_loss(graph, logits, targets, batch).backward()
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
                        rms = (_first_nonzero([_rms([x.grad], [x]) for x in xs]) if name in earliest
                               else _rms([x.grad for x in xs], xs))
                        acc.setdefault(("grad", name), []).append(count * rms)
                layers: dict[str, list[float]] = {}     # a block parameter's mean square per layer: averaged, or the earliest
                for key, p in model.params.items():
                    if p.grad is not None:
                        layers.setdefault(key.rsplit("__", 1)[0], []).append(p.grad.pow(2).mean().item())
                for name, ms in layers.items():
                    acc.setdefault(("param", name), []).append(float(_first_nonzero(ms) if name in earliest else np.mean(ms)))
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


def earliest_layer(graph) -> frozenset[str]:
    """The tensors and parameters of a block whose stream keeps every block's writes (a depth stack) and is read with
    its scale seen by the loss (`solve.profiled_reads`): the engine reads their gradients at the earliest entries'
    (`Primitive.earliest_gradient`), measured at the earliest layer where they are not identically zero
    (`_first_nonzero`). A block reading its stack only through normalisers has one gradient at every layer."""
    profiled = profiled_reads(graph)
    out: set[str] = set()
    for block in roles.blocks(graph).values():
        if any(op.output.name in profiled for op in block.ops):
            out |= {op.output.name for op in block.ops} | {op.param.name for op in block.ops if op.param is not None}
    return frozenset(out)


def _first_nonzero(values: list[float]) -> float:
    """The first nonzero value (0 if none): block 1's read of one source has a fixed weight, so its query gets no
    gradient, the earliest nondegenerate copy is block 2's."""
    return next((v for v in values if v > 0), 0.0)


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
        """The mean loss (`mean_loss`'s convention) over the batch and positions (`rows`) of the summed returned values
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


NO_COPY = "the model holds no copy of it (zero at init, its op dropped)"     # an empty stored copy list's reason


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
class Stepping:
    """How the user steps the model (`ShippedModel.step`): the base lr, eps, betas and decoupled weight decay (None:
    none), each rendered by its rule, and the format its stepped values are stored in (None: no low-precision one,
    `normal_range` reads none)."""
    base_lr: float = 1e-3
    base_eps: float = DEFAULT_EPS
    base_betas: tuple[float, float] = DEFAULT_BETAS
    base_weight_decay: float | None = None
    storage: Format | None = None


class Stepped(NamedTuple):
    """One stored copy of a parameter over one executed `EngineOptimizer` step from init: its values before and after,
    its loss gradient (None: none reached it), the optimizer's state for it and its param group (None: in none)."""
    label: str
    before: torch.Tensor
    after: torch.Tensor
    grad: torch.Tensor | None
    state: dict
    group: dict | None


def _step(groups: list[dict], stored: Mapping) -> dict:
    """Per parameter of ``stored`` (its copies as (label, leaf) with their loss gradients, or why none is read), its
    copies over one `EngineOptimizer` step of ``groups``, or the reason."""
    optimizer = EngineOptimizer(groups)         # a stiefel group projects its parameters here: the step starts after
    leaves = [p for copies in stored.values() if not isinstance(copies, str) for _, p in copies]
    before = {id(p): p.detach().clone() for p in leaves}
    optimizer.step()
    group_of = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    return {name: copies if isinstance(copies, str) else [
        Stepped(label, before[id(p)], p.detach().clone(), None if p.grad is None else p.grad.detach(),
                optimizer.state[p], group_of.get(id(p))) for label, p in copies] for name, copies in stored.items()}


@dataclass(frozen=True)
class ShippedModel:
    """The shipped model (`GraphModel`) of ``derivation`` at its base build at init, on random batches of ``data``'s
    laws: each dim's declared ``base_size`` updated by ``base``, ``base_depth`` blocks (None: the graph's).
    ``data`` and ``init_law`` are the user's, which the derivation does not record: by default uniform tokens and
    targets (`DataLaw`) and Gaussian entries (the law the init claims are proved for). ``inputs_are_data``: the user
    declares the drawn inputs (standard normal dense entries, ids i.i.d. from ``data``) their data; otherwise a check
    reads only what does not depend on their law (`law_free`). ``stepping``: how `step` steps it."""
    derivation: Derivation
    optimizer: object
    base: Mapping[str, int] | None = None
    base_depth: Mapping[str, int] | None = None
    batch: int = BATCH
    seq: int = SEQ
    data: object = None
    init_law: InitLaw | str = InitLaw.GAUSSIAN
    inputs_are_data: bool = False
    stepping: Stepping = Stepping()
    inputs_read = "drawn inputs (standard normal dense entries, ids i.i.d. from the data law)"     # named by a refutation
    transposed = frozenset()    # engine parameters stored as (fan-in, fan-out): none, its layout is the engine's

    def _base_build(self) -> tuple[dict, Mapping] | str:
        """(each dim's base size, each block's base depth), or why there is no base build."""
        graph = self.derivation.graph
        base = {d.name: d.base_size for d in graph.dims.values() if d.base_size is not None} | dict(self.base or {})
        base_depth = self.base_depth if self.base_depth is not None else graph.base_depths
        missing = [d for d in graph.dims if d not in base] + [s for s in roles.blocks(graph) if s not in base_depth]
        if missing:     # the build sizes every dim and block, not only the checked ops' own
            return f"no base build: no base size for {', '.join(missing)}"
        return base, base_depth

    def _built(self, seed: int, dtype: torch.dtype | None = None) -> tuple | str:
        """(the model at the base build at ``seed`` in ``dtype`` (None: float64), its inputs), or why there is none."""
        build = self._base_build()
        if isinstance(build, str):
            return build
        base, base_depth = build
        graph = self.derivation.graph
        independent = self.derivation.derived_with[0] if self.derivation.derived_with else ()
        model, inputs = _model_and_inputs(graph, self.optimizer, base, {}, batch=self.batch, seq=self.seq, seed=seed,
                                          base_depth=base_depth, data=self.data, derivation=self.derivation,
                                          init_independent_of=independent, init_law=self.init_law)
        if dtype is not None:
            model, inputs = model.to(dtype), {name: x.to(dtype) for name, x in inputs.items()}
        return model, inputs

    def _taped(self, seed: int, run, dtype: torch.dtype | None = None) -> tuple | str:
        """(the tape of ``run(model, inputs)`` at the base build at ``seed``, in ``dtype`` (None: float64): (op, layer,
        inputs, output) per execution, the model), or why there is none."""
        built = self._built(seed, dtype)
        if isinstance(built, str):
            return built
        model, inputs = built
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
        return GradientPass(uses, self._stored(model, params), tuple(drawn[name] for name in sorted(drawn)))

    @staticmethod
    def _stored(model, params) -> dict:
        return {name: [(key, p) for key, p in model.params.items() if key.rsplit("__", 1)[0] == name]
                for name in params}

    def step(self, params, seed: int, dtype: torch.dtype | None = None) -> dict:
        """Per parameter of ``params``: its copies (`Stepped`) over one `EngineOptimizer` step of ``optimizer`` at
        ``stepping`` from init at ``seed`` (in ``dtype``; None: float64) on `gradients`' loss, or why none is read."""
        graph = self.derivation.graph
        taped = self._taped(seed, partial(_record_pass, graph, batch=self.batch, seq=self.seq, data=self.data), dtype)
        if isinstance(taped, str):
            return {name: taped for name in params}
        model, s = taped[1], self.stepping
        groups = param_groups(model, s.base_lr, s.base_eps, optimizer=self.optimizer,
                              base_weight_decay=s.base_weight_decay, base_betas=s.base_betas)
        return _step(groups, self._stored(model, params))

    def parameters(self, ops, seed: int) -> dict:
        """Per op of ``ops`` (each reading a parameter): per layer, (its stored copy at init, the factor per entry its
        use multiplies it by before any parameter map), or why none is read."""
        built = self._built(seed)
        if isinstance(built, str):
            return {op: built for op in ops}
        model = built[0]

        def read(op, layer) -> tuple:
            stored = model.params[model._key(op, layer)].detach()
            return stored, torch.full_like(stored, model.use_multiplier(op))
        return {op: [read(op, layer) for layer in range(model.copies(op))] for op in ops}

    def buffers(self, ops, seed: int) -> dict:
        """Per op of ``ops`` (each reading a per-layer fixed buffer, `GraphModel.fixed_buffer`): its value at each
        layer, or why none is read."""
        built = self._built(seed)
        if isinstance(built, str):
            return {op: built for op in ops}
        model, out = built[0], {}
        for op in ops:
            try:
                out[op] = [model.fixed_buffer(op.attrs["buffer"], layer) for layer in range(model.copies(op))]
            except ValueError as error:     # not loaded: the shipped model holds no values for it
                out[op] = str(error)
        return out

    def run(self, seed: int, edit: Callable | None = None) -> str:
        """Why the user's module is not run: the shipped model is the engine's graph (`UserModule.run`)."""
        return "the shipped model executes the engine's graph, which leaves out what no loss reaches, not the module"

    def undeclared(self, op) -> str | None:
        """Why ``op``'s inputs as executed are no evidence about the user's data (`law_free`); None: they are."""
        return None if self.inputs_are_data else law_free(self.derivation.graph, op)

    def live(self) -> Liveness | str:
        """`liveness` of the base build, or why there is none."""
        built = self._built(0)
        return built if isinstance(built, str) else _live(*built)

    def surrogate(self) -> str | None:
        """Why the loss a `GradientPass` backpropagates is not the user's; None: it is (the cross-entropy on targets
        from ``data``)."""
        return None

    def transform(self, name: str):
        """The transform parameter ``name``'s updates run (`Optimizer.transform_for`)."""
        r = self.derivation.params[name]
        return self.optimizer.transform_for(r.param, r.geometry)

    def predicted_rms(self, seq: int, batch: int) -> dict:
        """`GraphModel.predicted_rms` at the base build (read after `executions` found one)."""
        base, base_depth = self._base_build()
        d = self.derivation
        model = GraphModel(d.graph, d, parameterize(d, self.optimizer), Shape(base, _ratios_of({}), base_depth),
                           init_law=self.init_law)
        return model.predicted_rms(seq, batch=batch)


@dataclass(frozen=True)
class UserModule:
    """The user's module at the trace's base build, initialised by ``rules`` (a fresh instance per seed), on its own
    example inputs: an op's tensors are read at the FX nodes the trace maps them to (`module_conformance`'s), each
    permuted into the executor's layout (`Traced.executed_layouts`); no used parameter or ctx is read (None). A tracing
    example is no data law: ``inputs_are_data`` as `ShippedModel`'s. ``optimizer`` (the descriptor ``rules`` are
    rendered for; None: none given, no `step`) and ``stepping``: how `step` steps it."""
    build: Callable
    example: Callable
    traced: object
    derivation: Derivation
    rules: Mapping
    device: str = "cpu"
    init_law: InitLaw | str = InitLaw.GAUSSIAN
    inputs_are_data: bool = False
    optimizer: object = None
    stepping: Stepping = Stepping()
    inputs_read = "the module's example inputs"

    undeclared = ShippedModel.undeclared

    @property
    def transposed(self) -> set[str]:
        return self.traced.transposed

    def transform(self, name: str):
        """The transform parameter ``name``'s updates run, as its rule records (`Rule.update`)."""
        return self.rules[name].update[0]

    def surrogate(self) -> str | None:
        """Why the loss a `GradientPass` backpropagates (`_ModuleRecorder.loss`: the returned values' mean) is not the
        user's: a returned value with feature axes (logits, not a loss) or none located; None: it is."""
        if found := [node for node, roles in self.traced.loss_roles.items() if "feat" in roles]:
            return f"the module returns {found[0]} with feature axes: the backward reads a surrogate, not its loss"
        return None if self.traced.loss_roles else "no returned value is located: the backward reads no loss"

    def predicted_rms(self, seq: int, batch: int) -> dict:
        """`GraphModel.predicted_rms` of the traced graph at the trace's base build (`Traced.engine_model`); for a
        tensor computed from a parameter the module keeps at its own init (`Traced.kept_init`), why it predicts none."""
        model = self.traced.engine_model(dict(self.traced.bases), self.rules, self.derivation, self.init_law, seq)
        found = model.predicted_rms(seq, batch=batch)
        kept, graph = self.traced.kept_init(), self.traced.graph
        for name in found if kept else ():
            producer = graph.tensors[name].producer
            upstream = () if producer is None else _executed_upstream(graph, producer)
            if read := [o.param.name for o in upstream if o.param is not None and o.param.name in kept]:
                found[name] = f"{read[0]}: {kept[read[0]]}"
        return found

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

    def _instance(self, seed: int, dtype: torch.dtype | None = None) -> tuple:
        """(a fresh instance at ``seed`` initialised by ``rules`` in its traced modes, cast to ``dtype`` (None: as
        built), its example inputs). Within `_held_multipliers`, which its marker multipliers are set in."""
        torch.manual_seed(seed)
        model, inputs = _initialised(self._build().to(self.device), self.example, self.traced, self.derivation,
                                     self.rules, dict(self.traced.bases), self.device, self.init_law)
        if dtype is not None:
            model = model.to(dtype)
            inputs = tuple(x.to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point() else x
                           for x in inputs)
        self.traced.hold_modes(model.eval())
        return model, inputs

    def parameters(self, ops, seed: int) -> dict:
        """As `ShippedModel.parameters`: per module parameter the trace maps to the op's (`Traced.engine_name`), in
        layer order, (its stored tensor, the factor per entry its registered parametrization multiplies it by)."""
        with _held_multipliers():
            model, _ = self._instance(seed)
        named = sorted(((self.traced.layer(name), name, p) for name, p in
                        ((original_parameter_name(n), p) for n, p in model.named_parameters(remove_duplicate=False))),
                       key=lambda item: item[:2])

        def factor(name: str, p) -> torch.Tensor:
            path, _, attribute = name.rpartition(".")
            module, ones = model.get_submodule(path), torch.ones_like(p)
            with torch.no_grad():
                return module.parametrizations[attribute](ones) if parametrize.is_parametrized(module, attribute) \
                    else ones
        return {op: [(p.detach(), factor(name, p)) for _, name, p in named
                     if self.traced.engine_name(name) == op.param.name] or "no module parameter maps to it"
                for op in ops}

    def buffers(self, ops, seed: int) -> dict:
        """As `ShippedModel.buffers`, on a fresh build with two blocks per stack (the trace's depth pair: its base
        build holds one): the module buffers the trace maps to the op's (`Traced.engine_name`), in registration
        order."""
        depths = set(self.traced.stacks.values())
        if not self.traced.build_with_keywords or not depths <= set(self.traced.build_axes):
            return dict.fromkeys(ops, "the module's build takes no depth: its base build holds one block per stack")
        torch.manual_seed(seed)
        model = self.build(**{name: self.traced.bases[name] for name in self.traced.build_axes}
                           | dict.fromkeys(depths, 2))
        named = list(model.named_buffers(remove_duplicate=False))
        return {op: [b for n, b in named if self.traced.engine_name(n) == op.attrs["buffer"]]
                or "no module buffer maps to it" for op in ops}

    def run(self, seed: int, edit: Callable | None = None) -> tuple:
        """(a fresh instance at ``seed`` in float64, changed by ``edit(model)`` if given, the tensors it returns on its
        example, with gradients): the module as the user runs it, no FX recording."""
        with _held_multipliers():
            model, inputs = self._instance(seed, torch.float64)
            if edit is not None:
                edit(model)
            with torch.enable_grad():
                return model, _tensors(model(*inputs))

    def _recorded(self, seed: int, backward: bool, dtype: torch.dtype | None = None):
        """(a fresh instance at ``seed`` run on its example, cast to ``dtype`` (None: as built), its recorder, the
        marker multipliers it ran with); with ``backward`` the mean loss's backward has run (`_ModuleRecorder.loss`;
        why not, where its loss is not located) and every node keeps its value (`_ModuleRecorder.rerun`)."""
        with _held_multipliers():
            model, inputs = self._instance(seed, dtype)
            multipliers = dict(_MULTIPLIERS)
            recorder = _ModuleRecorder(model, inputs, self.traced.stack_outside, keep_values=backward)
            with torch.set_grad_enabled(backward):
                recorder.run(*inputs)
            if backward:
                if unlocated := sorted(set(self.traced.loss_roles) - set(self._base_positions)):
                    return f"no loss located on the module: its loss nodes {unlocated} are not in the executed trace"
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
        placeholders = [n.name for n in recorder.module.graph.nodes if n.op == "placeholder"]
        return GradientPass(uses, self._stored(model, params),
                            tuple(recorder.values.get(n, recorder.ids.get(n)) for n in placeholders))

    def _stored(self, model, params) -> dict:
        return {name: [(n, p) for n, p in model.named_parameters() if self.traced.engine_name(n) == name]
                or "no module parameter maps to it" for name in params}

    def step(self, params, seed: int, dtype: torch.dtype | None = None) -> dict:
        """As `ShippedModel.step`, on `gradients`' loss (in ``dtype``; None: as built), the groups the trace renders
        (`Traced.param_groups`)."""
        if self.optimizer is None:
            return {name: "no optimizer given: the module's step is not executed" for name in params}
        recorded = self._recorded(seed, backward=True, dtype=dtype)
        if isinstance(recorded, str):
            return {name: recorded for name in params}
        model, s = recorded[0], self.stepping
        groups = self.traced.param_groups(model, self.rules, dict(self.traced.bases), s.base_lr, s.base_eps,
                                          optimizer=self.optimizer, base_weight_decay=s.base_weight_decay,
                                          base_betas=s.base_betas)
        return _step(groups, self._stored(model, params))

    def live(self) -> Liveness | str:
        """`liveness` of the trace's graph on the executor at the trace's base sizes, its graph inputs generic (standard
        normal) at the executed shapes the module's example gives them (a position axis the trace does not record
        included; an input no FX node records at the executor's own), or why there is none."""
        graph = self.derivation.graph
        reading = {op: found for op in graph.ops
                   if (found := [i for i, t in enumerate(op.inputs) if t.producer is None])}
        model, inputs = executed(graph, self.traced.base_sizes)
        shapes = {name: x.shape for name, x in inputs.items()}      # an input no FX node records (a generated one)
        for op, runs in self.executions(list(reading), 0).items():
            if not isinstance(runs, str):
                shapes |= {op.inputs[i].name: runs[0][0][i].shape for i in reading[op]}
        generator = torch.Generator().manual_seed(0)
        return _live(model, {name: torch.randn(shape, dtype=torch.float64, generator=generator)
                             for name, shape in shapes.items()})


def _tensors(value) -> list[torch.Tensor]:
    """The tensors in a module's returned ``value``, nested in tuples, lists and dicts, in order."""
    if isinstance(value, torch.Tensor):
        return [value]
    items = value.values() if isinstance(value, Mapping) else value if isinstance(value, (tuple, list)) else ()
    return [t for item in items for t in _tensors(item)]


def _live(model: GraphModel, inputs: Mapping) -> Liveness | str:
    try:
        return liveness(model, inputs=inputs)
    except Unexecuted as error:
        return str(error)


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
        executed = _executions(model, ops, seed)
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


def dense_gradient_support(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.DENSE_GRADIENT_SUPPORT` checked at init (`_dense_support`)."""
    return _dense_support(model, DENSE_GRADIENT_SUPPORT, seeds, first_seed, model.derivation.dead_rows)


dense_gradient_support.checks = CHECKS[dense_gradient_support.__name__]


def block_second_moment(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.BLOCK_SECOND_MOMENT` checked at init: each Adam-mini block's coordinates, as `_dense_support`."""
    return _dense_support(model, BLOCK_SECOND_MOMENT, seeds, first_seed, {})


block_second_moment.checks = CHECKS[block_second_moment.__name__]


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


use_sum_noncancellation.checks = CHECKS[use_sum_noncancellation.__name__]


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


uncorrelated_coordinates.checks = CHECKS[uncorrelated_coordinates.__name__]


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


uncorrelated_writes.checks = CHECKS[uncorrelated_writes.__name__]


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


uncorrelated_copy_gradients.checks = CHECKS[uncorrelated_copy_gradients.__name__]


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
    names = set(CHECKS["uncorrelated_terms"])

    def states(op) -> bool:
        if any(s.name in names for s in of(op).stated(op, d.assumptions)):
            return True
        try:
            return of(op).sums is Sums.DECLARED and any(s.name in names for found in of(op).accumulations(op, d)
                                                        for s in found.assumes)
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


uncorrelated_terms.checks = CHECKS[uncorrelated_terms.__name__]


# exact reads of the base build at init: a site holds (margin inf) or not (0); no statistic, so no null

def _exact(held: bool) -> tuple[float, ...]:
    return (math.inf if held else 0.0,)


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


fixed_norm_group_entries.checks = CHECKS[fixed_norm_group_entries.__name__]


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


def buffers_coincide(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`per-layer buffers coincide` (`solve._buffers_coincide`) read exactly where stated: per buffered update, its
    writes' per-layer buffers (`model.buffers`), each layer's against the first's to one rounding (`_coincidence`,
    holds at 1). Fixed buffers: no step moves them. Deeper builds are its remainder's."""
    d, (name,) = model.derivation, buffers_coincide.checks
    updates = _buffered_updates(d.graph, d.assumptions) if any(s.name == name for s in d.stated) else []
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


buffers_coincide.checks = CHECKS[buffers_coincide.__name__]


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


unreached_parameter.checks = CHECKS[unreached_parameter.__name__]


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


loss_invariant_parameter.checks = CHECKS[loss_invariant_parameter.__name__]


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


loss_invariant_slice.checks = CHECKS[loss_invariant_slice.__name__]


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


def regular_parameter_map(model: ShippedModel | UserModule, *, seed: int = 0) -> CheckReading:
    """`regular map of a constant parameter` read exactly at init on the base build: per op reading its parameter
    through a value-changing map (`Op.value_mapped`), every layer's stored copy holds one constant, its executed
    multiplier is one and the map's f and f' are finite and nonzero there (`_regular`). Steps: its remainder's."""
    d, (name,) = model.derivation, regular_parameter_map.checks
    ops = [op for op in d.graph.ops if op.value_mapped] if any(s.name == name for s in d.stated) else []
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


regular_parameter_map.checks = CHECKS[regular_parameter_map.__name__]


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


loss_reads_all.checks = CHECKS[loss_reads_all.__name__]


def _lead_count(y: torch.Tensor, t) -> int:
    """Executed ``t``'s entries per example off its features (its batch the first axis)."""
    features = {y.dim() + a for a in feature_axes(t)}
    return math.prod(y.shape[a] for a in range(1, y.dim()) if a not in features)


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


use_positions.checks = CHECKS[use_positions.__name__]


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


def full_rank_gradient(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.FULL_RANK_GRADIENT` checked at init (`_rank_reach`)."""
    return _spectrum_check(model, FULL_RANK_GRADIENT, seeds, first_seed, _rank_reach(model, True), terms=True)


full_rank_gradient.checks = CHECKS[full_rank_gradient.__name__]


def capped_rank_gradient(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.CAPPED_RANK_GRADIENT` checked at init (`_rank_reach`): a cap's base value is unspecified, so the
    reading is the largest counted rank the executed counts allow."""
    return _spectrum_check(model, CAPPED_RANK_GRADIENT, seeds, first_seed, _rank_reach(model, False), terms=True)


capped_rank_gradient.checks = CHECKS[capped_rank_gradient.__name__]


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


def rank_one_gradient(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`calculus.RANK_ONE_GRADIENT` checked at init (`_second_at_floor`)."""
    return _spectrum_check(model, RANK_ONE_GRADIENT, seeds, first_seed, _second_at_floor)


rank_one_gradient.checks = CHECKS[rank_one_gradient.__name__]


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


def dense_rank_one_factor(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`update_norms.DENSE_RANK_ONE_FACTOR` checked at init (`_factor_margins`), at the tau and side of the transform
    stating it."""
    def read(name, copies, counted):
        owner = _transform_stating(model.transform(name), DENSE_RANK_ONE_FACTOR)
        return _factor_margins(copies, owner.tau, owner.side)
    return _spectrum_check(model, DENSE_RANK_ONE_FACTOR, seeds, first_seed, read)


dense_rank_one_factor.checks = CHECKS[dense_rank_one_factor.__name__]


def _linear_margin(name, copies, counted):
    """Margin: a^-K over the largest Frobenius-normalised singular value s_1 / ||G||_F (at least 1 / sqrt(r))."""
    found = [((torch.linalg.matrix_norm(high) / torch.linalg.matrix_norm(high, 2)).item() / NEWTON_SCHULZ_LINEAR_GAIN,
              label) for label, high, _ in copies]
    margin, label = min(found)
    return margin, (f"{label}: s_1 / ||G||_F = {1 / (margin * NEWTON_SCHULZ_LINEAR_GAIN):.3g}, above a^-K = "
                    f"{1 / NEWTON_SCHULZ_LINEAR_GAIN:.3g}")


def orthogonal_linear_branch(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`newton_schulz.ORTHOGONAL_LINEAR_BRANCH` checked at init (`_linear_margin`): it holds only where the counted
    rank exceeds a^(2K), so on a base build below that it refutes by arithmetic, which is the reading."""
    return _spectrum_check(model, ORTHOGONAL_LINEAR_BRANCH, seeds, first_seed, _linear_margin)


orthogonal_linear_branch.checks = CHECKS[orthogonal_linear_branch.__name__]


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


row_block_saturation.checks = CHECKS[row_block_saturation.__name__]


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


def damping_above_roundoff(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0,
                           dtype: torch.dtype | None = None) -> CheckReading:
    """`DAMPING_ABOVE_ROUNDOFF` checked on one executed step from init (in ``dtype``, the eigenbasis's working dtype
    following it): per parameter stating it, each seed's `_roundoff_margin`. Exact: no statistic, the floor is the
    executed roundoff itself."""
    return _stepped_reading(model, _params_stating(model.derivation, DAMPING_ABOVE_ROUNDOFF),
                            lambda _, copies: _roundoff_margin(copies), seeds=seeds, first_seed=first_seed, dtype=dtype)


damping_above_roundoff.checks = CHECKS[damping_above_roundoff.__name__]


def _normal_margin(copies: list[Stepped], fmt) -> float | str:
    """The smallest of min nonzero |w + Δ| / min_normal and max / max |w + Δ| over the copies, or why none is read."""
    smallest = math.inf
    for copy in copies:
        x = copy.after.abs().double()
        if len(nonzero := x[x != 0]):
            smallest = min(smallest, nonzero.min().item() / float(fmt.min_normal),
                           float(fmt.max) / nonzero.max().item())
    return "every stepped value is zero" if smallest == math.inf else smallest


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


normal_range.checks = CHECKS[normal_range.__name__]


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


def gradient_free_slice(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`GRADIENT_FREE_SLICE` checked on one executed step from init without weight decay (the decay rule's, which
    the statement sets aside): per parameter stating it, each seed's `_free_rows_margin`. Exact: a gradient-free row
    takes no update at all."""
    undecayed = replace(model, stepping=replace(model.stepping, base_weight_decay=None))
    return _stepped_reading(undecayed, _params_stating(model.derivation, GRADIENT_FREE_SLICE),
                            lambda _, copies: _free_rows_margin(copies), seeds=seeds, first_seed=first_seed)


gradient_free_slice.checks = CHECKS[gradient_free_slice.__name__]


def _zero_product_margin(copies: list[Stepped]) -> float | str:
    """Exact (`_exact`): every copy's loss gradient exactly zero and every stepped value finite; a copy no gradient
    reaches is not read."""
    if unread := next((c.label for c in copies if c.grad is None), None):
        return f"{unread}: no loss gradient reaches it"
    return _exact(all(not c.grad.any() and bool(torch.isfinite(c.after).all()) for c in copies))[0]


def exact_zero_products(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0,
                        dtype: torch.dtype | None = None) -> CheckReading:
    """`assumptions.ZERO_PRODUCTS` checked on one executed step from init (in ``dtype``; None: float64): per parameter
    stating it, each seed's `_zero_product_margin`. Exact: the saddle holds or the state is not finite."""
    return _stepped_reading(model, _params_stating(model.derivation, ZERO_PRODUCTS),
                            lambda _, copies: _zero_product_margin(copies), seeds=seeds, first_seed=first_seed,
                            dtype=dtype)


exact_zero_products.checks = CHECKS[exact_zero_products.__name__]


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


def draw_inputs(model, batch: int, T: int, data=None) -> dict:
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
    return model, draw_inputs(model, batch, seq, data)


def _record_pass(graph, model, inputs, *, batch: int, seq: int, data):
    """One recorded forward and backward pass on random targets (``data``'s laws; the mean loss, `mean_loss`):
    (logits, recording, loss input), the recording holding every activation with its gradient."""
    (logits,), rec = model(None, record=True, retain_grad=True, inputs=inputs)
    (t_out,) = graph.loss_inputs
    mean_loss(graph, [logits], draw_targets(data, batch, seq, logits.shape[-1]), batch).backward()
    return logits, rec, t_out


def backward_pass(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int,
                   base_depth: dict | None, data, derivation: Derivation | None, init_independent_of,
                   init_law: InitLaw | str = InitLaw.GAUSSIAN):
    """`_model_and_inputs` and one `_record_pass`: (model, inputs, logits, recording, loss input)."""
    model, inputs = _model_and_inputs(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                      base_depth=base_depth, data=data, derivation=derivation,
                                      init_independent_of=init_independent_of, init_law=init_law)
    return (model, inputs, *_record_pass(graph, model, inputs, batch=batch, seq=seq, data=data))


def draw_targets(data, batch: int, seq: int, classes: int) -> torch.Tensor:
    """Random (batch, seq) targets from ``data.targets`` (uniform over ``classes`` by default)."""
    if data is None or data.targets is None:
        return torch.randint(0, classes, (batch, seq))
    law = torch.as_tensor(data.targets, dtype=torch.float64)
    return torch.multinomial(law, batch * seq, True).view(batch, seq)


def measure_signals(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int = 0,
                    base_depth: dict | None = None, data=None, derivation: Derivation | None = None,
                    init_independent_of=("depth",)) -> dict[str, list[np.ndarray]]:
    """The backward signals of one pass (`backward_pass`): for every tensor with a position axis, per layer, the loss
    gradient with respect to it as a (batch, positions, features) array."""
    _, _, _, rec, _ = backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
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
    _, _, logits, rec, _ = backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seeds[0],
                                             base_depth=base_depth, data=data, derivation=d,
                                             init_independent_of=init_independent_of)
    signals = [(name, layer, x.shape) for name, values in rec.items() for layer, x in enumerate(values)
               if x.grad is not None and x.dim() == 2 + len(graph.tensors[name].dims)]
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape(base, _ratios_of(ratios), base_depth or {}))
    drawn = []
    for seed in seeds:                              # `backward_pass`'s draws, in its order
        torch.default_generator.manual_seed(int(seed))    # the CPU's alone: a caller's CUDA draws stay as they are
        params = model.initial_params()
        inputs = draw_inputs(model, batch, seq, data)
        drawn.append((params, inputs, draw_targets(data, batch, seq, logits.shape[-1])))
    model.double()
    params = {f"params.{key.replace('.', _Params.DOT)}": torch.stack([p[key] for p, _, _ in drawn]).detach().double()
              for key in drawn[0][0]}
    inputs = {name: torch.stack([x[name] for _, x, _ in drawn]) for name in drawn[0][1]}
    targets = torch.stack([t for _, _, t in drawn])
    probes = {(name, layer): torch.zeros(len(drawn), *shape, dtype=torch.float64) for name, layer, shape in signals}

    def loss(params, inputs, targets, probes):
        model.probes = probes
        (logits,), _ = torch.func.functional_call(model, params, (None,), {"inputs": inputs})
        return mean_loss(graph, [logits], targets, batch)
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
    _, _, _, rec, _ = backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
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
