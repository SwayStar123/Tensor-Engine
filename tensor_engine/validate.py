"""Conformance: measure the scales the engine derives, in torch, and compare exponents.

The engine's exponents are claims about a real computation. This runs a graph through `GraphModel`
at several sizes along one scaling axis and fits, for every tensor and parameter, the log-log slope
of
  * forward:  RMS of each tensor at init (`Derivation.forward`);
  * grad:     RMS of the loss gradient w.r.t. each tensor (`Derivation.grad`);
  * param:    RMS of the gradient w.r.t. each *stored* parameter (multiplier + `ParamResult.grad`);
  * delta:    RMS change of each tensor after one optimizer step with the engine's rules
              (`Derivation.delta`);
  * update:   at the first step, RMS displacement of each stepped *stored* parameter, made effective by its multiplier
              (the derivation's first step, `first_update`: a wrong lr moves it one for one);
  * own:      at the first step, RMS change of a parameter's use outputs from its own step alone (`own_change`);
              undetermined where its executed first steps refute or do not read `FIRST_STEP_ALIGNMENT` (`aligned_rows`);
and reports where the measured slope and the engine's exponent disagree. It is a validation of the
theory (an experiment), never an input to a derivation.

Conventions matching the engine's: the step is the mean loss's (over the batch and the loss's positions,
`torch_model.loss_fn`; on a user's module, `_ModuleRecorder.loss`), the mean over a parameter's uses the rules assume
(`rules.param_activation`) wherever a parameter is used once per loss position; tensor gradients are reported on the
loss summed over the batch and positions (`Derivation.grad`, per output entry its objective's seed, `objectives.seed`);
base_eps is relative to the position-summed loss's gradient at the run's base seq (`BASE_EPS`, held as positions grow),
so the step runs base_eps / seq; block tensors are averaged over layers.
A slope and its standard error come from the seeds (`fit`); finite sizes bias slopes from the exponent, which the gate
(`off`) admits as a stated allowance.
"""
from __future__ import annotations

import ctypes
import gc
import inspect
import itertools
import math
import multiprocessing
import numbers
import os
import signal
import struct
import time
import warnings
from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction
from contextlib import contextmanager
from functools import cache, cached_property, partial, reduce
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from threading import Lock
from types import MappingProxyType
from typing import Callable, Collection, Iterator, Mapping, NamedTuple, Sequence

import numpy as np
import torch
from torch.nn.utils import parametrize
import torch.nn.functional as F
from scipy import stats

from . import finite_width, fork_locks, roles, rule_memo
from .assumptions import (BOUNDED_RADIAL_SHARE, CHECKS, DECAY_STEP_STATIONARITY, DENSE_GRADIENT_SUPPORT,
                          EPS_UPPER_READING, EXACT_CANCELLATION, FIRST_STEP_ALIGNMENT, FIRST_STEP_ROW_SPACE,
                          FLOOR_ROWS_CHECK, PLACED, POOL_OUTPUT_CHECK, PREMISE_CHECKS, SAFE_END, SINKHORN_RANGE_CHECK,
                          SMALL_POLAR_RETRACTION, SPREAD_ATTENTION, UNCROSSED_DAMPING, UNIFORM_IDS, UPPER_ONLY_EPS,
                          USE_SUM_NONCANCELLATION, DataLaw, GradientScale, SpectralProbe, Stated, Structure)
from .bounds import LOWER, UNDETERMINED, UPPER, Bound, _merged, bounds, rank_one_lifts
from .claims.core import growing
from .input_set import further_uses
from .calculus import TANGENT_STEP, Manifold, Optimizer, Stiefel, counts_declared, step_degree, step_one_rank
from .checks import Fired, Passed
from .coefficient_interval import FIELDS, Builds, Factor, limit, render, variants, why as transfer_why
from .errors import (REFUSALS, DerivationError, FrontendError, NoLimit, OpenBranchConstants,
                     UnsupportedMeasurementError)
from .crossover import FLOORED_DIVISOR, Crossover
from .exponents import AxisRatios, ONE, Mono, is_mono, joint, mono_max, mono_min, moved, search_steps_remaining
from .graph import Dim, Graph, Op
from .objectives import law as objective_law
from .objectives import batch_scale, seed as objective_seed
from .init_law import InitLaw
from .lipschitz import layout_of
from .liveness import Liveness, Unexecuted, executed, liveness
from .onset import (changed_alone, gradient_tracked, init_reading, invariant_layers, loss_ignored, null_blocks,
                    null_changes, onset, zero_init_params)
from .param_geometry import LOOKUP_ENCODINGS, ParamGeometry, is_lookup_input, member_share, param_geometry
from .parameterization import (Gauge, MultiplierFree, Rule, at_build, factor_branches, inherited_premises,
                               parameterize)
from .index_maps import position_map
from .primitives import PRIMITIVES, of
from .primitives.base import (Premise, branch_stated, floor_bound, introduced_premises, other_eps, premised_base,
                              weights_logits)
from .primitives.softmax import plain_rows
from .primitives.route import SelectionTail, eps_selections, selects_every_member
from .rules import reselects, update_gains
from .primitives.keymask import objective
from .lineage import WHOLE
from .provenance import backward_regimes_at, init_provenance, scoped, zero_set
from .parts import slices_of
from .sde import Undetermined
from .grad_reading import exact
from .readings import reading, step_one_orders
from .solve import (EARLIEST_DEPTH, Derivation, EpsReading, derive_for, eps_params, eps_remainders, eps_sized_for,
                    evaluate_resolved, executed_eps_readings, rests_on, step_crossovers, unattained_reasons)
from .torch_model import GraphModel, Shape, _Params, _measuring_param_groups
from .torch_ops import selection_chooser
from .torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
from .forward_check import qualified
from .frontend import (_MULTIPLIERS, _canonical, _symbolic_trace, canonical_graph, child_path, node_block,
                       original_parameter_name, stack_member, stack_stream, stream_inputs, trace)
from .fused_reference import module_call, module_parameters, reference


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

    def __enter__(self) -> HeldSelection:
        self.scope = selection_chooser(self.mask)
        self.scope.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.scope.__exit__(*exc)
        if exc[0] is None:
            self.rewind()

    def rewind(self) -> None:
        if self.first_pass is None:
            self.first_pass = self.calls
        elif self.calls != self.first_pass:
            raise RuntimeError(f"a pass made {self.calls} top-k selections, the first pass {self.first_pass}")
        self.calls = 0

    def mask(self, draw) -> torch.Tensor:
        if self.calls == len(self.masks):
            if self.first_pass is not None:
                raise RuntimeError("a pass made more top-k selections than the first pass")
            self.masks.append(draw())
        self.calls += 1
        return self.masks[self.calls - 1]


class ModuleConformance(dict):
    """``{axis: [Check]}`` of `module_conformance`, plus the `Unobservable` quantities it listed, the quantities it
    measured no check of, with why (``unchecked``: {axis: {(quantity, name): reason}}), each stepped class's gradient
    over its float rounding (``signal``: {axis: {name: (outputs, loss)}}, `_gradient_signal`: the largest over the
    seeds, the smallest over the sizes), the parameters it checked unchanged (``unstepped``), the loss it read
    (``loss``) and per axis `FIRST_STEP_ALIGNMENT` as its first steps read it (``alignment``, `aligned_rows`)."""

    def __init__(self):
        super().__init__()
        self.unobservable: list[Unobservable] = []
        self.unchecked: dict[str, dict[tuple[str, str], str]] = {}
        self.signal: dict[str, dict[str, tuple[float, float]]] = {}
        self.ratios: dict[str, tuple[float, ...]] = {}      # each axis's executed size ratios
        self.alignment: dict[str, CheckReading] = {}        # each axis's `FIRST_STEP_ALIGNMENT` on its first steps
        # each test's level: `ERROR_RATE` split over the call's tests on every axis, frozen by a pilot (`confirmed`)
        self.level: float | None = None
        self.unstepped: dict = {}       # the derivation's unstepped parameters (`Derivation.unstepped`): held fixed
        self.gradient_scale = GradientScale.INIT    # the reading the first-step gradients were compared with
        self.loss: str | None = None    # the loss the gradients and updates read (`_loss_read`)
        # per axis, (class, coefficient) -> how its step coefficient executed at its interval's safe end (`Executed`)
        self.transfers: dict[str, dict[tuple[str, str], str]] = {}
        # per axis, the second sweep's choice (`PastSweep`), and its run past every meeting the first sweep crosses
        # (`past`)
        self.sweeps: dict[str, PastSweep] = {}
        self.past: dict[str, ModuleConformance] = {}


# Finite-size allowance (`off`): how far a slope at a case's small sizes may sit from its exponent (subleading terms).
SMALL_SIZES = 0.25
# Bounds the rate of failing a correct engine through a test rejecting: split Bonferroni over a run's tests (`n_tests`,
# `gate`; `ModuleConformance.level`: a call's on every axis); per run, so a suite of runs fails some correct check more
# often. It does not cover failing to reject (power, 1 - POWER per test) or a check failing as underpowered. A
# deviation's "seen" is a powered point estimate beyond the allowance (`stale`), not a test at this rate.
ERROR_RATE = 0.05
# The exponent departure a check must see beyond the allowance (`Check.seeds_needed`, `coverage.identified`), and the
# power it must have against it.
DEPARTURE = 0.25
POWER = 0.8
# A gradient's float64 over float32 RMS below this is rounding residue (`_gradient_signal`): the geometric midpoint of a
# real gradient's 1 and residue's eps64 / eps32.
SIGNAL_FLOOR = math.sqrt(torch.finfo(torch.float64).eps / torch.finfo(torch.float32).eps)


@cache
def t_ppf(q: float, df: float) -> float:
    """Student t's ``q`` quantile at ``df`` degrees of freedom, cached: the gates ask a few of them many times."""
    return float(stats.t.ppf(q, df))


@cache
def t_isf(q: float, df: float) -> float:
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
    tripwire, not a bound: nothing derives it. ``derived``: an offset the theory computes (a prediction, not a known
    miss); ``premises``: what it is derived under, applied only in runs stating every one (`expect`) and checked by
    them, not by being seen (`stale`)."""
    quantity: str
    name: str
    side: str
    why: str
    axis: str | None = None
    rests_on: Stated | None = None
    offset: float | None = None
    cap: float | None = None
    derived: bool = False       # its offset computed from the derivation: a prediction, else a known miss
    premises: tuple[Stated, ...] = ()   # a derived offset's premises: a run not stating one refuses it (`expect`)

    def __post_init__(self) -> None:
        if self.side not in (UPPER, LOWER):
            raise ValueError(f"deviation {self.quantity} {self.name}: side {self.side!r}, not {UPPER!r} or {LOWER!r}")
        if self.derived and self.offset is None:
            raise ValueError(f"deviation {self.quantity} {self.name}: derived, but no offset")
        if self.offset is not None and self.cap is not None:
            raise ValueError(f"deviation {self.quantity} {self.name}: an offset or a cap, not both")
        if self.offset is not None and (not math.isfinite(self.offset) or self.offset == 0
                                        or (self.offset < 0) != (self.side == UPPER)):
            raise ValueError(f"deviation {self.quantity} {self.name}: offset {self.offset} not on its {self.side} side")
        if self.cap is not None and not 0 < self.cap < math.inf:
            raise ValueError(f"deviation {self.quantity} {self.name}: cap {self.cap} not positive and finite")
        if self.premises and not self.derived:
            raise ValueError(f"deviation {self.quantity} {self.name}: premises, but not derived")

    @property
    def bounded(self) -> bool:
        return self.offset is not None or self.cap is not None


class Unresolved(Enum):
    """Why a row measured is not read (`Check.unresolved`): recoverable at other sizes, unlike a status the derivation
    sets."""
    CROSSOVER = "measured across a crossover of its derived exponent"
    FIRST_STEP_CROSSOVER = "measured across its first step's crossover"
    MIXED_ROUNDOFF = "its units unread at roundoff differ across the ratios or seeds"
    UNPLACED = "an open coefficient reaching it has no meeting a run could pass"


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
    unresolved: frozenset[Unresolved] = frozenset()     # an undetermined row's coverage lost (measured, not read)
    refuted: str | None = None      # a stated premise its executed run refutes (`aligned_rows`): it fails
    ceiling: float | None = None    # a lower bound's far edge (a damped row's larger step reading): gated above
    incomplete: str | None = None   # what the check cannot cover (a damped row's sizing reading outside its steps)
    unmeasured: str | None = None   # a damped row's units not read (at roundoff, no held-out choice): never a pass
    uncalibrated: str | None = None     # finite-window null missing: measurement only, no agreement/separation gate
    share: float = 1.0      # the seeds' effective share (`fit`): the margin's Student t has share n - 1 df at n seeds
    # its seeds pool a copy count varying along the axis (`seed_slopes`): gated at the same level, which its tails
    # exceed (`POOLED_TAILS`); shown in its message only
    pooled: bool = False
    crossings: tuple = ()   # the crossovers an undetermined row was measured across (`Crossover`; the second sweep's)
    spread: tuple[float, float] = (0.0, 0.0)    # its slope's shift by an lr executed off its rule (`_transfer_spread`)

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
        widened to its cap on its side, open on a one-sided gate's side, widened by a bound's slack on its closed one (an
        upper bound's also raised by its raising lift, `bounds._merged`), then by its ``spread``."""
        self._require_calibrated()
        dev = self.expected
        if dev is not None and dev.offset is not None:
            low, high = dev.offset - allowance, dev.offset + allowance
        elif dev is not None and dev.cap is not None:
            if dev.cap < allowance:
                raise ValueError(f"deviation {dev.quantity} {dev.name}: cap {dev.cap} below the allowance {allowance}")
            low, high = (-dev.cap, allowance) if dev.side == UPPER else (-allowance, dev.cap)
        else:
            raised = max(self.bound.lift or 0, 0) if self.side == UPPER and self.bound is not None else 0
            slack = self.bound.slack if dev is None and self.bound is not None else 0.0
            low, high = (-math.inf if self.side == UPPER else -allowance - slack,
                         math.inf if self.side == LOWER else allowance + raised + slack)
        return low + self.spread[0], high + self.spread[1]

    def acceptance(self, allowance: float) -> tuple[float, float]:
        """The errors its gate accepts before the margin (`failure`): its band cut by an upper bound's attained floor
        and a lower bound's ceiling, each at the allowance and its spread."""
        low, high = self.band(allowance)
        if self.floor is not None:
            low = max(low, self.floor - self.engine + self.spread[0] - allowance)
        if self.ceiling is not None:
            high = min(high, self.ceiling - self.engine + self.spread[1] + allowance)
        return low, high

    def unfaulted(self) -> tuple[float, float]:
        """The true errors the theory lets a correct row hold, noise aside: a deviation's offset, up to its cap on its
        side, or its whole side if unbounded; a bound's whole open side down to its floor (up to its ceiling) and up to
        its raising lift and slack on its closed one; else 0; widened by its ``spread``."""
        dev = self.expected
        if dev is not None and dev.offset is not None:
            low = high = dev.offset
        elif dev is not None and dev.cap is not None:
            low, high = (-dev.cap, 0.0) if dev.side == UPPER else (0.0, dev.cap)
        elif dev is not None:
            low, high = (-math.inf, 0.0) if dev.side == UPPER else (0.0, math.inf)
        elif self.side == UPPER:
            low = -math.inf if self.floor is None else self.floor - self.engine
            high = max(self.bound.lift or 0, 0) + self.bound.slack
        elif self.side == LOWER:
            low, high = -self.bound.slack, math.inf if self.ceiling is None else self.ceiling - self.engine
        else:
            low = high = 0.0
        return low + self.spread[0], high + self.spread[1]

    def margin(self, level: float, seeds: int | None = None) -> float:
        """k se at ``seeds`` (default: the check's), k the Student-t quantile at ``level`` with share n - 1 degrees of
        freedom (`_df`), one-sided for a bound or a deviation."""
        self._require_calibrated()
        n = seeds or self.seeds
        if n < 2:
            raise ValueError(f"{self.quantity} {self.name}: fewer than two seeds give no standard error, so no gate")
        return t_ppf(self._quantile(level), self._df(n)) * self.se * math.sqrt(self.seeds / n)

    def _df(self, n) -> np.ndarray:
        return seed_df(self.share, n)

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
            hits = np.flatnonzero(stats.t.ppf(self._quantile(level), self._df(n)) * self.se * np.sqrt(self.seeds / n)
                                  <= allowance)
            if hits.size:
                count = int(n[hits[0]])
                while self.margin(level, count) > allowance:
                    count += 1
                while count > self.seeds + 1 and self.margin(level, count - 1) <= allowance:
                    count -= 1
                return count
            start = int(n[-1]) + 1

    def power(self, departure: float, level: float, seeds: int | None = None) -> float:
        """The chance its gate fails a true error ``departure`` beyond the allowance on a closed side, at ``seeds``
        (default: the check's) and this spread (noncentral t: the slope's mean over seeds read as normal)."""
        self._require_calibrated()
        n = seeds or self.seeds
        if n < 2 or not self.se >= 0:
            raise ValueError(f"{self.quantity} {self.name}: no standard error at {n} seeds, so no power")
        if self.se == 0:        # the same slope at every seed: any departure beyond the allowance fails it
            return 1.0
        df = self._df(n)        # the gate's (`margin`): Kish-effective seeds for a pooled check
        return float(stats.nct.sf(t_ppf(self._quantile(level), df), df,
                                  departure / (self.se * math.sqrt(self.seeds / n))))

    def seeds_for(self, departure: float, power: float, level: float, cap: int) -> int | None:
        """The fewest seeds (at least 2) giving its gate ``power`` against ``departure`` at this spread (power rises with
        the seeds: bisected); None beyond ``cap``."""
        if self.power(departure, level, cap) < power:
            return None
        low, high = 1, cap          # power(low) < power <= power(high)
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (low, middle) if middle >= 2 and self.power(departure, level, middle) >= power else (middle, high)
        return high

    def failure(self, allowance: float, level: float) -> str | None:
        """Why the check fails at a finite-size ``allowance`` plus its margin (`margin`) on a closed side; None if it
        passes. An undetermined row fails as its named status, any other NaN slope as one; an upper bound's floor is
        gated from below the same way, whatever else is open."""
        margin = self.margin(level)       # fewer than two seeds raise: no gate
        if self.undetermined is not None:
            return str(self)
        if math.isnan(self.error) or math.isnan(self.se):
            return f"{self}: NaN slope"
        low, high = self.band(allowance)
        if self.error < low - margin or self.error > high + margin:
            return str(self)
        low, high = self.acceptance(allowance)
        if self.error < low - margin:
            return f"{self}: below its attained floor {self.floor:+.2f}"
        if self.error > high + margin:
            return f"{self}: above its ceiling {self.ceiling:+.2f}"
        return None

    def seen(self, allowance: float, level: float) -> Fired:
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
                f"se {self.se:.3f}{side}" + (f" (uncalibrated: {self.uncalibrated})" if self.uncalibrated else "")
                + (f" (incomplete: {self.incomplete})" if self.incomplete else "")
                + (f" ({self.unmeasured})" if self.unmeasured else "")
                + (f" (pooled: {POOLED_TAILS})" if self.pooled else "")
                + (f" (a safe-end lr shifts it by [{self.spread[0]:+.2f}, {self.spread[1]:+.2f}])" if any(self.spread)
                   else ""))


@dataclass(frozen=True)
class Finding:
    """A deterministic check: no slope, no seeds, so no margin and no power; ``failed``: why it fails (None: passes);
    ``unexpected_zero``: it fails as exactly zero at every ratio where the derivation predicts no structural zero."""
    quantity: str
    name: str
    evidence: str
    failed: str | None = None
    unexpected_zero: bool = False
    floor = expected = bound = undetermined = refuted = uncalibrated = side = unmeasured = None
    unresolved = frozenset()

    def failure(self, allowance: float, level: float) -> str | None:
        return None if self.failed is None else str(self)

    def seeds_needed(self, allowance: float, level: float) -> None:
        return None

    def __str__(self) -> str:
        return f"{self.quantity:7s} {self.name:16s} {self.evidence}" + (f": {self.failed}" if self.failed else "")


def zero_seed(quantity: str, name: str, seeds, axis: str) -> UnsupportedMeasurementError:
    """The refusal of a row one seed of which is exactly zero where the seed mean is not (`_checks`)."""
    return UnsupportedMeasurementError(f"{quantity} {name}: a seed's RMS is zero, so it has no log-slope: {seeds} "
                                       f"along {axis}")


def n_tests(checks: Sequence[Check | Finding]) -> int:
    """The statistical tests ``checks`` run: one each, plus one for each far edge (a floor, a ceiling: second tests),
    none for a deterministic `Finding`."""
    return sum(0 if isinstance(c, Finding) else 1 + (c.floor is not None) + (c.ceiling is not None) for c in checks)


def gate(checks: Sequence[Check], allowance: float, level: float | None = None) -> tuple[list[str], list[str]]:
    """The checks failing at a finite-size ``allowance`` (`Check.failure`, underpowered or not) or refuting a stated
    premise (`Check.refuted`), and the others unresolved: undetermined ones (no exponent to compare, so never a
    failure), underpowered ones (k se above the allowance: their noise would hide a deviation it admits) with the seeds
    the power rule needs, and a damped row with units it could not read (`Check.unmeasured`); k from ``level`` (default
    ERROR_RATE split over the tests, `n_tests`, `Check.margin`). An upper bound's floor and a lower bound's ceiling are
    second one-sided tests at the same level, so they count in that split. A pooled row (`Check.pooled`) is gated at
    it too, though its tails exceed it (`POOLED_TAILS`)."""
    level = ERROR_RATE / max(n_tests(checks), 1) if level is None else level
    failing, unresolved = [], []
    for c in checks:
        if c.refuted is not None:
            failing.append(str(c))
        elif c.undetermined is not None:
            unresolved.append(str(c))
        elif (f := c.failure(allowance, level)) is not None:
            failing.append(f)
        elif (n := c.seeds_needed(allowance, level)) is not None:
            unresolved.append(f"{c}: underpowered, k se {c.margin(level):.2f} > allowance {allowance:.2f}: "
                              f"needs ~{n} seeds")
        elif c.unmeasured is not None:
            unresolved.append(str(c))
    return failing, unresolved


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
    `Deviation.rests_on`) attached; one naming no check raises (a misspelt expectation; a damped one of a parameter
    measured without eps does not apply), as does one on a derived bound's side (the derivation already allows it)
    unless `Deviation.derived` (a two-sided prediction refining it), and a derived offset whose premises the run does
    not state. An open side of a parameter's gradient row opens its damped row's too: eps is sized on that gradient
    (`solve.eps_readings`; an offset or cap scales with the damped quantity's degree, so a case states those itself)."""
    by_key = {(c.quantity, c.name): c for c in checks}
    for dev in deviations:
        if dev.axis not in (None, axis):
            continue
        check = by_key.get((dev.quantity, dev.name))
        if check is None and dev.quantity == "damped" and ("param", dev.name) in by_key:
            continue        # no eps under this run's optimizer: `_checks` holds the damped rows to `eps_params`
        if check is None:
            raise ValueError(f"deviation {dev.quantity} {dev.name}: no such check along {axis}")
        if dev.rests_on is not None and dev.rests_on not in check.stated:
            continue
        if check.bound is not None and check.bound.side == dev.side and not dev.derived:
            raise ValueError(f"deviation {dev.quantity} {dev.name}: the derivation marks it ({check.bound.why})")
        if missing := [p.name for p in dev.premises if p not in check.stated]:
            raise ValueError(f"deviation {dev.quantity} {dev.name}: its offset is derived under {missing}, which "
                             "this run does not state")
        by_key[dev.quantity, dev.name] = replace(check, expected=dev)
        damped = by_key.get(("damped", dev.name))
        if (dev.quantity == "param" and not dev.bounded and damped is not None and damped.expected is None
                and (damped.bound is None or damped.bound.side != dev.side)):
            by_key["damped", dev.name] = replace(damped, expected=replace(dev, quantity="damped"))
    return list(by_key.values())


def stale(runs: Sequence[Sequence[Check]], deviations: Sequence[Deviation], allowance: float) -> list[Deviation]:
    """The deviations seen (`Check.seen`, at each run's `gate` level) in none of ``runs`` (checks with the deviations
    attached, `expect`), except offsets derived under premises (`Deviation.premises`), which their runs check."""
    seen = {c.expected for checks in runs for c in checks
            if c.expected is not None and c.seen(allowance, ERROR_RATE / max(n_tests(checks), 1))}
    return [dev for dev in deviations if dev not in seen and not dev.premises]


@dataclass(frozen=True)
class Miss:
    """A known engine miss along ``axis``: measured exponents there disagree with the derivation's beyond what any
    `Deviation` records (``why``: the mismatches measured and their stated cause). Its runs do not calibrate the fuzz
    gate's band (`experiments.fuzz.gate.calibration_runs`); the conformance gate is unchanged."""
    axis: str
    why: str


def first_step_rows(step: int, positions: Mono, axis: str) -> bool:
    """Whether `measure` records the first-step rows (update, own): the first update, its positions fixed along
    ``axis`` (the derivation's use counts)."""
    return step == 1 and positions.get(axis) == 0


@dataclass(frozen=True)
class ConformanceCase:
    """How to measure one primitive (`Primitive.conformance_case`): a small graph using it, measured by `conformance`
    along each of ``axes`` under each optimizer of ``optimizers`` (names from `calculus.transform_named`, so the case
    holds no torch objects), gated by `gate` at a stated finite-size ``allowance``, with the known deviations the
    derivation does not mark (``deviations``, each seen in some run: `stale`; built on use, as a derived offset needs a
    derivation, which `functools.cache` keeps) and its known engine misses (``misses``). ``kwargs`` go to
    `conformance` (base sizes, ratios, batch, seq, seeds, gradient_scale, ...), ``by_axis`` a run's own."""
    graph: object                                   # () -> Graph
    allowance: float
    axes: tuple[str, ...] = ("width",)
    optimizers: tuple[str, ...] = ("adam", "muon")
    kwargs: tuple = ()                              # ((key, value), ...) for `conformance`
    deviations: Callable[[], tuple[Deviation, ...]] = tuple     # built on use (no deviations: `tuple`)
    misses: tuple[Miss, ...] = ()
    by_axis: tuple = ()                             # ((axis, ((key, value), ...)), ...): a run's own `kwargs`

    def kwargs_for(self, axis: str) -> dict:
        """The `conformance` arguments of the run along ``axis``: ``kwargs`` with its ``by_axis`` entries."""
        return {**dict(self.kwargs), **dict(dict(self.by_axis).get(axis, ()))}

    def measure(self, axis: str, optimizer) -> list[Check]:
        """One run's checks, the deviations along ``axis`` attached."""
        graph = self.graph()
        kwargs = self.kwargs_for(axis)
        step = kwargs.get("step", 1)
        if not (expected := expected_quantities(graph, first_pass=step == 1, first_step=first_step_rows(
                step, kwargs.get("positions", ONE), axis))):
            raise ValueError("a conformance case must have at least one expected quantity")
        checks = conformance(graph, optimizer, axis, allowance=self.allowance, **kwargs)
        if (got := measured(checks)) != expected:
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


def _null_flags(d: Derivation, step: int) -> dict[tuple[str, str], tuple[bool, ...]]:
    """Per parameter row, whether its gradient cancels at each block (the last: every later one) at the measured
    ``step``'s pass: at init `onset.null_blocks`; later only a parameter the loss ignores there at every step
    (`onset.invariant_layers`)."""
    if step == 1:
        return null_blocks(d.graph, zero_init_params(d))
    return {("param", p): found.layers for p, found in invariant_layers(d.graph).items()
            if any(found.layers) and not all(found.layers)}


def _change_rms(key, changes: list, flags) -> tuple[float, int] | None:
    """A change row's RMS over its live blocks (``changes``: one per block, in block order; ``flags``:
    `onset.null_changes`, a null block's change the propagated one alone, not the typical layer's) and their count;
    None where no executed block is live."""
    if key not in flags:
        return _rms(changes), len(changes)
    null = flags[key]
    live = [_rms([x]) ** 2 for b, x in enumerate(changes) if not null[min(b, len(null) - 1)]]
    return (math.sqrt(float(np.mean(live))), len(live)) if live else None


def _slices_unrecorded(stepper, positions: Mapping, changed_null: dict, residues: dict) -> frozenset[str]:
    """The row slices of ``changed_null`` whose gradient the training backward the step is built from does not record;
    every other slice's null blocks go into ``residues`` (checked to cancel, `_cancellations`). A slice whose every
    block is null has no live scale to check against, and the rows resting on it have no live block (`_change_rms`)."""
    found = {key: _recorded_values(stepper, key[1], *positions[key[1]]) for key in changed_null if key[0] == "grad"}
    missing = frozenset(key[1] for key, xs in found.items() if any(x.grad is None for x in xs))
    for key, xs in found.items():
        if key[1] not in missing and not all(changed_null[key][min(b, len(changed_null[key]) - 1)]
                                             for b in range(len(xs))):
            _live_blocks(key, {b: _rms([x.grad], [x]) ** 2 for b, x in enumerate(xs)}, changed_null, residues)
    return missing


def _without_slices(changed_null: dict, rests: Mapping[str, frozenset[str]], missing: frozenset[str], why: str,
                    unchecked: dict) -> dict:
    """``changed_null`` without the ``missing`` row slices and the change rows resting on any of them, each of which
    goes into ``unchecked`` with ``why`` (its null blocks cannot be left out); other rows keep theirs."""
    lost = {("delta", t) for t, slices in rests.items() if slices & missing} & set(changed_null)
    unchecked.update(dict.fromkeys(lost, f"some executed block's change is the propagated one alone, and {why}"))
    return {key: null for key, null in changed_null.items()
            if key not in lost and not (key[0] == "grad" and key[1] in missing)}


def _live_blocks(key, by_block: Mapping[int, float], flags, residues: dict) -> list[float]:
    """The mean squares of ``key``'s live blocks, in block order (``by_block``: block -> mean square; ``flags``:
    `_null_flags`); each null block's RMS relative to theirs goes into ``residues`` under (*key, block), the largest.
    A non-finite block raises before any is pooled or left out."""
    blocks = sorted(by_block)
    if not all(math.isfinite(v) for v in by_block.values()):
        raise UnsupportedMeasurementError(f"{key}: non-finite block mean squares {by_block}")
    null = flags.get(key)
    if null is None:
        return [by_block[b] for b in blocks]
    dead = {b: null[min(b, len(null) - 1)] for b in blocks}
    live = [by_block[b] for b in blocks if not dead[b]]
    if not live:
        raise ValueError(f"{key}: the derivation calls every executed block {blocks} null {null}")
    scale = float(np.mean(live))
    for b in blocks:
        if dead[b]:
            v = by_block[b]
            residue = math.sqrt(v / scale) if scale > 0 else math.inf if v > 0 else 0.0
            residues[(*key, b)] = max(residues.get((*key, b), 0.0), residue)
    return live


def _pooled(key, by_block: Mapping[int, float], flags, residues: dict, earliest: bool) -> tuple[float, int]:
    """A parameter's row's (``key``: its gradient's or its displacement's) seed value and pooled copy count: the mean
    over the blocks its gradient row calls live (`_live_blocks`), or the earliest nonzero one where the compared reading
    selects it (`earliest_on`)."""
    null = flags.get(("param", key[1]))
    live = _live_blocks(key, by_block, {} if null is None else {key: null}, residues)
    return (float(_first_nonzero(live)), 1) if earliest else (float(np.mean(live)), len(live))


def _retraction_share(group: dict, p: torch.Tensor, before: torch.Tensor) -> float | None:
    """A radially retracted sphere group's largest step over its radius before its retraction (a row's, per row), at
    the gradient ``p`` holds: the executed lr for a normalised step (lr x radius by construction), else the raw step
    replayed off the sphere. None for any other group (off a sphere, a tangent step, a Stiefel retraction)."""
    if not group["sphere"] or group["step"] == "tangent" or group.get("constraint") is not None:
        return None
    if group["step"] == "normalized":
        return group["lr"]
    replay = torch.nn.Parameter(before.clone())
    replay.grad = p.grad
    # off the sphere its contract records: the replay measures the raw step, so it carries no contract
    off = {key: value for key, value in group.items() if key != "contract"}
    EngineOptimizer([{**off, "params": [replay], "sphere": False, "constraint": None}]).step()
    members, rows = EngineOptimizer._members(group, before)

    def norms(t) -> list[torch.Tensor]:
        return [EngineOptimizer._norms(m, group["per"], group["side"]).double()
                for m in t.detach().reshape(members, rows, -1)]
    return max(float((step / weight).max()) for step, weight in zip(norms(replay - before), norms(before)))


# A cancellation leaves a float64 residue of order eps64 relative to its terms, a live block a value of order the live
# blocks': the geometric middle, for terms within a few orders of the live blocks' scale.
NULL_RESIDUE = math.sqrt(torch.finfo(torch.float64).eps)


@dataclass(frozen=True)
class NullCheck:
    """The blocks left out of pooled rows as null (`_null_flags`), each checked a cancellation in float64 at ``seeds``
    only (every ratio): per (quantity, name, block), its largest RMS over the live blocks' there, at most
    `NULL_RESIDUE`. The other seeds' left-out blocks are checked finite only (`_live_blocks`). ``run``: the
    measurement's (axis, ratios, step), all a reuse (`_cancellations`) must match."""
    residues: Mapping[tuple[str, str, int], float] = field(default_factory=lambda: MappingProxyType({}))
    seeds: tuple[int, ...] = ()
    run: tuple[str, tuple[float, ...], int] | tuple[()] = ()


def _cancellations(residues: dict, seeds: tuple[int, ...], run: tuple[str, tuple[float, ...], int],
                   rerun: Callable[[], "Executed"], earlier: NullCheck | None) -> NullCheck:
    """``residues`` (`_live_blocks`, over the ``seeds`` run at every ratio) checked to be cancellations in float64: as
    run, else ``earlier``'s check of the same blocks and ``run`` (axis, ratios, step), else by ``rerun``
    (re-measured there at the first seed alone); a residue above `NULL_RESIDUE` is a block the derivation wrongly
    calls null, and raises."""
    if not residues:
        return NullCheck()
    dtype = torch.get_default_dtype()
    if dtype == torch.float64:
        if live := {key: value for key, value in residues.items() if not value <= NULL_RESIDUE}:
            raise ValueError(f"blocks the derivation calls null (a cancellation at that block's copies) measure live, "
                             f"RMS over the live blocks' in float64 above {NULL_RESIDUE:.1e}: {live}")
        return NullCheck(MappingProxyType(dict(residues)), seeds, run)
    if earlier is not None and earlier.run == run and set(earlier.residues) == set(residues):
        return earlier
    torch.set_default_dtype(torch.float64)
    try:
        found = rerun().nulls
    except RuntimeError as error:       # e.g. a module fixing a float32 dtype
        raise UnsupportedMeasurementError(f"null blocks {sorted(residues)}: their float64 cancellation check does "
                                          f"not run: {error}") from error
    finally:
        torch.set_default_dtype(dtype)
    if unread := sorted(set(residues) - set(found.residues)):
        raise UnsupportedMeasurementError(f"null blocks {unread}: left out in float32, but the float64 rerun records "
                                          "no cancellation of them")
    return found


def _change(after, before) -> torch.Tensor:
    """``after - before`` with -inf where either is -inf (`_rms` leaves those out): a key mask's masked scores do not
    move, and ``-inf - -inf`` would be NaN. (Other -inf tensors are left out the same way.)"""
    masked = torch.isneginf(after) | torch.isneginf(before)
    return torch.where(masked, after.new_tensor(-math.inf), after - before)


def _positions(seq: int, positions: Mono, ratios) -> int:
    """The number of positions executed: ``seq`` scaled by how the positions grow."""
    return positions.count(ratios, seq)


def _inputs(graph, shape: Shape, batch: int, T: int) -> dict:
    """A random value of every graph input, drawn from its encoding (`torch_ops.ENCODINGS`) in graph order: ids
    uniform over the first dim of an input built from ids (one-hot; computed ids through their map, `graph.IdMap`), the
    position index, unit Gaussian dense features."""
    from .torch_ops import ENCODINGS, input_ids, token_range
    values = {}
    for t in (t for t in graph.tensors.values() if t.producer is None):
        build = ENCODINGS[t.encoding].build
        if build is None:
            values[t.name] = torch.randn(batch, T, *(shape.size(graph, d.name) for d in t.dims))
            continue
        size_of = partial(shape.dim_size, graph)
        from_ids = ENCODINGS[t.encoding].from_ids
        ids = (input_ids(t, torch.randint(0, token_range(t, size_of), (batch, T)), size_of) if from_ids
               else torch.zeros(batch, T, dtype=torch.long))
        values[t.name] = build(ids, size_of(t.dims[0]))
    return values


def _classes(graph, shape: Shape) -> int:
    """The number of classes of the cross-entropy loss: the size of the loss input's (single) feature dim."""
    (logits,) = graph.loss_inputs
    if len(logits.dims) != 1:
        raise UnsupportedMeasurementError(f"cross-entropy over {logits.name}'s {len(logits.dims)} feature dims")
    return shape.size(graph, logits.dims[0].name)


def _objective(graph, t, y, targets, batch: int) -> torch.Tensor:
    """The loss of one loss input ``t`` (executed value ``y``) under its objective's law (`objectives.law`), summed over
    its feature entries and positions and averaged over the batch: cross-entropy over its classes (its one feature dim)
    against ``targets`` (uniform random classes, drawn now if None; the first positions if ``y`` has fewer, e.g. after a
    `pool`), or, for a pairwise (batch, queries, keys, *dims) tensor such as a top-k selector's scores
    (`keymask.objective`), over the keys against a uniform random visible (finite) key per row (`_visible_rows`, rows
    without one left out); the squared error against real ``targets`` of its shape; the value itself; or a
    supplied cotangent law's linear objective, whose gradient is that law."""
    law = objective_law(graph, t)
    if callable(law):
        return (y * law(y, targets).detach()).sum() / batch
    if law == "value":
        return y.sum() / batch
    if law == "mse":
        if targets is None or targets.shape != y.shape:
            raise ValueError(f"{t.name}: a squared error's targets: shape {None if targets is None else tuple(targets.shape)}, "
                             f"expected its values' {tuple(y.shape)}")
        return (y - targets).square().sum() / batch
    if y.dim() == 3 + len(t.dims):
        rows, finite = _visible_rows(y)
        return F.cross_entropy(rows, torch.multinomial(finite.double(), 1).squeeze(1), reduction="sum") / batch
    if len(t.dims) != 1:
        raise UnsupportedMeasurementError(f"cross-entropy over {t.name}'s {len(t.dims)} feature dims")
    if targets is None:
        targets = torch.randint(0, y.shape[-1], y.shape[:2])
    expected = y.shape[:-1]
    if targets.ndim != len(expected) or any(have < want for have, want in zip(targets.shape, expected)):
        raise ValueError(f"targets shape {tuple(targets.shape)} cannot label logits prefix {tuple(expected)}")
    targets = targets[tuple(slice(0, size) for size in expected)]
    return F.cross_entropy(y.reshape(-1, y.shape[-1]), targets.reshape(-1), reduction="sum") / batch


def _visible_rows(y) -> tuple[torch.Tensor, torch.Tensor]:
    """A pairwise (batch, queries, keys, *dims) tensor's rows over its keys with at least one visible (finite) key,
    and which keys are visible."""
    rows = y.movedim(2, -1).reshape(-1, y.shape[2])
    finite = torch.isfinite(rows)
    keep = finite.any(dim=1)
    return rows[keep], finite[keep]


def _signed(x: int) -> int:
    return (x + 2 ** 63) % 2 ** 64 - 2 ** 63


_MIX = (_signed(0xBF58476D1CE4E5B9), _signed(0x94D049BB133111EB))


def _mix(z: torch.Tensor) -> torch.Tensor:
    """splitmix64's finaliser on int64 (wrapping products, logical shifts)."""
    for shift, factor in zip((30, 27), _MIX):
        z = (z ^ ((z >> shift) & (2 ** (64 - shift) - 1))) * factor
    return z ^ ((z >> 31) & (2 ** 33 - 1))


def _cotangent(shape, roles: tuple[str, ...], index: int) -> torch.Tensor:
    """The derivation's loss seed (`Derivation.grad`) on returned value ``index``: a standard Gaussian per entry, a
    function of (the measured seed, ``index``, the entry's index on each axis) alone (a counter-based draw: an entry
    two sizes share reads one value, common random numbers across the ratios), from `torch.initial_seed`, which
    `_module_measure` sets before the build (a module reseeding the global generator moves it); centred where the
    cross-entropy ignores a shift (`onset.loss_invariance`: one feature dim of several classes; several feature dims
    have none, one class is read live, as the derivation's seed). The probe of a boundary declaring no objective law
    (`_HeldObjective`, `_loss_read`)."""
    # the value's index mixed into the seed's key (value 0's key is the seed's): keys one bit apart, as seed + index
    # gave an even seed's values 0 and 1, read each other's entries with the first index's low bit flipped
    key = _signed(torch.initial_seed() * 1_000_003) ^ int(_mix(torch.tensor(index, dtype=torch.int64)))
    h = torch.full(tuple(shape), key, dtype=torch.int64)
    for axis, size in enumerate(shape):
        h = _mix(h ^ torch.arange(size).view(*(-1 if k == axis else 1 for k in range(len(shape)))))
    u, v = ((((g >> 11) & (2 ** 53 - 1)).double() + 0.5) / 2 ** 53 for g in (_mix(h), _mix(h ^ 1)))
    c = (-2 * u.log()).sqrt() * torch.cos(2 * math.pi * v)
    feats = [k for k, role in enumerate(roles) if role == "feat"]
    return c - c.mean(feats[0], keepdim=True) if len(feats) == 1 and shape[feats[0]] > 1 else c


def _loss_read(graph, t) -> str:
    """The loss `_HeldObjective` reads at boundary ``t``."""
    law = graph.objectives[t].law
    if law is None:
        return (f"{t.name}: no objective law declared: the outputs read against a class-centred Gaussian cotangent "
                "(`_cotangent`), a probe, not the user's loss")
    return f"{t.name}'s declared {getattr(law, '__name__', law)} objective"


class _HeldObjective:
    """Boundary ``t``'s declared objective (`_objective`) times its ``seed`` and `objectives.batch_scale`, its targets
    (``data``'s for a squared error) drawn once from seed ``draw`` and held across passes; no law: a probe, the value
    read against returned value ``index``'s `_cotangent` (`_loss_read`), not summed: a sum's one cotangent is constant
    along what a centring cancels (BatchNorm, then a linear readout)."""

    def __init__(self, graph, t, seed: float, draw: int, data=None, index: int = 0):
        self.graph, self.t, self.seed, self.data, self.index = graph, t, seed, data, index
        self.law = graph.objectives[t].law
        self.generator = torch.Generator().manual_seed(draw)
        self.targets, self.drawn = None, False

    def __call__(self, y: torch.Tensor, features: int, batch: int) -> torch.Tensor:
        if self.law is None:
            roles = ("batch", "pos", *("key",) * (y.dim() - 2 - features), *("feat",) * features)
            probe = y * _cotangent(y.shape, roles, self.index).to(y)
            return torch.where(torch.isneginf(y), 0, probe).sum() * self.seed
        if self.law == "cross_entropy" and features != len(self.t.dims):
            raise UnsupportedMeasurementError(f"{self.t.name}: a cross-entropy over {len(self.t.dims)} feature dims "
                                              f"returned with {features} feature axes")
        if not self.drawn:
            self.targets, self.drawn = self._draw(y), True
        if self.law == "cross_entropy" and y.dim() == 3 + len(self.t.dims):        # pairwise: its held visible keys
            loss = F.cross_entropy(_visible_rows(y)[0], self.targets, reduction="sum")
        else:
            loss = _objective(self.graph, self.t, y, self.targets, 1)
        return loss * self.seed * batch_scale(self.graph, self.t, batch)

    def _draw(self, y: torch.Tensor) -> torch.Tensor | None:
        if self.law == "mse":
            if self.data is None:
                raise ValueError("a squared error reads its targets' law: pass data_law=DataLaw(gaussian_target_rms=...)")
            self.data.mse_targets()
            drawn = torch.randn(y.shape, generator=self.generator, dtype=torch.float64)     # alike in every dtype
            return drawn.to(y.dtype) * self.data.gaussian_target_rms
        if self.law != "cross_entropy":
            return None
        if y.dim() == 3 + len(self.t.dims):
            return torch.multinomial(_visible_rows(y)[1].double(), 1, generator=self.generator).squeeze(1)
        return torch.randint(0, y.shape[-1], y.shape[:2], generator=self.generator)


def _auxiliary(graph, traced, base_positions: Mapping, ratios, draw: int, data=None) -> dict:
    """Each auxiliary objective's `_HeldObjective` (`Traced.objective_tensors`) by its structural position; its seed
    at ``ratios`` (None: one, the bases)."""
    return {base_positions[node]: _HeldObjective(graph, t := graph.tensors[name], 1.0 if ratios is None else
                                                 _seeded(graph, t, ratios), draw, data, index)
            for index, (node, name) in enumerate(traced.objective_tensors.items(), 1)}


def _expected_objective(graph, t, y, law: torch.Tensor, batch: int) -> torch.Tensor:
    """`_objective` integrated exactly over its target, which the data law draws independently of the inputs: a class
    cross-entropy against ``law`` (over the first ``len(law)`` classes), a pairwise one against a uniform visible key."""
    if objective_law(graph, t) != "cross_entropy":
        raise UnsupportedMeasurementError(f"{t.name}: an expected loss integrates a cross-entropy's class targets")
    if y.dim() == 3 + len(t.dims):
        rows, finite = _visible_rows(y)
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


def _mean(graph, logits, batch: int, objective, ratios: Mapping[str, float] | None) -> torch.Tensor:
    """The sum of every loss input's ``objective`` over the loss inputs' common position count T (`_loss_positions`),
    so the step averages each parameter's uses (`rules.param_activation`), each times its objective's seed
    (`objectives.seed`) at axis ``ratios`` and its batch reduction's factor (`objectives.batch_scale`). Loss inputs of
    different position counts raise: the T that rescales tensor gradients to the summed loss's would be ambiguous."""
    counts = {_loss_positions(t, y, batch) for t, y in zip(graph.loss_inputs, logits)}
    if len(counts) != 1:
        raise UnsupportedMeasurementError(f"a mean loss over loss inputs of different position counts {sorted(counts)}: "
                                          "the count rescaling tensor gradients to the summed loss is ambiguous")
    total = sum(objective(t, y) * _seeded(graph, t, ratios) * batch_scale(graph, t, batch)
                for t, y in zip(graph.loss_inputs, logits))
    return total / counts.pop()


def _seeded(graph, t, ratios: Mapping[str, float] | None) -> float:
    """Loss input ``t``'s objective seed (`objectives.seed`) at ``ratios``, one at the base; a growing one needs the
    ratios."""
    seed = objective_seed(graph, t)
    if ratios is None:
        if seed.axes:
            raise ValueError(f"{t.name}'s objective seed {seed} grows: pass the run's axis ratios")
        return 1.0
    return seed.value(ratios)


def mean_loss(graph, logits, targets, batch: int, ratios: Mapping[str, float] | None = None) -> torch.Tensor:
    """The mean loss (`_mean`) of every loss input's `_objective`."""
    return _mean(graph, logits, batch, lambda t, y: _objective(graph, t, y, targets, batch), ratios)


def expected_loss(graph, logits, law: torch.Tensor, batch: int,
                  ratios: Mapping[str, float] | None = None) -> torch.Tensor:
    """`mean_loss` with each objective's target integrated exactly (`_expected_objective`; ``law`` the targets')."""
    return _mean(graph, logits, batch, lambda t, y: _expected_objective(graph, t, y, law, batch), ratios)


def at_measurement(graph, base: Mapping[str, int], base_depth: Mapping[str, int], *, batch: int, seq: int) -> Graph:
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
        if op.param is not None and of(op).applies_matrix(op) and len(op.inputs) == 1:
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
    from .counts import on_sequence
    from .graph import count_value
    from .primitives.base import pairwise_contractions
    if x.physical_layout is None:       # GraphModel's documented default (`torch_model`, `lipschitz.layout_of`)
        if not on_sequence(graph, x):
            return None                 # not the sequence's own positions (``seq`` executed ones)
        contractions = pairwise_contractions(x)
        if any("position_count" in op.attrs for op in contractions):
            return None
        return batch * seq * (seq if contractions else 1)
    lead = _lead(x)
    if lead is None:
        return None

    def size_of(axis) -> int | None:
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

    def leaf(atom) -> int:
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


def counted_uses(d: Derivation, optimizer, lifted, *, first: bool
                 ) -> tuple[dict[str, ParamGeometry], dict[str, str], frozenset[str]]:
    """The parameters whose rules rest on their declared use count (`ParamGeometry.uses`): a first-step lift (one use,
    `bounds.rank_one_lifts`) or a rank read off the counts (`calculus.read_rank`: a reading with a uses term; the
    full-rank premise's checks only the distinct-input cap); with ``first``, also those whose first-step rows read it
    (`first_step_reads_counts`), named apart as the third value (read below the fans only: `_rank_caps`). A routed
    member's count is its routing share, which no one step shows (unless its route selects every member: then it is
    every use): returned apart, with why, as unverifiable."""
    def reads_uses(r) -> bool:
        reading = optimizer.rank_reading(r.param, r.geometry)
        return reading is not None and any(term.input == "uses" for term in reading.terms)

    declared = {name: r for name, r in d.params.items() if r.mu is not None and r.param.is_matrix
                and r.geometry.base_uses is not None}
    steady = {name for name, r in declared.items() if reads_uses(r)} | set(lifted)
    stepped = {name for name, r in declared.items() if first and counts_declared(r.geometry)
               and first_step_reads_counts(optimizer, r)}
    out = {name: d.params[name].geometry for name in sorted(steady | stepped)}
    unverifiable = {name: "a routed member's rank rests on its routing share of the step's uses, which one executed "
                          "step does not show"
                    for name in out if any(member_share(op) is not None and not selects_every_member(op)
                                           for op in param_uses(d.graph, name))}
    return ({name: g for name, g in out.items() if name not in unverifiable}, unverifiable,
            frozenset(out.keys() - steady))


def first_step_reads_counts(optimizer, r) -> bool:
    """Whether a first-step row reads ``r``'s declared counts (`calculus.step_one_rank`): its step's entry
    (`Optimizer.first_step_reads_counts`) or its update's gain (`_first_gain`) reads the rank setting."""
    probe = optimizer.with_settings_for(r.param, r.geometry, moving=True, rank="auto").first_step_probe()
    return r.param.is_matrix and (optimizer.first_step_reads_counts(r.param, r.geometry)
                                  or probe != optimizer.first_step_probe())


def _held_at_base(opened: dict[tuple[str, str], str]) -> Callable:
    """`torch_bridge.param_groups`' ``moving`` for the betas: `exponents.joint`, except that a clock it leaves open
    executes at its base value, recorded in ``opened`` by (class, coefficient) so the rows it reaches are unread."""
    def moving(value, ratios, what: str) -> Mono:
        try:
            return joint(value, ratios, what)
        except OpenBranchConstants as error:
            key = tuple(what.rsplit(".", 1))
            opened.setdefault(key, f"{key[0]}'s {key[1]} is open: {error}")
            return ONE
    return moving


def _executed_rules(rules: Mapping[str, Rule], builds: Builds, at: float, opened: dict[tuple[str, str], str],
                    transfers: dict[tuple[str, str], dict]) -> dict[str, Rule]:
    """``rules`` as a first step executes them at ``builds``' target over the base build (the measured axis at
    ``at``): a step coefficient `coefficient_interval.render` refuses held at its base value (recorded in ``opened``,
    as `_held_at_base`), every other one as rendered (`Rendered`: an interval's safe end, or a corrected point) recorded
    in ``transfers`` by (class, coefficient) and ``at``, with ``builds``."""
    ratios = builds.target
    out = {}
    for name, rule in rules.items():
        held, rendered = {}, {}
        for coefficient in FIELDS:
            value = getattr(rule, coefficient)
            if value is None or isinstance(value, Undetermined):
                continue
            try:
                found = rendered[coefficient] = render(rule, coefficient, ratios, f"{name}.{coefficient}",
                                                       builds=builds, lr=rendered.get("lr"))
            except OpenBranchConstants as error:     # held at its base value: a decay held follows no lr
                opened.setdefault((name, coefficient), f"{name}'s {coefficient} is open: {error}")
                held[coefficient] = ONE
                continue
            transfers.setdefault((name, coefficient), {})[at] = builds, found
        kept = tuple(a for a in rule.assumes if a is not DECAY_STEP_STATIONARITY)     # a held decay follows no lr
        out[name] = replace(rule, **held, assumes=kept) if held else rule
    return out


def _transfer_spread(d: Derivation, rules: Mapping[str, Rule], axis: str,
                     transfers: Mapping[tuple[str, str], Mapping], ratios: Sequence[float], x: np.ndarray,
                     steps: int) -> dict[tuple[str, str], tuple[float, float, tuple[Stated, ...]]]:
    """Per row an lr executed off its rule reaches (`_rows_reached`), its slope's shift range and what it rests on. Its
    class's update and decay rows read the rule's lr (and decay): they move by the log of executed over rule, exactly.
    Every other row reads the update's action: it moves by the log of executed over the lr that holds, in its interval
    (`SAFE_END`) or at the branch a declared P_eff places (`finite_width.placed`, `PLACED`). Past step 1, at leading
    order. An eps executed off its rule leaves its rows determined (the undamped side)."""
    weights = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    shifts: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, tuple[Stated, ...]]] = {}

    def add(row: tuple[str, str], lo: np.ndarray, hi: np.ndarray, stated: tuple[Stated, ...]) -> None:
        if lo.any() or hi.any() or stated:
            was = shifts.get(row, (lo, hi, ()))
            shifts[row] = (np.minimum(was[0], lo), np.maximum(was[1], hi), tuple(dict.fromkeys(was[2] + stated)))
    for (name, coefficient), found in transfers.items():
        if coefficient != "lr":
            continue
        rule, decays = rules[name], transfers.get((name, "weight_decay"), {})
        place = finite_width.placed(d, name, rule.lr, axis, ratios) if steps == 1 else None
        action, direct, decay = [], [], []
        for r in ratios:
            builds, rendered = found.get(r, (None, None))
            if rendered is None:
                action.append((0.0, 0.0))
                direct.append(0.0)
                decay.append(0.0)
                continue
            # placed: the branch that holds there and its count variants, or the limit's, which the rows derive at
            at = builds.target
            values = () if place is None else [
                f.value(at) for f in (*variants(rule, place[0], at, builds), Factor(limit(rule.lr, at)))]
            low, high = (min(values), max(values)) if values else rendered.bounds(at)
            executed = float(rendered.value.value(at))
            action.append((math.log(executed / high), math.log(executed / low)))
            direct.append(math.log(executed / rule.lr.value(at)))
            wd = decays.get(r, (None, None))[1]
            decay.append(direct[-1] + (0.0 if wd is None else math.log(wd.value.value(at) / rule.weight_decay.value(at))))
        lo, hi = map(np.array, zip(*action))
        stated = (PLACED, *place[1]) if place else (SAFE_END,) if any(r[1].stated for r in found.values()) else ()
        for row in _rows_reached(d, {name: ""}, steps > 1):
            if row == ("update", name):
                add(row, np.array(direct), np.array(direct), ())
            elif row == ("decay", name):
                add(row, np.array(decay), np.array(decay), ())
            else:
                add(row, lo, hi, stated)
    up, down = weights.clip(min=0), weights.clip(max=0)
    return {row: (float(up @ lo + down @ hi), float(up @ hi + down @ lo), stated)
            for row, (lo, hi, stated) in shifts.items()}


def _transfer_notes(transfers: Mapping[tuple[str, str], Mapping]) -> Mapping[tuple[str, str], str]:
    """Per (class, coefficient) rendered at its interval's safe end, how it executed at the build farthest from the
    base (`coefficient_interval.why`)."""
    return MappingProxyType({(name, c): transfer_why(found[max(found, key=lambda r: abs(math.log(r)))][1],
                                                     f"{name}.{c}") for (name, c), found in transfers.items()
                             if any(rendered.stated for _, rendered in found.values())})


def _opened_rows(d: Derivation, opened: Mapping[tuple[str, str], str]) -> dict[tuple[str, str], str]:
    """The rows each open (class, coefficient) executed at its base value reaches, with why: an open decay its class's
    decay row, any other its class's first update's (`_rows_reached`)."""
    return {**_rows_reached(d, {n: why for (n, c), why in opened.items() if c != "weight_decay"}, False),
            **{("decay", n): why for (n, c), why in opened.items() if c == "weight_decay"}}


def _unverified_rows(d: Derivation, unverified: Mapping[str, str]) -> dict[tuple[str, str], str]:
    """The rows whose prediction reads an unverified class's update (so its unverified use count) (`_rows_reached`)."""
    return _rows_reached(d, {name: f"the use count of {name}, which its update rests on, is not verified: {why}"
                             for name, why in unverified.items()})


def _rows_reached(d: Derivation, reasons: Mapping[str, str], predicted: bool = True) -> dict[tuple[str, str], str]:
    """The rows a class's first update reaches (later steps' dynamics are not covered), each with its class's reason:
    its own, step, decay and update rows and the change of every tensor downstream of its uses; with ``predicted`` (the
    reason undermines the derivation's reading of that update, not only its execution) and a loss input among them,
    every stepped class's step and decay rows too (they are bounded by the loss inputs' predicted change). Another
    class's step and decay probes step that class alone, so an executed value reaches none of them."""
    rows = {}
    for name, reason in reasons.items():
        reached = d.graph.downstream_tensors([op.output for op in param_uses(d.graph, name)])
        rows.update({(q, name): reason for q in ("own", "step", "decay", "update")})
        rows.update({("delta", t.name): reason for t in reached})
        if predicted and any(t in reached for t in d.graph.loss_inputs):
            rows.update({(q, cls): reason for cls in d.params if cls not in d.unstepped for q in ("step", "decay")})
    return rows


def _unrecorded_uses(graph, counted: Mapping[str, ParamGeometry], recorded: Collection[str]) -> dict[str, str]:
    """The counted parameters a use of which reads or writes a tensor no execution record holds (``recorded``: the
    names one does), so its executed terms cannot be counted (`_verify_use_counts`), each with why."""
    from .input_set import use_terms

    out = {}
    for name in counted:
        for op in param_uses(graph, name):
            missing = [t.name for t in (use_terms(op)[0], op.output) if t.name not in recorded]
            if missing and not op.attrs.get("parameter_detached"):
                out[name] = f"no traced FX node records {missing[0]}, so its use's executed terms are not counted"
    return out


def _expected_uses(counted: dict[str, ParamGeometry], ratios: Mapping[str, float]) -> dict[str, int]:
    """Each counted parameter's declared outer-product terms per step at these axis ratios."""
    return {name: g.uses.count({axis: ratios.get(axis, 1) for axis in g.uses.axes}, g.base_uses)
            for name, g in counted.items()}


def _rank_caps(counted: dict[str, ParamGeometry], capped, ratios: Mapping[str, float]) -> dict[str, int]:
    """Per ``capped`` parameter (`counted_uses`' third value), the smaller of its read fans at these axis ratios: its
    first step's rank reads its count only below them (`calculus.read_rank`)."""
    def at(size, base) -> int:
        return size.count({axis: ratios.get(axis, 1) for axis in size.axes}, base)
    return {name: min(at(g.read_fan_in, g.base_read_fan_in), at(g.fan_out, g.base_fan_out))
            for name, g in counted.items() if name in capped}


def _repeats(value, seen) -> Fired:
    """Whether ``value`` (a tensor or array, or a tuple of them) equals one of ``seen`` exactly, shape included."""
    def same(a, b) -> Fired:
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


def _verify_use_counts(graph, expected: Mapping[str, int], values, size, *, first: bool,
                       caps: Mapping[str, int] = MappingProxyType({})) -> frozenset[str]:
    """Check each declared use count (`counted_uses`; where ``caps`` holds a cap, below it: `_rank_caps`) against the
    gradient-contributing inputs and executions, copies
    included (a windowed use counts one per output position, `input_set.use_terms`); a depth-tied use counts each
    distinct input its executions recorded (the same input at every layer sums to one layer's outer products). The count holds at every step (`roles.layer_varying`). Returns the parameters not
    compared: at the ``first`` step, a shortfall exactly explained by uses whose layers' inputs coincide at init
    (`roles.init_coincident`: zero writes, equal untied copies), each recording one distinct input where the count
    reads one per execution; any other mismatch raises."""
    from .input_set import use_terms

    held = roles.containing(graph)
    uncounted = set()
    for name, declared in expected.items():
        total, explained = 0, 0         # explained: the coincident uses read at one input per execution
        for op in graph.ops:
            if op.param is None or op.param.name != name or op.attrs.get("parameter_detached"):
                continue
            reason = f"{name}: use-count: "
            if not of(op).applies_matrix(op) or len(op.inputs) != 1:
                raise UnsupportedMeasurementError(reason + f"{op.kind} use {op.output.name} is not a single-input "
                                                           "matrix use, so its terms are not counted")
            x, further = use_terms(op)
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
            tied = graph.params[name].depth_tied
            distinct = _distinct_inputs(graph, op.inputs[0], values, executions, reason) if tied else 1
            streams = held.get(id(op), [])
            coincident = tied and len(streams) == 1 and id(op) in roles.init_coincident(graph, streams[0])
            total += counts[0] * distinct
            explained += counts[0] * (executions if first and coincident and distinct == 1 else distinct)
        if total == 0:      # every use's executed input is empty (a pool over more positions than ran): no term to
            continue        # count, the step exactly zero, which its change rows' zero-RMS check reports
        cap = caps.get(name, total + declared)        # no cap: above both
        if min(total, cap) != min(declared, cap) and min(explained, cap) == min(declared, cap):
            uncounted.add(name)
        elif min(total, cap) != min(declared, cap):
            raise ValueError(f"{name}: use-count: executed {total} outer-product terms per step; the derivation "
                             f"declares {declared}" + (f" (both read below the fans' {cap})" if name in caps else ""))
    return frozenset(uncounted)


def _unrefused(rules: Mapping[str, Rule]) -> dict[str, Rule]:
    """Copies of ``rules`` with their refusals (`Rule.refused`) cleared, to execute what a refusal leaves open inside a
    measurement; never returned: what a validation reports keeps its refusals."""
    return {name: replace(rule, refused=()) for name, rule in rules.items()}


def measure(graph, optimizer, axis: str, ratios, base: dict, base_depth: dict, *, seq: int = SEQ, batch: int = BATCH,
            base_lr: float = 1e-3, base_eps: float = BASE_EPS, base_betas: tuple[float, float] = DEFAULT_BETAS,
            base_weight_decay: float | None = None, seeds: int = 3, assumptions=None,
            gradient_scale: GradientScale | str = GradientScale.TRAINING,
            init_independent_of=("depth",), derivation: Derivation | None = None, positions: Mono = ONE,
            gauge: Gauge = MultiplierFree(), edit_rules: Callable[[dict], dict] | None = None,
            step: int | tuple[int, ...] = 1, seed_offset: int = 0, init_law: InitLaw | str = InitLaw.GAUSSIAN,
            nulls: NullCheck | Mapping[int, NullCheck | None] | None = None,
            declared: Callable[[Derivation], Mapping] | None = None
            ) -> tuple[Derivation, dict, dict, Executed] | dict[int, tuple[Derivation, dict, dict, Executed]]:
    """Per ratio along ``axis``: every quantity at each seed (an RMS; a parameter gradient's mean square, `_POWER`).
    Returns (derivation, rules, {ratio: {(quantity, name): (value per seed, ...)}}, `Executed`), or {step: that} for a
    tuple ``step``.

    ``base_weight_decay``: the executed steps decay too (each group's base value times its rule's; default none), and
    no update rows are recorded.
    ``gauge``: how the derivation is rendered (`parameterize`). ``edit_rules``: maps the rendered rules to the ones run
    (e.g. one weight's init changed to test a rule against the derived one).

    ``positions``: how the number of positions executed grows with the axes (``seq`` at the base), e.g.
    ``Mono.of(seq=1)`` along a sequence-length axis; default fixed. Every graph input is drawn from its encoding
    (`_inputs`) and the loss is cross-entropy against uniform random classes of the loss input (`_classes`), averaged
    over the batch and positions; with several loss inputs (an auxiliary objective, `Graph.loss`), the sum of each
    one's (`mean_loss`). ``step`` selects the optimizer update to measure: preceding updates use deterministic fresh
    batches, and the reported forward, gradients and delta use one fresh batch immediately before and after the
    selected update; a strictly increasing tuple of steps is measured in one run per seed and ratio, exactly as runs per
    step (a measured update leaves the parameters and the RNG as an unmeasured one; a float64 rerun through the last
    step at roundoff gives each such step its prefix; a step's error is raised once the earlier steps are complete).
    ``init_law``: how the random parameters are drawn (`init_law`). ``base_eps``: as the module docstring's;
    ``base_betas``: the optimizer's (`param_groups`). Without a ``derivation`` it derives and runs the graph at the
    measurement's counts (`at_measurement`). The declared use count of every parameter whose rules rest on it (a
    first-step lift, a rank read off the counts: `counted_uses`) is checked against the recorded matrix inputs at every
    size and seed; mismatched or uncountable executed uses raise. ``nulls``: an earlier measurement's null check
    (`Executed.nulls`) at these arguments but its seeds ({step: one} with a tuple ``step``), whose float64 re-measure
    stands for this one's if it left out the same blocks (`NullCheck.seeds` states its coverage). ``declared``: the
    P_eff a test declares for its own builds' sign reads, from the derivation (e.g. `finite_width.counted`), declared
    at the sign limit (`finite_width.declare`, damping 0): it places a safe-end lr's builds on a side of its crossover
    (`_transfer_spread`), never a coefficient."""
    one_step = not isinstance(step, tuple)
    steps = (step,) if one_step else step
    if not steps or any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in steps) \
            or list(steps) != sorted(set(steps)):
        raise ValueError("measurement requires a positive integer selected step or a strictly increasing tuple of them")
    if nulls is not None and isinstance(nulls, Mapping) == one_step:
        raise ValueError("nulls: an earlier null check for one step, {step: one} for a tuple of steps")
    nulls = {step: nulls} if one_step else nulls or {}
    live, failed = steps, None      # the steps still measured; the error at the next one

    @contextmanager
    def deferred(at: Callable[[], int]) -> Iterator[None]:
        """An error at ``live[at()]``: raised now at the first live step, else once the earlier ones are complete."""
        nonlocal live, failed
        try:
            yield
        except Exception as error:
            if (index := at()) == 0:
                raise
            live, failed = live[:index], error

    def per_step(compute: Callable[[int], object]) -> dict:
        found = {}
        for s in steps:
            if s in live:
                with deferred(lambda s=s: live.index(s)):
                    found[s] = compute(s)
        return found

    kwargs = {} if assumptions is None else {"assumptions": assumptions}
    if derivation is None:
        graph = at_measurement(graph, base, base_depth, batch=batch, seq=seq)
    # sized as the rules render (`parameterize`): its checks read the states the sizes rest on
    d = eps_sized_for(derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of, **kwargs),
                      optimizer)
    if declared is not None and derivation is None:
        d = finite_width.declare(d, optimizer, declared(d), damping=0.0)
    graph = d.graph             # what the derivation steps: the dead ops and the unstepped parameters do not execute
    first = {s: optimizer if first_step_rows(s, positions, axis) else None for s in steps}

    def uses_counted(s: int) -> tuple:
        lifted = rank_one_lifts(d, axis, first[s]) if first[s] is not None else {}
        found = counted_uses(d, optimizer, lifted, first=first[s] is not None)
        if refused := {name: why for name, why in found[1].items() if name not in found[2]}:
            raise UnsupportedMeasurementError("; ".join(f"{name}: use-count: {why}" for name, why in refused.items()))
        return found

    counted = per_step(uses_counted)        # (counted, unverified, capped) per step
    rules = parameterize(d, optimizer, gauge)
    if edit_rules is not None:
        rendered = frozenset(rules)         # before the edit: it may change ``rules`` in place
        rules = edit_rules(rules)
        if not isinstance(rules, dict):
            raise ValueError(f"edit_rules must return the rules dict, got {type(rules).__name__}")
        if rules.keys() != rendered:
            raise ValueError(f"edit_rules changed the rule keys: dropped {sorted(map(str, rendered - rules.keys()))}, "
                             f"added {sorted(map(str, rules.keys() - rendered))}")
    executed = {}
    out, retraction, alignment = ({s: {} for s in steps} for _ in range(3))
    measures = expected_quantities(graph, first_step=True)      # only first-step rows rest on these counts
    unread = per_step(lambda s: {key: why for key, why in _unverified_rows(d, counted[s][1]).items()
                                 if key in measures})
    earliest = per_step(lambda s: earliest_on(gradient_reading(d, gradient_scale, s == 1)[0], axis, ratios))
    flags = per_step(lambda s: _null_flags(d, s))
    residues, pooled, units_unread, dropped = ({s: {} for s in steps} for _ in range(4))
    unfed = unfed_first_layer(graph)
    uses = _class_uses(d, rules)
    blocks, keyed, wide = slice_rows(d), {s: set() for s in steps}, []
    # per measured step, the floored divisors' evidence (`_evidence`: off, below, unread) and its class probes'
    evidence = {s: Evidence.empty() for s in steps}
    class_off: dict[int, dict[tuple[str, str], set[str]]] = {s: {} for s in steps}
    transfers: dict[tuple[str, str], dict] = {}     # the step coefficients as rendered (`_executed_rules`)
    for ratio in ratios:
        shape = Shape(base, _ratios(axis, ratio), base_depth, base_seq=seq, base_batch=batch)
        T = executed[ratio] = _positions(seq, positions, shape.ratios)
        _executed_rules(rules, Builds(shape.ratios, AxisRatios(), *shape.executed(graph)), ratio, {},
                        transfers)      # recorded only: its groups refuse an open one
        accs: dict[int, dict[tuple[str, str], list[float]]] = {s: {} for s in steps}
        for seed in range(seed_offset, seed_offset + seeds):
            single = (len(graph.loss_inputs) == 1 and len(graph.loss_inputs[0].dims) == 1
                      and objective_law(graph, graph.loss_inputs[0]) == "cross_entropy")

            def batch_and_targets(dtype) -> tuple:
                inputs = {n: x.to(dtype) if x.is_floating_point() else x
                          for n, x in _inputs(graph, shape, batch, T).items()}
                return inputs, torch.randint(0, _classes(graph, shape), (batch, T)) if single else None

            runs, measured, damped, widened = [torch.get_default_dtype()], {}, {}, []
            for again, dtype in enumerate(runs):    # a float64 rerun is appended when a unit reads at roundoff
                update = 1
                with deferred(lambda: live.index(wide[bisect_left(wide, update)]) if again
                              else bisect_left(live, update)):
                    torch.manual_seed(seed)         # drawn in float32, then cast: the same init
                    model = GraphModel(graph, d, _unrefused(rules), shape, init_law=init_law).to(dtype)
                    groups = _measuring_param_groups(model, base_lr, base_eps / seq, optimizer=optimizer,
                                                     base_weight_decay=base_weight_decay, base_betas=base_betas)
                    opt = EngineOptimizer(groups, record_damping=True)
                    trained = widened if again else []
                    for update in range(1, (wide if again else live)[-1] + 1):
                        inputs, targets = batch_and_targets(dtype)
                        if again or update not in live:     # the rerun takes the measured steps unmeasured
                            opt.zero_grad()
                            logits, _ = model(None, inputs=inputs)
                            mean_loss(graph, logits, targets, batch, shape.ratios).backward()
                            opt.step()
                            trained.append(damped_sizes(opt, _layer_name))
                            continue
                        acc, pool, flag, residue = accs[update], pooled[update], flags[update], residues[update]
                        chosen = earliest[update]     # the rows its gradient reading selects (`earliest_on`)
                        step_counted, _, capped = counted[update]
                        # the passes before and after the step reuse one top-k selection; the unmeasured updates do not
                        with HeldSelection() as held:
                            opt.zero_grad()
                            masks = _rng_states()       # the after-step forward redraws the same random ops (dropout)
                            logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
                            mean_loss(graph, logits, targets, batch, shape.ratios).backward()
                            if uncounted := _verify_use_counts(
                                    graph, _expected_uses(step_counted, shape.ratios),
                                    lambda t: [inputs[t.name]] if t.producer is None else rec[t.name],
                                    lambda dim: shape.size(graph, dim.name), first=update == 1,
                                    caps=_rank_caps(step_counted, capped, shape.ratios)):
                                raise UnsupportedMeasurementError(
                                    f"{', '.join(sorted(uncounted))}: use-count: fewer executed outer-product terms "
                                    "at the first step than declared for every step, the layers' inputs coinciding at "
                                    "init (`roles.init_coincident`); measure a later step")
                            # the mean's batch x T, rescaling tensor gradients to the summed loss's
                            count = batch * _loss_positions(graph.loss_inputs[0], logits[0], batch)
                            for name, xs in rec.items():
                                acc.setdefault(("forward", name), []).append(_rms(xs))
                                pool.setdefault(("forward", name), set()).add((ratio, len(xs)))
                                tracked = xs[1:] if name in unfed and xs[0].grad is None else xs
                                lost = any(x.grad is None for x in tracked)
                                if lost and any(x.grad is not None for x in xs):
                                    raise UnsupportedMeasurementError(
                                        f"grad {name}: formed at some layers and not at others")
                                if tracked and not lost:
                                    rms = (_first_nonzero([_rms([x.grad], [x]) for x in tracked]) if name in chosen
                                           else _rms([x.grad for x in tracked], tracked))
                                    acc.setdefault(("grad", name), []).append(count * rms)
                                    pool.setdefault(("grad", name), set()).add(
                                        (ratio, 1 if name in chosen else len(tracked)))
                            layers: dict[str, dict[int, float]] = {}    # a block parameter's mean square per layer
                            for key, p in model.params.items():
                                if p.grad is not None:
                                    name, layer = key.rsplit("__", 1)
                                    layers.setdefault(name, {})[int(layer)] = p.grad.pow(2).mean().item()
                            for name, by_layer in layers.items():   # the live layers' average, or the earliest
                                value, count = _pooled(("param", name), by_layer, flag, residue, name in chosen)
                                acc.setdefault(("param", name), []).append(value)
                                pool.setdefault(("param", name), set()).add((ratio, count))
                            evidence[update].gather(graph, rec)
                            before = {n: [x.detach().clone() for x in xs] for n, xs in rec.items()}
                            if first[update] is not None:
                                drawn = _rng_states()      # as the backward leaves it: the class probes rewind it
                                stored = {key: p.detach().clone() for key, p in model.params.items()
                                          if p.grad is not None}
                                _read_alignment(alignment[update], ratio, d, uses, lambda op: (
                                    [inputs[op.inputs[0].name]] if op.inputs[0].producer is None
                                    else rec[op.inputs[0].name]), lambda dim: shape.size(graph, dim.name))

                                def probe() -> tuple:    # the measured passes' selections and draws; no loss inputs
                                    _set_rng_states(masks)
                                    held.rewind()
                                    with torch.no_grad():
                                        _, found = model(None, record=True, inputs=inputs)
                                    return None, {t: found[t] for ts in uses.values() for t in ts}, found
                                engine = {id(p): key.rsplit("__", 1)[0] for key, p in model.params.items()}
                                owns, skipped, probed = _class_changes(model, engine, rules, groups, None, probe, uses,
                                                                       graph)
                                for key, found in probed.items():
                                    class_off[update].setdefault(key, set()).update(found)
                                unread[update].update(skipped)  # its own rows only: the graph path reads no loss inputs
                                for key, change in owns.items():
                                    acc.setdefault(key, []).append(change)
                                    if key[0] == "own":     # pooled over its uses' recorded copies
                                        pool.setdefault(key, set()).add((ratio, sum(len(rec[t]) for t in uses[key[1]])))
                                _set_rng_states(drawn)      # the step draws as an unmeasured one does
                            opt.step()
                            trained.append(damped_sizes(opt, _layer_name))
                            if update < live[-1]:       # where an unmeasured update leaves the RNG and the parameters
                                stepped = _rng_states(), {k: v.clone() for k, v in model.state_dict().items()}
                            # each stepped class's stored displacement, pooled as its gradient; none under a decay (the
                            # displacement then holds the decay beside the step the update row compares)
                            if first[update] is not None and base_weight_decay is None:
                                displaced: dict[str, dict[int, float]] = {}
                                group = {id(p): g for g in groups for p in g["params"]}
                                for key, before_step in stored.items():
                                    name, layer = key.rsplit("__", 1)
                                    if name in uses:
                                        p = model.params[key]
                                        moved = (p.detach() - before_step).double()
                                        displaced.setdefault(name, {})[int(layer)] = moved.pow(2).mean().item()
                                        if (share := _retraction_share(group[id(p)], p, before_step)) is not None:
                                            by_ratio = retraction[update].setdefault(name, {})
                                            by_ratio[ratio] = max(by_ratio.get(ratio, 0.0), share)
                                for name, by_layer in displaced.items():
                                    value, count = _pooled(("update", name), by_layer, flag, {}, name in chosen)
                                    acc.setdefault(("update", name), []).append(value)
                                    pool.setdefault(("update", name), set()).add((ratio, count))
                            _set_rng_states(masks)
                            held.rewind()
                            with torch.no_grad():   # it may change state (a norm ball renormalises in place)
                                _, rec2 = model(None, record=True, inputs=inputs)
                            evidence[update].gather(graph, rec2)     # the update's other end
                        if update < live[-1]:
                            _set_rng_states(stepped[0])
                            model.load_state_dict(stepped[1])
                        measured[update] = trained[:], before, rec2
                if again:
                    continue
                for s in tuple(live):
                    with deferred(lambda s=s: live.index(s)):
                        damped[s] = smallest_damped(measured[s][0], blocks)
                if wide := [s for s in live if any(damped[s][1].values())]:     # each such step reads its prefix
                    runs.append(torch.float64)
            for s in tuple(live):
                with deferred(lambda s=s: live.index(s)):
                    trained, before, rec2 = measured[s]
                    sizes, roundoff = damped[s]
                    acc = accs[s]
                    unread_units = set()
                    if s in wide:
                        narrow, wide_units = ([{name: damped_units(layers, blocks.get(name))
                                                for name, layers in sizes_at.items()} for sizes_at in by_step]
                                              for by_step in (trained, widened[:s]))
                        unread_units = resolved_roundoff(sizes, roundoff, narrow, wide_units)
                        for name, unit in unread_units:
                            units_unread[s].setdefault(name, set()).add(f"unit {unit} at roundoff at ratio {ratio:g}")
                    for name, size in sizes.items():
                        acc.setdefault(("damped", name), []).append(tuple(size))
                        dropped[s].setdefault(name, []).append(
                            (ratio, frozenset(unit for n, unit in unread_units if n == name)))
                    keyed[s] |= row_keyed(trained)
                    for name, xs in rec2.items():
                        # entries masked (-inf) before or after the step are left out of the change
                        diffs = [torch.where(torch.isneginf(a) | torch.isneginf(b), float("-inf"), a - b)
                                 for a, b in zip(xs, before[name])]
                        acc.setdefault(("delta", name), []).append(_rms(diffs))
                        pooled[s].setdefault(("delta", name), set()).add((ratio, len(diffs)))
        for s in tuple(live):
            with deferred(lambda s=s: live.index(s)):
                out[s][ratio] = {k: tuple(v) for k, v in _limiting_units(accs[s], ratio, units_unread[s]).items()}
    x = np.log(np.array(ratios, dtype=float))
    if positions.get(axis) != 0:   # the executed (rounded) positions, in units of the axis
        x = np.log(np.array([executed[r] for r in ratios], dtype=float)) / float(positions.get(axis))
    rerun = partial(measure, graph, optimizer, axis, ratios, base, base_depth, seq=seq, batch=batch, base_lr=base_lr,
                    base_eps=base_eps, base_betas=base_betas, base_weight_decay=base_weight_decay, seeds=1,
                    derivation=d, positions=positions, gauge=gauge, edit_rules=edit_rules, seed_offset=seed_offset,
                    init_law=init_law, gradient_scale=gradient_scale)
    found = {}
    for s in live:
        checked = _cancellations(residues[s], tuple(range(seed_offset, seed_offset + seeds)), (axis, tuple(ratios), s),
                                 lambda s=s: rerun(step=s)[3], nulls.get(s))
        stepped = optimizer if s == 1 else None
        mixed = _mixed_roundoff(dropped[s])
        unread[s].update(mixed)
        kept = {ratio: {key: v for key, v in by_key.items() if key not in unread[s]}
                for ratio, by_key in out[s].items()}
        found[s] = d, rules, kept, Executed(
            tuple(x), first[s], s == 1, checked, _varying(pooled[s]), _by_ratio(retraction[s], ratios),
            MappingProxyType(unread[s]), _alignment_by_ratio(alignment[s], ratios), row_keyed=frozenset(keyed[s]),
            lost=MappingProxyType(dict.fromkeys(mixed, Unresolved.MIXED_ROUNDOFF)),
            transfers=_transfer_notes(transfers),
            spread=MappingProxyType(_transfer_spread(d, rules, axis, transfers, ratios, x, s)),
            optimizer=optimizer, steps=s, unmeasured=_unmeasured(units_unread[s]), stepped=stepped,
            probed=stepped, probed_first=first[s], earliest=earliest[s],
            blocks=_fewest_blocks(graph, axis, ratios, base, base_depth), dtype=torch.get_default_dtype(),
            on_branch=evidence[s].on_branch(graph), above_eps=evidence[s].above_eps(graph),
            off_branch=frozenset(evidence[s].off),
            class_off=MappingProxyType({k: frozenset(v) for k, v in class_off[s].items()}))
    if failed is not None:
        raise failed
    return found[step] if one_step else found


def _by_ratio(found: Mapping[str, Mapping[float, float]], ratios) -> Mapping[str, tuple[float, ...]]:
    """Per class, its values in ratio order (`Executed.retraction`); a class measured at only some ratios raises."""
    if missing := {name: sorted(set(ratios) - by.keys()) for name, by in found.items() if by.keys() != set(ratios)}:
        raise ValueError(f"retraction shares missing at ratios {missing}")
    return MappingProxyType({name: tuple(by[ratio] for ratio in ratios) for name, by in found.items()})


def _read_alignment(found: dict, ratio, d: Derivation, classes, inputs: Callable, size: Callable) -> None:
    """Add each stating class's largest nu over its copies (`_alignment_overlaps`) at ``ratio`` to ``found``."""
    for name in classes:
        if not states_first_step_alignment(d.params[name]) or isinstance(found.get(name), str):
            continue
        reading = _alignment_overlaps(d.graph, name, inputs, size)
        if isinstance(reading, str):
            found[name] = reading
        else:
            by_ratio = found.setdefault(name, {})
            by_ratio[ratio] = by_ratio.get(ratio, ()) + (max(reading),)


def _alignment_by_ratio(found: Mapping, ratios) -> Mapping[str, tuple[tuple[float, ...], ...] | str]:
    """Per class, its seeds' nus in ratio order (`Executed.alignment`), or why they are unread."""
    return MappingProxyType({name: by if isinstance(by, str) else tuple(by[ratio] for ratio in ratios)
                             for name, by in found.items()})


def slice_rows(d: Derivation) -> dict[str, list[tuple[Fraction, Fraction]] | str]:
    """Each split parameter's row slices (`parts.slices_of`) as the blocks of its row-major entries their readers read
    (`lineage`): one own piece of an ungathered frame, an interval of its leading dim and the whole of the others. Any
    other read (two pieces, a gathered frame, a part of a later dim) has no row block: why, which a damped use keeping
    its rows raises (`_unit_rows`)."""
    read, found = init_provenance(d.graph).lineage, {}
    for part in slices_of(d.graph).parts.values():
        pieces = tuple(read[part.reader].get(part.param, ()))
        if (len(pieces) != 1 or not pieces[0].own or pieces[0].frame.gathered
                or any(interval != WHOLE for interval in pieces[0].image[1:])):
            found[part.param] = f"{part.param}: its slice {part.reader} reads no block of its rows"
        elif not isinstance(found.get(part.param), str):
            (lo, hi), (start, end) = pieces[0].frame.block, pieces[0].image[0]
            found.setdefault(part.param, []).append((lo + (hi - lo) * start, lo + (hi - lo) * end))
    return found


def damped_sizes(opt: EngineOptimizer, engine_name: Callable[[str], str]) -> dict[str, list[tuple]]:
    """The step's damped sizes (`EngineOptimizer.damped`) by engine parameter: per tensor (a block parameter's
    layers), (whether its stored rows are the engine's: one matrix, not transposed; per quantity, its uses' `Sizes`)."""
    found: dict[str, list[tuple]] = {}
    for group in opt.param_groups:
        for p in group["params"]:
            if p in opt.damped:
                engine_rows = not (group.get("transposed") or group.get("group_ndim") or "member_shape" in group)
                found.setdefault(engine_name(group["name"]), []).append((engine_rows, opt.damped[p]))
    return found


RENDERED = "built"      # `rendered_eps`'s quantity: the optimizer's eps against the rendered rule's


class Built(NamedTuple):
    """One build's optimizer eps (`rendered_eps`): each parameter's, one per group, by engine name; the axis ratios its
    groups moved by from the reference build; the base eps they moved; the parameters whose eps executed at the base
    value, held open (`_executed_rules`); the builds they moved between (`coefficient_interval.Builds`, None: the
    ratios' build and the base one)."""
    eps: Mapping[str, tuple[float, ...]]
    moves: Mapping[str, Fraction]
    base: float
    open: frozenset[str] = frozenset()
    builds: Builds | None = None


def _built(groups: list[dict], traced, model, scale: Mapping[str, float], base: float, held: frozenset[str]) -> Built:
    """`Built` of an optimizer's ``groups`` (its own copies) for ``model``, the module ``traced`` built at ``scale``,
    ``held`` the parameters whose eps it executed at the base value."""
    found: dict[str, list[float]] = {}
    for group in groups:
        if "eps" in group:
            found.setdefault(traced.engine_name(group["name"]), []).append(group["eps"])
    at, tuned = traced.ratios(scale), traced.ratios(traced.bases, set())
    moves = {axis: at[axis] / tuned[axis] for axis in at.keys() & tuned.keys()}
    return Built(MappingProxyType({name: tuple(values) for name, values in found.items()}), moves, base, held,
                 traced.builds(model, scale, traced.bases))


def rendered_eps(built: Mapping[float, tuple[Built, ...]], rules) -> tuple[list[Finding], dict]:
    """A `Finding` per parameter whose eps the module's optimizers hold, failing unless every group of every build (each
    seed's, per ratio) holds its rendered eps there: its `Rule.eps` at its interval's safe end between that build's
    builds (`coefficient_interval.render`), the base eps where that build held it open. With why each other rule with
    an eps has none."""
    def rendered(name: str, build: Built) -> float:
        if name in build.open:
            return build.base
        found = render(rules[name], "eps", build.moves, f"{name}.eps", builds=build.builds)
        return found.value.value(build.moves, build.base)
    out, builds = [], [(ratio, build) for ratio, each in built.items() for build in each]
    for name in sorted({n for _, build in builds for n in build.eps}):
        rule = rules[name].eps
        off = [(ratio, build.eps.get(name), None if rule is None else rendered(name, build)) for ratio, build in builds]
        off = [row for row in off if row[2] is None or row[1] is None
               or not all(math.isclose(x, row[2], rel_tol=1e-9) for x in row[1])]
        out.append(Finding(RENDERED, name, f"built eps at ratios {tuple(built)}", None if not off else (
            f"{off[0][1]} at ratio {off[0][0]}, its rendered eps {rule} giving {off[0][2]}")))
    unbuilt = {(RENDERED, name): "no optimizer group holds its eps" for name, rule in rules.items()
               if rule.eps is not None and not any(name in build.eps for _, build in builds)}
    return out, unbuilt


def _unit_rows(uses, engine_rows: bool, blocks) -> list:
    """Each use's row masks: its row slices' where it keeps the parameter's rows and they are the engine's, else the
    whole use (None)."""
    if not blocks or not uses[0].rows:
        return [(use, None) for use in uses]
    if isinstance(blocks, str):
        raise UnsupportedMeasurementError(blocks)
    if not engine_rows or len(uses) != 1:
        raise UnsupportedMeasurementError("row slices on a stack, or on rows stored transposed: not the engine's rows")
    (use,) = uses
    rows = len(use.squares)
    masks = []
    for lo, hi in blocks:
        if (lo * rows).denominator != 1 or (hi * rows).denominator != 1:
            raise UnsupportedMeasurementError(f"a row slice [{lo}, {hi}) of {rows} rows is not whole rows")
        mask = torch.zeros(rows, dtype=torch.bool)
        mask[int(lo * rows):int(hi * rows)] = True
        masks.append((use, mask))
    return masks


def damped_units(layers: list[tuple], blocks) -> list[float | None]:
    """One parameter's damped statistic at one step per independently executed unit (each layer, each use: a stack's
    member, a max of uses' group; each row slice (``blocks``: `slice_rows`) of a use keeping the parameter's rows; each
    quantity: one eps damps them all), in a fixed order: the self-weighted mean (`damped.Sizes`); None where nothing is
    damped (a zero gradient); `AtRoundoff` below sqrt of its dtype's unit roundoff of the quantity's largest unit, which
    one dtype cannot tell from an exact cancellation (`resolved_roundoff`)."""
    units = [(i, use.size(mask), use.roundoff) for engine_rows, quantities in layers
             for i, uses in enumerate(quantities) for use, mask in _unit_rows(uses, engine_rows, blocks)]
    if not all(size is None or math.isfinite(size) for _, size, _ in units):
        raise UnsupportedMeasurementError(f"a non-finite damped size among {units}")
    largest: dict[int, float] = {}
    for i, size, _ in units:
        largest[i] = max(largest.get(i, 0.0), size or 0.0)
    return [AtRoundoff(size) if size is not None and size < math.sqrt(roundoff) * largest[i] else size
            for i, size, roundoff in units]


def row_keyed(steps: list[dict[str, list[tuple]]]) -> set[str]:
    """The parameters with a damped use kept in their row coordinates (`damped.Sizes.rows`): per entry as executed."""
    return {name for step in steps for name, layers in step.items()
            if any(use.rows for _, quantities in layers for uses in quantities for use in uses)}


def smallest_damped(steps: list[dict[str, list[tuple]]], blocks: Mapping
                    ) -> tuple[dict[str, list[float]], dict[str, dict[int, dict[int, float]]]]:
    """Each parameter's units' damped statistics (`damped_units`) at their smallest over ``steps`` (each
    `damped_sizes`), where eps damps most, inf where a unit damped nothing or is at roundoff; and its units at roundoff,
    by step index."""
    found: dict[str, list[float]] = {}
    roundoff: dict[str, dict[int, dict[int, float]]] = {}
    for k, step in enumerate(steps):
        for name, layers in step.items():
            units = damped_units(layers, blocks.get(name))
            low = roundoff.setdefault(name, {})
            for i, size in enumerate(units):
                if isinstance(size, AtRoundoff):
                    low.setdefault(i, {})[k] = size
            sizes = [math.inf if size is None or isinstance(size, AtRoundoff) else size for size in units]
            found[name] = sizes if name not in found else list(map(min, found[name], sizes))
    return found, roundoff


_CANCELS = 1e-2        # how far a cancellation's float32 roundoff at least falls in float64 (about 2^-29 typically)


def resolved_roundoff(sizes, roundoff, narrow: list[dict[str, list]], wide: list[dict[str, list]]) -> set[tuple]:
    """Each unit at roundoff (`smallest_damped`) read again at the same steps in float64 (``narrow``, ``wide``: each
    step's `damped_units` in float32 and float64), where the rerun took the same path: the same units live, each
    resolved one equal to 1e-3. A cancellation changes with the precision: zero in float64, or fallen by `_CANCELS` to
    float64's own roundoff, at every such step, it damps nothing. A value stable across the precisions (within a factor
    2) is real, however small beside its peers, and ``sizes`` takes its smallest (an over-damped unit is gated). Else
    (a fall to a value float64 resolves), or on another path (a top-k selecting afresh), it stays unmeasured. Returns
    the (parameter, unit) pairs unmeasured."""
    unmeasured = set()
    for name, units in roundoff.items():
        for unit, by_step in units.items():
            if not all(_same_path(narrow[k][name], wide[k][name]) for k in by_step):
                unmeasured.add((name, unit))
                continue
            again = {k: wide[k][name][unit] for k in by_step}
            if all(again[k] is None or isinstance(again[k], AtRoundoff) and again[k] <= _CANCELS * low
                   for k, low in by_step.items()):
                continue
            if all(again[k] is not None and low / 2 <= again[k] <= 2 * low for k, low in by_step.items()):
                sizes[name][unit] = min(sizes[name][unit], *map(float, again.values()))
            else:
                unmeasured.add((name, unit))
    return unmeasured


def _same_path(narrow: list, wide: list) -> Passed:
    """Whether a step's units in float32 and float64 (`damped_units`) are one execution: every unit float32 resolves
    resolved in float64 and equal to 1e-3, every one it reads zero zero there too (units at roundoff aside)."""
    def agrees(a, b) -> Passed:
        if isinstance(a, AtRoundoff):
            return True
        if a is None:
            return b is None
        return b is not None and not isinstance(b, AtRoundoff) and abs(a - b) <= 1e-3 * b
    return len(narrow) == len(wide) and all(map(agrees, narrow, wide))


class AtRoundoff(float):
    """A damped unit's statistic below what its dtype resolves (`damped_units`)."""


def _unmeasured(unread: dict[str, set[str]]) -> dict[str, str]:
    """Each damped row's units the measurement could not read, as `Check.unmeasured` names them."""
    return {name: "unmeasured: " + ", ".join(sorted(found)) for name, found in unread.items() if found}


def _mixed_roundoff(dropped: Mapping[str, list[tuple[float, frozenset[int]]]]) -> dict[tuple[str, str], str]:
    """The damped rows whose units left unread at roundoff (per ratio and seed, in ``dropped``) differ across the ratios
    or seeds, with why: undetermined, since a slope across limiting units chosen from different units measures no
    single quantity. One dropping the same units at every ratio and seed is still judged."""
    return {("damped", name): f"{Unresolved.MIXED_ROUNDOFF.value} ("
            + ", ".join(f"ratio {ratio:g}: {sorted(units)}" for ratio, units in found)
            + "): a slope across limiting units chosen from different units measures no single quantity"
            for name, found in dropped.items() if len({units for _, units in found}) > 1}


def limiting_unit(per_seed: list[tuple[float, ...]]) -> tuple[list[float], bool]:
    """A parameter's damped statistic per seed: its limiting unit's, of those it damps the smallest on the other seeds'
    mean (held out from the value it selects; a per-seed min would be an order statistic of the units' noise, moving
    with their count); 0 where no unit damped anything. A seed whose live units no other seed damps (a sparse top-k)
    reads its own smallest; the second value says whether any seed has a live unit no other seed damps below the unit
    it reads (a potentially limiting unit no held-out choice covers)."""
    if len({len(units) for units in per_seed}) != 1:
        raise UnsupportedMeasurementError(f"a different number of damped units per seed: {per_seed}")
    values = np.array(per_seed)
    found, uncovered = [], False
    for seed, units in enumerate(per_seed):
        others = np.delete(values, seed, axis=0) if len(per_seed) > 1 else values
        live = np.where(np.isinf(others), np.nan, others)       # each unit's mean over the seeds it damps in
        counts = (~np.isnan(live)).sum(axis=0)
        means = np.where(np.isinf(units) | (counts == 0), math.inf, np.nansum(live, axis=0) / np.maximum(counts, 1))
        live, chosen = np.isfinite(units), np.isfinite(means)
        unit = int(np.argmin(means if chosen.any() else units))
        # a live unit no other seed damps, below the one read (or none chosen at all), may be the limiting one
        uncovered |= bool((live & ~chosen & (np.array(units) < units[unit])).any() or live.any() and not chosen.any())
        found.append(0.0 if np.isinf(units[unit]) else units[unit])
    return found, uncovered


def _limiting_units(acc: dict, ratio: float, unread: dict[str, set[str]]) -> dict:
    """``acc`` with each damped entry's units reduced to the limiting unit's (`limiting_unit`); a seed without a
    held-out choice noted in ``unread``."""
    out = {}
    for key, v in acc.items():
        if key[0] != "damped":
            out[key] = v
            continue
        out[key], uncovered = limiting_unit(v)
        if uncovered:
            unread.setdefault(key[1], set()).add(f"a seed's live units no other seed damps at ratio {ratio:g}")
    return out


def _layer_name(key: str) -> str:
    """A `GraphModel` parameter copy's engine name (`torch_model.param_groups`)."""
    return key.rsplit("__", 1)[0]


def _fewest_blocks(graph, axis: str, ratios, base: dict, base_depth: dict) -> dict[str, int]:
    """Per stream whose depth moves along ``axis``, the fewest blocks its ``ratios`` build."""
    starts = {name: graph.tensors[name].producer for name in roles.blocks(graph)}
    return {name: min(Shape(base, _ratios(axis, ratio), base_depth).blocks(graph, name) for ratio in ratios)
            for name, start in starts.items() if of(start).stream_depth(start).get(axis)}


def _varying(pooled: Mapping) -> frozenset:
    """The rows whose pooled copy count (``pooled``: row -> {(ratio, count)}) changes across the ratios."""
    return frozenset(key for key, counts in pooled.items() if len({count for _, count in counts}) > 1)


def earliest_on(grads: Derivation, axis: str, ratios) -> frozenset[str]:
    """The tensors and parameters whose gradient in the reading ``grads`` (`gradient_reading`) is, along ``axis`` over
    ``ratios``, an earliest layer's above the representative's (`solve.earliest_layer`): measured at their earliest live
    copy, every other one over its copies; an undetermined one (`init_or_refused`) is none."""
    found = [*grads.tensor_layers.items(),
             *((name, tuple(x.gradient for x in r.layers.values())) for name, r in grads.params.items())]
    found = [(name, layers) for name, layers in found if not any(isinstance(g, Undetermined) for g in layers)]
    # no representative gradient: the earliest layer's is the one
    return frozenset(name for name, layers in found if layers and (layers[0] is None or any(
        engine_slope(g, axis, ratios) > engine_slope(layers[0], axis, ratios) + 1e-9 for g in layers[1:])))


def unfed_first_layer(graph) -> frozenset[str]:
    """The tensors of a block whose stream no trainable parameter reaches from before the stack: at the first layer
    they have no gradient unless a parameter of the block itself precedes them there, so theirs is measured over the
    other layers (the typical layer the engine's sweeps stand for)."""
    tracks, literal = gradient_tracked(graph), _literal_starts(graph)
    return frozenset(op.output.name for stream, block in roles.blocks(graph).items() if not tracks[literal[stream]]
                     for op in block.ops)


def _first_nonzero(values: list[float]) -> float:
    """The first nonzero value (0 if none): block 1's read of one source has a fixed weight, so its query gets no
    gradient, the earliest nondegenerate copy is block 2's."""
    return next((v for v in values if v > 0), 0.0)


@dataclass(frozen=True)
class Executed:
    """What `measure` ran: each ratio's log size fitted over (the executed positions' along a positions axis), and the
    executed optimizer where the update compared is the first at the derivation's use counts (None: a later one, or
    positions growing along the axis; `bounds.rank_one_lifts` reads each parameter's `ParamGeometry.uses`), and the
    executed optimizer where it is step 1 at any counts (``stepped``: the step-1 orders are exponents in every count,
    positions included, so they hold at each size's; None: a later step), and the one whose step 1 the class probes
    (step, decay, own) read whatever the steps measured (``probed``), at the derivation's use counts where its first
    step's rank-one lifts hold (``probed_first``: ``first_step`` for its probes), and the dtype whose machine epsilon its
    default epsilons executed at (None: the traced one's)."""
    x: tuple[float, ...]
    first_step: Optimizer | None
    first_pass: bool        # the forward and gradient rows were measured before any step (zero-init parameters zero)
    nulls: NullCheck = field(default_factory=NullCheck)     # the blocks left out of pooled rows as null
    # the rows whose seed value pools a count of block copies that changes across the ratios (`seed_slopes`)
    varying: frozenset[tuple[str, str]] = frozenset()
    # per radially retracted class, at each ratio its largest first step over its radius before that retraction
    # (`_retraction_share`)
    retraction: Mapping[str, tuple[float, ...]] = field(default_factory=lambda: MappingProxyType({}))
    # the first-step rows a seed's class probe could not read (`_class_changes`), with why: undetermined
    unread: Mapping[tuple[str, str], str] = field(default_factory=lambda: MappingProxyType({}))
    # per class stating `FIRST_STEP_ALIGNMENT`, at each ratio its seeds' largest nu over its copies
    # (`_alignment_overlaps`), or why they are unread
    alignment: Mapping[str, tuple[tuple[float, ...], ...] | str] = field(default_factory=lambda: MappingProxyType({}))
    row_keyed: frozenset[str] = frozenset()     # the parameters whose damped quantity is per entry as executed
    optimizer: Optimizer | None = None      # the optimizer executed (its eps is what the damped rows check)
    steps: int = 1          # the steps the damped statistic is the smallest over
    unmeasured: Mapping[str, str] = field(default_factory=dict)     # a damped row's units not read (`Check.unmeasured`)
    earliest: frozenset[str] = frozenset()      # the gradient rows measured at their earliest live copy (`earliest_on`)
    # per stream whose depth moves along the axis, the fewest blocks executed (`solve.EARLIEST_DEPTH`)
    blocks: Mapping[str, int] = field(default_factory=dict)
    dtype: torch.dtype | None = None
    # the floored divisors whose executed rows stayed, at every measured size and on both sides of the measured
    # update, on the side of eps their rule reads (`_evidence`): over these runs their branch holds
    on_branch: frozenset[str] = frozenset()
    above_eps: frozenset[str] = frozenset()     # the floored divisors whose every row stayed above its executed eps
    off_branch: frozenset[str] = frozenset()    # the floored divisors some run read off that side (`_evidence`)
    # by class probe ((quantity, class), `_class_changes`), the floored divisors read off that side at its endpoints:
    # an isolated class step can move a moment the full update leaves on its side
    class_off: Mapping[tuple[str, str], frozenset[str]] = field(default_factory=lambda: MappingProxyType({}))
    stepped: Optimizer | None = None
    probed: Optimizer | None = None
    probed_first: Optimizer | None = None
    built_eps: Mapping[float, tuple[Built, ...]] = field(default_factory=lambda: MappingProxyType({}))     # per seed
    # (class, coefficient) -> how its step coefficient executed at its interval's safe end (`coefficient_interval.why`)
    transfers: Mapping[tuple[str, str], str] = field(default_factory=lambda: MappingProxyType({}))
    # per row an lr executed off its rule reaches, its slope's shift range and what it rests on (`_transfer_spread`, `Check.spread`)
    spread: Mapping[tuple[str, str], tuple[float, float, tuple[Stated, ...]]] = field(
        default_factory=lambda: MappingProxyType({}))
    # the stack axes the builds held off their base (axis -> ratio, `_module_measure`'s ``stack_sizes``)
    held: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    # of the rows unread, those whose coverage is lost, by kind (`Check.unresolved`)
    lost: Mapping[tuple[str, str], Unresolved] = field(default_factory=lambda: MappingProxyType({}))



def executed_eps(op: Op, dtype: torch.dtype, eps: float) -> float:
    """``eps`` (`Primitive.eps_statistic`'s, as traced) as ``op`` executes it in ``dtype``: a default epsilon is that
    dtype's machine epsilon (squared where a clamp compares the squared norm)."""
    if not op.attrs.get("default_eps"):
        return eps
    machine = torch.finfo(dtype).eps
    return machine * machine if op.attrs.get("clamp") else machine


def _moments(op: Op, recorded: Mapping[str, list]) -> list[tuple] | None:
    """``op``'s executed row moments, one per use (its recorded inputs ``recorded``), each with the epsilon its run
    executes (`executed_eps`) and the traced one; None where the statistic needs the used parameter or an input is
    not recorded or the inputs' uses do not pair up."""
    if any(t.name not in recorded for t in op.inputs):
        return None
    uses = [recorded[t.name] for t in op.inputs]
    count = max(map(len, uses))     # an input recorded once (a stack) is read beside each use of the others
    if any(len(use) not in (1, count) for use in uses):
        return None
    found = []
    for i in range(count):
        xs = [(use[i] if len(use) > 1 else use[0]).detach() for use in uses]
        try:
            moment, eps, _ = of(op).eps_statistic(op, xs, None, None)
        except UnsupportedMeasurementError:
            return None
        found.append((moment, executed_eps(op, xs[0].dtype, eps), eps))
    return found


class Evidence(NamedTuple):
    """The floored divisors' evidence gathered over passes (`_evidence`)."""
    off: set
    below: set
    unread: set
    strays: set

    @classmethod
    def empty(cls) -> Evidence:
        return cls(set(), set(), set(), set())

    def gather(self, graph, recorded: Mapping[str, list]) -> None:
        """Add one pass's `_evidence`."""
        for gathered, found in zip(self, _evidence(graph, recorded)):
            gathered |= found

    def on_branch(self, graph) -> frozenset[str]:
        """Read, with every row on its branch at every pass."""
        return _floored(graph) - self.off - self.unread - self.strays

    def above_eps(self, graph) -> frozenset[str]:
        """Read, with every row above eps at every pass."""
        return _floored(graph) - self.below - self.unread


def _evidence(graph, recorded: Mapping[str, list]) -> Evidence:
    """From one executed pass's recorded tensors, of every floored divisor of ``graph``: (off: its mean moment off the
    side of eps its rule reads, `floor_bound`, as `floor_branch` compares it; below: a row at or below the larger of
    its executed and traced eps, which a premised location was placed against, or non-finite; unread: rows `_moments`
    cannot read, no evidence either way; strays: a row off that side or non-finite, not shown on its branch row by
    row)."""
    off, below, unread, strays = set(), set(), set(), set()
    for op in graph.ops:
        if of(op).eps_moment(op, [ONE] * len(op.inputs), [None] * len(op.inputs)) is None:
            continue
        found = _moments(op, recorded)
        if found is None:
            unread.add(op.output.name)
            continue
        mean = sum(float(m.sum()) for m, *_ in found) / sum(m.numel() for m, *_ in found)
        if (mean > found[0][1]) if floor_bound(op) else (mean <= found[0][1]):
            off.add(op.output.name)
        if any(bool(((m <= max(eps, traced)) | ~m.isfinite()).any()) for m, eps, traced in found):
            below.add(op.output.name)
        if any(bool((((m > eps) if floor_bound(op) else (m <= max(eps, traced))) | ~m.isfinite()).any())
               for m, eps, traced in found):
            strays.add(op.output.name)
    return Evidence(off, below, unread, strays)


def _floored(graph) -> frozenset[str]:
    """The outputs of ``graph``'s floored divisors (an eps moment)."""
    return frozenset(op.output.name for op in graph.ops
                     if of(op).eps_moment(op, [ONE] * len(op.inputs), [None] * len(op.inputs)) is not None)


def _evidenced(d: Derivation, executed: "Executed") -> Derivation:
    """``d`` with the measured runs' evidence (`Executed`), which reads floored rows only: a location resting on a
    floor premise the runs refute (rows below eps, its own or an upstream divisor's it is clipped to,
    `parameterization.inherited_premises`) is unknown, as is one a base count of which the builds moved along a held
    axis (`_held_located`); one resting on a premise they do not read (a Sinkhorn's or a pool's) is read as without
    it, underived. An underived one whose divisor stayed on its branch at every run is read as outside the measured
    sizes (`_held`); a refuted one stays unknown."""
    inherited = inherited_premises(d)
    refuted = {c for c, found in inherited.items()
               if any(p.check == FLOOR_ROWS_CHECK and p.source not in executed.above_eps for p in found)}
    unread = {c for c, found in inherited.items() if any(p.check != FLOOR_ROWS_CHECK for p in found)}

    def read(c: Crossover) -> Crossover:
        if c in refuted:
            return c.unlocated()
        if c in unread:
            return _held(replace(c.unlocated(), under=tuple(s for s in c.under if s.check not in PREMISE_CHECKS)),
                         executed.on_branch)
        return _held(_held_located(c, executed.held), executed.on_branch)
    return _relocated(d, read)


def _held_located(c: Crossover, held: Mapping[str, float]) -> Crossover:
    """``c`` with its location unknown where a count it is located from (`Crossover.located_by`, moving along the
    swept axis or fixed there) moves along an axis the builds held off its base (``held``, `Executed.held`): its base
    value is not the held build's. A law's location is its own build's (`Crossover.held`: the axes its count moves
    along, no other count of its location moving along one held off base, `finite_width._unread`): unknown where the
    builds hold another build, and read at the held one on the axes it names."""
    read = dict(c.held)
    if any(held.get(axis, 1) != ratio for axis, ratio in read.items()):
        return c.unlocated()
    moved = {axis for axis, ratio in held.items() if ratio != 1} - read.keys()
    return c.unlocated() if any(b.size.axes & moved for b in c.located_by) else c


def _held_over(d: Derivation, on_branch: frozenset[str]) -> Derivation:
    """``d`` with each underived location of a divisor ``on_branch`` (`Executed.on_branch`) read as outside the
    measured sizes, where its derived exponent holds (`_held`)."""
    return _relocated(d, lambda c: _held(c, on_branch))


def _held(c: Crossover, on_branch: frozenset[str]) -> Crossover:
    """``c`` read as outside the measured sizes where it is an underived location of a divisor ``on_branch``."""
    if c.claim == FLOORED_DIVISOR and c.crossover is None and c.tensor in on_branch and not c.premised:
        return replace(c, crossover=math.inf if c.holds == "below" else 0.0)
    return c


def _relocated(d: Derivation, located: Callable) -> Derivation:
    """``d`` with each crossover record ``located`` (itself where unchanged); ``d`` itself where none changes, so the
    readings memoised on it are reused."""
    crossovers = {key: tuple(map(located, cs)) for key, cs in d.crossovers.items()}
    if all(new == old for key, cs in crossovers.items() for new, old in zip(cs, d.crossovers[key])):
        return d
    return replace(d, crossovers=crossovers)


def _off_branch(d: Derivation, axis: str, dtype, measured: frozenset[str]) -> dict[tuple[str, str], tuple[str, ...]]:
    """By row resting on it (`solve.rests_on`), why a run in ``dtype`` is off the branch of a floored divisor: its
    rows were read off the side of eps its rule reads (``measured``, `Executed.off_branch`) at some measured size or
    end of the update, wherever its crossover was located; or, its moment moving along ``axis``, its default epsilon
    executes at another value than the branch was read against (`other_eps`)."""
    own = {}
    for op in d.graph.ops:
        name = op.output.name
        why = [f"{name}: its executed rows left the {FLOORED_DIVISOR}'s branch its rule reads"] if name in measured else []
        if branch_stated(op, d) in d.stated and (other := other_eps(op, d, dtype)) is not None:
            moment = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs], [None] * len(op.inputs))[0]
            if moment.get(axis) != 0:
                why.append(f"{name}: {other}")
        if why:
            own["forward", name] = tuple(why)
    return rests_on(d.graph, own, d.assumptions, d.gradient_sized)


def conformance(graph, optimizer, axis: str, ratios=DEFAULT_RATIOS, base: dict | None = None,
                base_depth: dict | None = None, gradient_scale: GradientScale | str = GradientScale.TRAINING,
                step: int = 1, allowance: float = SMALL_SIZES, own_row_budget: float | None = None,
                **kwargs) -> list[Check]:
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
        allowance: The gate's finite-size allowance, which the own rows' `FIRST_STEP_ALIGNMENT` verdicts read
            (`aligned_rows`).
        own_row_budget: The seconds a forked worker may take over one own row (`_own_rows`; default
            `OWN_ROW_BUDGET`).
        **kwargs: CPU measurement options accepted by :func:`measure`.

    Returns:
        A check for every measured tensor and parameter quantity (at a first step, also every stepped class's
        displacement and own change: `_update_checks`, `own_bounded`); one measured across a crossover of its derived
        exponent (`Derivation.crossed_along`, at the measured ``step``; a first-step row also its first step's,
        `first_step_crossings`) is undetermined (`Check.undetermined`), not compared, as is one resting on a floored
        divisor whose executed rows left its branch (`Executed.off_branch`) or whose crossover location rests on a
        premise the measured runs refute (`Executed.above_eps`).

    Assumptions:
        Measurements execute :class:`torch_model.GraphModel`; comparison uses the
        graph's primitive rules and the explicitly selected gradient-scale assumption.

    Gradients are measured at init. ``gradient_scale="init"`` compares them with the engine's init-scale
    gradients (sums over independent terms, CLT), read off the shipped scales; the default "training" scale assumes
    training has correlated those sums, which a measurement at init cannot confirm."""
    d, rules, data, executed = measure(graph, optimizer, axis, ratios, base, base_depth or {}, step=step,
                                      gradient_scale=gradient_scale, **kwargs)
    checks = _checks(d.graph, d, rules, axis, ratios, data, gradient_scale, executed, step=step,
                     own_row_budget=own_row_budget)
    return aligned_rows(checks, executed, ERROR_RATE / max(n_tests(checks), 1), allowance)[0]     # `gate`'s level


# A parameter gradient's and displacement's seeds hold mean squares; every other quantity's an RMS.
_POWER = {"param": 2, "update": 2}
SLOPE_ROUNDING = 1e-9      # below it, two slopes computed from exact exponents are equal
CLASS_QUANTITIES = ("step", "decay")    # a parameter class's own step's, and its decay's, change of the loss inputs
# Base weight decay of the decay probe (`_class_changes`): lr wd is the base lr, so the decay's change stays linear in
# it (its slope does not depend on the value, which is not tuned).
DECAY_PROBE = 1.0


def _squares(values, power: int) -> np.ndarray:
    """Each seed's mean square: an RMS squared, a mean square (``power`` 2) as is."""
    return np.asarray(values, dtype=float) ** (2 / power)


def seed_mean(quantity: str, values) -> float:
    """A measured quantity's value at one ratio over its seeds (`measure`): the root of their mean square."""
    return math.sqrt(float(np.mean(_squares(values, _POWER.get(quantity, 1)))))


def seed_df(share: float, n) -> np.ndarray:
    """The Student t's degrees of freedom of ``n`` seeds at effective share ``share`` (`effective_share`)."""
    # share n - 1 floored at 1 (a floor, not a df); the share is the measured count's, though Kish's falls with n under
    # a shared seed scale, so a projected count's (`Check.seeds_needed`) is optimistic and the power rule under-asks
    return np.maximum(share * n - 1, 1)


class Fit(NamedTuple):
    slope: float        # the mean of the seeds' slopes (`seed_slopes`)
    se: float           # its standard error
    share: float = 1.0  # the seeds' effective share (`effective_share`): Student t on share n - 1 df (`Check.margin`)


# The pooled reading (`seed_slopes`, varying) holds its level at 0.05 under a Gaussian-block null but not in the tails
# (tests/test_conformance_se.py), so a pooled row's verdict is marked (`Check.pooled`).
POOLED_TAILS = "tails uncalibrated: 1.6x the level at 1e-3, 1.7x at 1.25e-4 under a shared seed scale"


def seed_slopes(x, seeds, power: int, *, varying: bool) -> np.ndarray:
    """Per seed (``seeds``: ratios x seeds, paired across ratios as `measure` draws them), its least-squares log-log
    slope over ``x``; for a row whose seed value pools a count of copies that varies along the axis (``varying``), its
    jackknife pseudo-value of the slope of the seeds' RMS (`seed_mean`) instead. One seed: the slope."""
    # premise: a seed's law is fixed along the axis but for its scale (a seed's shared scale cancels exactly), unless
    # its pooled copies vary there: then the seeds' mean square is unbiased however few entries a seed pools. Limit: a
    # row whose own entry count k changes (heads, experts, groups, compression) reads paired, ~1/(2k) off per log-ratio
    squares = _squares(seeds, power)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    n = squares.shape[1]
    if not varying:
        return (w @ np.log(squares)) / 2
    whole = w @ np.log(squares.mean(axis=1)) / 2
    if n == 1:
        return np.array([whole])
    # each seed's leave-one-out sum from the sums before and after it: no cancellation, so a positive term stays
    zero = np.zeros((len(squares), 1))
    before = np.cumsum(np.hstack([zero, squares[:, :-1]]), axis=1)
    after = np.cumsum(np.hstack([zero, squares[:, :0:-1]]), axis=1)[:, ::-1]
    left_out = (before + after) / (n - 1)
    return n * whole - (n - 1) * (w @ np.log(left_out)) / 2


def effective_share(seeds, power: int, *, varying: bool) -> float:
    """The seeds' effective share of their count: 1 for a paired slope; for a pooled one (``varying``: `seed_slopes`)
    Kish's (sum u)^2 / (n sum u^2) of the seeds' mean masses u over the ratios (the mean square weighs each seed so)."""
    if not varying:
        return 1.0
    squares = _squares(seeds, power)
    mass = (squares / squares.mean(axis=1, keepdims=True)).mean(axis=0)
    return float(mass.sum() ** 2 / (len(mass) * (mass ** 2).sum()))


def fit(x, seeds, power: int, *, varying: bool, offset=0.0) -> Fit:
    """The seeds' slopes' (`seed_slopes`, less ``offset``: per seed or one for all) mean with its standard error and
    effective share (`effective_share`). One seed gives the standard error NaN (`Check.margin` refuses it)."""
    slopes = seed_slopes(x, seeds, power, varying=varying) - offset
    se = float(slopes.std(ddof=1) / math.sqrt(len(slopes))) if len(slopes) > 1 else math.nan
    return Fit(float(slopes.mean()), se, effective_share(seeds, power, varying=varying))


def held_reading(d: Derivation, scales: Mapping | None = None) -> Derivation:
    """``d`` with every top-k selection held over the step (`Assumptions.held_selection`), as the measured step
    executes them (`HeldSelection`): the held evaluation's change rows (exponent, attainment, unsoundness, crossovers,
    streams, own part) and statements; its forward, gradient and parameter rows stay ``d``'s, since the steps before
    the measured one re-select freely. ``scales``: the change rows evaluated at them (`reading`'s re-derived
    propagation and grown starts), as a first step's are (`first_step_reading`). It carries the scales and assumptions
    its change rows were evaluated at; its reach (`Derivation.crossover_reach`) probes its forward rows on the sweep of
    the derivation they come from and its change rows on that evaluation's (`Derivation.reach_on`)."""
    # the flag is read only by a ranking rule's flip term (`route.FLIP`): without a route that can re-select, d is held
    holds = d.assumptions.held_selection or any(map(reselects, d.graph.ops))
    if scales is None and (d.assumptions.held_selection or not holds):
        return d
    assumptions = replace(d.assumptions, held_selection=holds)
    with scoped(zero_set(d)):
        held = (evaluate_resolved(d.graph, d.scales, assumptions, d.evaluated_factors) if scales is None else
                reading(d, scales))
        free = evaluate_resolved(d.graph, d.scales, d.assumptions, d.evaluated_factors)
    dropped = set(free.stated) - set(held.stated)

    def changes(field: str, same: Callable = lambda x: x) -> dict:
        """``d``'s rows of ``field``, its change rows' evaluated part replaced by the held evaluation's, with ``d``'s
        edits of its own evaluation: what derive added (e.g. a rank reading's crossovers) kept, and the held
        counterparts (``same`` alike) of what it removed (e.g. `finite_width.declare`'s hard counts) dropped."""
        mine, base, theirs = (getattr(e, field) for e in (d, free, held))
        delta = {}
        for k in {k for k in mine.keys() | theirs.keys() if k[0] == "delta"}:
            removed = {same(x) for x in base.get(k, ()) if x not in mine.get(k, ())}
            added = tuple(x for x in mine.get(k, ()) if x not in base.get(k, ()))
            delta[k] = tuple(dict.fromkeys(tuple(x for x in theirs.get(k, ()) if same(x) not in removed) + added))
        return {k: v for k, v in mine.items() if k[0] != "delta"} | {k: v for k, v in delta.items() if v}

    return replace(d, assumptions=held.assumptions, delta=held.delta, attained_delta=held.attained_delta,
                   unattained_delta=held.unattained_delta, own=held.own, streams=held.streams,
                   unsound=changes("unsound"), crossovers=changes("crossovers", lambda c: c.probed),
                   stated=tuple(s for s in d.stated if s not in dropped)
                   + tuple(s for s in held.stated if s not in d.stated), scales=held.scales,
                   reach_on=((d.reach_on or (d,))[0], held))


def first_updates(d: Derivation, optimizer, damping: bool = True) -> dict:
    """``d``'s scales with every update at its step-1 order (`onset.orders`): a step linear in the gradient is sized by
    its init-scale gradient, which can sit below its training-scale one; a scale-invariant step's is its steady one (a
    no-op). A parameter that never steps keeps its scales; one whose first update comes later does not step. Each
    grown part stays ``d``'s: what reads a weight's trained size reads it as trained, an upper bound at a first step
    (its weights at init). The steps are damped by the eps the executed rules size (`readings.step_one_orders`), or
    undamped (``damping`` False)."""
    first = step_one_orders(d, optimizer, damping).update[0]
    return {name: replace(s, mu=first[name]) if s.mu is not None and name in first else s
            for name, s in d.scales.items()}


def first_step_reading(d: Derivation, optimizer, damping: bool = True) -> tuple[dict, Derivation]:
    """(`first_updates`, ``d``'s change rows read at them, `held_reading`), memoised on ``d``."""
    key = ("first step", optimizer, damping)
    if key not in d.memo.orders:
        scales = first_updates(d, optimizer, damping)
        d.memo.orders[key] = scales, held_reading(d, scales)
    return d.memo.orders[key]


def forward_reading(d: Derivation, first_pass: bool) -> Derivation:
    """The reading a measured forward row is compared with: on a ``first_pass``, measured before any step, the init
    reading (`onset.init_reading`: zero-init parameters exactly zero; a forward reads no gradient scale), else ``d``
    (after a step a zero-init parameter is read at its grown size, as every trained one); `init_or_refused`."""
    return init_or_refused(d, d.assumptions.gradient_scale) if first_pass else d


def init_or_refused(d: Derivation, gradient_scale) -> Derivation:
    """``d``'s init reading under ``gradient_scale`` (`onset.init_reading`), or where it is refused (`NoLimit`) ``d``
    with every row it reads (forward, gradient, parameter gradient, their layers) undetermined with the reason and no
    crossover, unsoundness, statement or reach (`_checks` compares no undetermined row): which rows the missing limit
    reaches is not derived."""
    try:
        return init_reading(d, gradient_scale)
    except NoLimit as error:
        refused = Undetermined(f"its init reading is refused: {error}")
        return replace(d, forward=dict.fromkeys(d.forward, refused), grad=dict.fromkeys(d.grad, refused),
                       tensor_layers={t: (refused,) * len(found) for t, found in d.tensor_layers.items()},
                       params={p: replace(r, reading=exact(refused), layers=dict.fromkeys(r.layers, exact(refused)))
                               for p, r in d.params.items()},
                       crossovers={}, unsound={}, stated=(), reach_on=None)


def compared_reading(d: Derivation, optimizer=None, *, first_pass: bool) -> Derivation:
    """The reading measured rows are compared with (`_checks`), memoised on ``d``: its change rows held, at the step-1
    updates under ``optimizer`` (`first_step_reading`, else `held_reading`); its forward rows, their crossovers and
    unsoundness `forward_reading`'s. Each part's reach is probed on its own sweep (`Derivation.reach_on`)."""
    key = ("compared", optimizer, first_pass)
    if key not in d.memo.orders:
        reading = held_reading(d) if optimizer is None else first_step_reading(d, optimizer)[1]
        if (forward := forward_reading(d, first_pass)) is not d:
            def rows(field: str) -> dict:
                return ({k: v for k, v in getattr(reading, field).items() if k[0] != "forward"}
                        | {k: v for k, v in getattr(forward, field).items() if k[0] == "forward"})
            reading = replace(reading, forward=forward.forward, crossovers=rows("crossovers"), unsound=rows("unsound"),
                              stated=reading.stated + tuple(s for s in forward.stated if s not in reading.stated),
                              reach_on=(forward, (reading.reach_on or (None, reading))[1]))
        d.memo.orders[key] = reading
    return d.memo.orders[key]


def first_step_eps_crossed(d: Derivation, optimizer, axis: str, ratios) -> dict[tuple[str, str], str]:
    """The first step's change rows whose slope along ``axis`` over ``ratios`` differs between its step-1 updates
    damped by the eps the executed rules size and undamped (`first_step_reading`), why, by row: a step-1 gradient
    meets its eps where the base constants put it (`EPS_DAMPED_ONSET`), which the theory does not locate, so such a row
    has no one exponent at the measured sizes."""
    damped_scales, damped = first_step_reading(d, optimizer)
    free_scales = first_updates(d, optimizer, damping=False)
    moved = sorted(name for name, s in damped_scales.items() if s != free_scales[name])
    if not moved:
        return {}
    free = first_step_reading(d, optimizer, damping=False)[1]
    why = (f"its first step reads the eps-damped step-1 updates of {moved}, which differ from their undamped ones: "
           "where a step-1 gradient meets the eps the rules render rests on the base constants (`EPS_DAMPED_ONSET`), "
           "which the theory does not locate")

    def slope(reading: Derivation, t: str) -> float | None:      # to 1e-9: an exact ratio's slope, float rounding cut
        return None if reading.delta.get(t) is None else round(engine_slope(reading.delta[t], axis, ratios), 9)
    return {("delta", t): why for t in damped.delta.keys() | free.delta.keys() if slope(damped, t) != slope(free, t)}


def _reading_label(reading: EpsReading) -> str:
    where = f"{reading.scale} scale" if reading.step is None else f"step {reading.step} ({reading.bracket})"
    where = where if reading.slice is None else f"{where}, slice {reading.slice}"
    return where if reading.layer is None else f"{where}, at the earliest layer of {reading.layer}'s block"


def damped_bounds(d: Derivation, optimizer, rules, names, executed: Executed, axis, ratios) -> dict[str, tuple]:
    """Each damped row's (bound, ceiling, incomplete, earliest) from the solver's readings at the executed row slices
    (`solve.executed_eps_readings`); ``earliest``: the rendered eps is sized on earliest layers' readings alone
    (`solve.EARLIEST_LAYER`), no other reading of its size. Two-sided where the rendered eps is not that sizing (it rests on readings the step
    does not make), or where it is the reading of an onset step the run executes (``executed.steps`` from a fresh
    model, whatever gradient scale the rows compare with), both brackets alike there. Else LOWER, eps sized on a reading
    not executed (a gradient scale's state, a later step, one bracket only):
    ceiled at the executed steps' larger bracket, and its coverage reported incomplete."""
    read = executed_eps_readings(d, optimizer, names, executed.row_keyed)
    found = {}
    for name in names:
        slope, r = engine_slope(rules[name].eps, axis, ratios), d.params[name]

        def at(gradient) -> float:
            return engine_slope(optimizer.eps(replace(r, eps_gradient=gradient), rules[name].multiplier), axis, ratios)
        if read is None or read[1][name] is None:
            found[name] = (Bound(LOWER, "eps is sized on no reading the solver derives"), None,
                           "the solver derives no eps reading here", False)
            continue
        readings, size = read[0][name], read[1][name]
        if abs(at(size) - slope) > 1e-9:
            found[name] = (None, None, None, False)
            continue
        sized = [reading for reading in readings if abs(at(reading.gradient) - slope) <= 1e-9]
        earliest = bool(sized) and all(reading.layer is not None for reading in sized)      # rests on that reading alone
        observed: dict[int, dict[str, list]] = {}       # per executed step, per bracket
        for reading in readings:
            # a step with an open init mean along the axis is no reading the run makes
            if ((reading.open_mean is None or reading.open_mean.get(axis) == 0)
                    and reading.step is not None and reading.step <= executed.steps):
                observed.setdefault(reading.step, {}).setdefault(reading.bracket, []).append(reading.gradient)
        step_eps = {k: [at(mono_min(grads)) for grads in by.values()] for k, by in observed.items()
                    if set(by) == {"aligned", "lower"}}
        if any(max(values) <= slope + 1e-9 for values in step_eps.values()):
            found[name] = (None, None, None, earliest)
            continue
        sizing = sorted({_reading_label(reading) for reading in readings if at(reading.gradient) <= slope + 1e-9})
        shrinking = next((r.open_mean for r in readings if r.open_mean is not None and r.open_mean.get(axis)), None)
        found[name] = (Bound(LOWER, f"eps is sized on {'; '.join(sizing)}"),
                       min((max(values) for values in step_eps.values()), default=None),
                       f"its init gradient's mean over positions shrinking as {shrinking} is not derived (the mean of "
                       "its terms against their noise, claims.SUM_OF_MEAN_PLUS_NOISE)" if shrinking is not None else
                       f"its sizing reading ({'; '.join(sizing)}) is not one of steps 1..{executed.steps}", earliest)
    return found


def gradient_reading(d: Derivation, gradient_scale, first_pass: bool) -> tuple:
    """``d``'s gradient and parameter rows read at ``gradient_scale`` (``d`` itself at its own; the init scale on the
    ``first_pass``, before any step, `init_or_refused`), and the backward regimes that reading states; the other
    reading keeps the derivation's `assumptions.propagation` fixed point (as solve.py, step_damping.py)."""
    scale = GradientScale(gradient_scale)
    own = scale == d.assumptions.gradient_scale
    regimes = () if own else backward_regimes_at(d.graph, d.assumptions, d.scales, scale, d.params).flat
    if scale == GradientScale.INIT and first_pass:
        return init_or_refused(d, scale), regimes
    if own:
        return d, ()
    with scoped(zero_set(d)):
        return evaluate_resolved(d.graph, d.scales, replace(d.assumptions, gradient_scale=scale),
                                 d.evaluated_factors), regimes


UPPER_ONLY_DAMPED = "its eps is sized on a gradient the derivation only bounds above"     # a damped row left open


def _checks(graph, d, rules, axis, ratios, data, gradient_scale, executed: Executed, *, step: int,
            left_out: frozenset = frozenset(), own_row_budget: float | None = None) -> list[Check]:
    """Fit measurements (``data``: {ratio: {key: per-seed values}}) and compare them with a derivation (shared by both
    torch executors), the first step's displacements too (`_update_checks`); each check carries the side on which the
    derivation's exponent is only a bound (`bounds`). ``left_out``: measured keys the caller judged and removed.
    ``step``: the last optimizer step the measured change covers (`Derivation.crossed_along`). The measured passes hold
    the measured step's top-k selections (`HeldSelection`), so the change rows are the derivation's `held_reading` (a
    first step's at its step-1 updates, `first_updates`, undetermined where its eps damping moves them,
    `first_step_eps_crossed`; the class probes' at step 1 in every run); the gradient and parameter rows read ``d``
    itself (the steps before re-select freely, the gradient pass is the first draw)."""
    keys = set(data[ratios[0]])
    for ratio in ratios:
        if set(data[ratio]) != keys:
            raise ValueError(f"quantities not measured at every ratio {tuple(ratios)} along {axis}: "
                             f"ratio {ratio}, missing {keys - set(data[ratio])}, extra {set(data[ratio]) - keys}")
    grads, gradient_regimes = gradient_reading(d, gradient_scale, executed.first_pass)
    if executed.earliest != (earliest := earliest_on(grads, axis, ratios)):
        raise ValueError(f"the gradient rows were measured at the earliest layer for {sorted(executed.earliest)}, but "
                         f"the reading compared selects {sorted(earliest)} along {axis}")
    off_branch = _off_branch(d, axis, executed.dtype, executed.off_branch)
    class_branch = {key: _off_branch(d, axis, executed.dtype, found) for key, found in executed.class_off.items()
                    if found}       # by class probe, from its own endpoints
    first, grads = _evidenced(forward_reading(d, executed.first_pass), executed), _evidenced(grads, executed)
    derived = _evidenced(d, executed)
    d = held_reading(derived)
    x = np.array(executed.x)
    structural_zero = _structural_zeros(graph)
    ray = {axis: Fraction(1)}

    def read(optimizer, through: int) -> tuple:
        """(change rows, their delta-kind unsoundness and crossings, why unread, the rows its eps damping crosses:
        `first_step_eps_crossed`): step 1's under ``optimizer``, else ``d``'s, measured through step ``through``."""
        reading, why, eps_damped = d, None, {}
        if optimizer is not None:
            try:
                reading = _evidenced(first_step_reading(derived, optimizer)[1], executed)    # re-derived
                eps_damped = first_step_eps_crossed(derived, optimizer, axis, ratios)
            except UNSOLVED as error:
                why = f"its first step's change does not evaluate: {type(error).__name__}: {error}"
        return (reading, {k: v for k, v in reading.unsound_along(ray).items() if k[0] == "delta"},
                {k: c for k, c in reading.crossed_along(axis, ratios, step=through, tolerance=SMALL_SIZES).items()
                 if k[0] == "delta"}, why, eps_damped)

    # the change rows measured through ``step``, and the class probes' (step 1 in every run)
    readings = {False: read(executed.stepped, step), True: read(executed.probed, 1)}
    changes = readings[False][0]
    sources = ((first, ("forward",)), (grads, ("grad", "param")))
    unsound = {k: v for source, kinds in sources for k, v in source.unsound_along(ray).items() if k[0] in kinds}
    crossed = {key: found for source, kinds in ((first, ("forward",)), (grads, ("grad", "param")))
               for key, found in source.crossed_along(axis, ratios, step=step, tolerance=SMALL_SIZES).items()
               if key[0] in kinds}
    one_sided = bounds(changes, grads, axis, executed.first_step, executed.varying, derived, executed.stepped)
    damped, optimizer = [name for quantity, name in keys if quantity == "damped"], executed.optimizer
    # the damped rows measured, those the caller left out, and those left unread for differing units at roundoff
    # (`_mixed_roundoff`)
    measured = ({name for quantity, name in keys | left_out if quantity == "damped"}
                | {name for quantity, name in executed.unread if quantity == "damped"})
    if measured and optimizer is None:
        raise ValueError(f"damped statistics {sorted(measured)} need the optimizer whose eps they check")
    if optimizer is not None and measured != set(eps_params(d, optimizer)):
        raise ValueError(f"damped statistics measured for {sorted(measured)}, but the parameters whose step has an eps "
                         f"are {sorted(eps_params(d, optimizer))}")
    damped_rows = damped_bounds(d, optimizer, rules, damped, executed, axis, ratios) if damped else {}
    in_stream = {op.param.name: stream for stream, block in roles.blocks(graph).items() for op in block.ops
                 if op.param is not None}
    eps_crossed = {name: damped_crossings(d, name, optimizer, axis, ratios, step, executed.held) for name in damped}
    own_rows = _own_rows([name for quantity, name in data[ratios[0]] if quantity == "own"], derived, grads, rules,
                         axis, ratios, step, executed, budget=own_row_budget)
    checks = []
    for key in data[ratios[0]]:
        quantity, name = key
        if quantity == "update":
            continue        # `_update_checks`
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
            zero = [r for r, y in zip(ratios, ys) if y == 0]
            everywhere = len(zero) == len(ys)
            checks.append(Finding(quantity, name, f"RMS {ys} along {axis}", (
                "exactly zero at every ratio where the derivation predicts no structural zero (`onset`)"
                if everywhere else f"zero at ratios {zero} only: no log-slope"), everywhere))
            continue
        varying = key in executed.varying
        if not varying and any(y == 0 for v in seeds for y in v):
            raise zero_seed(quantity, name, seeds, axis)
        if varying and len(seeds[0]) > 1 and any(sum(y > 0 for y in v) == 1 for v in seeds):
            raise UnsupportedMeasurementError(f"{quantity} {name}: one seed alone is nonzero at a ratio, so the "
                                              f"jackknife leaving it out has no log-slope: {seeds} along {axis}")
        f = fit(x, seeds, _POWER.get(quantity, 1), varying=varying)
        unmeasured = executed.unmeasured.get(name) if quantity == "damped" else None   # a damped row's units unread

        def undetermined(why: str, share: float = f.share, unresolved: frozenset = frozenset(),
                         crossings: tuple = ()) -> Check:
            return Check(quantity, name, math.nan, f.slope, f.se, len(seeds[0]), share=share, undetermined=why,
                         unmeasured=unmeasured, unresolved=unresolved, crossings=crossings)
        if quantity == "forward":
            if not executed.first_pass and _zero_init_use(graph, name):
                continue        # not expected after a step (`expected_quantities`): no exponent of its own
            m = first.forward.get(name)
        elif quantity == "grad":
            m = grads.grad.get(name)
        elif quantity == "delta":
            m = changes.delta.get(name)
        elif quantity == "damped":
            m = rules[name].eps
            if isinstance(m, Undetermined):
                checks.append(undetermined(f"its eps is undetermined: {m}", 1.0))
                continue
            gradient = grads.params[name].grad
            if isinstance(gradient, Undetermined):      # as on a refused init reading (`init_or_refused`)
                checks.append(Check(quantity, name, math.nan, f.slope, f.se, len(seeds[0]),
                                    undetermined=f"its eps is sized on its gradient, which is {gradient}"))
                continue
            if damped_rows[name][3] and (few := executed.blocks.get(in_stream.get(name))) is not None and \
                    few < EARLIEST_DEPTH:
                checks.append(undetermined(
                    "outside the asymptotic claim's depth range: its eps is sized on its earliest layer's reading "
                    f"(`solve.EARLIEST_LAYER`), claimed from {EARLIEST_DEPTH} blocks (`solve.EARLIEST_DEPTH`), "
                    f"measured from {few}", 1.0))
                continue
        elif quantity in CLASS_QUANTITIES:
            probes = readings[True][0]
            m = mono_max([probes.delta[t.name] for t in graph.loss_inputs if probes.delta.get(t.name) is not None])
        elif quantity == "own":
            found = _own_at(name, own_rows, derived, grads, rules, axis, ratios, step, executed)
            if isinstance(found, str):
                checks.append(undetermined(found))
                continue
            m, own_bound, own_crossed, own_stated = found
        elif quantity == "init":
            m = d.scales[name].sigma
        else:
            r = grads.params.get(name)
            m = None if r is None else r.grad if isinstance(r.grad, Undetermined) else rules[name].multiplier + r.grad
        if m is None:
            raise ValueError(f"{quantity} {name}: the derivation has no exponent to compare with")
        if isinstance(m, Undetermined):     # a row of a refused init reading (`init_or_refused`)
            checks.append(Check(quantity, name, math.nan, f.slope, f.se, len(seeds[0]), share=f.share,
                                undetermined=str(m)))
            continue
        # a class quantity is compared with the loss inputs' change: their rows decide its soundness and crossovers
        rows = ([("delta", t.name) for t in graph.loss_inputs] if quantity in CLASS_QUANTITIES
                else [("delta", op.output.name) for op in param_uses(graph, name)] if quantity == "own" else [key])
        _, delta_unsound, delta_crossed, change_unread, eps_damped = readings[quantity in STEP_QUANTITIES]
        if violated := [v.issue for k in rows for v in (unsound | delta_unsound).get(k, ())]:
            checks.append(undetermined(f"its derived exponent rests on rule requirements violated along {axis}, so "
                                       f"bounds nothing: {violated}"))
            continue
        reads = rows + [("param", name)] * (quantity == "damped")    # its eps is sized on the gradient's row
        probed = class_branch.get((quantity, name), {})
        if off := list(dict.fromkeys(why for k in reads for why in off_branch.get(k, ()) + probed.get(k, ()))):
            checks.append(undetermined(f"not derived for this run: {'; '.join(off)}"))
            continue
        # its eps sized on an upper-only gradient: along this axis (`bounds`), or at a state this run reads
        # (`upper_only_eps`)
        above = one_sided.get(("param", name))
        above = above.why if above is not None and above.side == UPPER else None
        short = (upper_only_eps(d.params[name], run_scales(gradient_scale, executed.first_pass), step)
                 if quantity == "damped" else None)
        if quantity == "damped" and (above is not None or short is not None):
            reasons = unattained_reasons(grads, name)
            why = (f"it rests on the unattained {', '.join(f'`{r}`' for r in reasons)}" if reasons else None, above,
                   short)
            checks.append(undetermined(f"{UPPER_ONLY_DAMPED}, so it may damp every step: "
                                       f"{'; '.join(w for w in why if w is not None)}"))
            continue
        crossings = ([c for k in rows for c in (crossed | delta_crossed).get(k, ())]
                     + (own_crossed if quantity == "own" else [])
                     + (eps_crossed[name] if quantity == "damped" else []))
        if crossings:
            checks.append(undetermined(
                f"{Unresolved.CROSSOVER.value}, so it has none over ratios {tuple(ratios)}: "
                + "; ".join(dict.fromkeys(finite_width.unlocated(c, d) or (
                    f"{c} under {[s.name for s in c.under]}" if c.under else str(c)) for c in crossings)),
                unresolved=frozenset({Unresolved.CROSSOVER}), crossings=tuple(crossings)))
            continue
        if change_unread and (quantity == "delta" or quantity in CLASS_QUANTITIES):
            checks.append(undetermined(change_unread))
            continue
        if (quantity == "delta" or quantity in CLASS_QUANTITIES) and (
                eps_rows := list(dict.fromkeys(eps_damped[k] for k in rows if k in eps_damped))):
            checks.append(undetermined(
                f"measured across where its first step's eps damps it along {axis}: {'; '.join(eps_rows)}"))
            continue
        engine = engine_slope(m, axis, ratios)
        bound, floor, ceiling, incomplete = own_bound if quantity == "own" else one_sided.get(key), None, None, None
        if bound is not None and bound.side == UNDETERMINED:
            checks.append(undetermined(f"its derived exponent's side is undetermined: {bound.why}"))
            continue
        if quantity in CLASS_QUANTITIES:
            bound = Bound(UPPER, "one class's own step, or its decay, moves the loss inputs at most as the whole step "
                                 "does (a change's exponent is the largest of its contributions)")
        if quantity == "damped":
            bound, ceiling, incomplete, _ = damped_rows[name]
        if bound is not None and bound.floor is not None:
            floor = engine_slope(bound.floor, axis, ratios)
            if (bound.floor.get(axis) >= m.get(axis) if is_mono(bound.floor) and is_mono(m) else floor >= engine):
                # its attained part leads over these ratios: two-sided here, but for a raising lift
                bound, floor = None if bound.lift is None else replace(bound, side=LOWER, floor=None), None
        stated = d.stated + (gradient_regimes if quantity in ("grad", "param") else ()) + (
            own_stated if quantity == "own" else ())
        checks.append(Check(quantity, name, engine, f.slope, f.se, len(seeds[0]), bound, floor,
                            stated=tuple(dict.fromkeys(stated)), share=f.share, pooled=varying, ceiling=ceiling,
                            incomplete=incomplete,
                            unmeasured=unmeasured))
    seed_count = len(next(iter(data[ratios[0]].values()), ()))
    checks += [Check(*key, math.nan, math.nan, math.nan, seed_count, undetermined=why,
                     unresolved=frozenset(filter(None, (executed.lost.get(key),))))
               for key, why in executed.unread.items()]
    remainders = (frozenset() if executed.first_step is None
                  else eps_remainders(derived, executed.first_step, param_geometry(derived.graph)))
    checks += _update_checks(derived, rules, axis, ratios, data, checks, grads, executed, remainders)
    # a row a safe-end lr reached reads against its shift, with what that rests on (`_transfer_spread`)
    return [replace(c, spread=found[:2], stated=tuple(dict.fromkeys(c.stated + found[2])))
            if isinstance(c, Check) and (found := executed.spread.get((c.quantity, c.name))) else c
            for c in checks]


def _own_row(name: str, derived: Derivation, grads: Derivation, rules, axis: str, ratios, step: int,
             executed: "Executed") -> tuple | str:
    """Parameter ``name``'s own row's (derived exponent, `Bound`, crossovers, stated), or why it is unread."""
    first_step, own_stated = executed.probed_first, ()      # a class probe reads step 1 in every run
    gain = Mono() if first_step is None else _first_gain(derived, name, first_step, axis)
    # undetermined: a refused init reading (`init_or_refused`); no first step reads no gradient
    gradient = None if first_step is None else grads.params[name].reading.gradient
    scales = next((v for v in (gain, gradient) if isinstance(v, Undetermined)), None)
    if scales is None and first_step is not None:
        scales = first_scales(derived, name, first_step, rules[name].multiplier, gradient, gain)
    if gain != Mono() and not isinstance(gain, Undetermined):
        own_stated = (FIRST_STEP_ROW_SPACE,)
    if name in executed.alignment:      # its verdict at the gate's level: `aligned_rows`
        own_stated += (FIRST_STEP_ALIGNMENT,)
    if isinstance(scales, Undetermined):
        return f"its first {'gradient' if scales is gradient else 'update'} is {scales}"
    try:
        # no first step: the first step's rank, rank one included, is in its scales (`_first_gain`); the use counts
        # the lifts rest on are checked for every class in `measure` (`rank_one_lifts`)
        m, own_bound, own_crossed = own_bounded(derived, name, axis, ratios, None, scales, step=step,
                                                 executed=executed)
        if first_step is not None:
            own_crossed += first_step_crossings(derived, name, first_step, axis, ratios, executed.held)
    except UNSOLVED as error:
        return (f"its own change's derived exponent does not evaluate, or is bounded on both sides: "
                f"{type(error).__name__}: {error}")
    return m, own_bound, own_crossed, own_stated


def _forks_fitting() -> int:
    """How many forked copies of this process the memory available holds (a worker can come to copy every page it
    shares): the host's available memory, bounded by this cgroup's limit less its use, over this process's live
    footprint (its freed heap returned to the system first); 1 where Linux's /proc does not say."""
    if not os.path.exists("/proc/meminfo"):
        return 1
    libc = ctypes.CDLL(None)
    if hasattr(libc, "malloc_trim"):        # glibc keeps freed heap resident until asked
        libc.malloc_trim(0)
    with open("/proc/meminfo") as info:
        available = next(int(line.split()[1]) for line in info if line.startswith("MemAvailable:"))
    with open("/proc/self/statm") as statm:
        resident = int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024
    for cap, usage in (("memory.max", "memory.current"), ("memory/memory.limit_in_bytes",
                                                          "memory/memory.usage_in_bytes")):
        paths = [f"/sys/fs/cgroup/{name}" for name in (cap, usage)]
        if all(map(os.path.exists, paths)):
            with open(paths[0]) as top, open(paths[1]) as used:
                top, used = top.read().strip(), used.read().strip()
            if top.isdigit():       # else "max": unbounded
                available = min(available, (int(top) - int(used)) // 1024)
    return max(1, available // max(resident, 1))


_FRAME = struct.Struct("!Q")     # a worker message's length, before its pickle


def _send_framed(fd: int, message) -> None:
    """``message`` pickled down the pipe ``fd``, framed by its length (read by `_own_rows` a chunk at a time)."""
    data = bytes(ForkingPickler.dumps(message))
    view = memoryview(_FRAME.pack(len(data)) + data)
    while view:
        view = view[os.write(fd, view):]


def _own_worker(rows, results: int, args: tuple) -> None:
    """A forked worker: the kernel's first out-of-memory victim; for each row name ``rows`` sends (until None), it sends
    down ``results`` ("row", (`_own_row`'s result, its logs: `rule_memo.recorded`)) or ("error", what the row raised),
    then ends."""
    if os.path.exists("/proc/self/oom_score_adj"):
        with open("/proc/self/oom_score_adj", "w") as score:
            score.write("1000")
    while (name := rows.recv()) is not None:
        try:
            _send_framed(results, ("row", rule_memo.recorded(lambda: _own_row(name, *args))))
        except BaseException as error:      # sent with its row, then raised here
            _send_framed(results, ("error", error))
            raise


@dataclass(eq=False)
class _Worker:
    """A forked own-row worker as `_own_rows` holds it: its process, the pipe its rows go down, the read end its framed
    results come up (`_send_framed`) with the bytes read so far, its row (None: none held) and when that was sent."""
    process: multiprocessing.Process
    rows: object
    results: int
    read: bytearray = field(default_factory=bytearray)
    row: str | None = None
    since: float = 0.0

    def fileno(self) -> int:        # `wait` selects on its results
        return self.results

    def message(self) -> bytes | None:
        """A whole message read, taken off the bytes read; None while it is partial."""
        if len(self.read) < _FRAME.size or len(self.read) < _FRAME.size + (size := _FRAME.unpack_from(self.read)[0]):
            return None
        message = bytes(self.read[_FRAME.size:_FRAME.size + size])
        del self.read[:_FRAME.size + size]
        return message


class Undecoded(RuntimeError):
    """An own row's worker message that does not unpickle here."""


def _decoded(message: bytes, name: str) -> tuple:
    try:
        return ForkingPickler.loads(message)
    except Exception as error:
        raise Undecoded(f"own row {name}: its worker's message does not unpickle here") from error


_FORKING = Lock()       # torch's thread count is held at one across one `_own_rows`' forks
# The seconds a forked worker may take over one own row before it is stopped and the row fails (default of
# `module_conformance`'s ``own_row_budget``): the longest own row timed in a release part, DeepSeek-V4.1 experts'
# enc.0.moe.body.w_down read serially in 2,994 s on a 4-core VM, times a margin of 4 for VM variance (up to 30 %) and
# a worker's lost share of the cores; own rows are symbolic (no torch op), so one torch thread does not slow them
# (findings_log 2026-12-02).
OWN_ROW_BUDGET = 12_000.0


def _own_rows(names: list[str], *args, budget: float | None = None) -> dict:
    """The own rows ``names`` (`_own_row`) read ahead in forked workers, one per CPU the memory fits (`_forks_fitting`),
    each with its logs for a replay at its row (`_own_at`): a reading is a function of its inputs (the memos replay what
    they skip), so a worker's result is the serial one. Empty without fork, in a daemon, on one CPU, where a recording
    must run (`rule_memo.must_run`) or under a search budget. Torch is held at one thread across the forks (a worker
    never resizes an inherited pool) and the engine's locks free (`fork_locks.holding`, each fork waiting at most
    ``budget`` seconds for the fork lock and every fork's locks together, else it raises). A worker holding a row past
    ``budget`` seconds (default `OWN_ROW_BUDGET`) is stopped and the row fails (a worker stuck on a lock or pool another
    thread held at the fork, inside torch, HiGHS or an import, or mid-message: results are read as they come, framed,
    and every join waits by the deadline). A row whose worker is killed by SIGKILL (the kernel for memory, or an
    external kill: not told apart) is left to be read here, with a warning; the first row in order that fails otherwise
    raises (a message that does not unpickle, or any other end, fails its row), the rows after it unread."""
    names, budget = list(dict.fromkeys(names)), OWN_ROW_BUDGET if budget is None else budget
    if not 0 < budget < math.inf:
        raise ValueError(f"own rows: a row budget is a positive finite number of seconds, not {budget}")
    count = min(len(names), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1,
                _forks_fitting())
    if (count < 2 or "fork" not in multiprocessing.get_all_start_methods() or multiprocessing.current_process().daemon
            or rule_memo.must_run() or search_steps_remaining() is not None):
        return {}
    context, order = multiprocessing.get_context("fork"), {name: k for k, name in enumerate(names)}
    workers, todo, found, lost, failed, unreaped = [], names[::-1], {}, [], {}, []

    def join(worker: _Worker, until: float) -> None:
        worker.process.join(max(0.0, until - time.monotonic()))

    def stop(worker: _Worker, error: BaseException | None = None) -> None:
        """``worker`` killed and reaped within the budget; else its pid is kept (``error``, its row's, notes it)."""
        worker.process.kill()
        join(worker, time.monotonic() + budget)
        if worker.process.exitcode is None:
            unreaped.append(worker.process.pid)
            if error is not None:
                error.add_note(f"its worker (pid {worker.process.pid}) was not reaped within the row budget")

    def fail(worker: _Worker, error: BaseException) -> None:
        """``worker``'s row's failure; the workers holding later rows are stopped (a serial run reads none)."""
        failed[worker.row] = error
        worker.row = None
        first = min(failed, key=order.get)
        for other in workers:
            if other.row is not None and order[other.row] > order[first]:
                other.process.kill()
                other.row = None

    def ended(worker: _Worker) -> None:
        """``worker``'s results ended: killed by SIGKILL, the row it held is read here; past its deadline still alive,
        it is stopped and its row fails; else that row fails."""
        name = worker.row
        join(worker, worker.since + budget)
        if worker.process.exitcode is None:
            if name is not None:
                error = TimeoutError(f"own row {name}: its worker closed its pipe but did not end within the row "
                                     f"budget ({budget:g} s); it was stopped")
                fail(worker, error)
                stop(worker, error)
            else:
                stop(worker)
        elif name is None:      # it had sent every result
            return
        elif worker.process.exitcode == -signal.SIGKILL:
            lost.append(name)
            worker.row = None
        else:
            fail(worker, RuntimeError(f"own row {name}: its worker ended with exit code {worker.process.exitcode}"))

    def received(worker: _Worker, message: bytes) -> None:
        name = worker.row
        try:
            kind, value = _decoded(message, name)
        except Undecoded as error:      # failed in row order, as a row raising
            fail(worker, error)
            return
        if kind == "error":
            value.add_note(f"own row {name}, read in a forked worker")
            fail(worker, value)
        else:
            found[name] = value
            hand(worker)

    def late(worker: _Worker) -> None:
        """``worker`` held its row past the budget (a message unsent or half sent): it is stopped and the row fails."""
        error = TimeoutError(f"own row {worker.row}: unread after the row budget ({budget:g} s); its worker was "
                             "stopped")
        fail(worker, error)
        stop(worker, error)

    def hand(worker: _Worker) -> None:
        worker.row = todo.pop() if todo and not failed else None
        worker.since = time.monotonic()
        try:
            worker.rows.send(worker.row)
        except OSError:     # killed since its last result (a broken pipe)
            ended(worker)
    try:
        until = time.monotonic() + budget       # the forks' start: the fork lock and every fork's locks
        if not _FORKING.acquire(timeout=budget):
            raise TimeoutError(f"own rows: another thread's forks held the fork lock past the row budget ({budget:g} s)")
        try:
            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            gc.freeze()         # the collector then leaves the shared objects' pages alone in the workers
            try:
                with fork_locks.holding(until) as held:
                    for _ in range(count):
                        (taken, rows), (readable, writable) = context.Pipe(duplex=False), os.pipe()
                        try:
                            process = context.Process(target=_own_worker, args=(taken, writable, args), daemon=True)
                            process.start()
                        except BaseException:
                            rows.close()
                            os.close(readable)
                            raise
                        finally:
                            taken.close()
                            os.close(writable)
                        workers.append(_Worker(process, rows, readable))
                        if held.missed:
                            raise TimeoutError(f"own rows: the engine's locks were not free within the row budget "
                                               f"({budget:g} s) at a fork: a worker could wait on one for good")
            finally:
                gc.unfreeze()
                torch.set_num_threads(threads)
        finally:
            _FORKING.release()
        for worker in workers:
            hand(worker)
        while busy := [worker for worker in workers if worker.row is not None]:
            ready = wait(busy, timeout=max(0.0, min(worker.since for worker in busy) + budget - time.monotonic()))
            for worker in ready:
                if worker.row is None:      # stopped by a failure read earlier in this batch
                    continue
                chunk = os.read(worker.results, 1 << 16)
                if not chunk:       # it ended (a row it was sent unread, or a message half sent)
                    ended(worker)
                worker.read += chunk
                while worker.row is not None and (message := worker.message()) is not None:
                    received(worker, message)
            overdue = [worker for worker in busy if worker.row is not None and worker not in ready
                       and time.monotonic() - worker.since > budget]
            fresh = set(wait(overdue, timeout=0))       # bytes came since: read next round
            for worker in sorted(overdue, key=lambda worker: order[worker.row]):
                if worker.row is not None and worker not in fresh:      # not stopped by an earlier one's failure
                    late(worker)
    finally:
        for worker in workers:
            worker.rows.close()
            os.close(worker.results)
            if worker.process.exitcode is None:     # its results, if any, are received
                stop(worker)
    if unreaped:
        warnings.warn(f"own rows: workers {unreaped} were killed but not reaped within the row budget",
                      RuntimeWarning, stacklevel=2)
    if failed:
        raise failed[min(failed, key=order.get)]
    if lost:
        warnings.warn(f"own rows {sorted(lost)} read here: worker killed by SIGKILL; cause not attributed (memory "
                      "pressure or an external kill)", RuntimeWarning, stacklevel=2)
    return found


def _own_at(name: str, own_rows: dict, *args) -> tuple | str:
    """Row ``name``'s `_own_row`: read ahead (`_own_rows`), its logs replayed here, else read here."""
    if (found := own_rows.get(name)) is None:
        return _own_row(name, *args)
    found, logs = found
    logs.replay()
    return found


# How many powers of the axis below their derived steps the other classes' steps are put to read one class's own change
OWN_SUPPRESSION = 8


# how a reading at other scales fails (`reading`): a refusal, or the LP not solving at those scales
UNSOLVED = (*REFUSALS, ValueError)


def _own_reading(d: Derivation, name: str, axis: str, scales: Mapping | None = None) -> Derivation:
    """``d`` read with every class but ``name`` stepping and growing `OWN_SUPPRESSION` powers of ``axis`` below its
    own (``scales``, default the derivation's), so no change reaches ``name``'s inputs."""
    scales = d.scales if scales is None else scales
    low = Mono.of(**{axis: -OWN_SUPPRESSION})
    return reading(d, {other: s if other == name else replace(s, **{
        part: None if getattr(s, part) is None else getattr(s, part) + low for part in ("mu", "grown")})
        for other, s in scales.items()})


def own_change(d: Derivation, name: str, axis: str, uses, scales: Mapping | None = None) -> Mono | None:
    """The derived change of parameter ``name``'s use outputs ``uses`` from its own step alone (its update times its
    input, `_own_reading`). None where it has none; `UNSOLVED` where it fails."""
    e = _own_reading(d, name, axis, scales)
    return mono_max([e.delta[t] for t in uses if e.delta.get(t) is not None])


def own_bounded(d: Derivation, name: str, axis: str, ratios, first_step, scales: Mapping | None = None, *,
                step: int = 1, executed: "Executed") -> tuple:
    """(`own_change` at ``name``'s uses read at ``scales``, the `Bound` it carries along ``axis``, the own reading's
    crossovers of optimizer step ``step`` its uses cross over ``ratios``, read with ``executed``'s evidence
    (`_evidenced`: the reading re-derives its crossovers): no bound where a use leading it is two-sided, else the
    leading uses' bounds (`bounds`: unattained claims, depth sums, a first step's rank-one lift and activation
    alignment) merged; opposite sides or an undetermined bound refuse (`bounds._merged`)."""
    e = _evidenced(_own_reading(d, name, axis, scales), executed)
    rows = {op.output.name: e.delta[op.output.name] for op in param_uses(d.graph, name)
            if e.delta.get(op.output.name) is not None}
    m = mono_max(list(rows.values()))
    if m is None:
        return None, None, []
    crossed = e.crossed_along(axis, ratios, step=step, tolerance=SMALL_SIZES)
    crossings = [c for t in rows for c in crossed.get(("delta", t), ())]
    top = engine_slope(m, axis, ratios)
    found = bounds(e, e, axis, first_step)
    leading = [found.get(("delta", t)) for t, row in rows.items()
               if engine_slope(row, axis, ratios) >= top - SLOPE_ROUNDING]
    if None in leading:         # a two-sided use attains the leading term
        return m, None, crossings
    if undetermined := [b.why for b in leading if b.side == UNDETERMINED]:
        raise DerivationError(f"{name}: its leading use's bound is undetermined: {undetermined}")
    return m, reduce(lambda a, b: _merged(("own", name), a, b), leading), crossings


def first_update(d: Derivation, name: str, optimizer: Optimizer, alpha, gradient) -> Mono | Undetermined:
    """Parameter ``name``'s derived first-step effective entry change at the first gradient ``gradient`` (effective):
    U1 = lr + alpha + E_1(g1) (`Optimizer.step_entry`): the derivation's lr at the emitted multiplier ``alpha``
    (`Optimizer.lr`: the step it sizes at `Optimizer.step_gradient` to move mu) applied to the first step's entry, at
    the rank that step executes."""
    r = d.params[name]
    lr, first = optimizer.lr(r, alpha), optimizer.step_entry(r, alpha, gradient, first=True)
    for entry in (lr, first):
        if isinstance(entry, Undetermined):
            return entry
    return lr + alpha + first


def _first_gain(d: Derivation, name: str, optimizer: Optimizer, axis: str) -> Mono | Undetermined:
    """The action gain ``name``'s first step adds over its rules': the update's gain (`rules.update_gains`, its
    structure and rank cap) with its rank read off the first step's counts ("auto", `step_one_rank`) less the gain at
    the rank its rules read; zero where they agree or no rank setting runs. Undetermined where the counts are not
    declared, or where a sign step's P_eff grows along ``axis`` (as `bounds.rank_one_lifts` refuses it)."""
    r = d.params[name]
    if not r.param.is_matrix:
        return Mono()
    first = optimizer.with_settings_for(r.param, r.geometry, moving=True, rank="auto").first_step_probe()
    if not first_step_reads_counts(optimizer, r):       # no rank setting: one update at every rank
        return Mono()
    if step_one_rank(r.geometry) is None:
        return Undetermined("its first step's rank counts are not declared")
    positions = mono_max([op.attrs.get("action_positions", op.attrs.get("positions")) or ONE
                          for op in param_uses(d.graph, name)])
    structures = [opt.structure_for(r.param, r.geometry) for opt in (first, optimizer)]
    if Structure.SIGN in structures and positions.get(axis) != 0:
        return Undetermined(f"its sign reading's declared P_eff {positions} grows along {axis}")

    def gain(opt, structure) -> Mono:
        return mono_max(update_gains(r.geometry.read_fan_in, r.param.fan_out, structure, positions=positions,
                                     rank=opt.rank_for(r.param, r.geometry)))
    return gain(first, structures[0]) - gain(optimizer, structures[1])


def first_scales(d: Derivation, name: str, optimizer: Optimizer, alpha, gradient,
                 gain: Mono) -> Mapping | Undetermined:
    """``d.scales`` with ``name``'s update at its first step's (`first_update`), moved by the action ``gain`` its
    first step's rank adds (`_first_gain`): what its own change reads there. Undetermined where it takes no step at
    step 1 (`first_updates`: its first gradient comes after another's first step) or that step does not evaluate."""
    try:
        first = first_step_reading(d, optimizer)[0][name].mu
    except UNSOLVED as error:
        return Undetermined(f"its first step does not evaluate: {type(error).__name__}: {error}")
    if first is None:
        return Undetermined(f"{name} has no update at step 1 (`onset`), so no first-step own change")
    u = first_update(d, name, optimizer, alpha, gradient)
    if isinstance(u, Undetermined):
        return u
    return {**d.scales, name: replace(d.scales[name], mu=u + gain)}


def engine_slope(m, axis, ratios) -> float:
    """The engine's slope over the measured range: a power law's exponent, an envelope's fitted (it can vary along the
    axis)."""
    if is_mono(m):
        return float(m.get(axis))
    return float(np.polyfit(np.log(np.array(ratios, dtype=float)),
                            [math.log(m.value(_ratios(axis, r))) for r in ratios], 1)[0])


class _ModuleRecorder(torch.fx.Interpreter):
    """Execute the user's canonical FX graph (`frontend.canonical_graph`), retaining every node's floating value
    (``values``) and other tensor (``ids``). Nodes at ``reference_positions`` execute their reference path (forward and
    backward; `fused_reference`), checked equal to the fused op in float64 at each pass, and their intermediates are
    retained under ``(node, role)``.
    ``keep_values``: every node's value stays in ``env`` (`rerun`)."""

    def __init__(self, graph, traced, reference_positions=frozenset(), keep_values=False):
        super().__init__(graph, garbage_collect_values=not keep_values)
        stacks = traced.stack_outside
        self.reference_positions = reference_positions
        self.values = {}
        self.recorded = set()       # ids of the node values in ``values`` (which keeps them alive)
        self.ids = {}
        self.objectives = []        # nodes marked `objective`: auxiliary loss terms (the graph's loss inputs)
        self.returned = []          # the nodes the module returns
        self.unread = {}            # an executed graph reads every node
        self.positions = _node_positions(self.module, stacks)
        self.blocks, self.stream_inputs = _stacks_of(self.module, traced)

    def rows(self, roles_at) -> tuple[int, int]:
        """(batch, positions) of the loss values (``roles_at``: a structural position's `Traced.loss_roles`); a
        pairwise input's positions are its queries."""
        rows = set()
        for name in self.returned[:1] + self.objectives:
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

    def loss(self, roles_at, objective: "_HeldObjective", auxiliary: Mapping) -> torch.Tensor:
        """The mean loss (`mean_loss`'s convention) over the batch and positions (`rows`): the loss boundary's declared
        ``objective`` on the first returned value (`Graph.loss`), plus each auxiliary objective's (``auxiliary``: by
        its structural position, `_auxiliary`), each on its value laid out by `laid_out`."""
        batch, positions = self.rows(roles_at)
        total = objective(*self.laid_out(roles_at, self.returned[0]), batch)
        for name in self.objectives:
            if (held := auxiliary.get(self.positions[name])) is None:
                raise UnsupportedMeasurementError(f"{name}: an auxiliary objective with no declared loss input")
            total = total + held(*self.laid_out(roles_at, name), batch)
        return total / (batch * positions)

    def laid_out(self, roles_at, name: str) -> tuple[torch.Tensor, int]:
        """Value ``name`` laid out as `_objective` reads it, (batch, positions[, keys], *features): each role's axes in
        order, its batch and position axes merged; and its feature axis count."""
        x, roles = self.values[name], roles_at[self.positions[name]]
        order = [k for role in ("batch", "pos", "key", "feat") for k, r in enumerate(roles) if r == role]
        if len(order) != x.dim():
            raise UnsupportedMeasurementError(f"{name}: axis roles {roles} beyond batch, positions, keys and features")
        rows = [math.prod(size for size, r in zip(x.shape, roles) if r == role) for role in ("batch", "pos")]
        kept = [x.shape[k] for k in order if roles[k] in ("key", "feat")]
        return x.permute(order).reshape(*rows, *kept), roles.count("feat")

    def stream_nodes(self, prefix: str) -> list[str]:
        """The node of the stream value entering each block of stack ``prefix``, in execution order."""
        blocks = self.blocks[prefix]
        nodes = [self.stream_inputs.get((prefix, block)) for block in blocks]
        if unread := [node for node in nodes if node in self.unread]:
            raise UnsupportedMeasurementError(self.unread[unread[0]])
        if missing := [block for block, node in zip(blocks, nodes) if node not in self.values]:
            raise UnsupportedMeasurementError(f"stack {prefix!r}: no floating stream value is identified entering "
                                              f"blocks {missing}")
        return nodes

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

    def run_reference(self, node) -> object:
        run = reference(node).run
        args, kwargs = self.fetch_args_kwargs_from_env(node)
        call, buffers = partial(getattr(self, node.op), node.target), {}
        if node.op == "call_module":
            module = self.fetch_attr(node.target)
            run, call = partial(run, module), partial(module_call, module)
            buffers = dict(module.named_buffers(recurse=False))
            kwargs = {**kwargs, **module_parameters(module)}
        self.check_reference(node, call, run, args, kwargs, buffers)
        value, internals = run(*args, **kwargs, **buffers)
        for role, x in internals.items():
            if x.requires_grad:
                x.retain_grad()
            self.values[node.name, role] = x
        return value

    def check_reference(self, node, call, run, args, kwargs, buffers) -> None:
        """Check the reference equals the fused op (``call(args, kwargs)``) in value and in one random-cotangent
        vector-Jacobian product, on float64 copies; ``buffers`` (keyword arguments) are copied, not differentiated."""
        leaves = []

        def double(x) -> object:
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                leaves.append(x.detach().double().requires_grad_())
                return leaves[-1]
            return x

        args, kwargs = torch.utils._pytree.tree_map(double, (args, kwargs))
        kwargs = {**kwargs, **{name: x.to(torch.float64 if x.is_floating_point() else x.dtype, copy=True)
                               for name, x in buffers.items()}}
        with torch.enable_grad():
            fused = call(args, kwargs)
            value = run(*args, **kwargs)[0]
            cotangent = torch.randn(fused.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
            fused_grads, grads = (torch.autograd.grad(out, leaves, cotangent.to(out.device), materialize_grads=True)
                                  for out in (fused, value))
        for what, got, want in [("value", value, fused), *(("vector-Jacobian product", g, f)
                                                           for g, f in zip(grads, fused_grads))]:
            torch.testing.assert_close(got, want, msg=lambda message, what=what: (
                f"{node.name}: the reference path's {what} differs from the fused op's: {message}"))

    def run_node(self, node) -> object:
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
            if node.name in self.stream_inputs.values() and not value.requires_grad and torch.is_grad_enabled():
                value = value.detach().requires_grad_().clone()    # a stream's gradient is read where it enters
            elif id(value) in self.recorded:
                # a recorded tensor again (a pass-through's input: nn.Identity, eval dropout; a returned container's
                # element): its own gradient (GraphModel keeps the alias in eval: its liveness check reads it)
                value = value.view_as(value)
            if value.requires_grad:
                value.retain_grad()
            self.values[node.name] = value
            self.recorded.add(id(value))
        elif isinstance(value, torch.Tensor) and not value.is_complex():
            self.ids[node.name] = value
        return value


def _node_positions(gm, stacks) -> dict:
    """Structural FX positions: outside-stack order, or order within each repeated block (``stacks``:
    `Traced.stack_outside`)."""
    return _node_layout(gm, stacks)[0]


def _node_layout(gm, stacks) -> tuple[dict, dict]:
    """(`_node_positions`, each node's signature by (position, block): its (op, target, operand edges), a block's
    targets relative to its block, a constant the tracer lifted read as one; an edge within its block or back to an
    earlier block of its stack by its offset, into another block as that block's last or index): what makes two
    graphs' nodes correspond. Blocks of one stack must agree, the first reading any outside node where the others read
    the block before (the stack's input is not told from another outside node). Literal arguments (a transpose's axes,
    a reshape's sizes) are no part of it: every build compared is set up by `Traced.init_`, whose `check_forward`
    holds each of them to the probes' power law."""
    positions, blocks, outside, block_counts = {}, {}, 0, {}
    lifted = {name for name, _ in gm.named_buffers(recurse=False)}    # root tensors: the tracer's constants
    for node in gm.graph.nodes:
        found = blocks[node.name] = node_block(node, stacks)
        if found is None:
            positions[node.name] = ("outside", outside)
            outside += 1
        else:
            positions[node.name] = ("stack", found[0], block_counts.get(found, 0))
            block_counts[found] = block_counts.get(found, 0) + 1
    order = {}      # stack -> its blocks in graph order
    for found in block_counts:
        order.setdefault(found[0], []).append(found)

    def edge(found, source) -> tuple:
        at, where = blocks[source.name], positions[source.name]
        if at is None:
            return where
        index = order[at[0]].index(at)
        if found is not None and found[0] == at[0]:
            return ("back", order[at[0]].index(found) - index, where[2])
        return where, "last" if index == len(order[at[0]]) - 1 else index

    structure, block_ops = {}, {}
    for node in gm.graph.nodes:
        found = blocks[node.name]
        target = "constant" if node.op == "get_attr" and str(node.target) in lifted else str(node.target)
        if found is not None:
            head = child_path(*found) + "."
            if target.startswith(head):
                target = child_path(found[0], "*.") + target[len(head):]
        signature = structure[positions[node.name], found] = (node.op, target, tuple(
            edge(found, source) for source in node.all_input_nodes))
        if found is not None:
            block_ops.setdefault(found, []).append(signature)

    def agree(first, other) -> Passed:  # an edge back one block where the first block reads a node outside its stack
        return len(first) == len(other) and all(
            a[:2] == b[:2] and len(a[2]) == len(b[2]) and all(
                x == y or (y[:2] == ("back", 1) and x[0] != "back") for x, y in zip(a[2], b[2]))
            for a, b in zip(first, other))
    for prefix, found in order.items():
        ops = [block_ops[block] for block in found]
        if any(o != ops[1] for o in ops[2:]) or len(ops) > 1 and not agree(ops[0], ops[1]):
            summary = {block: [op for op, *_ in block_ops[block]] for block in found}
            raise UnsupportedMeasurementError(f"stack {prefix!r}: blocks differ in node count, op sequence or operand "
                                              f"edges: {summary}")
    return positions, structure


def _stacks_of(gm, traced) -> tuple[dict, dict]:
    """(per stack of ``gm``, its blocks in execution order; per block, the name of the node entering it as its stream,
    `stream_inputs`)."""
    stacks = traced.stack_outside
    blocks = {prefix: [] for prefix in stacks}
    for node in gm.graph.nodes:
        if (found := node_block(node, stacks)) is not None and found[1] not in blocks[found[0]]:
            blocks[found[0]].append(found[1])
    try:
        found = stream_inputs(gm.graph.nodes, lambda n: node_block(n, stacks), traced.stream_carried)
    except FrontendError as exc:
        raise UnsupportedMeasurementError(str(exc)) from exc
    return blocks, {key: node.name for key, node in found.items()}


def _corresponds(found: Mapping, base: Mapping, what: str) -> None:
    """Raise unless the nodes of signatures ``found`` (`_node_layout`) are the base build's: every position, and each
    node outside the stacks or in a block both builds have, with the same op, target and operand edges (a reordered
    node or swapped operand would put one tensor's reading on another)."""
    if {p for p, _ in found} != {p for p, _ in base}:
        raise UnsupportedMeasurementError(f"{what}: its node positions differ from the traced build's: "
                                          f"{sorted({p for p, _ in found} ^ {p for p, _ in base}, key=str)[:3]}")
    keys = (found.keys() & base.keys()) | {k for k in found.keys() | base.keys() if k[1] is None}
    if differ := sorted((k for k in keys if found.get(k) != base.get(k)), key=str):
        raise UnsupportedMeasurementError(f"{what}: its nodes do not correspond to the traced build's at "
                                          f"{[(k, base.get(k), found.get(k)) for k in differ[:3]]}")


def _recorded_nodes(recorder, name, position) -> list[str]:
    """The FX nodes at one structural position, across every repeated block; at a stack's stream, the node entering
    each block."""
    if position[0] == "stream":
        return recorder.stream_nodes(position[1])
    selected = [node for node, candidate in recorder.positions.items() if candidate == position]
    if not selected:
        raise UnsupportedMeasurementError(f"{name}: traced tensor has no FX node at structural position {position}")
    return selected


def _recorded_values(recorder, name, position, role=None) -> list:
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


def _structural_position(traced, base_positions, name) -> tuple:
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
                 init_law: InitLaw | str, seq_len: int | None = None) -> tuple:
    """The user's ``model`` at ``scale`` initialised by ``rules`` with its multipliers set (a unit gauge's at
    ``seq_len``, `Traced.apply_multipliers`), and its example inputs."""
    branches = factor_branches(d)
    traced.set_multipliers(d.factors, scale, branches)
    traced.init_(model, rules, scale, init_law=init_law)
    traced.apply_multipliers(model, rules, scale, d.factors, branches=branches, derivation=d, seq_len=seq_len,
                             init_law=init_law)
    return model, tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in example(model))


def _built_size(traced, model, scale) -> Callable:
    """Each dim's executed size in ``model`` built at ``scale`` (a dim no parameter holds: its scaled one)."""
    ratios, built = traced.ratios(scale), traced.built_sizes(model, scale)
    return lambda dim: built.get(dim.name, dim.size.count(ratios, dim.base_size))


def _past_crossovers(d: Derivation, rules: Mapping) -> tuple[Derivation, dict]:
    """(``d``, ``rules``) run past every crossover the rules and the derived factors rest on: a build measured there."""
    return (replace(d, crossovers={key: tuple(c for c in cs if c.claim != FLOORED_DIVISOR)
                                   for key, cs in d.crossovers.items()}),
            {name: replace(rule, past_crossover=()) for name, rule in rules.items()})


def _module_measure(build: Callable, example: Callable, traced, d: Derivation, rules, optimizer, axis: str, ratios,
                    *, seeds: int, first_seed: int = 0, **options) -> tuple:
    """`_module_measured`, its null blocks checked to be cancellations in float64 (`_cancellations`) once its pass has
    returned: a float64 rerun beside the pass's last build would hold both."""
    (out, executed, *rest), residues = _module_measured(build, example, traced, d, rules, optimizer, axis, ratios,
                                                        seeds=seeds, first_seed=first_seed, **options)
    rerun = partial(_module_measure, build, example, traced, d, rules, optimizer, axis, ratios, seeds=1,
                    first_seed=first_seed, **{**options, "steps": 1})      # init: one step
    nulls = _cancellations(residues, tuple(range(first_seed, first_seed + seeds)), (axis, tuple(ratios), 1),
                           lambda: rerun()[1], None)
    return (out, replace(executed, nulls=nulls), *rest)


def _module_measured(build: Callable, example: Callable, traced, d: Derivation, rules, optimizer, axis: str,
                     ratios, *, base_lr: float, base_eps: float, base_betas: tuple[float, float], seeds: int,
                     steps: int, device, stack_sizes: Mapping[str, int], first_seed: int = 0,
                     init_law: InitLaw | str = InitLaw.GAUSSIAN, seq_len: int | None = None, data_law=None,
                     gradient_scale: GradientScale | str = GradientScale.INIT) -> tuple:
    """Measure one scaling axis on fresh instances of the user's module, the other stack axes at ``stack_sizes``,
    under the loss boundary's declared objective (`_HeldObjective`, ``data_law`` its targets'): (`measure`'s data and
    `Executed` with no null check, the rows left unchecked, the signal and the unread rows (`_unverified_rows`, an open
    coefficient's `_rows_reached`)), and the null blocks' residues (`_live_blocks`); a gradient row at the layer its
    reading at ``gradient_scale`` selects (`earliest_on`)."""
    if traced.objective_reduction is not None:
        raise UnsupportedMeasurementError("the module returns its objective, a reduction over the batch: module "
                                          "conformance reads per-example values, return them")
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed_scale = {name: value for name, value in traced.bases.items() if name not in traced.build_axes}

    def build_at(values) -> torch.nn.Module:
        return build(**values) if traced.build_with_keywords else build(values["width"])

    base_model = build_at(base)
    base_positions, base_structure = _node_layout(
        canonical_graph(base_model, example(base_model), use_export=traced.use_export)[0], traced.stack_outside)
    streams = [stack_stream(prefix) for prefix in traced.stacks if stack_stream(prefix) in traced.graph.tensors]
    positions = {name: _structural_position(traced, base_positions, name)      # engine tensor -> (position, role)
                 for name in [*traced.layout_nodes, *traced.tensor_nodes, *traced.internal_nodes, *streams]
                 if name in d.graph.tensors}
    reference_positions = frozenset(position for position, role in positions.values() if role is not None)
    uses = _class_uses(d, rules)        # where a node records them
    observed_uses = {t for ts in uses.values() for t in ts if t in positions and ("delta", t) not in traced.unobservable}
    roles_at = {base_positions[node]: roles for node, roles in traced.loss_roles.items()}
    # the class probes read step 1 in every run, so its rank-one lifts' use counts are checked at any step count
    counted, unverified, capped = counted_uses(d, optimizer, rank_one_lifts(d, axis, optimizer), first=True)
    unrecorded = _unrecorded_uses(d.graph, counted, set(positions) | set(traced.integer_inputs))
    counted, unverified = {n: g for n, g in counted.items() if n not in unrecorded}, {**unverified, **unrecorded}
    boundary = d.graph.return_inputs[0]          # the first returned value (`frontend.trace`)
    row_blocks, keyed, units_unread, dropped = slice_rows(d), set(), {}, {}
    opened: dict[tuple[str, str], str] = {}     # (class, coefficient) -> why it is open (`_held_at_base`)
    transfers: dict[tuple[str, str], dict] = {}     # (class, coefficient) -> its renders by ratio (`_executed_rules`)
    executing: dict[float, dict] = {}       # per ratio, the rules its first steps execute (`_executed_rules`)
    eps = None                  # base_eps / T at the first ratio's build, then held (as `measure`'s base seq)
    out, rows, signal, unmatched, retraction, alignment, literal_zeros = {}, set(), {}, set(), {}, {}, {}
    unverified = _unverified_rows(d, unverified)
    unchecked = {}
    flags, residues, pooled = _null_flags(d, 1), {}, {}        # the gradients are read at init
    # step one's change rows lacking every own step at some block, where zero-gradient rows take no step (no decay
    # here, no whole-matrix manifold); each row slice they rest on is checked to cancel there (``residues``)
    changed_null, rests = (null_changes(d.graph, lambda p: p not in d.params or optimizer.manifold_for(
        d.params[p].param, d.params[p].geometry) is None, zero_init_params(d)) if steps == 1 else ({}, {}))
    changed_null = _without_slices(changed_null, rests, frozenset(
        key[1] for key in changed_null if key[0] == "grad" and (key[1] not in positions or key in traced.unobservable)),
        "a row slice it rests on is not recorded", unchecked)
    slices_read = set()         # the slices a pass has left null blocks out on (every later pass must read them too)
    earliest = earliest_on(gradient_reading(d, gradient_scale, True)[0], axis, ratios)       # measured at init
    zero = _structural_zeros(d.graph)
    evidence = Evidence.empty()      # the floored divisors'
    class_off: dict[tuple[str, str], set[str]] = {}
    built_eps: dict[float, list[Built]] = {}     # per ratio, each seed's optimizer's eps (`rendered_eps`)
    # measured sizes may lie past a crossover: running them there is the check (`_evidenced`), not an application
    run, rules = _past_crossovers(d, rules)
    stepped = {name for name, rule in rules.items() if rule.lr is not None and name not in d.unstepped}
    # stream starts whose literal input no stepped parameter computes: unmoved at every step
    fixed = {stream for stream, start in _literal_starts(d.graph).items()
             if not any(op.param is not None and op.param.name in stepped
                        for op in d.graph.upstream_ops((d.graph.tensors[start],)))}
    previous_multipliers = dict(_MULTIPLIERS)
    try:
        for ratio in ratios:
            values = {name: value * (ratio if name == axis else 1) for name, value in base.items()}
            values.update({name: size for name, size in stack_sizes.items() if name != axis})
            values[axis] = round(values[axis])
            acc: dict[tuple[str, str], list[float]] = {}
            for seed in range(first_seed, first_seed + seeds):
                torch.manual_seed(seed)
                scale = {**fixed_scale, **values}
                model, inputs = _initialised(build_at(values).to(device), example, traced, run, rules, scale, device,
                                             init_law, seq_len)
                traced.hold_modes(model.eval())
                graph = canonical_graph(model, inputs, use_export=traced.use_export)[0]    # its record runs: unheld
                traced.hold_modes(model.train())    # a forward reading ``self.training`` traces per mode
                train_graph = canonical_graph(model, inputs, use_export=traced.use_export)[0]
                traced.hold_modes(model.eval())
                for built, mode in ((graph, "eval"), (train_graph, "training")):     # each graph read, each seed
                    _corresponds(_node_layout(built, traced.stack_outside)[1], base_structure,
                                 f"{axis} at ratio {ratio}, seed {seed}, {mode} mode")
                # every pass of this model reuses the first pass's top-k selections
                with HeldSelection() as held:
                    drawn = _rng_state()        # the after pass replays the first pass's random draws (dropout)
                    objective = _HeldObjective(d.graph, boundary, _seeded(d.graph, boundary, traced.ratios(scale)),
                                               seed, data_law)
                    auxiliary = _auxiliary(d.graph, traced, base_positions, traced.ratios(scale), seed, data_law)
                    recorder = _ModuleRecorder(graph, traced, reference_positions)
                    recorder.run(*inputs)
                    recorder.loss(roles_at, objective, auxiliary).backward()
                    batch, T = recorder.rows(roles_at)
                    rows.add(batch * T)
                    eps = base_eps / T if eps is None else eps
                    recorded = {}
                    for name, (position, role) in positions.items():
                        xs = _recorded_values(recorder, name, position, role)
                        recorded[name] = xs
                        if ("forward", name) not in traced.unobservable:
                            acc.setdefault(("forward", name), []).append(_rms(xs))
                            pooled.setdefault(("forward", name), set()).add((ratio, len(xs)))
                        if ("grad", name) not in traced.unobservable and all(x.grad is not None for x in xs):
                            rms = (_first_nonzero([_rms([x.grad], [x]) for x in xs]) if name in earliest
                                   else _rms([x.grad for x in xs], xs))
                            acc.setdefault(("grad", name), []).append(batch * T * rms)
                            pooled.setdefault(("grad", name), set()).add((ratio, 1 if name in earliest else len(xs)))
                    evidence.gather(d.graph, recorded)
                    before = {name: [x.detach().clone() for x in xs] for name, xs in recorded.items()}
                    del recorder, recorded      # every node's value and gradient, read: not held through the steps
                    traced.hold_modes(model.train())        # set up in the mode it steps in
                    # past the first step every row rests on every class's steps: an open coefficient is refused
                    moving = _held_at_base(opened) if steps == 1 else joint
                    if ratio not in executing:
                        executing[ratio] = (_executed_rules(rules, traced.builds(model, scale, traced.bases), ratio,
                                                            opened, transfers) if steps == 1 else rules)
                    groups = traced.param_groups(model, executing[ratio], scale, base_lr, eps, optimizer=optimizer,
                                                 base_betas=base_betas, reference=traced.bases, moving=moving,
                                                 strict=steps > 1)
                    opt = EngineOptimizer(groups, record_damping=True)
                    held_eps = frozenset(n for n, rule in executing[ratio].items() if rule.eps != rules[n].eps)
                    built_eps.setdefault(ratio, []).append(_built(opt.param_groups, traced, model, scale, eps,
                                                                  held_eps))
                    damped = []
                    held_fixed = {name: p.detach().clone() for name, p in model.named_parameters()
                                  if traced.engine_name(name) in d.unstepped}
                    for step in range(steps):
                        opt.zero_grad()
                        held.rewind()
                        traced.hold_modes(model.train())
                        stepper = _ModuleRecorder(train_graph, traced, reference_positions)
                        stepper.run(*inputs)
                        stepper.loss(roles_at, objective, auxiliary).backward()
                        if steps == 1:      # the rows the update is built from: the training forward's (dropout)
                            missing = _slices_unrecorded(stepper, positions, changed_null, residues)
                            if missing & slices_read:
                                raise ValueError(f"row slices {sorted(missing & slices_read)}: their training "
                                                 "gradient recorded at an earlier pass is missing at this one")
                            changed_null = _without_slices(changed_null, rests, missing, "a row slice it rests on "
                                                           "records no training gradient", unchecked)
                            slices_read |= {key[1] for key in changed_null if key[0] == "grad"}
                            _read_alignment(alignment, ratio, d, uses, lambda op: _recorded_values(
                                stepper, op.inputs[0].name, *positions[op.inputs[0].name]),
                                _built_size(traced, model, scale))
                        if counted:
                            size = _built_size(traced, model, scale)

                            def input_values(t) -> list:
                                if (node := traced.integer_inputs.get(t.name)) is not None:    # as its encoding runs
                                    from .torch_ops import ENCODINGS
                                    return [ENCODINGS[t.encoding].build(stepper.ids[n].long(), size(t.dims[0]))
                                            for n in _recorded_nodes(stepper, t.name, base_positions[node])]
                                position, role = _structural_position(traced, base_positions, t.name)
                                return _recorded_values(stepper, t.name, position, role)

                            # traced modules tie no depth (`trace`), so no use's inputs coincide at init
                            _verify_use_counts(d.graph, _expected_uses(counted, traced.ratios(scale)), input_values,
                                               size, first=False, caps=_rank_caps(counted, capped, traced.ratios(scale)))
                        executed_blocks = stepper.blocks
                        del stepper     # likewise, before the probes' passes
                        if step == 0:
                            # per engine parameter, its copies' executed stack blocks (None outside)
                            blocks: dict[str, dict] = {}
                            for torch_name, p in model.named_parameters():
                                if p.grad is not None and traced.engine_name(torch_name) not in d.unstepped:
                                    member = stack_member(traced.stack_outside, torch_name)
                                    blocks.setdefault(traced.engine_name(torch_name), {})[torch_name] = (
                                        None if member is None else executed_blocks[member[0]].index(member[1]))
                            params = dict(model.named_parameters())
                            for name, copies in blocks.items():
                                squares = {n: (b, params[n].grad.pow(2).mean().item()) for n, b in copies.items()}
                                value, count = _copies_pooled(("param", name), squares, flags, residues,
                                                              name in earliest)
                                acc.setdefault(("param", name), []).append(value)
                                pooled.setdefault(("param", name), set()).add((ratio, count))
                            stored = ({n: params[n].detach().clone() for copies in blocks.values() for n in copies}
                                      if steps == 1 else {})
                            stepped = {n for n in blocks if rules[n].lr is not None and not zero("param", n)}
                            found_signal = _gradient_signal(graph, inputs, traced, roles_at, held, stepped,
                                                            objective, auxiliary)
                            if found_signal is None:
                                unmatched |= stepped
                            for name, found in (found_signal or {}).items():
                                signal.setdefault(ratio, {})[name] = tuple(map(max, signal.get(ratio, {}).get(
                                    name, (0.0, 0.0)), found))      # residue at every seed
                            decayed = traced.param_groups(model, executing[ratio], scale, base_lr, eps, optimizer=optimizer,
                                                          base_betas=base_betas, base_weight_decay=DECAY_PROBE,
                                                          reference=traced.bases, moving=moving, strict=steps > 1)

                            def probe() -> tuple:    # every probe pass on one path: the measured passes', eval mode
                                held.rewind()
                                traced.hold_modes(model.eval())
                                with torch.no_grad():
                                    found = _ModuleRecorder(graph, traced, reference_positions)
                                    found.run(*inputs)
                                traced.hold_modes(model.train())
                                return ([found.values[node] for node in found.returned + found.objectives],
                                        {t: _recorded_values(found, t, *positions[t]) for t in observed_uses},
                                        {name: _recorded_values(found, name, position, role)
                                         for name, (position, role) in positions.items()})

                            engine = {id(p): traced.engine_name(name) for name, p in model.named_parameters()}
                            changes, skipped, probed = _class_changes(model, engine, rules, groups, decayed, probe,
                                                                      uses, d.graph)
                            for key, found in probed.items():
                                class_off.setdefault(key, set()).update(found)
                            unchecked.update(skipped)
                            effective = _effective_parameters(model, traced)
                            for name in rules:
                                if name not in effective:
                                    unchecked["init", name] = "no torch parameter of the module holds it"
                                elif (why := _init_unread(d, traced, name)) is not None:
                                    unchecked["init", name] = why
                                else:
                                    acc.setdefault(("init", name), []).append(_rms(effective[name]))
                            for key, change in changes.items():
                                acc.setdefault(key, []).append(change)
                                if key[0] == "own":     # pooled over its uses' recorded copies
                                    pooled.setdefault(key, set()).add(
                                        (ratio, sum(len(before[t]) for t in uses[key[1]])))
                        opt.step()
                        damped.append(damped_sizes(opt, traced.engine_name))
                        if step == 0 and stored:    # each stepped class's stored displacement, pooled as its gradient
                            group = {id(p): g for g in groups for p in g["params"]}
                            for name in blocks.keys() & uses.keys():
                                moved = {n: (b, (params[n].detach() - stored[n]).double().pow(2).mean().item())
                                         for n, b in blocks[name].items()}
                                shares = [share for n in blocks[name] if (share := _retraction_share(
                                    group[id(params[n])], params[n], stored[n])) is not None]
                                if shares:
                                    by_ratio = retraction.setdefault(name, {})
                                    by_ratio[ratio] = max(by_ratio.get(ratio, 0.0), *shares)
                                value, count = _copies_pooled(("update", name), moved, flags, {},
                                                              name in earliest)     # the gradient row's copy
                                acc.setdefault(("update", name), []).append(value)
                                pooled.setdefault(("update", name), set()).add((ratio, count))
                    sizes, roundoff = smallest_damped(damped, row_blocks)
                    for name, size in sizes.items():     # a user module has no float64 rebuild: at roundoff, unread
                        acc.setdefault(("damped", name), []).append(tuple(size))
                        units_unread.setdefault(name, set()).update(f"unit {unit} at roundoff at ratio {ratio:g}"
                                                                    for unit in roundoff[name])
                        dropped.setdefault(name, []).append((ratio, frozenset(roundoff[name])))
                    keyed |= row_keyed(damped)
                    changed = [name for name, p in model.named_parameters() if name in held_fixed
                               and not torch.equal(p, held_fixed[name])]
                    if changed:
                        raise ValueError(f"unstepped parameters {changed} moved: the optimizer groups must leave them "
                                         "out")
                    held.rewind()
                    traced.hold_modes(model.eval())
                    _set_rng_state(drawn)
                    with torch.no_grad():
                        after = _ModuleRecorder(graph, traced, reference_positions)
                        after.run(*inputs)
                    recorded = {name: _recorded_values(after, name, position, role)
                                for name, (position, role) in positions.items()}
                    evidence.gather(d.graph, recorded)       # the update's other end
                    for name, xs in recorded.items():
                        if len(xs) != len(before[name]):
                            raise ValueError(f"{name}: depth-stack recording changed across the optimizer step")
                        if ("delta", name) not in traced.unobservable:
                            changes = [_change(x, y) for x, y in zip(xs, before[name])]
                            pooled_change = _change_rms(("delta", name), changes, changed_null)
                            if pooled_change is None:
                                unchecked["delta", name] = ("every executed block's change is the propagated one alone "
                                                            "(`onset.null_changes`), not a typical layer's")
                                continue
                            change, count = pooled_change
                            # one block: the row is the literal start alone, unmoved for good or (onset) at step 1
                            still = ("no stepped parameter computes it" if name in fixed else
                                     "onset predicts it at the first step" if steps == 1 and zero("delta", name)
                                     else None)
                            if position[0] == "stream" and len(xs) == 1 and still is not None:
                                if change != 0:
                                    raise ValueError(f"delta {name}: its literal start moved ({change:.3g}) though "
                                                     f"{still}")
                                literal_zeros["delta", name] = still
                                continue
                            acc.setdefault(("delta", name), []).append(change)
                            pooled.setdefault(("delta", name), set()).add((ratio, count))
            out[ratio] = {key: tuple(v) for key, v in _limiting_units(acc, ratio, units_unread).items()}
    finally:
        _MULTIPLIERS.clear()
        _MULTIPLIERS.update(previous_multipliers)
    for key, still in literal_zeros.items():
        for by_key in out.values():
            by_key.pop(key, None)
        unchecked[key] = (f"at one block the stream row is its literal start alone, exactly zero ({still}), not a "
                          f"typical layer's change: the row has no slope along {axis}")
    probed_first = optimizer if len(rows) == 1 else None
    first = probed_first if steps == 1 else None
    # rows resting on an unverified count or an open coefficient are undetermined (`Executed.unread`, as `measure`'s)
    unverified = {**_opened_rows(d, opened), **unverified}
    unread = {key: why for key, why in unverified.items() if any(key in by_key for by_key in out.values())}
    mixed = _mixed_roundoff(dropped)
    unread.update(mixed)
    # lost (measured, unread to an open coefficient): no meeting a run past it could read
    reached = _opened_rows(d, opened)
    lost = {**{row: Unresolved.UNPLACED for row in unread if row in reached},
            **dict.fromkeys(mixed, Unresolved.MIXED_ROUNDOFF)}
    x = np.log(np.array(ratios, dtype=float))
    unchecked.update({key: why for key, why in unverified.items() if key not in unread})
    # a class probe unread at some seed is unread at all (`_class_changes`)
    out = {ratio: {key: v for key, v in by_key.items() if key not in unchecked and key not in unread}
           for ratio, by_key in out.items()}
    if first is None:       # no first-step displacement rows: a later step's, or builds of differing rows
        out = {ratio: {key: v for key, v in by_key.items() if key[0] != "update"} for ratio, by_key in out.items()}
        unchecked.update(dict.fromkeys((("update", name) for name in uses), (
            f"the measured step is step {steps}, not the first" if steps > 1 else
            f"the builds execute different rows per step {sorted(rows)}: no one first step at the derivation's counts")))
    # residue at some size: the smallest over the sizes (`module_conformance` measures at least three)
    signal = {name: tuple(map(min, *(by_name[name] for by_name in signal.values())))
              for name in set().union(*signal.values()) - unmatched}
    unchecked.update({("signal", name): "its eval-mode forward draws random numbers: its float32 and float64 passes "
                                        "cannot be matched draw for draw" for name in unmatched})
    return (out, Executed(tuple(x), first, True, NullCheck(), _varying(pooled),
                          _by_ratio(retraction, ratios), MappingProxyType(unread), _alignment_by_ratio(alignment, ratios),
                          row_keyed=frozenset(keyed), optimizer=optimizer, steps=steps,
                          unmeasured=_unmeasured(units_unread), stepped=optimizer if steps == 1 else None,
                          probed=optimizer, probed_first=probed_first, earliest=earliest,
                          on_branch=evidence.on_branch(d.graph), above_eps=evidence.above_eps(d.graph),
                          off_branch=frozenset(evidence.off),
                          class_off=MappingProxyType({k: frozenset(v) for k, v in class_off.items()}),
                          built_eps=MappingProxyType({r: tuple(b) for r, b in built_eps.items()}),
                          transfers=_transfer_notes(transfers),
                          spread=MappingProxyType(_transfer_spread(d, rules, axis, transfers, ratios, x,
                                                                   steps)),
                          lost=MappingProxyType(lost),
                          held=MappingProxyType({name: size / traced.bases[name] for name, size in stack_sizes.items()
                                                 if name != axis})),
            unchecked, signal, unverified), residues


def _copies_pooled(key, copies: Mapping[str, tuple[int | None, float]], flags, residues: dict,
                   earliest: bool) -> tuple[float, int]:
    """A traced parameter's row's (``key``) seed value and pooled count from its torch copies' (stack block or None,
    mean square): their mean, over its live blocks only where its gradient row has null ones, or its earliest live
    block's where the compared reading selects it (``earliest``, `_pooled`, one copy per block)."""
    if ("param", key[1]) not in flags and not earliest:
        return float(np.mean([v for _, v in copies.values()])), len(copies)
    by_block = dict(copies.values())
    if None in by_block or len(by_block) != len(copies):
        raise UnsupportedMeasurementError(f"{key[1]}: copies {sorted(copies)} are not one per block of a stack, so its "
                                          "null blocks (`onset.null_blocks`) and earliest live block cannot be read")
    return _pooled(key, by_block, flags, residues, earliest)


@contextmanager
def _rng_kept() -> Iterator[None]:
    """Within it the global torch generators draw freely; their states are restored on leaving."""
    state = _rng_state()
    try:
        yield
    finally:
        _set_rng_state(state)


class _Entries:
    """A copy of a tensor (dtype, shape and bits), equal only to one with the same."""

    def __init__(self, t: torch.Tensor):
        self.dtype, self.shape = t.dtype, tuple(t.shape)
        self.bits = t.detach().cpu().clone().contiguous().reshape(-1).view(torch.uint8)

    def __eq__(self, other) -> Passed:
        return (isinstance(other, _Entries) and (self.dtype, self.shape) == (other.dtype, other.shape)
                and torch.equal(self.bits, other.bits))

    def __repr__(self) -> str:
        return f"a {self.dtype} tensor of shape {self.shape}"


class _Same:
    """A parameter or buffer held as itself, equal only to the same object."""

    def __init__(self, t: torch.Tensor):
        self.t = t

    def __eq__(self, other) -> Passed:
        return isinstance(other, _Same) and self.t is other.t

    def __repr__(self) -> str:
        return f"tensor object {id(self.t):#x}"


TRAINING = "training"   # a training flag's first key in `_configuration`: it may only switch off


def _configuration(gm) -> list[dict[tuple[str, ...], object]]:
    """Per FX node of ``gm``, copied when read: its op, target, bound arguments, a get_attr node's value, and for a
    called module and each of its submodules (an opaque leaf runs them inside its call) its class (before
    parametrizations), public attributes, parameters and buffers by value (`_Entries` for tensors; any other object
    raises) and identity (`_Same`). A dropout's ``training`` argument (default applied) and a module's flag are keyed
    under `TRAINING`, which `_checked_mode` lets switch off only."""
    index = {node: k for k, node in enumerate(gm.graph.nodes)}
    dropout = PRIMITIVES["dropout"].traced()

    def plain(value, where: str) -> object:
        if isinstance(value, torch.fx.Node):
            return "node", index[value]
        if isinstance(value, torch.Tensor):
            return _Entries(value)
        if isinstance(value, (tuple, list)):
            return type(value).__name__, tuple(plain(item, where) for item in value)
        if isinstance(value, dict):
            return "dict", tuple((key, plain(item, where)) for key, item in value.items())
        if isinstance(value, slice):
            return "slice", plain(value.start, where), plain(value.stop, where), plain(value.step, where)
        if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
            return repr(value)
        if value is None or value is Ellipsis or isinstance(value, (bool, numbers.Number, str)):
            return value
        raise UnsupportedMeasurementError(f"{where}: a {type(value).__qualname__} is not compared between modes")

    found = []
    for node in gm.graph.nodes:
        entry = {("op",): node.op, ("target",): node.target if isinstance(node.target, str) else qualified(node.target)}
        try:
            bound = inspect.signature(node.target).bind(*node.args, **node.kwargs)
        except (TypeError, ValueError):     # a string target (module, method, attribute) or no Python signature
            arguments = {"*args": node.args, **node.kwargs}
        else:
            arguments = dict(bound.arguments)
            if node.op == "call_function" and node.target in dropout:
                bound.apply_defaults()
                arguments.pop("training", None)
                entry[(TRAINING,)] = plain(bound.arguments["training"], f"{node.name} argument training")
        entry |= {("argument", key): plain(v, f"{node.name} argument {key}") for key, v in arguments.items()}
        if node.op == "get_attr":
            entry[("value",)] = plain(reduce(getattr, node.target.split("."), gm), f"{node.name} value")
        for path, module in gm.get_submodule(node.target).named_modules() if node.op == "call_module" else ():
            at, tensors = (path,) if path else (), {**module._parameters, **module._buffers}
            # a supported leaf reading its flag only masks (dropout, attention's dropout) or is held (`hold_modes`)
            entry |= {("class", *at): qualified(parametrize.type_before_parametrizations(module)),
                      (TRAINING, *at): module.training}
            entry |= {("attribute", *at, key): plain(v, f"{node.target}.{key}")
                      for key, v in {**vars(module), **tensors}.items() if not key.startswith("_") and key != "training"}
            entry |= {("identity", *at, key): _Same(v) for key, v in tensors.items() if v is not None}
        found.append(entry)
    return found


def _checked_mode(executed: list[dict], checked: list[dict]) -> None:
    """Raise unless ``executed`` (the `_configuration` of the forward in eval mode, where rows run) is ``checked``'s
    (read in the mode `Traced.init_` compared with the trace), but for a ``training`` flag switched off (a dropout
    mask dropped): a forward reading ``self.training`` may change it."""
    if len(executed) != len(checked):
        raise UnsupportedMeasurementError(f"in eval mode the forward runs {len(executed)} operations, not the "
                                          f"{len(checked)} the frontend checked (`Traced.init_`)")
    def shown(entry: dict, key: tuple) -> str:
        return repr(entry[key]) if key in entry else "absent"

    for k, (ran, held) in enumerate(zip(executed, checked)):
        if differ := [f"{' '.join(key)} {shown(ran, key)}, checked {shown(held, key)}" for key in {**ran, **held}
                      if key not in ran or key not in held or (ran[key] != held[key] and not (
                          key[0] == TRAINING and held[key] is True and ran[key] is False))]:
            raise UnsupportedMeasurementError(f"in eval mode operation {k} ({held[('target',)]}) runs "
                                              f"{'; '.join(differ)} (`Traced.init_`)")


def _rng_state() -> tuple:
    """The global torch generators' states (CPU, CUDA): what a replay restores (not Python's, numpy's or a module's
    own generator)."""
    return torch.get_rng_state(), tuple(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else ()


def _set_rng_state(state: tuple) -> None:
    torch.set_rng_state(state[0])
    if state[1]:
        torch.cuda.set_rng_state_all(list(state[1]))


def _same_rng_state(a: tuple, b: tuple) -> Passed:
    return len(a[1]) == len(b[1]) and all(map(torch.equal, (a[0], *a[1]), (b[0], *b[1])))


def _gradient_signal(graph, inputs, traced, roles_at, held, classes, objective: _HeldObjective,
                     auxiliary: Mapping) -> dict[str, tuple[float, float]] | None:
    """Per stepped parameter class (engine name), its float64 gradient's RMS over its float32 one's (same parameters,
    inputs, eval mode and held selections), under a random cotangent on the module's outputs and under the measured
    loss (`_ModuleRecorder.loss` under ``objective`` and ``auxiliary``). A real gradient does not depend on the
    precision (about 1), rounding residue scales with it (about eps64 / eps32): below `SIGNAL_FLOOR` the outputs, or
    that loss, do not depend on the class; zero over zero is residue. None where a pass draws random numbers: the two
    precisions' draws need not agree."""
    grads, cotangents, state = {}, None, _rng_state()
    previous = torch.get_default_dtype()     # tensors the module creates itself take each pass's precision
    try:
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)
            _set_rng_state(state)
            memo = {}
            copy = deepcopy(graph, memo).to(dtype)
            traced.hold_modes(copy.eval())
            held.rewind()
            recorder = _ModuleRecorder(copy, traced)
            recorder.run(*(x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x for x in inputs))
            values = [recorder.values[node] for node in recorder.returned + recorder.objectives]
            if not _same_rng_state(_rng_state(), state):
                _set_rng_state(state)
                return None
            if cotangents is None:
                generator = torch.Generator().manual_seed(0)
                cotangents = [torch.randn(x.shape, generator=generator, dtype=torch.float64) for x in values]
            params = {name: memo[id(p)] for name, p in graph.named_parameters() if p.requires_grad}
            outputs = sum(torch.where(torch.isfinite(x), x * c.to(x), 0).sum() for x, c in zip(values, cotangents))
            grads[dtype] = [dict(zip(params, torch.autograd.grad(loss, list(params.values()), retain_graph=True,
                                                                 allow_unused=True)))
                            for loss in (outputs, recorder.loss(roles_at, objective, auxiliary))]
    finally:
        torch.set_default_dtype(previous)
    out = {}
    for name in grads[torch.float32][0]:
        cls = traced.engine_name(name)
        if cls not in classes:
            continue
        sums = out.setdefault(cls, [[0.0, 0.0], [0.0, 0.0]])
        for k, (low, high) in enumerate(zip(grads[torch.float32], grads[torch.float64])):
            if low[name] is not None:
                sums[k][0] += high[name].pow(2).sum().item()
                sums[k][1] += low[name].double().pow(2).sum().item()
    return {cls: tuple(math.sqrt(high / low) if low else math.inf if high else 0.0 for high, low in sums)
            for cls, sums in out.items()}


# read off a parameter's gradient or step
STEP_QUANTITIES = ("param", "own", "update", "signal", *CLASS_QUANTITIES, "eps")


def _unstepped_reasons(d: Derivation, rules) -> dict:
    """Why a parameter's gradient and step quantities (`STEP_QUANTITIES`) are not measured, where it takes no step or
    its first update is structurally zero."""
    zero = _structural_zeros(d.graph)
    reasons = {}
    for name, rule in rules.items():
        why = ("it takes no step (no lr)" if rule.lr is None else
               "the derivation leaves it unstepped (`Derivation.unstepped`)" if name in d.unstepped else
               "its first update is structurally zero (`onset`)" if zero("param", name) else None)
        if why is not None:
            reasons.update(dict.fromkeys(((q, name) for q in STEP_QUANTITIES), why))
    return reasons


def _class_uses(d: Derivation, rules) -> dict[str, list[str]]:
    """Each stepped parameter class's use outputs (its "own" change is read on them)."""
    return {name: [op.output.name for op in param_uses(d.graph, name)] for name, rule in rules.items()
            if rule.lr is not None and name not in d.unstepped}


def _class_changes(model, engine: Mapping[int, str], rules, groups, decayed, probe: Callable,
                   uses, graph) -> tuple[dict, dict, dict]:
    """Per stepped parameter class (``engine``: its name by torch parameter id), from its first step alone, the
    gradients held: the RMS change of its use outputs ("own", ``uses``: by class) and of the loss inputs ("step"), and
    the loss inputs' part its weight decay makes ("decay": the step with ``decayed``'s decay less the one without; None:
    not read); then the quantities left unmeasured, with why; then per (quantity, class) the floored divisors of
    ``graph`` read off their branch at its probe's endpoints (`_evidence`: the step alone, and for "decay" also the
    decayed step). ``probe``: (loss values, None where the step is not read, {use output: values}, its recorded
    tensors) of one pass; every reading takes the same path, from the same buffers and random state. ``groups``: one
    per torch parameter."""
    params = [(p, p.detach().clone()) for p in model.parameters()]
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    state = _rng_state()

    def restore(tensors) -> None:
        with torch.no_grad():
            for p, value in tensors:
                p.copy_(value)

    def read() -> tuple:     # the parameters as stepped, the buffers and random state as before; then all restored
        _set_rng_state(state)
        restore(buffers)
        found = probe()
        restore(params + buffers)
        return found

    def change(chosen, cls) -> tuple:
        EngineOptimizer([g for g in chosen if engine[id(g["params"][0])] == cls]).step()
        return read()

    before, before_uses, _ = read()
    changes, skipped, probed = {}, {}, {}
    for cls in dict.fromkeys(engine[id(g["params"][0])] for g in groups if g["lr"]):
        stepped, stepped_uses, recorded = change(groups, cls)
        off = _evidence(graph, recorded)[0]     # unread rows give no evidence, as in the measured passes
        probed["step", cls] = off
        if cls in uses:
            probed["own", cls] = off
        if before is not None:
            changes["step", cls] = _rms([_change(x, y) for x, y in zip(stepped, before)])
        if cls in uses:     # (an unstepped class's reason: `_unstepped_reasons`)
            if unread := [t for t in uses[cls] if t not in stepped_uses]:
                skipped["own", cls] = f"no node records its uses {unread}, so its own change is not measured"
            else:
                changes["own", cls] = _rms([_change(x, y) for t in uses[cls]
                                            for x, y in zip(stepped_uses[t], before_uses[t])])
        rule = rules[cls]
        if decayed is None or rule.weight_decay is None or isinstance(rule.weight_decay, Undetermined):
            continue
        if not any(p.any() for p in model.parameters() if engine[id(p)] == cls):
            skipped["decay", cls] = "zero at init: the first step has no weight to decay"
            continue
        decayed_values, _, recorded = change(decayed, cls)
        probed["decay", cls] = off | _evidence(graph, recorded)[0]
        changes["decay", cls] = _rms([_change(x, y) for x, y in zip(decayed_values, stepped)])
    return changes, skipped, probed


def _init_unread(d: Derivation, traced, name: str) -> str | None:
    """Why parameter ``name``'s executed init scale is not compared with its derived one (None: it is)."""
    if name not in d.scales:
        return "the derivation gives it no scale (`Derivation.scales`)"
    if d.scales[name].sigma is None:
        return "zero init: no init scale to execute"
    if traced.base_init.get(name, ("normal",))[0] == "const":
        return "a constant init (`Traced.base_init`): the derived scale is its use's, no drawn scale is executed"
    return None


def _effective_parameters(model, traced) -> dict[str, list]:
    """Each engine parameter's tensors as the forward reads them: a parametrized one with its multiplier applied."""
    out = {}
    for name, _ in model.named_parameters():
        original = original_parameter_name(name)
        path, attribute = original.rsplit(".", 1) if "." in original else ("", original)
        module = model.get_submodule(path) if path else model
        out.setdefault(traced.engine_name(name), []).append(getattr(module, attribute).detach())
    return out


def upper_only_eps(r, scales: Collection[GradientScale], steps: int) -> str | None:
    """Why ``r``'s eps may sit above a gradient a run reads: a state it reads with no attained or lower reading
    (`ParamResult.eps_short`) at one of the run's gradient ``scales`` (`run_scales`), or an onset step among its
    ``steps``; None where none."""
    short = [str(s) for s in r.eps_short if (s.scale is not None and GradientScale(s.scale) in scales)
             or (s.step is not None and s.step <= steps)]
    return f"{EPS_UPPER_READING.name} at {', '.join(short)}" if short else None


def run_scales(gradient_scale, first_pass: bool) -> frozenset[GradientScale]:
    """The gradient scales a run reads: the one compared, and init where it measures before any step."""
    return frozenset({GradientScale(gradient_scale)} | ({GradientScale.INIT} if first_pass else set()))


def _eps_checks(d: Derivation, rules, optimizer, axis: str, ratios, checks, compared: Mapping,
                scales: Collection[GradientScale], steps: int) -> tuple[list, dict]:
    """Each stepped parameter's emitted eps against ``optimizer``'s eps law (`calculus.Optimizer.eps`) read at the
    gradient this pass measured (its "param" check, compared with ``compared``'s reading: `gradient_reading`): a wrong
    emitted eps or gradient fires it, the law itself is not executed. An eps sized at a gradient scaling otherwise
    along the axis (`ParamResult.eps_gradient`) is only bounded by it. Then the eps left unchecked, with why."""
    out, skipped = [], {}
    for c in checks:
        rule = rules.get(c.name)
        if c.quantity != "param" or rule.eps is None or isinstance(rule.eps, Undetermined):
            continue
        if isinstance(c, Finding):      # the gradient row stays a finding; its eps has no slope to be read at
            skipped["eps", c.name] = f"its gradient row is a deterministic finding: {c}"
            continue
        if c.undetermined is not None:
            skipped["eps", c.name] = f"its gradient has no exponent over the range: {c.undetermined}"
            continue
        r, first = d.params[c.name], compared[c.name].reading.gradient

        def law(gradient) -> float:      # the eps law's slope along the axis at a gradient
            return engine_slope(optimizer.eps(replace(r, eps_gradient=gradient), rule.multiplier), axis, ratios)
        tracking = law(first)
        rate = law(first + Mono.from_dict({axis: 1})) - tracking
        if abs(rate) < SLOPE_ROUNDING:
            skipped["eps", c.name] = "its eps does not track the gradient"
            continue
        # the side comes from the law at the gradient the derivation sizes eps at, not from the emitted eps: where
        # that gradient scales as the compared one along this axis, the emitted eps is tested two-sided
        sized = law(r.eps_gradient or r.reading.gradient)
        bound = None if abs(sized - tracking) < SLOPE_ROUNDING else Bound(
            LOWER if sized < tracking else UPPER,
            f"eps sized at {r.eps_gradient or r.reading.gradient}, not the compared gradient {first}")
        if c.side is not None:      # a one-sided gradient leaves its eps open on the side ``rate`` maps it to
            side = c.side if rate > 0 else {LOWER: UPPER, UPPER: LOWER}[c.side]
            if bound is not None and bound.side != side:
                skipped["eps", c.name] = f"open on both sides: {bound.why}; its gradient's check is {c.side}-sided"
                continue
            bound = bound or Bound(side, f"its gradient's check is one-sided ({c.side})")
        if why := upper_only_eps(r, scales, steps):     # may be sized above a gradient this run meets: emitted above
            if bound is not None and bound.side != UPPER:
                skipped["eps", c.name] = f"open on both sides: {bound.why}; {why}"
                continue
            bound = bound or Bound(UPPER, why)
        out.append(Check("eps", c.name, engine_slope(rule.eps, axis, ratios), tracking + rate * c.error,
                         abs(rate) * c.se, c.seeds, bound, stated=c.stated, share=c.share, pooled=c.pooled))
    return out, skipped


def damped_crossings(d: Derivation, name: str, optimizer: Optimizer, axis: str, ratios, step: int = 1,
                     held: Mapping[str, float] = MappingProxyType({})) -> list:
    """The crossovers ``name``'s damped row crosses along ``axis`` over ``ratios`` at ``step``, the other axes at
    ``held`` (`Executed.held`; a count moving along one unlocates its crossover, `_held_located`): it is its step's
    denominator, crossed where its eps reading or its uses' step is (a routed member's selection, a rank floor:
    `solve.step_crossovers`), and the selection tails its eps operand leaves (`route.eps_selections`)."""
    r, geometry = d.params[name], param_geometry(d.graph)
    found = optimizer.eps_crossovers(r.param, r.geometry) + tuple(
        c for op in param_uses(d.graph, name) for c in step_crossovers(d, optimizer, geometry, op))
    return ([c for c in map(partial(_held_located, held=held), found) if c.axis == axis and c.applies(step)
             and c.crossed_by(min(ratios), max(ratios), SMALL_SIZES)]
            + [tail for tail in eps_selections(d, optimizer).get(name, ())
               if tail.crossed_by(axis, ratios, step, held)])


def first_step_crossings(d: Derivation, name: str, optimizer: Optimizer, axis: str, ratios,
                         held: Mapping[str, float] = MappingProxyType({})) -> list:
    """The crossovers ``name``'s first step crosses along ``axis`` over ``ratios``, the other axes at ``held``
    (`_held_located`): its first step's rank (`step_one_rank`) and its uses' step crossovers
    (`solve.step_crossovers`)."""
    r, geometry = d.params[name], param_geometry(d.graph)
    one = step_one_rank(r.geometry) if first_step_reads_counts(optimizer, r) else None
    found = (() if one is None else one.crossovers_at(name)) + tuple(
        c for op in param_uses(d.graph, name) for c in step_crossovers(d, optimizer, geometry, op))
    return [c for c in map(partial(_held_located, held=held), found)
            if c.axis == axis and c.applies(1) and c.crossed_by(min(ratios), max(ratios), SMALL_SIZES)]


def _update_checks(d: Derivation, rules, axis: str, ratios, data, checks, grads: Derivation,
                   executed: Executed, remainders: frozenset[str]) -> list:
    """Each stepped class's first stored displacement, made effective by its multiplier (shared by the lr and multiplier
    cells, `coverage.READS`), against `first_update` at ``grads``' first gradient. Premises: a step of gradient degree e
    (`calculus.step_degree`) is read net of e times its "param" check's measured error, seed by seed, exact for an
    entry homogeneous in the gradient (so that check's bound, a reading of the gradient, does not carry over); an eps
    outgrowing what it damps at the first gradient (under `UNCROSSED_DAMPING`), an eps sized on a possible
    cancellation remainder (``remainders``, `UPPER_ONLY_EPS`), or a retraction, only lowers the step (upper bounds; a
    Stiefel one's excess stated, `SMALL_POLAR_RETRACTION`). A remainder's gradient against its eps is not derived, so
    whether its damping crosses over ``ratios`` is unresolved: its row is undetermined where a crossover is located or
    its slope exceeds the bound beyond its finite-size band at `SMALL_SIZES` plus its margin at `ERROR_RATE`, so that no
    gate resolves the excess as a failure. Undetermined where the first step's law is not derived."""
    optimizer, x = executed.first_step, np.array(executed.x)
    rows = sorted({n for q, n in data[ratios[0]] if q == "update"})
    if rows and optimizer is None:
        raise ValueError(f"update rows {rows}: measured at no first step (`Executed.first_step`)")
    by_key = {(c.quantity, c.name): c for c in checks}
    zero = _structural_zeros(d.graph)
    weights = (x - x.mean()) / ((x - x.mean()) ** 2).sum()      # a least-squares slope's weight on each ratio
    out = []
    for name in rows:
        key, r, rule = ("update", name), d.params[name], rules[name]
        seeds = [data[ratio][key] for ratio in ratios]
        if not any(y > 0 for v in seeds for y in v):
            if not zero(*key):
                out.append(Finding(*key, f"zero displacement {seeds} along {axis}", "onset predicts a first step"))
            continue
        varying = key in executed.varying
        if not varying and any(y == 0 for v in seeds for y in v):
            raise UnsupportedMeasurementError(f"update {name}: a seed's displacement is zero, so it has no log-slope: "
                                              f"{seeds} along {axis}")
        alpha, g1 = rule.multiplier, grads.params[name].reading.gradient
        if isinstance(g1, Undetermined):        # a refused init reading (`init_or_refused`)
            f = fit(x, seeds, _POWER["update"], varying=varying, offset=-engine_slope(alpha, axis, ratios))
            out.append(Check(*key, math.nan, f.slope, f.se, len(seeds[0]), share=f.share,
                             undetermined=f"its first gradient is {g1}"))
            continue
        u = first_update(d, name, optimizer, alpha, g1)
        transform = optimizer.transform_for(r.param, r.geometry)
        offset, why, bound, stated = -engine_slope(alpha, axis, ratios), [], None, d.stated
        unresolved = set()      # its coverage lost (`Check.unresolved`): kept whatever other reasons stand beside it
        crossings = []          # the crossovers it was measured across (`Check.crossings`)
        if isinstance(u, Undetermined):
            why.append(f"its first step is {u}")
        if r.geometry.lookup_only and abs(engine_slope(r.geometry.read_fan_in, axis, ratios)
                                          - engine_slope(r.geometry.fan_in, axis, ratios)) > SLOPE_ROUNDING:
            why.append("a lookup whose read columns and stored columns scale apart along the axis: whether its update "
                       "is the entry on the read columns (a sign step's reading) or the RMS over every column (a "
                       "gradient-linear step's, its gradient's) is not derived")
        if (rule.one_minus_beta1 is not None and engine_slope(rule.one_minus_beta1, axis, ratios) != 0
                and transform.zero_state_term(DEFAULT_BETAS) is not None):
            why.append("its 1 - beta1 scales along the axis and its filter starts from a zero state: the first tap's "
                       "share of the stationary gain is not derived")
        manifold = optimizer.manifold_for(r.param, r.geometry)
        if manifold is not None and manifold.step == "tangent":
            why.append(f"its tangent step's entry is the stated `{TANGENT_STEP.name}` (the LMO's, the normal space "
                       "removing a bounded share of it), not derived at a first step's gradient")
        if not isinstance(u, Undetermined):
            rate = float(step_degree(transform, manifold))
            if rate:
                c = by_key.get(("param", name))
                if c is None or c.undetermined is not None:
                    why.append("its step reads its gradient, which has no exponent here: "
                               + ("unmeasured" if c is None else c.undetermined))
                    unresolved |= set() if c is None else c.unresolved
                else:
                    gradient = [data[ratio][("param", name)] for ratio in ratios]
                    offset = offset + rate * (seed_slopes(x, gradient, _POWER["param"],
                                                          varying=("param", name) in executed.varying) - c.engine)
                    stated = c.stated
        if crossed := first_step_crossings(d, name, optimizer, axis, ratios, executed.held):
            why.append(f"{Unresolved.FIRST_STEP_CROSSOVER.value}: {'; '.join(map(str, crossed))}")
            unresolved.add(Unresolved.FIRST_STEP_CROSSOVER)
            crossings += crossed
        eps = optimizer.eps(r, alpha)
        remainder = eps is not None and name in remainders     # its gradient against its eps is not derived
        if remainder and (damping := damped_crossings(d, name, optimizer, axis, ratios)):
            why.append(f"{Unresolved.CROSSOVER.value}: its damping (`{UPPER_ONLY_EPS.name}`) crosses over ratios "
                       f"{tuple(ratios)}: {'; '.join(map(str, damping))}")
            unresolved.add(Unresolved.CROSSOVER)
        elif remainder:
            bound = Bound(UPPER, f"`{UPPER_ONLY_EPS.name}`: it may damp the step below its undamped size",
                          UPPER_ONLY_EPS)
            stated = (*stated, UPPER_ONLY_EPS)
        elif is_mono(eps) and (engine_slope(eps, axis, ratios) - SLOPE_ROUNDING
                               > engine_slope(optimizer.eps(replace(r, eps_gradient=g1), alpha), axis, ratios)):
            bound = Bound(UPPER, f"its eps {eps} outgrows the quantity it damps at the first gradient {g1}: the step "
                                 "falls below its undamped size")
            stated = (*stated, UNCROSSED_DAMPING)
        # each retraction bounds the displacement pointwise, at every ratio; its slope bound, like the convex one's, rests
        # on the deficit below the step keeping its asymptotic order along the axis (no lower bound where w_i < 0)
        if manifold is not None and manifold.step != "tangent":
            if manifold.nonexpansive_retraction:
                retracted = Bound(UPPER, "its retraction projects onto a convex set holding the weight: no farther "
                                         "than the step")
            elif isinstance(manifold, Stiefel):
                retracted = Bound(UPPER, "its polar retraction drops the step's normal part", SMALL_POLAR_RETRACTION)
            elif isinstance(manifold, Manifold):
                # |P(W + D) - W| <= |D| / sqrt(1 - rho) for the radial projection P, rho = |D| / r: an excess in log-RMS
                # in [0, -log(1 - rho) / 2] at each ratio, which moves the slope up by at most its positive-weight part
                shares = np.array(executed.retraction.get(name, [math.inf]))     # inf: not measured (`compare`)
                if (shares < 1).all():
                    slack = float(weights.clip(min=0) @ (-np.log1p(-shares) / 2))
                    retracted = Bound(UPPER, f"its radial retraction drops the step's radial part (its excess over the "
                                             f"step, at pre-retraction shares {shares.max():.2g} of the radius, at "
                                             f"most {slack:.2g} in slope)", slack=slack)
                else:
                    why.append(f"its pre-retraction step reaches {shares.max():.2g} of its radius: the radial "
                               "projection's excess over the step is not bounded")
                    retracted = None
            else:
                raise ValueError(f"{name}: no first-step reading of a {type(manifold).__name__} retraction")
            if retracted is not None:
                bound = retracted if bound is None else _merged(key, bound, retracted)
        f = fit(x, seeds, _POWER["update"], varying=varying, offset=offset)
        if not why:
            check = Check(*key, engine_slope(u, axis, ratios), f.slope, f.se, len(seeds[0]), bound,
                          stated=tuple(dict.fromkeys(stated)), share=f.share, pooled=varying)
            # an excess a gate would fail (beyond the finite-size band plus the margin at `ERROR_RATE`) is no resolved
            # failure
            if not (remainder and bound is not None
                    and check.error > check.band(SMALL_SIZES)[1] + check.margin(ERROR_RATE)):
                out.append(check)
                continue
            why.append(f"its slope {f.slope:+.2f} exceeds its undamped {check.engine:+.2f}, which a weakening damping "
                       f"explains (`{UPPER_ONLY_EPS.name}`: its gradient against its eps is not derived, so whether its "
                       "damping crosses is unresolved)")
        out.append(Check(*key, math.nan, f.slope, f.se, len(seeds[0]), share=f.share, undetermined="; ".join(why),
                         unresolved=frozenset(unresolved), crossings=tuple(crossings)))
    return out


@dataclass(frozen=True)
class PastSweep:
    """An axis's second sweep (`module_conformance` ``past``): the meetings its first sweep's rows were measured across
    (`Check.crossings`), each (op, claim, the ratio from which it is no longer crossed: `Crossover.past_ratio`; None or
    inf: not placeable); its ``ratios``, carried past every placeable one (None: refused, saying why); and the
    crossings its own rows still carry (`_unplaced`, set once it has run)."""
    meetings: tuple[tuple[str, str, float | None], ...]
    ratios: tuple[float, ...] | None
    refused: str | None = None
    unplaced: str | None = None

    def __str__(self) -> str:
        if self.ratios is None:
            return f"refused: {self.refused}"
        unplaced = f"; its rows still cross {self.unplaced}" if self.unplaced else ""
        return f"ratios {self.ratios} past {len(self.meetings)} meetings{unplaced}"


def _crossing(c, axis: str | None = None) -> tuple[str, str, str, float | None]:
    """A row's crossing (`Check.crossings`) as (op, what, its axes, where it ends along ``axis``, its own by default;
    None: unknown, as a selection tail's, `route.SelectionTail`, which has no single meeting)."""
    if isinstance(c, SelectionTail):
        return c.tensor, "selection tail", "+".join(c.axes), None
    end = c.past_ratio(SMALL_SIZES) if c.holds == "above" and c.axis == (axis or c.axis) else None
    return c.tensor, c.claim, c.axis, end if end is not None and math.isfinite(end) else None


def _unplaced(checks) -> str | None:
    """The crossings a sweep's rows were still measured across (`Check.crossings`), each with where it ends; None:
    none."""
    found = {_crossing(c) for check in checks if isinstance(check, Check) for c in check.crossings}
    return None if not found else "; ".join(
        f"{claim} of {op} along {axes} {'at an unknown ratio' if end is None else f'past {end:.4g}x'}"
        for op, claim, axes, end in sorted(found, key=str))


def _past_sweep(checks, axis: str, ratios: Sequence[float], base: float, widest: float | None) -> PastSweep | None:
    """The second sweep past every placeable meeting the first sweep's rows (``checks``) were measured across along
    ``axis`` (`Check.crossings`; each crossover's end its own). Refused where its ratios are no integral builds
    (`_past_ratios`) or its widest exceeds ``widest`` (the caller's largest buildable ratio). A crossing holding below,
    along another axis or with no finite end is not placeable: its rows stay unread. None: no placeable meeting, no
    second sweep."""
    found = {(op, claim, end) for check in checks if isinstance(check, Check) for c in check.crossings
             for op, claim, _, end in (_crossing(c, axis),)}
    meetings = tuple(sorted(found, key=str))
    ends = [end for *_, end in meetings if end is not None]
    if not ends:
        return None
    beyond = _past_ratios(ratios, base, max(ends))
    if beyond is None:
        return PastSweep(meetings, None, f"{tuple(ratios)} carried past {max(ends):.4g}x is no geometric sweep of "
                                         "integral builds")
    if widest is not None and beyond[-1] > widest:
        return PastSweep(meetings, None, f"its widest build, {beyond[-1]:g}x, exceeds the {widest:g}x allowed")
    return PastSweep(meetings, beyond)


def _past_ratios(ratios: Sequence[float], base: float, at: float) -> tuple[float, ...] | None:
    """Geometric increasing ``ratios`` scaled by the least power of their step that brings the first to ``at`` or past
    it; None where they are not geometric and increasing or a scaled build's size (``base`` times it) is fractional."""
    step = ratios[1] / ratios[0]
    if step <= 1 or any(not math.isclose(b / a, step, rel_tol=1e-12) for a, b in zip(ratios, ratios[1:])):
        return None
    scale = 1.0
    while ratios[0] * scale < at:
        scale *= step
    past = tuple(r * scale for r in ratios)
    return past if all(math.isclose(base * r, round(base * r), rel_tol=1e-12) for r in past) else None


def module_conformance(build: Callable, example: Callable, traced, derivation: Derivation, rules: Mapping,
                       optimizer, ratios: Sequence[float] | Mapping[str, Sequence[float]] = DEFAULT_RATIOS, *,
                       base_lr: float = 1e-3, base_eps: float = BASE_EPS, base_betas: tuple[float, float] = DEFAULT_BETAS,
                       seeds: int = 3, first_seed: int = 0, steps: int = 1, device="cpu",
                       gradient_scale: GradientScale | str = GradientScale.INIT,
                       allow_unobservable: bool = False,
                       init_law: InitLaw | str = InitLaw.GAUSSIAN, seq_len: int | None = None,
                       axes: Sequence[str] | None = None, data_law: DataLaw | None = None,
                       level: float | None = None, past: bool = False,
                       past_widest: float | None = None, own_row_budget: float | None = None) -> ModuleConformance:
    """Measure forward, gradient, and update slopes across traced axes.

    ``ratios``: ratios of the trace's base size for every axis, or a mapping of the axes that differ (the rest use
    ``DEFAULT_RATIOS``); a stack needs at least 2 blocks (from a base depth of 1, e.g. ``STACK_RATIOS``), and sits
    at its smallest size while another axis is measured. The first block of any stack has no in-stack update upstream:
    an O(1/L) share of the block average.
    Probes run in eval mode; steps run in training mode; a module whose mode selects its traced function (BatchNorm's
    statistics) runs in its traced mode throughout (`Traced.hold_modes`). With multiple steps, delta is cumulative and
    comparison uses a one-step prediction. Top-k selections (keys, routes) are held fixed through the measured passes
    (`HeldSelection`). A fused op's internals (SDPA scores, a broadcast matmul operand, the output before a fused
    bias) are measured on its reference path (`fused_reference`): the measured passes execute it, forward and backward,
    checked equal to the fused op in float64 at each pass (value and one random-cotangent vector-Jacobian product).
    Quantities neither an FX node nor a reference observes (``Traced.unobservable``: SDPA with dropout,
    nn.MultiheadAttention's scores) fail explicitly, or with ``allow_unobservable`` are listed in the result's
    ``unobservable``; any other missing quantity always fails. ``init_law``: how `Traced.init_` draws the random
    parameters. ``base_betas``: the executed steps' (`Traced.param_groups`). Seeds run from ``first_seed``. ``seq_len``:
    a unit gauge's (`Traced.apply_multipliers`). ``gradient_scale``: the derivation's reading the gradients are
    compared with. They are measured at the first step, so the default is its init reading (CLT sums, activations at
    their init sizes), which `ParamResult.eps_gradient` sizes an onset eps at; the training reading (grown
    activations, sums training correlates) is one a first step cannot confirm. ``axes``: the traced axes measured
    (default: all). The gradients and updates read the declared objective (`_HeldObjective`; ``data_law``: a squared
    error's targets). ``level``: the gate's, which the own rows' `FIRST_STEP_ALIGNMENT` verdicts read (`aligned_rows`;
    default: this call's tests' share, `ModuleConformance.level`). The rows an lr executed off its rule reaches read
    shifted by it (`Check.spread`). ``past``: where the axis's sweep crosses a located meeting its rows read
    (`_past_sweep`), also measure it at ``ratios`` carried past every one (not a stack's; ``past_widest``: the largest
    ratio the caller can build, None: any), at this run's level (the rows read from it add tests outside that share):
    `ModuleConformance.past`, its choice in `ModuleConformance.sweeps`, read by `coverage` row by row
    (`_merged_rows`). ``own_row_budget``: the seconds a forked worker may take over one own row (`_own_rows`; default
    `OWN_ROW_BUDGET`).
    """
    if steps < 1:
        raise ValueError("module conformance requires at least one optimizer step")
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError("module conformance requires a positive integer seed count")
    measured_axes, axes = axes, list(traced.build_axes)
    if not axes:
        raise ValueError("the trace has no scaling axes")
    if not expected_quantities(derivation.graph):
        raise ValueError("module conformance: the derivation has no quantity to measure")
    if measured_axes is not None and (not measured_axes or set(measured_axes) - set(axes)):
        raise ValueError(f"axes {list(measured_axes)}: not a non-empty selection of the trace's axes {axes}")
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
    derivation = eps_sized_for(derivation, optimizer)       # as ``rules`` render it (`parameterize`)
    result, executions, beyond = ModuleConformance(), {}, {}
    result.unstepped = dict(derivation.unstepped)
    result.gradient_scale = GradientScale(gradient_scale)
    result.loss = _loss_read(derivation.graph, derivation.graph.return_inputs[0])
    # the eps checks' reading: `_module_measure` records the gradients before any step, whatever ``steps``
    compared = gradient_reading(derivation, gradient_scale, True)[0].params
    for axis in axes if measured_axes is None else measured_axes:
        base_size = traced.bases[axis]
        executed_ratios = tuple(size / base_size for size in executed_sizes[axis])
        data, executed, unchecked, result.signal[axis], unverified = _module_measure(
            build, example, traced, derivation, rules, optimizer, axis, executed_ratios, base_lr=base_lr,
            base_eps=base_eps, base_betas=base_betas, seeds=seeds, first_seed=first_seed, steps=steps, device=device,
            stack_sizes=stack_sizes, init_law=init_law, seq_len=seq_len, data_law=data_law,
            gradient_scale=gradient_scale)
        result.ratios[axis] = executed_ratios
        result.transfers[axis] = dict(executed.transfers)
        executions[axis] = executed
        # a class whose gradient is rounding residue has no slope to fit in what its gradient drives: where the outputs
        # do not depend on it its finding fails; where only the measured loss (their sum) cancels it, it is unmeasured
        residue = {name for name, (outputs, _) in result.signal[axis].items() if outputs < SIGNAL_FLOOR}
        cancelled = {name for name, (_, loss) in result.signal[axis].items() if loss < SIGNAL_FLOOR} - residue
        dropped = {(q, name) for name in residue | cancelled for q in ("param", *CLASS_QUANTITIES, "own", "update")}
        for q, name in dropped:
            unchecked[q, name] = ("its gradient is float rounding residue (its `signal` finding fails)" if name in residue
                                  else "its gradient under the measured loss is rounding residue: that loss cancels "
                                       "its outputs, so no slope of it is measured")
        ignored = ({("grad", name) for name in loss_ignored(derivation.graph, zero_init_params(derivation))}
                   & set(data[executed_ratios[0]]))
        unchecked |= dict.fromkeys(ignored, f"the loss ignores it under {result.loss}: live under another objective")
        dropped |= ignored | unverified.keys()
        data = {ratio: {key: v for key, v in by_key.items() if key not in dropped} for ratio, by_key in data.items()}
        result[axis] = _checks(derivation.graph, derivation, rules, axis, executed_ratios, data, gradient_scale,
                               executed, step=steps, own_row_budget=own_row_budget)
        eps, unchecked_eps = _eps_checks(derivation, rules, optimizer, axis, executed_ratios, result[axis],
                                         compared, run_scales(gradient_scale, executed.first_pass), steps)
        built, unbuilt = rendered_eps(executed.built_eps, rules)
        result[axis] += eps + built + [Finding("signal", name, f"float64 / float32 gradient RMS {outputs:.2g}", (
            f"below {SIGNAL_FLOOR:.2g}: rounding residue, no evidence the module's outputs depend on it"
            if name in residue else None)) for name, (outputs, _) in result.signal[axis].items()]
        if past and axis not in traced.stacks.values() and (sweep := _past_sweep(
                result[axis], axis, executed_ratios, base_size, past_widest)) is not None:
            result.sweeps[axis] = sweep         # planned from the crossings its rows were read across
            beyond[axis] = sweep.ratios
        result.unchecked[axis] = {**_unstepped_reasons(derivation, rules), **unchecked, **unchecked_eps, **unbuilt,
                                  **{("eps", name): unchecked[("param", name)] for name in residue | cancelled}}
        got, expected = measured(result[axis]), expected_quantities(derivation.graph, first_step=steps == 1)
        # a first-step row may be unchecked with its reason (a later step, no node recording its uses)
        missing = expected - got - dropped - {key for key in result.unchecked[axis] if key[0] in ("update", "own")}
        hidden = missing & set(traced.unobservable)
        if missing - hidden:
            raise UnsupportedMeasurementError(f"{axis}: module measurement missing {sorted(missing - hidden)}")
        if hidden and not allow_unobservable:
            reasons = sorted({traced.unobservable[key] for key in hidden})
            raise UnsupportedMeasurementError(
                f"{axis}: module measurement missing {sorted(hidden)}: no FX node observes them ({'; '.join(reasons)}); "
                "allow_unobservable=True measures the rest and lists these (`ModuleConformance.unobservable`)")
        if not result[axis]:
            raise ValueError(f"{axis}: module conformance produced no checks")
        result.unobservable += [
            Unobservable(axis, quantity, name, derivation.graph.tensors[name].producer.kind,
                         traced.unobservable[quantity, name])
            for quantity, name in sorted(hidden)]
    # its own tests' share, or the ``level`` a pilot froze (`confirmed`); n_tests does not read a row's verdict
    result.level = ERROR_RATE / max(sum(map(n_tests, result.values())), 1) if level is None else level
    for axis, executed in executions.items():
        result[axis], result.alignment[axis] = aligned_rows(result[axis], executed, result.level, SMALL_SIZES)
    given = dict(ratios) if isinstance(ratios, Mapping) else dict.fromkeys(axes, ratios)
    for axis, past_ratios in beyond.items():
        if past_ratios is not None:
            result.past[axis] = module_conformance(
                build, example, traced, derivation, rules, optimizer, {**given, axis: past_ratios}, base_lr=base_lr,
                base_eps=base_eps, base_betas=base_betas, seeds=seeds, first_seed=first_seed, steps=steps,
                device=device, gradient_scale=gradient_scale, allow_unobservable=allow_unobservable,
                init_law=init_law, seq_len=seq_len, axes=(axis,), data_law=data_law, level=result.level,
                own_row_budget=own_row_budget)
            result.sweeps[axis] = replace(result.sweeps[axis], unplaced=_unplaced(result.past[axis][axis]))
    return result


@dataclass(frozen=True)
class Verified:
    """`verify`'s result: the trace, derivation and rules (each coefficient's conformance recorded per axis,
    `verification.conformed`), the coverage cells, the confirmation run (None: refused, with ``refused``: why) and
    its seed counts."""
    traced: object
    derivation: Derivation
    rules: dict
    cells: dict
    result: ModuleConformance | None
    pilot_seeds: int
    seeds: int
    refused: str = ""


# the quantities that can identify a coefficient (`coverage.identified`): the ones a confirmation run is sized for
IDENTIFYING = ("forward", "delta", "own", "param", "update", "damped")


def confirmed(build: Callable, example: Callable, traced, derivation: Derivation, rules: Mapping, optimizer,
              ratios, *, pilot_seeds: int = 4, max_seeds: int = 64, **options) -> tuple[ModuleConformance, int]:
    """`module_conformance` on fresh seeds, as many as an independent pilot shows its `IDENTIFYING` checks need for
    `POWER` against `DEPARTURE` (at most ``max_seeds``); only this confirmation is judged, at the level and on the
    family of tests the pilot froze (a test the pilot did not run is unchecked, one it lost keeps its share). Returns
    it and its seeds."""
    if not 2 <= pilot_seeds <= max_seeds:
        raise ValueError(f"pilot seeds {pilot_seeds}, max seeds {max_seeds}: need 2 <= pilot seeds <= max seeds")
    first = options.pop("first_seed", 0)
    pilot = module_conformance(build, example, traced, derivation, rules, optimizer, ratios, seeds=pilot_seeds,
                               first_seed=first, **options)
    # a `Finding` has no spread to size: a failed one fails at any seed count
    seeds = max([pilot_seeds, *(c.seeds_for(DEPARTURE, POWER, pilot.level, max_seeds) or max_seeds
                                for checks in pilot.values() for c in checks if not isinstance(c, Finding)
                                and c.quantity in IDENTIFYING and c.undetermined is None and math.isfinite(c.se))])
    found = module_conformance(build, example, traced, derivation, rules, optimizer, ratios, seeds=seeds,
                               first_seed=first + pilot_seeds, level=pilot.level, **options)
    for axis, checks in found.items():
        family = {(c.quantity, c.name, n_tests([c])) for c in pilot.get(axis, ()) if not isinstance(c, Finding)}
        kept = [c for c in checks if isinstance(c, Finding) or (c.quantity, c.name, n_tests([c])) in family]
        found.unchecked.setdefault(axis, {}).update(dict.fromkeys(
            {(c.quantity, c.name) for c in checks} - {(c.quantity, c.name) for c in kept},
            "not in the pilot's frozen family: no share of the level"))
        found[axis] = kept
    return found, seeds


def verify(build: Callable, example: Callable, layouts: Mapping, optimizer, axes: Mapping, **options) -> Verified:
    """Trace ``build`` along ``axes``, derive and render its rules, and verify every coefficient on the user's module
    (`verify_traced`)."""
    traced = trace(build, example, None, layouts, axes=axes)
    derivation = derive_for(traced.graph, optimizer)
    return verify_traced(build, example, traced, derivation, parameterize(derivation, optimizer), optimizer,
                         **options)


def verify_traced(build: Callable, example: Callable, traced, derivation: Derivation, rules: Mapping, optimizer, *,
                  ratios: Sequence[float] | Mapping[str, Sequence[float]] | None = None, pilot_seeds: int = 4,
                  max_seeds: int = 64, **options) -> Verified:
    """Every coefficient of ``rules`` verified on the user's module (`confirmed`, then `coverage.coverage`), unobservable
    quantities listed; a refusal (`errors.REFUSALS`) is recorded on every cell, not raised.
    ``ratios``: default `DEFAULT_RATIOS`, a stack's axis `STACK_RATIOS`. ``options`` go to `module_conformance`."""
    from .coverage import coverage
    from .verification import conformed
    ratios = {axis: STACK_RATIOS for axis in traced.stacks.values()} if ratios is None else ratios
    result, seeds, refused = None, pilot_seeds, ""
    try:
        result, seeds = confirmed(build, example, traced, derivation, _unrefused(rules), optimizer, ratios,
                                  pilot_seeds=pilot_seeds, max_seeds=max_seeds, **{"allow_unobservable": True, **options})
    except REFUSALS as error:
        refused = f"{type(error).__name__}: {error}"
    cells = coverage(derivation, rules, result, traced.build_axes, refused)
    return Verified(traced, derivation, conformed(rules, cells), cells, result, pilot_seeds, seeds, refused)


def _zero_init_use(graph, name: str) -> bool:
    producer = graph.tensors[name].producer if name in graph.tensors else None
    return producer is not None and producer.param is not None and producer.param.zero_init


def expected_quantities(graph, *, first_pass: bool = True, first_step: bool = False) -> set[tuple[str, str]]:
    """Measurable outputs and trainable parameter gradients, excluding first-step structural zeros; with
    ``first_step``, each such parameter's displacement and own change too (`_update_checks`, `own_bounded`). Measured
    after a step (not ``first_pass``), a zero-init parameter's use lies between zero and its grown size: not expected.

    Autograd tracks an output only if a differentiable path connects it to a trainable parameter.
    Primitive backward-zero rules with nonzero inputs identify those paths without naming op kinds.
    ``tracks`` is forward requires_grad reachability from trainable parameters, distinct from onset's loss-side
    ``grad``.
    """
    tracks = gradient_tracked(graph)
    literal = _literal_starts(graph)
    outputs = [t for t in graph.tensors.values() if t.producer is not None]
    candidates = ({("forward", t.name) for t in outputs if first_pass or not _zero_init_use(graph, t.name)}
                  | {("grad", t.name) for t in outputs if tracks[literal.get(t.name, t.name)]}
                  | {("delta", t.name) for t in outputs}
                  | {("param", name) for name, p in graph.params.items() if p.trainable})
    zero = _structural_zeros(graph)
    found = {key for key in candidates if not zero(*key)}
    return found | {(q, name) for kind, name in found if kind == "param" and first_step for q in ("update", "own")}


def measured(checks: list[Check]) -> set[tuple[str, str]]:
    """The quantities represented by conformance checks, the damped statistics aside (`_checks` holds those to the
    derivation's eps parameters)."""
    return {(c.quantity, c.name) for c in checks if c.quantity != "damped"}


def compare(graph, derivation: Derivation, axis: str, ratios, data, rules=None, *,
            executed: Executed | None = None, own_row_budget: float | None = None) -> list[Check]:
    """`_checks` for another executor's forward / grad / delta RMS ({ratio: {(quantity, name): [value per seed]}}) of
    the change through optimizer step ``executed.steps``, and parameter gradients given the rendered ``rules``, against
    the derivation at its own gradient scale. The data must come from passes holding the measured step's selections
    (`HeldSelection`), as `_checks` reads the change rows held. ``executed``: what the measurement ran (`Executed`, as
    `measure` returns it: its fitted log sizes, first step, varying rows, and the damped rows' optimizer, row keys, steps
    and unmeasured units, its floored divisors' evidence); None: step 1 fitted over log ``ratios``, the gradient rows
    at the layer the reading selects (`earliest_on`), with none of the rest (every floored divisor unread).
    ``own_row_budget``: the seconds a forked worker may take over one own row (`_own_rows`; default `OWN_ROW_BUDGET`)."""
    params = sorted(name for ratio in ratios for quantity, name in data[ratio] if quantity == "param")
    if params and rules is None:
        raise ValueError(f"compare: parameter rows {params} need the rules' multipliers; pass the rendered rules")
    if executed is None:
        earliest = earliest_on(gradient_reading(derivation, derivation.assumptions.gradient_scale, True)[0], axis,
                               ratios)
        executed = Executed(tuple(np.log(np.array(ratios, dtype=float))), None, True, earliest=earliest)
    return _checks(graph, derivation, rules, axis, ratios, data, derivation.assumptions.gradient_scale, executed,
                   step=executed.steps, own_row_budget=own_row_budget)


def _literal_starts(graph) -> dict[str, str]:
    """Each stream start with its input: it stands for a typical layer in the engine's sweeps but is recorded literally,
    so its measured change and gradient tracking are its input's."""
    return {op.output.name: op.inputs[0].name for op in graph.ops if of(op).stream_role == "start"}


def _structural_zeros(graph) -> Callable[[str, str], bool]:
    """Whether onset predicts a measurement identically zero at the first step (`_literal_starts`)."""
    o = onset(graph, strict=False)
    literal = _literal_starts(graph)
    changed = cache(partial(changed_alone, graph))      # what a first step moving one parameter alone changes

    def moves_loss(n: str) -> bool:
        return any(t.name in changed(n) for t in graph.loss_inputs)

    def moves_uses(n: str) -> bool:
        return any(op.output.name in changed(n) for op in param_uses(graph, n))
    first = {"forward": lambda n: o.nonzero[n] != 0, "grad": lambda n: o.grad[n] != 1,
             "delta": lambda n: o.change[literal.get(n, n)] != 1, "param": lambda n: o.update[n] != 1,
             "update": lambda n: o.update[n] != 1,      # its weight does not move where its update is zero
             "damped": lambda n: o.update[n] != 1,
             "step": lambda n: o.update[n] != 1 or not moves_loss(n),
             "own": lambda n: o.update[n] != 1 or not moves_uses(n),
             "decay": lambda n: not moves_loss(n),     # a zero weight's is not measured (`_class_changes`)
             "init": lambda n: False}   # a zero init is not measured (`_module_measure`)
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

    def __post_init__(self) -> None:
        empty = {name: "no observation" for name, found in self.margins.items() if not found}
        frozen = {"margins": {name: tuple(found) for name, found in self.margins.items() if found},
                  "unmeasured": {**self.unmeasured, **empty}, "partial": dict(self.partial),
                  "failures": dict(self.failures)}
        for name, value in frozen.items():
            object.__setattr__(self, name, MappingProxyType(value))

    def __deepcopy__(self, memo) -> CheckReading:
        return self      # read-only once built

    def __reduce__(self) -> tuple:
        return CheckReading, (*(dict(getattr(self, f)) for f in ("margins", "unmeasured", "partial", "failures")),)

    @property
    def observations(self) -> int:
        """The margins read, over ops and seeds."""
        return sum(map(len, self.margins.values()))

    @property
    def refuted(self) -> tuple[str, ...]:
        return tuple(name for name, found in self.margins.items()
                     if any(not margin >= 1 for margin in found))       # a NaN margin refutes

    @property
    def held(self) -> frozenset[str]:
        """The sites measured on every sampled row with every margin at least 1."""
        return frozenset(self.margins) - set(self.refuted) - set(self.unmeasured) - set(self.partial)

    @property
    def confirmed(self) -> Passed:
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
    inputs_read = "drawn inputs (standard normal dense entries, ids i.i.d. from the data law)"     # named by a refutation
    ratios = MappingProxyType({})       # it executes its base build

    @staticmethod
    def executed_dims(t) -> tuple:
        """Per axis of ``t`` as the executor lays it out (`layout_of`), the dim placed there (None: a batch or position
        axis)."""
        return tuple(d if isinstance(d, Dim) else None for d in layout_of(t) or ("batch", "positions", *t.dims))

    def dim_size(self, d) -> int | None:
        """Dim ``d``'s size at the base build the checks execute (None: there is no base build)."""
        found = self._base_build()
        return None if isinstance(found, str) else found[0][d.name]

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
        def forward(model, inputs) -> None:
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

        def run(model, inputs) -> None:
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
                                          if _layer_name(key) == name] for name in params},
                            tuple(drawn[name] for name in sorted(drawn)))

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

    def predicted_rms(self, seq: int, batch: int) -> dict:
        """`GraphModel.predicted_rms` at the base build (read after `executions` found one)."""
        base, base_depth = self._base_build()
        d = self.derivation
        model = GraphModel(d.graph, d, _unrefused(parameterize(d, self.optimizer)),
                           Shape(base, _ratios_of({}), base_depth), init_law=self.init_law)
        return model.predicted_rms(seq, batch=batch)


@dataclass(frozen=True)
class UserModule:
    """The user's module at build ``scale`` (None: the trace's base; else the axes it moves, as `Traced.init_` takes
    them), initialised by ``rules`` (a fresh instance per seed), on its own example inputs: an op's tensors are read at
    the FX nodes the trace maps them to (`module_conformance`'s), each permuted into the executor's layout
    (`Traced.executed_layouts`); no used parameter or ctx is read (None). A tracing example is no data law:
    ``inputs_are_data`` as `ShippedModel`'s. Off the base, as `module_conformance` runs its sizes, its rules and
    factors run past every crossover (executing there is the check), its nodes must correspond to the base build's,
    and no gradient is read (its objective is seeded at the base); a check of the base build (`floor_branch`) reads an
    unscaled one."""
    build: Callable
    example: Callable
    traced: object
    derivation: Derivation
    rules: Mapping
    device: str = "cpu"
    init_law: InitLaw | str = InitLaw.GAUSSIAN
    inputs_are_data: bool = False
    data_law: DataLaw | None = None     # a squared error's targets (`_HeldObjective`)
    scale: Mapping[str, float] | None = None
    inputs_read = "the module's example inputs"

    undeclared = ShippedModel.undeclared

    def surrogate(self) -> str | None:
        """Why the loss a `GradientPass` backpropagates (`_ModuleRecorder.loss`: the first returned value's declared
        objective) is not the user's: its law undeclared or no returned value located; None: it is."""
        if not self.traced.loss_roles:
            return "no returned value is located: the backward reads no loss"
        boundary = self.traced.graph.return_inputs[0]
        return None if self.traced.graph.objectives[boundary].law is not None else \
            f"{boundary.name}: its objective's law is undeclared: the backward reads no loss"

    @cached_property
    def _at(self) -> dict:
        """Every traced axis's size at the build; ``scale`` moves only axes the builder takes."""
        if unbuilt := sorted(set(self.scale or {}) - set(self.traced.build_axes)):
            raise ValueError(f"a UserModule scale moves only the builder's axes {sorted(self.traced.build_axes)}, "
                             f"not {unbuilt}")
        at = {**self.traced.bases, **(self.scale or {})}
        self.traced.ratios(at)
        return at

    @cached_property
    def ratios(self) -> dict:
        """The build's ratio along each axis it moves off the trace's base (`parameterization.at_build`)."""
        return {axis: ratio for axis, ratio in self.traced.ratios(self._at).items() if ratio != 1}

    @cached_property
    def _run(self) -> tuple:
        """(the derivation, the rules) the build runs: off the base, past every crossover (`_past_crossovers`)."""
        return _past_crossovers(self.derivation, self.rules) if self.ratios else (self.derivation, self.rules)

    @cached_property
    def _sizes(self) -> dict:
        """Each dim's size at the build (a dim no parameter holds: its law's, `_built_size`)."""
        if not self.ratios:
            return dict(self.traced.base_sizes)
        with _rng_kept(), _held_multipliers():
            size = _built_size(self.traced, self._build(self._at), self._at)
        return {name: size(dim) for name, dim in self.traced.graph.dims.items()}

    def dim_size(self, d) -> int:
        """Dim ``d``'s size at the build the checks execute."""
        return self._sizes[d.name]

    def executed_dims(self, t) -> tuple | str:
        """Per axis of ``t`` as executed (`_executed`), the dim the trace tracked along the torch axis laid there (None:
        a batch or position axis); why not, where the trace recorded no layout for it."""
        layout, dims = self.traced.executed_layouts.get(t.name), self.traced.axis_dims.get(t.name)
        if layout is None or dims is None:
            return f"{t.name}: the trace recorded no layout of its axes"
        return tuple(dims[layout.index(axis)] for axis in range(len(layout)))

    def predicted_rms(self, seq: int, batch: int) -> dict:
        """`GraphModel.predicted_rms` of the traced graph at the build (`Traced.engine_model`); for a
        tensor computed from a parameter the module keeps at its own init (`Traced.kept_init`), why it predicts none."""
        d, rules = self._run
        model = self.traced._engine_model(self._at, rules, d, self.init_law, seq)
        found = model.predicted_rms(seq, batch=batch)
        kept, graph = self.traced.kept_init(), self.traced.graph
        for name in found if kept else ():
            producer = graph.tensors[name].producer
            upstream = () if producer is None else _executed_upstream(graph, producer)
            if read := [o.param.name for o in upstream if o.param is not None and o.param.name in kept]:
                found[name] = f"{read[0]}: {kept[read[0]]}"
        return found

    def _build(self, at: Mapping[str, float]) -> torch.nn.Module:
        values = {name: at[name] for name in self.traced.build_axes}
        return self.build(**values) if self.traced.build_with_keywords else self.build(values["width"])

    def _graph_at(self, at: Mapping[str, float]) -> "torch.fx.GraphModule":
        """The canonical graph of the module built at ``at`` on its example (the callers' RNG and multipliers kept)."""
        with _rng_kept(), _held_multipliers():
            model = self._build(at)
            return canonical_graph(model, self.example(model), use_export=self.traced.use_export)[0]

    @cached_property
    def _base_layout(self) -> tuple[dict, dict]:
        """The base build's `_node_layout`: its nodes' structural positions and what makes another build's correspond."""
        return _node_layout(self._graph_at(self.traced.bases), self.traced.stack_outside)

    @property
    def _base_positions(self) -> dict:
        return self._base_layout[0]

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

    def _recorded(self, seed: int, backward: bool, dtype: torch.dtype | None = None) -> tuple | str:
        """(a fresh instance at ``seed`` run on its example, cast to ``dtype`` (None: as built), its recorder, the
        marker multipliers it ran with); with ``backward`` the mean loss's backward has run (`_ModuleRecorder.loss`; why
        not, where its loss is not located) and every node keeps its value (`_ModuleRecorder.rerun`). Why not, where
        the frontend refuses the instance (`Traced.init_`) or eval mode changes what it checked (`_checked_mode`)."""
        if backward and self.ratios:
            return "a gradient is read at the base build only: the objective is seeded there"
        layout = self._base_layout          # built before seeding: its draws are no part of this seed's
        with _rng_kept(), _held_multipliers():
            torch.manual_seed(seed)
            d, rules = self._run
            try:
                model, inputs = _initialised(self._build(self._at).to(self.device), self.example, self.traced, d,
                                             rules, self._at, self.device, self.init_law)
                if dtype is not None:
                    model = model.to(dtype)
                    inputs = tuple(x.to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point() else x
                                   for x in inputs)
                multipliers = dict(_MULTIPLIERS)
                self.traced.hold_modes(model)       # both snapshots in the held (effective) modes
                checked = _configuration(_symbolic_trace(model, inputs, use_export=self.traced.use_export))
                self.traced.hold_modes(model.eval())
                graph = _symbolic_trace(model, inputs, use_export=self.traced.use_export)
                _checked_mode(_configuration(graph), checked)
                _canonical(graph, model, inputs)
                if self.ratios:
                    _corresponds(_node_layout(graph, self.traced.stack_outside)[1], layout[1],
                                 f"the build at {self.scale}")
            except (FrontendError, UnsupportedMeasurementError) as error:
                return f"the build at seed {seed} is refused: {error}"
            recorder = _ModuleRecorder(graph, self.traced, keep_values=backward)
            with torch.set_grad_enabled(backward):
                recorder.run(*inputs)
            if backward:
                roles_at = {self._base_positions[node]: roles for node, roles in self.traced.loss_roles.items()}
                try:
                    engine = self.traced.graph
                    boundary = engine.return_inputs[0]      # at the bases: its seed is one
                    loss = recorder.loss(roles_at, _HeldObjective(engine, boundary, 1.0, seed, self.data_law),
                                         _auxiliary(engine, self.traced, self._base_positions, None, seed, self.data_law))
                except (ValueError, NotImplementedError, UnsupportedMeasurementError) as error:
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
        if unread := [n for names in nodes for n in names if n in recorder.unread]:
            return recorder.unread[unread[0]]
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
        return ENCODINGS[t.encoding].build(recorder.ids[node].long(), self._sizes[t.dims[0].name])

    def executions(self, ops, seed: int) -> dict:
        """As `ShippedModel.executions`, on the seed's own instance: one `_recorded` refuses leaves every op unread,
        saying why."""
        located = {op: self._located(op.inputs) for op in ops}
        recorded = self._recorded(seed, backward=False)
        if isinstance(recorded, str):
            return {op: recorded for op in ops}
        _, recorder, _ = recorded
        out = {}
        for op, found in located.items():
            nodes = found if isinstance(found, str) else self._nodes(recorder, op.inputs, found)
            out[op] = nodes if isinstance(nodes, str) else [
                (tuple(self._value(recorder, t, n, layout) for t, n, (_, layout) in zip(op.inputs, names, found)),
                 None, None) for names in nodes]
        return out

    def gradients(self, ops, params, seed: int, dtype: torch.dtype | None = None) -> GradientPass:
        """The `GradientPass` at ``seed`` (in ``dtype``; None: as built) on the module's mean loss under its declared
        objective (`_ModuleRecorder.loss`): a use reruns the FX nodes from its inputs' to its output's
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

    def live(self) -> Liveness | str:
        """`liveness` of the trace's graph on the executor at the build's sizes, its graph inputs generic (standard
        normal) at the executed shapes the module's example gives them (a position axis the trace does not record
        included; an input no FX node records at the executor's own), or why there is none."""
        graph = self.derivation.graph
        reading = {op: found for op in graph.ops
                   if (found := [i for i, t in enumerate(op.inputs) if t.producer is None])}
        model, inputs = executed(graph, self._sizes)
        shapes = {name: x.shape for name, x in inputs.items()}      # an input no FX node records (a generated one)
        for op, runs in self.executions(list(reading), 0).items():
            if not isinstance(runs, str):
                shapes |= {op.inputs[i].name: runs[0][0][i].shape for i in reading[op]}
        generator = torch.Generator().manual_seed(0)
        return _live(model, {name: torch.randn(shape, dtype=torch.float64, generator=generator)
                             for name, shape in shapes.items()})


@dataclass(frozen=True)
class RunGraph:
    """What reading a run's forwards needs of its canonical graph (`run_graph`): each node's structural position
    (`_node_positions`), per stack its blocks in order and per block its stream's node (`_stacks_of`), and each node's
    signature (`_node_layout`), checked against the base build's."""
    positions: Mapping[str, tuple]
    blocks: Mapping[str, list]
    stream_inputs: Mapping[tuple, str]
    signatures: Mapping[tuple, tuple]


def run_graph(gm, traced) -> RunGraph:
    """The `RunGraph` of ``gm``, a run's model's canonical graph (`frontend.canonical_graph`) on ``traced``'s trace."""
    positions, signatures = _node_layout(gm, traced.stack_outside)
    return RunGraph(positions, *_stacks_of(gm, traced), signatures)


class _RunRecorder:
    """A `_ModuleRecorder`'s reads of one observed forward of a run (`observed.Forward`): its floating ``values`` and
    other tensors (``ids``) by node, and why a node read has none (``unread``)."""

    def __init__(self, graph: RunGraph, forward) -> None:
        self.positions, self.blocks, self.stream_inputs = graph.positions, graph.blocks, graph.stream_inputs
        self.values = {name: x for name, x in forward.values.items() if x.is_floating_point()}
        self.ids = {name: x for name, x in forward.values.items() if not x.is_floating_point()}
        self.unread = forward.unread

    stream_nodes = _ModuleRecorder.stream_nodes


@dataclass(frozen=True)
class RunModule(UserModule):
    """A training run's own model ``instance`` read on its own forwards: forward ``seed`` is the `observed.Forward`
    its training path (wrapper, autocast, executors) gave the nodes `premise_nodes` names, on its own batch;
    ``graph``: the `RunGraph` of the instance's canonical graph, whose positions place each tensor (checked against
    the base build's). No backward, recast or other draw is read."""
    instance: torch.nn.Module | None = None
    graph: RunGraph | None = None
    forwards: dict = field(default_factory=dict)
    inputs_are_data: bool = True
    inputs_read = "the run's own training windows"

    def __post_init__(self) -> None:
        self._sizes, self._base_layout      # read from the instance before a wrapper shards it

    @cached_property
    def _sizes(self) -> dict:
        size = _built_size(self.traced, self.instance, self._at)
        return {name: size(dim) for name, dim in self.traced.graph.dims.items()}

    def _recorded(self, seed: int, backward: bool, dtype: torch.dtype | None = None) -> tuple | str:
        if backward or dtype is not None:
            return "a run's forwards are read as executed: no backward or recast"
        if (forward := self.forwards.get(seed)) is None:
            return f"the run made no observed forward {seed}"
        try:
            _corresponds(self.graph.signatures, self._base_layout[1], "the run's model")
        except UnsupportedMeasurementError as error:
            return str(error)
        return self.instance, _RunRecorder(self.graph, forward), {}

    def _holding(self, tensors) -> set[str]:
        """The nodes holding ``tensors`` (`_located`; one not located: none)."""
        nodes = set()
        for position, layout in [] if isinstance(found := self._located(tensors), str) else found:
            if position[0] == "stream":
                nodes.update(self.graph.stream_inputs.get((position[1], b), "") for b in self.graph.blocks[position[1]])
            else:
                at = position[1] if layout is None else position
                nodes.update(n for n, p in self.graph.positions.items() if p == at)
        return nodes - {""}

    def needed(self, ops) -> set[str]:
        """The nodes holding an input of ``ops``."""
        return set().union(*(self._holding(op.inputs) for op in ops))


class _Planned:
    """A model whose executions read nothing, recording the ops asked for (`premise_nodes`)."""

    def __init__(self, model) -> None:
        self.model, self.asked = model, []

    def __getattr__(self, name: str) -> object:
        return getattr(self.model, name)

    def executions(self, ops, seed: int) -> dict:
        self.asked += ops
        return {op: "planned" for op in ops}


def premise_nodes(run: RunModule) -> set[str]:
    """The nodes of ``run``'s graph whose values `build_readings` reads."""
    planned = _Planned(run)
    build_readings(planned, seeds=1, first_seed=0)
    return run.needed(planned.asked)


def run_reader(build: Callable, example: Callable, traced, derivation: Derivation, rules: Mapping,
               instance: torch.nn.Module, inputs: tuple, scale: Mapping[str, float] | None = None,
               device: str = "cpu", executors: Collection[str] = ()) -> tuple[RunModule, "Observation"]:
    """(the `RunModule` of ``instance``, initialised as its run draws it and not yet wrapped, at build ``scale``; where
    its eager forward shows each node `premise_nodes` names, ``executors`` running other code than the trace's,
    `observed.observation`), from its canonical graph on ``inputs`` (the RNG kept)."""
    from .observed import observation
    with torch.random.fork_rng(devices=[]):
        raw = _symbolic_trace(instance, inputs, use_export=traced.use_export, stack_traces=True)
        canonical = canonical_graph(instance, inputs, use_export=traced.use_export)[0]
        run = RunModule(build, example, traced, derivation, rules, device=device, scale=scale, instance=instance,
                        graph=run_graph(canonical, traced))
    return run, observation(instance, raw, premise_nodes(run), inputs, executors)


def _live(model: GraphModel, inputs: Mapping) -> Liveness | str:
    try:
        return liveness(model, inputs=inputs)
    except Unexecuted as error:
        return str(error)


def _executed(x: torch.Tensor, layout: tuple[int, ...]) -> torch.Tensor:
    """A module tensor permuted into the executor's layout (``layout``: each torch axis's executed axis)."""
    return x.permute(sorted(range(len(layout)), key=layout.__getitem__))


@contextmanager
def _held_multipliers(values: Mapping | None = None) -> Iterator[None]:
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
    if ids and (mixing := [o.output.name for o in upstream if position_map(o).rows is None]):
        return f"{', '.join(mixing)} mixes positions of ids {ids[0]}, whose joint law is not declared"
    return None


def _smallest_ratio(op, executions, side: bool | None = None, machine: bool = False) -> tuple[float, int, int] | str:
    """(the smallest ratio of a read row's normalising moment to its epsilon over ``executions`` of ``op``, inf for a
    zero epsilon; the rows sampled; those not read: a moment at most the statistic's rounding floor, exactly zero for
    an uncentred one), or why there is none (a non-finite epsilon). ``side`` (the branch the base moment is read on,
    `assumptions.floor_branch`): the mean row moment over the epsilon (False: eps-free) or the epsilon over it (True:
    floor-bound), every row read (a zero row is one of the mean's). ``machine``: against the larger of the traced
    epsilon and the one the run executes (`executed_eps`, its dtype's). A non-finite moment raises."""
    ratios, rows, zero, total = [], 0, 0, 0.0
    eps = math.nan
    for xs, w, ctx in executions:
        try:
            found = of(op).eps_statistic(op, xs, w, ctx)
        except UnsupportedMeasurementError as error:
            return str(error)
        if found is None:
            raise AssertionError(f"{op.output.name}: op kind {op.kind!r} has an eps moment but executes no epsilon "
                                 "statistic (`Primitive.eps_statistic`)")
        moment, eps, floor = found
        if machine:
            eps = max(eps, executed_eps(op, xs[0].dtype if ctx is None else ctx.dtype, eps))
        if not math.isfinite(eps):
            return f"a non-finite epsilon {eps}"
        if not torch.isfinite(moment).all():
            raise FloatingPointError(f"{op.output.name}: a non-finite row moment at init")
        rows += moment.numel()
        total += moment.sum().item()
        read = moment > floor
        zero += int((~read).sum())
        if side is None and read.any():
            ratios.append(math.inf if eps == 0 else (moment[read].min() / eps).item())
    if side is not None and rows:
        mean = total / rows
        return (eps / mean if mean else math.inf) if side else (mean / eps if eps else math.inf), rows, zero
    if not ratios:
        return "no row with a moment above its rounding floor executed"
    return min(ratios), rows, zero


def _row_margins(model, stating: dict, seeds: int, first_seed: int, branch: bool = False,
                 machine: bool = False) -> CheckReading:
    """Per op of ``stating`` (op -> its side, `_smallest_ratio`), each seed's `_smallest_ratio`; an op whose sampled
    rows include zero ones (data-dependent) is partial, one whose inputs as executed are no evidence about the user's
    data (`model.undeclared`) unmeasured, as with ``branch`` one a run executes at another epsilon than its branch
    was read against (`other_eps`)."""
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
            if branch and not isinstance(found, str):
                found = next((why for *_, ctx in found
                              if (why := other_eps(op, model.derivation, None if ctx is None else ctx.dtype))), found)
            reading = found if isinstance(found, str) else _smallest_ratio(op, found, stating[op], machine)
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


def norm_eps_dominance(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """A diagnostic for users and tests, no premise (the branch the rules read is `floor_branch`'s): at init, at the
    base build, per op with an eps moment (`Primitive.eps_moment`), each seed's smallest ratio of a sampled row's
    normalising moment to its epsilon (at least 1: every sampled row is above its floor, attenuated by at most
    1/2)."""
    d = model.derivation
    return _row_margins(model, {op: None for op in d.graph.ops if of(op).eps_moment(
        op, [d.forward[t.name] for t in op.inputs], [None] * len(op.inputs)) is not None}, seeds, first_seed)


def floor_branch(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.floor_branch` checked at init, at the base build: per op stating it, each seed's margin on the side
    its base moment is read on (`primitives.base.floor_bound`), comparing the mean row moment E m with eps as the rule
    does: E m over eps on the eps-free side, eps over E m on the floor-bound one. Where the base value is not derived
    the op is read eps-free (stated "not derived"), and this check is the only evidence for that side. It places the
    recorded crossover; it sets no coefficient."""
    if isinstance(model, UserModule) and model.ratios:
        raise ValueError(f"floor_branch reads the base build's premise: a module built at {model.scale} is another "
                         "build")
    d = model.derivation
    stating = {op: floor_bound(op) for op in d.graph.ops if branch_stated(op, d) in d.stated}
    return _row_margins(model, stating, seeds, first_seed, branch=True)


floor_branch.checks = CHECKS[floor_branch.__name__]


def premised_locations(d: Derivation) -> dict[Op, list[Op]]:
    """The floored divisors whose crossover location rests on premised base values (`assumptions.lower_premise`), with
    the ops those premises are about (`_premised`: its own and those inherited from upstream divisors)."""
    return {op: [d.graph.tensors[p.source].producer for p in premises] for op, premises in _premised(d).items()}


def _premised(d: Derivation) -> dict[Op, list[Premise]]:
    """Per floored divisor whose crossover location rests on premises, those its rules read
    (`parameterization.inherited_premises`: its own and the upstream divisors' it is clipped to)."""
    ops = {op.output.name: op for op in d.graph.ops}
    found: dict[Op, set] = {}
    for c, premises in inherited_premises(d).items():
        if premises:
            found.setdefault(ops[c.tensor], set()).update(premises)
    return {op: sorted(premises) for op, premises in found.items()}


def upstream_floor_rows(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.floor_rows_above_eps` checked at the sizes ``model`` executes: per floored norm it names, each
    seed's smallest ratio of a row's normalising moment to the larger of the traced epsilon (the location's) and the
    one its run executes (`executed_eps`: a default one at the executed dtype's), at least 1: every row above both."""
    graph = model.derivation.graph
    sources = {graph.tensors[p.source].producer for found in _premised(model.derivation).values() for p in found
               if p.check == FLOOR_ROWS_CHECK}
    return _row_margins(model, dict.fromkeys(sources), seeds, first_seed, machine=True)


upstream_floor_rows.checks = CHECKS[upstream_floor_rows.__name__]


def sinkhorn_logit_range(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.sinkhorn_logits_bounded` checked at the build ``model`` executes (`premise_readings` reads it at the
    base build, which places the location, and at the build applying it): per Sinkhorn it names, each seed's ratio of
    its derived bound H* to the largest executed |logit| (inf for zero logits), then the stream values its premise
    places (`_premised_values`): held where every one is at least 1; ``failures`` names the side that fails. A
    non-finite logit raises."""
    graph = model.derivation.graph
    bounds: dict = {}       # a Sinkhorn under several premises (streams of other depths) is held to the tightest
    for p in (p for found in _premised(model.derivation).values() for p in found if p.check == SINKHORN_RANGE_CHECK):
        op = graph.tensors[p.source].producer
        bounds[op] = min(bounds.get(op, math.inf), p.bound)

    def margin(op, xs) -> float:
        largest = xs[0].abs().max().item()
        if not math.isfinite(largest):
            raise FloatingPointError(f"{op.output.name}: a non-finite logit at init")
        return bounds[op] / largest if largest else math.inf
    logits = _on_build(model, list(bounds), margin, seeds, first_seed)
    values = _premised_values(model, SINKHORN_RANGE_CHECK, seeds, first_seed)
    unmeasured = {**values.unmeasured, **logits.unmeasured}
    read = [name for name in logits.margins if name not in unmeasured]
    sides = (("logits past H*", logits), ("stream below its premised value", values))
    failures = {name: "; ".join(why for why, side in sides if name in side.refuted) for name in read
                if any(name in side.refuted for _, side in sides)}
    return CheckReading({name: logits.margins[name] + values.margins[name] for name in read}, unmeasured,
                        failures=failures)


sinkhorn_logit_range.checks = CHECKS[sinkhorn_logit_range.__name__]


def pool_output_floor(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.pool_output_floored` checked at the build ``model`` executes (as `sinkhorn_logit_range`): per pool
    it names, its premised output value held as executed (`_premised_values`)."""
    return _premised_values(model, POOL_OUTPUT_CHECK, seeds, first_seed)


pool_output_floor.checks = CHECKS[pool_output_floor.__name__]

# each premise check (`assumptions.PREMISE_CHECKS`) and whether it also reads the base build (its premise is about the
# base value a location is placed from) beside the build a target applies at (`parameterization.require_branch`)
PREMISE_READINGS = {FLOOR_ROWS_CHECK: (upstream_floor_rows, False), SINKHORN_RANGE_CHECK: (sinkhorn_logit_range, True),
                    POOL_OUTPUT_CHECK: (pool_output_floor, True)}


def build_readings(model, *, seeds: int = 3, first_seed: int = 0) -> dict[str, CheckReading]:
    """Per check a premised location of ``model``'s derivation names (`_premised`), its reading at ``model``'s build
    alone: evidence for that build, not for a base value's premise off the base build (`transferable`)."""
    checks = sorted({p.check for found in _premised(model.derivation).values() for p in found})
    return {check: PREMISE_READINGS[check][0](model, seeds=seeds, first_seed=first_seed) for check in checks}


def transferable(at_build: Mapping[str, CheckReading], at_base: Mapping[str, CheckReading] | None,
                 off_base: bool) -> dict[str, CheckReading]:
    """Per check of ``at_build`` (`build_readings` at the build applying the locations), what that build may pass as
    ``confirmed`` (`parameterization.require_branch`): off the base build (``off_base``), a base value's premise
    (`PREMISE_READINGS`) holds only where it also holds at the base build, which places the location (``at_base``:
    its `build_readings`; None: not read there, so every site is unmeasured)."""
    out = {}
    for check, found in at_build.items():
        if not (off_base and PREMISE_READINGS[check][1]):
            out[check] = found
            continue
        base = (at_base or {}).get(check) or CheckReading({}, {})
        sites = set(found.margins) | set(found.unmeasured)      # a site the base build alone reads vouches for none

        def kept(part: Mapping) -> dict:
            return {site: value for site, value in part.items() if site in sites}
        unread = dict.fromkeys(sites - set(base.margins) - set(base.unmeasured), "not read at the base build")
        base = CheckReading(kept(base.margins), {**kept(base.unmeasured), **unread}, kept(base.partial),
                            kept(base.failures))
        out[check] = merged([("base build", base), ("target build", found)])
    return out


def premise_readings(model: ShippedModel | UserModule, base: ShippedModel | UserModule | None = None, *,
                     seeds: int = 3, first_seed: int = 0) -> dict[str, CheckReading]:
    """`transferable` of ``model``'s `build_readings`, a base value's premise also read at ``base`` (the base build;
    None: not read, so off the base build it holds nowhere): their held sites are what ``model``'s build may pass as
    ``confirmed``."""
    if base is not None and (base.ratios or base.derivation is not model.derivation):
        raise ValueError("the base readings are read off the base build or of another derivation than the model's")
    at_base = None if base is None else build_readings(base, seeds=seeds, first_seed=first_seed)
    return transferable(build_readings(model, seeds=seeds, first_seed=first_seed), at_base, bool(model.ratios))


def merged(labelled) -> CheckReading:
    """One reading of a premise from its (label, reading)s, e.g. per build, forward or rank: each site's margins from
    every one, unmeasured, partial or failing where any is, named by label."""
    def named(part: str) -> dict[str, str]:
        found = {}
        for where, reading in labelled:
            for site, why in getattr(reading, part).items():
                found[site] = f"{found[site]}; " if site in found else ""
                found[site] += f"{where}: {why}"
        return found
    sites = {site for _, reading in labelled for site in reading.margins}
    return CheckReading({site: sum((reading.margins.get(site, ()) for _, reading in labelled), ()) for site in sites},
                        named("unmeasured"), named("partial"), named("failures"))


def _premised_values(model, check: str, seeds: int, first_seed: int) -> CheckReading:
    """Per source of a ``check`` premise a location rests on, each seed's smallest ratio, over every tensor introducing
    it (`introduced_premises`: each premised value its own obligation) at each execution at the build ``model``
    executes, of the executed RMS to its premised value (off the base build moved there by the tensor's derived
    forward exponent, the location's own extrapolation), and of the RMS of the mean over the dims the reading keeps a
    mean over (its ``mean_over``): at least 1, the value the location is placed from held as executed. Read at the
    tensor's first consumer, each mean over the executed axis the trace tracked its dim along (`executed_dims`: shape
    alone cannot tell two equal-sized axes apart). Unmeasured: one with no consumer, no such provenance, a mean dim not
    along exactly one axis or along one of another size, or a value with no single factor to the build. An execution
    of another rank than its layout, or a non-finite one, refutes (NaN)."""
    graph = model.derivation.graph
    ratios = getattr(model, "ratios", {})
    sources = sorted({p for found in _premised(model.derivation).values() for p in found if p.check == check})
    reads: dict = {p.source: {} for p in sources}     # source -> consumer -> (input index, value, rank, mean axes)
    unmeasured: dict[str, str] = {}
    for t in graph.tensors.values():
        base = premised_base(t, graph)
        for p in set(sources) & introduced_premises(t, graph):
            consumer = next((op for op in graph.ops if t in op.inputs), None)
            dims = model.executed_dims(t)
            along = [] if isinstance(dims, str) else [None if d is None else d.name for d in dims]
            exponent = model.derivation.forward[t.name]
            why = (f"{t.name}: no op reads it" if consumer is None else dims if isinstance(dims, str) else
                   f"{t.name}: no single executed axis is tracked along each of "
                   f"{', '.join(d.name for d in base.mean_over)}"
                   if any(along.count(d.name) != 1 for d in base.mean_over) else None)
            try:
                value = moved(exponent, {axis: ratios.get(axis, 1) for axis in exponent.axes}, t.name, base.value)
            except OpenBranchConstants as error:
                why = why or f"{t.name}: {error}"
            else:
                why = why or (None if value > 0 else f"{t.name}: its premised value moves to 0 at the build")
            if why is not None:
                unmeasured[p.source] = why
                continue
            means = tuple((along.index(d.name), model.dim_size(d)) for d in base.mean_over)
            reads[p.source].setdefault(consumer, []).append((consumer.inputs.index(t), value, len(along), means))
    margins: dict[str, tuple[float, ...]] = {}
    for source, found in reads.items():
        def margin(op, xs, found=found) -> float | str:
            ratios = []
            for i, value, rank, means in found[op]:
                x = xs[i].double()
                if x.ndim != rank or not bool(x.isfinite().all()):
                    return math.nan
                if unsized := [k for k, size in means if x.shape[k] != size]:
                    return (f"{op.inputs[i].name}: its axis {unsized[0]} of {tuple(x.shape)}, tracked along its mean's "
                            "dim, is not that dim's size at the build")
                axes = tuple(k for k, _ in means)
                ratios += [_scaled_rms(y) / value for y in (x, *((x.mean(dim=axes),) if axes else ()))]
            return math.nan if any(map(math.isnan, ratios)) else min(ratios)    # a NaN refutes; min() would skip it
        by_op = _on_build(model, list(found), margin, seeds, first_seed)
        if by_op.unmeasured:
            unmeasured.setdefault(source, "; ".join(f"{op}: {why}" for op, why in by_op.unmeasured.items()))
        elif source not in unmeasured:
            margins[source] = tuple(m for op_margins in by_op.margins.values() for m in op_margins)
    return CheckReading(margins, unmeasured)


def _scaled_rms(x: torch.Tensor) -> float:
    """RMS of ``x``'s entries, scaled by their largest magnitude: no finite entry's square overflows it."""
    peak = x.abs().max().item()
    return peak * (x / peak).pow(2).mean().sqrt().item() if peak else 0.0


def _on_build(model, ops, margin, seeds: int, first_seed: int) -> CheckReading:
    """Per op of ``ops``, each seed's ``margin(op, inputs)`` (a string: why unmeasured) over its executions at the build
    ``model`` executes: one it names off the base (`UserModule.ratios`), else the base build, where an op executed at
    another (a scaling dim off its declared base size, or none declared, or other than its stream's base block count)
    is unmeasured; so is one whose inputs as executed are no evidence about the user's data (`model.undeclared`)."""
    graph = model.derivation.graph
    off = []
    if not getattr(model, "ratios", None):
        moving = [d for d in graph.dims.values() if d.size.powers]
        sizes = {d.name: model.dim_size(d) for d in moving}
        off = [d.name for d in moving if d.base_size is None or sizes[d.name] != d.base_size]
        why = ("no base build: a dim without a base size" if None in sizes.values() else
               f"not the base build: {', '.join(off)} off a declared base size")
    unmeasured = {op.output.name: why for op in ops if off}
    unmeasured |= {op.output.name: why for op in ops if (why := model.undeclared(op)) is not None}
    ops = [op for op in ops if op.output.name not in unmeasured]
    margins: dict[str, list[float]] = {op.output.name: [] for op in ops}
    for seed in range(first_seed, first_seed + seeds) if ops else ():
        executed = model.executions(ops, seed)
        for op in ops:
            if isinstance(found := executed[op], str):
                unmeasured.setdefault(op.output.name, found)
                continue
            if not getattr(model, "ratios", None) and len(found) != (blocks := _base_blocks(graph, op)):
                unmeasured.setdefault(op.output.name, f"not the base build: {len(found)} blocks, not {blocks}")
                continue
            read = [margin(op, xs) for xs, *_ in found]
            if why := next((m for m in read if isinstance(m, str)), None):
                unmeasured.setdefault(op.output.name, why)
                continue
            margins[op.output.name] += read
    return CheckReading({name: tuple(found) for name, found in margins.items() if name not in unmeasured}, unmeasured)


def _base_blocks(graph, op) -> int | None:
    """``op``'s executions at the base build: once outside every stream block, else its block's base count (the one
    `torch_model` walks it in; None: undeclared)."""
    streams = roles.containing(graph).get(id(op))
    return 1 if streams is None else graph.base_depths.get(streams[-1])


def divisor_rows(model: UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """At the build ``model`` executes, per floored divisor with a crossover whose base branch is eps-free, each seed's
    smallest ratio of a row's normalising moment to the larger of the traced and the executed epsilon (at least 1:
    every row above both), named with that build (`parameterization.at_build`): its own evidence of the branch, read
    only at its ratios (`PastCrossover.excludes`). A user's or a test's evidence: the release harness reads premises
    only (`experiments.release.premises`)."""
    d = model.derivation
    ops = {op.output.name: op for op in d.graph.ops}
    divisors = {c.tensor for cs in d.crossovers.values() for c in cs if c.claim == FLOORED_DIVISOR}
    found = _row_margins(model, {ops[name]: None for name in sorted(divisors) if not floor_bound(ops[name])}, seeds,
                         first_seed, machine=True)
    return CheckReading(*({at_build(name, model.ratios): value for name, value in getattr(found, part).items()}
                          for part in ("margins", "unmeasured", "partial", "failures")))


divisor_rows.checks = CHECKS[divisor_rows.__name__]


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


def _decides(required: int, missing: int, rate: float, level: float, seeds: int) -> Passed:
    """Whether ``missing`` of ``required`` coordinates zero at each of ``seeds`` seeds would be below ``level`` by
    chance at ``rate``."""
    return _chance_tail(np.full(required, seeds), rate, missing) < level


def _deciding(required: int, missing: int, rate: float, level: float, read: int) -> str:
    """The fewest seeds beyond ``read`` that `_decides`."""
    if rate >= 1:
        return "no number of seeds decides"
    lo, hi = read, read + 1
    while not _decides(required, missing, rate, level, hi):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        middle = (lo + hi) // 2
        lo, hi = (lo, middle) if _decides(required, missing, rate, level, middle) else (middle, hi)
    return f"{hi} seeds decide"


def dense_gradient_support(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.DENSE_GRADIENT_SUPPORT` checked at init: per parameter stating it, the coordinates of its stored
    copies witnessed nonzero at some seed (`_support`) must cover the required ones. Law-free: a witness stands against
    a structural zero under every input law; a seed whose dense inputs hold exact zeros (`_zero_inputs`) is read only
    where they are declared data, a zero there being possibly the data's (`DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE`). A
    refutation needs a proof: liveness (`Liveness.params`: the derived demand, or an exact invariance) shows
    coordinates dead on the same build (`model.live`), which refutes whatever the seeds showed, its margin the share
    not proved dead. Coordinates zero at every seed with no proof are partial: within chance under the null that every
    coordinate is zero at a seed independently at one common rate, plugged in as known (`_zero_rate` of the witnessed
    ones; the model's pooled rate where a parameter has none), the chance of as many (`_chance_tail`) at least
    `ERROR_RATE` split over the parameters, naming the seeds that decide (`_deciding`); beyond chance, an init's, the
    data's or a cancellation's zero the graph does not make. A parameter whose gradient the graph zeroes at init (a
    zero-initialised read on its way to the loss, `onset`) is unmeasured."""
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
        proof = _proof(live, name)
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


def _contradicted(live: Liveness, counts: Mapping, dead: int, missing: int, lookup: bool) -> Fired:
    """Whether a coordinate ``live`` proves dead was witnessed nonzero: per stored copy where its label is a liveness
    key (the shipped model's), among the required coordinates; else (a module's labels) by count, a necessary check
    only (more proved than zero at every seed), except for a lookup, which requires only the columns its seeds reach."""
    shared = [label for label in counts if label in live.params]
    if not shared:
        return not lookup and dead > missing
    return any((~live.params[label] & (reads > 0) & (zeros < reads)).any()
               for label in shared for reads, zeros in [counts[label]])


def _proof(live: Liveness | str | None, name: str) -> tuple[int, int, str] | None:
    """How many of parameter ``name``'s coordinates (over its copies) ``live`` proves dead, of how many, and which and
    why; None: none (or no liveness run: ``live`` None or why not)."""
    if not isinstance(live, Liveness):
        return None
    masks = {key: ~mask for key, mask in live.params.items() if _layer_name(key) == name}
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


def _p_values(observed: float, draw: Callable, units: int, draws: int) -> tuple[float, float]:
    """The upper and lower one-sided p-values of ``observed`` among ``draws`` null statistics, ``draw(rng, n)`` giving
    n of them over ``units`` entries each: fixed-seed Monte Carlo, drawn in chunks."""
    rng, above, below = np.random.default_rng(0), 0, 0
    chunk = max(1, 2 ** 22 // max(units, 1))
    for start in range(0, draws, chunk):
        found = draw(rng, min(chunk, draws - start))
        above += int((found >= observed).sum())
        below += int((found <= observed).sum())
    return (1 + above) / (1 + draws), (1 + below) / (1 + draws)


def collision_p_value(ids, size: int, law=None, draws: int = NULL_DRAWS) -> float:
    """The one-sided p-value of the collision count of ``ids`` (a skewed law raises it) under as many ids i.i.d.
    uniform over ``size`` (or by ``law``, a probability per id) (`_p_values`' upper)."""
    ids = np.asarray(ids).ravel()
    return _p_values(_collisions(ids), lambda rng, n: _collisions(rng.choice(size, (n, ids.size), p=law)), ids.size,
                     draws)[0]


def _lookup_reads(d) -> dict:
    """Per op stating `UNIFORM_IDS`, the indices of the id inputs it reads under it (`param_geometry.LOOKUP_ENCODINGS`)."""
    return {op: [i for i, t in enumerate(op.inputs)
                 if is_lookup_input(t) and UNIFORM_IDS in LOOKUP_ENCODINGS[t.encoding].stated]
            for op in d.graph.ops if UNIFORM_IDS in of(op).stated(op, d.assumptions)}


def uniform_ids(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.UNIFORM_IDS` checked at init: per op stating it, per id input it reads, the distinct batches
    executed over the seeds (once per forward: a graph input; a batch repeated at another seed is one draw, not two),
    pooled over batches and positions, against as many ids i.i.d. by its law (`collision_p_value`: uniform over its
    rows, or computed ids' map's law, `torch_ops.id_law`); margin p / level, `ERROR_RATE` split over the inputs tested.
    An id the map never reaches fails outright. Where even one id throughout would not reach p below the level, the
    sample cannot reject: unmeasured. The ids are the law itself: read only where they are declared data.
    Power grows with the ids pooled: ids uniform over 64 of 4096 (a 64x skew) confirmed 3 of 20 times on 12 ids
    (batch 1, 4 positions, 3 seeds)."""
    from .torch_ops import ENCODINGS, id_law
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
                    law = None if t.ids is None else id_law(t, model.dim_size).numpy()
                    batches = pooled.setdefault(t.name, (size, law, []))[2]
                    if not _repeats(ids, batches):
                        batches.append(ids)
    tested = {op.output.name: {op.inputs[i].name for i in reads[op]} for op in ops if op.output.name not in unmeasured}
    inputs = set().union(*tested.values())
    level = ERROR_RATE / max(len(inputs), 1)
    p, unreachable = {}, {}
    for t in inputs:
        (size, law, batches), ids = pooled[t], np.concatenate(pooled[t][2])
        if law is not None and not law[ids].all():
            p[t] = 0.0                                  # an id the map never reaches: refuted, whatever the power
            continue
        p[t] = collision_p_value(ids, size, law)
        one = np.full_like(ids, 0 if law is None else int(law.argmax()))
        if (least := collision_p_value(one, size, law)) >= level:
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


def _unit_cotangents(grad: torch.Tensor, axes: tuple[int, tuple[int, ...]], example: int) -> Iterator[torch.Tensor]:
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


def coherence_p_values(grams: Sequence, draws: int = NULL_DRAWS) -> tuple[float, float]:
    """The (aligned, cancelling) one-sided p-values (`_p_values`) of the pooled coherence sum_b 1' G_b 1 / sum_b tr G_b
    of per-example Gram matrices ``grams`` under independent sign flips of every unit, the randomisation null of
    independent sign-symmetric contributions (the trace is invariant): aligned units raise it, cancelling ones lower
    it."""
    grams = [np.asarray(g, dtype=np.float64) for g in grams]

    def draw(rng, n) -> np.ndarray:
        return sum(((signs := rng.choice((-1.0, 1.0), (n, len(g)))) @ g * signs).sum(-1) for g in grams)
    return _p_values(sum(g.sum() for g in grams), draw, sum(len(g) for g in grams), draws)


def use_sum_noncancellation(model: ShippedModel | UserModule, *, seeds: int = 3,
                            first_seed: int = 0) -> CheckReading:
    """`assumptions.USE_SUM_NONCANCELLATION` checked at init: per parameter stating it, its gradient split per example
    into its units' contributions (`_use_grams`), pooled over the examples of the seeds whose data differ, against
    independent sign-symmetric units (`coherence_p_values`); margin level / p, `ERROR_RATE` split over the parameters
    read. Units cancelling beyond that null (its lower tail below the level) refute, margin p / level; where neither
    tail rejects it the alignment is not shown at these seeds (partial): a coherent part below the test's power reads
    the same. The contributions' law is the data's and the loss's (random targets cancel): read only where inputs and
    targets are declared data and the loss is the user's (`model.surrogate`). A parameter with one unit per example
    sums nothing at the base build: unmeasured."""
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
    margins, partial, failures = {}, {}, {}
    for name in read:
        sample = f"{len(grams[name])} examples of {len(pooled)} seeds with distinct data"
        p, low = coherence_p_values(grams[name], draws)
        if low < level:
            margins[name] = (low / level,)
            failures[name] = f"the uses cancel on {sample}: p = {low:.3g} below the level {level:.3g}"
            continue
        margins[name] = (max(level / p, 1.0),)
        if p > level:
            partial[name] = f"alignment not shown on {sample}: p = {p:.3g} above the level {level:.3g}"
    return CheckReading(margins, unmeasured, partial, failures)


use_sum_noncancellation.checks = CHECKS[use_sum_noncancellation.__name__]


def states_first_step_alignment(r) -> bool:
    """Whether parameter result ``r``'s own change at the first step reads `FIRST_STEP_ALIGNMENT`: a stepped matrix of
    aligned or sign structure whose fan-in grows."""
    return (r.mu is not None and r.param.is_matrix and r.structure in (Structure.ALIGNED, Structure.SIGN)
            and growing(r.geometry.read_fan_in))


def _row_overlap(values, members: int, features: int) -> float | str:
    """`FIRST_STEP_ALIGNMENT`'s nu over the rows of ``values`` (each value's trailing entries ``members`` blocks of
    ``features`` per row, its leading ones the rows; the largest over the blocks, each its own update), or why there is
    none: the rows' overlaps less their mean (a mean the rows share acts coherently, LLN), squared and summed, over
    their own squared norms."""
    rows = []
    for x in values:
        if not x.is_floating_point() or not any(math.prod(x.shape[k:]) == members * features for k in range(x.dim())):
            return f"an executed input of shape {tuple(x.shape)} has no trailing {members} x {features} entries"
        rows.append(x.detach().reshape(-1, members, features).double())
    found = []
    for x in torch.cat(rows).unbind(1):
        norms = x.pow(2).sum(dim=1)
        own, pairs = norms.pow(2).sum(), len(x) * (len(x) - 1)
        if own == 0:
            return "no executed row is nonzero"
        gram = x.T @ x if len(x) > features else x @ x.T        # equal squared Frobenius norms
        mean = (x.sum(dim=0).pow(2).sum() - norms.sum()) / max(pairs, 1)
        found.append(((gram.pow(2).sum() - own - pairs * mean ** 2) / own).item())
    return max(found)


def _alignment_overlaps(graph, name: str, inputs: Callable, size: Callable) -> tuple[float, ...] | str:
    """Per stored copy of class ``name`` (each execution of an untied block parameter, else one), the largest nu over
    the rows its first update is built from, per block its uses read (`_row_overlap`: the uses reading one block, as a
    transposed read does not, pooled); or why there is none. ``inputs``: op -> its input's executions; ``size``: dim ->
    its executed size."""
    by_block: dict[tuple, list] = {}
    for op in param_uses(graph, name):
        primitive = of(op)
        if not primitive.applies_matrix(op) or len(op.inputs) != 1:
            return f"its use {op.output.name} is not a single-input matrix use: its rows are not read"
        try:
            executed = inputs(op)
        except (KeyError, UnsupportedMeasurementError) as error:
            return f"its use {op.output.name}'s input is not recorded: {error}"
        if further_uses(op) is None:        # a window: its rows are the primitive's (`Primitive.first_step_rows`)
            executed = [primitive.first_step_rows(op, x, size) for x in executed]
            if reason := next((rows for rows in executed if isinstance(rows, str)), None):
                return reason
            by_block.setdefault((("window",), *executed[0].shape[1:]), []).append(executed)
            continue
        roles = list(zip(op.param.shape, primitive.param_roles(op)))
        contracted = [dim for dim, role in roles if role == "in"]
        x = op.inputs[0]
        # members the input does not carry read the same rows; further uses (other dims) are rows
        members = [dim for dim, role in roles if role == "diag" and dim in x.dims]
        read = len(contracted) + len(members)
        if Counter(x.dims[len(x.dims) - read:]) != Counter(contracted + members) \
                or Counter(x.dims[len(x.dims) - len(contracted):]) != Counter(contracted):
            return (f"its use {op.output.name} does not contract its input's trailing dims, members before them: its "
                    "rows are not read")
        # a block: the stored axes the use contracts (a transposed read contracts the other side)
        block = tuple(i for i, (_, role) in enumerate(roles) if role == "in")
        by_block.setdefault((block, math.prod(map(size, members)), math.prod(map(size, contracted))), []).append(
            executed)
    if not by_block:
        return "no use reads it"
    # each block is its own update: the largest nu over them (overlaps across blocks are not modelled)
    found = []
    for (_, members, features), executed in by_block.items():
        if graph.params[name].depth_tied or all(len(xs) == 1 for xs in executed):
            copies = [[x for xs in executed for x in xs]]
        elif len({len(xs) for xs in executed}) == 1:
            copies = [list(xs) for xs in zip(*executed)]
        else:
            return f"its uses record different executions {[len(xs) for xs in executed]}: its copies are not matched"
        nus = [_row_overlap(rows, members, features) for rows in copies]
        if reason := next((nu for nu in nus if isinstance(nu, str)), None):
            return reason
        found.append(nus)
    if len({len(nus) for nus in found}) != 1:
        return f"its blocks record different copies {[len(nus) for nus in found]}: its copies are not matched"
    return tuple(map(max, zip(*found)))


def _alignment_verdict(nus: tuple[tuple[float, ...], ...], x, level: float,
                       allowance: float) -> tuple[float | None, str | None]:
    """`FIRST_STEP_ALIGNMENT` on a class's executed first steps (``nus``: per ratio its seeds' largest nu over its
    copies, ``x`` the log ratios): the overlaps scale the action by sqrt(1 + nu) over its own terms', and their exponent
    along the axis (the seeds' slope, `fit`) must lie within ``allowance``. (Its margin, at least 1 where the reading
    excludes a shift beyond the allowance at ``level``, below 1 where it is beyond (`Check.failure`); None, with why,
    where the seeds decide neither: the seeds needed, as `Check.seeds_needed`.)"""
    f = fit(np.array(x), [[1 + nu for nu in found] for found in nus], 2, varying=False)
    if not (math.isfinite(f.slope) and math.isfinite(f.se)):
        return None, f"its rows' overlaps give a non-finite slope {f.slope} (se {f.se}): unread"
    check = Check("overlap", "", 0.0, f.slope, f.se, len(nus[0]), share=f.share)
    shift, k = abs(f.slope), check.margin(level)
    if shift + k <= allowance:
        return allowance / (shift + k) if shift + k else math.inf, None
    if check.failure(allowance, level) is not None:
        return allowance / (shift - k), (
            f"its own change reads `{FIRST_STEP_ALIGNMENT.name}`, refuted on the executed first steps: its rows' "
            f"overlaps (nu up to {max(map(max, nus)):.2f}) move its action by {f.slope:+.2f} (se {f.se:.3f}) along the "
            "axis, beyond the allowance")
    decides = "no seed count decides it"
    if shift != allowance:
        try:    # None: k equals the gap, the failure's strict edge
            needed = check.seeds_needed(abs(shift - allowance), level)
            decides = f"needs ~{needed} seeds" if needed else f"needs more than {check.seeds} seeds"
        except ValueError as error:     # a gap too small for any representable count: reported
            decides = f"{decides}: {error}"
    return None, (f"its rows' overlaps move its action by {f.slope:+.2f} (se {f.se:.3f}), within {k:.2f} of the "
                  f"allowance {allowance}: {decides}")


def aligned_rows(checks: list, executed: Executed, level: float, allowance: float) -> tuple[list, CheckReading]:
    """``checks`` with each own row of a class stating `FIRST_STEP_ALIGNMENT` (`Executed.alignment`), not already
    undetermined, undetermined where its executed first steps refute it at the gate's ``level`` and ``allowance``
    (`_alignment_verdict`; `Check.refuted`, so `gate` fails it) or do not decide it (a use not read, one seed, too few
    seeds), naming it; and the reading (a row undetermined already, e.g. crossed, unmeasured with its reason: the
    premise is not read there, so the reading is not `CheckReading.confirmed` on a model with a crossing)."""
    closed = {c.name: c.undetermined for c in checks if isinstance(c, Check) and c.quantity == "own" and c.undetermined}
    margins, failures = {}, {}
    unmeasured = {name: f"its own row is undetermined already: {why}" for name, why in closed.items()
                  if name in executed.alignment}
    for name, nus in executed.alignment.items():
        if name in closed:
            continue
        if isinstance(nus, str):
            unmeasured[name] = nus
        elif len(nus[0]) < 2:
            unmeasured[name] = "one seed gives its overlaps' slope no margin"
        else:
            margin, why = _alignment_verdict(nus, executed.x, level, allowance)
            if margin is None:
                unmeasured[name] = why
                continue
            margins[name] = (margin,)
            if why:
                failures[name] = why
    unread = {name: f"its own change reads `{FIRST_STEP_ALIGNMENT.name}`, undecided on its first steps: {why}"
              for name, why in unmeasured.items() if name not in closed}
    out = [replace(c, engine=math.nan, undetermined=failures.get(c.name) or unread[c.name],
                   refuted=failures.get(c.name))
           if isinstance(c, Check) and c.quantity == "own" and c.name not in closed
           and (c.name in failures or c.name in unread) else c for c in checks]
    return out, CheckReading(margins, unmeasured, failures=failures)


def first_step_alignment(model: ShippedModel | UserModule, *, seeds: int = 3, first_seed: int = 0) -> CheckReading:
    """`assumptions.FIRST_STEP_ALIGNMENT` at the base build: per class stating it (`states_first_step_alignment`), each
    seed's and stored copy's nu over the rows its first update is built from (`_alignment_overlaps`), margin 1 / nu.
    Where the overlaps lead (nu >= 1) one build cannot read how they scale along an axis, which `module_conformance`
    reads (`_alignment_verdict`): partial, not refuted. Its inputs' law decides nu: read where the inputs are declared
    data (`undeclared`)."""
    d = model.derivation
    stating = sorted(name for name, r in d.params.items() if states_first_step_alignment(r))
    ops = {name: param_uses(d.graph, name) for name in stating}
    unmeasured = {name: why for name in stating if (why := next(filter(None, map(model.undeclared, ops[name])), None))}
    nus: dict[str, list[float]] = {name: [] for name in stating}
    for seed in range(first_seed, first_seed + seeds) if len(unmeasured) < len(stating) else ():
        found = model.executions([op for name in stating for op in ops[name]], seed)

        def inputs(op) -> list[torch.Tensor]:
            if isinstance(executions := found[op], str):
                raise UnsupportedMeasurementError(executions)
            return [xs[0] for xs, _, _ in executions]
        # the executor's layout ends in each input's dims (`_executed`)
        sizes = {dim: n for op, executions in found.items() if not isinstance(executions, str)
                 for xs, _, _ in executions[:1] for dim, n in zip(op.inputs[0].dims, xs[0].shape[-len(op.inputs[0].dims):])}
        for name in stating:
            if name in unmeasured:
                continue
            reading = _alignment_overlaps(d.graph, name, inputs, sizes.__getitem__)
            if isinstance(reading, str):
                unmeasured[name] = reading
            else:
                nus[name] += reading
    partial = {name: (f"its rows' overlaps lead at the base build (nu up to {max(found):.2f}): how they scale along an "
                      "axis decides it (`module_conformance`)") for name, found in nus.items() if found and max(found) >= 1}
    return CheckReading({name: tuple(1.0 if nu >= 1 else 1 / nu if nu else math.inf for nu in found)
                         for name, found in nus.items() if found},
                        unmeasured, partial)


first_step_alignment.checks = CHECKS[first_step_alignment.__name__]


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
    each, of its recorded extent at the shape (`Context.input_extents`), else ``T``; computed ids uniform over their
    tokens' map (`graph.IdMap`)."""
    from .torch_ops import ENCODINGS, input_ids, token_range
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
            size_of = partial(shape.dim_size, graph)
            tokens = (torch.randint(0, token_range(t, size_of), (batch, positions)) if p is None else
                      torch.multinomial(p, batch * positions, True).view(batch, positions))
            ids = input_ids(t, tokens, size_of)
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
                      init_law: InitLaw | str = InitLaw.GAUSSIAN) -> tuple:
    """The shipped model (`GraphModel`, float64) at one shape, seeded, and a random batch from ``data``'s laws."""
    d = derivation or derive_for(graph, optimizer, init_independent_of=init_independent_of)
    # A sampled extent is the reference only where its count is unscaled.
    base_seq = seq if all(ratios.get(axis, 1) == 1 for axis in graph.seq.axes) else None
    base_batch = batch if all(ratios.get(axis, 1) == 1 for axis in graph.batch.axes) else None
    shape = Shape(base, _ratios_of(ratios), base_depth or {}, base_seq=base_seq, base_batch=base_batch)
    torch.default_generator.manual_seed(int(seed))     # see `measure_signals_batched`
    model = GraphModel(graph, d, _unrefused(parameterize(d, optimizer)), shape, init_law=init_law).double()
    return model, draw_inputs(model, batch, seq, data)


def _record_pass(graph, model, inputs, *, batch: int, seq: int, data) -> tuple:
    """One recorded forward and backward pass on random targets (``data``'s laws; the mean loss, `mean_loss`):
    (logits, recording, loss input), the recording holding every activation with its gradient."""
    (logits,), rec = model(None, record=True, retain_grad=True, inputs=inputs)
    (t_out,) = graph.loss_inputs
    mean_loss(graph, [logits], draw_targets(graph, data, logits, batch, seq), batch, model.shape.ratios).backward()
    return logits, rec, t_out


def _backward_pass(graph, optimizer, base: dict, ratios: Mapping, *, batch: int, seq: int, seed: int,
                   base_depth: dict | None, data, derivation: Derivation | None, init_independent_of,
                   init_law: InitLaw | str = InitLaw.GAUSSIAN) -> tuple:
    """`_model_and_inputs` and one `_record_pass`: (model, inputs, logits, recording, loss input)."""
    model, inputs = _model_and_inputs(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                      base_depth=base_depth, data=data, derivation=derivation,
                                      init_independent_of=init_independent_of, init_law=init_law)
    return (model, inputs, *_record_pass(graph, model, inputs, batch=batch, seq=seq, data=data))


def draw_targets(graph, data, logits: torch.Tensor, batch: int, seq: int) -> torch.Tensor | None:
    """Random targets for the loss input's law (`objectives.law`): (batch, seq) classes from ``data.targets`` (uniform
    over the logits' last dim by default) for a cross-entropy, real ones of the logits' shape and ``data``'s declared
    RMS for a squared error, none for the value; a supplied law's are not drawn."""
    (t,) = graph.loss_inputs
    law = objective_law(graph, t)
    if law == "mse":
        if data is None:
            raise ValueError("a squared error reads its targets' law: pass a DataLaw(gaussian_target_rms=...)")
        data.mse_targets()
        return torch.randn(logits.shape, dtype=logits.dtype) * data.gaussian_target_rms
    if law == "value":
        return None
    if law != "cross_entropy":
        raise UnsupportedMeasurementError(f"{t.name}: a supplied cotangent law's targets are not drawn")
    if data is None or data.targets is None:
        return torch.randint(0, logits.shape[-1], (batch, seq))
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
    measured, _, logits, rec, _ = _backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seeds[0],
                                             base_depth=base_depth, data=data, derivation=d,
                                             init_independent_of=init_independent_of)
    signals = [(name, layer, x.shape) for name, values in rec.items() for layer, x in enumerate(values)
               if x.grad is not None and x.dim() == 2 + len(graph.tensors[name].dims)]
    model = GraphModel(graph, d, _unrefused(parameterize(d, optimizer)), measured.shape)
    drawn = []
    for seed in seeds:                              # `_backward_pass`'s draws, in its order
        torch.default_generator.manual_seed(int(seed))    # the CPU's alone: a caller's CUDA draws stay as they are
        params = model.initial_params()
        inputs = draw_inputs(model, batch, seq, data)
        drawn.append((params, inputs, draw_targets(graph, data, logits, batch, seq)))
    model.double()
    params = {f"params.{key.replace('.', _Params.DOT)}": torch.stack([p[key] for p, _, _ in drawn]).detach().double()
              for key in drawn[0][0]}
    inputs = {name: torch.stack([x[name] for _, x, _ in drawn]) for name in drawn[0][1]}
    # the value's law reads no targets: a stand-in batched alike
    targets = torch.stack([torch.zeros(()) if t is None else t for _, _, t in drawn])
    probes = {(name, layer): torch.zeros(len(drawn), *shape, dtype=torch.float64) for name, layer, shape in signals}

    def loss(params, inputs, targets, probes) -> torch.Tensor:
        model.probes = probes
        (logits,), _ = torch.func.functional_call(model, params, (None,), {"inputs": inputs})
        return mean_loss(graph, [logits], targets, batch, model.shape.ratios)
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
                    init_independent_of=("depth",)) -> SpectralProbe:
    """The probe of `assumptions.SpectralProbe`: one forward and backward pass of the shipped model (`GraphModel`,
    float64, the loss of `measure_first_step`), recording for every tensor with a position axis the eigenvalues of the
    second-moment matrix of its feature vectors over the batch's uses (activations, and loss gradients with respect to
    them), for the tensors with at most as many features as the batch has uses."""
    _, _, _, rec, _ = _backward_pass(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=seed,
                                        base_depth=base_depth, data=data, derivation=derivation,
                                        init_independent_of=init_independent_of)

    def eigenvalues(x) -> np.ndarray | None:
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

    def step(active) -> tuple:
        saved = {key: p.detach().clone() for key, p in keys.items()}
        pgroups = _measuring_param_groups(model, eta, base_eps, optimizer=optimizer, base_betas=base_betas)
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
