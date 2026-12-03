"""The fuzzer's mismatch gate: per-seed exponent slopes of an executed graph, judged against a calibrated null.

`slopes` runs `validate.measure` per block of seeds (every step in one run), keeps each quantity's per-seed values at
every ratio and the engine's slope over them (`validate._checks`); a quantity `_checks` cannot compare, or that has no
derived exponent over the ratios (a crossover), is kept with its reason.

Null: the engine's exponent is the asymptotic slope; errors are seed noise and finite-size bias. The statistic is each
seed's slope over every ratio (`validate.seed_slopes`, over `validate.Executed`'s abscissa, among the seeds of a look)
minus the engine's (`estimates`), paired within the seed (one model and batch per seed and ratio), its seed mean judged
with a Student-t interval (`validate.seed_df`). Finite-size bias: the ratios cover at least `SPAN` (`extended`), where a
bias decaying with size weighs little in the slope; where crossovers reach a row, X is measured from the range their
dropped terms can move its slope by on the gate's grid (`_shift`; none derived: unresolved on that side); the band
absorbs the rest. Verdicts (h the half-width; |X| is X's size beyond that range on the side a derived bound closes,
`SlopeStat.closed`): mismatch (|X| - h > tolerance, or an unpredicted zero RMS), diverged (non-finite or negative RMS;
a fire like mismatch), agree (|X| + h <= tolerance), unresolved (straddles the band's edge, or beyond an underived
range), unobservable (no slope).

Sequential seeds: a run is measured in seed blocks up to `LOOKS` (cumulative counts) and stops at the first look at
which no quantity is unresolved; a quantity's verdict is the one of its first resolving look. Error accounting:
Bonferroni over the run's quantities and over every look of the fixed maximum `LOOKS` (level
``alpha / (quantities x looks)`` at each), so seed noise fires a run whose paired quantities' deviations are all inside
the band with probability at most ``alpha`` whatever the stopping. A pooled quantity's (`SlopeStat.varying`) tails run
above its level (`validate.POOLED_TAILS`): its verdict is flagged ``calibrated=False`` and the bound does not cover it;
the band is selected on run excesses that include pooled quantities.
The tolerance band is the empirical (1 - alpha) quantile of run excesses (the least band at which the sequential
procedure does not fire, `excess`) on the calibration half of the conformance cases (`split`, `calibrate`): a heuristic
never chosen by hand, its false-positive rate reported with a Clopper-Pearson interval (`rates`) and measured on the
held-out half (tests/test_fuzz_gate.py). The null is a conformance case passing the repo's tests, not a random graph; a
verdict on an axis outside the calibration runs is flagged ``calibrated=False``.
"""
from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import pairwise

import numpy as np
import torch
from scipy.stats import beta, binom
from scipy.stats import t as student

from tensor_engine import crossover, validate
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.checks import Fired, Passed
from tensor_engine.primitives import conformance_cases
from tensor_engine.solve import derive_for

from .graphs import OPTIMIZERS

ALPHA = 0.05            # family-wise false-positive level of one run (all quantities of one graph, optimizer, axis)
STEPS = (1, 3)          # the measured updates: forward, gradients and the change at step 1; the change at step 3
LOOKS = (8, 16, 24)     # the cumulative seed counts a run is judged at (`slopes`, `Gate.judge`)
SPAN = 16               # a conformance run's ratios span at least this (`case_runs`)
# the quantities the band is calibrated on; the per-class first-step rows (own, update) are outside its null
# (experiments/lr_power.py measures theirs)
QUANTITIES = ("forward", "grad", "param", "delta", "damped")
BAND_STEP = 0.01        # the band is an excess rounded up to this step
# held-out seeds start here: past calibration's (0..LOOKS[-1]) and the next block, which shaped the crossover reading
HELD_OUT = 2 * LOOKS[-1]
FIRES = ("mismatch", "diverged")
_MEASURE = inspect.signature(validate.measure).parameters


@dataclass(frozen=True)
class SlopeStat:
    """One quantity's measurement: per seed, its value at each ratio (``values[s][r]``, `validate.measure`'s: an RMS, a
    parameter gradient's mean square); ``x``: the log abscissa it is fitted over (`validate.Executed`); ``engine``: the
    engine's slope over the ratios (`validate._checks`). ``reason``: why there is no slope (then ``values`` is empty);
    ``failed``: the verdict that measurement failure is (`FIRES`), None if it is unobservable. ``side``: the side a
    derived bound leaves open (`validate.Check.side`; None: a point prediction); ``floor``: an upper bound's attained
    floor's slope (`validate.Check.floor`; None: none), closed from below as a point prediction's low side is.
    ``shift``: the (low, high) range the derivation's crossovers add to the slope on these ratios (`_shift`); an
    infinite end leaves that side unresolved."""
    quantity: str
    name: str
    step: int
    ratios: tuple[float, ...]
    x: tuple[float, ...]
    engine: float | None
    values: tuple[tuple[float, ...], ...]
    reason: str | None = None
    failed: str | None = None
    axis: str | None = None
    side: str | None = None
    optimizer: str | None = None
    varying: bool = False       # its seed value pools a copy count changing across the ratios (`validate.Executed`)
    shift: tuple[float, float] = (0.0, 0.0)
    floor: float | None = None

    @property
    def key(self) -> tuple[str, str, int]:
        return self.quantity, self.name, self.step

    @property
    def seeds(self) -> int:
        return len(self.values)

    @property
    def measured(self) -> float:
        """The slope over every seed (`validate.fit`)."""
        return float(np.mean(self._slopes()))

    def estimates(self, seeds: int | None = None) -> np.ndarray:
        """Per seed of the first ``seeds`` (default: all): its slope among them minus the engine's."""
        return self._slopes(seeds) - self.engine

    def share(self, seeds: int | None = None) -> float:
        """The first ``seeds``' effective share (`validate.effective_share`)."""
        return validate.effective_share(np.array(self.values[:seeds]).T, validate._POWER.get(self.quantity, 1),
                                        varying=self.varying)

    def _slopes(self, seeds: int | None = None) -> np.ndarray:
        return validate.seed_slopes(np.array(self.x), np.array(self.values[:seeds]).T,
                                    validate._POWER.get(self.quantity, 1), varying=self.varying)

    def closed(self, deviation: float) -> tuple[float, ...]:
        """A mean deviation's size beyond the crossovers' range (`shift`) on each side the exponent closes: both for a
        point prediction, above it for an upper bound (and below its `floor`), below it for a lower one; NaN where that
        side is unresolved."""
        above, below = beyond(deviation - self.shift[1]), beyond(self.shift[0] - deviation)
        floored = () if self.floor is None else (beyond(self.floor - self.engine + self.shift[0] - deviation),)
        return {None: (above, below), UPPER: (above, *floored), LOWER: (below,)}[self.side]


def beyond(size: float) -> float:
    """A size past a range's end; NaN past an infinite (unresolved) end."""
    return size if math.isfinite(size) else math.nan


def decide(sizes: Sequence[float], h: float, band: float) -> bool | None:
    """At one look: True if a side's size fires (size - h > band), False if every side agrees (size + h <= band, none
    unresolved), else None."""
    known = [v for v in sizes if not math.isnan(v)]
    if known and max(known) - h > band:
        return True
    if len(known) == len(sizes) and max(known, default=-math.inf) + h <= band:
        return False
    return None


def _clean(graph, data: dict) -> tuple[dict, dict]:
    """``data`` without the quantities `_checks` would reject as a whole (a zero or non-finite value at some ratio and
    seed that is not a structural zero at every one), and {key: (verdict, reason)} for those."""
    zero = validate._structural_zeros(graph)
    reasons = {}
    for key in data[next(iter(data))]:
        ys = [per_ratio[key] for per_ratio in data.values()]
        flat = [y for seeds in ys for y in seeds]
        if not all(math.isfinite(y) and y >= 0 for y in flat):
            reasons[key] = ("diverged", f"non-finite or negative RMS {ys}")
        elif any(y == 0 for y in flat) and not (all(y == 0 for y in flat) and zero(*key)):
            reasons[key] = ("mismatch", f"unexpected zero RMS {ys}")
    return {r: {k: v for k, v in per_ratio.items() if k not in reasons} for r, per_ratio in data.items()}, reasons


def _skipped(graph, key) -> str:
    """Why `_checks` left a measured quantity out."""
    quantity, name = key
    if validate._structural_zeros(graph)(quantity, name):
        return "structural zero the engine predicts (onset)"
    return "a zero-initialised parameter's forward: the engine reports its grown size"


@dataclass(frozen=True)
class _Block:
    """One block of seeds measured at one step: {key: per-seed values per ratio (seeds x ratios)}, {key: the engine's
    slope, its bound's open side, its crossovers' range (`_shift`) and its floor's slope}, the log abscissa, the rejected
    quantities ({key: (verdict, reason)}), the ones `_checks` left out or has no exponent for ({key: reason}), its
    checked null blocks and its rows pooling a varying copy count (`validate.Executed`)."""
    seeds: int
    values: dict
    engine: dict
    x: tuple[float, ...]
    rejected: dict
    skipped: dict
    nulls: validate.NullCheck
    varying: frozenset


def _shift(reached, ratios, x) -> tuple[float, float]:
    """The range the row's crossovers add to its slope over the gate's grid (`crossover.slope_shift`); where none is
    derived, infinite on each side they move it to: there the row is unresolved."""
    found = crossover.slope_shift(reached, ratios, x)
    if found is not None:
        return found
    directions = {r.direction for r in reached}
    return -math.inf if directions != {crossover.RAISES} else 0.0, math.inf if directions != {crossover.LOWERS} else 0.0


def _beyond_floor(check, reached) -> list:
    """The crossovers moving ``check``'s slope past its bounds: a floor at its dropped term
    (`validate.dropped_term_led`) already spans its own rule's unit-located ones."""
    if check.bound is None or check.bound.stated is not crossover.UNIT_CROSSOVER_CONSTANT:
        return list(reached)
    return [r for r in reached if not (r.crossover.unit_located
                                       and (r.crossover.tensor, r.crossover.quantity) == (check.name, "delta"))]


def _measure_blocks(graph, d, reached, optimizer, axis, ratios, seeds: range, steps, gradient_scale, measure_kwargs,
                    nulls) -> dict[int, _Block]:
    """{step: its block} of each of ``steps``, from one run (`validate.measure`); ``reached``: {step: its crossovers
    (`step_reach`)}; ``nulls``: {step: the first block's checked null blocks}, not re-measured."""
    out = {}
    for step, (_, rules, data, executed) in validate.measure(graph, optimizer, axis, ratios, **{
            **measure_kwargs, "seeds": len(seeds), "seed_offset": seeds.start, "step": tuple(steps), "derivation": d,
            "nulls": nulls}).items():
        # the own rows are read, not judged: a change row's floor tests its step on them (`validate.dropped_term_led`)
        data, rejected = _clean(graph, {r: {k: v for k, v in by_key.items() if k[0] in (*QUANTITIES, "own")}
                                        for r, by_key in data.items()})
        checks = {(c.quantity, c.name): c for c in validate._checks(graph, d, rules, axis, ratios, data,
                                                                     gradient_scale, executed, step=step,
                                                                     left_out=frozenset(rejected))}
        compared = {key for key, c in checks.items() if c.undetermined is None and key[0] in QUANTITIES}
        values = {key: tuple(zip(*(data[r][key] for r in ratios))) for key in compared}
        skipped = {key: checks[key].undetermined if key in checks else _skipped(graph, key)
                   for key in data[ratios[0]] if key[0] in QUANTITIES and key not in compared}
        judged = {key: (checks[key].engine, checks[key].side,
                        _shift(_beyond_floor(checks[key], reached[step].get(key, ())), ratios, executed.x),
                        checks[key].floor) for key in compared}
        out[step] = _Block(len(seeds), values, judged, executed.x,
                           {k: v for k, v in rejected.items() if k[0] in QUANTITIES}, skipped, executed.nulls,
                           executed.varying)
    return out


def _stats(blocks: list[_Block], step: int, ratios, axis, optimizer: str) -> list[SlopeStat]:
    """The quantities of one step over the measured blocks (step 1: all; later steps: the change only)."""
    rejected = {k: v for b in blocks for k, v in b.rejected.items()}
    skipped = {k: v for b in blocks for k, v in b.skipped.items()}
    compared = set.intersection(*(set(b.values) for b in blocks)) - rejected.keys()
    for key in set().union(*(set(b.values) for b in blocks)) - compared - rejected.keys():
        rejected[key] = (None, f"compared in only {sum(b.seeds for b in blocks if key in b.values)} of "
                               f"{sum(b.seeds for b in blocks)} seeds")
    out = []
    for key in sorted(compared | rejected.keys() | skipped.keys()):
        if step > 1 and key[0] != "delta":
            continue
        if key in compared:
            engine, side, shift, floor = blocks[0].engine[key]
            out.append(SlopeStat(*key, step, ratios, blocks[0].x, engine,
                                 tuple(v for b in blocks for v in b.values[key]), axis=axis, side=side,
                                 optimizer=optimizer, varying=key in blocks[0].varying, shift=shift, floor=floor))
        else:
            failed, reason = rejected.get(key) or (None, skipped[key])
            out.append(SlopeStat(*key, step, ratios, blocks[0].x, None, (), reason, failed, axis, optimizer=optimizer))
    return out


def judged(graph, optimizer, base: dict, base_depth: dict, **measure_kwargs) -> tuple:
    """(the graph at the measurement's counts, its derivation): what `slopes` measures and judges."""
    counted = validate.at_measurement(graph, base, base_depth,
                                      **{k: measure_kwargs.get(k, _MEASURE[k].default) for k in ("batch", "seq")})
    options = {k: measure_kwargs[k] for k in ("assumptions",) if k in measure_kwargs}
    return counted, derive_for(counted, optimizer, init_independent_of=measure_kwargs.get(
        "init_independent_of", _MEASURE["init_independent_of"].default), **options)


def step_reach(d, optimizer, axis: str, step: int) -> dict:
    """The crossovers moving each row compared at ``step`` (`Derivation.crossover_reach`) of the reading `_checks`
    compares it with: step 1's at its step-1 updates (`validate.first_step_reading`; none where that reading refuses,
    as `_checks` then compares no change row), a later step's the trained held one."""
    if step == 1:
        try:
            return validate.first_step_reading(d, optimizer)[1].crossover_reach(axis)
        except validate.UNSOLVED:
            return {}
    return validate.held_reading(d).crossover_reach(axis)


def slopes(graph_factory: Callable, optimizer, axis: str, *, ratios: Sequence[float], looks: Sequence[int] = LOOKS,
           gate: Gate | None = None, steps: Sequence[int] = STEPS, base: dict | None = None,
           base_depth: dict | None = None, gradient_scale="training", seed_offset: int = 0,
           **measure_kwargs) -> list[SlopeStat]:
    """Every quantity of every step of ``steps`` at seeds ``seed_offset`` onwards, measured in blocks up to each of
    ``looks``; with a ``gate``, stopped at the first look where it leaves no quantity pending (`Gate.pending`). The
    graph is derived and run at the measurement's counts, as `validate.measure` does without a derivation."""
    if len(ratios) < 3:
        raise ValueError("slopes need at least three ratios")
    ratios = tuple(ratios)
    base, base_depth = base or {}, base_depth or {}
    graph, d = judged(graph_factory(), optimizer, base, base_depth, **measure_kwargs)
    reached = {step: step_reach(d, optimizer, axis, step) for step in steps}
    measure_kwargs = {**measure_kwargs, "base": base, "base_depth": base_depth}
    measured: dict[int, list[_Block]] = {step: [] for step in steps}
    for lo, hi in pairwise((0, *looks)):
        nulls = {step: blocks[0].nulls for step, blocks in measured.items() if blocks}
        for step, block in _measure_blocks(graph, d, reached, optimizer, axis, ratios,
                                           range(seed_offset + lo, seed_offset + hi), steps, gradient_scale,
                                           measure_kwargs, nulls).items():
            measured[step].append(block)
        stats = [s for step in steps for s in _stats(measured[step], step, ratios, axis, optimizer.name)]
        if gate is not None and not gate.pending(stats):
            break
    return stats


ROUNDOFF_SEEDS = 2       # the seeds of the float64 re-measurement (`rounded`)
# A float32 rounding error shrinks by eps64 / eps32 = 2^-29 in float64 while a value moves only by seed noise: the
# floor is their geometric middle, on an RMS (a mean square's is its square).
ROUNDOFF = math.sqrt(torch.finfo(torch.float64).eps / torch.finfo(torch.float32).eps)


def rounded(stats: list[SlopeStat], graph_factory: Callable, optimizer, axis: str, *, ratios: Sequence[float],
            seed_offset: int = 0, steps: Sequence[int] = STEPS, base: dict | None = None,
            base_depth: dict | None = None, **measure_kwargs) -> list[SlopeStat]:
    """``stats`` (of `slopes` at the same arguments) with every quantity that is float32 rounding of an exact zero
    made unobservable: at some ratio, its seed mean over the first `ROUNDOFF_SEEDS` seeds, re-measured in float64, is
    below `ROUNDOFF` (to the quantity's power) times the float32 one."""
    base, base_depth = base or {}, base_depth or {}
    graph, d = judged(graph_factory(), optimizer, base, base_depth, **measure_kwargs)
    wide = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        measured = validate.measure(graph, optimizer, axis, tuple(ratios), **{
            **measure_kwargs, "base": base, "base_depth": base_depth, "seeds": ROUNDOFF_SEEDS,
            "seed_offset": seed_offset, "step": tuple(steps), "derivation": d})
        exact = {step: data for step, (_, _, data, _) in measured.items()}
    finally:
        torch.set_default_dtype(wide)

    return [replace(s, values=(), engine=None, side=None, reason=why)
            if s.reason is None and (why := floored(s, exact[s.step])) else s for s in stats]


def floored(s: SlopeStat, exact: dict) -> str | None:
    """Why ``s`` is float32 rounding of an exact zero (`rounded`; ``exact``: its float64 re-measurement, {ratio: {key:
    per-seed values}}), or None."""
    power = validate._POWER.get(s.quantity, 1)
    for i, ratio in enumerate(s.ratios):
        low = float(np.mean(exact[ratio][s.quantity, s.name]))
        high = float(np.mean([v[i] for v in s.values[:ROUNDOFF_SEEDS]]))
        if low < ROUNDOFF ** power * high:
            return f"float32 rounding of an exact zero: {high:.1e} in float32, {low:.1e} in float64 at ratio {ratio}"
    return None


@dataclass(frozen=True)
class Verdict:
    quantity: str
    name: str
    step: int
    verdict: str
    engine: float | None
    measured: float | None      # the seeds' slope (`SlopeStat.measured`)
    deviation: float | None     # mean X at the deciding look
    half_width: float | None    # its Student-t half-width at the per-quantity, per-look level
    tolerance: float
    reason: str | None = None
    calibrated: bool = True     # its axis and optimizer are ones the band was calibrated on, and it reads paired
    seeds: int | None = None    # the seeds of the deciding (or last available) look
    side: str | None = None     # a derived bound's open side (`SlopeStat.side`)

    def __str__(self) -> str:
        flag = ("" if self.side is None else f" [{self.side} bound]") + ("" if self.calibrated else
                                                                         " [uncalibrated: axis, optimizer or pooled]")
        if self.reason is not None:
            return f"{self.verdict:12s} {self.quantity:7s} {self.name:16s} step {self.step}: {self.reason}{flag}"
        return (f"{self.verdict:12s} {self.quantity:7s} {self.name:16s} step {self.step} engine {self.engine:+.2f} "
                f"measured {self.measured:+.2f} X {self.deviation:+.2f} +- {self.half_width:.2f} "
                f"(band {self.tolerance:.2f}, {self.seeds} seeds){flag}")


def _looks(s: SlopeStat, looks: Sequence[int]) -> list[tuple[int, np.ndarray, float]]:
    """(seeds, the per-seed X among the first that many seeds, their share) for every look the quantity has the seeds
    for."""
    usable = [n for n in looks if n <= s.seeds]
    if not usable:
        raise ValueError(f"{s.quantity} {s.name}: {s.seeds} seeds, below the first look {looks[0]}")
    return [(n, s.estimates(n), s.share(n)) for n in usable]


@dataclass(frozen=True)
class Gate:
    """The level ``alpha`` (family-wise per run: Bonferroni over its quantities and over ``looks``), the tolerance
    band, the axes and optimizers it was calibrated on and where it came from."""
    tolerance: float
    alpha: float = ALPHA
    provenance: str = "uncalibrated"
    axes: frozenset[str] = field(default_factory=frozenset)
    looks: tuple[int, ...] = LOOKS
    optimizers: frozenset[str] = field(default_factory=frozenset)

    def judge(self, stats: Iterable[SlopeStat]) -> list[Verdict]:
        stats = list(stats)
        level = _level(self.alpha, sum(s.reason is None for s in stats), self.looks)
        return [self._one(s, level) for s in stats]

    def pending(self, stats: Iterable[SlopeStat]) -> Fired:
        """Whether a quantity is unresolved at a look before the last."""
        return any(v.verdict == "unresolved" and v.seeds < self.looks[-1] for v in self.judge(stats))

    def calibrated(self, s: SlopeStat) -> Passed:
        return s.axis in self.axes and s.optimizer in self.optimizers and not s.varying

    def _one(self, s: SlopeStat, level: float) -> Verdict:
        calibrated = self.calibrated(s)
        if s.reason is not None:
            return Verdict(s.quantity, s.name, s.step, s.failed or "unobservable", None, None, None, None,
                           self.tolerance, s.reason, calibrated)
        for n, x, share in _looks(s, self.looks):
            dev, h = float(np.mean(x)), half_width(x, level, share)
            verdict = {True: "mismatch", False: "agree", None: "unresolved"}[decide(s.closed(dev), h, self.tolerance)]
            if verdict != "unresolved":
                break
        return Verdict(s.quantity, s.name, s.step, verdict, s.engine, s.measured, dev, h, self.tolerance,
                       calibrated=calibrated, seeds=n, side=s.side)


def _level(alpha: float, tests: int, looks: Sequence[int]) -> float:
    """The per-quantity, per-look level: Bonferroni over a run's ``tests`` quantities and its looks."""
    return alpha / (max(tests, 1) * len(looks))


def half_width(x: np.ndarray, level: float, share: float = 1.0) -> float:
    """Two-sided Student-t half-width of the mean of ``x`` at ``level``, on `validate.seed_df` df."""
    if len(x) < 2:
        raise ValueError("a seed interval needs at least two seeds")
    return _quantile(level, validate.seed_df(share, len(x))) * float(np.std(x, ddof=1)) / math.sqrt(len(x))


@cache
def _quantile(level: float, df: float) -> float:
    return float(student.ppf(1 - level / 2, df))


def excess(stats: Iterable[SlopeStat], alpha: float = ALPHA, looks: Sequence[int] = LOOKS,
           closed: Callable[[SlopeStat, float], tuple[float, ...]] = SlopeStat.closed) -> float:
    """The least band at which the sequential procedure (`decide`) fires no quantity of the run, infinite if a
    measurement failed; ``closed`` gives a mean deviation's sizes on the sides that can fire (NaN: unresolved). A
    quantity fires at band b iff some look k has max(known sizes) - h_k > b and no earlier look agreed (every size known
    and max + h_j <= b), so its excess is max_k min(fire_k, min_{j<k} agree_j)."""
    stats = list(stats)
    if any(s.failed is not None for s in stats):
        return math.inf
    stats = [s for s in stats if s.reason is None]
    level = _level(alpha, len(stats), looks)
    out = -math.inf
    for s in stats:
        agreed = math.inf
        for _, x, share in _looks(s, looks):
            sizes, h = closed(s, float(np.mean(x))), half_width(x, level, share)
            known = [v for v in sizes if not math.isnan(v)]
            out = max(out, min(max(known, default=-math.inf) - h, agreed))
            if len(known) == len(sizes):
                agreed = min(agreed, max(known, default=-math.inf) + h)
    return out


def select_band(excesses: Iterable[float], alpha: float = ALPHA) -> float:
    """The smallest band at which at most a fraction ``alpha`` of the runs fires: the ceil((1 - alpha) n)-th smallest
    excess, rounded up to `BAND_STEP` (rounded to 1e-9 steps first, so an excess on a step stays there)."""
    excesses = sorted(excesses)
    selected = excesses[math.ceil((1 - alpha) * len(excesses)) - 1]
    if not math.isfinite(selected):
        raise ValueError(f"no finite band: the {1 - alpha:.0%} quantile run has a failed measurement")
    return math.ceil(round(max(selected, 0.0) / BAND_STEP, 9)) * BAND_STEP


def calibrate(runs: dict[str, list[SlopeStat]], alpha: float = ALPHA, looks: Sequence[int] = LOOKS,
              closed: Callable[[SlopeStat, float], tuple[float, ...]] = SlopeStat.closed) -> Gate:
    """The band `select_band` picks on ``runs`` ({run name: its stats at every look}), calibrated on their axes and
    optimizers."""
    band = select_band((excess(stats, alpha, looks, closed) for stats in runs.values()), alpha)
    axes, optimizers = (frozenset(getattr(s, f) for stats in runs.values() for s in stats)
                        for f in ("axis", "optimizer"))
    return Gate(band, alpha, f"selected on {len(runs)} runs: {', '.join(sorted(runs))}", axes, tuple(looks), optimizers)


def clopper_pearson(k: int, n: int, level: float = 0.05) -> tuple[float, float]:
    """Exact two-sided binomial interval of k successes in n."""
    lo = 0.0 if k == 0 else float(beta.ppf(level / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - level / 2, k + 1, n - k))
    return lo, hi


def rates(fired: Mapping[str, bool]) -> dict[str, tuple[int, int, tuple[float, float]]]:
    """{"runs": (fired, runs, Clopper-Pearson interval), "kinds": the same clustered by kind (a kind fires if any of
    its runs does)} of ``fired`` ({run name: whether it fired})."""
    kinds: dict[str, bool] = {}
    for name, f in fired.items():
        kind = name.split("/")[0]
        kinds[kind] = kinds.get(kind, False) or f
    return {label: (sum(c.values()), len(c), clopper_pearson(sum(c.values()), len(c)))
            for label, c in (("runs", fired), ("kinds", kinds))}


def admitted(runs: int, alpha: float = ALPHA, level: float = 0.9) -> int:
    """The most of ``runs`` held-out runs a test lets fire: the ``level`` quantile of Binomial(runs, alpha), so a band
    at its stated rate passes with probability at least ``level`` (at 20 runs: 2 fires, passing a band firing at 0.30
    with probability 0.035)."""
    return int(binom.ppf(level, runs, alpha))


def fires(gate: Gate, stats: Iterable[SlopeStat]) -> Fired:
    return any(v.verdict in FIRES for v in gate.judge(stats))


# `calibrate` on `calibration_runs`, re-selected by tests/test_fuzz_gate.py.
CALIBRATED = Gate(0.14, ALPHA,
                  f"calibrate() on the runs of split()[0] without a known miss at seeds 0..{LOOKS[-1] - 1}",
                  frozenset({"compression", "depth", "experts", "groups", "width"}),
                  optimizers=frozenset({"adam", "muon"}))


@dataclass(frozen=True)
class Run:
    """One conformance case along one axis under one optimizer, with its documented deviations (``expected``)."""
    kind: str
    axis: str
    optimizer: str
    graph: Callable
    kwargs: dict
    expected: frozenset
    miss: str | None = None     # the case's known engine miss along this axis (`validate.Miss`)

    @property
    def name(self) -> str:
        return f"{self.kind}/{self.axis}/{self.optimizer}"

    def trusted(self, stats: Iterable[SlopeStat]) -> list[SlopeStat]:
        """``stats`` without the case's documented deviations (along every axis, or this one)."""
        return [s for s in stats if (s.quantity, s.name) not in self.expected
                and (self.axis, s.quantity, s.name) not in self.expected]

    def trusted_slopes(self, gate: Gate | None = None) -> list[SlopeStat]:
        """With a ``gate``, measured sequentially (`slopes`); without, at every look."""
        return self.trusted(slopes(self.graph, OPTIMIZERS[self.optimizer], self.axis, gate=gate, **self.kwargs))


def extended(ratios: Sequence[float], span: float = SPAN) -> tuple[float, ...]:
    """``ratios`` extended by doublings until the last is at least ``span`` times the first."""
    ratios = tuple(ratios)
    while ratios[-1] / ratios[0] < span:
        ratios = (*ratios, 2 * ratios[-1])
    return ratios


def case_run_groups(
    cases: Mapping[str, validate.ConformanceCase], kinds: Iterable[str],
) -> Iterator[tuple[validate.ConformanceCase, list[tuple[str, str, str]]]]:
    """Conformance cases and run identities in the given kind order."""
    for kind in kinds:
        case = cases[kind]
        yield case, [(kind, axis, opt) for axis in case.axes for opt in case.optimizers]


def case_runs(kinds: Iterable[str] | None = None, seed_offset: int = 0) -> list[Run]:
    """Every (axis, optimizer) run of the primitives' conformance cases (of ``kinds``), at the case's measurement
    settings with seeds from ``seed_offset``, its ratios `extended`, its `validate.Deviation`s documented (each left
    out whole, whatever its offset, cap or `rests_on`)."""
    cases = conformance_cases()
    runs = []
    for case, identities in case_run_groups(cases, sorted(cases if kinds is None else kinds)):
        kwargs = {k: v for k, v in case.kwargs if k != "seeds"}
        ratios = extended(kwargs.pop("ratios", (1, 2, 4)))
        misses = {m.axis: m.why for m in case.misses}
        runs += [Run(kind, axis, opt, case.graph, {**kwargs, "ratios": ratios, "seed_offset": seed_offset},
                     frozenset((dev.quantity, dev.name) if dev.axis is None else (dev.axis, dev.quantity, dev.name)
                               for dev in case.deviations_for(opt)), misses.get(axis))
                 for kind, axis, opt in identities]
    return runs


def _hash(kind: str) -> bytes:
    return hashlib.sha256(kind.encode()).digest()


def null(runs: Iterable[Run]) -> list[Run]:
    """``runs`` without a known engine miss (`Run.miss`): the null every band is calibrated and tested on."""
    return [r for r in runs if r.miss is None]


def calibration_runs() -> list[Run]:
    """The calibration half's null runs (`split`): `CALIBRATED`'s."""
    return null(case_runs(split()[0]))


def split() -> tuple[list[str], list[str]]:
    """The conformance cases' kinds in a calibration half and a held-out half, stratified by axes: in each axes
    group the kind of least hash calibrates (every held-out run is on calibrated axes), every other one goes to the
    half its hash's parity names. A new kind moves no other kind, unless it takes its group's least hash."""
    cases, halves = conformance_cases(), ([], [])
    groups: dict[tuple, list[str]] = {}
    for kind in cases:
        groups.setdefault(tuple(sorted(cases[kind].axes)), []).append(kind)
    for kinds in groups.values():
        first = min(kinds, key=_hash)
        for kind in kinds:
            halves[kind != first and _hash(kind)[0] % 2].append(kind)
    return sorted(halves[0]), sorted(halves[1])
