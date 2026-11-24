"""The fuzzer's mismatch gate: per-seed exponent slopes of an executed graph, judged against a calibrated null.

`slopes` runs `validate.measure` per block of seeds and step, keeps each quantity's per-seed values at every ratio and
the engine's slope over them (`validate._checks`); a quantity `_checks` cannot compare, or that has no derived exponent
over the ratios (a crossover), is kept with its reason.

Null: the engine's exponent is the asymptotic slope; errors are seed noise and finite-size bias. The statistic is each
seed's least-squares log-RMS slope over every ratio (`validate.seed_slopes`, over `validate.Executed`'s abscissa) minus
the engine's (`estimates`), paired within the seed (one model and batch per seed and ratio), its seed mean judged with a
Student-t interval (seeds - 1 df). Finite-size bias is handled by span, not by a model of it: the ratios cover at least
`SPAN` (`extended`), where a bias decaying with size weighs little in the slope, and the band absorbs what remains;
where the derivation's crossovers give a bias its sign, only the other side is gated (`_open_side`).
Verdicts (h the half-width; |X| is X's size on the side a derived bound closes, `SlopeStat.closed`): mismatch
(|X| - h > tolerance, or an unpredicted zero RMS), diverged (non-finite or negative RMS; a fire like mismatch), agree
(|X| + h <= tolerance), unresolved (straddles the band's edge), unobservable (no slope).

Sequential seeds: a run is measured in seed blocks up to `LOOKS` (cumulative counts) and stops at the first look at
which no quantity is unresolved; a quantity's verdict is the one of its first resolving look. Error accounting:
Bonferroni over the run's quantities and over every look of the fixed maximum `LOOKS` (level
``alpha / (quantities x looks)`` at each), so seed noise fires a run whose deviations are all inside the band with
probability at most ``alpha`` whatever the stopping.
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
from tensor_engine.primitives import conformance_cases
from tensor_engine.solve import derive_for

from .graphs import OPTIMIZERS

ALPHA = 0.05            # family-wise false-positive level of one run (all quantities of one graph, optimizer, axis)
STEPS = (1, 3)          # the measured updates: forward, gradients and the change at step 1; the change at step 3
LOOKS = (8, 16, 24)     # the cumulative seed counts a run is judged at (`slopes`, `Gate.judge`)
SPAN = 16               # a conformance run's ratios span at least this (`case_runs`)
BAND_STEP = 0.01        # the band is an excess rounded up to this step
FIRES = ("mismatch", "diverged")
_MEASURE = inspect.signature(validate.measure).parameters


@dataclass(frozen=True)
class SlopeStat:
    """One quantity's measurement: per seed, its value at each ratio (``values[s][r]``, `validate.measure`'s: an RMS, a
    parameter gradient's mean square); ``x``: the log abscissa it is fitted over (`validate.Executed`); ``engine``: the
    engine's slope over the ratios (`validate._checks`). ``reason``: why there is no slope (then ``values`` is empty);
    ``failed``: the verdict that measurement failure is (`FIRES`), None if it is unobservable. ``side``: the side left
    open (`_open_side`: a derived bound's, else its crossovers'; None: a point prediction). An upper bound's attained
    floor (`Check.floor`) is not gated here, nor by `validate` on fuzzed graphs: a collapse below it agrees
    (docs/todo.md)."""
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

    @property
    def key(self) -> tuple[str, str, int]:
        return self.quantity, self.name, self.step

    @property
    def seeds(self) -> int:
        return len(self.values)

    @property
    def measured(self) -> float:
        """The seed-mean least-squares slope."""
        return float(np.mean(self._slopes()))

    def estimates(self) -> np.ndarray:
        """Per seed: the measured least-squares slope minus the engine's."""
        return self._slopes() - self.engine

    def _slopes(self) -> np.ndarray:
        return validate.seed_slopes(np.array(self.x), np.array(self.values).T, validate._POWER.get(self.quantity, 1))

    def closed(self, deviation: float) -> float:
        """A mean deviation's size on the side the engine's exponent closes: both for a point prediction, above it for
        an upper bound, below it for a lower one."""
        return abs(deviation) if self.side is None else deviation if self.side == UPPER else -deviation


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
    slope and its bound's open side}, the log abscissa, the rejected quantities ({key: (verdict, reason)}) and the ones
    `_checks` left out or has no exponent for ({key: reason})."""
    seeds: int
    values: dict
    engine: dict
    x: tuple[float, ...]
    rejected: dict
    skipped: dict


# the open side of a slope a crossover's fading term lowers / raises; BOTH: no closed side
OPEN_BY_DIRECTION = {crossover.LOWERS: UPPER, crossover.RAISES: LOWER}
BOTH = "both"


def _open_side(bound: str | None, reached) -> str | None:
    """The side a quantity's slope may leave its exponent on: its derived bound's, or the side its identity crossovers'
    fading terms move it to (`crossover.one_side`), a finite-size bias the band need not absorb; `BOTH` (unjudged) if
    they differ. A raised row's under side is open, so it cannot be confirmed under. Crossovers reach forward and change
    rows only: a gradient row keeps its bound's side."""
    moved = OPEN_BY_DIRECTION.get(crossover.one_side(reached))
    if moved is None or moved == bound:
        return bound
    return moved if bound is None else BOTH


def _measure_block(graph, d, reached, optimizer, axis, ratios, seeds: range, step, gradient_scale,
                   measure_kwargs) -> _Block:
    _, rules, data, executed = validate.measure(graph, optimizer, axis, ratios, **{
        **measure_kwargs, "seeds": len(seeds), "seed_offset": seeds.start, "step": step, "derivation": d})
    data, rejected = _clean(graph, data)
    checks = {(c.quantity, c.name): c for c in validate._checks(graph, d, rules, axis, ratios, data, gradient_scale,
                                                                 executed, step=step)}
    sides = {key: _open_side(c.side, reached.get(key, ())) for key, c in checks.items() if c.undetermined is None}
    compared = {key for key, side in sides.items() if side != BOTH}
    values = {key: tuple(zip(*(data[r][key] for r in ratios))) for key in compared}
    skipped = {key: checks[key].undetermined if key in checks else _skipped(graph, key)
               for key in data[ratios[0]] if key not in sides}
    skipped |= {key: f"open on both sides: its {checks[key].side} bound and its crossovers {reached[key]}"
                for key in sides.keys() - compared}
    return _Block(len(seeds), values, {key: (checks[key].engine, sides[key]) for key in compared}, executed.x,
                  rejected, skipped)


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
            engine, side = blocks[0].engine[key]
            out.append(SlopeStat(*key, step, ratios, blocks[0].x, engine,
                                 tuple(v for b in blocks for v in b.values[key]), axis=axis, side=side,
                                 optimizer=optimizer))
        else:
            failed, reason = rejected.get(key) or (None, skipped[key])
            out.append(SlopeStat(*key, step, ratios, blocks[0].x, None, (), reason, failed, axis, optimizer=optimizer))
    return out


def judged(graph, optimizer, base: dict, base_depth: dict, **measure_kwargs):
    """(the graph at the measurement's counts, its derivation): what `slopes` measures and judges."""
    counted = validate.at_measurement(graph, base, base_depth,
                                      **{k: measure_kwargs.get(k, _MEASURE[k].default) for k in ("batch", "seq")})
    options = {k: measure_kwargs[k] for k in ("assumptions",) if k in measure_kwargs}
    return counted, derive_for(counted, optimizer, init_independent_of=measure_kwargs.get(
        "init_independent_of", _MEASURE["init_independent_of"].default), **options)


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
    reached = validate.held_reading(d).crossover_reach(axis)     # the change rows `_checks` compares are held ones
    measure_kwargs = {**measure_kwargs, "base": base, "base_depth": base_depth}
    measured: dict[int, list[_Block]] = {step: [] for step in steps}
    for lo, hi in pairwise((0, *looks)):
        for step in steps:
            measured[step].append(_measure_block(graph, d, reached, optimizer, axis, ratios,
                                                 range(seed_offset + lo, seed_offset + hi), step, gradient_scale,
                                                 measure_kwargs))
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
    exact = {}
    try:
        for step in steps:
            _, _, exact[step], _ = validate.measure(graph, optimizer, axis, tuple(ratios), **{
                **measure_kwargs, "base": base, "base_depth": base_depth, "seeds": ROUNDOFF_SEEDS,
                "seed_offset": seed_offset, "step": step, "derivation": d})
    finally:
        torch.set_default_dtype(wide)

    def floored(s: SlopeStat) -> str | None:
        power = validate._POWER.get(s.quantity, 1)
        for i, ratio in enumerate(s.ratios):
            low = float(np.mean(exact[s.step][ratio][s.quantity, s.name]))
            high = float(np.mean([v[i] for v in s.values[:ROUNDOFF_SEEDS]]))
            if low < ROUNDOFF ** power * high:
                return (f"float32 rounding of an exact zero: {high:.1e} in float32, {low:.1e} in float64 at "
                        f"ratio {ratio}")
        return None

    return [replace(s, values=(), engine=None, side=None, reason=why)
            if s.reason is None and (why := floored(s)) else s for s in stats]


@dataclass(frozen=True)
class Verdict:
    quantity: str
    name: str
    step: int
    verdict: str
    engine: float | None
    measured: float | None      # mean least-squares slope
    deviation: float | None     # mean X at the deciding look
    half_width: float | None    # its Student-t half-width at the per-quantity, per-look level
    tolerance: float
    reason: str | None = None
    calibrated: bool = True     # the quantity's axis and optimizer are ones the band was calibrated on
    seeds: int | None = None    # the seeds of the deciding (or last available) look
    side: str | None = None     # a derived bound's open side (`SlopeStat.side`)

    def __str__(self) -> str:
        flag = ("" if self.side is None else f" [{self.side} bound]") + ("" if self.calibrated else
                                                                         " [uncalibrated axis or optimizer]")
        if self.reason is not None:
            return f"{self.verdict:12s} {self.quantity:7s} {self.name:16s} step {self.step}: {self.reason}{flag}"
        return (f"{self.verdict:12s} {self.quantity:7s} {self.name:16s} step {self.step} engine {self.engine:+.2f} "
                f"measured {self.measured:+.2f} X {self.deviation:+.2f} +- {self.half_width:.2f} "
                f"(band {self.tolerance:.2f}, {self.seeds} seeds){flag}")


def _looks(s: SlopeStat, looks: Sequence[int]) -> list[tuple[int, np.ndarray]]:
    """(seeds, the per-seed X of the first that many seeds) for every look the quantity has the seeds for."""
    x = s.estimates()
    usable = [n for n in looks if n <= len(x)]
    if not usable:
        raise ValueError(f"{s.quantity} {s.name}: {len(x)} seeds, below the first look {looks[0]}")
    return [(n, x[:n]) for n in usable]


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

    def pending(self, stats: Iterable[SlopeStat]) -> bool:
        """Whether a quantity is unresolved at a look before the last."""
        return any(v.verdict == "unresolved" and v.seeds < self.looks[-1] for v in self.judge(stats))

    def calibrated(self, s: SlopeStat) -> bool:
        return s.axis in self.axes and s.optimizer in self.optimizers

    def _one(self, s: SlopeStat, level: float) -> Verdict:
        calibrated = self.calibrated(s)
        if s.reason is not None:
            return Verdict(s.quantity, s.name, s.step, s.failed or "unobservable", None, None, None, None,
                           self.tolerance, s.reason, calibrated)
        for n, x in _looks(s, self.looks):
            dev, h = float(np.mean(x)), half_width(x, level)
            verdict = ("mismatch" if s.closed(dev) - h > self.tolerance else
                       "agree" if s.closed(dev) + h <= self.tolerance else "unresolved")
            if verdict != "unresolved":
                break
        return Verdict(s.quantity, s.name, s.step, verdict, s.engine, s.measured, dev, h, self.tolerance,
                       calibrated=calibrated, seeds=n, side=s.side)


def _level(alpha: float, tests: int, looks: Sequence[int]) -> float:
    """The per-quantity, per-look level: Bonferroni over a run's ``tests`` quantities and its looks."""
    return alpha / (max(tests, 1) * len(looks))


def half_width(x: np.ndarray, level: float) -> float:
    """Two-sided Student-t half-width of the mean of ``x`` at ``level``."""
    if len(x) < 2:
        raise ValueError("a seed interval needs at least two seeds")
    return _quantile(level, len(x) - 1) * float(np.std(x, ddof=1)) / math.sqrt(len(x))


@cache
def _quantile(level: float, df: int) -> float:
    return float(student.ppf(1 - level / 2, df))


def excess(stats: Iterable[SlopeStat], alpha: float = ALPHA, looks: Sequence[int] = LOOKS,
           closed: Callable[[SlopeStat, float], float] = SlopeStat.closed) -> float:
    """The least band at which the sequential procedure fires no quantity of the run, infinite if a measurement
    failed; ``closed`` is a mean deviation's size on the side that fires (-inf: it cannot). A quantity fires at band b
    iff some look k has closed(X_k) - h_k > b and no earlier look agreed (closed(X_j) + h_j <= b), so its excess is
    max_k min(closed(X_k) - h_k, min_{j<k} closed(X_j) + h_j)."""
    stats = list(stats)
    if any(s.failed is not None for s in stats):
        return math.inf
    stats = [s for s in stats if s.reason is None]
    level = _level(alpha, len(stats), looks)
    out = -math.inf
    for s in stats:
        agreed = math.inf
        for _, x in _looks(s, looks):
            dev, h = closed(s, float(np.mean(x))), half_width(x, level)
            out = max(out, min(dev - h, agreed))
            agreed = min(agreed, dev + h)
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
              closed: Callable[[SlopeStat, float], float] = SlopeStat.closed) -> Gate:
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


def fires(gate: Gate, stats: Iterable[SlopeStat]) -> bool:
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
        expected = frozenset((dev.quantity, dev.name) if dev.axis is None else (dev.axis, dev.quantity, dev.name)
                             for dev in case.deviations())
        misses = {m.axis: m.why for m in case.misses}
        runs += [Run(kind, axis, opt, case.graph, {**kwargs, "ratios": ratios, "seed_offset": seed_offset}, expected,
                     misses.get(axis))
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
