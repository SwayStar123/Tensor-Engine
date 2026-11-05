"""The fuzzer's mismatch gate: per-seed exponent slopes of an executed graph, judged against a calibrated null.

`slopes` runs `validate.measure` per seed and step, keeps each quantity's log RMS at every ratio and the engine's log
size there (its exponent over each ratio pair, through `validate._checks`); a quantity `_checks` cannot compare is kept
with its reason.

Null: the engine's exponent is the asymptotic slope; errors are seed noise and finite-size bias. The statistic is each
seed's least-squares log-RMS slope over every ratio minus the engine's (`estimates`), paired within the seed (one model
and batch per seed and ratio), its seed mean judged with a Student-t interval (seeds - 1 df). Finite-size bias is
handled by span, not by a model of it: the ratios cover at least `SPAN` (`extended`), where a bias decaying with size
weighs little in the slope, and the band absorbs what remains (size-weighted fits, a tail fit, Richardson
extrapolation and fitted 1/size or 1/sqrt(size) terms each gave a wider band on the calibration half). Verdicts
(h the half-width): mismatch (|X| - h > tolerance, or an unpredicted zero RMS), diverged (non-finite or negative RMS;
a fire like mismatch), agree (|X| + h <= tolerance), unresolved (straddles the band's edge), unobservable (no slope).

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

import inspect
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from itertools import pairwise
from unittest import mock

import numpy as np
from scipy.stats import beta
from scipy.stats import t as student

from tensor_engine import validate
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


def _coefficients(x: np.ndarray) -> np.ndarray:
    """c with c . y the least-squares slope of y on ``x``."""
    centred = x - x.mean()
    return centred / float(np.sum(centred ** 2))


@dataclass(frozen=True)
class SlopeStat:
    """One quantity's measurement: per seed, its log RMS at each ratio (``logs[s][r]``); ``x``: their log abscissa
    (`validate._checks`' convention: the executed positions where they grow with the axis); ``engine_log``: the
    engine's log size at each ratio (relative to the first). ``reason``: why there is no slope (then ``logs`` is
    empty); ``failed``: the verdict that measurement failure is (`FIRES`), None if it is unobservable."""
    quantity: str
    name: str
    step: int
    ratios: tuple[float, ...]
    x: tuple[float, ...]
    engine_log: tuple[float, ...]
    logs: tuple[tuple[float, ...], ...]
    reason: str | None = None
    failed: str | None = None
    axis: str | None = None

    @property
    def key(self) -> tuple[str, str, int]:
        return self.quantity, self.name, self.step

    @property
    def seeds(self) -> int:
        return len(self.logs)

    @property
    def engine(self) -> float:
        """The engine's least-squares slope over the ratios."""
        return float(np.polyfit(np.log(self.ratios), self.engine_log, 1)[0])

    @property
    def measured(self) -> float:
        """The seed-mean least-squares slope."""
        return float(np.polyfit(self.x, np.mean(self.logs, axis=0), 1)[0])

    def estimates(self) -> np.ndarray:
        """Per seed: the measured least-squares slope minus the engine's (`_coefficients`)."""
        engine = float(_coefficients(np.log(np.array(self.ratios, dtype=float))) @ np.array(self.engine_log))
        return np.array(self.logs) @ _coefficients(np.array(self.x)) - engine


@contextmanager
def _derivations_once():
    """`_checks` re-derives for its gradient scale on every call; within this block each distinct derivation is
    computed once. Patches `validate.derive_for` process-wide (not thread-safe); the memo keeps every graph alive, so
    its id stays unique, and keys the other arguments by value."""
    real, memo = validate.derive_for, {}

    def derive(graph, optimizer, *args, **kwargs):
        key = (id(graph), optimizer, args, tuple(sorted(kwargs.items())))
        if key not in memo:
            memo[key] = (graph, real(graph, optimizer, *args, **kwargs))
        return memo[key][1]
    with mock.patch.object(validate, "derive_for", derive):
        yield


def _clean(graph, data: dict) -> tuple[dict, dict]:
    """``data`` without the quantities `_checks` would reject as a whole (a zero or non-finite RMS at some ratio that
    is not a structural zero at every ratio), and {key: (verdict, reason)} for those."""
    zero = validate._structural_zeros(graph)
    reasons = {}
    for key in data[next(iter(data))]:
        ys = [per_ratio[key] for per_ratio in data.values()]
        if not all(math.isfinite(y) and y >= 0 for y in ys):
            reasons[key] = ("diverged", f"non-finite or negative RMS {ys}")
        elif any(y == 0 for y in ys) and not (all(y == 0 for y in ys) and zero(*key)):
            reasons[key] = ("mismatch", f"unexpected zero RMS {ys}")
    return {r: {k: v for k, v in per_ratio.items() if k not in reasons} for r, per_ratio in data.items()}, reasons


def _skipped(graph, key) -> str:
    """Why `_checks` left a measured quantity out."""
    quantity, name = key
    if validate._structural_zeros(graph)(quantity, name):
        return "structural zero the engine predicts (onset)"
    return "a zero-initialised parameter's forward: the engine reports its grown size"


@dataclass(frozen=True)
class _Seed:
    """One seed's measurement at one step: {key: log RMS per ratio}, {key: engine log size per ratio}, the rejected
    quantities ({key: (verdict, reason)}) and the ones `_checks` left out ({key: reason})."""
    logs: dict
    engine: dict
    rejected: dict
    skipped: dict


def _abscissa(axis: str, ratios: Sequence[float], positions, seq: int) -> tuple[float, ...]:
    """The log abscissa `validate._checks` fits against."""
    if positions.get(axis) == 0:
        return tuple(np.log(np.array(ratios, dtype=float)))
    executed = [validate._positions(seq, positions, validate._ratios(axis, r)) for r in ratios]
    return tuple(np.log(np.array(executed, dtype=float)) / float(positions.get(axis)))


def _measure_seed(graph, d, optimizer, axis, ratios, seed, step, base, base_depth, gradient_scale, measure_kwargs,
                  check_kwargs) -> _Seed:
    _, rules, data = validate.measure(graph, optimizer, axis, ratios, base, base_depth or {},
                                      **{**measure_kwargs, "seeds": 1, "seed_offset": seed, "step": step,
                                         "derivation": d})
    data, rejected = _clean(graph, data)
    pairs = [{(c.quantity, c.name): c.engine for c in validate._checks(
        graph, d, rules, optimizer, axis, r, {x: data[x] for x in r}, gradient_scale, **check_kwargs)}
        for r in pairwise(ratios)]
    compared = set.intersection(*map(set, pairs))
    steps = np.diff(np.log(np.array(ratios, dtype=float)))
    engine = {key: tuple(np.concatenate([[0.0], np.cumsum([p[key] for p in pairs] * steps)])) for key in compared}
    logs = {key: tuple(math.log(data[r][key]) for r in ratios) for key in compared}
    skipped = {key: _skipped(graph, key) for key in data[ratios[0]] if key not in compared}
    return _Seed(logs, engine, rejected, skipped)


def _stats(seeds: list[_Seed], step: int, ratios, x, axis) -> list[SlopeStat]:
    """The quantities of one step over the measured seeds (step 1: all; later steps: the change only)."""
    rejected = {k: v for s in seeds for k, v in s.rejected.items()}
    skipped = {k: v for s in seeds for k, v in s.skipped.items()}
    compared = set.intersection(*(set(s.logs) for s in seeds)) - rejected.keys()
    for key in set().union(*(set(s.logs) for s in seeds)) - compared - rejected.keys():
        rejected[key] = (None, f"compared in only {sum(key in s.logs for s in seeds)} of {len(seeds)} seeds")
    out = []
    for key in sorted(compared | rejected.keys() | skipped.keys()):
        if step > 1 and key[0] != "delta":
            continue
        if key in compared:
            out.append(SlopeStat(*key, step, ratios, x, seeds[0].engine[key], tuple(s.logs[key] for s in seeds),
                                 axis=axis))
        else:
            failed, reason = rejected.get(key) or (None, skipped[key])
            out.append(SlopeStat(*key, step, ratios, x, (), (), reason, failed, axis))
    return out


def slopes(graph_factory: Callable, optimizer, axis: str, *, ratios: Sequence[float], looks: Sequence[int] = LOOKS,
           gate: Gate | None = None, steps: Sequence[int] = STEPS, base: dict | None = None,
           base_depth: dict | None = None, gradient_scale="training", seed_offset: int = 0,
           **measure_kwargs) -> list[SlopeStat]:
    """Every quantity of every step of ``steps`` at seeds ``seed_offset`` onwards, measured in blocks up to each of
    ``looks``; with a ``gate``, stopped at the first look where it leaves no quantity pending (`Gate.pending`)."""
    if len(ratios) < 3:
        raise ValueError("slopes need at least three ratios")
    ratios = tuple(ratios)
    graph = graph_factory()
    options = {k: measure_kwargs[k] for k in ("assumptions",) if k in measure_kwargs}
    check_kwargs = {k: measure_kwargs.get(k, _MEASURE[k].default) for k in ("init_independent_of", "positions", "seq")}
    d = derive_for(graph, optimizer, init_independent_of=check_kwargs["init_independent_of"], **options)
    x = _abscissa(axis, ratios, check_kwargs["positions"], check_kwargs["seq"])
    measured: dict[int, list[_Seed]] = {step: [] for step in steps}
    with _derivations_once():
        for lo, hi in pairwise((0, *looks)):
            for step in steps:
                measured[step] += [_measure_seed(graph, d, optimizer, axis, ratios, seed, step, base, base_depth,
                                                 gradient_scale, measure_kwargs, check_kwargs)
                                   for seed in range(seed_offset + lo, seed_offset + hi)]
            stats = [s for step in steps for s in _stats(measured[step], step, ratios, x, axis)]
            if gate is not None and not gate.pending(stats):
                break
    return stats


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
    calibrated: bool = True     # the quantity's axis is one the band was calibrated on
    seeds: int | None = None    # the seeds of the deciding (or last available) look

    def __str__(self) -> str:
        flag = "" if self.calibrated else " [uncalibrated axis]"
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
    band, the axes it was calibrated on and where it came from."""
    tolerance: float
    alpha: float = ALPHA
    provenance: str = "uncalibrated"
    axes: frozenset[str] = field(default_factory=frozenset)
    looks: tuple[int, ...] = LOOKS

    def judge(self, stats: Iterable[SlopeStat]) -> list[Verdict]:
        stats = list(stats)
        level = _level(self.alpha, sum(s.reason is None for s in stats), self.looks)
        return [self._one(s, level) for s in stats]

    def pending(self, stats: Iterable[SlopeStat]) -> bool:
        """Whether a quantity is unresolved at a look before the last."""
        return any(v.verdict == "unresolved" and v.seeds < self.looks[-1] for v in self.judge(stats))

    def _one(self, s: SlopeStat, level: float) -> Verdict:
        calibrated = s.axis in self.axes
        if s.reason is not None:
            return Verdict(s.quantity, s.name, s.step, s.failed or "unobservable", None, None, None, None,
                           self.tolerance, s.reason, calibrated)
        for n, x in _looks(s, self.looks):
            dev, h = float(np.mean(x)), half_width(x, level)
            verdict = ("mismatch" if abs(dev) - h > self.tolerance else
                       "agree" if abs(dev) + h <= self.tolerance else "unresolved")
            if verdict != "unresolved":
                break
        return Verdict(s.quantity, s.name, s.step, verdict, s.engine, s.measured, dev, h, self.tolerance,
                       calibrated=calibrated, seeds=n)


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


def excess(stats: Iterable[SlopeStat], alpha: float = ALPHA, looks: Sequence[int] = LOOKS) -> float:
    """The least band at which the sequential procedure fires no quantity of the run, infinite if a measurement
    failed. A quantity fires at band b iff some look k has |X_k| - h_k > b and no earlier look agreed
    (|X_j| + h_j <= b), so its excess is max_k min(|X_k| - h_k, min_{j<k} |X_j| + h_j)."""
    stats = list(stats)
    if any(s.failed is not None for s in stats):
        return math.inf
    stats = [s for s in stats if s.reason is None]
    level = _level(alpha, len(stats), looks)
    out = -math.inf
    for s in stats:
        agreed = math.inf
        for _, x in _looks(s, looks):
            dev, h = abs(float(np.mean(x))), half_width(x, level)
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


def calibrate(runs: dict[str, list[SlopeStat]], alpha: float = ALPHA, looks: Sequence[int] = LOOKS) -> Gate:
    """The band `select_band` picks on ``runs`` ({run name: its stats at every look}), calibrated on their axes."""
    band = select_band((excess(stats, alpha, looks) for stats in runs.values()), alpha)
    axes = frozenset(s.axis for stats in runs.values() for s in stats)
    return Gate(band, alpha, f"selected on {len(runs)} runs: {', '.join(sorted(runs))}", axes, tuple(looks))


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


def fires(gate: Gate, stats: Iterable[SlopeStat]) -> bool:
    return any(v.verdict in FIRES for v in gate.judge(stats))


# `calibrate` on every run of the calibration half (`split`), re-selected by tests/test_fuzz_gate.py.
CALIBRATED = Gate(0.19, ALPHA, f"calibrate() on all runs of split()[0] at seeds 0..{LOOKS[-1] - 1}",
                  frozenset({"compression", "depth", "experts", "groups", "width"}))


@dataclass(frozen=True)
class Run:
    """One conformance case along one axis under one optimizer, with its documented deviations (``expected``)."""
    kind: str
    axis: str
    optimizer: str
    graph: Callable
    kwargs: dict
    expected: frozenset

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


def case_runs(kinds: Iterable[str] | None = None, seed_offset: int = 0) -> list[Run]:
    """Every (axis, optimizer) run of the primitives' conformance cases (of ``kinds``), at the case's measurement
    settings with seeds from ``seed_offset``, its ratios `extended`."""
    cases = conformance_cases()
    runs = []
    for kind in sorted(cases if kinds is None else kinds):
        case = cases[kind]
        kwargs = {k: v for k, v in case.kwargs if k != "seeds"}
        ratios = extended(kwargs.pop("ratios", (1, 2, 4)))
        expected = frozenset(key for key, _ in case.expected)
        runs += [Run(kind, axis, opt, case.graph, {**kwargs, "ratios": ratios, "seed_offset": seed_offset}, expected)
                 for axis in case.axes for opt in case.optimizers]
    return runs


def split() -> tuple[list[str], list[str]]:
    """The conformance cases' kinds, sorted by (axes, name), alternately into a calibration half (even positions) and
    a held-out half: stratified by axes, so the held-out runs are on axes the band is calibrated on."""
    cases = conformance_cases()
    kinds = sorted(cases, key=lambda kind: (tuple(sorted(cases[kind].axes)), kind))
    return kinds[::2], kinds[1::2]
