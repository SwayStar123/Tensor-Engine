"""The fuzzer's mismatch gate: per-seed exponent slopes of an executed graph, judged against a calibrated null.

`slopes` runs `validate.measure` once per seed (``seeds=1, seed_offset=s``) and per selected step, and reads every
quantity's slope and the engine's exponent through `validate._checks` itself, on the full ratio range and on each
consecutive ratio pair. A quantity `_checks` does not compare (a structural zero, a zero-initialised parameter's
forward) or cannot (an unpredicted zero, a non-finite RMS) is kept with its reason.

Null hypothesis per quantity: the engine's exponent is the asymptotic slope. Two error sources:
  * seed noise, from the S per-seed values (Student t, S - 1 degrees of freedom);
  * finite-size bias, which shrinks as the sizes grow, while a wrong exponent persists.
The statistic is the deviation of the last ratio pair's slope (the largest sizes) from the engine's, Richardson-
extrapolated under a decay of the bias like 1/size (the leading correction of an RMS over n terms):
``X = D_last + (D_last - D_first) / (m - 1)``, m the ratio of the two pairs' geometric midpoints (`_extrapolation`).
A deviation that is shrinking is credited towards zero, one that persists or grows is not. If the bias decays only like
size^-p, X keeps `residual` (ratios, p) of D_last: at p = 1/2, sqrt(m) / (sqrt(m) + 1), 2/3 at the cases' m = 4.
Verdicts, with h the Student-t half-width at the per-quantity level ``alpha / tests`` (Bonferroni over a run):
  * mismatch: |X| - h > tolerance (the whole interval outside the band), or an unpredicted zero RMS;
  * diverged: a non-finite or negative RMS (a fire, like mismatch: `FIRES`);
  * agree: |X| + h <= tolerance;
  * unresolved: the interval straddles the band's edge;
  * unobservable: no slope (the quantity's reason).
The tolerance band absorbs the bias the extrapolation leaves. It is the empirical (1 - alpha) quantile of the run
excesses on the calibration half of the conformance cases (`split`, `calibrate`): a heuristic, never chosen by hand,
whose false-positive rate is reported with a Clopper-Pearson interval (`rates`) and measured on the held-out half at
fresh seeds (tests/test_fuzz_gate.py). The null is "a conformance case passing the repo's tests outside its documented
deviations", not a random graph. The band is calibrated only on the axes of its calibration runs; a verdict on any
other axis is flagged ``calibrated=False``.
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
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.geometry import HYPERP
from tensor_engine.primitives import conformance_cases
from tensor_engine.solve import derive_for

ALPHA = 0.05            # family-wise false-positive level of one run (all quantities of one graph, optimizer, axis)
STEPS = (1, 3)          # the measured updates: forward, gradients and the change at step 1; the change at step 3
OPTIMIZERS = {"adam": ADAM, "muon": MUON, "sgd": SGD, "hyperp": HYPERP}     # `ConformanceCase.optimizers`' names
CASE_SEEDS = 12         # seeds of a conformance case's run (`case_runs`)
BAND_STEP = 0.01        # the band is an excess rounded up to this step
FIRES = ("mismatch", "diverged")
_MEASURE = inspect.signature(validate.measure).parameters


@dataclass(frozen=True)
class SlopeStat:
    """One quantity's slopes: per seed, the full-range slope and each consecutive pair's (``pair_slopes[s][k]``),
    with the engine's over the same ranges. ``reason``: why there is no slope (then the slopes are empty); ``failed``:
    the verdict that measurement failure is (`FIRES`), None if it is unobservable."""
    quantity: str
    name: str
    step: int
    ratios: tuple[float, ...]
    engine: float | None
    engine_pairs: tuple[float, ...]
    full: tuple[float, ...]
    pair_slopes: tuple[tuple[float, ...], ...]
    reason: str | None = None
    failed: str | None = None
    axis: str | None = None

    @property
    def key(self) -> tuple[str, str, int]:
        return self.quantity, self.name, self.step

    def deviations(self) -> np.ndarray:
        """(seeds, pairs): each pair's measured slope minus the engine's."""
        return np.array(self.pair_slopes) - np.array(self.engine_pairs)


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


def slopes(graph_factory: Callable, optimizer, axis: str, *, ratios: Sequence[float], seeds: int,
           steps: Sequence[int] = STEPS, base: dict | None = None, base_depth: dict | None = None,
           gradient_scale="training", seed_offset: int = 0, **measure_kwargs) -> list[SlopeStat]:
    """Every quantity of every step of ``steps`` (step 1: all; later steps: the change only, the others being the
    engine's init predictions), at seeds ``seed_offset`` .. ``seed_offset + seeds - 1``."""
    if len(ratios) < 3:
        raise ValueError("slopes need at least three ratios (two ratio pairs)")
    ratios = tuple(ratios)
    graph = graph_factory()
    options = {k: measure_kwargs[k] for k in ("assumptions",) if k in measure_kwargs}
    check_kwargs = {k: measure_kwargs.get(k, _MEASURE[k].default) for k in ("init_independent_of", "positions", "seq")}
    d = derive_for(graph, optimizer, init_independent_of=check_kwargs["init_independent_of"], **options)
    ranges = [ratios, *pairwise(ratios)]
    out = []
    with _derivations_once():
        for step in steps:
            per_seed, reasons, skipped = [], {}, {}
            for s in range(seed_offset, seed_offset + seeds):
                _, rules, data = validate.measure(graph, optimizer, axis, ratios, base, base_depth or {},
                                                  **{**measure_kwargs, "seeds": 1, "seed_offset": s, "step": step,
                                                     "derivation": d})
                data, bad = _clean(graph, data)
                reasons.update(bad)
                checks = [{(c.quantity, c.name): c for c in validate._checks(
                    graph, d, rules, optimizer, axis, r, {x: data[x] for x in r}, gradient_scale, **check_kwargs)}
                    for r in ranges]
                skipped.update({key: _skipped(graph, key) for key in data[ratios[0]] if key not in checks[0]})
                per_seed.append(checks)
            compared = set.intersection(*(set(c) for seed in per_seed for c in seed)) - reasons.keys()
            for key in set().union(*(set(c) for seed in per_seed for c in seed)) - compared - reasons.keys():
                reasons[key] = (None, f"compared in only {sum(key in seed[0] for seed in per_seed)} of {seeds} seeds")
            for key in sorted(compared | reasons.keys() | skipped.keys()):
                if step > 1 and key[0] != "delta":
                    continue
                if key in compared:
                    full = tuple(seed[0][key].measured for seed in per_seed)
                    pair = tuple(tuple(seed[k][key].measured for k in range(1, len(ranges))) for seed in per_seed)
                    engine_pairs = tuple(per_seed[0][k][key].engine for k in range(1, len(ranges)))
                    out.append(SlopeStat(*key, step, ratios, per_seed[0][0][key].engine, engine_pairs, full, pair,
                                         axis=axis))
                else:
                    failed, reason = reasons.get(key) or (None, skipped[key])
                    out.append(SlopeStat(*key, step, ratios, None, (), (), (), reason, failed, axis))
    return out


def _midpoint_ratio(ratios: Sequence[float]) -> float:
    """m: the last ratio pair's geometric midpoint over the first's."""
    return math.sqrt(ratios[-2] * ratios[-1] / (ratios[0] * ratios[1]))


def _extrapolation(ratios: Sequence[float]) -> float:
    """c of ``X = D_last + c (D_last - D_first)``: a bias decaying like 1/size is B at the last pair's geometric
    midpoint and m B at the first's, so D_last - D_first = (1 - m) B and X removes it exactly."""
    return 1 / (_midpoint_ratio(ratios) - 1)


def residual(ratios: Sequence[float], power: float) -> float:
    """X / D_last for a bias decaying like size^-power (0 at power 1, the extrapolation's assumption)."""
    m = _midpoint_ratio(ratios)
    return 1 + _extrapolation(ratios) * (1 - m ** power)


def statistic(stat: SlopeStat) -> np.ndarray:
    """The per-seed extrapolated deviation X (module docstring)."""
    dev = stat.deviations()
    return dev[:, -1] + _extrapolation(stat.ratios) * (dev[:, -1] - dev[:, 0])


@dataclass(frozen=True)
class Verdict:
    quantity: str
    name: str
    step: int
    verdict: str
    engine: float | None
    measured: float | None      # mean full-range slope
    deviation: float | None     # mean X
    half_width: float | None    # Student-t half-width of X at the per-quantity level
    tolerance: float
    reason: str | None = None
    calibrated: bool = True     # the quantity's axis is one the band was calibrated on

    def __str__(self) -> str:
        flag = "" if self.calibrated else " [uncalibrated axis]"
        if self.reason is not None:
            return f"{self.verdict:12s} {self.quantity:7s} {self.name:16s} step {self.step}: {self.reason}{flag}"
        return (f"{self.verdict:12s} {self.quantity:7s} {self.name:16s} step {self.step} engine {self.engine:+.2f} "
                f"measured {self.measured:+.2f} X {self.deviation:+.2f} +- {self.half_width:.2f} "
                f"(band {self.tolerance:.2f}){flag}")


@dataclass(frozen=True)
class Gate:
    """The level ``alpha`` (family-wise per run, Bonferroni over its quantities), the tolerance band, the axes it was
    calibrated on and where it came from."""
    tolerance: float
    alpha: float = ALPHA
    provenance: str = "uncalibrated"
    axes: frozenset[str] = field(default_factory=frozenset)

    def judge(self, stats: Iterable[SlopeStat]) -> list[Verdict]:
        stats = list(stats)
        tests = sum(s.reason is None for s in stats)
        return [self._one(s, tests) for s in stats]

    def _one(self, s: SlopeStat, tests: int) -> Verdict:
        calibrated = s.axis in self.axes
        if s.reason is not None:
            return Verdict(s.quantity, s.name, s.step, s.failed or "unobservable", None, None, None, None,
                           self.tolerance, s.reason, calibrated)
        x = statistic(s)
        h = half_width(x, self.alpha / tests)
        dev = float(np.mean(x))
        verdict = ("mismatch" if abs(dev) - h > self.tolerance else
                   "agree" if abs(dev) + h <= self.tolerance else "unresolved")
        return Verdict(s.quantity, s.name, s.step, verdict, s.engine, float(np.mean(s.full)), dev, h,
                       self.tolerance, calibrated=calibrated)


def half_width(x: np.ndarray, level: float) -> float:
    """Two-sided Student-t half-width of the mean of ``x`` at ``level``."""
    if len(x) < 2:
        raise ValueError("a seed interval needs at least two seeds")
    return _quantile(level, len(x) - 1) * float(np.std(x, ddof=1)) / math.sqrt(len(x))


@cache
def _quantile(level: float, df: int) -> float:
    return float(student.ppf(1 - level / 2, df))


def excess(stats: Iterable[SlopeStat], alpha: float = ALPHA) -> float:
    """The smallest band at which no quantity of the run fires: max(|X| - h), infinite if a measurement failed."""
    stats = list(stats)
    if any(s.failed is not None for s in stats):
        return math.inf
    stats = [s for s in stats if s.reason is None]
    return max((abs(float(np.mean(statistic(s)))) - half_width(statistic(s), alpha / len(stats)) for s in stats),
               default=-math.inf)


def select_band(excesses: Iterable[float], alpha: float = ALPHA) -> float:
    """The smallest band at which at most a fraction ``alpha`` of the runs fires: the ceil((1 - alpha) n)-th smallest
    excess, rounded up to `BAND_STEP` (rounded to 1e-9 steps first, so an excess on a step stays there)."""
    excesses = sorted(excesses)
    selected = excesses[math.ceil((1 - alpha) * len(excesses)) - 1]
    if not math.isfinite(selected):
        raise ValueError(f"no finite band: the {1 - alpha:.0%} quantile run has a failed measurement")
    return math.ceil(round(max(selected, 0.0) / BAND_STEP, 9)) * BAND_STEP


def calibrate(runs: dict[str, list[SlopeStat]], alpha: float = ALPHA) -> Gate:
    """The band `select_band` picks on ``runs`` ({run name: its stats}), calibrated on the axes they measure."""
    band = select_band((excess(stats, alpha) for stats in runs.values()), alpha)
    axes = frozenset(s.axis for stats in runs.values() for s in stats)
    return Gate(band, alpha, f"selected on {len(runs)} runs: {', '.join(sorted(runs))}", axes)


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
CALIBRATED = Gate(0.15, ALPHA, f"calibrate() on all runs of split()[0] at seeds 0..{CASE_SEEDS - 1}",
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

    def trusted_slopes(self) -> list[SlopeStat]:
        return self.trusted(slopes(self.graph, OPTIMIZERS[self.optimizer], self.axis, **self.kwargs))


def case_runs(kinds: Iterable[str] | None = None, seed_offset: int = 0) -> list[Run]:
    """Every (axis, optimizer) run of the primitives' conformance cases (of ``kinds``), at the case's measurement
    settings with `CASE_SEEDS` seeds from ``seed_offset``, its ratios extended by doublings to span at least 8 (two
    doublings between the first and last pairs' midpoints, `_extrapolation`)."""
    cases = conformance_cases()
    runs = []
    for kind in sorted(cases if kinds is None else kinds):
        case = cases[kind]
        kwargs = {k: v for k, v in case.kwargs if k != "seeds"}
        ratios = tuple(kwargs.pop("ratios", (1, 2, 4)))
        while ratios[-1] / ratios[0] < 8:
            ratios = (*ratios, 2 * ratios[-1])
        expected = frozenset(key for key, _ in case.expected)
        runs += [Run(kind, axis, opt, case.graph,
                     {**kwargs, "ratios": ratios, "seeds": CASE_SEEDS, "seed_offset": seed_offset}, expected)
                 for axis in case.axes for opt in case.optimizers]
    return runs


def split() -> tuple[list[str], list[str]]:
    """The conformance cases' kinds, sorted by (axes, name), alternately into a calibration half (even positions) and
    a held-out half: stratified by axes, so the held-out runs are on axes the band is calibrated on."""
    cases = conformance_cases()
    kinds = sorted(cases, key=lambda kind: (tuple(sorted(cases[kind].axes)), kind))
    return kinds[::2], kinds[1::2]
