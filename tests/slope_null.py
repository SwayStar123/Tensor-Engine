"""Measured slopes with tolerances from a calibrated null: the spread of each slope over independent seed sets at the
same sizes, read through Student's t (`Mean`); on the user's module through `validate.module_conformance` (`slopes`)."""
import itertools
import math
from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy import integrate, stats

from tensor_engine import roles
from tensor_engine.assumptions import NAME_LISTS, TENSOR_LISTS, TENSOR_PAIRS
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.primitives import of
from tensor_engine.solve import evaluate
from tensor_engine.validate import SMALL_SIZES, Check, Deviation, expect, module_conformance, stale

SETS = 8        # independent seed sets per null: enough for every detector here to reach POWER (`Mean.rejects`)
SEEDS_PER_SET = 3      # seeds averaged inside one seed set of a curve measured at several sizes
LEVEL = 0.997   # two-sided coverage of the null band
POWER = 0.99    # the least chance a detector has of firing at its competing exponent
SLOPE = "slope"     # the quantity of a `misses` check and of its recorded offsets
FINDING = ("docs/findings_log.md 2026-11-06 'Measured slopes sit off their exponents at small sizes beyond the "
           "seed-set band'")


def log_slope(xs, ys) -> float:
    """Least-squares slope of log ``ys`` against log ``xs``: one seed set's measured exponent."""
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def slopes(build, example, traced, derivation, rules, optimizer, *, sets=SETS, seeds=2, ratios=(1, 2, 4), **kwargs):
    """{(quantity, name): (engine exponent, measured slopes, one per seed set)} along the trace's one axis, and the
    (quantity, name) pairs listed unobservable (``allow_unobservable``), the same in every seed set."""
    (axis,) = traced.build_axes
    results = [module_conformance(build, example, traced, derivation, rules, optimizer, ratios, seeds=seeds,
                                  first_seed=seeds * k, **kwargs) for k in range(sets)]
    hidden = [{(u.quantity, u.name) for u in result.unobservable} for result in results]
    assert all(h == hidden[0] for h in hidden), hidden
    runs = [result[axis] for result in results]
    keys = {(c.quantity, c.name): c.engine for c in runs[0]}
    measured = {key: [next(c.measured for c in run if (c.quantity, c.name) == key) for run in runs] for key in keys}
    return {key: (keys[key], np.array(values)) for key, values in measured.items()}, hidden[0]


@dataclass(frozen=True)
class Mean:
    """A slope's mean over seed sets, its standard error and degrees of freedom; ``remainder``: a deterministic bound on
    the value's own error (an extrapolation's, `approaches`), added to the band."""
    value: float
    se: float
    df: float
    remainder: float = 0.0

    @classmethod
    def of(cls, measured) -> "Mean":
        return cls(float(np.mean(measured)), float(np.std(measured, ddof=1)) / math.sqrt(len(measured)),
                   len(measured) - 1)

    def __sub__(self, other: "Mean") -> "Mean":
        """The difference of two independent means (Welch-Satterthwaite degrees of freedom)."""
        se = math.hypot(self.se, other.se)
        return Mean(self.value - other.value, se, se ** 4 / (self.se ** 4 / self.df + other.se ** 4 / other.df),
                    self.remainder + other.remainder)

    def scaled(self, factor: float) -> "Mean":
        return Mean(factor * self.value, abs(factor) * self.se, self.df, abs(factor) * self.remainder)

    @property
    def band(self) -> float:
        """Half-width of the null band: the two-sided t quantile at LEVEL times the standard error, plus the
        remainder."""
        return float(stats.t.ppf((1 + LEVEL) / 2, self.df)) * self.se + self.remainder

    def within(self, exponent: float) -> bool:
        return abs(self.value - exponent) <= self.band

    def narrow(self) -> "Mean":
        """Itself, asserting its band is no wider than the stated finite-size allowance (SMALL_SIZES): a check with no
        competing exponent to be powered against fails loudly when its band is too wide to tell anything apart."""
        assert self.band <= SMALL_SIZES, (f"underpowered: band {self.band:.3g} > allowance {SMALL_SIZES} "
                                          f"(se {self.se:.3g}, df {self.df:.3g}); add seed sets")
        return self

    def conforms(self, exponent: float) -> bool:
        """`within`, from a `narrow` band."""
        return self.narrow().within(exponent)

    def sets_needed(self, exponent: float, at: float | None) -> int:
        """The fewest seed sets at this spread whose band meets the allowance (`conforms`) and whose detector has POWER
        (`power`) against ``at`` from ``exponent`` (None: no competing exponent, the band alone)."""
        n = self.df + 1

        def at_sets(m):
            return Mean(self.value, self.se * math.sqrt(n / m), m - 1, self.remainder)
        return next(m for m in itertools.count(int(n))
                    if at_sets(m).band <= SMALL_SIZES and (at is None or at_sets(m).power(exponent, at) >= POWER))

    def power(self, exponent: float, at: float) -> float:
        """The chance a slope whose mean is ``at`` lands outside ``exponent``'s band, at the measured spread: the
        noncentral t's tails, integrated over the spread's chi-square law (`stats.nct` is nan at large shifts)."""
        quantile, shift = stats.t.ppf((1 + LEVEL) / 2, self.df), abs(at - exponent) / self.se

        def inside(v):       # the band's half-width in standard errors when the spread's chi-square is v
            half = quantile * math.sqrt(v / self.df) + self.remainder / self.se
            return (stats.norm.cdf(half - shift) - stats.norm.cdf(-half - shift)) * stats.chi2.pdf(v, self.df)

        return 1 - integrate.quad(inside, 0, math.inf)[0]

    def rejects(self, exponent: float, *, at: float) -> bool:
        """Outside ``exponent``'s band, from a test with at least POWER against a slope at ``at`` (the competing
        exponent): an underpowered detector fails loudly rather than pass or fail by chance."""
        power = self.power(exponent, at)
        assert power >= POWER, (f"underpowered: power {power:.3f} < {POWER} against {at} from {exponent} "
                                f"(se {self.se:.3g}, df {self.df:.3g}); add seed sets")
        return not self.within(exponent)


def planned(pilot: Mean, exponent: float, at: float | None) -> int:
    """The seed sets a test needs for POWER against ``at`` (None: none) within the allowance (`Mean.sets_needed`),
    planned from a pilot at its spread's upper confidence bound at POWER (the pilot's own spread is noisy)."""
    upper = math.sqrt(pilot.df / stats.chi2.ppf(1 - POWER, pilot.df))
    return replace(pilot, se=pilot.se * upper).sets_needed(exponent, at)


def fresh(measure, exponent: float, at: float | None, pilot: int = SETS) -> Mean:
    """The slope ``measure(k)`` (seed set k) over fresh seed sets, as many as a pilot of ``pilot`` sets plans
    (`planned`): the pilot only decides the count, its sets are not reused."""
    needed = planned(Mean.of([measure(k) for k in range(pilot)]), exponent, at)
    return Mean.of([measure(k) for k in range(pilot, pilot + needed)])


def misses(measured: dict, engine: dict, offsets: dict | None = None) -> list[str]:
    """The slopes (`Mean`s by key) off the engine's exponent of the same key: outside the seed-set band (`conforms`,
    failing loudly where that band is wider than the allowance). A key with a recorded offset (``offsets``: the `Mean`
    of slope - exponent over held-out seed sets, the range stated beside it) is gated instead two-sided around engine +
    offset at the two-sample band (`Mean.__sub__`: under the unchanged process both means vary), held to the allowance
    (`narrow`), and fails when stale (`validate.stale`): not beyond its own band on its side, where it would conform
    unrecorded."""
    offsets = offsets or {}
    deviations = [Deviation(SLOPE, str(key), UPPER if o.value < 0 else LOWER, FINDING, offset=o.value)
                  for key, o in offsets.items()]
    checks = [Check(SLOPE, str(key), engine[key], m.value, m.se, round(m.df) + 1) for key, m in measured.items()]
    checks = expect(checks, deviations, SLOPE)
    out = []
    for check, (key, m) in zip(checks, measured.items()):
        if check.expected is None:
            out += [] if m.conforms(check.engine) else [f"{check.name}: {m} not at {check.engine}"]
        else:
            shifted = (m - offsets[key]).narrow()
            out += [] if shifted.within(check.engine) else [f"{check.name}: {m} not at {check.engine} + {offsets[key]}"]
            out += [f"stale: {check}" for _ in stale([[check]], [check.expected], m.narrow().band)]
    return out


def expected_miss(missed: list, reason: str) -> None:
    """A strict expected failure of a final gate alone (``missed``: its misses): xfails when it misses, fails when it
    passes; the preconditions asserted before it (power, `Mean.narrow`) stay live failures."""
    if not missed:
        pytest.fail(f"XPASS(strict): {reason}")
    pytest.xfail(f"{reason}: {missed}")


def evaluated(derivation, scales: dict, graph=None, **assumptions):
    """`solve.evaluate` of the derivation's graph (or ``graph``, sharing its parameter names: every structure-derived
    assumption is dropped and re-derived from it, so a derivation given such a list explicitly must not be read through
    another graph) with ``scales`` replacing some parameters' (sigma, mu) and ``assumptions`` some of its assumptions:
    the engine's reading of a deliberately wrong rule, a competing reading or another graph at the same
    parameterization."""
    derived = ("propagation", "grown_starts") + ((*NAME_LISTS, *TENSOR_LISTS, *TENSOR_PAIRS) if graph else ())
    a = replace(derivation.assumptions, **{**dict.fromkeys(derived), **assumptions})
    return evaluate(graph or derivation.graph, {**derivation.scales, **scales}, a, derivation.evaluated_factors)


def predicted(derivation, scales: dict, axis: str = "width", graph=None, **assumptions) -> dict:
    """{(quantity, tensor): exponent along ``axis``} of `evaluated`."""
    e = evaluated(derivation, scales, graph, **assumptions)
    return {**{("forward", name): float(m.get(axis)) for name, m in e.forward.items() if m is not None},
            **{("delta", name): float(m.get(axis)) for name, m in e.delta.items() if m is not None}}


def _stream(graph):
    """The graph's one stream's repeated block (`roles.blocks`) and the tensor its start reads (the stream's input)."""
    (block,) = roles.blocks(graph).values()
    return block, block.stream.producer.inputs[0]


def stream_sum(derivation, graph=None) -> float:
    """The depth exponent of the L blocks' writes summed at init, over the stream's input, as the stream updates' own
    rule sums them (`Primitive.depth_share`, the largest over the block's updates) at the derivation's
    parameterization on ``graph`` (`evaluated`)."""
    e = evaluated(derivation, {}, graph)
    block, start = _stream(e.graph)
    return max(float((of(op).depth_share(op, e).init - e.forward[start.name]).get("depth")) for op in block.updates)


def stream_response(derivation, graph=None) -> float:
    """The depth exponent of the change of the stream's last update over the change of its input, both moved by a step
    of the parameter writing that input alone (`alone`), at the derivation's parameterization on ``graph``."""
    block, start = _stream(graph or derivation.graph)
    change = predicted(derivation, alone(derivation, start.producer.param.name), "depth", graph)
    return change["delta", block.output.name] - change["delta", start.name]


def shifted(derivation, name: str, lr) -> dict:
    """``name``'s scales with its lr exponent moved by ``lr`` (every step is linear in the lr: mu moves with it)."""
    s = derivation.scales[name]
    return {name: replace(s, mu=s.mu + lr, grown=s.mu + lr)}


def alone(derivation, name: str) -> dict:
    """Every parameter but ``name`` frozen with nothing grown: the scales of a first step of ``name`` by itself."""
    return {other: replace(s, mu=None, grown=None) for other, s in derivation.scales.items() if other != name}


def lowered(*modules: str, quantities=("forward", "grad", "delta")) -> set[tuple[str, str]]:
    """The (quantity, name) pairs `module_conformance` lists unobservable for modules lowered to several ops (a biased
    Linear's or an affine norm's weight use; attention's scores and probabilities): what ``slopes`` must return."""
    return {(q, name) for q in quantities for name in modules}


def windows(curves, sizes) -> list[Mean]:
    """The log-log slope between each pair of successive ``sizes``, as a mean over seed sets: ``curves`` has one
    measured curve (a value per size) per independent seed set (at least two)."""
    steps = _steps(curves, sizes)
    assert len(steps) >= 2, "a spread needs two or more seed sets"
    return [Mean.of(steps[:, i]) for i in range(steps.shape[1])]


def _steps(curves, sizes) -> np.ndarray:
    return np.diff(np.log(np.asarray(curves, dtype=float)), axis=1) / np.diff(np.log(np.asarray(sizes, dtype=float)))


def _aitken(v) -> float:
    """Aitken's delta-squared limit of the last three terms (`_ratios` asserts its precondition)."""
    return float(v[-1] - (v[-1] - v[-2]) ** 2 / (v[-1] - 2 * v[-2] + v[-3]))


def _ratios(v) -> np.ndarray:
    """The ratios of the last three successive differences of ``v``, asserting they share a sign (geometric
    convergence, from one side: the precondition of Aitken's limit and of its remainder)."""
    v = np.asarray(v, dtype=float)
    assert len(v) >= 4, f"a limit with a remainder needs four or more terms: {v}"
    d = np.diff(v[-4:])
    assert np.all(d > 0) or np.all(d < 0), f"not monotone, so not geometric: {v}"
    return d[1:] / d[:-1]


def converges(values, exponent: float, *others: float) -> None:
    """A deterministic sequence (local slopes at growing sizes) converges geometrically to ``exponent``: its last four
    terms are constant, or their differences share a sign and shrink, each ratio below 1 by more than the ratio moves
    over the last step; Aitken's limit is within its remainder (its change over the last step) of ``exponent``; and
    that remainder is below half the gap to the nearest of ``others`` (competing exponents), or below the stated
    allowance SMALL_SIZES without one."""
    v = np.asarray(values, dtype=float)
    if len(v) >= 4 and np.all(np.diff(v[-4:]) == 0):
        limit, remainder = v[-1], 0.0       # constant: its own limit, exactly
    else:
        ratios = _ratios(v)
        assert ratios.max() < 1 - abs(ratios[1] - ratios[0]), f"not geometric: ratios {ratios} of {v}"
        limit = _aitken(v)
        remainder = abs(limit - _aitken(v[:-1]))
    assert abs(limit - exponent) <= remainder, (limit, remainder, exponent, v)
    gaps = [abs(o - exponent) for o in others if o != exponent]
    assert remainder < (min(gaps) / 2 if gaps else SMALL_SIZES), (remainder, exponent, others, v)


def approaches(curves, sizes, derived: float, *others: float) -> None:
    """The engine's exponent is the limit of a finite-size measurement, by one pre-registered path: Aitken's limit of
    the seed-set mean of the local slopes (`windows`), its standard error a delete-one jackknife over the sets, its
    band widened by the remainder (the limit's change over the last step). The mean's last three differences share a
    sign and both their ratios are below 1 by more than their own jackknife bands (the precondition, asserted). The
    limit conforms to ``derived`` and rejects each of ``others`` (competing exponents) with power."""
    steps = _steps(curves, sizes)
    n = len(steps)
    assert n >= 2, "a spread needs two or more seed sets"
    v = steps.mean(0)
    jackknife = [steps[np.arange(n) != i].mean(0) for i in range(n)]

    def spread(values):
        return math.sqrt((n - 1) / n * float(np.sum((np.asarray(values) - np.mean(values)) ** 2)))
    ratios = _ratios(v)
    bands = float(stats.t.ppf((1 + LEVEL) / 2, n - 1)) * np.array([spread(r) for r in zip(*map(_ratios, jackknife))])
    assert np.all(ratios + bands < 1), f"not geometric: ratios {ratios} + bands {bands} of {v}"
    limit = _aitken(v)
    mean = Mean(limit, spread([_aitken(w) for w in jackknife]), n - 1, abs(limit - _aitken(v[:-1])))
    assert mean.conforms(derived), (mean, derived, v)
    for other in others:
        if other != derived:
            assert mean.rejects(other, at=derived), (mean, derived, other)
