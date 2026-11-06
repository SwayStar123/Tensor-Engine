"""Measured slopes with tolerances from a calibrated null: the spread of each slope over independent seed sets at the
same sizes, read through Student's t (`Mean`); on the user's module through `validate.module_conformance` (`slopes`)."""
import itertools
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import integrate, stats

from tensor_engine.assumptions import NAME_LISTS, TENSOR_LISTS, TENSOR_PAIRS
from tensor_engine.solve import evaluate
from tensor_engine.validate import SMALL_SIZES, Check, module_conformance, off

SETS = 8        # independent seed sets per null: enough for every detector here to reach POWER (`Mean.rejects`)
LEVEL = 0.997   # two-sided coverage of the null band
POWER = 0.99    # the least chance a detector has of firing at its competing exponent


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
    """A slope's mean over seed sets, its standard error and degrees of freedom."""
    value: float
    se: float
    df: float

    @classmethod
    def of(cls, measured) -> "Mean":
        return cls(float(np.mean(measured)), float(np.std(measured, ddof=1)) / math.sqrt(len(measured)),
                   len(measured) - 1)

    def __sub__(self, other: "Mean") -> "Mean":
        """The difference of two independent means (Welch-Satterthwaite degrees of freedom)."""
        se = math.hypot(self.se, other.se)
        return Mean(self.value - other.value, se, se ** 4 / (self.se ** 4 / self.df + other.se ** 4 / other.df))

    def scaled(self, factor: float) -> "Mean":
        return Mean(factor * self.value, abs(factor) * self.se, self.df)

    @property
    def band(self) -> float:
        """Half-width of the null band: the two-sided t quantile at LEVEL times the standard error."""
        return float(stats.t.ppf((1 + LEVEL) / 2, self.df)) * self.se

    def within(self, exponent: float) -> bool:
        return abs(self.value - exponent) <= self.band

    def conforms(self, exponent: float) -> bool:
        """`within` from a band no wider than the stated finite-size allowance (SMALL_SIZES): a check with no competing
        exponent to be powered against fails loudly when its band is too wide to tell anything apart."""
        assert self.band <= SMALL_SIZES, (f"underpowered: band {self.band:.3g} > allowance {SMALL_SIZES} "
                                          f"(se {self.se:.3g}, df {self.df:.3g}); add seed sets")
        return self.within(exponent)

    def sets_needed(self, exponent: float, at: float) -> int:
        """The fewest seed sets at this spread whose detector has POWER (`power`) against ``at`` from ``exponent`` and
        whose band meets the allowance (`conforms`)."""
        n = self.df + 1

        def at_sets(m):
            return Mean(self.value, self.se * math.sqrt(n / m), m - 1)
        return next(m for m in itertools.count(int(n))
                    if at_sets(m).band <= SMALL_SIZES and at_sets(m).power(exponent, at) >= POWER)

    def power(self, exponent: float, at: float) -> float:
        """The chance a slope whose mean is ``at`` lands outside ``exponent``'s band, at the measured spread: the
        noncentral t's tails, integrated over the spread's chi-square law (`stats.nct` is nan at large shifts)."""
        quantile, shift = stats.t.ppf((1 + LEVEL) / 2, self.df), abs(at - exponent) / self.se

        def inside(v):       # the band's half-width in standard errors when the spread's chi-square is v
            half = quantile * math.sqrt(v / self.df)
            return (stats.norm.cdf(half - shift) - stats.norm.cdf(-half - shift)) * stats.chi2.pdf(v, self.df)

        return 1 - integrate.quad(inside, 0, math.inf)[0]

    def rejects(self, exponent: float, *, at: float) -> bool:
        """Outside ``exponent``'s band, from a test with at least POWER against a slope at ``at`` (the competing
        exponent): an underpowered detector fails loudly rather than pass or fail by chance."""
        power = self.power(exponent, at)
        assert power >= POWER, (f"underpowered: power {power:.3f} < {POWER} against {at} from {exponent} "
                                f"(se {self.se:.3g}, df {self.df:.3g}); add seed sets")
        return not self.within(exponent)


def misses(measured: dict, engine: dict, biased=frozenset()) -> list[str]:
    """The slopes (`Mean`s by key) off the engine's exponent of the same key: outside the seed-set band (`conforms`,
    failing loudly where that band is wider than the allowance); for a key in
    ``biased`` (a finite-size bias beyond the band, recorded with its numbers in docs/findings_log.md) beyond the
    stated finite-size allowance (`validate.off` at SMALL_SIZES), or underpowered for it."""
    out = [f"{key}: {m} not at {engine[key]}" for key, m in measured.items()
           if key not in biased and not m.conforms(engine[key])]
    return out + off([Check("slope", str(key), engine[key], m.value, m.se, m.df + 1) for key, m in measured.items()
                      if key in biased], SMALL_SIZES)


def predicted(derivation, scales: dict, axis: str = "width", graph=None, **assumptions) -> dict:
    """{(quantity, tensor): exponent along ``axis``} of the derivation's graph (or ``graph``, sharing its parameter
    names: every structure-derived assumption is dropped and re-derived from it, so a derivation given such a list
    explicitly must not be read through another graph) with ``scales`` replacing some parameters' (sigma, mu) and
    ``assumptions`` some of its assumptions: what the engine predicts for a deliberately wrong rule, a competing
    reading or another graph at the same parameterization (`solve.evaluate`)."""
    derived = ("propagation", "grown_starts") + ((*NAME_LISTS, *TENSOR_LISTS, *TENSOR_PAIRS) if graph else ())
    a = replace(derivation.assumptions, **{**dict.fromkeys(derived), **assumptions})
    e = evaluate(graph or derivation.graph, {**derivation.scales, **scales}, a, derivation.evaluated_factors)
    return {**{("forward", name): float(m.get(axis)) for name, m in e.forward.items() if m is not None},
            **{("delta", name): float(m.get(axis)) for name, m in e.delta.items() if m is not None}}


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


def extrapolate(values) -> float:
    """Aitken's delta-squared limit of the last three terms of a sequence converging geometrically (local slopes at
    growing sizes)."""
    v = np.asarray(values, dtype=float)
    assert len(v) >= 3, "an extrapolation needs three or more terms"
    second = v[-1] - 2 * v[-2] + v[-3]
    return float(v[-1] if second == 0 else v[-1] - (v[-1] - v[-2]) ** 2 / second)


def limit(values) -> tuple[float, float]:
    """The extrapolated limit of a deterministic sequence and its remainder bound, the change of the estimate over the
    last step."""
    v = np.asarray(values, dtype=float)
    assert len(v) >= 4, "a remainder bound needs four or more terms"
    return extrapolate(v), abs(extrapolate(v) - extrapolate(v[:-1]))


def windows(curves, sizes) -> list[Mean]:
    """The log-log slope between each pair of successive ``sizes``, as a mean over seed sets: ``curves`` has one
    measured curve (a value per size) per independent seed set (at least two)."""
    assert len(curves) >= 2, "a spread needs two or more seed sets"
    steps = np.diff(np.log(np.asarray(curves, dtype=float)), axis=1) / np.diff(np.log(np.asarray(sizes, dtype=float)))
    return [Mean.of(steps[:, i]) for i in range(steps.shape[1])]


def approaches(curves, sizes, derived: float, *others: float) -> None:
    """The engine's exponent is the limit of a finite-size measurement: the slope between the last two ``sizes``
    (`windows`) conforms to ``derived``, or, where it sits off beyond its band, the mean of the seed sets' extrapolated
    slopes (`extrapolate`) does; the measurement rejects each of ``others`` (competing exponents) with power."""
    assert len(curves) >= 2, "a spread needs two or more seed sets"
    mean = windows(curves, sizes)[-1]
    if not mean.within(derived):
        slopes = np.diff(np.log(np.asarray(curves, dtype=float)), axis=1) / np.diff(np.log(np.asarray(sizes, dtype=float)))
        mean = Mean.of([extrapolate(row) for row in slopes])
    assert mean.conforms(derived), (mean, derived)
    for other in others:
        if other != derived:
            assert mean.rejects(other, at=derived), (mean, derived, other)


SEEDS_PER_SET = 3      # seeds averaged inside one seed set of a curve measured at several sizes
