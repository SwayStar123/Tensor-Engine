"""Measured slopes on the user's module (`validate.module_conformance`) with tolerances from a calibrated null: the
spread of each slope over independent seed sets at the same widths, read through Student's t."""
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import integrate, stats

from tensor_engine.solve import evaluate
from tensor_engine.validate import module_conformance

SETS = 8        # independent seed sets per null: enough for every detector here to reach POWER (`Mean.rejects`)
LEVEL = 0.997   # two-sided coverage of the null band
POWER = 0.99    # the least chance a detector has of firing at its competing exponent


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


def predicted(derivation, scales: dict, axis: str = "width") -> dict:
    """{(quantity, tensor): exponent along ``axis``} of the derivation's graph with ``scales`` replacing some
    parameters' (sigma, mu): what the engine predicts for a deliberately wrong rule (`solve.evaluate`)."""
    a = replace(derivation.assumptions, propagation=None, grown_starts=None)
    e = evaluate(derivation.graph, {**derivation.scales, **scales}, a, derivation.evaluated_factors)
    return {**{("forward", name): float(m.get(axis)) for name, m in e.forward.items() if m is not None},
            **{("delta", name): float(m.get(axis)) for name, m in e.delta.items() if m is not None}}


def shifted(derivation, name: str, lr) -> dict:
    """``name``'s scales with its lr exponent moved by ``lr`` (every step is linear in the lr: mu moves with it)."""
    s = derivation.scales[name]
    return {name: replace(s, mu=s.mu + lr, grown=s.mu + lr)}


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
    """The engine's exponent is the limit of a finite-size measurement: each seed set's slopes between successive
    ``sizes`` are extrapolated (`extrapolate`), and the mean of those limits is within ``derived``'s band and rejects
    each of ``others`` (competing exponents) with power."""
    assert len(curves) >= 2, "a spread needs two or more seed sets"
    slopes = np.diff(np.log(np.asarray(curves, dtype=float)), axis=1) / np.diff(np.log(np.asarray(sizes, dtype=float)))
    mean = Mean.of([extrapolate(row) for row in slopes])
    assert mean.within(derived), (mean, derived)
    for other in others:
        if other != derived:
            assert mean.rejects(other, at=derived), (mean, derived, other)


SEEDS_PER_SET = 3      # seeds averaged inside one seed set of a curve measured at several sizes
