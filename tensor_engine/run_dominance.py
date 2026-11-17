"""Whether a normalised fixed-memory step's update ~ B/D reading at a dominant filtered mean holds through the run.

At a dominant mean the rule is lr = h - r: the update (lr times the step's own scale r) ~ h = B/D on the iso-horizon
family. The reading is decided at the base ratio, but a step normalised by its filtered state moves a fixed distance
per step there, so the iterate approaches W* linearly in t and the force decays with it: a run that starts
mean-dominant can end noise-dominant. Surrogate: `linear_lag`'s run with the ``rms`` normaliser, the state's own RMS
sqrt((E u)^2 + Var u), which holds both limits (update ~ B/D mean-dominant, sqrt(B/D) noise-dominant). Per entry in
units sigma / (h sqrt(B)) the optimal update is eta* / y_0 times a constant fixed along the family (y_0 = A sqrt(B) /
sigma), so its exponent in B/D is the slope of log (eta* / y_0) on log (B/D). On the iso-horizon family y_0^2 K is
fixed, so the surrogate reads B/D only. The reading passes where that exponent stays within the slope tolerance of
h's 1 at every corner of the ranges.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .assumptions import Stated
from .exponents import Mono
from .linear_filter import Filter
from .linear_lag import SLOPE_TOLERANCE, STEP_BUDGET, numeric, optimum
from .response_correction import ResponseCondition, at_data, declared_filter, unread

NAME = "run-long mean dominance"
FACTORS = (1, 2, 4)         # the slope's points from each corner, as `linear_lag.slope_lin`'s batches

RUN_LONG_DOMINANCE = Stated(
    NAME,
    "The update ~ B/D reading at a dominant filtered mean (lr = h - r) must hold over the whole run, not only at "
    "init: the normalised step moves a fixed distance per step, so the force decays as the iterate relaxes and the "
    "filtered state can leave mean dominance within the run. Read on the RMS-normalised step's exact mean-field "
    "recursion on the frozen isotropic quadratic (`linear_lag` with its ``rms`` normaliser: the declared filter, "
    "state zero at init, the update optimal per point among runs whose mean iterate does not pass W*): the optimal "
    "update's exponent in B/D at each corner of the ranges (B times 1, 2, 4 into the batch range, else D into the "
    "tokens range, else B down), against h's 1 within the slope tolerance. It certifies the optimal lr's exponent (at "
    "a dominant mean a cusp at eta K = y_0), not the final-loss law at or above the optimum: that is set after the "
    "iterate reaches W*, by an overshoot fixed in steps (~ eta / (1 - beta)), which no power of B/D keeps. The "
    "readout's own constants (sign, the polar factor's partial noise pass) are not read; a spectral readout's "
    "per-direction dominance is a separate check.")


def _unevaluated(why: str) -> ResponseCondition:
    return ResponseCondition(Stated(NAME, f"Not evaluated: {why}."), None, f"not evaluated: {why}")


def _slope_points(corner: dict, ranges: dict) -> list[dict]:
    """The slope's points from ``corner``: B times `FACTORS` into the batch range, else D into the tokens range (up
    from a low end, down from a high one), else B down."""
    for axis in ("batch", "tokens"):
        low, high = ranges[axis]
        if low < high:
            up = corner[axis] == low
            return [{**corner, axis: corner[axis] * f if up else corner[axis] / f} for f in FACTORS]
    return [{**corner, "batch": corner["batch"] / f} for f in FACTORS]


class _Point:
    """A point of the ranges at the parameter's data: its y_0, steps and raw B/D."""

    def __init__(self, training, exposure, point: dict):
        share, ratio = at_data(training, exposure, point)
        self.y0, self.steps = ratio * math.sqrt(share * point["batch"]), round(point["tokens"] / point["batch"])
        self.batch_per_token = point["batch"] / point["tokens"]


def _exponent(filter_: Filter, points: list[_Point]) -> float:
    """The least-squares slope of log (eta* / y_0) on log (B/D) over ``points``."""
    update = [optimum(filter_, p.y0, p.steps, rms=True) - math.log2(p.y0) for p in points]
    return float(np.polyfit([math.log2(p.batch_per_token) for p in points], update, 1)[0])


def run_dominance(filter_: Filter | None, training, exposure, theta: float = SLOPE_TOLERANCE) -> ResponseCondition:
    """`RUN_LONG_DOMINANCE` at every corner of ``training``'s ranges (an `sde.TrainingScale` at the parameter's data,
    ``exposure`` its `sde.Exposure`): passed where each corner's exponent is within ``theta`` of 1; the reading
    carries the exponents (failed: how far the rule is off)."""
    why = unread(training, exposure)
    if why is None and training.displacement != Mono():
        why = "the surrogate reads a fixed offset |W0 - W*|, the displacement is stated to scale"
    if why is None and not numeric(filter_):
        why = f"the momentum filter {filter_} is not numeric at the base betas"
    ranges = {axis: (low, high) for axis, low, high in training.axis_ranges}
    corners = [] if why else [dict(zip(sorted(ranges), p))
                              for p in itertools.product(*(ranges[a] for a in sorted(ranges)))]
    slopes = [[_Point(training, exposure, p) for p in _slope_points(c, ranges)] for c in corners]
    steps = [p.steps for points in slopes for p in points]
    if why is None and max(steps) > STEP_BUDGET:
        why = f"a slope point runs {max(steps)} steps, past the {STEP_BUDGET} evaluated at rule time"
    if why is None and min(steps) < 1:
        why = "a slope point runs less than one step"
    if why is not None:
        return _unevaluated(why)
    rows, exponents = [], []
    try:
        for corner, points in zip(corners, slopes):
            exponents.append(_exponent(filter_, points))
            where = ", ".join(f"{axis} {value:g}" for axis, value in corner.items())
            rows.append(f"{where}: update exponent {exponents[-1]:.3f}")
    except ValueError as refused:
        return _unevaluated(str(refused))
    holds = all(abs(e - 1) <= theta for e in exponents)
    span = f"the optimal update's exponent in B/D reads {min(exponents):.3f} to {max(exponents):.3f}"
    reading = (f"B/D to {theta:g}: {span}" if holds else
               f"crossover: {span}, outside {theta:g} of 1 (sqrt(B/D) reads 1/2)")
    return ResponseCondition(Stated(NAME, f"{RUN_LONG_DOMINANCE.statement} {'; '.join(rows)}."), holds, reading,
                             max(exponents, key=lambda e: abs(e - 1)))


def rule_condition(data, training, betas, exposure) -> ResponseCondition:
    """`run_dominance` on ``data``'s (a `calculus.TransformRuleData`) declared filter at the base ``betas``; not
    evaluated where a manifold renormalises the step."""
    if not data.own_readout:
        return _unevaluated("a manifold renormalises the step and retracts it to a fixed radius, so the force decays "
                            "with the angle to W* on the manifold, which the unconstrained quadratic surrogate does "
                            "not model")
    return run_dominance(declared_filter(data, betas), training, exposure)
