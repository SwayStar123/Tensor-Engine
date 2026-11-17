"""Whether a normalised fixed-memory step's update ~ B/D reading at a dominant filtered mean holds through the run.

At a dominant mean the rule is lr = h - r: the update ~ h = B/D on the iso-horizon family. A step normalised by its
filtered state moves a fixed distance per step there, so the iterate approaches W* linearly in t and the force decays
with it: a run that starts mean-dominant can end noise-dominant. Surrogate: `linear_lag`'s run with the ``rms``
normaliser, the state's own RMS sqrt((E u)^2 + Var u), which holds both limits (update ~ B/D mean-dominant, sqrt(B/D)
noise-dominant). Its arrival lr is the best among runs whose mean iterate does not pass W* (at a dominant mean the
cusp where the run just reaches W*; past it the loss is set by the overshoot). Per entry in units sigma / (h sqrt(B))
that update is eta / y_0 times a constant fixed along the family (y_0 = A sqrt(B) / sigma), so its exponent in B/D is
the slope of log (eta / y_0) on log (B/D), read inside the declared box.

On a fixed-radius sphere with a normalised step (HyperP) the run is read in tangent coordinates at small angle
(`SMALL_ANGLE_SPHERE`): there the retraction is the identity to first order and removes the radial direction, so the
step is the flat run on the nm - 1 tangent directions.
"""
from __future__ import annotations

import math

import numpy as np

from .assumptions import Stated
from .calculus import Manifold
from .exponents import Mono
from .linear_filter import Filter
from .linear_lag import SLOPE_TOLERANCE, STEP_BUDGET, numeric, optimum
from .response_correction import ResponseCondition, at_data, box_corners, declared_filter, ranges_of, unread

NAME = "run-long mean dominance"
FACTORS = (1, 2, 4)         # the slope's points from each corner into the box, as `linear_lag.slope_lin`'s batches
MEMORIES = 1                # adopted: a slope point's least run, in filter memories (`duration_ladder`'s bottom)

RUN_LONG_DOMINANCE = Stated(
    NAME,
    "The update ~ B/D reading at a dominant mean must hold through the run, as the force decays when the iterate "
    "relaxes. Read on the RMS-normalised step's exact mean-field recursion on the frozen isotropic quadratic "
    "(`run_dominance`): the arrival lr's exponent in B/D at each corner, from points inside the declared box of at "
    "least one filter memory, within the slope tolerance of 1. It certifies the arrival cusp, not the loss argmin "
    "past it nor the final-loss law at or above it; the readout's own constants are not read.")


SMALL_ANGLE_SPHERE = Stated(
    "small-angle sphere run",
    "On the per-matrix Frobenius sphere of radius R with a normalised step (lr R per step, then retracted), the run is "
    "read in tangent coordinates x = R theta at the target W*: to first order in the angle the retraction is the "
    "identity on the tangent part and removes the radial one, so the step is the flat RMS-normalised run on the nm - 1 "
    "tangent directions. The gradient's radial share is premised O(theta) along the run (the loss's minimiser on the "
    "sphere, curvature h; a minimiser off it leaves an O(1) radial gradient that takes the normalised step's size and "
    "is not modelled). The declared A / sigma is read as the tangent gradient's, so y_0 and the arrival exponent are "
    "the flat run's. Neglected, relative O(theta_0^2): the force's sin theta / theta, the fresh gradient's tangent "
    "share cos(theta / 2) and a stale filtered gradient's cos phi (phi at most theta_0 within the filter's memory). "
    "Valid where 1 - cos theta_0, the largest, is within the slope tolerance (adopted, not derived: their effect on the "
    "exponent is not computed); past it (the large-angle run) refused, open on the maths track. Executed (findings "
    "2026-11-17) the sphere drifts as the flat Frobenius-normalised step does, and both, like the exact polar factor, "
    "far less than the run this reads: for an exactly normalised step the reading is conservative.")


def _unevaluated(why: str) -> ResponseCondition:
    return ResponseCondition(Stated(NAME, f"Not evaluated: {why}."), None, f"not evaluated: {why}")


def _slope_points(corner: dict, ranges: dict) -> list[dict]:
    """The slope's points from ``corner`` inside the box: B times `FACTORS` into the batch range (up from its low end,
    down from its high one) that fit in it, else D into the tokens range; empty where neither has a range."""
    for axis in ("batch", "tokens"):
        low, high = ranges[axis]
        if low < high:
            up = corner[axis] == low
            points = [{**corner, axis: corner[axis] * f if up else corner[axis] / f} for f in FACTORS]
            return [p for p in points if low <= p[axis] <= high]
    return []


class _Point:
    """A point of the ranges at the parameter's data: its y_0, steps and raw B/D."""

    def __init__(self, training, exposure, point: dict):
        share, ratio = at_data(training, exposure, point)
        self.y0, self.steps = ratio * math.sqrt(share * point["batch"]), round(point["tokens"] / point["batch"])
        self.batch_per_token = point["batch"] / point["tokens"]


def _exponent(filter_: Filter, points: list[_Point]) -> float:
    """The least-squares slope of log (eta / y_0) at the arrival lr on log (B/D) over ``points``."""
    update = [optimum(filter_, p.y0, p.steps, rms=True) - math.log2(p.y0) for p in points]
    return float(np.polyfit([math.log2(p.batch_per_token) for p in points], update, 1)[0])


def _span(values: list[float]) -> str:
    low, high = min(values), max(values)
    return f"{low:.3f}" if f"{low:.3f}" == f"{high:.3f}" else f"{low:.3f} to {high:.3f}"


def run_dominance(filter_: Filter | None, training, exposure, theta: float = SLOPE_TOLERANCE) -> ResponseCondition:
    """`RUN_LONG_DOMINANCE` at every corner of ``training``'s ranges (an `sde.TrainingScale` at the parameter's data,
    ``exposure`` its `sde.Exposure`): passed where each corner's exponent is within ``theta`` of 1; the reading
    carries the exponents (failed: how far the rule is off)."""
    why = unread(training, exposure)
    if why is None and training.displacement != Mono():
        why = "the surrogate reads a fixed offset |W0 - W*|, the displacement is stated to scale"
    if why is None and not numeric(filter_):
        why = f"the momentum filter {filter_} is not numeric at the base betas"
    ranges = {} if why else ranges_of(training)
    corners = [] if why else box_corners(training)
    slopes = [[_Point(training, exposure, p) for p in _slope_points(c, ranges)] for c in corners]
    if why is None and any(len(points) < 2 for points in slopes):
        why = "the box has no batch or tokens range to read a slope in (a single B/D)"
    shortest = math.ceil(MEMORIES / (1 - filter_.slowest)) if why is None else 0
    steps = [p.steps for points in slopes for p in points]
    if why is None and min(steps) < shortest:
        why = f"a slope point runs {min(steps)} steps, under one filter memory ({shortest})"
    if why is None and max(steps) > STEP_BUDGET:
        why = f"a slope point runs {max(steps)} steps, past the {STEP_BUDGET} evaluated at rule time"
    if why is not None:
        return _unevaluated(why)
    try:
        exponents = [_exponent(filter_, points) for points in slopes]
    except ValueError as refused:
        return _unevaluated(str(refused))
    rows = [f"{', '.join(f'{a} {v:g}' for a, v in c.items())}: arrival exponent {e:.3f}"
            for c, e in zip(corners, exponents)]
    holds = all(abs(e - 1) <= theta for e in exponents)
    reading = (f"B/D to {theta:g}: arrival cusp's exponent {_span(exponents)}" if holds else
               f"crossover: arrival cusp's exponent {_span(exponents)}, outside {theta:g} of 1")
    return ResponseCondition(Stated(NAME, f"{RUN_LONG_DOMINANCE.statement} {'; '.join(rows)}."), holds, reading,
                             max(exponents, key=lambda e: abs(e - 1)))


def rule_condition(data, training, betas, exposure) -> ResponseCondition:
    """`run_dominance` on ``data``'s (a `calculus.TransformRuleData`) declared filter at the base ``betas``; on a
    renormalising manifold only the per-matrix sphere's normalised step at a small declared starting angle
    (`SMALL_ANGLE_SPHERE`)."""
    if data.manifold is None:
        return run_dominance(declared_filter(data, betas), training, exposure)
    sphere = data.manifold
    if sphere != Manifold():
        return _unevaluated(f"the {sphere.description} retracts the step to a fixed set, whose run is modelled only "
                            "for the per-matrix sphere's normalised step")
    angle = training.start_angle
    if angle is None:
        return _unevaluated("the sphere's run is read at small angle, and the starting angle to the target "
                            "(`TrainingScale.start_angle`) is not declared")
    if 1 - math.cos(angle) > SLOPE_TOLERANCE:
        return _unevaluated(f"the starting angle {angle:g} has 1 - cos theta_0 = {1 - math.cos(angle):.3g} past "
                            f"{SLOPE_TOLERANCE:g}: the large-angle sphere run is not modelled (maths track)")
    flat = run_dominance(declared_filter(data, betas), training, exposure)
    if flat.holds is None:
        return flat
    stated = Stated(NAME, f"At starting angle {angle:g} on the sphere: {flat.stated.statement}",
                    entails=(SMALL_ANGLE_SPHERE,))
    return ResponseCondition(stated, flat.holds, flat.reading, flat.worst)
