"""HyperP's normalised sphere step at a dominant mean: the run-long condition's small-angle reading
(`run_dominance.SMALL_ANGLE_SPHERE`) through `sde.schedule`, executed by the shipped `EngineOptimizer` on the sphere
(`experiments.sphere_mean_dominant`).

The engine derives Muon's B/D rule on the sphere and reads the condition as the flat run at the declared angle. The
executed arrival cusp at D/B x16 drifts the surrogate's way, no further than it predicts, and inside the slope
tolerance whether the condition passes or fails (there it is conservative, findings 2026-11-17); the rule times
(B/D)^0.1 leaves the tolerance and wrong rules break the loss law. The condition is not evaluated without a declared
angle, past the small-angle validity or on any other manifold."""
import dataclasses
import math

import pytest

from experiments.muon_mean_dominant import (ARMS, BASE, BETAS, FILTER, PATHS, RESOLUTION, RULE, THRESHOLD,
                                            breaks, location_error, null_locations, predicted_error, shifts)
from experiments.sphere_mean_dominant import SETUPS
from tensor_engine.calculus import Manifold, Stiefel
from tensor_engine.linear_lag import SLOPE_TOLERANCE
from tensor_engine.run_dominance import RUN_LONG_DOMINANCE, SMALL_ANGLE_SPHERE, rule_condition, run_dominance
from tensor_engine.sde import CertificateStatus, Exposure
from tests.test_muon_mean_dominant import EXPECTED, _calibrated

pytestmark = pytest.mark.usefixtures("one_thread")

X16 = tuple(points[-1] for points in PATHS.values())
WRONG = f"rule (B/D)^{RESOLUTION:+}"     # (B/D)^-0.1 overshoots the cusp at x16: `arrival` cannot locate it


@pytest.mark.parametrize("name, holds", [("passing 32x32", True), ("failing 32x32", False)])
def test_schedule_reads_the_sphere_as_the_flat_run_at_small_angle(name, holds):
    """On the sphere `sde.schedule` derives the flat setup's B/D rule and attaches the run-long condition, read under
    the small-angle premise: the flat run's reading at the same A / sigma (passed on the derived ratio, failed with the
    crossover on the measurement's)."""
    setup = SETUPS[name]
    assert setup.rule == RULE
    for path in PATHS:
        status = {s.name: s for s in setup.render(BASE, path).rule.response_status}[RUN_LONG_DOMINANCE.name]
        condition = setup.condition(path)
        flat = run_dominance(FILTER, setup.training(path), Exposure())
        assert status.status is (CertificateStatus.PASSED if holds else CertificateStatus.FAILED)
        assert status.reading == condition.reading and condition.holds is holds
        assert (condition.reading, condition.worst) == (flat.reading, flat.worst)
        assert SMALL_ANGLE_SPHERE in condition.stated.entails


def test_the_sphere_is_read_only_at_a_declared_small_angle():
    """No declared angle, or one past the validity 1 - cos theta_0 <= tolerance (the large-angle run): not evaluated,
    saying why; just inside it the reading stands. Other manifolds (per-row spheres, raw and tangent steps, Stiefel)
    are not modelled."""
    setup = SETUPS["passing 32x32"]
    training, data = setup.training("fixed_batch"), setup.data
    edge = math.acos(1 - SLOPE_TOLERANCE)

    def at(angle, on=data):
        return rule_condition(on, dataclasses.replace(training, start_angle=angle), BETAS, Exposure())

    absent, large = at(None), at(edge * 1.001)
    assert absent.holds is None and "start_angle" in absent.reading
    assert large.holds is None and "large-angle" in large.reading and "maths track" in large.reading
    assert at(edge * 0.999).holds is True
    for other in (Manifold(per="row"), Manifold(step="raw"), Manifold(step="tangent"), Stiefel()):
        refused = at(0.1, dataclasses.replace(data, manifold=other))
        assert refused.holds is None and other.description in refused.reading


def _within_prediction(setup, seed_set):
    """At D/B x16 on each path the executed cusp error lies between the surrogate's prediction and 0 (drifts its
    way, no further) and inside the slope tolerance."""
    for c in X16:
        error = location_error(setup, "rule", c, seed_set)
        assert predicted_error(setup, c) <= error < 0 and abs(error) <= SLOPE_TOLERANCE


def test_executed_sphere_arrival_follows_the_engines_exponent():
    """The executed arrival cusp on the sphere (`muon_mean_dominant.arrival`) where the condition passes: within the
    prediction (`_within_prediction`); its null (base vs base on independent seeds) is centred. Control: the rule
    times (B/D)^0.1 leaves the tolerance."""
    setup = SETUPS["passing 32x32"]
    null = null_locations(setup, 0)
    assert abs(null.mean()) <= THRESHOLD * null.std(ddof=1) / math.sqrt(len(null))
    _within_prediction(setup, 0)
    assert all(abs(location_error(setup, WRONG, c, 0)) > SLOPE_TOLERANCE for c in X16)


@pytest.mark.slow
@pytest.mark.parametrize("name, seed_set", [("passing 32x32", 1), ("passing 32x32", 2), ("passing 32x96", 0)])
def test_sphere_arrival_on_independent_seed_sets_and_a_rectangular_shape(name, seed_set):
    """`test_executed_sphere_arrival_follows_the_engines_exponent` on two more seed sets and at 32x96."""
    setup = SETUPS[name]
    assert all(setup.condition(path).holds for path in PATHS)
    _within_prediction(setup, seed_set)
    assert all(abs(location_error(setup, WRONG, c, seed_set)) > SLOPE_TOLERANCE for c in X16)


@pytest.mark.slow
def test_sphere_rule_keeps_the_law_and_wrong_rules_break_it():
    """One octave below the optimum the derived lr keeps the mean log final loss on the sphere (calibrated on
    base-vs-base reruns) while lr ~ sqrt(B/D), constant lr and the rule times (B/D)^(+-0.1) break it."""
    setup = SETUPS["passing 32x32"]
    _calibrated(setup, 0)
    assert {arm: breaks(shifts(setup, arm, 0)) for arm in ARMS} == EXPECTED


@pytest.mark.slow
@pytest.mark.parametrize("seed_set", (0, 1, 2))
def test_where_the_sphere_condition_fails_the_law_still_holds(seed_set):
    """The condition is conservative on the sphere: where it fails the executed cusp stays within the prediction
    (`_within_prediction`), so inside the slope tolerance. The detector's power is the wrong rule's arm."""
    failing = SETUPS["failing 32x32"]
    assert not any(failing.condition(path).holds for path in PATHS)
    _within_prediction(failing, seed_set)
