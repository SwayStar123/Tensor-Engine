"""HyperP's normalised sphere step at a dominant mean, executed by the shipped `EngineOptimizer` on the sphere
(`experiments.sphere_mean_dominant`).

The engine derives Muon's B/D rule on the sphere and leaves the run-long condition unchecked: a retracting manifold
needs a sphere surrogate. Executed, the arrival cusp at D/B x16 follows the derived exponent within the slope tolerance
and the rule times (B/D)^0.1 leaves it (fast: the higher ratio, seed set 0; slow: two more seed sets, 32x96 and the
lower ratio); one octave below the optimum wrong rules break the loss law (slow)."""
import dataclasses
import math

import pytest

from experiments.muon_mean_dominant import (ARMS, BASE, BETAS, PATHS, RESOLUTION, RULE, THRESHOLD, breaks,
                                            location_error, null_locations, shifts)
from experiments.sphere_mean_dominant import SETUPS
from tensor_engine.calculus import Manifold, Stiefel
from tensor_engine.linear_lag import SLOPE_TOLERANCE
from tensor_engine.run_dominance import RUN_LONG_DOMINANCE, rule_condition
from tensor_engine.sde import CertificateStatus, Exposure
from tests.test_muon_mean_dominant import EXPECTED, _calibrated

pytestmark = pytest.mark.usefixtures("one_thread")

X16 = tuple(points[-1] for points in PATHS.values())
WRONG = f"rule (B/D)^{RESOLUTION:+}"     # (B/D)^-0.1 overshoots the cusp at x16: `arrival` cannot locate it


def test_the_sphere_derives_the_rule_and_leaves_the_run_long_condition_unchecked():
    """`sde.schedule` derives the flat setup's B/D rule on the sphere, its run-long condition unchecked for want of a
    surrogate on the manifold; every renormalising manifold is refused, naming it."""
    setup = SETUPS["passing 32x32"]
    training = setup.training("fixed_batch")
    assert setup.rule == RULE
    status = {s.name: s for s in setup.render(BASE, "fixed_batch").rule.response_status}[RUN_LONG_DOMINANCE.name]
    assert status.status is CertificateStatus.UNCHECKED and "surrogate on that manifold" in status.reading
    for manifold in (Manifold(), Manifold(per="row"), Manifold(step="raw"), Manifold(step="tangent"), Stiefel()):
        refused = rule_condition(dataclasses.replace(setup.data, manifold=manifold), training, BETAS, Exposure())
        assert refused.holds is None and manifold.description in refused.reading


def _follows_the_rule(setup, seed_set):
    """At D/B x16 on each path the executed cusp error is inside the slope tolerance and the wrong rule's outside."""
    for c in X16:
        assert abs(location_error(setup, "rule", c, seed_set)) <= SLOPE_TOLERANCE
        assert abs(location_error(setup, WRONG, c, seed_set)) > SLOPE_TOLERANCE


def test_executed_sphere_arrival_follows_the_derived_exponent():
    """The executed arrival cusp on the sphere (`muon_mean_dominant.arrival`) follows the derived B/D exponent; its
    null (base vs base on independent seeds) is centred."""
    setup = SETUPS["passing 32x32"]
    null = null_locations(setup, 0)
    assert abs(null.mean()) <= THRESHOLD * null.std(ddof=1) / math.sqrt(len(null))
    _follows_the_rule(setup, 0)


@pytest.mark.slow
@pytest.mark.parametrize("name, seed_set", [("passing 32x32", 1), ("passing 32x32", 2), ("passing 32x96", 0),
                                            ("failing 32x32", 0), ("failing 32x32", 1), ("failing 32x32", 2)])
def test_sphere_arrival_on_more_seed_sets_shapes_and_the_lower_ratio(name, seed_set):
    """As above on two more seed sets, at 32x96, and at the ratio where the flat condition fails."""
    _follows_the_rule(SETUPS[name], seed_set)


@pytest.mark.slow
def test_sphere_rule_keeps_the_law_and_wrong_rules_break_it():
    """One octave below the optimum the derived lr keeps the mean log final loss on the sphere (calibrated on
    base-vs-base reruns) while lr ~ sqrt(B/D), constant lr and the rule times (B/D)^(+-0.1) break it."""
    setup = SETUPS["passing 32x32"]
    _calibrated(setup, 0)
    assert {arm: breaks(shifts(setup, arm, 0)) for arm in ARMS} == EXPECTED
