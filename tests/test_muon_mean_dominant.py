"""Fixed-memory Muon's mean-dominated B/D schedule and its run-long dominance condition (`run_dominance`), through the
shipped `EngineOptimizer` (`experiments.muon_mean_dominant`).

The rule certifies the optimal lr's exponent: where the condition passes (the ratio it derives) the executed
optimum's location follows the engine's exponent within the slope tolerance at D/B x16 on both paths, and a wrong
exponent fails the same assertion. Below the optimum (one octave under) the derived lr also keeps the mean log final
loss to within half an exponent error of `RESOLUTION` at D/B x4 and x16, while lr ~ sqrt(B/D), constant lr and the
rule times (B/D)^(+-0.1) break it (calibrated on base-vs-base reruns); at and above the optimum the final-loss law is
not claimed (an overshoot fixed in steps sets it). On the O10b measurement's setup (doubled until the engine reads it
mean-dominant at init) the condition fails and the rule's executed exponent error grows."""
import dataclasses
import math

import numpy as np
import pytest
from scipy.stats import chi2

from experiments.muon_mean_dominant import (ARMS, BASE, CHAIN, FILTER, NULL_PAIRS, PATHS, RESOLUTION, RULE, SETUPS,
                                            THRESHOLD, breaks, location_error, null_z, shifts)
from experiments.fuzz.quadratic import Condition, Quadratic, render
from tensor_engine import Mono
from tensor_engine.calculus import Elementwise, Orthogonal, transform_rule_data
from tensor_engine.linear_lag import SLOPE_TOLERANCE
from tensor_engine.run_dominance import RUN_LONG_DOMINANCE, rule_condition, run_dominance
from tensor_engine.sde import (CertificateStatus, Exposure, FIXED_MEAN_DOMINATED_RESPONSE,
                               SPECTRAL_MEAN_DOMINATED_RESPONSE, TrainingScale, schedule)

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.parametrize("name, holds", [("passing 32x32", True), ("failing 32x32", False)])
def test_schedule_derives_the_rule_and_attaches_the_condition(name, holds):
    """`sde.schedule` reads both setups mean-dominated at the base (lr ~ B/D, the spectral premise) and attaches the
    run-long condition over each path's box: passed on the derived ratio (every corner's exponent within the slope
    tolerance of 1), failed with the crossover reading (an exponent between 1/2 and 1 - tolerance) on the
    measurement's."""
    setup = SETUPS[name]
    for path in PATHS:
        rule = render(CHAIN, setup.quad, BASE, BASE, setup.training(path)).rule
        assert (rule.lr.get("batch"), rule.lr.get("tokens")) == (RULE.get("batch"), RULE.get("tokens"))
        assert SPECTRAL_MEAN_DOMINATED_RESPONSE in rule.assumes
        status = {s.name: s for s in rule.response_status}[RUN_LONG_DOMINANCE.name]
        condition = setup.condition(path)
        assert status.status is (CertificateStatus.PASSED if holds else CertificateStatus.FAILED)
        assert status.reading == condition.reading and condition.holds is holds
        if holds:
            assert condition.reading.startswith("B/D") and abs(condition.worst - 1) <= SLOPE_TOLERANCE
        else:
            assert condition.reading.startswith("crossover") and 0.5 < condition.worst < 1 - SLOPE_TOLERANCE


def test_the_surrogate_reads_both_limits_at_a_single_point():
    """At one (B, D) the exponent is the surrogate's slope below it: deep in the noise 1/2 (`linear_lag`'s regime,
    long runs), so the condition fails and says how far off B/D is; far above it 1, and it passes."""
    point = Condition(64, 512)
    quiet = run_dominance(FILTER, Quadratic(ratio=1e-3).training((point,), point), Exposure())
    assert quiet.holds is False and quiet.worst == pytest.approx(0.5, abs=SLOPE_TOLERANCE)
    loud = run_dominance(FILTER, Quadratic(ratio=1e3).training((point,), point), Exposure())
    assert loud.holds is True and loud.worst == pytest.approx(1.0, abs=1e-3)


def test_an_entrywise_mean_dominated_row_carries_the_condition():
    """The mechanism is the normalised step's, not the spectral readout's: fixed-memory Adam at a dominant mean
    derives B/D under `FIXED_MEAN_DOMINATED_RESPONSE` and carries the run-long condition, evaluated on its filter."""
    scale = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                          mean_noise_ratio=100)
    result = schedule(Elementwise(memory_class="fixed"), scale, betas=(0.9, 0.99))
    assert FIXED_MEAN_DOMINATED_RESPONSE in result.assumes and result.lr == Mono.of(batch=1, tokens=-1)
    (status,) = [s for s in result.response_status if s.name == RUN_LONG_DOMINANCE.name]
    assert status.status is not CertificateStatus.UNCHECKED


def test_the_condition_is_unchecked_without_what_it_reads():
    training = SETUPS["passing 32x32"].training("fixed_batch")
    for unread in (dataclasses.replace(training, mean_noise_ratio=None),
                   dataclasses.replace(training, displacement=Mono.of(tokens="-1/2"))):
        assert run_dominance(FILTER, unread, Exposure()).holds is None
    sphere = dataclasses.replace(transform_rule_data(Orthogonal(momentum=0.95)), own_readout=False)
    assert rule_condition(sphere, training, None, Exposure()).holds is None


def _calibrated(setup, seed_set):
    """The null's z under the threshold and its mean z^2 that of a unit normal (chi2_n / n's central 99.8%)."""
    null = null_z(setup, seed_set)
    low, high = (chi2.ppf(q, NULL_PAIRS) / NULL_PAIRS for q in (0.001, 0.999))
    assert np.abs(null).max() <= THRESHOLD
    assert np.all((low <= (null ** 2).mean(0)) & ((null ** 2).mean(0) <= high))


EXPECTED = {arm: arm != "rule" for arm in ARMS}


def _verdicts(setup, seed_set):
    return {arm: breaks(shifts(setup, arm, seed_set)) for arm in ARMS}


def test_derived_lr_keeps_the_law_where_the_condition_passes_and_wrong_rules_break_it():
    setup = SETUPS["passing 32x32"]
    _calibrated(setup, 0)
    assert _verdicts(setup, 0) == EXPECTED


@pytest.mark.slow
@pytest.mark.parametrize("name, seed_set", [("passing 32x32", 1), ("passing 32x32", 2), ("passing 32x96", 0)])
def test_verdicts_hold_on_independent_seed_sets_and_a_rectangular_shape(name, seed_set):
    assert SETUPS[name].condition("fixed_batch").holds and SETUPS[name].condition("fixed_tokens").holds
    _calibrated(SETUPS[name], seed_set)
    assert _verdicts(SETUPS[name], seed_set) == EXPECTED


@pytest.mark.slow
@pytest.mark.parametrize("shape", ["32x32", "32x96"])
def test_where_the_condition_fails_the_rule_misses_the_optimum(shape):
    """Negative control: on the measurement's setup (doubled until the engine reads it mean-dominant at init) the
    condition fails, and the executed optimum's location (`arrival`) leaves the slope tolerance at D/B x16 (measured
    -0.032 at 32x32; the surrogate reads -0.035 there). Below the optimum the rule's exponent error on the mean log
    loss exceeds the passing setup's by more than `THRESHOLD` standard errors, with the sign of an lr too large as the
    run leaves dominance (measured +0.020 against +0.006 at 32x32, both inside `RESOLUTION` / 2: the below-optimum
    statistic does not break there)."""
    failing, passing = SETUPS[f"failing {shape}"], SETUPS[f"passing {shape}"]
    assert not any(failing.condition(path).holds for path in PATHS)
    assert all(abs(location_error(failing, "rule", points[-1], 0)) > SLOPE_TOLERANCE for points in PATHS.values())
    _calibrated(failing, 0)
    drift, held = shifts(failing, "rule", 0), shifts(passing, "rule", 0)
    for c in (points[-1] for points in PATHS.values()):
        gap = drift[c].exponent_error - held[c].exponent_error
        assert drift[c].exponent_error > 0 and gap > THRESHOLD * math.hypot(drift[c].exponent_se, held[c].exponent_se)


WRONG = f"rule (B/D)^{RESOLUTION:+}"


@pytest.mark.slow
@pytest.mark.parametrize("seed_set", (0, 1, 2))
def test_executed_optimum_follows_the_engines_exponent(seed_set):
    """Operating point at the optimum: the executed optimum (the cusp where the straight approach reaches W*,
    `arrival`) at the base and at D/B x16 on each path; its shift reads the optimal lr's exponent within the slope
    tolerance of the engine's. Control: under the rule times (B/D)^0.1 the same assertion fails (it reads -0.1)."""
    setup = SETUPS["passing 32x32"]
    assert all(setup.condition(path).holds for path in PATHS)
    for c in (points[-1] for points in PATHS.values()):
        assert abs(location_error(setup, "rule", c, seed_set)) <= SLOPE_TOLERANCE
        assert abs(location_error(setup, WRONG, c, seed_set)) > SLOPE_TOLERANCE
