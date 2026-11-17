"""Fixed-memory Muon's mean-dominated B/D schedule and its run-long dominance condition (`run_dominance`), through the
shipped `EngineOptimizer` (`experiments.muon_mean_dominant`).

Where the condition passes (the ratio it derives) the derived lr keeps the mean log final loss to within half an
exponent error of `RESOLUTION` on both paths, D/B x4 and x16, while lr ~ sqrt(B/D), constant lr and the rule times
(B/D)^(+-0.1) break it; the statistic is calibrated on base-vs-base reruns. On the O10b measurement's setup the
condition fails, reads the crossover, and the B/D rule breaks."""
import dataclasses

import numpy as np
import pytest
from scipy.stats import chi2

from experiments.muon_mean_dominant import (ARMS, BASE, CHAIN, FILTER, NULL_PAIRS, PATHS, RULE, SETUPS, THRESHOLD,
                                            breaks, null_z, shifts)
from experiments.fuzz.quadratic import Condition, Quadratic, render
from tensor_engine import Mono
from tensor_engine.calculus import Orthogonal, transform_rule_data
from tensor_engine.run_dominance import RUN_LONG_DOMINANCE, local_exponents, corners, rule_condition, run_dominance
from tensor_engine.sde import CertificateStatus, Exposure, SPECTRAL_MEAN_DOMINATED_RESPONSE

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.parametrize("name, holds", [("passing 32x32", True), ("failing 32x32", False)])
def test_schedule_derives_the_rule_and_attaches_the_condition(name, holds):
    """`sde.schedule` reads both setups mean-dominated at the base (lr ~ B/D, the spectral premise) and attaches the
    run-long condition over each path's box: passed on the derived ratio, failed with the crossover reading (the
    surrogate's local lr exponents strictly between 1/2 and 1) on the measurement's."""
    setup = SETUPS[name]
    for path in PATHS:
        rule = render(CHAIN, setup.quad, BASE, BASE, setup.training(path)).rule
        assert (rule.lr.get("batch"), rule.lr.get("tokens")) == (RULE.get("batch"), RULE.get("tokens"))
        assert SPECTRAL_MEAN_DOMINATED_RESPONSE in rule.assumes
        status = {s.name: s for s in rule.response_status}[RUN_LONG_DOMINANCE.name]
        condition = setup.condition(path)
        assert status.status is (CertificateStatus.PASSED if holds else CertificateStatus.FAILED)
        assert status.reading == condition.reading and condition.holds is holds
        exponents = [e for *_, e in local_exponents(FILTER, corners(setup.training(path), Exposure()))]
        if holds:
            assert condition.reading.startswith("B/D") and min(exponents) > 0.99
        else:
            assert condition.reading.startswith("crossover") and all(0.5 < e < 0.99 for e in exponents)


def test_the_surrogate_reads_both_limits():
    """Deep in the noise the recursion's optimal lr exponent in B/D is 1/2 (`linear_lag`'s regime, long runs); far
    above it, 1."""
    points = corners(Quadratic(ratio=1e-3).training((Condition(64, 512), Condition(16, 2048)), Condition(64, 512)),
                     Exposure())
    assert local_exponents(FILTER, points)[0][2] == pytest.approx(0.5, abs=0.02)
    loud = corners(Quadratic(ratio=1e3).training((BASE, *PATHS["fixed_tokens"]), BASE), Exposure())
    assert [e for *_, e in local_exponents(FILTER, loud)] == pytest.approx([1.0], abs=1e-3)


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
@pytest.mark.parametrize("name", ["failing 32x32", "failing 32x96"])
def test_where_the_condition_fails_the_rule_breaks(name):
    """Negative control: the measurement's setup, where the condition reads the crossover, breaks the B/D rule under
    the same calibrated statistic."""
    setup = SETUPS[name]
    assert not any(setup.condition(path).holds for path in PATHS)
    _calibrated(setup, 0)
    assert breaks(shifts(setup, "rule", 0))
