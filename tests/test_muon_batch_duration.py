"""Fixed-memory Muon's weak-force batch / duration schedule through the shipped `EngineOptimizer`.

Trajectory invariance (`experiments.muon_batch_duration`): the derived lr keeps the final-loss law across (B, D); lr ~
B/D, constant lr and a fixed curvature break it under the same statistic, calibrated on base-vs-base reruns. Optimum
transfer (the fuzzer's calibrated `optimum.compare`): the measured optimal lr follows the derived exponent on both
paths and the controls' exponents are flagged. A fixed curvature is not flagged there (its optimal lr also moves as
the rule's along fixed_batch), so the off-family control lives in the trajectory statistic only."""
import numpy as np
import pytest

from experiments.fuzz import calibration, optimum
from experiments.fuzz.quadratic import path_exponent, ratios, render
from tensor_engine import SGD
from experiments.muon_batch_duration import (BASE, CHAIN, CONTROLS, FIXED, FORCE, SCHEDULE, THRESHOLD,
                                             TRAINING, breaks, conditions, family_z, null_z)


def test_runs_render_the_schedule():
    """The executed groups carry `sde.schedule`'s lr over its steps; off the iso-horizon family the engine refuses."""
    rule = render(CHAIN, FORCE, BASE, BASE, TRAINING).rule
    assert (rule.lr, rule.lr + rule.weight_decay) == (SCHEDULE.lr, SCHEDULE.weight_decay_decoupled)
    for condition in conditions():
        lr = render(CHAIN, FORCE, condition, BASE, TRAINING).group["lr"]
        assert lr == pytest.approx(SCHEDULE.lr.value(ratios(condition, BASE)), rel=1e-12)
    span = [c.steps for c in (BASE, *conditions())]
    assert max(span) / min(span) == 16
    family = (BASE, *conditions())
    assert len({c.tokens for c in family if c.batch == BASE.batch}) > 2      # D moves at fixed B
    assert max(len({c.batch for c in family if c.tokens == d}) for d in {c.tokens for c in family}) > 2  # B at fixed D
    assert render(CHAIN, FIXED, BASE, BASE, FIXED.training((BASE, *conditions()), BASE)).undetermined is not None


def _calibrated(seed_set):
    """The null's z stay under the threshold and its mean z^2 is that of a unit normal (within chi2_8 / 8's 0.2%)."""
    null = np.array(null_z(seed_set))
    assert np.abs(null).max() <= THRESHOLD
    assert np.all((1 / 8 <= (null ** 2).mean(0)) & ((null ** 2).mean(0) <= 4))


def _verdicts(seed_set):
    return {arm: breaks(family_z(arm, seed_set)) for arm in ("rule", *CONTROLS, "fixed curvature")}


def test_statistic_is_calibrated_on_its_null():
    _calibrated(0)


def test_derived_lr_keeps_the_final_loss_law_and_controls_break_it():
    assert _verdicts(0) == {"rule": False, **{arm: True for arm in CONTROLS}, "fixed curvature": True}


@pytest.mark.slow
@pytest.mark.parametrize("seed_set", (1, 2))
def test_verdicts_hold_on_independent_seed_sets(seed_set):
    _calibrated(seed_set)
    assert _verdicts(seed_set) == {"rule": False, **{arm: True for arm in CONTROLS}, "fixed curvature": True}


@pytest.fixture(scope="module")
def optimum_transfer():
    band = calibration.calibrated_band(SGD)
    return band, {kind: optimum.compare(CHAIN, FORCE, kind, optimum.FUZZ_STEPS, band)
                  for kind in ("fixed_tokens", "fixed_batch")}


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("kind", ("fixed_tokens", "fixed_batch"))
def test_optimal_lr_follows_the_schedule_and_flags_the_controls(optimum_transfer, kind):
    band, comparisons = optimum_transfer
    comparison = comparisons[kind]
    assert comparison.large.predicted == path_exponent(SCHEDULE.lr, kind)
    assert comparison.verdict == "consistent"
    for control in CONTROLS.values():
        assert comparison.large.against(path_exponent(control, kind)).flagged(band(comparison.large.steps))
