"""Fixed-memory Muon's weak-force batch / duration schedule through the shipped `EngineOptimizer`.

Trajectory invariance (`experiments.muon_batch_duration`, momentum 0.5 and the MUON preset's 0.95): the derived lr
keeps the final-loss law across (B, D); lr ~ B/D, constant lr and a fixed curvature break it under the same
statistic, calibrated on base-vs-base reruns. Optimum transfer (the fuzzer's calibrated `optimum.compare`, momentum
0.5): the measured optimal lr follows the derived exponent on both paths and the controls' exponents are flagged. A
fixed curvature is not flagged there (its optimal lr also moves as the rule's along fixed_batch), so the off-family
control lives in the trajectory statistic only."""
import numpy as np
import pytest
from scipy.stats import chi2

from experiments.fuzz import calibration, optimum
from experiments.fuzz.quadratic import path_exponent, ratios, render
from tensor_engine import SGD
from tensor_engine.cubic_response import cubic_response, purity
from tensor_engine.linear_lag import SLOPE_TOLERANCE
from tensor_engine.newton_schulz import newton_schulz_polynomial
from tensor_engine.response_correction import response_conditions
from tensor_engine.sde import Exposure
from experiments.muon_batch_duration import (ARMS, CONTROLS, MUTANTS, NULL_PAIRS, RESOLUTION, SETUPS, THRESHOLD,
                                            breaks, family_z, null_z)

MOMENTA = (0.5, pytest.param(0.95, marks=pytest.mark.slow))      # 0.95: K0 = 2048 base steps


@pytest.mark.parametrize("momentum", SETUPS)
def test_runs_render_the_schedule(momentum):
    """The executed groups carry `sde.schedule`'s lr (derived at the family's own TrainingScale) over its steps, every
    point is noise-dominated after the filter, and off the iso-horizon family the engine refuses."""
    setup = SETUPS[momentum]
    base, schedule = setup.base, setup.schedule
    rule = render(setup.chain, setup.quad, base, base, setup.training).rule
    assert (rule.lr, rule.lr + rule.weight_decay) == (schedule.lr, schedule.weight_decay_decoupled)
    for condition in setup.conditions():
        lr = render(setup.chain, setup.quad, condition, base, setup.training).group["lr"]
        assert lr == pytest.approx(schedule.lr.value(ratios(condition, base)), rel=1e-12)
        assert condition.steps == pytest.approx(base.steps * schedule.steps.value(ratios(condition, base)), rel=1e-12)
    assert schedule.lr != CONTROLS["constant lr"] and schedule.lr != CONTROLS["lr ~ B/D"]
    assert setup.filtered_ratio() < 1
    family = (base, *setup.conditions())
    assert len({c.tokens for c in family if c.batch == base.batch}) > 1      # D moves at fixed B
    assert max(len({c.batch for c in family if c.tokens == d}) for d in {c.tokens for c in family}) > 1  # B at fixed D
    fixed = setup.fixed.training(family, base)
    assert render(setup.chain, setup.fixed, base, base, fixed).undetermined is not None


STRUCTURAL = [True, False, True]     # (a)-(c) at kappa's worse endpoint (rank one): both arms fail (b)


@pytest.mark.slow
@pytest.mark.parametrize("momentum", SETUPS)
def test_arm_sits_inside_the_rules_response_conditions(momentum):
    """Each arm claims invariance only where the rule's linear-response reading holds at its offset's own purity
    (`response_correction.response_conditions`): its runs exceed the lag K*, the leading term |kappa| A_max / z0 is
    within tolerance and the self-induced SNR inside the window. At kappa's structural extreme (rank one) both arms'
    leading term |kappa| A_max / z0 leaves the tolerance, so they read √(B/D) times the derived correction. Each
    arm's expectation is 1/2 + Delta_1 at its own purity, within the slope tolerance, below `RESOLUTION`."""
    setup = SETUPS[momentum]
    filter_, cubic = setup.chain.transform.momentum_filter(None), cubic_response(newton_schulz_polynomial, 8, 8)
    own = response_conditions(filter_, cubic, setup.training, Exposure(), tau=purity(setup.quad._unit_offset().numpy()))
    assert [c.holds for c in own] == [True, True, True] and SLOPE_TOLERANCE < RESOLUTION
    assert [c.holds for c in response_conditions(filter_, cubic, setup.training, Exposure())] == STRUCTURAL


def _calibrated(setup, seed_set):
    """The null's z stay under the threshold and its mean z^2 is that of a unit normal (inside chi2_n / n's central
    99.8%, n = `NULL_PAIRS`)."""
    null = np.array(null_z(setup, seed_set))
    low, high = (chi2.ppf(q, NULL_PAIRS) / NULL_PAIRS for q in (0.001, 0.999))
    assert np.abs(null).max() <= THRESHOLD
    assert np.all((low <= (null ** 2).mean(0)) & ((null ** 2).mean(0) <= high))


def _verdicts(setup, seed_set):
    return {arm: breaks(family_z(setup, arm, seed_set)) for arm in ARMS}


EXPECTED = {"rule": False, **{arm: True for arm in (*CONTROLS, *MUTANTS)}, "fixed curvature": True}


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("momentum", MOMENTA)
def test_statistic_is_calibrated_on_its_null(momentum):
    _calibrated(SETUPS[momentum], 0)


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("momentum", MOMENTA)
def test_derived_lr_keeps_the_final_loss_law_and_controls_break_it(momentum):
    assert _verdicts(SETUPS[momentum], 0) == EXPECTED


@pytest.mark.slow
@pytest.mark.parametrize("seed_set", (1, 2))
def test_verdicts_hold_on_independent_seed_sets(seed_set):
    _calibrated(SETUPS[0.5], seed_set)
    assert _verdicts(SETUPS[0.5], seed_set) == EXPECTED


@pytest.fixture(scope="module")
def optimum_transfer():
    band, setup = calibration.calibrated_band(SGD), SETUPS[0.5]
    return band, {kind: optimum.compare(setup.chain, setup.quad, kind, optimum.FUZZ_STEPS, band)
                  for kind in ("fixed_tokens", "fixed_batch")}


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("kind", ("fixed_tokens", "fixed_batch"))
def test_optimal_lr_follows_the_schedule_and_flags_the_controls(optimum_transfer, kind):
    band, comparisons = optimum_transfer
    comparison = comparisons[kind]
    assert comparison.large.predicted == path_exponent(SETUPS[0.5].schedule.lr, kind)
    assert comparison.verdict == "consistent"
    for control in CONTROLS.values():
        assert comparison.large.against(path_exponent(control, kind)).flagged(band(comparison.large.steps))
