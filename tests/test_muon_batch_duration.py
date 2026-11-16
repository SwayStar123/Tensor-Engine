"""Fixed-memory Muon's weak-force batch / duration schedule through the shipped `EngineOptimizer`.

Trajectory invariance (`experiments.muon_batch_duration`, momentum 0.5 and the MUON preset's 0.95): the derived lr
keeps the final-loss law across (B, D); lr ~ B/D, constant lr and a fixed curvature break it under the same
statistic, calibrated on base-vs-base reruns. Optimum transfer (the fuzzer's calibrated `optimum.compare`, momentum
0.5): the measured optimal lr follows the derived exponent on both paths and the controls' exponents are flagged. A
fixed curvature is not flagged there (its optimal lr also moves as the rule's along fixed_batch), so the off-family
control lives in the trajectory statistic only."""
import numpy as np
import pytest

from experiments.fuzz import calibration, optimum
from experiments.fuzz.quadratic import path_exponent, ratios, render
from tensor_engine import SGD
from tensor_engine.linear_lag import response_conditions
from tensor_engine.newton_schulz import QUINTIC_RESPONSE_WINDOW
from experiments.muon_batch_duration import ARMS, CONTROLS, SETUPS, THRESHOLD, breaks, family_z, null_z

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


def test_momentum_095_arm_is_inside_the_linear_response_conditions():
    """The 0.95 arm claims invariance only where the rule's linear-response reading holds: its shortest run exceeds the
    lag / startup K*, and the exact filtered SNR's run mean stays inside the quintic's rank-one window (outside it
    Muon's slope is measured +0.07 off, `QUINTIC_RESPONSE_WINDOW`)."""
    setup = SETUPS[0.95]
    conditions = response_conditions(setup.chain.transform.momentum_filter(None), setup.training,
                                     QUINTIC_RESPONSE_WINDOW)
    assert [c.stated.name for c in conditions] == ["linear-response duration", "filtered-SNR response window"]
    assert all(c.holds for c in conditions)


def _calibrated(setup, seed_set):
    """The null's z stay under the threshold and its mean z^2 is that of a unit normal (within chi2_8 / 8's 0.2%)."""
    null = np.array(null_z(setup, seed_set))
    assert np.abs(null).max() <= THRESHOLD
    assert np.all((1 / 8 <= (null ** 2).mean(0)) & ((null ** 2).mean(0) <= 4))


def _verdicts(setup, seed_set):
    return {arm: breaks(family_z(setup, arm, seed_set)) for arm in ARMS}


EXPECTED = {"rule": False, **{arm: True for arm in CONTROLS}, "fixed curvature": True}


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
