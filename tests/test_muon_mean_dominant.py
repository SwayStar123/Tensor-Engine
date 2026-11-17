"""Fixed-memory Muon's mean-dominated B/D schedule and its run-long dominance condition (`run_dominance`), against the
shipped `EngineOptimizer` (`experiments.muon_mean_dominant`).

The condition reads the lr optimum's exponent on a surrogate run: for a spectral readout per singular direction of the
offset, so it reads the spectrum (P125 referee's must-fix 3). It passes within the slope tolerance of 1, emits 1/2
within it of 1/2, and otherwise leaves the lr undetermined with the corners' interval. Controls against the shipped
optimizer: the surrogate's exponent within `AGREEMENT` of the executed optimum's for the quintic, the exact polar
factor and a rank-one offset, and the same surrogate run on a wrong spectrum misses it."""
import dataclasses
from fractions import Fraction

import pytest

from experiments.fuzz.quadratic import Condition, Quadratic
from experiments.muon_mean_dominant import AGREEMENT, BASE, FILTER, PATHS, SETUPS, executed, predicted
from tensor_engine import Mono
from tensor_engine.calculus import Elementwise, Manifold, Orthogonal, transform_rule_data
from tensor_engine.linear_lag import SLOPE_TOLERANCE
import tensor_engine.run_dominance as run_long
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.run_dominance import (RUN_LONG_DOMINANCE, SpectralReadout, rule_condition, run_dominance,
                                         spectral_readout)
from tensor_engine.sde import (CertificateStatus, Exposure, FIXED_MEAN_DOMINATED_RESPONSE,
                               SPECTRAL_MEAN_DOMINATED_RESPONSE, TrainingScale, Undetermined, schedule)

pytestmark = pytest.mark.usefixtures("one_thread")

FLAT = SpectralReadout(Orthogonaliser.NEWTON_SCHULZ, 32, 32, (1.0,) * 32)
LONG_RUNS = (Condition(64, 512), Condition(16, 2048))


def _muon(shape=(32, 32)):
    return dataclasses.replace(transform_rule_data(Orthogonal(momentum=0.95)), base_shape=shape)


def _scale(ratio):
    return TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                         mean_noise_ratio=ratio)


def test_a_failed_reading_leaves_the_lr_undetermined_with_its_interval():
    """At the golden's ratio Muon derives lr ~ B/D under the spectral premise, and the run-long reading fails through
    the crossover: the lr is undetermined, its reason the corners' interval and (14.4)'s drift calibration."""
    result = schedule(_muon(), _scale(100), betas=(0.95, 0.95))
    assert SPECTRAL_MEAN_DOMINATED_RESPONSE in result.assumes and RUN_LONG_DOMINANCE.name in {
        s.name for s in result.assumes}
    (status,) = [s for s in result.response_status if s.name == RUN_LONG_DOMINANCE.name]
    condition = rule_condition(_muon(), _scale(100), (0.95, 0.95), Exposure())
    low, high = condition.interval
    assert status.status is CertificateStatus.FAILED and status.reading == condition.reading
    assert condition.exponent is None and 0.5 + SLOPE_TOLERANCE < high and low < 1 - SLOPE_TOLERANCE
    assert isinstance(result.lr, Undetermined) and f"{low:.3f} to {high:.3f}" in result.lr.reason
    assert "(14.4)" in result.lr.reason and condition.drift is not None


def test_the_surrogate_reads_both_limits_and_emits_their_exponents():
    """Far above the noise the optimum's exponent is 1: passed, lr ~ B/D. Deep in it 1/2: the lr ~ (B/D)^1/2 the
    reading emits (`run_dominance.EXPONENTS`), the B/D rule's lr times (B/D)^-1/2."""
    loud = run_dominance(FILTER, Quadratic(ratio=1e3).training(LONG_RUNS, LONG_RUNS[0]), Exposure(), FLAT)
    assert loud.holds is True and loud.exponent == 1 and abs(loud.worst - 1) <= SLOPE_TOLERANCE
    quiet = run_dominance(FILTER, Quadratic(ratio=1e-2).training(LONG_RUNS, LONG_RUNS[0]), Exposure(), FLAT)
    assert quiet.holds is False and quiet.exponent == Fraction(1, 2)
    assert all(abs(e - 0.5) <= SLOPE_TOLERANCE for e in quiet.interval)


def test_the_emitted_exponent_reaches_the_rule(monkeypatch):
    """`sde.schedule`'s wiring (the reading itself planted): an emitted 1/2 sets the update ~ (B/D)^1/2, the B/D
    rule's lr times (B/D)^-1/2; a passed reading keeps B/D."""
    base = schedule(_muon(), _scale(100), betas=(0.95, 0.95))
    reading = rule_condition(_muon(), _scale(100), (0.95, 0.95), Exposure())
    for holds, exponent, lr in ((True, Fraction(1), Mono.of(batch=1, tokens=-1)),
                                (False, Fraction(1, 2), Mono.of(batch="1/2", tokens="-1/2"))):
        monkeypatch.setattr(run_long, "rule_condition", lambda *_, h=holds, e=exponent: dataclasses.replace(
            reading, holds=h, exponent=e, why=None))
        result = schedule(_muon(), _scale(100), betas=(0.95, 0.95))
        assert result.lr == lr and isinstance(base.lr, Undetermined)


def test_the_surrogate_reads_the_offsets_spectrum():
    """Flat, k^-1 and rank-one offsets at one RMS ratio read different exponents (the executed optima do, P125 c5);
    a single (B, D) or a slope point under one filter memory is not read."""
    training = Quadratic(ratio=0.5 / 4).training((BASE, *PATHS["fixed_batch"]), BASE)
    rank = dataclasses.replace(FLAT, profile=(1.0,) + (0.0,) * 31)
    flat, rank_one = (run_dominance(FILTER, training, Exposure(), r).interval for r in (FLAT, rank))
    assert max(abs(a - b) for a, b in zip(flat, rank_one)) > 2 * SLOPE_TOLERANCE
    point = LONG_RUNS[0]
    assert run_dominance(FILTER, Quadratic(ratio=1e3).training((point,), point), Exposure(), FLAT).holds is None
    short = (Condition(64, 8), Condition(16, 32))      # 8 steps at B_max, under the filter's 20-step memory
    assert run_dominance(FILTER, Quadratic(ratio=1e3).training(short, short[0]), Exposure(), FLAT).holds is None


def test_a_normalised_polar_step_is_the_polar_step():
    """The polar factor's norm is sqrt(min(n, m)) already: rescaling it changes nothing; the quintic's is not."""
    polar = dataclasses.replace(FLAT, orthogonaliser=Orthogonaliser.EXACT_POLAR)
    training = Quadratic(ratio=1.0).training((BASE, PATHS["fixed_batch"][0]), BASE)
    assert (run_dominance(FILTER, training, Exposure(), polar).interval ==
            run_dominance(FILTER, training, Exposure(), dataclasses.replace(polar, normalised=True)).interval)
    assert (run_dominance(FILTER, training, Exposure(), FLAT).interval !=
            run_dominance(FILTER, training, Exposure(), dataclasses.replace(FLAT, normalised=True)).interval)


def test_an_entrywise_mean_dominated_row_carries_the_condition():
    """Fixed-memory Adam at a dominant mean derives under `FIXED_MEAN_DOMINATED_RESPONSE` and carries the run-long
    condition on the RMS-normalised surrogate; failed, its lr is undetermined."""
    result = schedule(Elementwise(memory_class="fixed"), _scale(100), betas=(0.9, 0.99))
    assert FIXED_MEAN_DOMINATED_RESPONSE in result.assumes
    (status,) = [s for s in result.response_status if s.name == RUN_LONG_DOMINANCE.name]
    assert status.status is CertificateStatus.FAILED and "outside 0.02 of 1 and 1/2" in status.reading
    assert isinstance(result.lr, Undetermined) and status.reading in result.lr.reason


def test_the_condition_is_unchecked_without_what_it_reads():
    """No ratio, a scaling displacement, no base shape, no stated flat spectrum (a rank-one gradient) or a manifold:
    not evaluated, and the rule stays B/D, qualified."""
    training = _scale(100)
    for unread in (dataclasses.replace(training, mean_noise_ratio=None),
                   dataclasses.replace(training, displacement=Mono.of(tokens="-1/2"))):
        assert run_dominance(FILTER, unread, Exposure(), FLAT).holds is None
    assert isinstance(spectral_readout(_muon(None)), str)
    rank_one = dataclasses.replace(transform_rule_data(Orthogonal("one", momentum=0.95)), base_shape=(32, 32))
    assert "flat gradient spectrum" in spectral_readout(rank_one)
    sphere = dataclasses.replace(_muon(), manifold=Manifold())
    refused = rule_condition(sphere, training, None, Exposure())
    assert refused.holds is None and "surrogate on that constraint set" in refused.reading
    assert schedule(_muon(None), training, betas=(0.95, 0.95)).lr == Mono.of(batch=1, tokens=-1)


CONTROLS = ["newton_schulz flat 32x32 ratio 4", "exact_polar flat 32x32 ratio 4",
            "newton_schulz rank one 32x32 ratio 2", "newton_schulz normalised flat 32x32 ratio 4"]


@pytest.mark.slow
@pytest.mark.parametrize("name", CONTROLS)
def test_the_surrogate_reads_the_shipped_optimum(name):
    """Controls: at D/B x1 to x4 and x4 to x16 (fixed_batch) the executed optimum's exponent is within `AGREEMENT` of
    the surrogate's, for the quintic, the exact polar factor, the quintic normalised per matrix (exactly normalised
    steps: the RMS-normalised scalar surrogate overstated their drift, sphere task #312) and a rank-one offset; where
    the wrong spectrum's surrogate (flat for rank one, rank one for flat) reads more than 2 AGREEMENT apart, at one
    corner at least, it misses."""
    setup = SETUPS[name]
    wrong = dataclasses.replace(setup, quad=dataclasses.replace(
        setup.quad, kind="flat" if setup.quad.kind == "rank one" else "rank one"))
    apart = 0
    for points in ([BASE, Condition(16, 128), Condition(16, 256)], [Condition(16, 256), Condition(16, 512),
                                                                   Condition(16, 1024)]):
        found, right, other = executed(setup, points), predicted(setup, points), predicted(wrong, points)
        assert abs(found - right) <= AGREEMENT
        if abs(right - other) > 2 * AGREEMENT:
            apart += 1
            assert abs(found - other) > AGREEMENT
    assert apart


@pytest.mark.slow
def test_the_reported_interval_holds_the_executed_exponents():
    """Break-it: every corner's executed exponent lies in the reported interval widened by `AGREEMENT`."""
    setup = SETUPS["newton_schulz flat 32x32 ratio 4"]
    condition = setup.condition("fixed_batch")
    low, high = condition.interval
    assert condition.exponent is None
    for points in ([BASE, Condition(16, 128), Condition(16, 256)], [Condition(16, 256), Condition(16, 512),
                                                                   Condition(16, 1024)]):
        assert low - AGREEMENT <= executed(setup, points) <= high + AGREEMENT
