"""The fuzzer's mismatch gate (experiments/fuzz/gate.py) and its planted-mutant power (experiments/fuzz/mutants.py).

The statistic is checked on synthetic slopes against its null (pure seed noise fires at most at the stated level; a
persistent offset fires; the residual a slower-than-assumed bias leaves is the documented one), the calibrated band on
the held-out conformance cases at fresh seeds (its run-level false-positive rate's upper bound against a ceiling, and
the fraction of quantities it resolves), and the power on planted mutants (recovered at their footprint).
"""
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binomtest

from experiments.fuzz import gate, mutants
from experiments.fuzz.gate import CALIBRATED, SlopeStat

pytestmark = pytest.mark.usefixtures("one_thread")

RATIOS = (1, 2, 4, 8)
SEEDS = gate.CASE_SEEDS
# Chosen before the held-out half was measured at fresh seeds: the 95% upper bound of its run-level false-positive
# rate, and the least fraction of observable quantities a run set must resolve (the calibration half resolves 0.43).
HELD_OUT_CEILING = 0.25
RESOLVED_FLOOR = 0.25


def synthetic(rng, pair_means, sd, seeds=SEEDS, ratios=RATIOS) -> SlopeStat:
    """A quantity along width whose engine exponent is 0 and whose per-seed pair slopes are ``pair_means`` plus
    N(0, sd)."""
    pairs = np.asarray(pair_means) + sd * rng.standard_normal((seeds, len(ratios) - 1))
    return SlopeStat("forward", "x", 1, ratios, 0.0, (0.0,) * (len(ratios) - 1), tuple(pairs.mean(1)),
                     tuple(map(tuple, pairs)), axis="width")


def midpoints(ratios=RATIOS):
    return np.sqrt(np.array(ratios[:-1]) * np.array(ratios[1:]))


def resolved(verdicts) -> float:
    observable = [v for v in verdicts if v.verdict != "unobservable"]
    return sum(v.verdict in ("agree", "mismatch") for v in observable) / len(observable)


# ----- the statistic on synthetic slopes ------------------------------------------------------------------------------

def test_pure_seed_noise_fires_at_most_at_the_stated_level():
    """No band: only the Student-t interval (Bonferroni over a run's quantities) guards; over many runs of 30
    zero-mean quantities the run-level rate is not above alpha (one-sided binomial test at 0.01)."""
    rng = np.random.default_rng(0)
    g = gate.Gate(0.0)
    runs = 2000
    fired = sum(gate.fires(g, [synthetic(rng, [0, 0, 0], 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue > 0.01, fired


def test_the_noise_interval_is_not_vacuous():
    """The same interval at a 10x looser level fires above alpha on pure noise: the detector can fire."""
    rng = np.random.default_rng(1)
    g = gate.Gate(0.0, alpha=0.5)
    runs = 400
    fired = sum(gate.fires(g, [synthetic(rng, [0, 0, 0], 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue < 1e-6, fired


def test_a_persistent_half_offset_fires_through_the_calibrated_band():
    rng = np.random.default_rng(2)
    for _ in range(50):
        stats = [synthetic(rng, [0, 0, 0], 0.1) for _ in range(29)] + [synthetic(rng, [0.5] * 3, 0.1)]
        verdicts = CALIBRATED.judge(stats)
        assert [v.verdict for v in verdicts][-1] == "mismatch"


def test_a_bias_decaying_like_one_over_root_size_leaves_the_documented_residual():
    """Misspecification: pair deviations 0.9 (m_0 / m_k)^(1/2). The extrapolation (built for 1/size) keeps
    `residual` = 2/3 of the last pair's 0.45: X = 0.3, outside the calibrated band, so this bias fires."""
    assert gate.residual(RATIOS, 1) == pytest.approx(0) and gate.residual(RATIOS, 0.5) == pytest.approx(2 / 3)
    rng = np.random.default_rng(3)
    bias = 0.9 * np.sqrt(midpoints()[0] / midpoints())
    stats = [synthetic(rng, bias, 0.02) for _ in range(30)]
    expected = gate.residual(RATIOS, 0.5) * bias[-1]
    for v in CALIBRATED.judge(stats):
        assert abs(v.deviation - expected) <= v.half_width, v
        assert v.verdict == "mismatch", v


def test_failed_measurements_have_their_own_verdicts_and_fire():
    unobservable = SlopeStat("forward", "b", 1, RATIOS, None, (), (), (), "structural zero the engine predicts (onset)",
                             axis="width")
    zero = SlopeStat("delta", "h", 1, RATIOS, None, (), (), (), "unexpected zero RMS [0.0, 1.0, 1.0, 1.0]", "mismatch",
                     "width")
    diverged = SlopeStat("delta", "g", 1, RATIOS, None, (), (), (), "non-finite or negative RMS [nan, 1.0]", "diverged",
                         "width")
    verdicts = CALIBRATED.judge([unobservable, zero, diverged])
    assert [(v.verdict, v.reason) for v in verdicts] == [("unobservable", unobservable.reason),
                                                          ("mismatch", zero.reason), ("diverged", diverged.reason)]
    assert gate.excess([unobservable]) == -math.inf
    assert gate.excess([unobservable, zero]) == gate.excess([diverged]) == math.inf
    assert gate.fires(CALIBRATED, [diverged]) and not gate.fires(CALIBRATED, [unobservable])


def test_a_verdict_on_an_axis_the_band_was_not_calibrated_on_is_flagged():
    rng = np.random.default_rng(4)
    width = synthetic(rng, [0, 0, 0], 0.1)
    seq = SlopeStat(*width.key, width.ratios, width.engine, width.engine_pairs, width.full, width.pair_slopes,
                    axis="seq")
    assert "seq" not in CALIBRATED.axes
    verdicts = CALIBRATED.judge([width, seq])
    assert [v.calibrated for v in verdicts] == [True, False] and "uncalibrated axis" in str(verdicts[1])


def test_band_selection_takes_the_quantile_excess_rounded_up_to_its_step():
    """20 runs at alpha 0.05: the 19th smallest excess. An excess on a step stays on it (0.07 / 0.01 is
    7.000000000000001 in floats); one above moves up; a failed run at the quantile leaves no band."""
    assert gate.select_band([0.0] * 18 + [0.07, 0.5]) == pytest.approx(0.07)
    assert gate.select_band([0.0] * 18 + [0.0701, 0.5]) == pytest.approx(0.08)
    assert gate.select_band([-1.0] * 20) == 0.0
    with pytest.raises(ValueError, match="no finite band"):
        gate.select_band([0.0] * 18 + [math.inf, math.inf])


def test_rates_cluster_by_kind():
    r = gate.rates({"a/width/adam": True, "a/width/muon": True, "b/width/adam": False})
    assert r["runs"][:2] == (2, 3) and r["kinds"][:2] == (1, 2)
    assert r["runs"][2] == gate.clopper_pearson(2, 3)


# ----- planted mutants are recovered at their footprint ---------------------------------------------------------------

NAMED = [(kind, rule) for kind, rule in (("act", "forward"), ("linear", "forward"), ("linear", "backward"),
                                         ("linear", "delta"), ("act", "delta"), ("bias", "delta"))]


@pytest.mark.parametrize("mutant", [mutants.Mutant(k, r, o) for k, r in NAMED for o in (mutants.HALF, -mutants.HALF)],
                         ids=str)
def test_a_planted_mutant_is_recovered_at_the_mutated_op(mutant):
    recovery = mutants.recover(mutant, mutants.config("mlp", "adam"), CALIBRATED)
    assert recovery.outcome == "recovered" and recovery.at_op, recovery


@pytest.mark.slow
@pytest.mark.parametrize("mutant", [mutants.Mutant(k, r, o) for k, r in NAMED
                                    for o in (mutants.QUARTER, -mutants.QUARTER)], ids=str)
def test_a_quarter_offset_is_recovered_at_its_footprint(mutant):
    recovery = mutants.recover(mutant, mutants.config("mlp", "adam"), CALIBRATED)
    assert recovery.outcome == "recovered", recovery


def test_the_unmutated_mlp_does_not_fire_and_resolves():
    verdicts = CALIBRATED.judge(mutants.config("mlp", "adam").trusted_slopes())
    assert [str(v) for v in verdicts if v.verdict in gate.FIRES] == []
    assert resolved(verdicts) >= RESOLVED_FLOOR, [str(v) for v in verdicts]


def test_a_mutant_is_restored_on_exit():
    from tensor_engine.primitives import PRIMITIVES
    before = PRIMITIVES["act"].forward
    with mutants.planted(mutants.Mutant("act", "forward", Fraction(1, 2))):
        assert PRIMITIVES["act"].forward != before
    assert "forward" not in vars(PRIMITIVES["act"]) and PRIMITIVES["act"].forward == before


def test_an_error_that_is_not_the_engines_refusal_propagates():
    m, run = mutants.Mutant("act", "forward", Fraction(1, 2)), mutants.config("mlp", "adam")
    with pytest.raises(RuntimeError, match="not a refusal"):
        try:
            raise RuntimeError("not a refusal")
        except RuntimeError as error:
            mutants._rejected(m, run, error)


def test_power_counts_only_observable_mutants_and_reports_the_detection_limit():
    def recoveries(offset, outcomes):
        return [mutants.Recovery(mutants.Mutant("act", "forward", offset), "r", o) for o in outcomes]
    half = recoveries(mutants.HALF, ["recovered"] * 20 + ["missed", "absorbed", "rejected"])
    quarter = recoveries(-mutants.QUARTER, ["recovered"] * 3 + ["missed"] * 7)
    k, n, (lo, hi) = mutants.power(half)
    assert (k, n) == (20, 21) and lo < 20 / 21 < hi
    s = mutants.summary(half + quarter)
    assert s["offsets"]["1/2"]["absorbed"] == s["offsets"]["1/2"]["rejected"] == 1
    assert s["offsets"]["1/4"]["power"] == pytest.approx(0.3) and s["detection_limit"] == "1/2"


# ----- the calibrated band on the conformance cases -------------------------------------------------------------------

@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects():
    runs = gate.case_runs(gate.split()[0])
    recalibrated = gate.calibrate({run.name: run.trusted_slopes() for run in runs})
    assert abs(recalibrated.tolerance - CALIBRATED.tolerance) <= gate.BAND_STEP + 1e-9, recalibrated
    assert recalibrated.axes == CALIBRATED.axes


@pytest.mark.slow
def test_held_out_false_positive_rate_is_below_the_ceiling_at_fresh_seeds():
    """Every run of the held-out kinds (`gate.split`) at seeds never used for calibration, documented deviations
    removed: the Clopper-Pearson upper bound of the run-level fire rate is at most `HELD_OUT_CEILING`, every run is on
    a calibrated axis, and the gate resolves at least `RESOLVED_FLOOR` of the observable quantities."""
    runs = gate.case_runs(gate.split()[1], seed_offset=gate.CASE_SEEDS)
    verdicts = {run.name: CALIBRATED.judge(run.trusted_slopes()) for run in runs}
    rates = gate.rates({name: any(v.verdict in gate.FIRES for v in vs) for name, vs in verdicts.items()})
    fired = {name: [str(v) for v in vs if v.verdict in gate.FIRES] for name, vs in verdicts.items()}
    assert rates["runs"][2][1] <= HELD_OUT_CEILING, (rates, {n: f for n, f in fired.items() if f})
    assert all(v.calibrated for vs in verdicts.values() for v in vs)
    assert resolved([v for vs in verdicts.values() for v in vs]) >= RESOLVED_FLOOR, rates
