"""The fuzzer's mismatch gate (experiments/fuzz/gate.py) and its planted-mutant power (experiments/fuzz/mutants.py).

The statistic is checked on synthetic slopes against its null (pure seed noise fires at most at the stated level; a
persistent offset fires; a decaying finite-size bias does not), the calibrated band on held-out conformance cases
(a binomial test of the run-level false-positive rate), and the power on planted mutants.
"""
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binomtest

from experiments.fuzz import gate, mutants
from experiments.fuzz.gate import CALIBRATED, SlopeStat

pytestmark = pytest.mark.usefixtures("one_thread")

RATIOS = (1, 2, 4, 8)
SEEDS = gate.CASE_SEEDS


def synthetic(rng, pair_means, sd, seeds=SEEDS, ratios=RATIOS) -> SlopeStat:
    """A quantity whose engine exponent is 0 and whose per-seed pair slopes are ``pair_means`` plus N(0, sd)."""
    pairs = np.asarray(pair_means) + sd * rng.standard_normal((seeds, len(ratios) - 1))
    return SlopeStat("forward", "x", 1, ratios, 0.0, (0.0,) * (len(ratios) - 1), tuple(pairs.mean(1)),
                     tuple(map(tuple, pairs)))


def fires(g, stats) -> bool:
    return any(v.verdict == "mismatch" for v in g.judge(stats))


def midpoints(ratios=RATIOS):
    return np.sqrt(np.array(ratios[:-1]) * np.array(ratios[1:]))


# ----- (iv) the statistic on synthetic slopes -------------------------------------------------------------------------

def test_pure_seed_noise_fires_at_most_at_the_stated_level():
    """No band: only the Student-t interval (Bonferroni over a run's quantities) guards; over many runs of 30
    zero-mean quantities the run-level rate is not above alpha (one-sided binomial test at 0.01)."""
    rng = np.random.default_rng(0)
    g = gate.Gate(0.0)
    runs = 2000
    fired = sum(fires(g, [synthetic(rng, [0, 0, 0], 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue > 0.01, fired


def test_the_noise_interval_is_not_vacuous():
    """The same interval at a 10x looser level fires above alpha on pure noise: the detector can fire."""
    rng = np.random.default_rng(1)
    g = gate.Gate(0.0, alpha=0.5)
    runs = 400
    fired = sum(fires(g, [synthetic(rng, [0, 0, 0], 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue < 1e-6, fired


def test_a_persistent_half_offset_fires_through_the_calibrated_band():
    rng = np.random.default_rng(2)
    for _ in range(50):
        stats = [synthetic(rng, [0, 0, 0], 0.1) for _ in range(29)] + [synthetic(rng, [0.5] * 3, 0.1)]
        verdicts = CALIBRATED.judge(stats)
        assert [v.verdict for v in verdicts][-1] == "mismatch"


def test_a_bias_decaying_like_one_over_size_does_not_fire_where_the_last_pair_alone_would():
    """Pair deviations 0.6 m_0 / m_k (m_k the pairs' geometric midpoints): the extrapolation removes them, while
    the last pair's deviation (0.15) is outside a 0.05 band."""
    rng = np.random.default_rng(3)
    bias = 0.6 * midpoints()[0] / midpoints()
    g = gate.Gate(0.05)
    runs = 400
    fired = sum(fires(g, [synthetic(rng, bias, 0.02) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue > 0.01, fired
    last = [synthetic(rng, bias, 0.02).deviations()[:, -1] for _ in range(30)]
    assert min(abs(x.mean()) - gate.half_width(x, gate.ALPHA / 30) for x in last) > 0.05


def test_unobservable_quantities_are_reported_with_their_reason():
    stat = SlopeStat("forward", "b", 1, RATIOS, None, (), (), (), "structural zero the engine predicts (onset)")
    zero = SlopeStat("delta", "h", 1, RATIOS, None, (), (), (), "unexpected zero RMS [0.0, 1.0, 1.0, 1.0]")
    verdicts = CALIBRATED.judge([stat, zero])
    assert [(v.verdict, v.reason) for v in verdicts] == [("unobservable", stat.reason), ("mismatch", zero.reason)]


# ----- (ii), (iii) planted mutants are recovered at the mutated op ---------------------------------------------------

NAMED = [mutants.Mutant(kind, rule, offset) for kind, rule in
         (("act", "forward"), ("linear", "forward"), ("linear", "backward"), ("linear", "delta"), ("act", "delta"),
          ("bias", "delta")) for offset in (Fraction(1, 2), Fraction(-1, 2))]


@pytest.mark.parametrize("mutant", NAMED, ids=str)
def test_a_planted_mutant_is_recovered_at_the_mutated_op(mutant):
    recovery = mutants.recover(mutant, mutants.config("mlp", "adam"), CALIBRATED)
    assert recovery.outcome == "recovered", recovery
    assert recovery.at_op and recovery.at_footprint, recovery


def test_the_unmutated_mlp_does_not_fire():
    verdicts = CALIBRATED.judge(mutants.config("mlp", "adam").trusted_slopes())
    assert [str(v) for v in verdicts if v.verdict == "mismatch"] == []


def test_a_mutant_is_restored_on_exit():
    from tensor_engine.primitives import PRIMITIVES
    before = PRIMITIVES["act"].forward
    with mutants.planted(mutants.Mutant("act", "forward", Fraction(1, 2))):
        assert PRIMITIVES["act"].forward != before
    assert "forward" not in vars(PRIMITIVES["act"]) and PRIMITIVES["act"].forward == before


# ----- (i) the calibrated band's false-positive rate on held-out conformance cases ----------------------------------

@pytest.mark.slow
def test_held_out_false_positive_rate_is_within_the_stated_level():
    """Runs of the held-out kinds (`gate.split`), their documented deviations and the recorded findings left out
    (`gate.FINDINGS`): the count of runs with any mismatch is not above alpha (one-sided binomial test at 0.05)."""
    runs = gate.trusted_runs(gate.split()[1])
    fired = [run.name for run in runs if fires(CALIBRATED, run.trusted_slopes())]
    assert binomtest(len(fired), len(runs), CALIBRATED.alpha, alternative="greater").pvalue > 0.05, fired


@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects():
    runs = gate.trusted_runs(gate.split()[0])
    assert gate.calibrate({run.name: run.trusted_slopes() for run in runs}).tolerance == CALIBRATED.tolerance


def test_power_counts_only_observable_mutants():
    m = mutants.Mutant("act", "forward", Fraction(1, 2))
    recoveries = [mutants.Recovery(m, "r", outcome) for outcome in ("recovered", "recovered", "missed", "absorbed",
                                                                     "rejected")]
    k, n, (lo, hi) = mutants.power(recoveries)
    assert (k, n) == (2, 3) and lo < 2 / 3 < hi
