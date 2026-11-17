"""The fuzzer's mismatch gate (experiments/fuzz/gate.py) and its planted-mutant power (experiments/fuzz/mutants.py).

The statistic is checked on synthetic slopes against its null (pure seed noise fires at most at the stated level; a
persistent offset fires; a finite-size bias leaves its linear residual), the sequential looks, the calibrated band on
the held-out conformance cases at fresh seeds (its run-level false-positive rate's upper bound against a ceiling, and
the fraction of quantities it resolves), and the power on planted mutants (recovered at their footprint).
"""
import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binomtest

from experiments.fuzz import gate, mutants
from experiments.fuzz.gate import CALIBRATED, SlopeStat
from tensor_engine import validate
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.calculus import ADAM
from tensor_engine.model_zoo.models import mlp

pytestmark = pytest.mark.usefixtures("one_thread")

RATIOS = gate.extended((1, 2, 4))
SEEDS = gate.LOOKS[-1]
# Chosen before the held-out half was measured at fresh seeds: the 95% upper bound of its run-level false-positive
# rate, and the least fraction of observable quantities a run set must resolve (the calibration half resolves 0.97).
HELD_OUT_CEILING = 0.25
RESOLVED_FLOOR = 0.8


def synthetic(rng, profile, sd, seeds=SEEDS, ratios=RATIOS) -> SlopeStat:
    """A quantity along width whose engine exponent is 0 and whose per-seed log RMS is ``profile`` (one value per
    ratio) plus N(0, sd) at each ratio."""
    logs = np.asarray(profile, dtype=float) + sd * rng.standard_normal((seeds, len(ratios)))
    x = tuple(np.log(np.array(ratios, dtype=float)))
    return SlopeStat("forward", "x", 1, tuple(ratios), x, 0.0, tuple(map(tuple, np.exp(logs))), axis="width")


def slope(offset, ratios=RATIOS):
    return offset * np.log(np.array(ratios, dtype=float))


def resolved(verdicts) -> float:
    observable = [v for v in verdicts if v.verdict != "unobservable"]
    return sum(v.verdict in ("agree", "mismatch") for v in observable) / len(observable)


# ----- the statistic on synthetic slopes ------------------------------------------------------------------------------

def test_the_estimate_is_the_slope_of_a_power_law_and_ignores_its_constant():
    rng = np.random.default_rng(5)
    for ratios in (RATIOS, (2, 8, 32), (1, 4, 16, 64)):
        s = synthetic(rng, 3.0 + slope(0.37, ratios), 0.0, ratios=ratios)
        assert s.estimates() == pytest.approx(np.full(SEEDS, 0.37))


def test_the_statistic_is_validate_s_own_at_the_same_seeds():
    """`gate.slopes` on a measured graph: each quantity's engine slope, bound side and seed-mean slope are those of
    `validate.conformance` at the same seeds and step (its mean per-seed slope, `Check.measured`)."""
    base = {"in": 16, "hidden": 32, "out": 16}
    stats = gate.slopes(mlp, ADAM, "width", ratios=RATIOS, looks=(3,), steps=(1,), base=base, batch=2, seq=2)
    checks = {(c.quantity, c.name): c for c in validate.conformance(mlp(), ADAM, "width", RATIOS, base, seeds=3,
                                                                     batch=2, seq=2)}
    compared = [s for s in stats if s.reason is None]
    assert {(s.quantity, s.name) for s in compared} == set(checks)
    for s in compared:
        c = checks[s.quantity, s.name]
        assert (s.engine, s.side) == (c.engine, c.side) and s.measured == pytest.approx(c.measured, abs=1e-12), (s, c)


def test_a_bound_is_judged_on_its_closed_side_only():
    rng = np.random.default_rng(8)
    below, above = synthetic(rng, slope(-1), 0.02), synthetic(rng, slope(1), 0.02)
    upper = [dataclasses.replace(s, side=UPPER) for s in (below, above)]
    lower = [dataclasses.replace(s, side=LOWER) for s in (below, above)]
    assert [v.verdict for v in CALIBRATED.judge([below, above])] == ["mismatch", "mismatch"]
    assert [v.verdict for v in CALIBRATED.judge(upper)] == ["agree", "mismatch"]
    assert [v.verdict for v in CALIBRATED.judge(lower)] == ["mismatch", "agree"]


def test_pure_seed_noise_fires_at_most_at_the_stated_level_over_every_look():
    """No band: nothing agrees, so every quantity is judged at every look; only the Student-t interval (Bonferroni
    over a run's quantities and looks) guards. Over many runs of 30 zero-mean quantities the run-level rate is not
    above alpha (one-sided binomial test at 0.01)."""
    rng = np.random.default_rng(0)
    g = gate.Gate(0.0)
    runs = 600
    fired = sum(gate.fires(g, [synthetic(rng, slope(0), 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue > 0.01, fired


def test_the_noise_interval_is_not_vacuous():
    """The same interval at a 10x looser level fires above alpha on pure noise: the detector can fire."""
    rng = np.random.default_rng(1)
    g = gate.Gate(0.0, alpha=0.5)
    runs = 400
    fired = sum(gate.fires(g, [synthetic(rng, slope(0), 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue < 1e-6, fired


def test_a_persistent_half_offset_fires_through_the_calibrated_band():
    rng = np.random.default_rng(2)
    for _ in range(50):
        stats = [synthetic(rng, slope(0), 0.1) for _ in range(29)] + [synthetic(rng, slope(0.5), 0.1)]
        assert [v.verdict for v in CALIBRATED.judge(stats)][-1] == "mismatch"


# A planted finite-size bias's slope shift as a share of the calibrated band: the rest is room for the sequential
# looks' half-width
FINITE_SIZE_SHARE = 0.5


def test_a_finite_size_bias_leaves_the_slope_of_its_profile():
    """A log-RMS bias at the base decaying like 1/size (or 1/sqrt(size)) shifts X by the least-squares slope of its
    profile over the ratios; sized to shift it by `FINITE_SIZE_SHARE` of the calibrated band, it agrees."""
    rng = np.random.default_rng(3)
    x = np.log(np.array(RATIOS, dtype=float))
    for power in (1, 0.5):
        profile = np.array(RATIOS, dtype=float) ** -power
        amplitude = FINITE_SIZE_SHARE * CALIBRATED.tolerance / abs(np.polyfit(x, profile, 1)[0])
        expected = float(np.polyfit(x, amplitude * profile, 1)[0])
        (v,) = CALIBRATED.judge([synthetic(rng, amplitude * profile, 0.02)])
        assert abs(v.deviation - expected) <= v.half_width and v.verdict == "agree", (v, expected)


def test_a_quantity_resolved_at_the_first_look_keeps_its_verdict_and_stops_the_run():
    """A clear agreement and a clear mismatch are decided on the first look's seeds; a quantity on the band's edge
    is judged on all of them and leaves the run pending until then."""
    rng = np.random.default_rng(6)
    clear = [synthetic(rng, slope(0), 0.02), synthetic(rng, slope(1), 0.02)]
    edge = synthetic(rng, slope(CALIBRATED.tolerance), 0.3)
    verdicts = CALIBRATED.judge([*clear, edge])
    assert [(v.verdict, v.seeds) for v in verdicts[:2]] == [("agree", gate.LOOKS[0]), ("mismatch", gate.LOOKS[0])]
    assert verdicts[2].verdict == "unresolved" and verdicts[2].seeds == gate.LOOKS[-1]
    assert not CALIBRATED.pending(clear)
    first = [dataclasses.replace(edge, values=edge.values[:gate.LOOKS[0]])]
    assert CALIBRATED.pending(first) and not CALIBRATED.pending([edge])


def test_the_excess_is_the_least_band_at_which_the_sequential_procedure_does_not_fire():
    """On runs mixing agreeing, edge and offset quantities: the run fires at band b iff b < `gate.excess`."""
    rng = np.random.default_rng(7)
    for _ in range(40):
        stats = [synthetic(rng, slope(o), sd) for o, sd in zip(rng.uniform(-0.4, 0.4, 6), rng.uniform(0.02, 0.4, 6))]
        e = gate.excess(stats)
        for band in np.linspace(0, 0.6, 61):
            assert gate.fires(gate.Gate(float(band)), stats) == (band < e), (band, e)


def test_failed_measurements_have_their_own_verdicts_and_fire():
    x = tuple(np.log(RATIOS))
    unobservable = SlopeStat("forward", "b", 1, RATIOS, x, None, (), "structural zero the engine predicts (onset)",
                             axis="width")
    zero = SlopeStat("delta", "h", 1, RATIOS, x, None, (), "unexpected zero RMS [0.0, 1.0, 1.0, 1.0]", "mismatch",
                     "width")
    diverged = SlopeStat("delta", "g", 1, RATIOS, x, None, (), "non-finite or negative RMS [nan, 1.0]", "diverged",
                         "width")
    verdicts = CALIBRATED.judge([unobservable, zero, diverged])
    assert [(v.verdict, v.reason) for v in verdicts] == [("unobservable", unobservable.reason),
                                                          ("mismatch", zero.reason), ("diverged", diverged.reason)]
    assert gate.excess([unobservable]) == -math.inf
    assert gate.excess([unobservable, zero]) == gate.excess([diverged]) == math.inf
    assert gate.fires(CALIBRATED, [diverged]) and not gate.fires(CALIBRATED, [unobservable])


def test_a_verdict_on_an_axis_the_band_was_not_calibrated_on_is_flagged():
    rng = np.random.default_rng(4)
    width = synthetic(rng, slope(0), 0.1)
    seq = dataclasses.replace(width, axis="seq")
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


@pytest.fixture(scope="module")
def mlp_baseline():
    return mutants.baseline(mutants.config("mlp", "adam"), CALIBRATED)


@pytest.mark.parametrize("mutant", [mutants.Mutant(k, r, o) for k, r in NAMED for o in (mutants.HALF, -mutants.HALF)],
                         ids=str)
def test_a_planted_mutant_is_recovered_at_the_mutated_op(mutant, mlp_baseline):
    recovery = mutants.recover(mutant, mutants.config("mlp", "adam"), CALIBRATED, mlp_baseline)
    assert recovery.outcome == "recovered" and recovery.at_op, recovery


@pytest.mark.slow
@pytest.mark.parametrize("mutant", [mutants.Mutant(k, r, o) for k, r in NAMED
                                    for o in (mutants.QUARTER, -mutants.QUARTER)], ids=str)
def test_a_quarter_offset_is_recovered_at_its_footprint(mutant, mlp_baseline):
    recovery = mutants.recover(mutant, mutants.config("mlp", "adam"), CALIBRATED, mlp_baseline)
    assert recovery.outcome == "recovered", recovery


def test_the_unmutated_mlp_does_not_fire_and_resolves(mlp_baseline):
    verdicts = CALIBRATED.judge(mutants.config("mlp", "adam").trusted_slopes(CALIBRATED))
    assert [str(v) for v in verdicts if v.verdict in gate.FIRES] == [] and mlp_baseline == frozenset()
    assert resolved(verdicts) >= RESOLVED_FLOOR, [str(v) for v in verdicts]


def test_a_fire_the_unmutated_run_already_has_is_no_evidence():
    """A mutant whose only footprint fire is a row the unmutated run fires on too is missed, not recovered."""
    mutant, run = mutants.Mutant("linear", "forward", mutants.HALF), mutants.config("mlp", "adam")
    recovered = mutants.recover(mutant, run, CALIBRATED, frozenset())
    fired = frozenset(mutants._key(v) for v in CALIBRATED.judge(recovered.stats) if v.verdict in gate.FIRES)
    assert recovered.outcome == "recovered" and fired
    assert mutants.recover(mutant, run, CALIBRATED, fired).outcome == "missed"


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
    recalibrated = gate.calibrate({run.name: run.trusted_slopes() for run in runs}, looks=CALIBRATED.looks)
    assert recalibrated.tolerance == CALIBRATED.tolerance, recalibrated
    assert recalibrated.axes == CALIBRATED.axes


# Known engine imprecisions the held-out runs fire on, keyed (run, quantity, name, step), each with its mechanism: a
# true fire, so not a false positive. A fix must take its entry off (`test_every_known_imprecision_still_fires`).
OWN_FEATURE_CROSSOVER = ("depth_read's own-feature term, aligned over the sources, overtakes the independent feature sum "
                         "once the sources outnumber the features; the engine reads the larger exponent and does not "
                         "place that crossover, so across it the derived +1/2 over-states (docs/todo.md)")
KNOWN_IMPRECISIONS = {("depth_push/depth/adam", "param", "read_out", 1): OWN_FEATURE_CROSSOVER}


@pytest.fixture(scope="module")
def held_out():
    """{run name: its verdicts}: every run of the held-out kinds (`gate.split`) at seeds never used for calibration,
    documented deviations removed."""
    return {run.name: CALIBRATED.judge(run.trusted_slopes(CALIBRATED))
            for run in gate.case_runs(gate.split()[1], seed_offset=SEEDS)}


def _false_positives(name, verdicts) -> list[str]:
    """The run's fires but those of `KNOWN_IMPRECISIONS`."""
    return [str(v) for v in verdicts if v.verdict in gate.FIRES
            and (name, v.quantity, v.name, v.step) not in KNOWN_IMPRECISIONS]


@pytest.mark.slow
def test_held_out_false_positive_rate_is_below_the_ceiling_at_fresh_seeds(held_out):
    """The held-out runs: the Clopper-Pearson upper bound of the run-level false-positive rate is at most
    `HELD_OUT_CEILING`, a run counting as fired on any fire but a known engine imprecision's (`KNOWN_IMPRECISIONS`:
    the engine is wrong there, so its fire is no false positive); every run is on a calibrated axis, and the gate
    resolves at least `RESOLVED_FLOOR` of the observable quantities."""
    fired = {name: _false_positives(name, vs) for name, vs in held_out.items()}
    rates = gate.rates({name: bool(f) for name, f in fired.items()})
    assert rates["runs"][2][1] <= HELD_OUT_CEILING, (rates, {n: f for n, f in fired.items() if f})
    assert all(v.calibrated for vs in held_out.values() for v in vs)
    assert resolved([v for vs in held_out.values() for v in vs]) >= RESOLVED_FLOOR, rates


@pytest.mark.slow
def test_every_known_imprecision_still_fires(held_out):
    """Each `KNOWN_IMPRECISIONS` entry fires on its held-out run: once fixed it fails here and leaves the list."""
    for (name, quantity, tensor, step), mechanism in KNOWN_IMPRECISIONS.items():
        (v,) = [v for v in held_out[name] if (v.quantity, v.name, v.step) == (quantity, tensor, step)]
        assert v.verdict in gate.FIRES, (str(v), mechanism)
