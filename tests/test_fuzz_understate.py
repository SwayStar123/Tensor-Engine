"""The one-sided under-statement fuzzer (experiments/fuzz/understate.py): its judge on synthetic slopes against its
null, a deterministic hunt on fixed seeds, and (slow) its calibrated band and seed-noise intervals at the operating
point."""
import dataclasses
import json
import math
import random

import numpy as np
import pytest
from scipy.stats import binomtest

from experiments.fuzz import gate, understate
from experiments.fuzz.graphs import OPTIMIZERS, Recipe, random_recipe
from experiments.fuzz.understate import UNDERSTATE
from tensor_engine.bounds import LOWER, UPPER
from tests.test_fuzz_gate import RATIOS, slope, synthetic

pytestmark = pytest.mark.usefixtures("one_thread")

# The 95% Clopper-Pearson upper bound of the held-out run-level false-positive rate must stay below this; chosen as the
# gate's own ceiling (tests/test_fuzz_gate.py), the same procedure at the same alpha with half the failure sides.
HELD_OUT_CEILING = 0.25
# The Welch-interval coverage of the seed-noise check must stay above this (nominal 0.95; quantities of one recipe are
# correlated, so the interval is wide, and 0.9 is a failure of the intervals, not of sampling).
COVERAGE_FLOOR = 0.9


def verdict(stat, judge=UNDERSTATE):
    (v,) = judge.judge([stat])
    return v


# ----- the judge on synthetic slopes ------------------------------------------------------------------------------

def test_a_planted_half_excess_is_an_under_statement_and_a_half_deficit_an_over_statement():
    rng = np.random.default_rng(0)
    for _ in range(30):
        assert verdict(synthetic(rng, slope(0.5), 0.1)).verdict == "under"
        assert verdict(synthetic(rng, slope(-0.5), 0.1)).verdict == "over"
        assert verdict(synthetic(rng, slope(0.0), 0.1)).verdict == "agree"


def test_an_upper_bounds_slack_is_flagged_not_over_and_a_lower_bounds_excess_is_never_under():
    rng = np.random.default_rng(1)
    below, above = synthetic(rng, slope(-0.5), 0.05), synthetic(rng, slope(0.5), 0.05)
    assert [verdict(dataclasses.replace(s, side=UPPER)).verdict for s in (below, above)] == ["agree", "under"]
    assert [verdict(dataclasses.replace(s, side=LOWER)).verdict for s in (below, above)] == ["over", "agree"]
    assert [verdict(dataclasses.replace(s, side=UPPER)).slack for s in (below, above)] == [True, False]
    assert [verdict(dataclasses.replace(s, side=LOWER)).slack for s in (below, above)] == [False, True]
    assert not any(v.slack for v in UNDERSTATE.judge([synthetic(rng, slope(0.0), 0.05)]))


def test_a_lower_bound_never_fires_under_whatever_its_excess():
    rng = np.random.default_rng(2)
    for _ in range(40):
        s = dataclasses.replace(synthetic(rng, slope(rng.uniform(-1, 2)), rng.uniform(0.01, 0.3)), side=LOWER)
        assert verdict(s).verdict != "under"
        assert understate.growth(s, 5.0) == -math.inf


def test_pure_seed_noise_fires_under_at_most_at_the_stated_level():
    """Band 0 (nothing agrees, every quantity at every look): 30 zero-mean quantities per run, Bonferroni level
    0.05 / (30 x 3 looks), two-sided so an upper tail 0.05 / 180 at most; the run-level under rate is then at most
    0.05 (it is about 0.025: one tail of two). One-sided binomial test at 0.01 over 600 runs."""
    rng = np.random.default_rng(3)
    g = dataclasses.replace(UNDERSTATE, tolerance=0.0)
    runs = 600
    fired = sum(any(v.verdict == "under" for v in g.judge([synthetic(rng, slope(0), 0.2) for _ in range(30)]))
                for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue > 0.01, fired


def test_the_detector_can_fire_on_noise_at_a_looser_level():
    rng = np.random.default_rng(4)
    g = dataclasses.replace(UNDERSTATE, tolerance=0.0, alpha=0.5)
    runs = 400
    fired = sum(any(v.verdict == "under" for v in g.judge([synthetic(rng, slope(0), 0.2) for _ in range(30)]))
                for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue < 1e-6, fired


def test_the_one_sided_excess_is_the_least_band_at_which_a_run_does_not_fire_under():
    rng = np.random.default_rng(5)
    for _ in range(40):
        stats = [dataclasses.replace(synthetic(rng, slope(o), sd), side=side) for o, sd, side in
                 zip(rng.uniform(-0.4, 0.4, 6), rng.uniform(0.02, 0.4, 6), (None, UPPER, LOWER, None, UPPER, LOWER))]
        e = gate.excess(stats, closed=understate.growth)
        for band in np.linspace(0, 0.6, 61):
            judge = dataclasses.replace(UNDERSTATE, tolerance=float(band))
            assert any(v.verdict == "under" for v in judge.judge(stats)) == (band < e), (band, e)


def test_two_sided_gate_behaviour_is_unchanged_by_the_closed_parameter():
    rng = np.random.default_rng(6)
    stats = [synthetic(rng, slope(o), 0.1) for o in (-0.3, 0.0, 0.4)]
    assert gate.excess(stats) == gate.excess(stats, closed=gate.SlopeStat.closed)


def test_failed_measurements_have_their_verdicts():
    x = tuple(np.log(RATIOS))

    def failed(verdict, reason):
        return gate.SlopeStat("delta", "g", 1, RATIOS, x, None, (), reason, verdict, "width")

    verdicts = UNDERSTATE.judge([failed("diverged", "non-finite"), failed("mismatch", "unexpected zero RMS"),
                                 failed(None, "structural zero")])
    assert [v.verdict for v in verdicts] == ["diverged", "over", "unobservable"]


SEEDS = (13, 29)        # two small recipes (13 and 11 steps), a few seconds each


# ----- a deterministic hunt ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hunted(tmp_path_factory):
    out = tmp_path_factory.mktemp("understate")
    understate.hunt(SEEDS, ("arch",), (OPTIMIZERS["adam"],), ("width",), out, budget=4)
    return out, understate.hunt_config(("arch",), (OPTIMIZERS["adam"],), ("width",))


def test_a_hunt_writes_consistent_records_and_resumes(hunted):
    out, config = hunted
    records = understate.read_lines(out / understate.SEEDS_FILE)
    assert [r["seed"] for r in records] == list(SEEDS) and all(r["config"] == config for r in records)
    for r in records:
        recipe = Recipe.from_json(r["recipe"])
        assert recipe == random_recipe(random.Random(r["seed"])) and r["generator"] == "arch"
        assert r["status"] == "measured" and [o["optimizer"] for o in r["outcomes"]] == ["adam"]
        for entry in r["runs"]:
            assert sum(entry["counts"].values()) > 0, entry
            assert set(entry["counts"]) <= set(understate.VERDICTS)
            assert sum(f["verdict"] in ("under", "over", "diverged", "unresolved") for f in entry["findings"]) == sum(
                n for v, n in entry["counts"].items() if v in ("under", "over", "diverged", "unresolved"))
    again = (out / understate.SEEDS_FILE).read_text()
    understate.hunt(SEEDS, ("arch",), (OPTIMIZERS["adam"],), ("width",), out, budget=4)
    assert (out / understate.SEEDS_FILE).read_text() == again


def test_every_screened_flag_has_a_confirmation_and_every_confirmation_a_reproducer_or_none(hunted):
    out, _ = hunted
    records = understate.read_lines(out / understate.SEEDS_FILE)
    flags = sum(f["verdict"] in understate.FLAGS for r in records for e in r["runs"] for f in e["findings"])
    confirmations = understate.read_lines(out / understate.CONFIRMS_FILE)
    assert sum(len(c["confirmations"]) for c in confirmations) == flags
    assert all(c["flags"] == flags for c in confirmations)
    groups = {(x["screened"]["quantity"], x["screened"]["step"]) for c in confirmations for x in c["confirmations"]
              if x["confirmed"]}
    reproducers = understate.read_lines(out / understate.REPRODUCERS_FILE)
    assert {(r["group"][0], r["group"][2]) for r in reproducers} <= groups
    text = understate.format_summary(understate.summary(records, confirmations, reproducers))
    assert f"screened {flags}" in text and json.dumps(reproducers)


# ----- the calibration and the seed-noise null at the operating point ---------------------------------------------

@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects():
    reselected = understate.reselect()
    assert (reselected.tolerance, reselected.axes, reselected.looks) == (UNDERSTATE.tolerance, UNDERSTATE.axes,
                                                                      UNDERSTATE.looks)


@pytest.mark.slow
def test_held_out_false_positive_rate_is_below_the_ceiling_at_fresh_seeds():
    rates = understate.held_out_rates(UNDERSTATE)
    assert rates["runs"][2][1] <= HELD_OUT_CEILING, rates


@pytest.mark.slow
def test_seed_noise_intervals_cover_at_the_stated_level_on_random_recipes():
    """Two disjoint halves of 16 seeds on 12 random recipes: the Welch interval at 0.05 covers the difference of the
    halves' mean slopes for at least `COVERAGE_FLOOR` of the quantities."""
    recipes = [random_recipe(random.Random(s)) for s in range(12)]
    covered, total = understate.seed_noise(recipes, OPTIMIZERS["adam"])
    assert total > 100 and covered / total >= COVERAGE_FLOOR, (covered, total)


def test_a_flagged_recipe_is_confirmed_and_minimised_to_a_reproducer(tmp_path, monkeypatch):
    """The pipeline with the measurement stubbed to under-state the first op's forward on every recipe: the flag is
    screened, confirmed (the stub's confirmation fires `under`), shrunk under the predicate and re-confirmed."""
    def stub(recipe, verdict):
        graph = understate.build(recipe)
        op = graph.ops[0]
        return understate.Finding("forward", op.output.name, 1, verdict, 0.0, 0.5, 0.5, 0.05, 0.23, seeds=8)

    monkeypatch.setattr(understate, "screen", lambda recipe, optimizer, axis, judge=UNDERSTATE: [stub(recipe, "under")])
    monkeypatch.setattr(understate, "confirm", lambda recipe, optimizer, axis, flags, offset=0:
                        [stub(recipe, "under")])
    understate.hunt(SEEDS, ("arch",), (OPTIMIZERS["adam"],), ("width",), tmp_path, budget=30)
    records = understate.read_lines(tmp_path / understate.SEEDS_FILE)
    confirmations = understate.read_lines(tmp_path / understate.CONFIRMS_FILE)
    assert [len(c["confirmations"]) for c in confirmations] == [1, 1] and all(c["flags"] == 2 for c in confirmations)
    (reproducer,) = understate.read_lines(tmp_path / understate.REPRODUCERS_FILE)
    assert reproducer["group"][0] == "forward" and reproducer["group"][2] == 1
    assert reproducer["reconfirmed"] and reproducer["shrink"]["status"] == "minimal"
    assert reproducer["shrink"]["steps_after"] <= reproducer["shrink"]["steps_before"]
    assert reproducer["executed"] == [0.5, 0.05] and "%0 =" in reproducer["describe"]
    assert Recipe.from_json(reproducer["recipe"]).steps


def test_a_diverged_screen_is_confirmed_by_diverging_again_or_firing_under():
    flag = understate.Finding("grad", "w", 1, "diverged", None, None, None, None, 0.23)
    for verdict, expected in (("diverged", True), ("under", True), ("agree", False), ("over", False)):
        assert understate.confirms(flag, dataclasses.replace(flag, verdict=verdict)) == expected
    under = dataclasses.replace(flag, verdict="under")
    assert not understate.confirms(under, dataclasses.replace(under, verdict="diverged"))


def test_a_plant_is_entered_in_every_stage_and_recorded_in_the_config():
    from experiments.fuzz import controls
    entered = []

    class Probe:
        def __enter__(self):
            entered.append(1)

        def __exit__(self, *exc):
            return False

    control = dataclasses.replace(controls.CONTROLS[0], name="probe", plant=Probe)
    controls_before = controls.CONTROLS
    try:
        controls.CONTROLS = (*controls_before, control)
        with understate.planted("probe"):
            pass
        assert entered == [1] and understate.hunt_config(("arch",), (), ("width",), "probe")["plant"] == "probe"
        with understate.planted(None), understate.planted(controls_before[0].name):
            pass
    finally:
        controls.CONTROLS = controls_before
