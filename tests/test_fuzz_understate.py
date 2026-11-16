"""The one-sided under-statement fuzzer (experiments/fuzz/understate.py): its judge on synthetic slopes against its
null, a deterministic hunt on fixed seeds with its pipeline stages checked, and (slow) its calibrated bands and
held-out false-positive rates on the conformance cases at both windows."""
import dataclasses
import json
import random

import numpy as np
import pytest
from scipy.stats import binomtest

from experiments.fuzz import controls, gate, understate
from experiments.fuzz.graphs import OPTIMIZERS, Recipe, build, random_recipe
from experiments.fuzz.understate import CONFIRMATION, Finding
from tensor_engine import provenance
from tensor_engine.bounds import LOWER, UPPER
from tests.test_fuzz_gate import RATIOS, SEEDS as LAST_LOOK, slope, synthetic

pytestmark = pytest.mark.usefixtures("one_thread")

# Chosen before the bands were measured. The held-out half has 23 runs; a run fires with probability at most alpha =
# 0.05 at the calibrated band. The Clopper-Pearson upper bound is 0.28 at 2 fires of 23 and 0.34 at 3, so the ceiling
# 0.30 admits up to 2 fires: reached with probability 0.89 at a true rate of 0.05, and only 0.02 at 0.30, a rate it
# is meant to reject.
HELD_OUT_CEILING = 0.30
SEEDS = (13, 29)        # two small recipes (13 and 11 steps), a few seconds each


def verdict(stat, judge=CONFIRMATION):
    (v,) = judge.judge([stat])
    return v


def drifting(rng, first, rest, sd, split=gate.LOOKS[0]) -> gate.SlopeStat:
    """A width quantity (engine exponent 0) whose first ``split`` seeds have slope ``first`` and the others ``rest``."""
    a, b = synthetic(rng, slope(first), sd, split), synthetic(rng, slope(rest), sd, LAST_LOOK - split)
    return dataclasses.replace(a, values=a.values + b.values)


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
    cases = ((UPPER, ["agree", "under"], [True, False]), (LOWER, ["over", "agree"], [False, True]))
    for side, expected, slack in cases:
        found = [verdict(dataclasses.replace(s, side=side)) for s in (below, above)]
        assert [f.verdict for f in found] == expected and [f.slack for f in found] == slack
    assert not verdict(synthetic(rng, slope(0.0), 0.05)).slack


def test_a_lower_bound_never_fires_under_whatever_its_excess():
    rng = np.random.default_rng(2)
    for _ in range(40):
        s = dataclasses.replace(synthetic(rng, slope(rng.uniform(-1, 2)), rng.uniform(0.01, 0.3)), side=LOWER)
        assert verdict(s).verdict != "under"
        assert understate.growth(s, 5.0) == -np.inf


def test_pure_seed_noise_fires_under_at_most_at_the_stated_level():
    """Band 0 on both sides: 30 zero-mean quantities per run at Bonferroni level 0.05 / (30 x 3 looks) each look, two
    sided; the under side is one tail of that, so a run fires under with probability at most 0.05 however it stops
    (it is about 0.025). One-sided binomial test at 0.01 over 600 runs."""
    rng = np.random.default_rng(3)
    g = dataclasses.replace(CONFIRMATION, tolerance=0.0, over_tolerance=0.0)
    runs = 600
    fired = sum(any(v.verdict == "under" for v in g.judge([synthetic(rng, slope(0), 0.2) for _ in range(30)]))
                for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue > 0.01, fired


def test_the_detector_can_fire_on_noise_at_a_looser_level():
    rng = np.random.default_rng(4)
    g = dataclasses.replace(CONFIRMATION, tolerance=0.0, over_tolerance=0.0, alpha=0.5)
    runs = 400
    fired = sum(any(v.verdict == "under" for v in g.judge([synthetic(rng, slope(0), 0.2) for _ in range(30)]))
                for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue < 1e-6, fired


def test_a_side_stops_at_its_own_look_so_an_early_growth_agreement_is_final():
    """First 8 seeds at slope -0.1 (sd 0.14), the next 16 at +0.6: at the first look growth + h = 0.04 is inside the
    band, so the under side agrees there and the later growth cannot fire it; the shrinkage side is still open
    then (0.1 + h = 0.24), which is why a two-sided stopping rule runs on. `gate.excess` is the least firing band."""
    rng = np.random.default_rng(11)
    s = drifting(rng, -0.1, 0.6, 0.14)
    assert gate.excess([s], closed=understate.growth) < CONFIRMATION.tolerance
    assert verdict(s).verdict != "under"


@pytest.mark.parametrize("closed, side", [(understate.growth, "tolerance"), (understate.shrinkage, "over_tolerance")])
def test_the_one_sided_excess_is_the_least_band_at_which_a_run_does_not_fire(closed, side):
    """Runs mixing agreeing, edge, drifting and offset quantities of every bound side: the run fires the verdict at
    band b iff b < `gate.excess` of its side, for bands on a grid."""
    rng = np.random.default_rng(5)
    verdict_name = "under" if closed is understate.growth else "over"
    drifted = 0
    for _ in range(60):
        stats = [dataclasses.replace(drifting(rng, a, b, sd), side=bound) for a, b, sd, bound in zip(
            rng.uniform(-0.4, 0.4, 6), rng.uniform(-0.4, 0.8, 6), rng.uniform(0.02, 0.4, 6),
            (None, UPPER, LOWER, None, UPPER, LOWER))]
        e = gate.excess(stats, closed=closed)
        for band in np.linspace(0, 0.6, 61):
            judge = dataclasses.replace(CONFIRMATION, **{side: float(band)})
            fired = any(v.verdict == verdict_name for v in judge.judge(stats))
            assert fired == (band < e), (band, e)
            drifted += fired
    assert drifted > 100       # the grid has fires on it: the equivalence is not vacuous


def test_two_sided_gate_behaviour_is_unchanged_by_the_closed_parameter():
    rng = np.random.default_rng(6)
    stats = [synthetic(rng, slope(o), 0.1) for o in (-0.3, 0.0, 0.4)]
    assert gate.excess(stats) == gate.excess(stats, closed=gate.SlopeStat.closed)


def test_failed_measurements_have_their_verdicts():
    x = tuple(np.log(RATIOS))

    def failed(failure, reason):
        return gate.SlopeStat("delta", "g", 1, RATIOS, x, None, (), reason, failure, "width")

    verdicts = CONFIRMATION.judge([failed("diverged", "non-finite"), failed("mismatch", "unexpected zero RMS"),
                                 failed(None, "structural zero")])
    assert [v.verdict for v in verdicts] == ["diverged", "over", "unobservable"]


def test_an_unresolved_quantity_with_growth_above_the_band_is_a_candidate():
    rng = np.random.default_rng(7)
    edge = synthetic(rng, slope(CONFIRMATION.tolerance), 0.3)
    found = verdict(edge)
    assert found.verdict == "unresolved" and found.candidate
    assert not verdict(dataclasses.replace(edge, side=LOWER)).candidate
    assert not verdict(synthetic(rng, slope(0.0), 0.02)).candidate
    assert verdict(synthetic(rng, slope(0.5), 0.02)).candidate


def test_a_stored_confirmation_is_judged_at_the_candidate_count_it_is_read_at():
    rng = np.random.default_rng(8)
    band = CONFIRMATION.tolerance
    stat = synthetic(rng, slope(2 * band), band)     # h is about 0.5 band at scale 1 and 1.3 band at 10 ** 8
    entry = {"screened": dataclasses.asdict(verdict(stat)), "stat": understate.encode_stat(stat)}
    screened = Finding(**entry["screened"])
    assert understate.confirms(screened, understate.judge_entry(entry, 1))
    assert not understate.confirms(screened, understate.judge_entry(entry, 10 ** 8))
    assert not understate.confirms(screened, understate.judge_entry({**entry, "stat": None}, 1))


def test_a_divergence_is_confirmed_by_diverging_again_or_firing_under():
    flag = Finding("grad", "w", 1, "diverged", None, None, None, None, CONFIRMATION.tolerance)
    for found, expected in (("diverged", True), ("under", True), ("agree", False), ("over", False)):
        assert understate.confirms(flag, dataclasses.replace(flag, verdict=found)) == expected
    under = dataclasses.replace(flag, verdict="under")
    assert not understate.confirms(under, dataclasses.replace(under, verdict="diverged"))


def test_an_unbuilt_recipe_is_counted_once_in_the_summary():
    record = {"seed": 0, "generator": "arch", "status": "unbuilt", "op_kinds": {}, "runs": [],
              "outcomes": [{"optimizer": o, "status": "rejected", "family": "build: bad"} for o in ("adam", "sgd")]}
    s = understate.summary([record], [], [])
    assert s["refusals"] == {("arch", "rejected", "build: bad"): 2} and s["seeds"] == 1
    crashed = {**record, "status": "crashed", "outcomes": [], "family": "ValueError: boom"}
    assert understate.summary([crashed], [], [])["refusals"] == {("arch", "crashed", "ValueError: boom"): 1}


# ----- a deterministic hunt ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hunted(tmp_path_factory):
    out = tmp_path_factory.mktemp("understate")
    understate.hunt(SEEDS, out, generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=4)
    return out, understate.hunt_config(("arch",), (OPTIMIZERS["adam"],), ("width",))


def test_a_hunt_writes_consistent_records_and_resumes(hunted):
    out, config = hunted
    records = understate.read_lines(out / understate.SEEDS_FILE)
    assert [r["seed"] for r in records] == list(SEEDS) and all(r["config"] == config for r in records)
    for r in records:
        assert Recipe.from_json(r["recipe"]) == random_recipe(random.Random(r["seed"])) and r["generator"] == "arch"
        assert r["status"] == "measured" and [o["optimizer"] for o in r["outcomes"]] == ["adam"]
        for entry in r["runs"]:
            open_verdicts = ("under", "over", "diverged", "unresolved")
            assert sum(f["verdict"] in open_verdicts for f in entry["findings"]) == sum(
                n for v, n in entry["counts"].items() if v in open_verdicts)
            assert set(entry["counts"]) <= set(understate.VERDICTS) and sum(entry["counts"].values()) > 0
    again = (out / understate.SEEDS_FILE).read_text()
    understate.hunt(SEEDS, out, generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=4)
    assert (out / understate.SEEDS_FILE).read_text() == again


def test_every_candidate_has_a_stored_confirmation(hunted):
    out, _ = hunted
    records = understate.read_lines(out / understate.SEEDS_FILE)
    confirmations = understate.read_lines(out / understate.CONFIRMS_FILE)
    assert sum(len(c["confirmations"]) for c in confirmations) == understate.candidate_count(records)
    reproducers = understate.read_lines(out / understate.REPRODUCERS_FILE)
    text = understate.format_summary(understate.summary(records, confirmations, reproducers))
    assert f"{understate.candidate_count(records)} candidates screened" in text


def test_the_confirmation_measures_every_quantity_on_the_wide_window():
    recipe = random_recipe(random.Random(SEEDS[0]))
    stats = understate.confirm_stats(recipe, OPTIMIZERS["adam"], "width", understate.CONFIRM_OFFSET)
    compared = [s for s in stats if s.reason is None]
    assert compared and all(s.ratios[-1] / s.ratios[0] >= understate.CONFIRM_SPAN and s.seeds == gate.LOOKS[-1]
                            for s in compared)
    (entry,) = understate._entries([verdict(compared[0])], stats)
    assert understate.decode_stat(entry["stat"]) == compared[0]


def planted_stat(recipe, rng):
    """A confirmation stat under-stating the recipe's first op's forward by 1/2 along width."""
    name = build(recipe).ops[0].output.name
    s = synthetic(rng, slope(0.5), 0.1)
    return dataclasses.replace(s, quantity="forward", name=name)


def stub_measurements(monkeypatch, seen=None):
    """`understate.screen` flagging the first op's forward under on every recipe, `confirm_stats` returning a planted
    +1/2 slope on fresh seeds; ``seen`` collects the stage each ran in."""
    rng = np.random.default_rng(9)

    def screen(recipe, optimizer, axis, judge=CONFIRMATION):
        if seen is not None:
            seen.append("screen")
        return [verdict(planted_stat(recipe, rng), judge)]

    def confirm_stats(recipe, optimizer, axis, seed_offset, judge=CONFIRMATION):
        assert seed_offset in (understate.CONFIRM_OFFSET, understate.MINIMAL_OFFSET)
        if seen is not None:
            seen.append(("confirm", seed_offset))
        return [planted_stat(recipe, rng)]

    monkeypatch.setattr(understate, "screen", screen)
    monkeypatch.setattr(understate, "confirm_stats", confirm_stats)


def test_a_flagged_recipe_is_confirmed_minimised_and_reconfirmed_on_fresh_seeds(tmp_path, monkeypatch):
    seen = []
    stub_measurements(monkeypatch, seen)
    understate.hunt(SEEDS, tmp_path, generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=30)
    records = understate.read_lines(tmp_path / understate.SEEDS_FILE)
    confirmations = understate.read_lines(tmp_path / understate.CONFIRMS_FILE)
    assert [len(c["confirmations"]) for c in confirmations] == [1, 1] and understate.candidate_count(records) == 2
    (reproducer,) = understate.read_lines(tmp_path / understate.REPRODUCERS_FILE)
    assert reproducer["group"][0] == "forward" and reproducer["group"][2] == 1
    assert reproducer["shrink"]["status"] == "minimal"
    assert reproducer["shrink"]["steps_after"] <= reproducer["shrink"]["steps_before"]
    assert "%0 =" in reproducer["describe"] and Recipe.from_json(reproducer["recipe"]).steps
    (screened, confirmed), = understate.reproduced(reproducer, 2)
    assert confirmed.verdict == "under" and confirmed.tolerance == CONFIRMATION.tolerance and confirmed.measured > 0.4
    assert screened.tolerance == CONFIRMATION.tolerance
    assert ("confirm", understate.CONFIRM_OFFSET) in seen and ("confirm", understate.MINIMAL_OFFSET) in seen
    text = understate.format_summary(understate.summary(records, confirmations, [reproducer]))
    assert "2 candidates screened, 2 confirmed" in text and "reconfirmed" in text and "tensor" in text
    json.dumps(reproducer)


def test_every_stage_runs_in_the_plant_and_leaves_the_engine_restored(tmp_path, monkeypatch):
    """`hunt(plant=...)` with the measurements stubbed to assert the engine is planted when they run: one plant entry
    per screen, confirm and reproducer task, the engine function the real control replaces back afterwards."""
    original = provenance.correlated_along
    active = []

    class Probe:
        entries = 0

        def __enter__(self):
            Probe.entries += 1
            active.append(1)

        def __exit__(self, *exc):
            active.pop()
            return False

    real = next(c for c in controls.CONTROLS if c.name == "copy_axis_clt")
    probe = dataclasses.replace(real, name="probe", plant=Probe)
    monkeypatch.setattr(controls, "CONTROLS", (*controls.CONTROLS, probe))
    stub_measurements(monkeypatch)
    inner = understate.screen

    def screen(*args, **kwargs):
        assert active, "screened outside the plant"
        return inner(*args, **kwargs)

    inner_confirm = understate.confirm_stats

    def confirm_stats(*args, **kwargs):
        assert active, "confirmed outside the plant"
        return inner_confirm(*args, **kwargs)

    monkeypatch.setattr(understate, "screen", screen)
    monkeypatch.setattr(understate, "confirm_stats", confirm_stats)
    understate.hunt(SEEDS, tmp_path / "probe", generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=10,
                    plant="probe")
    lines = [len(understate.read_lines(tmp_path / "probe" / f)) for f in
             (understate.SEEDS_FILE, understate.CONFIRMS_FILE, understate.REPRODUCERS_FILE)]
    assert lines == [2, 2, 1] and Probe.entries == sum(lines) and not active
    assert understate.read_lines(tmp_path / "probe" / understate.SEEDS_FILE)[0]["config"]["plant"] == "probe"
    seen_planted = []

    def screen_in_real_plant(*args, **kwargs):
        seen_planted.append(provenance.correlated_along is not original)
        return inner(*args, **kwargs)

    monkeypatch.setattr(understate, "screen", screen_in_real_plant)
    monkeypatch.setattr(understate, "confirm_stats", inner_confirm)
    understate.hunt(SEEDS[:1], tmp_path / "real", generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=3,
                    plant="copy_axis_clt")
    assert seen_planted and all(seen_planted) and provenance.correlated_along is original


def test_a_crash_in_a_stage_is_recorded_not_raised(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    recipe = random_recipe(random.Random(SEEDS[0])).to_json()
    monkeypatch.setattr(understate, "check", boom)
    record = understate.screen_seed(SEEDS[0], ("arch",), (OPTIMIZERS["adam"],), ("width",))
    assert record["status"] == "crashed" and "boom" in record["message"] and record["recipe"] == recipe
    group = ("forward", "linear", 1, "adam", "width")
    monkeypatch.setattr(understate, "budgeted_shrink", boom)
    out = understate.reproducer_task((group, recipe, 3, None))
    assert out["status"] == "crashed" and out["group"] == list(group) and "boom" in out["message"]
    lost = understate.confirm_task(({"seed": 0, "recipe": recipe, "runs": []}, "adam", "width", None))
    assert lost["status"] == "crashed" and lost["seed"] == 0


# ----- the calibrated bands and their held-out false-positive rates -----------------------------------------------

@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects():
    reselected = understate.reselect(understate.CONFIRM_SPAN)
    assert reselected == CONFIRMATION, reselected


@pytest.mark.slow
def test_held_out_false_positive_rates_are_below_the_ceiling_at_fresh_seeds():
    rates = understate.held_out_rates(CONFIRMATION, understate.CONFIRM_SPAN)
    for side in ("under", "over"):
        assert rates[side]["runs"][2][1] <= HELD_OUT_CEILING, (side, rates[side])
    assert not rates["left_out"], rates["left_out"]
