"""The one-sided under-statement fuzzer (experiments/fuzz/understate.py): its judge on synthetic slopes against its
null, a deterministic hunt on fixed seeds with its pipeline stages checked, and (slow) its calibrated bands, held-out
false-positive rates and pipeline rate on the conformance cases at the confirmation window (`CONFIRM_SPAN`)."""
import dataclasses
import json
import math
import os
import random

import numpy as np
import pytest
from scipy.stats import binomtest

from experiments.fuzz import controls, gate, mutants, run, understate
from experiments.fuzz.graphs import OPTIMIZERS, Recipe, build, measure_kwargs, random_recipe
from experiments.fuzz.ops import random_ops_recipe
from experiments.fuzz.shrink import shrink_recipe
from experiments.fuzz.understate import CONFIRMATION, Finding
from tensor_engine import provenance, validate
from tensor_engine.bounds import LOWER, UPPER
from tests.test_fuzz_gate import RATIOS, SEEDS as LAST_LOOK, slope, synthetic

pytestmark = pytest.mark.usefixtures("one_thread")

# The held-out and pipeline tests let at most `gate.admitted` runs fire.
SEEDS = (13, 29)        # two small `arch` recipes (13 and 11 steps), a few seconds each
OPS_SEEDS = (44,)       # a small `ops` recipe with 4 screened candidates at the calibrated band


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


def test_a_candidate_is_judged_on_the_under_sides_own_deciding_look():
    """The under side agrees at the first look (8 seeds at minus the over band, sd 0.02) while the shrinkage side stays
    open on its band's edge; the later noisy seeds widen the final interval until growth + h exceeds the band, which
    the verdict's final look shows but the under side, already closed, does not."""
    rng = np.random.default_rng(0)
    edge = CONFIRMATION.over_tolerance
    first, rest = synthetic(rng, slope(-edge), 0.02, gate.LOOKS[0]), synthetic(rng, slope(edge), 2.0, 16)
    found = verdict(dataclasses.replace(first, values=first.values + rest.values))
    assert found.verdict == "unresolved" and found.up is False
    assert found.deviation + found.half_width > found.tolerance        # a final-look rule would flag it
    assert not found.candidate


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


def reproducer_of(*entries, group=("forward", "linear", 1, "adam", "width")):
    return {"group": list(group), "shrink": {"status": "minimal", "steps_before": 3, "steps_after": 2}, "recipe": {},
            "describe": "%0 = input()", "confirmations": list(entries)}


def entry_of(stat, verdict_name):
    screened = dataclasses.replace(verdict(stat), verdict=verdict_name) if stat.reason is None else None
    return {"screened": dataclasses.asdict(screened or Finding(stat.quantity, stat.name, stat.step, verdict_name, None,
                                                               None, None, None, CONFIRMATION.tolerance)),
            "stat": understate.encode_stat(stat)}


def test_a_summary_ranks_under_confirmations_by_deviation_and_lists_divergences_apart():
    rng = np.random.default_rng(10)
    x = tuple(np.log(RATIOS))
    nan = gate.SlopeStat("grad", "blown", 1, RATIOS, x, None, (), "non-finite or negative RMS [nan, 1.0]", "diverged",
                         "width")
    weak = dataclasses.replace(synthetic(rng, slope(0.3), 0.05), name="weak", quantity="forward")
    strong = dataclasses.replace(synthetic(rng, slope(0.6), 0.05), name="strong", quantity="forward")
    reproducers = [reproducer_of(entry_of(nan, "diverged"), entry_of(weak, "under"), entry_of(strong, "under"))]
    s = understate.summary([], [], reproducers)
    assert s["reproducers"][0]["current"] is False and len(s["reproducers"][0]["reproduced"]) == 3
    text = understate.format_summary(s)
    assert "tensor strong" in text and "tensor weak" not in text
    assert "diverged tensor blown: non-finite or negative RMS" in text and "no longer confirmed" in text
    assert "0 candidates screened, confirmed: 0 under, 0 diverged" in text


def test_a_summary_counts_diverged_confirmations_apart_from_under_ones():
    rng = np.random.default_rng(13)
    x = tuple(np.log(RATIOS))
    nan = gate.SlopeStat("grad", "blown", 1, RATIOS, x, None, (), "non-finite or negative RMS [nan, 1.0]", "diverged",
                         "width")
    strong = dataclasses.replace(synthetic(rng, slope(0.6), 0.05), name="strong", quantity="forward")
    record = {"seed": 0, "generator": "arch", "status": "measured", "op_kinds": {}, "outcomes": [],
              "recipe": random_recipe(random.Random(SEEDS[0])).to_json(), "runs": [
        {"optimizer": "adam", "axis": "width", "counts": {}, "slack": 0, "findings": [
            dataclasses.asdict(Finding("grad", "blown", 1, "diverged", None, None, None, None, 0.09)),
            dataclasses.asdict(verdict(strong))]}]}
    confirmation = {"seed": 0, "optimizer": "adam", "axis": "width",
                    "confirmations": [entry_of(nan, "diverged"), entry_of(strong, "under")]}
    assert understate.summary([record], [confirmation], [])["confirmed"] == {"under": 1, "diverged": 1}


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
    understate.hunt(SEEDS, out, generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=4, isolate=True)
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


def test_every_candidate_is_confirmed_on_the_wide_window_under_its_own_key(tmp_path):
    understate.hunt(OPS_SEEDS, tmp_path, generators=("ops",), optimizers=(OPTIMIZERS["adam"],), budget=2)
    records = understate.read_lines(tmp_path / understate.SEEDS_FILE)
    confirmations = understate.read_lines(tmp_path / understate.CONFIRMS_FILE)
    candidates = {(r["seed"], f.key) for r in records for e in r["runs"] for f in understate.candidates(e)}
    assert len(candidates) == understate.candidate_count(records) > 0
    stored = {}
    for c in confirmations:
        for e in c["confirmations"]:
            f = Finding(**e["screened"])
            stat = understate.decode_stat(e["stat"])
            assert stat.key == f.key and stat.ratios[-1] / stat.ratios[0] >= understate.CONFIRM_SPAN
            assert stat.seeds == gate.LOOKS[-1]
            stored[c["seed"], f.key] = stat
    assert set(stored) == candidates
    text = understate.format_summary(understate.summary(records, confirmations,
                                                         understate.read_lines(tmp_path / understate.REPRODUCERS_FILE)))
    assert f"{len(candidates)} candidates screened" in text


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
    (screened, confirmed, how), = understate.reproduced(reproducer, 2)
    assert how == "under"
    assert confirmed.verdict == "under" and confirmed.tolerance == CONFIRMATION.tolerance and confirmed.measured > 0.4
    assert screened.tolerance == CONFIRMATION.tolerance
    assert ("confirm", understate.CONFIRM_OFFSET) in seen and ("confirm", understate.MINIMAL_OFFSET) in seen
    text = understate.format_summary(understate.summary(records, confirmations, [reproducer]))
    assert "2 candidates screened, confirmed: 2 under, 0 diverged" in text
    assert "reconfirmed" in text and "tensor" in text
    json.dumps(reproducer)


def test_every_stage_runs_in_the_plant_and_leaves_the_engine_restored(tmp_path, monkeypatch):
    """`hunt(plant=...)` with the measurements stubbed to assert the engine is planted when they run: one plant entry
    per screen, confirm and reproducer task, the engine function the real control replaces back afterwards."""
    original = provenance.correlated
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
        seen_planted.append(provenance.correlated is not original)
        return inner(*args, **kwargs)

    monkeypatch.setattr(understate, "screen", screen_in_real_plant)
    monkeypatch.setattr(understate, "confirm_stats", inner_confirm)
    understate.hunt(SEEDS[:1], tmp_path / "real", generators=("arch",), optimizers=(OPTIMIZERS["adam"],), budget=3,
                    plant="copy_axis_clt")
    assert seen_planted and all(seen_planted) and provenance.correlated is original


def test_a_crash_in_a_stage_is_recorded_not_raised(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    recipe = random_recipe(random.Random(SEEDS[0])).to_json()
    monkeypatch.setattr(run, "check", boom)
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


def raised(s: gate.SlopeStat, by: float) -> gate.SlopeStat:
    """``s`` with its slope raised by ``by``: an under-statement of ``by`` planted in its measurement."""
    power = validate._POWER.get(s.quantity, 1)
    return dataclasses.replace(s, values=tuple(tuple(v * math.exp(power * by * x) for v, x in zip(seed, s.x))
                                               for seed in s.values))


@pytest.mark.slow
def test_held_out_false_positive_rates_are_below_the_ceiling_and_a_planted_under_statement_fires():
    """The held-out null runs at fresh seeds fire each side at most `gate.admitted` times; raising the slope of each
    run's most precise point prediction by twice the band fires it ``under`` in every run."""
    rates = understate.held_out_rates(CONFIRMATION, understate.CONFIRM_SPAN)
    fired = {n: [str(v) for v in CONFIRMATION.judge(s) if v.verdict in ("under", "over")]
             for n, s in rates["stats"].items()}
    for side in ("under", "over"):
        assert rates[side]["runs"][0] <= gate.admitted(rates[side]["runs"][1]), (side, rates[side], fired)
    assert not rates["left_out"], rates["left_out"]
    for name, stats in rates["stats"].items():
        verdicts = CONFIRMATION.judge(stats)
        points = [i for i, s in enumerate(stats) if s.reason is None and s.side is None]
        assert points, name
        i = min(points, key=lambda i: verdicts[i].half_width)
        planted = [raised(s, 2 * CONFIRMATION.tolerance) if j == i else s for j, s in enumerate(stats)]
        assert CONFIRMATION.judge(planted)[i].verdict == "under", (name, stats[i].key, verdicts[i])


@pytest.mark.slow
def test_the_hunt_pipeline_has_a_false_positive_rate_below_the_ceiling_on_held_out_conformance_runs():
    """Screen, candidates, wide re-measurement and `judge_entry` at the candidate count the held-out runs produce
    (`understate.pipeline_rates`): at most `gate.admitted` runs have a confirmed candidate (each a false positive)."""
    rates = understate.pipeline_rates()
    assert rates["runs"][0] <= gate.admitted(rates["runs"][1]), rates


# ----- a task that does not survive is a record ----------------------------------------------------------------------

def test_a_lost_worker_is_that_tasks_record_and_the_others_complete():
    """`os._exit(n)` kills the disposable worker as an OOM kill does: the task's record has status ``worker_lost``
    under its identity, and the pool of tasks goes on."""
    records = list(understate.isolated(os._exit, [3, 4], lambda task: {"id": task}, workers=2, seconds=120))
    assert sorted(r["id"] for r in records) == [3, 4]
    assert all(r["status"] == "worker_lost" and "code" in r["reason"] for r in records)


def test_a_hunt_records_a_task_over_its_deadline_and_summarises_it(tmp_path):
    understate.hunt(OPS_SEEDS, tmp_path, generators=("ops",), optimizers=(OPTIMIZERS["adam"],), isolate=True,
                    seconds=0.01)
    (record,) = understate.read_lines(tmp_path / understate.SEEDS_FILE)
    assert record["status"] == "timed_out" and record["seed"] == OPS_SEEDS[0] and record["runs"] == []
    s = understate.summary([record], [], [])
    assert list(s["refusals"].values()) == [1] and next(iter(s["refusals"]))[:2] == ("ops", "timed_out")
    assert not (tmp_path / understate.CONFIRMS_FILE).read_text()


def test_a_hunt_through_disposable_workers_matches_its_in_process_records(tmp_path):
    """Seed 12 (`ops`, one candidate): the isolated hunt's seed record is the in-process one."""
    inner = tmp_path / "in"
    understate.hunt((12,), tmp_path / "iso", generators=("ops",), optimizers=(OPTIMIZERS["adam"],), budget=2,
                    isolate=True)
    understate.hunt((12,), inner, generators=("ops",), optimizers=(OPTIMIZERS["adam"],), budget=2)
    (a,), (b,) = (understate.read_lines(d / understate.SEEDS_FILE) for d in (tmp_path / "iso", inner))
    assert {**a, "seconds": 0} == {**b, "seconds": 0}


def test_a_recipe_over_the_element_budget_is_refused_before_it_runs(monkeypatch):
    recipe = random_recipe(random.Random(SEEDS[0]))
    top = gate.extended(understate.run.RATIOS, understate.CONFIRM_SPAN)[-1]
    n = understate.largest_tensor(recipe, "width", top)
    assert 0 < n <= understate.ELEMENT_BUDGET
    monkeypatch.setattr(understate, "ELEMENT_BUDGET", n - 1)
    with pytest.raises(understate.BudgetError, match="largest tensor at ratio 32"):
        understate.confirm_stats(recipe, OPTIMIZERS["adam"], "width", understate.CONFIRM_OFFSET)
    monkeypatch.setattr(understate, "ELEMENT_BUDGET", 1)      # the screen's top ratio is smaller: refuses at 1
    record = understate.screen_seed(SEEDS[0], ("arch",), (OPTIMIZERS["adam"],), ("width",))
    assert [r["status"] for r in record["runs"]] == ["rejected"] and "over the budget" in record["runs"][0]["message"]
    assert "over the budget N" in record["runs"][0]["family"]


def test_a_confirmation_over_the_budget_is_recorded_as_a_refusal(monkeypatch):
    recipe = random_recipe(random.Random(SEEDS[0])).to_json()
    monkeypatch.setattr(understate, "ELEMENT_BUDGET", 1)
    flag = dataclasses.asdict(Finding("forward", "x", 1, "under", 0.0, 0.5, 0.5, 0.05, 0.09, up=True,
                                      up_deviation=0.5, up_half_width=0.05))
    record = {"seed": 0, "recipe": recipe, "runs": [{"optimizer": "adam", "axis": "width", "findings": [flag]}]}
    out = understate.confirm_task((record, "adam", "width", None))
    assert out["status"] == "rejected" and out["seed"] == 0 and "over the budget" in out["message"]
    assert understate.summary([], [out], [])["confirmation_failures"] == [(0, "rejected", out["family"])]


def growing(recipe, axis="width"):
    return [d for d in recipe.dims if d.base is not None and dict(d.axes).get(axis, "0") != "0"]


def test_a_reproducers_shrink_stops_at_the_sizes_the_band_is_calibrated_at():
    floor = understate.calibrated_floor("width")
    assert floor == 2       # `heads` of depth_read, score_bias and the other width cases of the calibration half
    recipe = random_recipe(random.Random(SEEDS[0]))
    recipe = dataclasses.replace(recipe, dims=tuple(dataclasses.replace(d, base=16) if d in growing(recipe) else d
                                                    for d in recipe.dims))
    fails = understate.above_floor(lambda candidate: bool(growing(candidate)), recipe, "width")
    small = shrink_recipe(recipe, fails)
    assert growing(small) and {d.base for d in growing(small)} == {floor}
    assert not fails(dataclasses.replace(small, dims=tuple(dataclasses.replace(d, base=1) if d in growing(small) else d
                                                            for d in small.dims)))


# ----- float32 rounding of an exact zero -------------------------------------------------------------------------

def _rounded(recipe, seeds=3):
    kwargs = measure_kwargs(recipe)
    stats = gate.slopes(lambda: build(recipe), OPTIMIZERS["adam"], "width", ratios=run.RATIOS, looks=(seeds,),
                        **kwargs)
    return stats, gate.rounded(stats, lambda: build(recipe), OPTIMIZERS["adam"], "width", ratios=run.RATIOS, **kwargs)


def test_a_centred_norms_mean_over_its_own_axis_is_float32_rounding_and_unobservable():
    """Ops seed 58 takes the mean of a layer norm (gain 1 at init) over the axis it normalises: zero in exact
    arithmetic, about 1e-8 in float32 at every ratio. Its forward is floored, and so is a quantity computed from it
    alone (the forward of the map it feeds)."""
    recipe = random_ops_recipe(random.Random(58))
    graph = build(recipe)
    (mean,) = [op for op in graph.ops if op.kind == "feature_reduce" and op.inputs[0].producer.kind == "norm"
               and op.attrs["over"] == op.inputs[0].producer.attrs["over"].extents]
    (head,) = [op for op in graph.ops if [x.name for x in op.inputs] == [mean.output.name]]
    stats, rounded = _rounded(recipe)
    floored = {s.key for s in rounded if s.reason and s.reason.startswith("float32 rounding")}
    assert {("forward", mean.output.name, 1), ("forward", head.output.name, 1)} <= floored
    assert all(s.reason is None for s in stats if s.key in floored)


def test_nothing_is_floored_where_no_quantity_is_an_exact_zero():
    """The null: the mlp conformance run (no exact zero) and ops seed 175 keep every measured quantity."""
    stats, rounded = _rounded(random_ops_recipe(random.Random(175)))
    assert rounded == stats
    mlp = mutants.config("mlp", "adam")
    stats = mlp.trusted_slopes()
    kwargs = {k: v for k, v in mlp.kwargs.items() if k != "gradient_scale"}
    assert gate.rounded(stats, mlp.graph, OPTIMIZERS["adam"], mlp.axis, **kwargs) == stats


# ----- the standing gates: what the fuzzer confirms on master, and what a planted control adds ----------------

# The under-statements the hunts below confirm on master, keyed by tensor or parameter name (recipes are deterministic),
# each with its mechanism (findings 2026-11-16). A new confirmation fails; a fix forces its entries off the list. A
# mechanism's pattern (experiments/fuzz/controls.py) places the bug by structure: every entry's name must be where its
# own mechanism's pattern, and no other's, puts one (`test_every_known_entry_is_where_its_mechanism_places_a_bug`).
MECHANISMS = {
    "weight along copies": controls.weight_along_copies,       # finding 1; the copy_axis_gradient control
    "weight over copies": controls.weight_over_copies,         # finding 4: the sign step's fan-in dilution
    "copies read alike": controls.copies_read_alike,           # finding 2: expand's backward read CLT
}


def known(seed: int, mechanism: str, *entries) -> dict:
    """{(seed, quantity, name, step, optimizer, axis): mechanism} of (quantity, name, step) entries, adam, width."""
    return {(seed, *entry, "adam", "width"): mechanism for entry in entries}


ALONG, OVER, _ = MECHANISMS        # copies read alike: no live entry (seed 35 W3 fixed by 82ffe0997)
KNOWN_FAST = known(175, ALONG, ("delta", "W11", 1), ("delta", "W11", 3), ("delta", "sum12", 1), ("delta", "sum12", 3),
                   ("param", "W11", 1), ("delta", "W_out15", 1), ("delta", "W_out15", 3))
KNOWN_OPS = {
    **known(2, OVER, ("delta", "W5", 1), ("delta", "sum6", 1)),
    **known(27, ALONG, ("delta", "W7", 1), ("delta", "W7", 3), ("delta", "reshape11", 1), ("delta", "reshape11", 3),
            ("param", "W7", 1)),
    **known(28, ALONG, ("param", "W7", 1)),
    **known(32, ALONG, ("delta", "copies17", 1), ("delta", "copies17", 3), ("delta", "ln16", 1), ("delta", "ln16", 3),
            ("param", "W11", 1)),
}
KNOWN_ARCH = {}         # the six smallest `arch` recipes confirm nothing


def test_every_known_entry_is_where_its_mechanism_places_a_bug():
    for (seed, _, name, *_), mechanism in {**KNOWN_FAST, **KNOWN_OPS}.items():
        graph = build(random_ops_recipe(random.Random(seed)))
        placing = {m for m, pattern in MECHANISMS.items() if name in pattern(graph)}
        assert placing == {mechanism}, (seed, name, mechanism, placing)


def hunted_records(out, seeds, generator, plant=None, workers=1):
    understate.hunt(seeds, out, generators=(generator,), optimizers=(OPTIMIZERS["adam"],), budget=0, plant=plant,
                    workers=workers)
    return [understate.read_lines(out / f) for f in (understate.SEEDS_FILE, understate.CONFIRMS_FILE)]


def standing(confirmed: set, known: dict) -> tuple[set, set]:
    """(new, gone): the confirmations a known list lacks, and its entries no longer confirmed."""
    return confirmed - known.keys(), known.keys() - confirmed


def test_a_new_under_statement_on_a_second_op_of_the_same_kind_fails_the_gate(tmp_path, monkeypatch):
    """Stubbed measurements flag the forward of chosen linears of arch seed 13. Against a known list recorded with the
    first flagged, a second linear's flag is new, and a fix of the first beside a new flag on the second is one new
    and one gone, though both share (quantity, op kind, step)."""
    recipe = random_recipe(random.Random(SEEDS[0]))
    first, second = [op.output.name for op in build(recipe).ops if op.kind == "linear"][:2]
    rng = np.random.default_rng(12)

    def hunted(label, names) -> set:
        def stats():
            return [dataclasses.replace(synthetic(rng, slope(0.5), 0.1), name=n) for n in sorted(names)]
        monkeypatch.setattr(understate, "screen", lambda recipe, optimizer, axis, judge=CONFIRMATION:
                            judge.judge(stats()))
        monkeypatch.setattr(understate, "confirm_stats", lambda *args, **kwargs: stats())
        return understate.confirmed(*hunted_records(tmp_path / label, SEEDS[:1], "arch"))
    one, both, moved = hunted("one", {first}), hunted("both", {first, second}), hunted("moved", {second})
    known = dict.fromkeys(one, "its mechanism")
    assert len(one) == 1 and standing(one, known) == (set(), set())
    assert standing(both, known) == (both - one, set()) and len(both - one) == 1
    (new,), (gone,) = standing(moved, known)
    assert new[2] == second and gone[2] == first
    kinds = understate.read_lines(tmp_path / "one" / understate.SEEDS_FILE)[0]["op_kinds"]
    assert kinds[first] == kinds[second] == "linear"


def test_the_hunt_confirms_exactly_the_known_under_statements_and_a_plant_adds_its_own(tmp_path):
    """Ops seed 175 (a weight applied along a copy axis) on master, and again with the copy_axis_clt plant: the
    confirmed set is `KNOWN_FAST`, and every row the plant adds is where its pattern places the bug."""
    master = hunted_records(tmp_path / "master", (175,), "ops")
    assert KNOWN_FAST and standing(understate.confirmed(*master), KNOWN_FAST) == (set(), set())
    planted = hunted_records(tmp_path / "planted", (175,), "ops", plant="copy_axis_clt")
    found = controls.detected(planted, master)
    control = next(c for c in controls.CONTROLS if c.name == "copy_axis_clt")
    where = control.pattern(build(random_ops_recipe(random.Random(175))))
    assert found and all(name in where for _, _, name, *_ in found), found


@pytest.mark.slow
def test_a_longer_hunt_confirms_exactly_the_known_under_statements(tmp_path):
    """Ops seeds 0:60 and six small `arch` seeds, adam, width, no shrinking: the confirmed set equals the recorded
    one, so a new under-statement fails and a fix must shrink `KNOWN_OPS`."""
    ops = hunted_records(tmp_path / "ops", range(60), "ops", workers=2)
    assert standing(understate.confirmed(*ops), KNOWN_OPS) == (set(), set())
    arch = hunted_records(tmp_path / "arch", (11, 13, 29, 30, 31, 37), "arch", workers=2)
    assert all(r["status"] == "measured" and r["runs"] and all("counts" in x for x in r["runs"]) for r in arch[0])
    assert standing(understate.confirmed(*arch), KNOWN_ARCH) == (set(), set())


# One ops seed per planted control whose derivation its plant changes and where a hunt detects it: from
# `python -m experiments.fuzz.controls --plant NAME --seeds lo:hi --out DIR`, which reproduces the detection rates.
PLANT_SEEDS = {"copy_axis_clt": 64, "broadcast_bias": 234, "fixed_norm_of_copies": 2186, "data_mean_clt": 386}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(PLANT_SEEDS))
def test_a_planted_control_is_detected_where_it_changes_the_derivation(name, tmp_path):
    seed, control = PLANT_SEEDS[name], next(c for c in controls.CONTROLS if c.name == name)
    recipe = random_ops_recipe(random.Random(seed))
    assert controls.changed(name, recipe, OPTIMIZERS["adam"])
    master = hunted_records(tmp_path / "master", (seed,), "ops")
    found = controls.detected(hunted_records(tmp_path / "planted", (seed,), "ops", plant=name), master)
    assert found and all(n in control.pattern(build(recipe)) for _, _, n, *_ in found), found
