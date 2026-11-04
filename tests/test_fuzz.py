"""The architecture fuzzer's driver (experiments/fuzz/run.py): a seeded sweep end to end, its judging path on a
planted mutant, and the summary's consistency with the records."""
import json
import random
from collections import Counter
from fractions import Fraction

import pytest

from experiments.fuzz import gate, mutants, run
from experiments.fuzz.graphs import Recipe, build, random_recipe
from tensor_engine.calculus import ADAM

pytestmark = pytest.mark.usefixtures("one_thread")

# seed 2 is refused (a positivity-classification family); 5 and 30 derive and expose only width
SEEDS = (2, 5, 30)
STATUSES = {"derived", "rejected", "crashed"}


def sweep(out, seeds, optimizers, only_axes):
    run.sweep(seeds, optimizers, out, only_axes=only_axes, budget=3, refusal_budget=20)
    return run.read_lines(out / run.SEEDS_FILE), run.read_lines(out / run.SHRINKS_FILE)


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    out = tmp_path_factory.mktemp("arch")
    return out, *sweep(out, SEEDS, (ADAM,), ("width",))


def check_records(records, seeds, optimizers):
    """Every seed has one record and every optimizer an outcome; each derived one a run per axis (raw slopes at the
    calibrated operating point, or a recorded failure) and, along width, a TP entry."""
    assert sorted(r["seed"] for r in records) == sorted(seeds)
    for r in records:
        assert [o["optimizer"] for o in r["outcomes"]] == [o.name for o in optimizers]
        for o in r["outcomes"]:
            assert o["status"] in STATUSES
            if o["status"] != "derived":
                assert o["message"] and o["family"]
        derived = [o["optimizer"] for o in r["outcomes"] if o["status"] == "derived"]
        assert sorted((x["optimizer"], x["axis"]) for x in r["runs"]) == sorted(
            (o, a) for o in derived for a in r["axes"])
        for x in r["runs"]:
            if "stats" not in x:
                assert x["status"] in STATUSES - {"derived"} and x["family"]
                continue
            assert x["stats"]
            for raw in x["stats"]:
                s = run.decode_stat(raw, x["axis"])
                assert s.ratios == run.RATIOS and s.step in gate.STEPS
                assert (s.reason is None) == (len(s.full) == gate.CASE_SEEDS)
                assert s.reason is not None or s.name in r["op_kinds"]
        if "width" in r["axes"]:
            assert sorted(t["optimizer"] for t in r["tp"]) == sorted(derived)
            assert all(t["status"] in {"ran", "skipped", "not_applicable", "rejected", "crashed"} for t in r["tp"])


def test_sweep_accounts_for_every_recipe(swept):
    out, records, shrinks = swept
    check_records(records, SEEDS, (ADAM,))
    statuses = {r["seed"]: r["outcomes"][0]["status"] for r in records}
    assert statuses[2] == "rejected" and statuses[5] == statuses[30] == "derived"
    assert any("stats" in x for r in records for x in r["runs"])
    assert run.pending_shrinks(records, {s["key"] for s in shrinks}) == []
    refusal = next(s for s in shrinks if json.loads(s["key"])[0] == "refusal")
    assert refusal["status"] in {"minimal", "exhausted"} and refusal["steps_after"] <= refusal["steps_before"]


def test_sweep_resumes_without_repeating_seeds(swept):
    out, records, shrinks = swept
    again, again_shrinks = sweep(out, SEEDS, (ADAM,), ("width",))
    assert again == records and again_shrinks == shrinks


def test_summary_is_consistent_with_the_records(swept):
    """At the calibrated band and at a zero band (which turns most quantities into mismatches)."""
    _, records, shrinks = swept
    runs = [(r, x) for r in records for x in r["runs"] if "stats" in x]
    for judge in (gate.CALIBRATED, gate.Gate(0.0)):
        s = run.summary(records, shrinks, judge)
        verdicts = [(r, x, v) for r, x in runs for v in run.verdicts(x, judge)]
        assert s["seeds"] == len(records) and s["band"] == judge.tolerance
        assert s["verdicts"] == {k: sum(v.verdict == k for *_, v in verdicts) for k in run.VERDICTS}
        assert sum(s["verdicts"].values()) == sum(len(x["stats"]) for _, x in runs)
        assert s["uncalibrated"] == {k: sum(v.verdict == k and not v.calibrated for *_, v in verdicts)
                                     for k in run.VERDICTS}
        assert s["outcomes"] == Counter((o["optimizer"], o["status"]) for r in records for o in r["outcomes"])
        assert set(s["kinds_covered"]) == {op.kind for r in records for op in build(Recipe.from_json(
            r["recipe"])).ops}
        mismatched = Counter(run.mismatch_key(v, r["op_kinds"], x["optimizer"], x["axis"])
                             for r, x, v in verdicts if v.verdict in gate.FIRES)
        assert {k: len(g["occurrences"]) for k, g in s["mismatches"].items()} == mismatched
        families = Counter((o["status"], o["family"]) for r in records for o in r["outcomes"]
                           if o["status"] != "derived")
        assert {k: f["count"] for k, f in s["families"].items()} == families
        assert all(f["shrunk"] is not None for f in s["families"].values())
        assert run.format_summary(s).count("\n") >= len(s["mismatches"]) + len(families)
    assert run.summary(records, shrinks, gate.Gate(0.0))["mismatches"], "a zero band exercises the mismatch groups"


def test_a_planted_mutant_is_flagged_at_the_mutated_op_and_the_unmutated_run_is_clean():
    """A fuzz-generated recipe (seed 30) under Adam along width: the driver's judging path finds no mismatch; with
    act's forward rule shifted by width^1/2 it finds one at the act op."""
    recipe = random_recipe(random.Random(30))
    mutant = mutants.Mutant("act", "forward", Fraction(1, 2))
    clean = [str(v) for v in gate.CALIBRATED.judge(run.stats(recipe, ADAM, "width")) if v.verdict in gate.FIRES]
    assert clean == []
    with mutants.planted(mutant):
        flagged = {v.name for v in gate.CALIBRATED.judge(run.stats(recipe, ADAM, "width")) if v.verdict == "mismatch"}
    assert flagged & mutants.at_op(build(recipe), mutant), flagged


def test_a_mismatch_shrink_keeps_its_group():
    """The mutant's mismatch shrunk with the driver's predicate: the minimal recipe still mismatches in the same
    (quantity, op kind, optimizer, axis) group, and is smaller."""
    recipe = random_recipe(random.Random(30))
    key = ("forward", "act", "adam", "width")
    with mutants.planted(mutants.Mutant("act", "forward", Fraction(1, 2))):
        fails = run.still_mismatches(key)
        shrunk = run.budgeted_shrink(recipe, fails, 12)
        assert shrunk["status"] in {"minimal", "exhausted"} and shrunk["steps_after"] < shrunk["steps_before"]
        assert fails(Recipe.from_json(shrunk["recipe"]))


@pytest.mark.slow
def test_full_sweep_on_a_recipe_with_every_axis(tmp_path):
    """Seed 1 exposes width, seq and depth: every optimizer, every axis, records well formed."""
    from experiments.fuzz.graphs import OPTIMIZERS
    records, shrinks = sweep(tmp_path, (1,), OPTIMIZERS, None)
    check_records(records, (1,), OPTIMIZERS)
    assert set(records[0]["axes"]) == {"width", "seq", "depth"}
    assert run.pending_shrinks(records, {s["key"] for s in shrinks}) == []
