"""The architecture fuzzer's driver (experiments/fuzz/run.py): a seeded sweep end to end, its judging path on a
planted mutant, and the summary's consistency with the records."""
import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from experiments.fuzz import gate, mutants, run
from experiments.fuzz.graphs import Recipe, RecipeError, build, check, random_recipe, refusal_family
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.tp.compare import OPEN_KINDS

pytestmark = pytest.mark.usefixtures("one_thread")

# the planted-mutant recipe (seed 30 at the registry it was written for), frozen: a registry change reshuffles seeds
MUTANT_RECIPE = Recipe.from_json((Path(__file__).parent / "fuzz_recipe_tanh_block.json").read_text())

# seed 125 is refused (an imposed stream scale no parameterization honours); 30 derives and exposes only width
SEEDS = (125, 30)
FULL_SEEDS = (125, 5, 30)     # seed 5 (width only too) adds the mismatch groups a zero band shows; its TP run is slow
STATUSES = {"derived", "rejected", "crashed"}


def sweep(out, seeds, optimizers, only_axes):
    run.sweep(seeds, optimizers, out, only_axes=only_axes, budget=3, refusal_budget=20)
    return run.read_lines(out / run.SEEDS_FILE), run.read_lines(out / run.SHRINKS_FILE)


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    out = tmp_path_factory.mktemp("arch")
    return out, *sweep(out, SEEDS, (ADAM,), ("width",))


@pytest.fixture(scope="module")
def swept_full(tmp_path_factory, swept):
    out = tmp_path_factory.mktemp("arch_full")
    _, records, _ = swept
    run.append_lines(out / run.SEEDS_FILE, records)
    return out, *sweep(out, FULL_SEEDS, (ADAM,), ("width",))


def fire_key(recipe, optimizer, axis, kind):
    """The group key of the first fired `kind` verdict of the recipe's measurement (the planted mutant's)."""
    kinds = run.op_kinds(build(recipe))
    return next(run.mismatch_key(v, kinds, optimizer.name, axis)
                for v in gate.CALIBRATED.judge(run.stats(recipe, optimizer, axis))
                if v.verdict in gate.FIRES and kinds.get(v.name) == kind)


def check_records(records, seeds, optimizers, only_axes=None):
    """Every seed has one record and every optimizer an outcome; each derived one a run per axis (raw slopes at the
    calibrated operating point, or a recorded failure) and, along width, a TP entry."""
    assert sorted(r["seed"] for r in records) == sorted(seeds)
    for r in records:
        assert r["config"] == run.run_config(optimizers, None if only_axes is None else only_axes)
        assert r["status"] == "measured"
        assert [o["optimizer"] for o in r["outcomes"]] == [o.name for o in optimizers]
        for o in r["outcomes"]:
            assert o["status"] in STATUSES
            if o["status"] != "derived":
                assert o["message"] and o["family"] and {"builder", "op_kind"} <= set(o)
        derived = [o["optimizer"] for o in r["outcomes"] if o["status"] == "derived"]
        assert sorted((x["optimizer"], x["axis"]) for x in r["runs"]) == sorted(
            (o, a) for o in derived for a in r["axes"])
        for x in r["runs"]:
            if "stats" not in x:
                assert x["status"] in STATUSES - {"derived"} and x["family"]
                continue
            assert x["stats"]
            for raw in x["stats"]:
                s = run.decode_stat(raw)
                assert s.axis == x["axis"] and s.ratios == run.RATIOS and s.step in gate.STEPS
                assert (s.reason is None) == (s.seeds in gate.LOOKS)
                assert s.reason is not None or s.name in r["op_kinds"]
        if "width" in r["axes"]:
            assert sorted(t["optimizer"] for t in r["tp"]) == sorted(derived)
            assert all(t["status"] in {"ran", "timed_out", "worker_lost", "not_applicable", "rejected", "crashed"}
                       for t in r["tp"])


def test_sweep_accounts_for_every_recipe(swept):
    out, records, shrinks = swept
    check_records(records, SEEDS, (ADAM,), ("width",))
    statuses = {r["seed"]: r["outcomes"][0]["status"] for r in records}
    assert statuses[125] == "rejected" and statuses[30] == "derived"
    assert any("stats" in x for r in records for x in r["runs"])
    assert run.pending_shrinks(records, {s["key"] for s in shrinks}) == []
    refusal = next(s for s in shrinks if json.loads(s["key"])[0] == "refusal")
    assert refusal["status"] in {"minimal", "exhausted"} and refusal["steps_after"] <= refusal["steps_before"]
    assert refusal["confirmed"] and refusal["predicate_errors"] == 0


def test_sweep_resumes_without_repeating_seeds(swept):
    out, records, shrinks = swept
    again, again_shrinks = sweep(out, SEEDS, (ADAM,), ("width",))
    assert again == records and again_shrinks == shrinks


@pytest.mark.parametrize("optimizers, only_axes", [((ADAM, SGD), ("width",)), ((ADAM,), None), ((ADAM,), ("seq",))])
def test_sweep_refuses_to_resume_into_another_config(swept, optimizers, only_axes):
    out, records, _ = swept
    with pytest.raises(ValueError, match="another config"):
        run.sweep(SEEDS, optimizers, out, only_axes=only_axes)
    assert run.read_lines(out / run.SEEDS_FILE) == records


def test_ratios_are_the_gates_default_operating_point():
    default = {r.kwargs["ratios"] for r in gate.case_runs() if r.kwargs["ratios"][:3] == (1, 2, 4)}
    assert default == {run.RATIOS}


def test_summary_is_consistent_with_the_records(swept):
    """At the calibrated band and at a zero band (which leaves no quantity agreeing)."""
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
        for optimizer, by_axis in s["measured_kinds"].items():
            for axis, kinds in by_axis.items():
                assert set(kinds) == {op.kind for r in records for x in r["runs"] if "stats" in x
                                      and x["optimizer"] == optimizer and axis in ("any", x["axis"])
                                      for op in build(Recipe.from_json(r["recipe"])).ops}
        assert set(s["measured_kinds"]) == {x["optimizer"] for r in records for x in r["runs"] if "stats" in x}
        mismatched = Counter(run.mismatch_key(v, r["op_kinds"], x["optimizer"], x["axis"])
                             for r, x, v in verdicts if v.verdict in gate.FIRES)
        assert {k: len(g["occurrences"]) for k, g in s["mismatches"].items()} == mismatched
        coarse = run.findings(s["mismatches"])
        assert s["findings"] == coarse
        by_coarse = Counter()
        for k, n in mismatched.items():
            by_coarse[run.coarse_key(k)] += n
        assert {k: f["count"] for k, f in coarse.items()} == by_coarse
        fine = [k for f in coarse.values() for k in f["fine"]]
        assert sorted(fine) == sorted(map(str, mismatched)) and len(fine) == len(set(fine))
        assert {seed for f in coarse.values() for seed in f["seeds"]} == set(s["clusters"])
        families = Counter((o["status"], o["family"]) for r in records for o in r["outcomes"]
                           if o["status"] != "derived")
        assert {k: f["count"] for k, f in s["families"].items()} == families
        assert all(f["shrunk"] is not None for f in s["families"].values())
        text = run.format_summary(s)
        assert f"seeds {len(records)}; gate band {judge.tolerance}" in text and f"config {s['config']}" in text
        assert all(f"measured kinds {o}: {len(b['any'])}/{len(run.KINDS)}, missing" in text
                   for o, b in s["measured_kinds"].items())
        assert "verdicts: " + ", ".join(f"{k} {n}" for k, n in s["verdicts"].items()) in text
        assert all(f"{status}] x{f['count']} seeds" in text for (status, _), f in s["families"].items())
        assert all(f"  {c}: x{f['count']} in {len(f['fine'])} fine groups" in text for c, f in coarse.items())
        assert all(f"  seed {seed}: " in text for seed in s["clusters"])
        assert all(f"  {key}: x{len(g['occurrences'])} in seeds" in text for key, g in s["mismatches"].items())
        assert "TP rows: " + ", ".join(f"{o}/{k} {n}" for (o, k), n in sorted(s["tp_rows"].items())) in text
        assert s["tp_rows"] == Counter((t["optimizer"], row["kind"]) for r in records for t in r["tp"]
                                       for row in t.get("rows", []))
        assert s["tp_status"] == Counter((t["optimizer"], t["status"]) for r in records for t in r["tp"])
        assert len(s["tp_open"]) == sum(n for (_, kind), n in s["tp_rows"].items() if kind in OPEN_KINDS)
        assert all(f"TP {r['tp']}: {r['note']}" in text for r in s["tp_open"])
        assert s["tp_no_width"] == {}


@pytest.mark.slow
def test_a_zero_band_shows_mismatch_groups_in_the_summary(swept_full):
    _, records, shrinks = swept_full
    assert run.summary(records, shrinks, gate.Gate(0.0))["mismatches"]


def test_rejudging_at_a_zero_band_changes_verdicts(swept):
    _, records, shrinks = swept
    calibrated, zero = (run.summary(records, shrinks, j)["verdicts"] for j in (gate.CALIBRATED, gate.Gate(0.0)))
    assert calibrated != zero and sum(calibrated.values()) == sum(zero.values())
    assert zero["agree"] < calibrated["agree"] and zero["unresolved"] > calibrated["unresolved"]


def test_summary_counts_tp_not_run_without_a_width_axis(swept):
    _, records, shrinks = swept
    derived = Counter(o["optimizer"] for r in records for o in r["outcomes"] if o["status"] == "derived")
    no_width = [{**r, "axes": ["seq"], "tp": [], "runs": []} for r in records]
    s = run.summary(no_width, shrinks)
    assert s["tp_no_width"] == derived and s["tp_status"] == {} and s["tp_rows"] == {}
    assert "TP not run (no width axis): adam " + str(derived["adam"]) in run.format_summary(s)


@pytest.mark.slow
def test_pending_shrinks_lists_each_mismatch_group_once_from_its_smallest_recipe(swept_full, monkeypatch):
    _, records, _ = swept_full
    monkeypatch.setattr(gate, "CALIBRATED", gate.Gate(0.0))
    tasks = run.pending_shrinks(records, set())
    groups = {}
    for r in records:
        for x in r["runs"]:
            for v in run.verdicts(x, gate.CALIBRATED) if "stats" in x else ():
                if v.verdict in gate.FIRES:
                    key = run.mismatch_key(v, r["op_kinds"], x["optimizer"], x["axis"])
                    size = len(Recipe.from_json(r["recipe"]).steps), r["seed"]
                    groups[key] = min(groups.get(key, size), size)
    mismatches = {tuple(t["mismatch"]): t for t in tasks if "mismatch" in t}
    assert mismatches and mismatches.keys() == groups.keys()
    assert all(t["seed"] == groups[k][1] for k, t in mismatches.items())
    assert all(json.loads(t["key"]) == ["mismatch", *t["mismatch"]] for t in mismatches.values())
    done = {t["key"] for t in tasks if "mismatch" in t}
    assert not [t for t in run.pending_shrinks(records, done) if "mismatch" in t]


def test_blamed_kind_reads_only_what_the_message_names():
    kinds = {"act5": "act", "W3": "linear", "x": "input"}
    assert run.blamed_kind("build: step 4 attention: shapes differ", kinds) == ("attention", None)
    assert run.blamed_kind("build: step 4: unknown builder 'zzz'", kinds) == (None, None)
    assert run.blamed_kind("build: TypeError: act5 is not callable", kinds) == (None, None)     # a builder crash
    assert run.blamed_kind("DerivationError: no class for 'act5' and 'W3'", kinds) == (None, "act")
    assert run.blamed_kind("KeyError: 'W3'", kinds) == (None, "linear")
    assert run.blamed_kind("DerivationError: act5 has no class", kinds) == (None, None)          # unquoted: not read
    assert run.blamed_kind("DerivationError: 'unknown' only", kinds) == (None, None)


def test_a_planted_mutant_is_flagged_at_the_mutated_op_and_the_unmutated_run_is_clean():
    """A fuzz-generated recipe (seed 30) under Adam along width: the driver's judging path finds no mismatch; with
    act's forward rule shifted by width^1/2 it finds one at the act op."""
    recipe = MUTANT_RECIPE
    mutant = mutants.Mutant("act", "forward", Fraction(1, 2))
    clean = [str(v) for v in gate.CALIBRATED.judge(run.stats(recipe, ADAM, "width")) if v.verdict in gate.FIRES]
    assert clean == []
    with mutants.planted(mutant):
        flagged = {v.name for v in gate.CALIBRATED.judge(run.stats(recipe, ADAM, "width")) if v.verdict == "mismatch"}
    assert flagged & mutants.at_op(build(recipe), mutant), flagged


# seed 30 drawn at cb2016b5b's registry (sin and gelu blocks, a probe on the detached trunk), frozen as the mutant's
PROBE_MISS_RECIPE = Recipe.from_json((Path(__file__).parent / "fuzz_recipe_probe_miss.json").read_text())


class ProbeMiss(Exception):
    pass


@pytest.mark.xfail(strict=True, raises=ProbeMiss, reason="fuzz seed 30 after task 80's registry change: W_probe_out's "
                   "delta -0.33 vs 0 under Adam / width (findings 2026-11-07, todo; open)")
def test_the_probe_recipe_is_clean():
    """Every check of the recipe but the known `W_probe_out` delta miss passes; that one stays visible as this strict
    xfail."""
    fired = {(v.quantity, v.name) for v in gate.CALIBRATED.judge(run.stats(PROBE_MISS_RECIPE, ADAM, "width"))
             if v.verdict in gate.FIRES}
    known = ("delta", "W_probe_out17")
    assert fired <= {known}, fired
    if known in fired:
        raise ProbeMiss(fired)


@pytest.mark.slow
def test_a_mismatch_shrink_keeps_its_group():
    """The mutant's mismatch shrunk with the driver's predicate: the minimal recipe still mismatches in the same
    group (`run.mismatch_key`), is smaller, and the final confirmation outside the budget agrees."""
    recipe = MUTANT_RECIPE
    with mutants.planted(mutants.Mutant("act", "forward", Fraction(1, 2))):
        key = fire_key(recipe, ADAM, "width", "act")
        fails = run.still_mismatches(key)
        shrunk = run.budgeted_shrink(recipe, fails, 4)
        assert shrunk["status"] in {"minimal", "exhausted"} and shrunk["steps_after"] < shrunk["steps_before"]
        assert shrunk["confirmed"] and (shrunk["first_error"] is None) == (shrunk["predicate_errors"] == 0)
        assert fails(Recipe.from_json(shrunk["recipe"]))


def test_still_mismatches_rejects_a_fire_of_another_group(monkeypatch):
    """With the mutant's slopes fixed, the predicate holds for its own key and for none that differs in one field."""
    recipe = MUTANT_RECIPE
    with mutants.planted(mutants.Mutant("act", "forward", Fraction(1, 2))):
        measured = run.stats(recipe, ADAM, "width")
    monkeypatch.setattr(run, "stats", lambda *_: measured)
    key = fire_key(recipe, ADAM, "width", "act")
    quantity, kind, step, verdict, sign, optimizer, axis = key
    assert run.still_mismatches(key)(recipe)
    other = {"quantity": "grad" if quantity == "forward" else "forward", "kind": "no_such_kind", "step": step + 1,
             "verdict": "diverged" if verdict == "mismatch" else "mismatch", "sign": -sign}
    for field, value in other.items():
        changed = tuple(value if name == field else v for name, v in zip(
            ("quantity", "kind", "step", "verdict", "sign", "optimizer", "axis"), key))
        assert not run.still_mismatches(changed)(recipe), field


def test_still_refused_rejects_another_family_or_kind():
    recipe = random_recipe(random.Random(125))
    outcome, = check(recipe, (ADAM,))
    assert outcome.status == "rejected"
    builder, kind = run.blamed_kind(outcome.message, run.graph_kinds(recipe))
    family = refusal_family(outcome.message)
    assert run.still_refused(outcome.status, family, builder, kind, "adam")(recipe)
    assert not run.still_refused(outcome.status, family + " other", builder, kind, "adam")(recipe)
    other_kind = "linear" if kind != "linear" else "act"
    assert not run.still_refused(outcome.status, family, builder, other_kind, "adam")(recipe)
    assert not run.still_refused("crashed", family, builder, kind, "adam")(recipe)
    assert not run.still_refused(outcome.status, family, "zzz", kind, "adam")(recipe)


class Boom(Exception):
    pass


def test_budgeted_shrink_reports_predicate_errors_and_budget_cuts():
    recipe = random_recipe(random.Random(30))
    steps = len(recipe.steps)

    def always(candidate):
        return True

    finished = run.budgeted_shrink(recipe, always, 10_000)
    assert finished["status"] == "minimal" and finished["calls"] < 10_000 and finished["confirmed"]
    assert finished["predicate_errors"] == 0 and finished["first_error"] is None
    exact = run.budgeted_shrink(recipe, always, finished["calls"])
    assert exact["status"] == "minimal" and exact["calls"] == finished["calls"]      # not cut: the budget just sufficed
    cut = run.budgeted_shrink(recipe, always, 3)
    assert cut["status"] == "exhausted" and cut["calls"] == 3 and cut["steps_before"] == steps

    def flaky(candidate):
        if candidate != recipe:
            raise Boom("candidate")
        return True

    errored = run.budgeted_shrink(recipe, flaky, 10_000)
    assert errored["status"] == "minimal" and errored["steps_after"] == steps and errored["predicate_errors"] > 0
    assert errored["first_error"] == "Boom: candidate" and errored["confirmed"]

    def broken(candidate):
        raise Boom("original")

    crashed = run.budgeted_shrink(recipe, broken, 10)
    assert crashed["status"] == "crashed" and crashed["message"] == "Boom: original"
    assert crashed["calls"] == 1 and crashed["predicate_errors"] == 1
    never = run.budgeted_shrink(recipe, lambda candidate: False, 10)
    assert never["status"] == "not_reproduced" and never["predicate_errors"] == 0


def test_run_shrink_records_a_crash_instead_of_raising():
    task = {"key": json.dumps(["mismatch", "x"]), "seed": 0, "recipe": {"not": "a recipe"}, "mismatch": ["x"]}
    shrunk = run.run_shrink(task)
    assert shrunk["status"] == "crashed" and shrunk["key"] == task["key"] and shrunk["message"]
    task = {"key": "k", "seed": 30, "recipe": random_recipe(random.Random(30)).to_json(), "refusal": ["too", "short"]}
    assert run.run_shrink(task)["status"] == "crashed"


def test_a_failure_after_the_build_is_recorded_on_the_record(monkeypatch):
    def broken(recipe):
        raise Boom("axes")

    monkeypatch.setattr(run, "axes", broken)
    record = run.run_seed(30, (ADAM,))
    assert record["status"] == "crashed" and record["message"] == "Boom: axes" and record["axes"] == []
    assert record["runs"] == [] and [o["status"] for o in record["outcomes"]] == ["derived"]


def test_an_unbuildable_recipe_is_recorded_unbuilt(monkeypatch):
    monkeypatch.setattr(run, "build", lambda recipe: (_ for _ in ()).throw(RecipeError("no loss")))
    record = run.run_seed(30, (ADAM,))
    assert record["status"] == "unbuilt" and record["axes"] == []


def test_the_tp_cost_cap_records_an_execution_timeout(monkeypatch):
    recipe = random_recipe(random.Random(30))
    graph = build(recipe)

    def timed_out(fn, args, seconds):
        assert fn is run._single_thread_call and args == (run._tp_entry, (recipe, graph, ADAM, {}))
        assert seconds == run.TP_SECONDS
        raise run.Overtime("synthetic deadline")

    monkeypatch.setattr(run, "timed_call", timed_out)
    assert run.tp_entry(recipe, graph, ADAM, {}) == {
        "optimizer": "adam", "status": "timed_out", "reason": "synthetic deadline"}


@pytest.mark.slow
def test_full_sweep_on_a_recipe_with_every_axis(tmp_path):
    """Seed 1 exposes width, seq and depth: every optimizer, every axis, records well formed."""
    from experiments.fuzz.graphs import SWEEP_OPTIMIZERS
    records, shrinks = sweep(tmp_path, (1,), SWEEP_OPTIMIZERS, None)
    check_records(records, (1,), SWEEP_OPTIMIZERS, None)
    assert set(records[0]["axes"]) == {"width", "seq", "depth"}
    assert run.pending_shrinks(records, {s["key"] for s in shrinks}) == []
