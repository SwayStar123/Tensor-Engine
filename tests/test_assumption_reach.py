"""The assumption-reach tool (`tools/assumption_reach.py`) counts what a derivation rests on, by rung and family."""
import json
from dataclasses import replace
from functools import cache

import pytest

from tensor_engine import ADAM, derive_for, parameterize, validate
from tensor_engine.assumptions import _SUPPLIED
from tensor_engine.assumptions import (DECAY_EQUILIBRIUM, NORM_EPS_DOMINANCE, DataLaw, Decided, Decision, Irreducible,
                                       NotMaximal, Rung, Stated, supplied)
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.norm import RMS_NORM_OUTPUT
from tests.derivation_grid import (ASSUMPTIONS, GRAPHS, OPTIMIZERS, RULE_SETTINGS, derivation_cases,
                                   rank_cases)
from tools import assumption_reach as reach

MODELS = [(graph, optimizer) for graph in ("mlp2_relu", "attn_plain") for optimizer in ("sgd", "adam")]
CAPTURE_MODELS = [("mlp2_relu", "muon")]
LABELS = [f"{graph} / {optimizer} / default" for graph, optimizer in MODELS]


@cache
def derived(graph, optimizer):
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer], ASSUMPTIONS["default"])
    return d, [parameterize(d, OPTIMIZERS[optimizer], gauge, ts) for gauge, ts in RULE_SETTINGS]


def by_rung(data):
    return {rung: sum(1 for a in data["stated"].values() if a["rung"] == rung) for rung in Rung}


@pytest.mark.parametrize("graph, optimizer", MODELS + CAPTURE_MODELS)
def test_tool_output_is_consistent_with_the_derivation(graph, optimizer):
    d, rules_list = derived(graph, optimizer)
    _, analysed = reach.analyse(f"grid:{graph} / {optimizer} / default")
    data = analysed["stated"]
    assert {s.name for s in d.stated} <= data.keys()
    for param, items in d.param_stated.items():
        for s in items:
            assert param in data[s.name]["params"]
    for rules in rules_list:
        for param, rule in rules.items():
            for s in rule.assumes:
                assert param in data[s.name]["params"]
    for param, capture in d.capture.items():
        for s in capture.stated:
            assert param in data[s.name]["params"]
    for name, a in data.items():
        for param in a["params"]:
            assert (name in {s.name for s in d.param_stated.get(param, ())}
                    or (param in d.capture and name in {s.name for s in d.capture[param].stated})
                    or any(name in {s.name for s in rules[param].assumes} for rules in rules_list if param in rules))
    stated = {s.name: s for s in (*d.stated, *(s for items in d.param_stated.values() for s in items),
                                  *(s for capture in d.capture.values() for s in capture.stated),
                                  *(s for rules in rules_list for rule in rules.values() for s in rule.assumes))}
    assert data.keys() == stated.keys()
    assert analysed["decided"] == [{"name": o.name, "outcome": o.outcome.value, "reason": o.reason} for o in d.decided]
    # no check runs at this head: every assumption but a declared irreducible fact is unchecked, and each failure
    # not stated besides
    assert reach.unchecked(analysed) == (sum(1 for s in stated.values() if s.rung is not Rung.IRREDUCIBLE)
                                         + sum(o.outcome is Decision.FAILED and o.name not in stated
                                               for o in d.decided))


def test_models_are_the_grid_and_rank_labels():
    labels = [f"grid:{label}" for label, *_ in derivation_cases()] + [f"rank:{label}" for label, *_ in rank_cases()]
    assert reach.models(True) == labels


def test_rests_on_raises_on_a_conflicting_duplicate_name():
    d, rules_list = derived("attn_plain", "adam")
    first = d.stated[0]
    clash = replace(d, stated=(*d.stated, replace(first, check="conformance")))
    with pytest.raises(ValueError, match="named"):
        reach.rests_on(clash, rules_list)


def test_main_writes_json_and_report_for_the_models_it_is_given(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(reach, "models", lambda golden_only: [f"grid:{label}" for label in LABELS[:2]])
    path = tmp_path / "reach.json"
    reach.main(["--golden-only", "--jobs", "1", "--json", str(path)])
    dump = json.loads(path.read_text(encoding="utf-8"))
    assert dump.keys() == {f"grid:{label}" for label in LABELS[:2]}
    for model, data in dump.items():
        assert data == reach.analyse(model)[1]
    out = capsys.readouterr().out
    assert "corpus: skipped (--golden-only)" in out
    assert all(f"| {model} |" in out for model in dump)
    reach.main(["--golden-only", "--jobs", "1", "--compare", str(path)])
    assert f"| unchecked | {reach.headline(dump)['unchecked']} | {reach.headline(dump)['unchecked']} |" in \
        capsys.readouterr().out


def test_heaviest_first_puts_the_larger_graph_first_and_keeps_every_model():
    graphs = {label: len(GRAPHS[label.split(" / ")[0]]().ops) for label in LABELS}
    ordered = reach.heaviest_first([f"grid:{label}" for label in LABELS])
    assert sorted(ordered) == sorted(f"grid:{label}" for label in LABELS)
    sizes = [graphs[model.removeprefix("grid:")] for model in ordered]
    assert sizes == sorted(sizes, reverse=True)


def test_analyse_of_an_unknown_corpus_case_raises():
    with pytest.raises(KeyError):
        reach.analyse("corpus:no such case")


def test_analyse_of_an_unknown_model_raises():
    with pytest.raises(KeyError):
        reach.analyse("grid:no such model")
    with pytest.raises(ValueError, match="unknown model kind"):
        reach.analyse("other:x")


def _move(d, rules_list, target, change):
    def move(items):
        return tuple(change(s) if s.name == target.name else s for s in items)

    moved = replace(d, stated=move(d.stated), param_stated={p: move(items) for p, items in d.param_stated.items()})
    return moved, [{p: replace(rule, assumes=move(rule.assumes)) for p, rule in rules.items()} for rules in rules_list]


def _first_stated(d):
    return next(s for s in d.stated if s.rung is Rung.STATED)


LAW = DataLaw(tokens=(0.5, 0.5), targets=(0.25, 0.75))
MODEL = "grid:attn_plain / adam / default"


@pytest.mark.parametrize("evidence", [{"references": ("does_not_exist",)}, {"check": "does_not_exist"},
                                      {"references": (next(iter(CLAIMS)),)}, {"check": "conformance"}])
def test_evidence_that_does_not_discharge_the_assumption_raises(evidence):
    d, rules_list = derived("attn_plain", "adam")
    moved, moved_rules = _move(d, rules_list, _first_stated(d), lambda s: replace(s, **evidence))
    with pytest.raises(ValueError, match="registered claim|does not declare|not a validate function"):
        reach.describe(reach.rests_on(moved, moved_rules), MODEL, {})


def test_a_claim_cannot_discharge_a_premise_of_its_own_reading():
    with pytest.raises(ValueError, match="premise"):
        replace(RMS_NORM_OUTPUT, discharges=(NORM_EPS_DOMINANCE.name,))


def test_a_declared_proof_reference_does_not_leave_unchecked(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    before = reach.assess(d, rules_list, MODEL, {})
    target = _first_stated(d)
    name = next(name for name, c in CLAIMS.items() if target.name not in c.premises)
    monkeypatch.setitem(CLAIMS, name, replace(CLAIMS[name], discharges=(target.name,)))
    moved, moved_rules = _move(d, rules_list, target, lambda s: replace(s, references=(name,)))
    after = reach.assess(moved, moved_rules, MODEL, {})
    assert {n for n in before["stated"] if before["stated"][n] != after["stated"][n]} == {target.name}
    assert after["stated"][target.name]["rung"] == after["stated"][target.name]["status"] == Rung.REFERENCED
    assert reach.unchecked(after) == reach.unchecked(before)


def _stub_check(monkeypatch, target, result):
    """A `validate` function checking ``target`` that returns ``result``."""
    def stub_check(executed):
        return result
    stub_check.checks = (target.name,)
    monkeypatch.setattr(validate, "stub_check", stub_check, raising=False)


def test_a_checkable_assumption_counts_checked_only_where_its_check_ran_and_confirmed(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    before = reach.assess(d, rules_list, MODEL, {})
    target = _first_stated(d)
    moved, moved_rules = _move(d, rules_list, target, lambda s: replace(s, check="stub_check"))
    for result, status, removed in (((3, False), "refuted", 0), ((0, True), "unmeasured", 0),
                                    ((3, True), "checked", 1)):
        _stub_check(monkeypatch, target, result)
        after = reach.assess(moved, moved_rules, MODEL, {target.name: reach.run_check("stub_check", MODEL, None)})
        assert after["stated"][target.name]["rung"] == Rung.CHECKABLE
        assert after["stated"][target.name]["status"] == status
        assert reach.unchecked(after) == reach.unchecked(before) - removed
    assert reach.assess(moved, moved_rules, MODEL, {})["stated"][target.name]["status"] == "unmeasured"
    run = reach.run_check("stub_check", MODEL, None)
    for runs in ({target.name: reach.run_check("stub_check", "grid:another model", None)},
                 {target.name: replace(run, check="conformance")}):
        with pytest.raises(ValueError, match="not a run of its check|not built by"):
            reach.assess(moved, moved_rules, MODEL, runs)
    with pytest.raises(ValueError, match="not a run of its check"):
        reach.assess(d, rules_list, MODEL, {target.name: run})       # no check declared there


@pytest.mark.parametrize("result", [(True, True), (-1, True), (3, "yes"), (3.0, True)])
def test_a_check_run_takes_a_count_and_a_bool(monkeypatch, result):
    d, _ = derived("attn_plain", "adam")
    _stub_check(monkeypatch, _first_stated(d), result)
    with pytest.raises(ValueError, match="not \\(a count, a bool\\)"):
        reach.run_check("stub_check", MODEL, None)


def test_a_check_run_is_built_only_by_running_the_check(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    target = _first_stated(d)
    _stub_check(monkeypatch, target, (3, True))
    moved, moved_rules = _move(d, rules_list, target, lambda s: replace(s, check="stub_check"))
    for forged in (reach.CheckRun("stub_check", MODEL, 3, True),
                   replace(reach.run_check("stub_check", MODEL, None), observations=5)):
        with pytest.raises(ValueError, match="not built by"):
            reach.assess(moved, moved_rules, MODEL, {target.name: forged})


def test_a_check_run_subclass_carrying_the_token_is_refused(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    target = _first_stated(d)
    _stub_check(monkeypatch, target, (3, True))
    moved, moved_rules = _move(d, rules_list, target, lambda s: replace(s, check="stub_check"))

    class Sub(reach.CheckRun):
        token = reach._RAN

    with pytest.raises(ValueError, match="not built by"):
        reach.assess(moved, moved_rules, MODEL, {target.name: Sub("stub_check", MODEL, 3, True)})


def test_one_evidence_kind_per_assumption():
    with pytest.raises(ValueError, match="one kind of evidence"):
        Stated("s", "statement", references=("a",), check="conformance")


def test_a_supplied_declared_input_moves_exactly_its_assumption():
    d, rules_list = derived("attn_plain", "adam")
    plain, decided = DataLaw().statements()[0], LAW.statements()[0]
    assert decided.name == plain.name == "data law" and decided.rung is Rung.IRREDUCIBLE
    before = reach.assess(replace(d, stated=(*d.stated, plain)), rules_list, MODEL, {})
    after = reach.assess(replace(d, stated=(*d.stated, decided)), rules_list, MODEL, {})
    assert {n for n in after["stated"] if before["stated"][n] != after["stated"][n]} == {"data law"}
    expected = by_rung(before)
    expected[Rung.STATED] -= 1
    expected[Rung.IRREDUCIBLE] += 1
    assert by_rung(after) == expected
    assert reach.unchecked(after) == reach.unchecked(before) - 1


@pytest.mark.parametrize("law", [DataLaw(), DataLaw(tokens=(0.5, 0.5)), DataLaw(targets=(0.5, 0.5))])
def test_an_input_not_wholly_supplied_does_not_decide_its_assumption(law):
    assert law.statements()[0].rung is Rung.STATED


@pytest.mark.parametrize("law", [(), (0.0,), (float("nan"), 1.0), (float("inf"),), (-0.5, 1.5), (0.5, 0.4)],
                         ids=["empty", "zero", "nan", "inf", "negative", "short of one"])
@pytest.mark.parametrize("name", ["tokens", "targets"])
def test_a_data_law_is_a_probability_vector(law, name):
    with pytest.raises(ValueError, match="probability vector"):
        DataLaw(**{name: law})


def test_a_token_law_matches_the_vocabulary():
    from tensor_engine import ADAM
    from tests.step_constants_cases import SIGNAL_CASES, _attention_graph, predict

    keywords, base, seq = SIGNAL_CASES["lookup"]
    with pytest.raises(ValueError, match="token_probs has 2 entries"):
        predict(_attention_graph(**keywords), ADAM, base, {}, 4, seq, data=DataLaw(tokens=(0.5, 0.5)))


def test_an_empty_declaration_decides_nothing(monkeypatch):
    monkeypatch.setattr(DataLaw, "declares", {"data law": ()})
    with pytest.raises(ValueError, match="declares it"):
        DataLaw(tokens=(1.0,), targets=(1.0,)).statements()


@pytest.mark.parametrize("assumption", [DECAY_EQUILIBRIUM, NORM_EPS_DOMINANCE,
                                        replace(NORM_EPS_DOMINANCE, name="activation alignment")])
def test_a_supplied_input_cannot_decide_an_assumption_it_does_not_declare(assumption):
    with pytest.raises(ValueError, match="declares it"):
        supplied(LAW, assumption)
    mark = LAW.statements()[0].irreducible
    with pytest.raises(ValueError, match="declares it"):
        replace(assumption, irreducible=mark)


def test_a_premise_of_a_claims_reading_is_not_irreducible_even_if_declared(monkeypatch):
    monkeypatch.setattr(DataLaw, "declares", {**DataLaw.declares, NORM_EPS_DOMINANCE.name: ("tokens", "targets")})
    with pytest.raises(ValueError, match="premise"):
        supplied(LAW, NORM_EPS_DOMINANCE).rung


def test_prose_does_not_make_an_assumption_irreducible():
    with pytest.raises(TypeError, match="Irreducible"):
        replace(NORM_EPS_DOMINANCE, irreducible="a fact about the data")


def test_an_irreducible_mark_is_built_only_at_a_use():
    decided = LAW.statements()[0]
    for forged in (Irreducible(DataLaw, decided.irreducible.values),
                   replace(decided.irreducible, values=(("tokens", (1.0,)), ("targets", (1.0,))))):
        with pytest.raises(ValueError, match="at the use"):
            replace(decided, irreducible=forged)


def test_an_irreducible_subclass_carrying_the_token_is_refused():
    decided = LAW.statements()[0]

    class Sub(Irreducible):
        token = _SUPPLIED

    with pytest.raises(ValueError, match="at the use"):
        replace(decided, irreducible=Sub(DataLaw, decided.irreducible.values))


@pytest.mark.parametrize("law", [[0.5, 0.5], (1,), (True,), (0.5, 0.5, 0), [1.0]], ids=["list", "int", "bool", "mixed", "list one"])
@pytest.mark.parametrize("name", ["tokens", "targets"])
def test_a_data_law_is_a_tuple_of_floats(law, name):
    with pytest.raises(ValueError, match="probability vector"):
        DataLaw(**{name: law})


def test_decided_obligations_are_counted_and_a_failed_one_is_unchecked():
    d, rules_list = derived("attn_plain", "adam")
    found = reach.rests_on(d, rules_list)
    plain = reach.assess(d, rules_list, MODEL, {})
    name = reach.inventory()[0]
    decided = (Decided(name, Decision.DERIVED, "from the graph"), Decided(name, Decision.BOUNDED, "a sound bound"),
               Decided("anything", Decision.FAILED, "the desideratum failed"))
    data = reach.assess(replace(d, decided=decided), rules_list, MODEL, {})
    assert data["stated"] == plain["stated"] == reach.describe(found, MODEL, {})
    assert data["decided"] == [{"name": o.name, "outcome": o.outcome.value, "reason": o.reason} for o in decided]
    counts = reach.counts(data)
    assert (counts["derived records"], counts["bounded records"], counts["failed records"]) == (1, 1, 1)
    assert reach.unchecked(data) == reach.unchecked(plain) + 1
    stated_failure = Decided(d.stated[0].name, Decision.FAILED, "a failure still stated")
    assert reach.unchecked(reach.assess(replace(d, decided=(stated_failure,)), rules_list, MODEL, {})) == \
        reach.unchecked(plain)      # counted once, as the statement


def test_a_derived_or_bounded_obligation_replaces_an_inventory_assumption():
    d, rules_list = derived("attn_plain", "adam")
    for outcome in (Decision.DERIVED, Decision.BOUNDED):
        with pytest.raises(ValueError, match="matches no family"):
            reach.assess(replace(d, decided=(Decided("no such assumption", outcome, "r"),)), rules_list, MODEL, {})


def test_every_family_reported_is_in_the_inventory():
    for label in LABELS:
        _, data = reach.analyse(f"grid:{label}")
        assert {a["family"] for a in data["stated"].values()} <= set(reach.inventory())


def test_an_instance_matching_no_family_raises():
    with pytest.raises(ValueError, match="matches no family"):
        reach.describe({"no such assumption anywhere": (Stated("no such assumption anywhere", "s"), [])}, MODEL, {})


def test_prefix_instances_resolve_to_their_longest_family(monkeypatch):
    short, long = f"outer {reach.PREFIX_MARK}", f"outer inner {reach.PREFIX_MARK}"
    monkeypatch.setattr(reach, "inventory", lambda: (short, long))
    assert reach.family("outer inner x") == long
    assert reach.family("outer x") == short


def test_compare_reports_the_difference_of_two_dumps():
    dumps = [reach.analyse(f"grid:{label}")[1] for label in LABELS[:2]]
    before = {"m": dumps[0], "gone": dumps[1]}
    after = {"m": {"stated": {name: dict(a, status="irreducible") for name, a in dumps[0]["stated"].items()},
                   "decided": []}, "new": dumps[1]}
    text = reach.compare(before, after)
    assert f"| m | {reach.unchecked(before['m'])} | {reach.unchecked(after['m'])} |" in text
    assert f"| gone | {reach.unchecked(before['gone'])} | - |" in text
    assert f"| new | - | {reach.unchecked(after['new'])} |" in text
    h0, h1 = reach.headline(before), reach.headline(after)
    assert f"| unchecked | {h0['unchecked']} | {h1['unchecked']} |" in text
    assert h1["unchecked"] < h0["unchecked"]
    for name, family in reach.family_reach(before).items():
        assert f"| {name} | {len(family['models'])} | " in text


def test_compare_counts_removed_instances_by_the_record_that_replaces_them():
    """A removal is an instance (model, assumption) that stops being stated, counted by the decision record of its name
    in the after dump (the worst of several) or none; a model in one dump only adds nothing; added instances apart."""
    def entry(family):
        return {"rung": "stated", "status": "stated", "family": family, "params": []}
    a, b, c = reach.inventory()[:3]
    before = {"m": {"stated": {a: entry(a), b: entry(b), c: entry(c)}, "decided": []},
              "n": {"stated": {a: entry(a)}, "decided": []}, "gone": {"stated": {a: entry(a)}, "decided": []}}
    after = {"m": {"stated": {c: entry(c)}, "decided": [{"name": a, "outcome": "derived", "reason": "r"},
                                                          {"name": a, "outcome": "bounded", "reason": "r"}]},
             "n": {"stated": {b: entry(b)}, "decided": []}}
    moved = reach.removals(before, after)
    assert {f: dict(e) for f, e in moved.items()} == {
        a: {"removed": 2, "removed, bounded record": 1, "removed, no record": 1},
        b: {"removed": 1, "removed, no record": 1, "added": 1}}
    text = reach.compare(before, after)
    assert f"| {a} | 2 | 0 | 1 | 0 | 1 | 0 |" in text and "| total | 3 | 0 | 1 | 0 | 2 | 1 |" in text


def test_capture_premises_are_attributed_to_their_parameters():
    d, _ = derived("mlp2_relu", "muon")
    assert d.capture
    _, data = reach.analyse("grid:mlp2_relu / muon / default")
    for param, capture in d.capture.items():
        assert capture.stated
        for s in capture.stated:
            assert param in data["stated"][s.name]["params"]


def dump_of(*entries):
    """{model: {assumption: described}} from (model, assumption, parameters) triples, all in one inventory family."""
    name = next(n for n in reach.inventory() if n.endswith(reach.PREFIX_MARK))
    dump = {}
    for model, instance, params in entries:
        stated = dump.setdefault(model, {"stated": {}, "decided": []})["stated"]
        stated[name.removesuffix(reach.PREFIX_MARK) + instance] = {
            "rung": Rung.STATED.value, "status": Rung.STATED.value, "family": name, "params": params}
    return name, dump


def test_family_parameters_are_distinct_per_model():
    name, dump = dump_of(("m", "first", ["shared"]), ("m", "second", ["shared", "other"]), ("n", "first", ["shared"]))
    assert reach.family_reach(dump)[name]["params"] == 2 + 1


def test_every_inventory_family_has_a_row_and_unexercised_ones_are_marked():
    name, dump = dump_of(("m", "first", ["p"]))
    rows = reach.family_reach(dump)
    assert rows.keys() == set(reach.inventory())
    assert all(not e["models"] and not e["params"] for f, e in rows.items() if f != name)
    text = reach.report(dump, True)
    unexercised = [f for f in reach.inventory() if f != name]
    assert unexercised
    for f in unexercised:
        assert f"| {f} | unexercised | 0 | 0 |" in text


def test_compare_reports_a_family_removed_from_the_inventory():
    gone = {"rung": "stated", "status": "stated", "family": "gone assumption", "params": ["w"]}
    dump = {"m": {"stated": {"gone assumption": gone}, "decided": []}}
    other = {"m": {"stated": {}, "decided": []}}
    out = reach.compare(dump, other)
    assert "| gone assumption (removed from the inventory) | 1 | - |" in out


@pytest.mark.parametrize("label,expected", [
    ("moe / sgd / default", {("route crossing", "derived"), ("expert contrast", "derived"),
                             ("crossed-fan inits held", "bounded")}),
    ("mlp2_relu / sgd / default", {("sgd sized by its largest gradient", "derived")}),
    ("mlp2_relu / sgd / init_grads", {("step sized at the init gradient", "derived")})])
def test_the_bounds_levels_decisions_are_counted(label, expected):
    """The obligations the bounds level stopped stating are recorded decided (`Derivation.decided`), each bounded one
    with its `NotMaximal` gap on the parameters it names, and counted by outcome."""
    _, data = reach.analyse(f"grid:{label}")
    assert expected <= {(o["name"], o["outcome"]) for o in data["decided"]}
    counts = reach.counts(data)
    assert all(counts[f"{d.value} records"] == sum(o["outcome"] == d.value for o in data["decided"]) for d in Decision)
    graph, optimizer, assumptions = label.split(" / ")
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer], ASSUMPTIONS[assumptions])
    gapped = {p for issue in d.issues if isinstance(issue, NotMaximal) for p in issue.params}
    for o in d.decided:
        if o.outcome is Decision.BOUNDED:
            assert {part.split(":")[0] for part in o.reason.split("; ")} <= gapped, o


def test_a_decided_concat_is_counted_derived_and_its_gap_bounded():
    """Adam heads on the diluted concat: the concat is decided (`INPUT_PROPORTIONAL_UPDATE` derived, not stated) and
    its over-read part bounded, the `NotMaximal` on W_c."""
    from tests.test_rule_findings import _two_heads
    d = derive_for(_two_heads(False), ADAM, init_independent_of=("depth",))
    data = reach.assess(d, [parameterize(d, ADAM)], "concat", {})
    assert "input-proportional consumer update" not in data["stated"]
    assert {(o["name"], o["outcome"]) for o in data["decided"]} >= {
        ("input-proportional consumer update", "derived"), ("input-proportional consumer update", "bounded")}
    assert [i.params for i in d.issues if isinstance(i, NotMaximal) and "feature concat" in i] == [("W_c",)]


def test_decided_only_families_are_not_assumptions_in_the_family_table():
    from tools.formalization_map import decided_only
    names = {"gradient-linear lr at the training gradient", "route crossing", "expert contrast",
             "crossed-fan inits held"}
    assert names <= decided_only()
    assert not names & set(reach.inventory())
    dump = {"m": {"stated": {}, "decided": [{"name": n, "outcome": "derived", "reason": "r"} for n in sorted(names)]}}
    assert not names & reach.family_reach(dump).keys()
    text = reach.report(dump, True)
    families, decided = text.split("## Decided obligations")
    for n in names:
        assert f"| {n} |" not in families
        assert f"| {n} | derived |" in decided
    assert "unexercised" not in "".join(l for l in families.splitlines() if any(n in l for n in names))

