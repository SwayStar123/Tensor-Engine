"""The assumption-reach tool (`tools/assumption_reach.py`) counts what a derivation rests on, by rung and family."""
import json
from dataclasses import replace
from functools import cache

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize, premise_checks, validate
from tensor_engine.assumptions import (_SUPPLIED, DECAY_EQUILIBRIUM, NORM_EPS_DOMINANCE, Check, DataLaw, Decided,
                                       Decision, Irreducible, NotMaximal, RANDOM_BACKWARD_INDEPENDENCE, Rung, Stated,
                                       TRAINED_RANDOM_BACKWARD_INDEPENDENCE, supplied)
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.norm import RMS_NORM_OUTPUT
from tests.derivation_grid import (ASSUMPTIONS, BASE_BUILDS, GRAPHS, OPTIMIZERS, RULE_SETTINGS, derivation_cases,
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
    # every assumption but a declared irreducible fact or one whose check ran here and confirmed is unchecked, and
    # each failure not stated besides
    run = validate.ShippedModel(d, OPTIMIZERS[optimizer], *BASE_BUILDS[graph])
    confirmed = {s.name for s in stated.values() if s.check and premise_checks.CHECKS[s.check](run).confirmed}
    assert reach.unchecked(analysed) == (sum(1 for s in stated.values()
                                             if s.rung is not Rung.IRREDUCIBLE and s.name not in confirmed)
                                         + sum(o.outcome is Decision.FAILED and o.name not in stated
                                               for o in d.decided))


def test_models_are_the_grid_and_rank_labels():
    labels = [f"grid:{label}" for label, *_ in derivation_cases()] + [f"rank:{label}" for label, *_ in rank_cases()]
    assert reach.models(True) == labels


def test_rests_on_raises_on_a_conflicting_duplicate_name():
    d, rules_list = derived("attn_plain", "adam")
    first = d.stated[0]
    clash = replace(d, stated=(*d.stated, replace(first, check=Check("conformance"), unverifiable=None)))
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
    """The first stated statement that is no other's remainder (a rule re-places a remainder beside its statement)."""
    remainders = {s.remainder for s in d.stated}
    return next(s for s in d.stated if s.rung is Rung.STATED and s not in remainders)


LAW = DataLaw(tokens=(0.5, 0.5), targets=(0.25, 0.75))
MODEL = "grid:attn_plain / adam / default"


@pytest.mark.parametrize("evidence", [{"references": ("does_not_exist",)}, {"references": (next(iter(CLAIMS)),)}])
def test_evidence_that_does_not_discharge_the_assumption_raises(evidence):
    d, rules_list = derived("attn_plain", "adam")
    moved, moved_rules = _move(d, rules_list, _first_stated(d), lambda s: replace(s, **evidence))
    with pytest.raises(ValueError, match="registered claim|does not declare"):
        reach.describe(reach.rests_on(moved, moved_rules), MODEL, {})


def test_a_check_no_premise_check_runs_raises():
    d, rules_list = derived("attn_plain", "adam")
    target = _first_stated(d)
    moved, moved_rules = _move(d, rules_list, target, lambda s: replace(s, check=STUB, unverifiable=None))
    with pytest.raises(ValueError, match=f"no premise check runs the check of {target.name}"):
        reach.runs_on(moved, moved_rules, MODEL, None)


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


STUB = Check("stub_check")


def _stubbed(target: Stated) -> Stated:
    return replace(target, check=STUB, unverifiable=None)


def _reading(target: Stated, margins=None, unmeasured=None, partial=None, failures=None, tested=False,
             sites=("op",), inconclusive=None) -> validate.CheckReading:
    """A `STUB` reading binding ``sites`` to ``target`` (as moved to `STUB`)."""
    return validate.CheckReading(STUB, dict.fromkeys(sites, (_stubbed(target),)), margins or {}, unmeasured or {},
                                 partial or {}, failures or {}, tested=tested, inconclusive=inconclusive or {},
                                 reads={site: len(found) for site, found in (margins or {}).items()})


def _stub_check(monkeypatch, result):
    """A premise check bound to `STUB` (as `premise_checks.checks` binds one) that returns ``result``."""
    def stub_check(executed):
        return result
    stub_check.check = STUB
    monkeypatch.setitem(premise_checks.CHECKS, STUB, stub_check)
    return stub_check


def _run(stub, target, model=MODEL):
    return reach.run_check(stub, model, None, [target.name])[target.name]


def test_a_checkable_assumption_counts_checked_only_where_its_check_held(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    before = reach.assess(d, rules_list, MODEL, {})
    target = _first_stated(d)
    moved, moved_rules = _move(d, rules_list, target, _stubbed)
    other = replace(_stubbed(target), name="another premise")
    for result, status, removed in (
            (_reading(target, {"op": (0.5,)}), "refuted", 0),
            (_reading(target, {"op": (0.5,)}, {"op": "unread at seed 2"}), "refuted", 0),
            (_reading(target, unmeasured={"op": "not executed"}), "unmeasured", 0),
            (_reading(target, {"op": ()}), "unmeasured", 0),
            (_reading(target, {"op": (2.0,)}, partial={"op": "1 of 2 rows zero"}), "partial", 0),
            (_reading(target, {"op": (2.0,)}, tested=True), "not rejected", 0),
            (_reading(target, {"op": (2.0,)}, tested=True, inconclusive={"op": "power 0.3"}), "inconclusive", 0),
            (_reading(target, {"op": (0.5,)}, tested=True, inconclusive={"op": "power 0.3"}), "refuted", 0),
            (_reading(target, sites=()), "unmeasured", 0),
            (validate.CheckReading(STUB, {"op": (other,)}, {"op": (2.0,)}, reads={"op": 1}), "unmeasured", 0),
            (_reading(target, {"op": (2.0, 2.0)}), "checked", 1)):
        stub = _stub_check(monkeypatch, result)
        after = reach.assess(moved, moved_rules, MODEL, {target.name: _run(stub, target)})
        assert after["stated"][target.name]["rung"] == Rung.CHECKABLE
        assert after["stated"][target.name]["status"] == status
        assert reach.unchecked(after) == reach.unchecked(before) - removed
    assert reach.assess(moved, moved_rules, MODEL, {})["stated"][target.name]["status"] == "unmeasured"
    stub = _stub_check(monkeypatch, _reading(target, {"op": (0.5,)}, failures={"op": "row 3 non-finite"}))
    failed = reach.assess(moved, moved_rules, MODEL, {target.name: _run(stub, target)})
    assert failed["stated"][target.name]["failures"] == {"op": "row 3 non-finite"}
    assert f"| {target.name} | refuted | op (row 3 non-finite) | 1 |" in reach.report({MODEL: failed}, golden_only=True)
    stub = _stub_check(monkeypatch, _reading(target, {"op": (2.0,)}, tested=True))
    tested = reach.assess(moved, moved_rules, MODEL, {target.name: _run(stub, target)})
    assert f"| {target.name} | not rejected | op | 1 |" in reach.report({MODEL: tested}, golden_only=True)
    run = _run(stub, target)
    for runs in ({target.name: _run(stub, target, "grid:another model")},
                 {target.name: replace(run, check=Check("conformance"))},
                 {target.name: replace(run, premise="another premise")}):
        with pytest.raises(ValueError, match="not a run of its check|not built by"):
            reach.assess(moved, moved_rules, MODEL, runs)
    with pytest.raises(ValueError, match="not a run of its check"):
        reach.assess(d, rules_list, MODEL, {target.name: run})       # no check declared there


def test_a_reading_binds_each_site_to_a_premise_of_its_check():
    d, _ = derived("attn_plain", "adam")
    target = _first_stated(d)
    with pytest.raises(ValueError, match="bound to no premise"):
        validate.CheckReading(STUB, {}, {"op": (2.0,)})
    with pytest.raises(ValueError, match="name no premise of this check"):
        validate.CheckReading(STUB, {"op": (target,)}, {"op": (2.0,)})       # its check is not `STUB`
    with pytest.raises(ValueError, match="which no margin refutes"):
        _reading(target, {"op": (2.0,)}, failures={"op": "says it fails"})


@pytest.mark.parametrize("result", [(3, True), True, None, {"op": (2.0,)}])
def test_a_check_run_takes_a_verdict(monkeypatch, result):
    d, _ = derived("attn_plain", "adam")
    stub = _stub_check(monkeypatch, result)
    with pytest.raises(ValueError, match="not a `validate.CheckReading`"):
        _run(stub, _first_stated(d))


def test_a_check_run_takes_its_own_checks_reading(monkeypatch):
    d, _ = derived("attn_plain", "adam")
    stub = _stub_check(monkeypatch, validate.CheckReading(Check("another_check"), {}))
    with pytest.raises(ValueError, match="returned a reading of"):
        _run(stub, _first_stated(d))


def test_a_check_run_is_built_only_by_running_the_check(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    target = _first_stated(d)
    confirmed = _reading(target, {"op": (2.0, 2.0)})
    stub = _stub_check(monkeypatch, _reading(target, {"op": (0.5,)}))
    moved, moved_rules = _move(d, rules_list, target, _stubbed)
    for forged in (reach.CheckRun(STUB, MODEL, target.name, confirmed),
                   replace(_run(stub, target), verdict=confirmed)):
        with pytest.raises(ValueError, match="not built by"):
            reach.assess(moved, moved_rules, MODEL, {target.name: forged})


def test_a_check_run_subclass_carrying_the_token_is_refused(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    target = _first_stated(d)
    confirmed = _reading(target, {"op": (2.0, 2.0)})
    _stub_check(monkeypatch, confirmed)
    moved, moved_rules = _move(d, rules_list, target, _stubbed)

    class Sub(reach.CheckRun):
        token = reach._RAN

    with pytest.raises(ValueError, match="not built by"):
        reach.assess(moved, moved_rules, MODEL, {target.name: Sub(STUB, MODEL, target.name, confirmed)})


def test_a_rule_level_decision_is_counted_once():
    """An obligation a rule decided at its use (`Rule.decided`: the decay coherence `decay_tangent_momentum` proves for
    heavy-ball SGD on a scale-invariant weight) is counted as a record, once over every rule set naming it."""
    from tests.test_weight_decay import _norm_without_eps
    from tensor_engine import SGD
    d = derive_for(_norm_without_eps(0.0), SGD)
    rules = parameterize(d, SGD)
    (record,) = rules["W_in"].decided
    data = reach.assess(d, [rules, rules], "grid:m", {})
    assert [o for o in data["decided"] if o["name"] == record.name] == [
        {"name": record.name, "outcome": Decision.DERIVED.value, "reason": record.reason}]
    assert record.name not in data["stated"]


def test_one_evidence_kind_per_assumption():
    with pytest.raises(ValueError, match="one kind of evidence"):
        Stated("s", "statement", references=("a",), check=Check("conformance"))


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
        # its check swapped for a label: one kind of evidence
        supplied(LAW, replace(NORM_EPS_DOMINANCE, check=None, unverifiable="unsampled")).rung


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


@pytest.mark.parametrize("law", [[0.5, 0.5], (1,), (True,), (0.5, 0.5, 0), [1.0]],
                         ids=["list", "int", "bool", "mixed", "list one"])
@pytest.mark.parametrize("name", ["tokens", "targets"])
def test_a_data_law_is_a_tuple_of_floats(law, name):
    with pytest.raises(ValueError, match="probability vector"):
        DataLaw(**{name: law})


def test_decided_obligations_are_counted_and_a_failed_one_is_unchecked():
    d, rules_list = derived("attn_plain", "adam")
    found = reach.rests_on(d, rules_list)
    plain = reach.assess(d, rules_list, MODEL, {})
    name = reach.inventory()[0]
    added = (Decided(name, Decision.DERIVED, "from the graph"), Decided(name, Decision.BOUNDED, "a sound bound"),
             Decided("anything", Decision.FAILED, "the desideratum failed"))
    data = reach.assess(replace(d, decided=d.decided + added), rules_list, MODEL, {})     # beside the model's own
    assert data["stated"] == plain["stated"] == reach.describe(found, MODEL, {})
    assert data["decided"] == [{"name": o.name, "outcome": o.outcome.value, "reason": o.reason}
                               for o in d.decided + added]
    counts, before = reach.counts(data), reach.counts(plain)
    assert all(counts[f"{o} records"] == before[f"{o} records"] + 1 for o in ("derived", "bounded", "failed"))
    assert reach.unchecked(data) == reach.unchecked(plain) + 1
    stated_failure = Decided(d.stated[0].name, Decision.FAILED, "a failure still stated")
    assert reach.unchecked(reach.assess(replace(d, decided=d.decided + (stated_failure,)), rules_list, MODEL, {})) == \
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
        reach.describe({"no such assumption anywhere": (Stated("no such assumption anywhere", "s",
                                                               unverifiable="idealised"), [])}, MODEL, {})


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


# ----- checks run on the model (#168): only a confirming run discharges an assumption -----

def _assess(d, rules_list, executed, model: str = MODEL) -> dict:
    """``d`` assessed with its checks run on ``executed`` (`reach.runs_on`)."""
    return reach.assess(d, rules_list, model, reach.runs_on(d, rules_list, model, executed))


def _without(data: dict, name: str) -> dict:
    return {**data, "stated": {n: a for n, a in data["stated"].items() if n != name}}


def _exp_of_data() -> Graph:
    """Dense x -> W_in -> exp -> W_out: exp's on-range premise rests on the data's bounded entries."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in", base_size=16), encoding="dense"), g.dim("hidden", width=1, base_size=32),
                 "W_in")
    g.loss(g.linear(g.act(h, "exp", "e"), g.dim("out", base_size=8), "W_out"))
    return g


def test_undeclared_data_facts_count_unchecked():
    """Uniform ids and bounded dense entries are facts of data the derivation is not given: the first's check reads
    no undeclared ids, the second is stated; both unchecked."""
    _, ids = reach.analyse(MODEL)
    d = derive_for(_exp_of_data(), ADAM)
    dense = _assess(d, [parameterize(d, ADAM)], validate.ShippedModel(d, ADAM))
    for data, name, status in ((ids, "uniform ids", "unmeasured"), (dense, "bounded data entries at x", "stated")):
        assert data["stated"][name]["status"] == status
        assert reach.unchecked(data) == reach.unchecked(_without(data, name)) + 1
    assert set(ids["stated"]["uniform ids"]["unmeasured"].values()) == {"ids are not declared data"}


def _norm_mlp(eps: float) -> Graph:
    """x -> W_in -> rms norm (``eps``) -> W_out, its base build declared."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", width=1, base_size=32), g.dim("out", base_size=8)
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in), n, "W_in"), "norm", eps=eps), d_out, "W_out"))
    return g


def _norm_mlp_unbuilt() -> Graph:
    """`_norm_mlp` with no base build declared: the check cannot run."""
    g = Graph()
    g.loss(g.linear(g.norm(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "norm", eps=1e-5),
                    g.dim("out"), "W_out"))
    return g


def _shipped(graph) -> dict:
    d = derive_for(graph, ADAM)
    return _assess(d, [parameterize(d, ADAM)], validate.ShippedModel(d, ADAM))


def _assessed(eps: float) -> dict:
    return _shipped(_norm_mlp(eps))


def test_a_check_counts_as_checked_only_where_it_confirms():
    """The check runs on the model: confirmed at a tiny epsilon; refuted (not checked) at one above every row's moment
    at init, which the confirmed run measured; unmeasured without a base build. Only the first is off the unchecked
    count."""
    confirmed = _assessed(1e-12)
    eps = confirmed["stated"][NORM_EPS_DOMINANCE.name]
    assert eps["rung"] == Rung.CHECKABLE.value and eps["status"] == "checked"
    moment = max(premise_checks.norm_eps_dominance(validate.ShippedModel(derive_for(_norm_mlp(1e-12), ADAM), ADAM)
                                                   ).margins["norm"]) * 1e-12
    refuted = _assessed(2 * moment)
    assert refuted["stated"][NORM_EPS_DOMINANCE.name]["status"] == "refuted"
    assert refuted["stated"][NORM_EPS_DOMINANCE.name]["refuted"] == ["norm"]
    assert reach.unchecked(refuted) == reach.unchecked(confirmed) + 1
    d = derive_for(GRAPHS["deep"](), ADAM)
    rules_list = [parameterize(d, ADAM)]
    unbuilt = _assess(d, rules_list, validate.ShippedModel(d, ADAM, inputs_are_data=True))["stated"]
    assert unbuilt[NORM_EPS_DOMINANCE.name]["status"] == "unmeasured"
    reasons = unbuilt[NORM_EPS_DOMINANCE.name]["unmeasured"]
    assert reasons and all("no base build" in reason for reason in reasons.values())
    report = reach.report({"confirmed": confirmed, "refuted": refuted}, golden_only=True)
    assert f"| {NORM_EPS_DOMINANCE.name} | refuted | norm | 1 |" in report


def test_a_grid_model_is_checked_at_its_declared_base_build():
    """The grid declares each graph's base build (`derivation_grid.BASE_BUILDS`): the tool runs the check there, and
    the norms after attention, which its drawn ids' joint law decides, stay unmeasured, so the assumption unchecked."""
    _, data = reach.analyse(MODEL)
    found = data["stated"][NORM_EPS_DOMINANCE.name]
    assert found["status"] == "unmeasured" and found["unmeasured"] and not found["partial"]
    assert all("joint law is not declared" in why for why in found["unmeasured"].values())


def _module(scale: float, inputs_are_data: bool = True) -> dict:
    """A user's x -> Linear -> RMSNorm(eps 1e-5) -> Linear on its example of RMS ``scale``, assessed by the tool."""
    from torch import nn

    from tensor_engine import derive
    from tensor_engine.frontend import trace
    from tests.test_norm_eps_dominance import NormMLP

    def build(width):
        return NormMLP(width, lambda n: nn.RMSNorm(n, eps=1e-5))

    def example(model):
        return (torch.randn(8, 16) * scale,)
    traced = trace(build, example, (16, 32), {"x": "BF"})
    d = derive(traced.graph)
    rules = parameterize(d, ADAM)
    return _assess(d, [rules], validate.UserModule(build, example, traced, d, rules, inputs_are_data=inputs_are_data))


def _reported_unchecked(dump: dict, model: str) -> int:
    """The unchecked cell of ``model``'s row in the report's models table."""
    text = reach.report(dump, golden_only=True)
    (row,) = [line for line in text[text.index("## Models"):].splitlines() if line.startswith(f"| {model} |")]
    return int(row.split("|")[1 + 1 + reach.COLUMNS.index("unchecked")])


def _availability(data: dict) -> dict:
    """``data`` as a tool counting a check's existence (its rung) would: what the controls must tell apart."""
    return {**data, "stated": {n: dict(a, status="checked" if a["rung"] == Rung.CHECKABLE.value else a["status"])
                               for n, a in data["stated"].items()}}


def _assert_counted_unchecked(control: dict, confirmed: dict, status: str):
    """``control``'s norm eps check reads ``status``: unchecked in its report row and the totals, one more than the
    confirmed model's per checkable assumption it confirms and the control does not (the eps one among them); a tool
    counting availability would see none of the control's unconfirmed checkable ones."""
    eps = NORM_EPS_DOMINANCE.name
    assert confirmed["stated"][eps]["status"] == "checked" and control["stated"][eps]["status"] == status
    assert control["stated"][eps]["rung"] == Rung.CHECKABLE.value
    lost = sum(a["rung"] == Rung.CHECKABLE.value and a["status"] != "checked"
               and confirmed["stated"][name]["status"] == "checked" for name, a in control["stated"].items()
               if name in confirmed["stated"])
    # stated by one model alone: the control's backward readings that the confirmed model's base build certifies
    # (`backward_scale`'s tall readout) less the confirmed model's product scale coefficient the control lacks
    extra = (sum(a["status"] not in reach.DISCHARGED for name, a in control["stated"].items()
                 if name not in confirmed["stated"])
             - sum(a["status"] not in reach.DISCHARGED for name, a in confirmed["stated"].items()
                   if name not in control["stated"]))
    dump = {"control": control, "confirmed": confirmed}
    assert _reported_unchecked(dump, "control") == reach.unchecked(control) == reach.unchecked(confirmed) + lost + extra
    assert reach.headline(dump)["unchecked"] == 2 * reach.unchecked(confirmed) + lost + extra
    unseen = sum(a["rung"] == Rung.CHECKABLE.value and a["status"] != "checked" for a in control["stated"].values())
    assert reach.unchecked(_availability(control)) == reach.unchecked(control) - unseen


@pytest.mark.parametrize("path", ["shipped", "module"])
def test_a_refuted_check_stays_unchecked_in_the_report_and_the_totals(path):
    confirmed, refuted = ((_assessed(1e-12), _assessed(1e3)) if path == "shipped" else (_module(1.0), _module(1e-3)))
    _assert_counted_unchecked(refuted, confirmed, "refuted")


@pytest.mark.parametrize("path", ["shipped", "module"])
def test_a_check_never_run_stays_unchecked_in_the_report_and_the_totals(path):
    """No base build (shipped), or a synthetic example whose law decides the op (module): the check does not run."""
    confirmed, unrun = ((_assessed(1e-12), _shipped(_norm_mlp_unbuilt())) if path == "shipped"
                        else (_module(1.0), _module(1.0, inputs_are_data=False)))
    # without base sizes the fans are unknown, so the tall readout W_out's backward is not certified: both readings
    # stay stated
    assert set(unrun["stated"]) - set(confirmed["stated"]) == (
        {RANDOM_BACKWARD_INDEPENDENCE.name, TRAINED_RANDOM_BACKWARD_INDEPENDENCE.name} if path == "shipped" else set())
    _assert_counted_unchecked(unrun, confirmed, "unmeasured")


def test_a_runs_verdict_cannot_be_edited_into_a_confirmation():
    d = derive_for(_norm_mlp(1e3), ADAM)
    rules_list = [parameterize(d, ADAM)]
    run = reach.runs_on(d, rules_list, MODEL, validate.ShippedModel(d, ADAM))[NORM_EPS_DOMINANCE.name]
    assert run.status == "refuted"
    for edit in (lambda v: v.margins.__setitem__("norm", (5.0,)), lambda v: v.unmeasured.clear(),
                 lambda v: v.partial.__setitem__("norm", "r")):
        with pytest.raises((TypeError, AttributeError)):
            edit(run.verdict)
    assert reach.assess(d, rules_list, MODEL, {NORM_EPS_DOMINANCE.name: run})["stated"][
        NORM_EPS_DOMINANCE.name]["status"] == "refuted"


def test_a_check_that_raises_is_never_confirmed(monkeypatch):
    def broken(model, **_):
        raise RuntimeError("the check failed to run")
    broken.check = NORM_EPS_DOMINANCE.check
    monkeypatch.setitem(premise_checks.CHECKS, NORM_EPS_DOMINANCE.check, broken)
    with pytest.raises(RuntimeError, match="failed to run"):
        _assessed(1e-12)


def test_a_counterfactual_zero_mean_is_never_reported_declared():
    """`onset.common_parts` reads each inferred broadcast mean at zero (exponent None): its reading states nothing
    irreducible, and the derivation's report keeps the mean stated, as it does a mean the user gives (no input type
    declares one)."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import Assumptions, BroadcastMean
    from tensor_engine.model_zoo.models import deep_transformer
    from tensor_engine.onset import common_parts, orders
    from tensor_engine.solve import BROADCAST_MEAN_PREFIX
    graph = deep_transformer()
    d = derive_for(graph, SGD)
    parts = [p for p in common_parts(d) if p.stated.startswith(BROADCAST_MEAN_PREFIX)]
    assert parts
    data = _assess(d, [parameterize(d, SGD)], validate.ShippedModel(d, SGD))["stated"]
    for part in parts:
        assert dict(part.without.broadcast_means)[part.stated.removeprefix(BROADCAST_MEAN_PREFIX)].exponent is None
        assert all(s.rung is not Rung.IRREDUCIBLE for s in orders(d, SGD, True, reading=part.without).stated)
        assert data[part.stated]["rung"] == data[part.stated]["status"] == Rung.STATED.value
    site = parts[0].stated.removeprefix(BROADCAST_MEAN_PREFIX)
    given = derive_for(graph, SGD, Assumptions(broadcast_means=((site, BroadcastMean(None, "a declared zero")),)))
    (declared,) = {s for items in given.param_stated.values() for s in items if s.name == parts[0].stated}
    assert declared.rung is Rung.STATED


def test_compare_reads_a_current_dump_back_from_its_json():
    dump = {label: reach.analyse(f"grid:{label}")[1] for label in LABELS[:2]}
    back = json.loads(json.dumps(dump, sort_keys=True))
    assert reach.headline(back) == reach.headline(dump)
    assert reach.compare(back, dump) == reach.compare(dump, dump)

def test_decided_only_families_are_not_assumptions_in_the_family_table():
    from tools.formalization_map import decided_only
    names = {"gradient-linear step onset", "route crossing", "expert contrast",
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

