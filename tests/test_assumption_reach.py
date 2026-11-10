"""The assumption-reach tool (`tools/assumption_reach.py`) counts what a derivation rests on, by rung and family."""
import json
from dataclasses import replace
from functools import cache

import pytest

from tensor_engine import derive_for, parameterize, validate
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE, Rung, Stated
from tensor_engine.calculus import ORTHOGONAL_INPUT_CAPTURE
from tensor_engine.claims import CLAIMS, SDE_FROZEN_FILTER_RMS
from tests.derivation_grid import (ASSUMPTIONS, GRAPHS, OPTIMIZERS, RULE_SETTINGS, derivation_cases,
                                   rank_cases)
from tensor_engine.sde import FILTERED_RMS, _proved
from tools import assumption_reach as reach

MODELS = [(graph, optimizer) for graph in ("mlp2_relu", "attn_plain") for optimizer in ("sgd", "adam")]
CAPTURE_MODELS = [("mlp2_relu", "muon")]
LABELS = [f"{graph} / {optimizer} / default" for graph, optimizer in MODELS]


@cache
def derived(graph, optimizer):
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer], ASSUMPTIONS["default"])
    return d, [parameterize(d, OPTIMIZERS[optimizer], gauge, ts) for gauge, ts in RULE_SETTINGS]


def by_rung(data):
    return {rung: sum(1 for a in data.values() if a["rung"] == rung) for rung in Rung}


@pytest.mark.parametrize("graph, optimizer", MODELS + CAPTURE_MODELS)
def test_tool_output_is_consistent_with_the_derivation(graph, optimizer):
    d, rules_list = derived(graph, optimizer)
    _, rests, deduplicated = reach.analyse(f"grid:{graph} / {optimizer} / default")
    data = {name: {"params": sorted(set(rests.get(name, {"params": ()})["params"])
                                    | set(deduplicated.get(name, {"params": ()})["params"]))}
            for name in rests.keys() | deduplicated.keys()}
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
    assert reach.unchecked(rests) == sum(1 for name, s in stated.items() if s.rung is Rung.STATED and name in rests)


def test_models_are_the_grid_and_rank_labels():
    labels = [f"grid:{label}" for label, *_ in derivation_cases()] + [f"rank:{label}" for label, *_ in rank_cases()]
    assert reach.models(True) == labels


def test_rests_on_raises_on_a_conflicting_duplicate_name():
    d, rules_list = derived("attn_plain", "adam")
    first = d.stated[0]
    clash = replace(d, stated=(*d.stated, replace(first, irreducible="a fact about the data", proved=(), check="")))
    with pytest.raises(ValueError, match="named"):
        reach.rests_on(clash, rules_list)


def test_an_assumption_proved_at_some_uses_and_stated_at_others_rests_on_the_model():
    """The same assumption discharged at one parameter keeps its weakest rung over the model: still unchecked."""
    d, rules_list = derived("attn_plain", "adam")
    rules = rules_list[0]
    proved_param, stated_param = list(rules)[:2]
    mixed = {**rules,
             proved_param: replace(rules[proved_param], assumes=(_proved(FILTERED_RMS, SDE_FROZEN_FILTER_RMS, []),)),
             stated_param: replace(rules[stated_param], assumes=(FILTERED_RMS,))}
    found = reach.describe(reach.rests_on(d, [mixed])[0])
    assert found[FILTERED_RMS.name]["rung"] == Rung.STATED
    assert {proved_param, stated_param} <= set(found[FILTERED_RMS.name]["params"])


def test_main_writes_json_and_report_for_the_models_it_is_given(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(reach, "models", lambda golden_only: [f"grid:{label}" for label in LABELS[:2]])
    path = tmp_path / "reach.json"
    reach.main(["--golden-only", "--jobs", "1", "--json", str(path)])
    saved = json.loads(path.read_text(encoding="utf-8"))
    dump = saved["rests"]
    assert dump.keys() == saved["deduplicated"].keys() == {f"grid:{label}" for label in LABELS[:2]}
    for model, data in dump.items():
        _, rests, deduplicated = reach.analyse(model)
        assert (data, saved["deduplicated"][model]) == (rests, deduplicated)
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


def _move(d, rules_list, target, **evidence):
    def move(items):
        return tuple(replace(s, **evidence) if s.name == target.name else s for s in items)

    moved = replace(d, stated=move(d.stated), param_stated={p: move(items) for p, items in d.param_stated.items()})
    return moved, [{p: replace(rule, assumes=move(rule.assumes)) for p, rule in rules.items()} for rules in rules_list]


def _first_stated(d):
    return next(s for s in d.stated if s.rung is Rung.STATED)


@pytest.mark.parametrize("evidence", [{"proved": ("does_not_exist",)}, {"check": "does_not_exist"},
                                      {"proved": (next(iter(CLAIMS)),)}, {"check": "conformance"}])
def test_evidence_that_does_not_discharge_the_assumption_raises(evidence):
    d, rules_list = derived("attn_plain", "adam")
    moved, moved_rules = _move(d, rules_list, _first_stated(d), **evidence)
    with pytest.raises(ValueError, match="registered claim|does not declare|not a validate function"):
        reach.describe(reach.rests_on(moved, moved_rules)[0])


def test_a_claim_that_declares_the_discharge_moves_exactly_that_one(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    before = reach.describe(reach.rests_on(d, rules_list)[0])
    target = _first_stated(d)
    name = next(iter(CLAIMS))
    monkeypatch.setitem(CLAIMS, name, replace(CLAIMS[name], discharges=(target.name,)))
    moved, moved_rules = _move(d, rules_list, target, proved=(name,))
    after = reach.describe(reach.rests_on(moved, moved_rules)[0])
    assert {n for n in before if before[n] != after[n]} == {target.name}
    assert after[target.name]["rung"] == Rung.PROVED
    expected = by_rung(before)
    expected[Rung.STATED] -= 1
    expected[Rung.PROVED] += 1
    assert by_rung(after) == expected
    assert reach.unchecked(after) == reach.unchecked(before) - 1


def test_a_declared_check_still_counts_unchecked_at_this_head(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    before = reach.describe(reach.rests_on(d, rules_list)[0])
    target = _first_stated(d)
    monkeypatch.setattr(validate.conformance, "checks", (target.name,), raising=False)
    moved, moved_rules = _move(d, rules_list, target, check="conformance")
    after = reach.describe(reach.rests_on(moved, moved_rules)[0])
    assert after[target.name]["rung"] == Rung.CHECKED
    assert reach.unchecked(after) == reach.unchecked(before)


def test_one_irreducible_assumption_moves_exactly_that_one():
    d, rules_list = derived("attn_plain", "adam")
    before = reach.describe(reach.rests_on(d, rules_list)[0])
    target = _first_stated(d)
    moved, moved_rules = _move(d, rules_list, target, irreducible="a fact about the data")
    after = reach.describe(reach.rests_on(moved, moved_rules)[0])
    assert after.keys() == before.keys()
    assert after[target.name]["rung"] == Rung.IRREDUCIBLE
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {target.name}
    expected = by_rung(before)
    expected[Rung.STATED] -= 1
    expected[Rung.IRREDUCIBLE] += 1
    assert by_rung(after) == expected
    assert reach.unchecked(after) == reach.unchecked(before) - 1


def test_every_family_reported_is_in_the_inventory():
    for label in LABELS:
        _, data, _ = reach.analyse(f"grid:{label}")
        assert {a["family"] for a in data.values()} <= set(reach.inventory())


def test_an_instance_matching_no_family_raises():
    with pytest.raises(ValueError, match="matches no family"):
        reach.describe({"no such assumption anywhere": (Stated("no such assumption anywhere", "s"), [])})


def test_prefix_instances_resolve_to_their_longest_family(monkeypatch):
    short, long = f"outer {reach.PREFIX_MARK}", f"outer inner {reach.PREFIX_MARK}"
    monkeypatch.setattr(reach, "inventory", lambda: (short, long))
    assert reach.family("outer inner x") == long
    assert reach.family("outer x") == short


def test_compare_reports_the_difference_of_two_dumps():
    dumps = [reach.analyse(f"grid:{label}")[1] for label in LABELS[:2]]
    before = {"m": dumps[0], "gone": dumps[1]}
    after = {"m": {name: dict(a, rung=Rung.PROVED.value) for name, a in dumps[0].items()}, "new": dumps[1]}
    text = reach.compare(before, after)
    assert f"| m | {reach.unchecked(before['m'])} | {reach.unchecked(after['m'])} |" in text
    assert f"| gone | {reach.unchecked(before['gone'])} | - |" in text
    assert f"| new | - | {reach.unchecked(after['new'])} |" in text
    h0, h1 = reach.headline(before), reach.headline(after)
    assert f"| unchecked | {h0['unchecked']} | {h1['unchecked']} |" in text
    assert h1["unchecked"] < h0["unchecked"]
    for name, family in reach.family_reach(before).items():
        assert f"| {name} | {len(family['models'])} | " in text


def test_capture_premises_are_attributed_to_their_parameters():
    d, _ = derived("mlp2_relu", "muon")
    assert d.capture
    _, data, _ = reach.analyse("grid:mlp2_relu / muon / default")
    for param, capture in d.capture.items():
        assert capture.stated
        for s in capture.stated:
            assert param in data[s.name]["params"]


def dump_of(*entries):
    """{model: {assumption: described}} from (model, assumption, parameters) triples, all in one inventory family."""
    name = next(n for n in reach.inventory() if n.endswith(reach.PREFIX_MARK))
    dump = {}
    for model, instance, params in entries:
        dump.setdefault(model, {})[name.removesuffix(reach.PREFIX_MARK) + instance] = {
            "rung": Rung.STATED.value, "family": name, "params": params}
    return name, dump


def test_family_parameters_are_distinct_per_model():
    name, dump = dump_of(("m", "first", ["shared"]), ("m", "second", ["shared", "other"]), ("n", "first", ["shared"]))
    assert reach.family_reach(dump)[name]["params"] == 2 + 1


def test_every_inventory_family_has_a_row_and_unexercised_ones_are_marked():
    name, dump = dump_of(("m", "first", ["p"]))
    rows = reach.family_reach(dump)
    assert rows.keys() == set(reach.inventory())
    assert all(not e["models"] and not e["params"] for f, e in rows.items() if f != name)
    text = reach.report(dump, {}, True)
    unexercised = [f for f in reach.inventory() if f != name]
    assert unexercised
    for f in unexercised:
        assert f"| {f} | unexercised | 0 | 0 |" in text


def test_compare_reports_a_family_removed_from_the_inventory():
    dump = {"m": {"gone assumption": {"rung": "stated", "family": "gone assumption", "params": ["w"]}}}
    other = {"m": {}}
    out = reach.compare(dump, other)
    assert "| gone assumption (removed from the inventory) | 1 | - |" in out


def test_an_assumption_another_stated_one_entails_is_reported_as_deduplicated_not_as_resting():
    """Muon's orthogonal capture entails attained step magnitude (`Stated.entails`) on the matrices it states beside;
    only the biases, which state it unentailed, count as resting on it."""
    _, rests, deduplicated = reach.analyse("grid:mlp2_relu / muon / default")
    assert ATTAINED_STEP_MAGNITUDE in ORTHOGONAL_INPUT_CAPTURE.entails
    name = ATTAINED_STEP_MAGNITUDE.name
    assert ORTHOGONAL_INPUT_CAPTURE.name in rests and name in deduplicated and name in rests
    assert not set(deduplicated[name]["params"]) & set(rests[name]["params"])
