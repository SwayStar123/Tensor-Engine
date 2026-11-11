"""The assumption-reach tool (`tools/assumption_reach.py`) counts what a derivation rests on, by rung and family."""
import json
from dataclasses import replace
from functools import cache

import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize, validate
from tensor_engine.assumptions import NORM_EPS_DOMINANCE, NotMaximal, Rung, Stated
from tensor_engine.claims import CLAIMS
from tests.derivation_grid import (ASSUMPTIONS, GRAPHS, OPTIMIZERS, RULE_SETTINGS, derivation_cases,
                                   rank_cases)
from tools import assumption_reach as reach

MODELS = [(graph, optimizer) for graph in ("mlp2_relu", "attn_plain") for optimizer in ("sgd", "adam")]
LABELS = [f"{graph} / {optimizer} / default" for graph, optimizer in MODELS]
CAPTURE_MODELS = [("mlp2_relu", "muon")]


@cache
def derived(graph, optimizer):
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer], ASSUMPTIONS["default"])
    return d, [parameterize(d, OPTIMIZERS[optimizer], gauge, ts) for gauge, ts in RULE_SETTINGS]


def entry(stated, *not_maximal):
    return {"stated": stated, "not_maximal": list(not_maximal)}


def row(text, name):
    return next(line for line in text.splitlines() if line.startswith(f"| {name} |"))


def by_status(data):
    return {status: sum(1 for a in data.values() if a["status"] == status) for status in reach.STATUSES}


@pytest.mark.parametrize("graph, optimizer", MODELS + CAPTURE_MODELS)
def test_tool_output_is_consistent_with_the_derivation(graph, optimizer):
    d, rules_list = derived(graph, optimizer)
    _, data = reach.analyse(f"grid:{graph} / {optimizer} / default")
    assert data["not_maximal"] == [str(i)[:60] for i in d.issues if isinstance(i, NotMaximal)]
    data = data["stated"]
    assert {s.name for s in d.stated} <= data.keys()
    for param, items in d.param_stated.items():
        for s in items:
            assert param in data[s.name]["params"]
    for param, capture in d.capture.items():
        for s in capture.stated:
            assert param in data[s.name]["params"]
    for rules in rules_list:
        for param, rule in rules.items():
            for s in rule.assumes:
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
    run = validate.ShippedModel(d, OPTIMIZERS[optimizer])
    confirmed = {s.name for s in stated.values() if s.check and getattr(validate, s.check)(run).confirmed}
    assert reach.unchecked(data) == sum(1 for s in stated.values()
                                        if s.rung is Rung.STATED or (s.check and s.name not in confirmed))


def test_models_are_the_grid_and_rank_labels():
    labels = [f"grid:{label}" for label, *_ in derivation_cases()] + [f"rank:{label}" for label, *_ in rank_cases()]
    assert reach.models(True) == labels


def test_rests_on_raises_on_a_conflicting_duplicate_name():
    d, rules_list = derived("attn_plain", "adam")
    first = d.stated[0]
    clash = replace(d, stated=(*d.stated, replace(first, irreducible="a fact about the data", proved=(), check="")))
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


CONFIRMED = validate.Verdict({"op": (2.0,)}, {})


@pytest.mark.parametrize("field, value, rung", [("proved", (next(iter(CLAIMS)),), Rung.PROVED),
                                                ("check", "conformance", Rung.CHECKED),
                                                ("irreducible", "a fact about the data", Rung.IRREDUCIBLE)])
def test_one_discharged_assumption_moves_exactly_that_one(field, value, rung):
    d, rules_list = derived("attn_plain", "adam")
    found = reach.rests_on(d, rules_list)
    checked = reach.verdicts(found, validate.ShippedModel(d, OPTIMIZERS["adam"]))
    before = reach.describe(found, checked)
    target = next(s for s in d.stated if s.rung is Rung.STATED)

    def move(items):
        return tuple(replace(s, **{field: value}) if s.name == target.name else s for s in items)

    moved = replace(d, stated=move(d.stated), param_stated={p: move(items) for p, items in d.param_stated.items()})
    moved_rules = [{p: replace(rule, assumes=move(rule.assumes)) for p, rule in rules.items()} for rules in rules_list]
    after = reach.describe(reach.rests_on(moved, moved_rules), {**checked, target.name: CONFIRMED})
    assert after.keys() == before.keys()
    assert after[target.name]["rung"] == after[target.name]["status"] == rung.value
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {target.name}
    expected = by_status(before)
    expected[Rung.STATED.value] -= 1
    expected[rung.value] += 1
    assert by_status(after) == expected
    assert reach.unchecked(after) == reach.unchecked(before) - 1


def _norm_mlp(eps: float) -> Graph:
    """x -> W_in -> rms norm (``eps``) -> W_out, its base build declared."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", width=1, base_size=32), g.dim("out", base_size=8)
    g.loss(g.linear(g.norm(g.linear(g.input("x", d_in), n, "W_in"), "norm", eps=eps), d_out, "W_out"))
    return g


def _assessed(eps: float):
    d = derive_for(_norm_mlp(eps), ADAM)
    return reach.assess(d, [parameterize(d, ADAM)], validate.ShippedModel(d, ADAM))


def test_a_check_counts_as_checked_only_where_it_confirms():
    """The check runs on the model: confirmed at a tiny epsilon; refuted (not checked) at one above every row's moment
    at init, which the confirmed run measured; unmeasured without a base build. Only the first is off the unchecked
    count."""
    confirmed = _assessed(1e-12)
    eps = confirmed[NORM_EPS_DOMINANCE.name]
    assert eps["rung"] == Rung.CHECKED.value and eps["status"] == "checked"
    moment = max(validate.norm_eps_dominance(validate.ShippedModel(derive_for(_norm_mlp(1e-12), ADAM), ADAM)
                                             ).margins["norm"]) * 1e-12
    refuted = _assessed(2 * moment)
    assert refuted[NORM_EPS_DOMINANCE.name]["status"] == "refuted"
    assert refuted[NORM_EPS_DOMINANCE.name]["refuted"] == ["norm"]
    assert reach.unchecked(refuted) == reach.unchecked(confirmed) + 1
    d = derive_for(GRAPHS["deep"](), ADAM)
    unbuilt = reach.assess(d, [parameterize(d, ADAM)], validate.ShippedModel(d, ADAM))[NORM_EPS_DOMINANCE.name]
    assert unbuilt["status"] == "unmeasured" and unbuilt["unmeasured"]
    assert all("no base build" in reason for reason in unbuilt["unmeasured"].values())
    report = reach.report({"confirmed": entry(confirmed), "refuted": entry(refuted)}, golden_only=True)
    assert f"| {NORM_EPS_DOMINANCE.name} | refuted | norm | 1 |" in report


def test_every_family_reported_is_in_the_inventory():
    for label in LABELS:
        _, data = reach.analyse(f"grid:{label}")
        assert {a["family"] for a in data["stated"].values()} <= set(reach.inventory())


def test_an_instance_matching_no_family_raises():
    with pytest.raises(ValueError, match="matches no family"):
        reach.describe({"no such assumption anywhere": (Stated("no such assumption anywhere", "s"), [])}, {})


def test_prefix_instances_resolve_to_their_longest_family():
    prefixes = [n for n in reach.inventory() if n.endswith(reach.PREFIX_MARK)]
    assert prefixes
    for prefix in prefixes:
        assert reach.family(prefix.removesuffix(reach.PREFIX_MARK) + "some tensor") in prefixes


def test_compare_reports_each_family_before_and_after():
    dumps = [reach.analyse(f"grid:{label}")[1]["stated"] for label in LABELS[:2]]
    proved = {name: dict(a, status=Rung.PROVED.value) for name, a in dumps[0].items()}
    before = {"m": entry(dumps[0]), "gone": entry(dumps[1])}
    after = {"m": entry(proved), "new": entry(dumps[1])}
    text = reach.compare(before, after)
    h0, h1 = reach.headline(before), reach.headline(after)
    assert f"| unchecked | {h0['unchecked']} | {h1['unchecked']} |" in text
    assert h1["unchecked"] < h0["unchecked"]
    assert f"| m | {reach.unchecked(before['m']['stated'])} | {reach.unchecked(after['m']['stated'])} |" in text
    assert f"| gone | {reach.unchecked(before['gone']['stated'])} | - |" in text
    assert f"| new | - | {reach.unchecked(after['new']['stated'])} |" in text
    f0, f1 = reach.family_reach(before), reach.family_reach(after)
    assert f0.keys() == f1.keys()
    for name in f0:
        m0, m1 = len(f0[name]["models"]), len(f1[name]["models"])
        p0, p1 = f0[name]["params"], f1[name]["params"]
        assert row(text, name) == f"| {name} | {m0} -> {m1} | {p0} -> {p1} | {m1 - m0:+d} |"


def test_compare_family_on_one_side_only_is_zero_on_the_other_and_rows_sort_by_delta():
    added, dropped, kept = sorted(reach.inventory())[:3]

    def a(family, *params):
        return {"rung": "stated", "status": "stated", "family": family, "params": list(params)}

    before = {"m1": entry({"x": a(kept, "p"), "y": a(dropped, "p", "q")}), "m2": entry({"y2": a(dropped, "p")})}
    after = {"m1": entry({"x": a(kept, "p"), "z": a(added, "p")}), "m2": entry({}), "m3": entry({"z": a(added)})}
    text = reach.compare(before, after)
    assert row(text, dropped) == f"| {dropped} | 2 -> 0 | 3 -> 0 | -2 |"
    assert row(text, added) == f"| {added} | 0 -> 2 | 0 -> 1 | +2 |"
    assert row(text, kept) == f"| {kept} | 1 -> 1 | 1 -> 1 | +0 |"
    order = [line.split(" |")[0][2:] for line in text.splitlines() if line.split(" |")[0][2:] in (added, dropped, kept)]
    assert order == [added, dropped, kept]


def test_not_maximal_is_counted_apart_from_stated_and_reported_per_issue_group():
    st = {"x": {"rung": "stated", "status": "stated", "family": reach.inventory()[0], "params": []}}
    before = {"m1": entry(st, "alpha", "alpha"), "m2": entry(st, "beta")}
    after = {"m1": entry(st), "m2": entry(st, "beta", "gamma")}
    h0, h1 = reach.headline(before), reach.headline(after)
    assert (h0["stated"], h0["unchecked"], h0["not maximal"]) == (2, 2, 3)
    assert (h1["stated"], h1["unchecked"], h1["not maximal"]) == (2, 2, 2)
    text = reach.compare(before, after)
    assert "| not maximal | 3 | 2 |" in text
    assert row(text, "alpha") == "| alpha | 1 -> 0 | 2 -> 0 | -1 |"
    assert row(text, "gamma") == "| gamma | 0 -> 1 | 0 -> 1 | +1 |"
    assert row(text, "beta") == "| beta | 1 -> 1 | 1 -> 1 | +0 |"
    shown = reach.report(before, golden_only=True)
    assert "| alpha | 1 | 2 |" in shown
    assert row(shown, "m1").startswith("| m1 | 1 | 1 | 2 |")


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
        dump.setdefault(model, {"stated": {}, "not_maximal": []})["stated"][
            name.removesuffix(reach.PREFIX_MARK) + instance] = {
            "rung": Rung.STATED.value, "status": Rung.STATED.value, "family": name, "params": params}
    return name, dump


def test_family_parameters_are_distinct_per_model():
    name, dump = dump_of(("m", "first", ["shared"]), ("m", "second", ["shared", "other"]), ("n", "first", ["shared"]))
    assert reach.family_reach(dump)[name]["params"] == 2 + 1


def test_a_family_renamed_since_an_older_dump_keeps_its_own_row():
    """An older `--json` dump names a family the inventory no longer has (renamed since): `--compare` reads it as its
    own row, not a crash."""
    dump = {"m": {"stated": {"gone": {"rung": Rung.STATED.value, "status": Rung.STATED.value,
                                      "family": "a family since renamed", "params": ["p"]}}, "not_maximal": []}}
    rows = reach.family_reach(dump)
    assert rows["a family since renamed"]["models"] == {"m"} and rows["a family since renamed"]["params"] == 1
    assert set(reach.inventory()) < rows.keys()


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
