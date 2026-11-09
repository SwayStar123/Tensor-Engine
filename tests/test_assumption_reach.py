"""The assumption-reach tool (`tools/assumption_reach.py`) counts what a derivation rests on, by rung and family."""
from dataclasses import replace

import pytest

from tensor_engine import derive_for, parameterize
from tensor_engine.assumptions import Rung, Stated
from tensor_engine.claims import CLAIMS
from tests.derivation_grid import ASSUMPTIONS, GRAPHS, OPTIMIZERS, RULE_SETTINGS
from tools import assumption_reach as reach

MODELS = [(graph, optimizer) for graph in ("mlp2_relu", "attn_plain") for optimizer in ("sgd", "adam")]
LABELS = [f"{graph} / {optimizer} / default" for graph, optimizer in MODELS]


def derived(graph, optimizer):
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer], ASSUMPTIONS["default"])
    return d, [parameterize(d, OPTIMIZERS[optimizer], gauge, ts) for gauge, ts in RULE_SETTINGS]


def counted(d, rules_list):
    """name -> (Stated, params), straight from the derivation and its rules."""
    found = {s.name: (s, set()) for s in d.stated}
    for param, items in d.param_stated.items():
        for s in items:
            found.setdefault(s.name, (s, set()))[1].add(param)
    for rules in rules_list:
        for param, rule in rules.items():
            for s in rule.assumes:
                found.setdefault(s.name, (s, set()))[1].add(param)
    return found


def by_rung(data):
    return {rung: sum(1 for a in data.values() if a["rung"] == rung) for rung in Rung}


@pytest.mark.parametrize("graph, optimizer", MODELS)
def test_tool_counts_equal_independent_counts(graph, optimizer):
    d, rules_list = derived(graph, optimizer)
    model, data, errors = reach.analyse(f"grid:{graph} / {optimizer} / default")
    assert errors == []
    expected = counted(d, rules_list)
    assert data
    assert data.keys() == expected.keys()
    for name, (item, params) in expected.items():
        assert data[name]["rung"] == item.rung
        assert data[name]["params"] == sorted(params)


@pytest.mark.parametrize("field, value, rung", [("proved", (next(iter(CLAIMS)),), Rung.PROVED),
                                                ("check", "conformance", Rung.CHECKED),
                                                ("irreducible", "a fact about the data", Rung.IRREDUCIBLE)])
def test_one_discharged_assumption_moves_exactly_that_one(field, value, rung):
    d, rules_list = derived("attn_plain", "adam")
    before = reach.describe(reach.rests_on(d, rules_list))
    target = next(s for s in d.stated if s.rung is Rung.STATED)
    moved = replace(d, stated=tuple(replace(s, **{field: value}) if s is target else s for s in d.stated))
    after = reach.describe(reach.rests_on(moved, rules_list))
    assert after.keys() == before.keys()
    assert after[target.name]["rung"] == rung
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {target.name}
    expected = by_rung(before)
    expected[Rung.STATED] -= 1
    expected[rung] += 1
    assert by_rung(after) == expected
    assert reach.unchecked(after) == reach.unchecked(before) - 1


def test_every_family_reported_is_in_the_inventory():
    for label in LABELS:
        _, data, _ = reach.analyse(f"grid:{label}")
        assert {a["family"] for a in data.values()} <= set(reach.inventory())


def test_an_instance_matching_no_family_raises():
    with pytest.raises(ValueError, match="matches no family"):
        reach.describe({"no such assumption anywhere": (Stated("no such assumption anywhere", "s"), [])})


def test_prefix_instances_resolve_to_their_longest_family():
    prefixes = [n for n in reach.inventory() if n.endswith(reach.PREFIX_MARK)]
    assert prefixes
    for prefix in prefixes:
        assert reach.family(prefix.removesuffix(reach.PREFIX_MARK) + "some tensor") in prefixes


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
