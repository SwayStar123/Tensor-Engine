"""The assumption-reach tool (`tools/assumption_reach.py`) counts what a derivation rests on, by rung and family."""
from dataclasses import replace

import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize, validate
from tensor_engine.assumptions import ACTIVATION_ALIGNMENT, NORM_EPS_DOMINANCE, NotMaximal, Rung, Stated
from tensor_engine.claims import CLAIMS
from tests.derivation_grid import (ASSUMPTIONS, GRAPHS, OPTIMIZERS, RULE_SETTINGS, derivation_cases,
                                   rank_cases)
from tools import assumption_reach as reach

MODELS = [(graph, optimizer) for graph in ("mlp2_relu", "attn_plain") for optimizer in ("sgd", "adam")]
LABELS = [f"{graph} / {optimizer} / default" for graph, optimizer in MODELS]


def derived(graph, optimizer):
    d = derive_for(GRAPHS[graph](), OPTIMIZERS[optimizer], ASSUMPTIONS["default"])
    return d, [parameterize(d, OPTIMIZERS[optimizer], gauge, ts) for gauge, ts in RULE_SETTINGS]


def entry(stated, *not_maximal):
    return {"stated": stated, "not_maximal": list(not_maximal)}


def row(text, name):
    return next(line for line in text.splitlines() if line.startswith(f"| {name} |"))


def by_status(data):
    return {status: sum(1 for a in data.values() if a["status"] == status) for status in reach.STATUSES}


@pytest.mark.parametrize("graph, optimizer", MODELS)
def test_tool_output_is_consistent_with_the_derivation(graph, optimizer):
    d, rules_list = derived(graph, optimizer)
    _, data = reach.analyse(f"grid:{graph} / {optimizer} / default")
    assert data["not_maximal"] == [str(i)[:60] for i in d.issues if isinstance(i, NotMaximal)]
    data = data["stated"]
    assert {s.name for s in d.stated} <= data.keys()
    for param, items in d.param_stated.items():
        for s in items:
            assert param in data[s.name]["params"]
    for rules in rules_list:
        for param, rule in rules.items():
            for s in rule.assumes:
                assert param in data[s.name]["params"]
    for name, a in data.items():
        for param in a["params"]:
            assert (name in {s.name for s in d.param_stated.get(param, ())}
                    or any(name in {s.name for s in rules[param].assumes} for rules in rules_list if param in rules))
    stated = {s.name: s for s in (*d.stated, *(s for items in d.param_stated.values() for s in items),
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
    f0, f1 = reach.family_reach(before), reach.family_reach(after)
    assert f0.keys() == f1.keys()
    for name in f0:
        m0, m1 = len(f0[name]["models"]), len(f1[name]["models"])
        p0, p1 = f0[name]["params"], f1[name]["params"]
        assert row(text, name) == f"| {name} | {m0} -> {m1} | {p0} -> {p1} | {m1 - m0:+d} |"


def test_compare_family_on_one_side_only_is_zero_on_the_other_and_rows_sort_by_delta():
    def a(family, *params):
        return {"rung": "stated", "status": "stated", "family": family, "params": list(params)}

    before = {"m1": entry({"x": a("kept", "p"), "y": a("dropped", "p", "q")}), "m2": entry({"y2": a("dropped", "p")})}
    after = {"m1": entry({"x": a("kept", "p"), "z": a("added", "p")}), "m2": entry({}), "m3": entry({"z": a("added")})}
    text = reach.compare(before, after)
    assert row(text, "dropped") == "| dropped | 2 -> 0 | 3 -> 0 | -2 |"
    assert row(text, "added") == "| added | 0 -> 2 | 0 -> 1 | +2 |"
    assert row(text, "kept") == "| kept | 1 -> 1 | 1 -> 1 | +0 |"
    order = [line.split(" |")[0] for line in text.splitlines() if line.split(" |")[0] in ("| dropped", "| added", "| kept")]
    assert order == ["| added", "| dropped", "| kept"]


def test_not_maximal_is_counted_apart_from_stated_and_reported_per_issue_group():
    st = {"x": {"rung": "stated", "status": "stated", "family": "f", "params": []}}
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


def test_a_not_maximal_issue_resting_on_an_assumption_is_keyed_by_its_family():
    """`lower_sides`' `NotMaximal` carries the `Stated` the rule is maximal under: keyed by its family, never its text."""
    under = NotMaximal("W: stable without it", ("W",), "derive it", ACTIVATION_ALIGNMENT)
    assert reach.not_maximal_key(under) == "maximal under activation alignment"
    assert reach.not_maximal_key(NotMaximal("x" * 80, ("W",), "fix")) == "x" * 60
