"""The assumption-reach tool (`tools/assumption_reach.py`) counts what a derivation rests on, by rung and family."""
import json
from dataclasses import replace
from functools import cache

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize, validate
from tensor_engine.assumptions import NORM_EPS_DOMINANCE, Rung, Stated
from tensor_engine.claims import CLAIMS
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


CONFIRMED = validate.Verdict({"op": (2.0,)}, {})


def confirmed(found):
    """Every check in ``found`` read as confirmed: the evidence logic alone, without running a check."""
    return {name: CONFIRMED for name, (item, _) in found.items() if item.check}


def described(d, rules_list):
    found = reach.rests_on(d, rules_list)
    return reach.describe(found, confirmed(found))


def by_rung(data):
    return {rung: sum(1 for a in data.values() if a["rung"] == rung) for rung in Rung}


def by_status(data):
    return {status: sum(1 for a in data.values() if a["status"] == status) for status in reach.STATUSES}


@pytest.mark.parametrize("graph, optimizer", MODELS + CAPTURE_MODELS)
def test_tool_output_is_consistent_with_the_derivation(graph, optimizer):
    d, rules_list = derived(graph, optimizer)
    _, data = reach.analyse(f"grid:{graph} / {optimizer} / default")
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
    run = validate.ShippedModel(d, OPTIMIZERS[optimizer], *BASE_BUILDS[graph])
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
        described(moved, moved_rules)


def test_a_claim_that_declares_the_discharge_moves_exactly_that_one(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    before = described(d, rules_list)
    target = _first_stated(d)
    name = next(iter(CLAIMS))
    monkeypatch.setitem(CLAIMS, name, replace(CLAIMS[name], discharges=(target.name,)))
    moved, moved_rules = _move(d, rules_list, target, proved=(name,))
    after = described(moved, moved_rules)
    assert {n for n in before if before[n] != after[n]} == {target.name}
    assert after[target.name]["rung"] == Rung.PROVED
    expected = by_rung(before)
    expected[Rung.STATED] -= 1
    expected[Rung.PROVED] += 1
    assert by_rung(after) == expected
    assert reach.unchecked(after) == reach.unchecked(before) - 1


def test_a_declared_check_counts_checked_only_where_its_verdict_confirms(monkeypatch):
    d, rules_list = derived("attn_plain", "adam")
    before = described(d, rules_list)
    target = _first_stated(d)
    monkeypatch.setattr(validate.conformance, "checks", (target.name,), raising=False)
    moved, moved_rules = _move(d, rules_list, target, check="conformance")
    found = reach.rests_on(moved, moved_rules)
    passed = reach.describe(found, confirmed(found))
    assert passed[target.name]["rung"] == Rung.CHECKED and passed[target.name]["status"] == "checked"
    assert reach.unchecked(passed) == reach.unchecked(before) - 1
    for verdict in (validate.Verdict({"op": (0.5,)}, {}), validate.Verdict({}, {"op": "not executed"}),
                    validate.Verdict({"op": ()}, {})):
        failed = reach.describe(found, {**confirmed(found), target.name: verdict})
        assert reach.unchecked(failed) == reach.unchecked(before)


def test_an_op_with_no_observation_is_unmeasured():
    """An empty per-op measurement confirms nothing: the op is unmeasured, and the tool counts it unchecked."""
    d, rules_list = derived("attn_plain", "adam")
    target = _first_stated(d)
    empty = validate.Verdict({"norm": (), "other": (2.0,)}, {})
    assert not empty.confirmed and "norm" in empty.unmeasured and empty.margins == {"other": (2.0,)}
    moved, moved_rules = _move(d, rules_list, target, check="conformance")
    found = reach.rests_on(moved, moved_rules)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validate.conformance, "checks", (target.name,), raising=False)
        data = reach.describe(found, {**confirmed(found), target.name: empty})
    assert data[target.name]["status"] == "unmeasured" and "norm" in data[target.name]["unmeasured"]
    assert reach.unchecked(data) == reach.unchecked(described(d, rules_list))


def _exp_of_data() -> Graph:
    """Dense x -> W_in -> exp -> W_out: exp's on-range premise rests on the data's bounded entries."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in", base_size=16), encoding="dense"), g.dim("hidden", width=1, base_size=32),
                 "W_in")
    g.loss(g.linear(g.act(h, "exp", "e"), g.dim("out", base_size=8), "W_out"))
    return g


def test_undeclared_data_facts_count_unchecked():
    """Uniform ids and bounded dense entries are facts of data the derivation is not given: stated, so unchecked."""
    _, ids = reach.analyse("grid:attn_plain / adam / default")
    d = derive_for(_exp_of_data(), ADAM)
    dense = reach.assess(d, [parameterize(d, ADAM)], validate.ShippedModel(d, ADAM))
    for data, name in ((ids, "uniform ids"), (dense, "bounded data entries at x")):
        assert data[name]["rung"] == data[name]["status"] == Rung.STATED.value
        assert reach.unchecked(data) == reach.unchecked({n: a for n, a in data.items() if n != name}) + 1


def test_one_irreducible_assumption_moves_exactly_that_one():
    d, rules_list = derived("attn_plain", "adam")
    before = described(d, rules_list)
    target = _first_stated(d)
    moved, moved_rules = _move(d, rules_list, target, irreducible="a fact about the data")
    after = described(moved, moved_rules)
    assert after.keys() == before.keys()
    assert after[target.name]["rung"] == Rung.IRREDUCIBLE
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {target.name}
    expected = by_rung(before)
    expected[Rung.STATED] -= 1
    expected[Rung.IRREDUCIBLE] += 1
    assert by_rung(after) == expected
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
    unbuilt = reach.assess(d, [parameterize(d, ADAM)],
                           validate.ShippedModel(d, ADAM, inputs_are_data=True))[NORM_EPS_DOMINANCE.name]
    assert unbuilt["status"] == "unmeasured" and unbuilt["unmeasured"]
    assert all("no base build" in reason for reason in unbuilt["unmeasured"].values())
    report = reach.report({"confirmed": confirmed, "refuted": refuted}, golden_only=True)
    assert f"| {NORM_EPS_DOMINANCE.name} | refuted | norm | 1 |" in report


def test_a_grid_model_is_checked_at_its_declared_base_build():
    """The grid declares each graph's base build (`derivation_grid.BASE_BUILDS`): the tool runs the check there, and
    the norms after attention, which its drawn ids' joint law decides, stay unmeasured, so the assumption unchecked."""
    _, data = reach.analyse("grid:attn_plain / adam / default")
    found = data[NORM_EPS_DOMINANCE.name]
    assert found["status"] == "unmeasured" and found["unmeasured"] and not found["partial"]
    assert all("joint law is not declared" in why for why in found["unmeasured"].values())


def test_every_family_reported_is_in_the_inventory():
    for label in LABELS:
        _, data = reach.analyse(f"grid:{label}")
        assert {a["family"] for a in data.values()} <= set(reach.inventory())


def test_an_instance_matching_no_family_raises():
    with pytest.raises(ValueError, match="matches no family"):
        reach.describe({"no such assumption anywhere": (Stated("no such assumption anywhere", "s"), [])}, {})


def test_prefix_instances_resolve_to_their_longest_family(monkeypatch):
    short, long = f"outer {reach.PREFIX_MARK}", f"outer inner {reach.PREFIX_MARK}"
    monkeypatch.setattr(reach, "inventory", lambda: (short, long))
    assert reach.family("outer inner x") == long
    assert reach.family("outer x") == short


def test_compare_reports_the_difference_of_two_dumps():
    dumps = [reach.analyse(f"grid:{label}")[1] for label in LABELS[:2]]
    before = {"m": dumps[0], "gone": dumps[1]}
    after = {"m": {name: dict(a, status=Rung.PROVED.value) for name, a in dumps[0].items()}, "new": dumps[1]}
    text = reach.compare(before, after)
    assert f"| m | {reach.unchecked(before['m'])} | {reach.unchecked(after['m'])} |" in text
    assert f"| gone | {reach.unchecked(before['gone'])} | - |" in text
    assert f"| new | - | {reach.unchecked(after['new'])} |" in text
    h0, h1 = reach.headline(before), reach.headline(after)
    assert f"| unchecked | {h0['unchecked']} | {h1['unchecked']} |" in text
    assert h1["unchecked"] < h0["unchecked"]
    for name, family in reach.family_reach(before).items():
        assert f"| {name} | {len(family['models'])} | " in text


def test_compare_reads_a_current_dump_back_from_its_json():
    dump = {label: reach.analyse(f"grid:{label}")[1] for label in LABELS[:2]}
    back = json.loads(json.dumps(dump, sort_keys=True))
    assert reach.headline(back) == reach.headline(dump)
    assert reach.compare(back, dump) == reach.compare(dump, dump)


def test_capture_premises_are_attributed_to_their_parameters():
    d, _ = derived("mlp2_relu", "muon")
    assert d.capture
    _, data = reach.analyse("grid:mlp2_relu / muon / default")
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
    dump = {"m": {"gone assumption": {"rung": "stated", "status": "stated", "family": "gone assumption",
                                      "params": ["w"]}}}
    other = {"m": {}}
    out = reach.compare(dump, other)
    assert "| gone assumption (removed from the inventory) | 1 | - |" in out


def _norm_mlp_unbuilt() -> Graph:
    """`_norm_mlp` with no base build declared: the check cannot run."""
    g = Graph()
    g.loss(g.linear(g.norm(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "norm", eps=1e-5),
                    g.dim("out"), "W_out"))
    return g


def _shipped(graph) -> dict:
    d = derive_for(graph, ADAM)
    return reach.assess(d, [parameterize(d, ADAM)], validate.ShippedModel(d, ADAM))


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
    return reach.assess(d, [rules], validate.UserModule(build, example, traced, d, rules,
                                                        inputs_are_data=inputs_are_data))


def _reported_unchecked(dump: dict, model: str) -> int:
    """The unchecked cell of ``model``'s row in the report's models table."""
    text = reach.report(dump, golden_only=True)
    (row,) = [line for line in text[text.index("## Models"):].splitlines() if line.startswith(f"| {model} |")]
    return int(row.split("|")[3])


def _availability(data: dict) -> dict:
    """``data`` as a tool counting a check's existence (its rung) would: what the controls must tell apart."""
    return {name: dict(a, status=a["rung"]) for name, a in data.items()}


def _assert_counted_unchecked(control: dict, confirmed: dict, status: str):
    """``control``'s check reads ``status``: unchecked in its report row and the totals, one more than the confirmed
    model's, which a tool counting availability would not see."""
    eps = NORM_EPS_DOMINANCE.name
    assert confirmed[eps]["status"] == "checked" and control[eps]["status"] == status
    assert control[eps]["rung"] == Rung.CHECKED.value
    dump = {"control": control, "confirmed": confirmed}
    assert _reported_unchecked(dump, "control") == reach.unchecked(control) == reach.unchecked(confirmed) + 1
    assert reach.headline(dump)["unchecked"] == 2 * reach.unchecked(confirmed) + 1
    assert reach.unchecked(_availability(control)) == reach.unchecked(control) - 1


@pytest.mark.parametrize("path", ["shipped", "module"])
def test_a_refuted_check_stays_unchecked_in_the_report_and_the_totals(path):
    confirmed, refuted = ((_assessed(1e-12), _assessed(1e3)) if path == "shipped" else (_module(1.0), _module(1e-3)))
    _assert_counted_unchecked(refuted, confirmed, "refuted")


@pytest.mark.parametrize("path", ["shipped", "module"])
def test_a_check_never_run_stays_unchecked_in_the_report_and_the_totals(path):
    """No base build (shipped), or a synthetic example whose law decides the op (module): the check does not run."""
    confirmed, unrun = ((_assessed(1e-12), _shipped(_norm_mlp_unbuilt())) if path == "shipped"
                        else (_module(1.0), _module(1.0, inputs_are_data=False)))
    _assert_counted_unchecked(unrun, confirmed, "unmeasured")


def test_a_check_that_raises_is_never_confirmed(monkeypatch):
    def broken(model, **_):
        raise RuntimeError("the check failed to run")
    broken.checks = validate.norm_eps_dominance.checks
    monkeypatch.setattr(validate, "norm_eps_dominance", broken)
    with pytest.raises(RuntimeError, match="failed to run"):
        _assessed(1e-12)


def test_a_counterfactual_zero_mean_is_never_reported_declared():
    """`onset.common_parts` reads each inferred broadcast mean at zero (exponent None): that mean stays unsupplied, its
    reading states nothing irreducible, and the derivation's own report keeps the mean stated. A mean the user gives
    is declared."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import Assumptions, BroadcastMean
    from tensor_engine.model_zoo.models import deep_transformer
    from tensor_engine.onset import common_parts, orders
    from tensor_engine.solve import BROADCAST_MEAN_PREFIX
    graph = deep_transformer()
    d = derive_for(graph, SGD)
    parts = [p for p in common_parts(d) if p.stated.startswith(BROADCAST_MEAN_PREFIX)]
    assert parts
    data = reach.assess(d, [parameterize(d, SGD)], validate.ShippedModel(d, SGD))
    for part in parts:
        site = part.stated.removeprefix(BROADCAST_MEAN_PREFIX)
        zero = dict(part.without.broadcast_means)[site]
        assert zero.exponent is None and not any(mean.supplied for _, mean in part.without.broadcast_means)
        assert all(s.rung is not Rung.IRREDUCIBLE for s in orders(d, SGD, True, reading=part.without).stated)
        assert data[part.stated]["rung"] == data[part.stated]["status"] == Rung.STATED.value
    site = parts[0].stated.removeprefix(BROADCAST_MEAN_PREFIX)
    given = derive_for(graph, SGD, Assumptions(broadcast_means=((site, BroadcastMean(None, "a declared zero")),)))
    (declared,) = {s for items in given.param_stated.values() for s in items if s.name == parts[0].stated}
    assert declared.rung is Rung.IRREDUCIBLE
