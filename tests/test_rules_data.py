"""The versioned rules interchange is lossless and contains no Python-only values."""
import json

import pytest
import torch

from tensor_engine import (ADAM, Assumptions, Graph, Mono, Propagation, UnitInit, derive, export_rules, load_rules,
                           parameterize)
from tensor_engine.frontend import trace

from .models import hdit_graph, transformer
from .torch_models import GPT, MLP


def _hand_graph(hidden=True):
    graph = Graph()
    fixed = graph.dim("fixed")
    width = graph.dim("hidden", width=1) if hidden else fixed
    x = graph.input("x", fixed)
    h = graph.act(graph.linear(x, width, "in"), "relu")
    graph.loss(graph.linear(h, fixed, "out"))
    return graph


@pytest.mark.parametrize("graph", [_hand_graph(), _hand_graph(False)])
def test_rules_json_round_trip_hand_graphs(graph):
    derivation = derive(graph)
    rules = parameterize(derivation, ADAM)
    raw = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})))
    loaded = load_rules(raw)
    assert loaded.base_sizes == {"width": 32}
    assert loaded.rules == rules
    assert loaded.derivation_rests_on == derivation.stated
    for ratio in ({"width": 1}, {"width": 2}, {"width": 17}):
        for name in rules:
            for field in ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta"):
                expected, actual = getattr(rules[name], field), getattr(loaded.rules[name], field)
                assert actual is None if expected is None else actual.value(ratio) == expected.value(ratio)


@pytest.mark.parametrize(
    "build,example,layouts",
    [(MLP, lambda m: (torch.randn(2, 32),), {"x": "BF"}),
     (lambda width: GPT(width, n_layer=1), lambda m: (torch.randint(0, 64, (2, 8)),), {"idx": "BT"})],
)
def test_rules_json_round_trip_frontend_models(build, example, layouts):
    traced = trace(build, example, (16, 32), layouts)
    derivation = derive(traced.graph)
    rules = parameterize(derivation, ADAM)
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes=traced.bases)
    assert data["schema_version"] == 3
    assert data["provenance"]["computed"] is False
    assert "derivation_rests_on" in data
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules == rules
    assert loaded.base_sizes == traced.bases
    assert loaded.derivation_rests_on == derivation.stated


def test_statuses_required_sizes_and_version():
    graph = _hand_graph()
    graph.freeze("in")
    derivation = derive(graph)
    rules = parameterize(derivation, ADAM)
    with pytest.raises(ValueError, match="base_sizes.*width"):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes={})
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
    entries = data["parameters"]["in"]["entries"]
    assert entries["lr"] == {"status": "not_applicable", "depends_on": []}
    assert entries["init_std"]["status"] == "exponent"
    assert "base_value" not in str(data)
    data["schema_version"] = 1
    with pytest.raises(ValueError, match="schema version"):
        load_rules(data)


def test_malformed_rational_names_coefficient():
    derivation = derive(_hand_graph())
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["parameters"]["out"]["entries"]["lr"]["expression"]["exponents"]["width"] = "bad"
    with pytest.raises(ValueError, match=r"out\.lr\.width: malformed rational"):
        load_rules(data)


def test_coupled_envelope_round_trip():
    derivation = derive(hdit_graph(Mono.of(depth_outer="-1/2"), Mono.of(depth_mid="-1/2")),
                        init_independent_of=("depth_outer", "depth_mid"))
    rules = parameterize(derivation, ADAM)
    bases = {"width": 32, "depth_outer": 4, "depth_mid": 4}
    loaded = load_rules(json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes=bases))))
    assert loaded.rules == rules
    for ratio in ({"width": 1, "depth_outer": 16, "depth_mid": 4},
                  {"width": 2, "depth_outer": 4, "depth_mid": 16},
                  {"width": 3, "depth_outer": 9, "depth_mid": 9}):
        for name, rule in rules.items():
            for field in ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta"):
                expected, actual = getattr(rule, field), getattr(loaded.rules[name], field)
                assert actual is None if expected is None else actual.value(ratio) == expected.value(ratio)


@pytest.mark.parametrize("coefficient,status", [
    ("init_std", "not_applicable"),
    ("multiplier", "zero_init"),
    ("multiplier", "not_applicable"),
    ("lr", "zero_init"),
])
def test_load_rejects_status_for_wrong_coefficient(coefficient, status):
    derivation = derive(_hand_graph())
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["parameters"]["out"]["entries"][coefficient] = {"status": status}
    with pytest.raises(ValueError, match=rf"out\.{coefficient}: invalid status"):
        load_rules(data)


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf")])
@pytest.mark.parametrize("operation", ["export", "load"])
@pytest.mark.parametrize("axis", ["width", "unused"])
def test_base_sizes_must_be_finite_positive_numbers(value, operation, axis):
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    if operation == "export":
        with pytest.raises(ValueError, match=rf"base_sizes.{axis}"):
            export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32, axis: value})
    else:
        data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
        data["base_sizes"][axis] = value
        with pytest.raises(ValueError, match=rf"base_sizes.{axis}"):
            load_rules(data)


def test_load_requires_referenced_base_and_nonempty_monomial_envelope():
    derivation = derive(_hand_graph())
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["base_sizes"] = {}
    with pytest.raises(ValueError, match="missing axes.*width"):
        load_rules(data)
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["parameters"]["out"]["entries"]["lr"]["expression"] = {"kind": "min", "terms": []}
    with pytest.raises(ValueError, match="at least one term"):
        load_rules(data)
    data["parameters"]["out"]["entries"]["lr"]["expression"] = {
        "kind": "min", "terms": [{"kind": "max", "terms": []}]}
    with pytest.raises(ValueError, match="expected monomial"):
        load_rules(data)


def test_ablation_provenance_is_per_entry_for_two_presets():
    mlp = _hand_graph()
    mlp_derivation = derive(mlp)
    mlp_data = export_rules(mlp_derivation, parameterize(mlp_derivation, ADAM),
                            optimizer=ADAM, base_sizes={"width": 32}, include_provenance=True)
    mlp_dependencies = {
        name: {coefficient: set(entry["depends_on"])
               for coefficient, entry in parameter["entries"].items()}
        for name, parameter in mlp_data["parameters"].items()
    }
    assert mlp_dependencies == {
        "in": {
            "init_std": set(), "multiplier": set(), "lr": set(),
            "eps": {"assumption:update_alignment", "assumption:structures", "assumption:propagation"},
            "weight_decay": set(), "one_minus_beta": set(),
        },
        "out": {
            "init_std": {"assumption:propagation"}, "multiplier": set(),
            "lr": {"assumption:update_alignment", "assumption:structures"}, "eps": set(),
            "weight_decay": {"assumption:update_alignment", "assumption:structures"},
            "one_minus_beta": set(),
        },
    }
    assert mlp_data["provenance"]["method"] == "single-toggle ablation"
    assert mlp_data["provenance"]["stated_items"] == "global (not toggleable)"
    assert any(label.startswith("assumption:init_coherent:")
               for label in mlp_data["provenance"]["requires"])



def test_propagation_shares_are_ablated_individually():
    graph = Graph()
    fixed, width = graph.dim("fixed"), graph.dim("hidden", width=1)
    hidden = graph.linear(graph.input("x", fixed), width, "embed")
    a = graph.linear(hidden, fixed, "a", shared="embed")
    graph.linear(hidden, fixed, "b", shared="embed")
    graph.loss(a)
    assumptions = Assumptions(propagation=Propagation((("a", Mono()), ("b", None)), None))
    derivation = derive(graph, assumptions)
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM,
                        base_sizes={"width": 32}, include_provenance=True)
    assert "assumption:propagation" in data["parameters"]["embed"]["entries"]["eps"]["depends_on"]


def test_explicit_depth_tied_member_is_ablated_on_untied_graph():
    graph = Graph()
    width = graph.dim("hidden", width=1)
    hidden = graph.stream(graph.input("x", width), "stream", depth=Mono.of(depth=1))
    branch = graph.linear(hidden, width, "block")
    graph.loss(graph.residual(hidden, branch, "res", scale=None))
    assumptions = Assumptions(depth_alignment="independent", local_depth_alignment="independent",
                              depth_tied=("res",))
    derivation = derive(graph, assumptions, init_independent_of=("depth",))
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM,
                        base_sizes={"width": 32, "depth": 4}, include_provenance=True)
    dependencies = {coefficient: set(entry["depends_on"])
                    for coefficient, entry in data["parameters"]["block"]["entries"].items()}
    assert "assumption:depth_tied" in dependencies["eps"]


def test_export_preserves_rendering_options_and_validates_rules():
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM, decay_radius="init")
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32},
                        decay_radius="init", include_provenance=True)
    assert "assumption:propagation" in data["parameters"]["out"]["entries"]["weight_decay"]["depends_on"]
    with pytest.raises(ValueError, match="rendering options"):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32}, gauge=UnitInit())


def test_unmet_ablation_is_recorded_as_required():
    graph = transformer()
    derivation = derive(graph, Assumptions(desiderata=()))
    data = export_rules(derivation, parameterize(derivation, ADAM),
                        optimizer=ADAM, base_sizes={"width": 32, "heads": 4, "depth": 2},
                        include_provenance=True)
    diagnostic = data["provenance"]["requires"]["desideratum:nondegenerate"]
    assert any("unmet nondegenerate" in item and "scores0" in item and "scores1" in item
               for item in diagnostic)
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.provenance_computed is True
    assert loaded.provenance_requires["desideratum:nondegenerate"] == tuple(diagnostic)


def test_default_export_does_not_derive_again(monkeypatch):
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return derive(*args, **kwargs)

    monkeypatch.setattr("tensor_engine.rules_data.derive", counted)
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
    assert calls == 0
    assert data["provenance"]["computed"] is False
    assert data["provenance"]["requires"] == {}
