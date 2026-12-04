"""The versioned rules interchange is lossless and contains no Python-only values."""
import json
import math
from copy import copy, deepcopy
from dataclasses import replace

import pytest
import torch

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, LION, MUON, SGD, Assignment, Assumptions, Graph, Mono, Propagation, Structure,
                           UnitInit, Undetermined, derive, derive_for, export_rules, load_rules, parameterize)
from tensor_engine.frontend import trace
from tensor_engine.solve import _rederive, _shares_rederived, eps_sized_for, evaluate
from tensor_engine.errors import CertificateValidationError, DerivationError
from tensor_engine.assumptions import (DECAY_EQUILIBRIUM, DECAY_STEP_STATIONARITY, DEPTH_COHERENCE,
                                       GROWN_MAP_NEAR_IDENTITY, Beta, Checked, Coherence, DataLaw, Decided, Decision,
                                       GradientScale, UNIT_BASE_RATIOS, Verdict)
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine import rules_data
from tensor_engine.rules_data import (PART, PROVENANCE_METHOD, SCHEMA_VERSION, _ablations, _diagnostics, _load_stated,
                                      _stated)
from tensor_engine.roles import ParamRole, blocks, parameter_roles
from tensor_engine.parameterization import COEFFICIENTS, MultiplierFree, Status, bind_gauge
from tensor_engine.sde import ISO_HORIZON, TrainingScale
from tensor_engine.solve import resolve_assumptions
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape

from tensor_engine.model_zoo.models import attention_block, hdit_graph, mlp, readout_into_stack, two_stage_stack
from .cached import cache
from .patching import patch_depth_coherence
from tensor_engine.model_zoo.torch_models import GPT, MLP

MULTIPLIER_FREE = bind_gauge(MultiplierFree())       # the gauge provenance renders under (`_provenance`)


def _hand_graph(hidden=True):
    graph = Graph()
    fixed = graph.dim("fixed")
    width = graph.dim("hidden", width=1) if hidden else fixed
    x = graph.input("x", fixed)
    h = graph.act(graph.linear(x, width, "in"), "relu")
    graph.loss(graph.linear(h, fixed, "out"), CROSS_ENTROPY)
    return graph


def _check_rests_on(loaded, derivation, rules):
    """The export lists exactly the Adam-sized derivation's statements then the decay's (Adam derives every decay)."""
    assert all(rule.weight_decay is not None for rule in rules.values())
    sized = eps_sized_for(derivation, ADAM).stated
    assert loaded.derivation_rests_on == (*sized, DECAY_STEP_STATIONARITY, DECAY_EQUILIBRIUM)


@pytest.mark.parametrize("graph", [_hand_graph(), _hand_graph(False)])
def test_rules_json_round_trip_hand_graphs(graph):
    derivation = derive(graph)
    rules = parameterize(derivation, ADAM)
    raw = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})))
    loaded = load_rules(raw)
    assert loaded.base_sizes == {"width": 32}
    assert loaded.rules == rules
    _check_rests_on(loaded, derivation, rules)
    for name in rules:
        assert raw["parameters"][name]["exposure"] == {
            "scale": {"kind": "mono", "exponents": {}},
            "constant": {"numerator": 1, "denominator": 1},
        }
        assert loaded.rules[name].exposure == rules[name].exposure
    assert loaded.derivation_assumed == tuple(derivation.assumed)
    for ratio in ({"width": 1}, {"width": 2}, {"width": 17}):
        for name in rules:
            for field in ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"):
                expected, actual = getattr(rules[name], field), getattr(loaded.rules[name], field)
                assert actual is None if expected is None else actual.value(ratio) == expected.value(ratio)


def test_training_assumptions_reach_rules_export():
    derivation = derive(_hand_graph())
    training = TrainingScale()
    rules = parameterize(derivation, ADAM, training=training)
    assumptions = next(iter(rules.values())).assumes
    assert assumptions[0] == ISO_HORIZON
    assert assumptions[1].name == "two-moment dominance"
    data = export_rules(derivation, rules, optimizer=ADAM, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules == rules


def test_conformed_rules_round_trip():
    """Each coefficient's executed conformance (`verification.conformed`) survives export and load; a failed cell is a
    miss on every coefficient, so the levels the loader expects hold."""
    from tensor_engine.coverage import Cell
    from tensor_engine.verification import Level, Outcome, conformed
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    first, second = sorted(rules)
    cells = {first: {"lr": {"width": Cell(Outcome.FAILED, "fails: own")}},
             second: {"eps": {"width": Cell(Outcome.CONSISTENT, "the law agrees")}}}
    out = conformed(rules, cells)
    raw = json.loads(json.dumps(export_rules(derivation, out, optimizer=ADAM, base_sizes={"width": 32})))
    assert load_rules(raw).rules == out
    assert out[second].verification["eps"].conformance == (("width", Outcome.CONSISTENT, "the law agrees"),)
    assert all(v.level is Level.CONFORMANCE_FAILED for rule in out.values() for v in rule.verification.values())


def test_derivation_assumed_notes_round_trip():
    graph = _hand_graph()
    derivation = replace(derive(graph), assumed=["norm eps dominates h along width"])
    rules = parameterize(derivation, ADAM)
    loaded = load_rules(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32}))
    assert loaded.derivation_assumed == ("norm eps dominates h along width",)


@pytest.mark.parametrize("malformed", [
    "assumption",
    ("assumption",),
    {"assumption": True},
    [""],
    [1],
])
@pytest.mark.parametrize("key", ["derivation_assumed", "diagnostics"])
def test_derivation_notes_reject_malformed_json(key, malformed):
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
    data[key] = malformed
    with pytest.raises(ValueError, match=f"{key}: expected a list of nonempty strings"):
        load_rules(data)


def test_unsound_quantities_reach_the_export_and_load_back():
    from tests.test_violations import outgrown_stream
    graph, scales = outgrown_stream()
    derivation = evaluate(graph, scales)
    rules = parameterize(derivation, ADAM)
    data = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"depth": 4, "width": 32})))
    stream = next(entry for entry in data["unsound"] if (entry["quantity"], entry["name"]) == ("forward", "stream"))
    (violation,) = stream["violations"]
    assert (violation["tensor"], violation["quantity"]) == ("res1", "forward")
    assert violation["excess"] == {"kind": "mono", "exponents": {"depth": "1/2"}}
    assert load_rules(data).unsound == derivation.unsound


@cache
def _head_crossover_case():
    from tests.test_crossovers import head
    derivation = derive_for(head(), ADAM)
    return derivation, parameterize(derivation, ADAM)


@cache
def _head_crossover_export():
    derivation, rules = _head_crossover_case()
    return json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})))


def test_crossovers_reach_the_export_and_load_back():
    derivation, _ = _head_crossover_case()
    data = _head_crossover_export()
    head_delta = next(e for e in data["crossovers"] if (e["quantity"], e["name"]) == ("delta", "head"))
    split = next(c for c in head_delta["crossovers"] if c["claim"] == "propagation_split")
    assert (split["leading"], split["dropped"], split["unit"]) == ("1", "1/2", ["share"])
    assert split["crossover"] == pytest.approx(50 / 64)
    assert [a["name"] for a in split["under"]] == ["canonical built part"]
    assert load_rules(data).crossovers == derivation.crossovers


def test_derivation_diagnostics_reach_the_export():
    graph = mlp(depth=2, biases=False)
    graph.linear(graph.tensors["h0"], graph.dims["hidden"], "W_unused")
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    data = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})))
    assert data["diagnostics"] == ["parameter W_unused does not reach the loss"]
    assert load_rules(data).diagnostics == ("parameter W_unused does not reach the loss",)


def test_unreached_parameter_exports_no_init_and_no_coefficients():
    graph = mlp(depth=2, biases=False)
    graph.linear(graph.tensors["h0"], graph.dims["hidden"], "W_unused")
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    data = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32},
                                               include_provenance=True)))
    entry = data["parameters"]["W_unused"]
    assert entry["status"] == "unreached"
    assert rules["W_unused"].role == parameter_roles(graph)["W_unused"]
    assert {c: entry["entries"][c]["status"] for c in ("init_std", "multiplier", "lr", "eps", "weight_decay")} == {
        "init_std": "not_applicable", "multiplier": "exponent", "lr": "not_applicable", "eps": "not_applicable",
        "weight_decay": "not_applicable"}
    loaded = load_rules(data).rules["W_unused"]
    assert (loaded.init_std, loaded.lr, loaded.eps, loaded.weight_decay) == (None,) * 4
    assert loaded.status is Status.UNREACHED


def _premised_export(monkeypatch):
    """An MLP's exported rules with a group note qualifying every coefficient (`coefficient_premises`)."""
    from tensor_engine import solve
    original = solve._held_stated

    def noted(graph, d):
        d.joint_optimality_unchecked.append(Verdict(Checked.KEPT, None, "every sigma / mu / alpha over (width): "
                                                                        "injected"))
        return original(graph, d)

    monkeypatch.setattr(solve, "_held_stated", noted)
    traced = trace(MLP, lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    return json.loads(json.dumps(export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes=traced.bases)))


@pytest.mark.parametrize("damage,match", [
    (lambda data, name: data["parameters"][name]["premises"].clear(), r"\.init_std: invalid status"),
    (lambda data, name: data["parameters"][name]["premises"][0].update(statement="other"), r"premises: not among its"),
    (lambda data, name: data["parameters"][name]["premises"][0].update(name="other"), r"not qualifying premises"),
    (lambda data, name: data["factors"].update({name: {"expression": {"kind": "mono", "exponents": {}},
                                                       "premises": []}}), r"named as parameters with other premises"),
], ids=["dropped", "not rested on", "wrong kind", "factor named as a parameter with other premises"])
def test_a_loaded_premise_must_agree_with_its_parameter(monkeypatch, damage, match):
    """A parameter's premises qualify its entries and rest in its rests_on, of a qualifying kind; a factor named
    as a parameter has its premises. Each disagreement is refused on load."""
    data = _premised_export(monkeypatch)
    name = "fc1.weight"
    assert data["parameters"][name]["premises"] and load_rules(data).premises[name]
    damage(data, name)
    with pytest.raises(ValueError, match=match):
        load_rules(data)


def _free_gain(first: Mono, second: Mono) -> Graph:
    """A parameter-free graph whose loss reads a free gain over two scaled branches."""
    g = Graph()
    x = g.input("x", g.dim("f", base_size=2), encoding="dense")
    g.loss(g.scale(g.add(g.scale(x, first, "u"), g.scale(x, second, "v"), "sum"), name="gain"))
    return g


def test_an_envelope_factor_round_trips():
    """The gain's input is max(a^-1, b^-1): its factor min(a, b) is no monomial, and is exported and loaded as is,
    with its provenance computed (a factor-only graph's baseline reproduces it: no coefficient is no coefficient
    differing)."""
    derivation = derive_for(_free_gain(Mono.of(a=-1), Mono.of(b=-1)), ADAM)
    assert str(derivation.factors["gain"]) == "min(a, b)"
    data = json.loads(json.dumps(export_rules(derivation, {}, optimizer=ADAM, base_sizes={"a": 4, "b": 8},
                                              include_provenance=True)))
    assert "baseline" not in data["provenance"]["requires"]
    assert not any(knob.startswith("not computed") for knob in data["factors"]["gain"]["depends_on"])
    assert load_rules(data).factors == derivation.factors


@pytest.mark.parametrize("expression,match", [
    ("x", "unknown expression kind None"), ({}, "unknown expression kind None"),
    ({"kind": "mono"}, "expected an exponents mapping"), ({"kind": "min", "terms": []}, "nonempty list of terms"),
    ({"kind": "min", "terms": ["a"]}, r"terms\[0\]: unknown expression kind"),
], ids=["string", "no kind", "no exponents", "no terms", "bad term"])
def test_a_malformed_factor_expression_is_refused_by_its_field(expression, match):
    derivation = derive_for(_free_gain(Mono.of(a=-1), Mono.of(b=-1)), ADAM)
    data = json.loads(json.dumps(export_rules(derivation, {}, optimizer=ADAM, base_sizes={"a": 4, "b": 8})))
    data["factors"]["gain"]["expression"] = expression
    with pytest.raises(ValueError, match=r"factors\.gain\.expression.*" + match):
        load_rules(data)


def test_a_factor_s_axes_need_their_reference_sizes():
    """A factor-only axis (no rule reads width here) still needs its base size, on export and on load."""
    derivation = derive_for(_free_gain(Mono.of(width=-1), Mono.of(width=-1)), ADAM)
    assert derivation.factors["gain"] == Mono.of(width=1)
    with pytest.raises(ValueError, match=r"base_sizes: missing axes \['width'\]"):
        export_rules(derivation, {}, optimizer=ADAM, base_sizes={})
    data = json.loads(json.dumps(export_rules(derivation, {}, optimizer=ADAM, base_sizes={"width": 32})))
    data["base_sizes"] = {}
    with pytest.raises(ValueError, match=r"base_sizes: missing axes \['width'\]"):
        load_rules(data)


def test_a_dropped_loss_invariant_parameter_exports_a_zero_init_not_an_unreached_one():
    """A zero-init parameter the loss ignores is dropped from the derived graph (`unstepped_graph`) but reached: its
    status is "unstepped" and its absent init a zero one, unlike an unreached parameter's."""
    graph = Graph()
    copies, features, channel = graph.dim("copies", width=1), graph.dim("features"), graph.dim("channel")
    vectors = graph.input("vectors", (copies, features, channel), encoding="dense")
    scores = graph.contract(vectors, vectors, over=channel, name="scores")
    graph.loss(graph.softmax(graph.bias(scores, "score_shift", dims=(features,), param_name="shift"), "p"),
               CROSS_ENTROPY)
    derivation = derive_for(graph, ADAM)
    assert "shift" in derivation.unstepped and "shift" not in derivation.unreached | derivation.graph.params.keys()
    rules = parameterize(derivation, ADAM)
    assert rules["shift"].status is Status.UNSTEPPED
    data = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})))
    assert data["parameters"]["shift"]["status"] == "unstepped"
    assert data["parameters"]["shift"]["entries"]["init_std"]["status"] == "zero_init"
    assert load_rules(data).rules["shift"].status is Status.UNSTEPPED


def test_derive_for_prunes_the_graph_once(monkeypatch):
    """`derive_for` computes `unstepped_graph` once and derives on it (no second copy of a pruned graph)."""
    from tensor_engine import solve
    calls = []
    original = solve.unstepped_graph
    monkeypatch.setattr(solve, "unstepped_graph", lambda *args: calls.append(args) or original(*args))
    graph = Graph()
    copies, features, channel = graph.dim("copies", width=1), graph.dim("features"), graph.dim("channel")
    vectors = graph.input("vectors", (copies, features, channel), encoding="dense")
    scores = graph.contract(vectors, vectors, over=channel, name="scores")
    graph.loss(graph.softmax(graph.bias(scores, "score_shift", dims=(features,), param_name="shift"), "p"),
               CROSS_ENTROPY)
    assert "shift" in derive_for(graph, ADAM).unstepped
    assert [args[0] is graph for args in calls] == [True]


@pytest.mark.parametrize("optimizer,training,field,expected", [
    (ADAM, TrainingScale(corrector_status="computed"), "corrector_status", "computed"),
    (ADAM, TrainingScale(), "offset_certificate_status", "unchecked"),
    (ADAM, TrainingScale(), "augmented_state", "integrated Ornstein-Uhlenbeck first moment"),
    (LION, TrainingScale(stationary_response="skewed", skew_batch_regime="sqrt_duration", innovations=None),
     "biased_drift", "finite skew-induced stationary drift"),
    (Chain(Elementwise(memory_class="fixed")),
     TrainingScale(axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)), mean_noise_ratio=1, innovations=None),
     "response_source", "transform_declared"),
    (Chain(Elementwise(memory_class="fixed")),
     TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)),
                   mean_noise_ratio=1),
     "response_source", "derived"),
    (Chain(Elementwise(memory_class="fixed")),      # no joint drift and diffusion scaling: not called derived
     TrainingScale(axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)), mean_noise_ratio=1),
     "response_source", "transform_declared"),
    (Chain(Elementwise(memory_class="fixed")),
     TrainingScale(axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)), mean_noise_ratio=1),
     "offset_certificate_status", "passed"),
    (Chain(Elementwise(memory_class="fixed")),
     TrainingScale(axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)), mean_noise_ratio=1, innovations=None),
     "offset_certificate_status", "unchecked"),
    (LION, TrainingScale(axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)), mean_noise_ratio=1),
     "response_source", "underived"),
    (Chain(Elementwise(memory_class="fixed")),
     TrainingScale(axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)), mean_noise_ratio=1,
                   innovations="sign_symmetric"),
     "response_source", "transform_declared"),
    (Chain(Elementwise(memory_class="fixed")),
     TrainingScale(axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)), mean_noise_ratio=1,
                   innovations="sign_symmetric"),
     "offset_certificate_status", "passed"),
])
def test_training_diagnostics_reach_public_rule_and_export(optimizer, training, field, expected):
    derivation = derive_for(mlp(biases=False), optimizer)
    rules = parameterize(derivation, optimizer, training=training)
    rule = rules["W_h1"]
    value = getattr(rule, field)
    assert (value.value if field.endswith("status") else value) == expected
    data = export_rules(derivation, rules, optimizer=optimizer, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    assert data["parameters"]["W_h1"]["diagnostics"][field] == expected
    loaded = load_rules(json.loads(json.dumps(data)))
    assert getattr(loaded.rules["W_h1"], field) == value


def test_innovation_laws_reach_the_exported_assumptions():
    optimizer = Chain(Elementwise(memory_class="fixed"))
    ranges = (("batch", 8, 8), ("tokens", 1024, 1024))
    derivation = derive_for(mlp(biases=False), optimizer)
    exported = {}
    for law in (None, "sign_symmetric", "gaussian"):
        training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=ranges, mean_noise_ratio=1, innovations=law)
        rules = parameterize(derivation, optimizer, training=training)
        data = export_rules(derivation, rules, optimizer=optimizer, training=training,
                            base_sizes={"width": 32, "batch": 8, "tokens": 1024})
        loaded = load_rules(json.loads(json.dumps(data)))
        assert loaded.rules["W_h1"].assumes == rules["W_h1"].assumes
        exported[law] = data["parameters"]["W_h1"]
    names = {law: {item["name"] for item in entry["rests_on"]} for law, entry in exported.items()}
    stated_law = {"centred fixed-memory response law", "centred response with nonzero susceptibility"}
    assert stated_law | {"fixed-memory offset condition"} <= names[None]
    offset_law = {"independent sign-symmetric innovations", "Gaussian response not derived"}
    assert not names[None] & offset_law
    assert stated_law | offset_law <= names["sign_symmetric"]
    assert not names["sign_symmetric"] & {"fixed-memory offset condition", "iid Gaussian innovations, frozen parameter"}
    assert {"iid Gaussian innovations, frozen parameter", "independent sign-symmetric innovations"} <= names["gaussian"]
    assert not names["gaussian"] & (stated_law | {"fixed-memory offset condition", "Gaussian response not derived"})
    # the values agree; each scheduled coefficient's value part names its law's assumptions (`verification.Reads`)
    def without_value_parts(entries):
        return {coefficient: {key: item for key, item in entry.items() if key != "value"}
                for coefficient, entry in entries.items()}
    rendered = {law: without_value_parts(parameter["entries"]) for law, parameter in exported.items()}
    assert rendered["gaussian"] == rendered["sign_symmetric"] == rendered[None]
    assert all(offset_law <= set(exported["sign_symmetric"]["entries"][c]["value"]["stated"])
               for c in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"))


def _exported_rests_on(optimizer, law):
    derivation = derive_for(mlp(biases=False), optimizer)
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 8, 8), ("tokens", 1024, 1024)),
                             mean_noise_ratio=1, innovations=law)
    rules = parameterize(derivation, optimizer, training=training)
    data = export_rules(derivation, rules, optimizer=optimizer, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    assert load_rules(json.loads(json.dumps(data))).rules["W_h1"].assumes == rules["W_h1"].assumes
    return data["parameters"]["W_h1"]["rests_on"]


def test_innovations_leave_unclaimed_rules_unstated_in_the_export():
    """The quintic's fixed-memory rule is unclaimed under any law (not monotone), so the law adds nothing."""
    assert _exported_rests_on(MUON, None) == _exported_rests_on(MUON, "gaussian")


def test_a_readout_certificate_needs_the_declared_gaussian_law_in_the_export():
    """Fixed Lion derives only under the declared Gaussian law; with none, its rule stays unclaimed."""
    names = {law: {item["name"] for item in _exported_rests_on(LION, law)} for law in (None, "gaussian")}
    certificate = {"sign monotone", "sign susceptibility closed form", "nondegenerate Gaussian innovations"}
    assert certificate <= names["gaussian"]
    assert not certificate & names[None]


def test_slow_memory_adam_export_cites_the_frozen_response_claims_only_under_the_default_law():
    names = {law: {item["name"] for item in _exported_rests_on(ADAM, law)}
             for law in (None, "sign_symmetric", "gaussian")}
    cited = "iid Gaussian innovations, frozen parameter"
    assert cited in names["gaussian"] and not names[None] & {cited} and not names["sign_symmetric"] & {cited}
    assert {"slow-memory OU limit"} <= names["gaussian"] and names[None] == names["sign_symmetric"]


def test_undetermined_skew_coefficients_survive_public_export():
    training = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration",
                             innovations=None)
    optimizer = Chain(Elementwise(memory_class="fixed"))
    derivation = derive_for(mlp(biases=False), optimizer)
    rules = parameterize(derivation, optimizer, training=training)
    rule = rules["W_h1"]
    assert isinstance(rule.lr, Undetermined)
    assert isinstance(rule.eps, Undetermined)
    assert isinstance(rule.weight_decay, Undetermined)
    data = export_rules(derivation, rules, optimizer=optimizer, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    assert data["parameters"]["W_h1"]["entries"]["lr"] == {
        "status": "undetermined",
        "reason": "skewed response below sqrt(duration) has no scalar transfer rule",
        "depends_on": [],
        "moves": [],
        "level": "undetermined",
        "value": {k: list(getattr(rule.verification["lr"].value, k)) for k in PART},
        "conformance": [],
    }
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules["W_h1"].lr == rule.lr
    data["parameters"]["W_h1"]["entries"]["lr"]["reason"] = ""
    with pytest.raises(ValueError, match="W_h1.lr: undetermined reason must be a nonempty string"):
        load_rules(data)
    with pytest.raises(DerivationError, match="W_h1: lr is undetermined:.*no scalar transfer rule"):
        param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, rules,
                     {"width": 1, "batch": 1, "tokens": 1}, 1.0, base_betas=(0.9, 0.99), stock=True)


@pytest.mark.parametrize("optimizer,training,reason", [
    (ADAM, TrainingScale(epsilon_response="undetermined"),
     "J/sqrt(Gamma) response ratio is not fixed"),
    (Chain(Elementwise(memory_class="fixed")), TrainingScale(stationary_response="undetermined"),
     "transform adam fixed-beta stationary response is explicitly undetermined"),
])
def test_other_undetermined_regimes_survive_public_export(optimizer, training, reason):
    derivation = derive_for(mlp(biases=False), optimizer)
    rules = parameterize(derivation, optimizer, training=training)
    assert rules["W_h1"].lr == Undetermined(reason)
    data = export_rules(derivation, rules, optimizer=optimizer, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    assert data["parameters"]["W_h1"]["entries"]["lr"]["reason"] == reason
    assert load_rules(json.loads(json.dumps(data))).rules["W_h1"].lr == Undetermined(reason)


@pytest.mark.parametrize("optimizer", [LION, ADAM, MUON])
def test_fixed_beta_assumption_reaches_rules_export(optimizer):
    graph = mlp(zero_bias=False)
    graph.freeze("W_in", "b_in")
    mixed = optimizer == MUON
    if mixed:
        optimizer = Assignment([(is_vector, ADAM, None), (is_matrix, MUON, None)], "mixed")
    derivation = derive_for(graph, optimizer)
    training = TrainingScale()
    rules = parameterize(derivation, optimizer, training=training)
    data = export_rules(derivation, rules, optimizer=optimizer, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules == rules
    for name, rule in rules.items():
        assert data["parameters"][name]["rests_on"] == [_stated(item) for item in rule.assumes]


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
    assert data["schema_version"] == SCHEMA_VERSION == 35     # pinned: a format change bumps both
    assert data["provenance"]["computed"] is False
    assert "derivation_rests_on" in data
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules == rules
    assert loaded.base_sizes == traced.bases
    _check_rests_on(loaded, derivation, rules)
    assert any(item.consequence or item.special_cases for item in loaded.derivation_rests_on)    # links kept


def test_a_unit_gauge_s_json_round_trips_its_rules_and_base_gains():
    """A unit gauge's stepped rules rest on `UNIT_BASE_RATIOS`, and its JSON keeps each use's base gain, as `GraphModel`
    with ``unit`` executes it (a tied lookup's 1, its head's 1/sqrt(d)); a muP rendering's keeps none."""
    traced = trace(lambda width: GPT(width, n_layer=1, tied=True), lambda m: (torch.randint(0, 64, (2, 8)),),
                   (16, 32), {"idx": "BT"})
    derivation = derive(traced.graph)
    rules = parameterize(derivation, ADAM, UnitInit())
    assert all((UNIT_BASE_RATIOS in rule.assumes) == (rule.lr is not None) for rule in rules.values())
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes=traced.bases, gauge=UnitInit(),
                        base_dims=traced.base_sizes)
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules == rules
    assert {name: rule.verification for name, rule in loaded.rules.items()} == {
        name: rule.verification for name, rule in rules.items()}
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    engine = GraphModel(traced.graph, derivation, rules,
                        Shape(base, {"width": 1.0}, {stream: 1 for stream in blocks(traced.graph)}), unit=True)
    assert loaded.base_gains == {op.output.name: gain for op, gain in engine.base_multiplier.items()}
    assert {loaded.base_gains["wte.weight"], loaded.base_gains["lm_head"]} == {1.0, 16 ** -0.5}
    mup = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes=traced.bases)
    assert mup["base_gains"] == {} and load_rules(json.loads(json.dumps(mup))).base_gains == {}
    with pytest.raises(ValueError, match="base_dims"):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes=traced.bases, gauge=UnitInit())
    name = next(iter(data["parameters"]))
    parameter = data["parameters"][name]
    bad_unit = {**data, "parameters": {**data["parameters"], name: {**parameter, "unit": 1}}}
    with pytest.raises(ValueError, match=r"\.unit: expected a bool"):
        load_rules(bad_unit)
    multiplier = parameter["entries"]["multiplier"]
    assert multiplier["level"] == "stated"
    multiplier["level"] = "proved"
    with pytest.raises(ValueError, match=r"\.verification: expected level"):
        load_rules(data)
    multiplier["level"] = "stated"
    data["base_gains"] = {}
    with pytest.raises(ValueError, match="base_gains"):
        load_rules(data)


def test_statuses_required_sizes_and_version():
    graph = _hand_graph()
    graph.freeze("in")
    derivation = derive(graph)
    rules = parameterize(derivation, ADAM)
    with pytest.raises(ValueError, match="base_sizes.*width"):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes={})
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
    entries = data["parameters"]["in"]["entries"]
    assert entries["lr"] == {"status": "not_applicable", "depends_on": [], "moves": []}
    assert entries["init_std"]["status"] == "exponent"
    assert "base_value" not in str(data)
    data["schema_version"] = 1
    with pytest.raises(ValueError, match="schema version"):
        load_rules(data)


def test_stated_evidence_and_decided_obligations_round_trip(monkeypatch):
    from tensor_engine.assumptions import CHECKS

    monkeypatch.setitem(CHECKS, "conformance", (DECAY_EQUILIBRIUM.name,))
    checked = replace(DECAY_EQUILIBRIUM, check="conformance")
    assert checked.rung.value == "checkable"
    decided = DataLaw(tokens=(0.5, 0.5), targets=(0.25, 0.75)).statements()[0]
    assert _stated(decided) == {"name": decided.name, "statement": decided.statement, "consequence": [],
                                "special_cases": [], "references": [], "check": "",
                                "irreducible": {"owner": "DataLaw", "values": {"tokens": (0.5, 0.5),
                                                                               "targets": (0.25, 0.75)}}}
    for item in (replace(DECAY_EQUILIBRIUM, references=("a", "b")), checked, decided, DECAY_EQUILIBRIUM):
        assert _load_stated(json.loads(json.dumps(_stated(item))), "test") == item
    law = _stated(decided)
    for wrong in ({**law, "irreducible": {"owner": "DataLaw", "values": {"tokens": [0.5, 0.5]}}},   # one field
                  {**law, "irreducible": {"owner": "Assumptions", "values": law["irreducible"]["values"]}},
                  {**law, "irreducible": "DataLaw"},
                  {**_stated(DECAY_EQUILIBRIUM), "irreducible": law["irreducible"]}):          # not declared
        with pytest.raises(ValueError, match="irreducible"):
            _load_stated(json.loads(json.dumps(wrong)), "test")
    for values in ({"tokens": [0.5, 0.5], "targets": [0.5]}, {"tokens": [0.5, 0.5], "targets": []}):
        with pytest.raises(ValueError, match="probability vector"):    # the recorded input is re-validated
            _load_stated({**law, "irreducible": {"owner": "DataLaw", "values": values}}, "test")
    derivation = derive(_hand_graph())
    decided = (Decided("o", Decision.BOUNDED, "a sound bound"), Decided("p", Decision.FAILED, "no bound"))
    derivation = replace(derivation, decided=decided)
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    assert load_rules(json.loads(json.dumps(data))).derivation_decided == decided


def test_malformed_rational_names_coefficient():
    derivation = derive(_hand_graph())
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["parameters"]["out"]["entries"]["lr"]["expression"]["exponents"]["width"] = "bad"
    with pytest.raises(ValueError, match=r"out\.lr\.width: malformed rational"):
        load_rules(data)


def test_structural_roles_round_trip_and_reject_malformed_gate_references():
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
    assert data["parameters"]["in"]["role"] == {
        "key": list(rules["in"].role.role_key), "gates": list(rules["in"].role.gates)}
    assert load_rules(json.loads(json.dumps(data))).rules["in"].role == rules["in"].role
    changed = replace(rules["in"], role=ParamRole(("different",)))
    assert changed != rules["in"]

    malformed = json.loads(json.dumps(data))
    malformed["parameters"]["in"]["role"]["key"] = []
    with pytest.raises(ValueError, match=r"in\.role\.key"):
        load_rules(malformed)
    unknown = json.loads(json.dumps(data))
    unknown["parameters"]["in"]["role"]["gates"] = ["not-a-parameter"]
    with pytest.raises(ValueError, match=r"in\.role\.gates: unknown parameters"):
        load_rules(unknown)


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
            for field in ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"):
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


def test_load_requires_referenced_base_and_nonempty_envelopes():
    derivation = derive(_hand_graph())
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["base_sizes"] = {}
    with pytest.raises(ValueError, match="missing axes.*width"):
        load_rules(data)
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["parameters"]["out"]["entries"]["lr"]["expression"] = {"kind": "min", "terms": []}
    with pytest.raises(ValueError, match="nonempty list of terms"):
        load_rules(data)
    data["parameters"]["out"]["entries"]["lr"]["expression"] = {
        "kind": "min", "terms": [{"kind": "max", "terms": []}]}
    with pytest.raises(ValueError, match=r"terms\[0\]: envelope must contain a nonempty list of terms"):
        load_rules(data)


def test_a_max_of_mins_round_trips():
    """An envelope that is neither a min nor a max of monomials is a max of mins (`exponents.Envelope`)."""
    from tensor_engine.exponents import mono_max, mono_min
    from tensor_engine.rules_data import _decode_expression, _expression
    n, L = Mono.of(width=1), Mono.of(depth=1)
    rule = mono_max([mono_min([n, L]), n * 2 - L])
    assert len(rule.groups) == 2 and _decode_expression(_expression(rule), "rule") == rule


def _readme_mlp() -> Graph:
    """The README's hand-built three-layer graph."""
    graph = Graph()
    d_in, width, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
    hidden = graph.act(graph.linear(graph.input("x", d_in), width, "W_in"), "relu")
    hidden = graph.act(graph.linear(hidden, width, "W_h"), "relu")
    graph.loss(graph.linear(hidden, d_out, "W_out"), CROSS_ENTROPY)
    return graph


EVERY_KNOB = {"assumption:copy_common", "assumption:gradient_scale", "assumption:init_coherent",
              "assumption:propagation", "assumption:structures", "desideratum:non_lazy"}
PROPAGATION, STRUCTURES = "assumption:propagation", "assumption:structures"


def pinned_charges(data: dict, moving: dict, failed: str) -> None:
    """``data``'s provenance (an export of a derivation whose ``failed`` knob's alternative is not derived): every entry
    depends on `EVERY_KNOB` (whose ablations each change the shared existence part); exactly the knobs ``moving`` lists
    by entry change its value or status, and none can say whether ``failed`` does."""
    found = {name: {c: (set(entry["depends_on"]), set(entry["moves"])) for c, entry in block["entries"].items()}
             for name, block in data["parameters"].items()}
    assert found == {name: {c: (EVERY_KNOB, moving.get((name, c), set()) | {f"not computed: {failed}"})
                            for c in COEFFICIENTS} for name in data["parameters"]}
    loaded = load_rules(json.loads(json.dumps(data)))
    assert {name: {c: set(knobs) for c, knobs in by.items()} for name, by in loaded.moves.items()} == {
        name: {c: moves for c, (_, moves) in by.items()} for name, by in found.items()}


def test_the_readme_mlp_s_provenance_is_pinned():
    """The README graph: the copy sum's common part (`copy_common`) and the rest change only what the coefficients rest
    on, `propagation` and `structures` move the eps and the hidden and output steps and output init; W_out's init
    coherence is not derived (`requires`)."""
    d = derive_for(_readme_mlp(), ADAM)
    data = export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes={"width": 32}, include_provenance=True)
    assert set(data["provenance"]["requires"]) == {"assumption:init_coherent:W_out"}
    pinned_charges(data, {
        ("W_in", "eps"): {PROPAGATION, STRUCTURES},
        ("W_h", "lr"): {STRUCTURES}, ("W_h", "eps"): {PROPAGATION, STRUCTURES}, ("W_h", "weight_decay"): {STRUCTURES},
        ("W_out", "init_std"): {PROPAGATION, STRUCTURES}, ("W_out", "lr"): {STRUCTURES},
        ("W_out", "weight_decay"): {STRUCTURES}}, "assumption:init_coherent")


def test_mlp_entry_provenance():
    mlp = _hand_graph()
    mlp_derivation = derive(mlp)
    mlp_data = export_rules(mlp_derivation, parameterize(mlp_derivation, ADAM),
                            optimizer=ADAM, base_sizes={"width": 32}, include_provenance=True)
    mlp_dependencies = {
        name: {coefficient: set(entry["depends_on"])
               for coefficient, entry in parameter["entries"].items()}
        for name, parameter in mlp_data["parameters"].items()
    }
    # every knob here changes the premises the shared existence part names (its own statement, or the claims the solve
    # reads), which every coefficient's verification rests on (no LP narrowing): each rests on every knob; out's
    # init-coherence alternative is not derived cleanly (`requires`), so it is charged to every coefficient as well
    every = {"assumption:copy_common", "assumption:gradient_scale", "assumption:init_coherent",
             "assumption:propagation", "assumption:structures", "assumption:update_alignment", "desideratum:non_lazy"}
    assert mlp_dependencies == {name: dict.fromkeys(COEFFICIENTS, every) for name in ("in", "out")}
    loaded = load_rules(json.loads(json.dumps(mlp_data)))
    assert {name: {coefficient: set(dependencies) for coefficient, dependencies in entries.items()}
            for name, entries in loaded.provenance.items()} == mlp_dependencies
    assert mlp_data["provenance"]["method"] == PROVENANCE_METHOD
    assert mlp_data["provenance"]["stated_items"] == "global (not toggleable)"
    assert any(label.startswith("assumption:init_coherent:")
               for label in mlp_data["provenance"]["requires"])


def test_propagation_shares_are_ablated_individually():
    graph = Graph()
    fixed, width = graph.dim("fixed"), graph.dim("hidden", width=1)
    hidden = graph.linear(graph.input("x", fixed), width, "embed")
    a = graph.linear(hidden, fixed, "a")
    b = graph.linear(hidden, fixed, "b", shared="a")
    graph.loss(graph.add(a, b, "sum"))
    assumptions = Assumptions(propagation=Propagation((("a", Mono()), ("b", None)), None))
    derivation = derive(graph, assumptions)
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM,
                        base_sizes={"width": 32}, include_provenance=True)
    rules = parameterize(derivation, ADAM)
    assert rules["embed"].eps == Mono.of(width=-1)
    assert rules["a"].init_std == Mono.of(width=-1)
    without_a = derive(graph, Assumptions(propagation=Propagation((("b", None),), None)))
    changed = parameterize(without_a, ADAM)
    assert changed["embed"].eps == Mono.of(width="-1/2")
    assert changed["a"].init_std == Mono.of(width="-1/2")
    assert not without_a.issues
    without_b = derive(graph, Assumptions(propagation=Propagation((("a", Mono()),), None)))
    assert parameterize(without_b, ADAM) == rules
    assert not without_b.issues
    assert "assumption:propagation" in data["parameters"]["embed"]["entries"]["eps"]["depends_on"]
    assert "assumption:propagation" in data["parameters"]["a"]["entries"]["init_std"]["depends_on"]


@pytest.mark.parametrize("propagation", [Propagation((("out", Mono.of(width=-1)),), None),
                                         Propagation((), Mono.of(width=-1))])
def test_nonunit_propagation_is_ablated_to_both_values(propagation):
    derivation = derive(_hand_graph(), Assumptions(propagation=propagation))
    rules = parameterize(derivation, ADAM)
    assert (rules["in"].eps, rules["out"].init_std) == (Mono.of(width="-1/2"), Mono.of(width="-1/2"))
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32}, include_provenance=True)
    assert "assumption:propagation" in data["parameters"]["in"]["entries"]["eps"]["depends_on"]
    assert "assumption:propagation" in data["parameters"]["out"]["entries"]["init_std"]["depends_on"]


def test_existing_propagation_share_is_also_flipped():
    graph = _hand_graph()
    baseline = Assumptions(propagation=Propagation((("in", None), ("out", None)), None))
    derivation = derive(graph, baseline)
    rules = parameterize(derivation, ADAM)
    flipped = parameterize(derive(graph, Assumptions(propagation=Propagation((("in", None), ("out", Mono())), None))),
                           ADAM)
    assert (rules["in"].eps, rules["out"].init_std) == (Mono.of(width="-1/2"), Mono.of(width="-1/2"))
    assert (flipped["in"].eps, flipped["out"].init_std) == (Mono.of(width=-1), Mono.of(width=-1))
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32}, include_provenance=True)
    assert "assumption:propagation" in data["parameters"]["in"]["entries"]["eps"]["depends_on"]
    assert "assumption:propagation" in data["parameters"]["out"]["entries"]["init_std"]["depends_on"]


def test_a_derivation_note_does_not_block_provenance():
    """An eps crossover (here `attn_norm`'s fixed eps along seq, over values of their own tokens) is no failure of an
    ablation: none is blocked by it, and the coefficients keep their dependencies."""
    from tensor_engine.model_zoo.models import attention_block
    d = derive_for(attention_block(output="norm", unit=True, own_values=True), ADAM)
    assert d.eps_crossovers()
    data = export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes={"width": 32, "seq": 8},
                        include_provenance=True)
    assert not [why for whys in data["provenance"]["requires"].values() for why in whys
                if FLOORED_DIVISOR in why]
    assert any(entry["depends_on"] for p in data["parameters"].values() for entry in p["entries"].values())


def test_depth_read_structure_override_provenance():
    graph = Graph()
    width = graph.dim("hidden", width=1)
    stack = graph.depth_stack(graph.input("x", width), "stack", depth=Mono.of(depth=1))
    graph.loss(graph.depth_read(stack, "read"), CROSS_ENTROPY)
    assumptions = Assumptions(update_alignment=Structure.INDEPENDENT,
                              structures=(("read", Structure.ALIGNED),))
    derivation = derive(graph, assumptions, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    assert rules["read"].lr == Mono.of(width=-1)
    assert rules["read"].weight_decay == Mono.of(width=1)
    data = export_rules(derivation, rules, optimizer=ADAM,
                        base_sizes={"width": 32, "depth": 4}, include_provenance=True)
    # the override moves lr and decay; every knob changing the shared premises reaches them too
    assert "assumption:structures" in data["parameters"]["read"]["entries"]["lr"]["depends_on"]
    assert "assumption:structures" in data["parameters"]["read"]["entries"]["weight_decay"]["depends_on"]


def test_a_derive_for_derivation_ablates_each_parameters_structure_not_the_unread_fallback():
    """`derive_for` gives every parameter its structure: the fallback is unread, so it is not ablated, and each
    parameter's ablations are the other structures (no removal, which would read the fallback)."""
    graph = _hand_graph()
    derivation = derive_for(graph, MUON)
    structures = dict(derivation.assumptions.structures)
    assert set(structures) == set(graph.params)
    labels = [label for label, _ in _ablations(derivation)]
    assert not [label for label in labels if label.startswith("assumption:update_alignment:")]
    for name, structure in structures.items():
        assert {label for label in labels if label.startswith(f"assumption:structures:{name}:")} == {
            f"assumption:structures:{name}:{s}" for s in (*Structure, *BETAS) if s != structure}


@pytest.mark.parametrize("cap", [(), (("hidden", Mono()),), (("hidden", Mono.of(width=1)),)])
def test_update_rank_collection_provenance(cap):
    graph = Graph()
    fixed, width = graph.dim("fixed"), graph.dim("hidden", width=1)
    x = graph.linear(graph.input("x", fixed), width, "in")
    hidden = graph.linear(x, width, "hidden")
    graph.loss(graph.linear(hidden, fixed, "out"))
    derivation = derive(graph, Assumptions(update_alignment=Structure.FLAT, update_ranks=cap))
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM,
                        base_sizes={"width": 32}, include_provenance=True)
    for coefficient in ("lr", "weight_decay"):
        assert "assumption:update_ranks" in data["parameters"]["hidden"]["entries"][coefficient]["depends_on"]


def test_declared_sinkhorn_iteration_growth_is_ablated_to_the_fixed_count():
    from tensor_engine.primitives.hyper_residual import conformance_graph
    graph = conformance_graph(eps=1e-6)
    labels = lambda a: [label for label, _ in _ablations(derive(graph, a))]        # noqa: E731
    assert "assumption:sinkhorn_defect_decay:remove" not in labels(Assumptions())
    declared = Assumptions(sinkhorn_defect_decay=Mono.of(width="1/2"))
    ablated = dict(_ablations(derive(graph, declared)))["assumption:sinkhorn_defect_decay:remove"]
    assert ablated.sinkhorn_defect_decay == Mono()


def test_a_derived_overlap_is_ablated_to_the_coherent_end():
    """Each derived `Assumptions.across_overlaps` entry is toggled off: the average then reads the values' scale (a
    vocabulary growing like the width, so the overlap read falls below it)."""
    from tensor_engine.model_zoo.models import attention_block
    vocab = Mono.of(width=1)
    derivation = derive(attention_block(vocab=vocab), Assumptions(value_independence="1"))
    assert derivation.assumptions.across_overlaps == (("attn", Mono.of(width="-1/2")),)
    ablations = {label: a for label, a in _ablations(derivation) if label.startswith("assumption:across_overlaps")}
    assert set(ablations) == {"assumption:across_overlaps:attn"}
    ablated = derive(derivation.graph, ablations["assumption:across_overlaps:attn"])
    assert ablated.forward["attn"] == ablated.forward["W_v"]
    assert ablated.forward["attn"] != derivation.forward["attn"]


def test_an_overlap_override_is_one_member_ablated_to_the_coherent_end():
    """A user's `Assumptions.across_overlaps` entry replaces the derived one for its average: one ablation, its
    alternative the coherent end (no entry), which provenance exports as needing that end's issue."""
    from tensor_engine.model_zoo.models import attention_block
    override = Assumptions(across_overlaps=(("attn", Mono.of(width="-1/4")),))
    derivation = derive(attention_block(), override)
    ablations = [(label, a) for label, a in _ablations(derivation) if label.startswith("assumption:across_overlaps")]
    assert [(label, a.across_overlaps) for label, a in ablations] == [("assumption:across_overlaps:attn", ())]
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM,
                        base_sizes={"width": 32, "seq": 8}, include_provenance=True)
    (issue,) = data["provenance"]["requires"]["assumption:across_overlaps:attn"]
    assert issue.startswith("attn: attend reads probs and W_v across its growing count through 'tokens' only")


def test_depth_tie_does_not_ablate_the_derived_grown_map_coherence(monkeypatch):
    # only the tie and the grown map align depth sums
    patch_depth_coherence(monkeypatch, shared="independent", local="independent")
    graph = Graph()
    width = graph.dim("hidden", width=1)
    hidden = graph.stream(graph.input("x", width), "stream", depth=Mono.of(depth=1))
    branch = graph.linear(hidden, width, "block")
    graph.loss(graph.residual(hidden, branch, "res", scale=None), CROSS_ENTROPY)
    assumptions = Assumptions(depth_tied=("res",))
    derivation = derive(graph, assumptions, init_independent_of=("depth",))
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM,
                        base_sizes={"width": 32, "depth": 4}, include_provenance=True)
    dependencies = {coefficient: set(entry["depends_on"])
                    for coefficient, entry in data["parameters"]["block"]["entries"].items()}
    # No coefficient lists the grown-map assumption in `depends_on` (derived and Stated, not an `Assumptions` field):
    # eps carries it in `derivation_rests_on` only. It rests on the tie, as every coefficient does: untying changes the
    # premises the shared existence part names.
    assert "assumption:depth_tied" in dependencies["eps"]
    assert not any(GROWN_MAP_NEAR_IDENTITY.name in labels for labels in dependencies.values())
    assert data["parameters"]["block"]["entries"]["eps"]["expression"]["exponents"] == {"depth": "-1"}
    assert GROWN_MAP_NEAR_IDENTITY.name in {item["name"] for item in data["derivation_rests_on"]}


def test_export_preserves_rendering_options_and_validates_rules():
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM, decay_radius="init")
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32},
                        decay_radius="init", include_provenance=True)
    assert "assumption:propagation" in data["parameters"]["out"]["entries"]["weight_decay"]["depends_on"]
    with pytest.raises(ValueError, match="rendering options"):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32}, gauge=UnitInit())


def test_failed_ablation_diagnostic_round_trip(monkeypatch):
    graph = _hand_graph()
    derivation = derive(graph)

    rederive, calls = rules_data._rederive, []

    def impossible(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:         # the baseline's own re-derivation, which the alternatives are compared with
            return rederive(*args, **kwargs)
        raise DerivationError("impossible alternative")

    monkeypatch.setattr("tensor_engine.rules_data._rederive", impossible)
    data = export_rules(derivation, parameterize(derivation, ADAM),
                        optimizer=ADAM, base_sizes={"width": 32},
                        include_provenance=True)
    diagnostic = next(iter(data["provenance"]["requires"].values()))
    assert diagnostic == ["solver failure: impossible alternative"]
    assert all(messages == diagnostic for messages in data["provenance"]["requires"].values())
    # every refused alternative's knob is charged to every exported entry, with a value or not
    knobs = {":".join(label.split(":")[:2]) for label in data["provenance"]["requires"]}
    entries = [entry for parameter in data["parameters"].values() for entry in parameter["entries"].values()]
    assert knobs and all(set(entry["depends_on"]) == knobs for entry in entries)
    # whether it moves them is not known: each lists the knob as not computed, none reads []
    assert all(set(entry["moves"]) == {f"not computed: {knob}" for knob in knobs} for entry in entries)
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.moves == {name: {c: tuple(entry["moves"]) for c, entry in p["entries"].items()}
                            for name, p in data["parameters"].items()}
    assert loaded.provenance_computed is True
    assert loaded.provenance_requires == {label: tuple(messages)
                                          for label, messages in data["provenance"]["requires"].items()}


def test_default_export_does_not_derive_again(monkeypatch):
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _rederive(*args, **kwargs)

    monkeypatch.setattr("tensor_engine.rules_data._rederive", counted)
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
    assert calls == 0
    assert data["provenance"]["computed"] is False
    assert not [why for whys in data["provenance"]["requires"].values() for why in whys
                if FLOORED_DIVISOR in why]


@pytest.mark.parametrize("error", [ValueError("implementation bug"), CertificateValidationError("bad certificate")])
def test_provenance_propagates_unexpected_derivation_errors(monkeypatch, error):
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr("tensor_engine.rules_data._rederive", broken)
    with pytest.raises(type(error), match=str(error)):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32},
                     include_provenance=True)


def _one_ablation(monkeypatch, d, label) -> list:
    """`rules_data._ablations` restricted to ``label``, one of ``d``'s; returns the alternatives `_provenance`
    re-derives (after its first, the baseline's own re-derivation)."""
    every = rules_data._ablations
    assert label in dict(every(d))
    monkeypatch.setattr(rules_data, "_ablations", lambda x: [(k, a) for k, a in every(x) if k == label])
    derived, rederive = [], rules_data._rederive
    monkeypatch.setattr(rules_data, "_rederive", lambda *args, **kwargs: derived.append(rederive(*args, **kwargs))
                        or derived[-1])
    return derived


def test_an_issue_the_derivation_already_has_fails_no_alternative(monkeypatch):
    """two_stage_stack's derivation holds merge's init (an issue every alternative inherits): a knob whose alternative
    changes nothing it exports and adds no diagnostic of its own is charged to no coefficient."""
    label = "assumption:activation_alignment:independent"
    d = derive_for(two_stage_stack(), ADAM)
    derived = _one_ablation(monkeypatch, d, label)
    charges = rules_data._provenance(d, parameterize(d, ADAM), ADAM, MULTIPLIER_FREE, None, "update", None)
    found, requires = charges.depends_on, charges.requires
    (ablated,) = derived[1:]
    assert _diagnostics(ablated) and set(_diagnostics(ablated)) <= set(_diagnostics(d))     # inherited, and only that
    assert label not in requires and not any(labels for entries in found.values() for labels in entries.values())


def test_a_knob_changing_an_entry_s_status_is_charged_where_no_value_moves(monkeypatch):
    """Deriving merge's built share (`propagation:merge:None`) frees its init from the per-axis product kept, which
    qualified merge's coefficients (`Rule.qualified_by`): its lr, eps and decay keep their values but no longer their
    premise, so they rest on the knob."""
    d = derive_for(two_stage_stack(), ADAM)
    rules = parameterize(d, ADAM)
    derived = _one_ablation(monkeypatch, d, "assumption:propagation:merge:None")
    found = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None).depends_on
    (changed,) = (parameterize(ablated, ADAM)["merge"] for ablated in derived[1:])
    assert rules["merge"].qualified_by and not changed.qualified_by
    assert all(getattr(changed, c) == getattr(rules["merge"], c) for c in ("lr", "eps", "weight_decay"))
    assert all("assumption:propagation" in found["merge"][c] for c in ("multiplier", "lr", "eps", "weight_decay"))


def test_a_knob_changing_only_what_coefficients_rest_on_is_charged(monkeypatch):
    """`copy_common` of `in`: no value moves, but the alternative states a premise more (the copy sum's common part),
    which every coefficient's verification rests on (the shared existence part): every coefficient rests on the
    knob."""
    d = derive(_hand_graph())
    rules = parameterize(d, ADAM)
    derived = _one_ablation(monkeypatch, d, "assumption:copy_common:in")
    charges = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None)
    found, requires = charges.depends_on, charges.requires
    (changed,) = (parameterize(ablated, ADAM) for ablated in derived[1:])
    assert not requires and all(getattr(changed[n], c) == getattr(rule, c) for n, rule in rules.items()
                                for c in COEFFICIENTS)
    assert all("assumption:copy_common" in found[n][c] for n in rules for c in COEFFICIENTS)


def test_a_knob_changing_a_rule_s_refusals_is_charged_to_its_coefficients(monkeypatch):
    """A rule's exported block (here its refusals, planted on the alternative's `out`) reaches every coefficient of that
    rule, and no other rule's: `structures:in:flat` otherwise changes nothing exported."""
    d = derive(_hand_graph())
    rules = parameterize(d, ADAM)
    _one_ablation(monkeypatch, d, "assumption:structures:in:flat")
    calls, real = [], rules_data._parameterize

    def refusing(derivation, *args, **kwargs):
        rendered = real(derivation, *args, **kwargs)
        calls.append(derivation)
        if len(calls) > 1:              # an alternative, not the baseline's own re-derivation
            rendered["out"] = replace(rendered["out"], refused=("planted",))
        return rendered
    monkeypatch.setattr(rules_data, "_parameterize", refusing)
    found = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None).depends_on
    assert all("assumption:structures" in found["out"][c] for c in COEFFICIENTS)
    assert not any(found["in"].values())


def _planted_documents(monkeypatch, at: int, change) -> None:
    """`rules_data._document`'s ``at``-th call (1: the derivation's own, 2: the baseline re-derived as the alternatives
    are, 3 on: the alternatives) changed by ``change``."""
    real, calls = rules_data._document, []

    def planted(*args, **kwargs):
        found = real(*args, **kwargs)
        calls.append(None)
        if len(calls) == at:
            change(found)
        return found
    monkeypatch.setattr(rules_data, "_document", planted)


def test_a_baseline_exporting_otherwise_leaves_the_coefficients_it_differs_on_not_computed(monkeypatch):
    """Planted: the baseline re-derived as the alternatives are exports `out`'s lr otherwise than the derivation does,
    so no alternative is measured against the derivation there: out's lr reads not computed, with why; the rest are
    charged as usual."""
    d = derive(_hand_graph())
    rules = parameterize(d, ADAM)
    _one_ablation(monkeypatch, d, "assumption:copy_common:in")
    _planted_documents(monkeypatch, 2, lambda doc: doc["parameters"]["out"]["entries"]["lr"].update(level="planted"))
    charges = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None)
    found, requires = charges.depends_on, charges.requires
    (why,) = found["out"]["lr"]
    assert why.startswith("not computed") and requires["baseline"] == [why] and charges.moves["out"]["lr"] == (why,)
    assert all(found[n][c] == ("assumption:copy_common",) for n in rules for c in COEFFICIENTS
               if (n, c) != ("out", "lr"))


@cache
def _attention_document():
    d = derive_for(attention_block(), ADAM)
    rules = parameterize(d, ADAM)
    return rules, rules_data._document(d, rules, ADAM, {name: rule.contract for name, rule in rules.items()})


def _compared(compare, change):
    """``compare`` (`rules_data._moved` or `_changed`) of attention_block's document and it changed by ``change``."""
    original = _attention_document()[1]
    changed = deepcopy(original)
    change(changed)
    return compare(original, changed)


def test_what_each_change_of_the_exported_document_charges():
    """`rules_data._moved` on attention_block's document (it derives a factor, `scores`): no change charges nothing; an
    entry (its status too), that entry; a rule's block, every entry of the rule; a factor, that factor; the
    shared existence part, every entry and factor."""
    rules = _attention_document()[0]

    def moved(change):
        return _compared(rules_data._moved, change)
    assert moved(lambda doc: None) == (set(), set())
    assert moved(lambda doc: doc["parameters"]["W_q"]["entries"]["lr"].update(level="planted")) == (
        {("W_q", "lr")}, set())
    assert moved(lambda doc: doc["parameters"]["W_q"]["entries"]["eps"].update(status="planted")) == (
        {("W_q", "eps")}, set())
    assert moved(lambda doc: doc["parameters"]["W_q"].update(refused=["planted"])) == (
        {("W_q", c) for c in COEFFICIENTS}, set())
    assert moved(lambda doc: doc["factors"]["scores"].update(expression="planted")) == (set(), {"scores"})
    everything = ({(name, c) for name in rules for c in COEFFICIENTS}, {"scores"})
    assert moved(lambda doc: doc["exists"].update(stated=[])) == everything
    assert moved(lambda doc: doc["parameters"].pop("W_q")) == everything
    assert moved(lambda doc: doc["factors"].update(planted=doc["factors"]["scores"])) == everything


PAST_EPS = {"fields": ["eps"], "tensor": "planted", "axis": "width", "side": "past", "at": 2.0,
            "branch": "eps-free", "limit": None, "orders": {}, "premise": [], "tail": None, "text": "planted"}
READING = {"reading": "planted", "holds": [], "weight_decay": {"undetermined": "planted"}}


def test_what_each_change_of_the_exported_document_moves():
    """`rules_data._changed`: an entry's own value or status (`VALUE_FIELDS`), its rule's status or refusals
    (`BLOCK_STATUS`: every entry of the rule), a qualified entry's premises, a factor's expression or premises, or the
    entry's absence; its verification, the rest of its rule's block and the shared existence part move nothing."""
    every_w_q = ({("W_q", c) for c in COEFFICIENTS}, set())

    def changed(change):
        return _compared(rules_data._changed, change)

    def entry(doc):
        return doc["parameters"]["W_q"]["entries"]["lr"]
    assert changed(lambda doc: None) == (set(), set())
    assert changed(lambda doc: entry(doc).update(expression="planted")) == ({("W_q", "lr")}, set())
    assert changed(lambda doc: entry(doc).update(status="planted")) == ({("W_q", "lr")}, set())
    assert changed(lambda doc: entry(doc).update(reason="planted")) == ({("W_q", "lr")}, set())
    assert changed(lambda doc: entry(doc).update(level="planted", depends_on=["planted"])) == (set(), set())
    assert changed(lambda doc: doc["parameters"]["W_q"].update(refused=["planted"])) == every_w_q
    assert changed(lambda doc: doc["parameters"]["W_q"].update(status="planted")) == every_w_q
    assert changed(lambda doc: doc["parameters"]["W_q"].update(stock="planted")) == (set(), set())
    assert changed(lambda doc: doc["exists"].update(stated=[])) == (set(), set())
    assert changed(lambda doc: doc["factors"]["scores"].update(expression="planted")) == (set(), {"scores"})
    assert changed(lambda doc: doc["factors"]["scores"].update(premises=["planted"])) == (set(), {"scores"})
    assert changed(lambda doc: doc["factors"]["scores"].update(level="planted")) == (set(), set())
    assert changed(lambda doc: doc["parameters"].pop("W_q")) == every_w_q
    assert changed(lambda doc: doc["factors"].pop("scores")) == (set(), {"scores"})
    # the crossovers and decay readings an entry reads: each naming its fields, past ones naming none every entry's
    assert changed(lambda doc: doc["parameters"]["W_q"].update(past_crossover=[PAST_EPS])) == ({("W_q", "eps")}, set())
    unnamed = {**PAST_EPS, "fields": []}
    assert changed(lambda doc: doc["parameters"]["W_q"].update(past_crossover=[unnamed])) == every_w_q
    assert changed(lambda doc: doc["parameters"]["W_q"].update(lr_crossovers=["planted"])) == ({("W_q", "lr")}, set())
    assert changed(lambda doc: doc["parameters"]["W_q"].update(decay_readings=[READING])) == (
        {("W_q", "weight_decay")}, set())
    assert changed(lambda doc: doc["parameters"]["W_q"].update(decay_reading="planted")) == (
        {("W_q", "weight_decay")}, set())


@pytest.mark.parametrize("change, moved", [
    (lambda block: block.update(lr_crossovers=["planted"]), "lr"),
    (lambda block: block.update(past_crossover=[PAST_EPS]), "eps"),
    (lambda block: block.update(decay_readings=[READING]), "weight_decay"),
    (lambda block: block.update(decay_readings=[{**READING, "holds": [{"planted": "crossover"}]}]), "weight_decay")],
    ids=["lr_crossovers", "past_crossover", "decay_readings", "decay_reading_holds"])
def test_a_knob_changing_only_a_crossover_moves_the_entry_reading_it(monkeypatch, change, moved):
    """Planted: `copy_common:in`'s alternative (which moves no value) exports `out` with one crossover or decay reading
    changed: the entry reading it moves by the knob, no other does."""
    d = derive(_hand_graph())
    rules = parameterize(d, ADAM)
    _one_ablation(monkeypatch, d, "assumption:copy_common:in")
    _planted_documents(monkeypatch, 3, lambda doc: change(doc["parameters"]["out"]))
    charges = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None)
    assert {(n, c): labels for n, by in charges.moves.items() for c, labels in by.items() if labels} == {
        ("out", moved): ("assumption:copy_common",)}


def test_a_qualified_entry_s_premises_moving_moves_it():
    """A qualified entry (planted on W_q's lr) moves when its rule's premises change at the same status and expression;
    the rule's unqualified entries do not."""
    original = deepcopy(_attention_document()[1])
    original["parameters"]["W_q"]["entries"]["lr"].update(status="qualified", premises=["planted kind"])
    changed = deepcopy(original)
    changed["parameters"]["W_q"]["premises"] = [{"planted": "premise"}]
    assert rules_data._changed(original, deepcopy(original)) == (set(), set())
    assert rules_data._changed(original, changed) == ({("W_q", "lr")}, set())


def test_a_factor_s_provenance_is_exported(monkeypatch):
    """A factor's `depends_on` names the knobs that change it: here one that changes the shared existence part."""
    d = derive_for(attention_block(), ADAM)
    _one_ablation(monkeypatch, d, "assumption:copy_common:scores")
    data = export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes={"width": 32, "seq": 8, "heads": 2},
                        include_provenance=True)
    assert data["factors"]["scores"]["depends_on"] == ["assumption:copy_common"]
    assert load_rules(json.loads(json.dumps(data))).factor_provenance == {"scores": ("assumption:copy_common",)}


def test_a_failed_alternative_charges_every_factor(monkeypatch):
    """attention_block's one alternative refused (planted): its knob is charged to every entry and to the factor."""
    d = derive_for(attention_block(), ADAM)
    rules = parameterize(d, ADAM)
    _one_ablation(monkeypatch, d, "assumption:copy_common:scores")
    rederive, calls = rules_data._rederive, []

    def impossible(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:         # the baseline's own re-derivation
            return rederive(*args, **kwargs)
        raise DerivationError("planted")
    monkeypatch.setattr(rules_data, "_rederive", impossible)
    charges = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None)
    found, factors, requires = charges.depends_on, charges.factor_depends_on, charges.requires
    assert requires == {"assumption:copy_common:scores": ["solver failure: planted"]}
    assert factors == {"scores": ("assumption:copy_common",)}
    assert all(found[n][c] == ("assumption:copy_common",) for n in rules for c in COEFFICIENTS)
    unknown = ("not computed: assumption:copy_common",)
    assert charges.factor_moves == {"scores": unknown}
    assert all(charges.moves[n][c] == unknown for n in rules for c in COEFFICIENTS)


@cache
def _attention_export():
    d = derive_for(attention_block(), ADAM)
    return json.loads(json.dumps(export_rules(d, parameterize(d, ADAM), optimizer=ADAM,
                                              base_sizes={"width": 32, "seq": 8, "heads": 2})))


KNOB, UNKNOWN = "assumption:copy_common", "not computed: assumption:copy_common"


def _owned(where: str) -> tuple[dict, dict]:
    """attention_block's export as if its `copy_common` alternative were not derived (`requires`): every entry and
    factor depends on the knob and marks it not computed, the owner (W_q's lr or the factor) also moving by it."""
    data = deepcopy(_attention_export())
    data["provenance"]["requires"] = {"assumption:copy_common:scores": ["solver failure: planted"]}
    for entry in [*(e for p in data["parameters"].values() for e in p["entries"].values()), *data["factors"].values()]:
        entry.update(depends_on=[KNOB], moves=[UNKNOWN])
    owner = data["parameters"]["W_q"]["entries"]["lr"] if where == "parameter" else data["factors"]["scores"]
    owner["moves"] = [KNOB, UNKNOWN]
    return data, owner


@pytest.mark.parametrize("where", ["parameter", "factor"])
@pytest.mark.parametrize("change, match", [
    (lambda data, owner: owner.update(depends_on=KNOB), "depends_on: expected a list of nonempty strings"),
    (lambda data, owner: owner.update(depends_on=[1]), "depends_on: expected a list of nonempty strings"),
    (lambda data, owner: owner.update(moves=[""]), "moves: expected a list of nonempty strings"),
    (lambda data, owner: owner.update(depends_on=[], moves=[KNOB]), r"moves: \['assumption:copy_common'\] are not in"),
    (lambda data, owner: owner.update(depends_on=[], moves=[UNKNOWN]), "are not in its depends_on"),
    (lambda data, owner: data["provenance"].update(requires={}),
     r"\['not computed: assumption:copy_common'\] name no knob or reason of the provenance's requires"),
    (lambda data, owner: data["provenance"].update(requires={"assumption:structures:W_q:sign": ["why"]}),
     "name no knob or reason"),
    (lambda data, owner: owner.update(moves=[KNOB]),
     r"moves: the knobs \['assumption:copy_common'\] whose alternatives are not derived are not marked not computed")],
    ids=["depends_on_str", "depends_on_int", "moves_empty", "moves_undepended", "unknown_undepended",
         "requires_empty", "requires_other", "marker_dropped"])
def test_load_rules_refuses_charges_not_lists_of_names_or_moves_not_depended_on(where, change, match):
    """``depends_on`` and ``moves`` are lists of names, each knob it moves by one it depends on, each knob not computed
    one whose alternative `requires` says why, and each such knob marked not computed in every entry and factor."""
    data, owner = _owned(where)
    load_rules(deepcopy(data))      # the clean case: a knob it moves by and marks not computed, depended on
    change(data, owner)
    with pytest.raises(ValueError, match=match):
        load_rules(data)


def test_an_entry_without_a_value_is_charged(monkeypatch):
    """mlp's zero-init biases have no init std: a knob changing the shared existence part reaches that entry too."""
    d = derive(mlp(2))
    rules = parameterize(d, ADAM)
    assert rules["b_h1"].init_std is None
    _one_ablation(monkeypatch, d, "assumption:copy_common:h1")
    found = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None).depends_on
    assert found["b_h1"]["init_std"] == ("assumption:copy_common",)


@pytest.mark.parametrize("planted", [False, True], ids=["unsettled", "settled"])
def test_a_knob_whose_alternative_renders_no_rules_is_recorded(monkeypatch, planted):
    """Under SGD no stream is read at its start's change. The alternative reading one does not settle (the solve's
    outcome: a solver failure); planted settled, it renders no rules (a step growing with the gradient does not
    support it: a rendering refusal). Either is recorded under `requires`, every entry resting on the knob and marking
    it not computed, the export not aborted."""
    d = derive_for(readout_into_stack(final_norm=True), SGD)
    label = "assumption:grown_starts:mid"
    _one_ablation(monkeypatch, d, label)
    if planted:
        _planted_alternative(monkeypatch, lambda ablated: setattr(
            ablated, "assumptions", replace(ablated.assumptions, grown_starts=("mid",))))
    rules = parameterize(d, SGD)
    charges = rules_data._provenance(d, rules, SGD, MULTIPLIER_FREE, None, "update", None)
    (why,) = charges.requires[label]
    assert (why.startswith("rendering refused: ") and "a step growing with the gradient does not support" in why
            if planted else why.startswith("solver failure: its fixed points did not settle (the onset recurrence"))
    assert all(charges.depends_on[n][c] == ("assumption:grown_starts",) and
               charges.moves[n][c] == ("not computed: assumption:grown_starts",) for n in rules for c in COEFFICIENTS)


def test_an_export_decides_its_gauge_once(monkeypatch):
    """The export binds its gauge once (`bind_gauge`) and renders the derivation and every provenance alternative
    under that decision: the gauge's `unit` is read once in all."""
    from tests.test_verification import _Flipping
    d = derive(_hand_graph())
    _one_ablation(monkeypatch, d, "assumption:copy_common:in")
    gauge = _Flipping()
    rules = parameterize(d, ADAM, _Flipping())
    export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32}, gauge=gauge, include_provenance=True)
    assert gauge.reads == 1


def test_an_alternative_whose_coupled_l2_has_no_scale_is_recorded(monkeypatch):
    """Planted: an alternative whose W_h1 has no derived scale under gradient-coupled L2: the rendering refuses it (a
    `DerivationError`, as which parameters step and at what scale are the derivation's), recorded under `requires`
    as a rendering refusal instead of aborting the export."""
    from tests.test_batch_duration import ranged
    optimizer, training = Chain(Elementwise(), gradient_coupled_l2=True), ranged(Mono.of(tokens="-1/2"))
    d = derive_for(mlp(biases=False), optimizer)
    rules = parameterize(d, optimizer, training=training)
    label = next(label for label, _ in rules_data._ablations(d))
    _one_ablation(monkeypatch, d, label)
    calls, rederive = [], rules_data._rederive

    def unscaled(*args, **kwargs):
        if not calls:               # the baseline's own re-derivation
            calls.append(rederive(*args, **kwargs))
            return calls[0]
        ablated = copy(calls[0])
        ablated.params = {**ablated.params, "W_h1": replace(ablated.params["W_h1"], sigma=None)}
        return ablated
    monkeypatch.setattr(rules_data, "_rederive", unscaled)
    charges = rules_data._provenance(d, rules, optimizer, MULTIPLIER_FREE, training, "update", None)
    assert charges.requires == {label: ["rendering refused: W_h1: gradient-coupled L2 requires a derived parameter "
                                        "scale"]}


def _planted_alternative(monkeypatch, plant) -> None:
    """`rules_data._rederive` with every alternative (after the baseline's own re-derivation) a copy of the baseline's
    changed by ``plant``."""
    calls, rederive = [], rules_data._rederive

    def planted(*args, **kwargs):
        if not calls:
            calls.append(rederive(*args, **kwargs))
            return calls[0]
        ablated = copy(calls[0])
        plant(ablated)
        return ablated
    monkeypatch.setattr(rules_data, "_rederive", planted)


def test_an_alternative_that_does_not_settle_is_a_solver_failure(monkeypatch):
    """Planted: an alternative whose fixed points did not settle: the solve's outcome, labelled a solver failure,
    nothing rendered off it."""
    d = derive(_hand_graph())
    rules = parameterize(d, ADAM)
    label = "assumption:copy_common:in"
    _one_ablation(monkeypatch, d, label)
    _planted_alternative(monkeypatch, lambda ablated: setattr(ablated, "unsettled", ("planted",)))
    charges = rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None)
    assert charges.requires == {label: ["solver failure: its fixed points did not settle (planted)"]}


def test_an_engine_inconsistency_in_an_alternative_is_raised(monkeypatch):
    """Planted: an alternative whose refusal names a parameter with no rule (the engine's own inconsistency, no
    refusal of the alternative): it is raised, not recorded under `requires`."""
    from tensor_engine.assumptions import NotDerived
    d = derive(_hand_graph())
    rules = parameterize(d, ADAM)
    _one_ablation(monkeypatch, d, "assumption:copy_common:in")
    _planted_alternative(monkeypatch, lambda ablated: setattr(ablated, "issues", [
        *ablated.issues, NotDerived("planted", ("ghost",))]))
    with pytest.raises(RuntimeError, match="a refusal names 'ghost', which has no rule"):
        rules_data._provenance(d, rules, ADAM, MULTIPLIER_FREE, None, "update", None)


def test_export_refuses_rules_whose_crossovers_are_not_the_rendered_ones():
    """`Rule.past_crossover` is no part of a rule's equality: rules whose exported crossovers differ from the fresh
    rendering's (here W_out's validity guard dropped) are refused, as a coefficient changed would be."""
    from tests.test_norm_eps_dominance import _scaled_mlp
    d = derive_for(_scaled_mlp(Mono.of(width=-1), 1e-1), ADAM)
    rules = parameterize(d, ADAM)
    export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})       # the clean case
    stripped = {**rules, "W_out": replace(rules["W_out"], past_crossover=())}
    assert rules["W_out"].past_crossover and stripped == rules              # equal, crossover dropped
    with pytest.raises(ValueError, match=r"rules \['W_out'\]: their crossovers or update identity are not the"):
        export_rules(d, stripped, optimizer=ADAM, base_sizes={"width": 32})


def test_provenance_re_derives_under_the_derivation_s_recorded_optimizer(monkeypatch):
    """Exported under an equivalent optimizer object, the alternatives are still derived under the one the derivation
    recorded (`Derivation.pretrain`)."""
    d = derive_for(_hand_graph(), ADAM)
    equivalent = copy(ADAM)
    assert equivalent is not ADAM and d.pretrain.optimizer is ADAM
    seen, rederive = [], rules_data._rederive
    monkeypatch.setattr(rules_data, "_rederive", lambda derivation, assumptions, optimizer, **kwargs: seen.append(
        optimizer) or rederive(derivation, assumptions, optimizer, **kwargs))
    rules_data._provenance(d, parameterize(d, equivalent), equivalent, MULTIPLIER_FREE, None, "update", None)
    assert seen and all(optimizer is ADAM for optimizer in seen)


def test_provenance_derives_each_distinct_alternative_once(monkeypatch):
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    # each alternative with the derivation's derived shares left to derive again (`solve._shares_rederived`)
    # (first the baseline's own re-derivation, which the alternatives are compared with)
    expected = [resolve_assumptions(derivation.graph, _shares_rederived(derivation, assumptions))
                for assumptions in (derivation.assumptions, *(a for _, a in _ablations(derivation)
                                                               if resolve_assumptions(derivation.graph, a)
                                                               != derivation.assumptions))]
    assert len(expected) == len(set(expected))
    calls = []

    def counted(d, assumptions, *args, **kwargs):
        calls.append(resolve_assumptions(d.source, assumptions))
        return _rederive(d, assumptions, *args, **kwargs)

    monkeypatch.setattr("tensor_engine.rules_data._rederive", counted)
    export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32},
                 include_provenance=True)
    assert calls == expected


def test_depth_coherence_is_a_stated_item_of_the_export():
    """The export lists the stated depth-coherence policy among the derivation's stated items."""
    graph = Graph()
    width = graph.dim("hidden", width=1)
    stream = graph.stream(graph.input("x", width), "stream", depth=Mono.of(depth=1))
    graph.loss(graph.residual(stream, graph.linear(stream, width, "block"), "res", scale=None), CROSS_ENTROPY)
    derivation = derive(graph, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    assert rules["block"].eps == Mono.of(depth=-1)
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32, "depth": 4}, include_provenance=True)
    assert DEPTH_COHERENCE.name in {item["name"] for item in data["derivation_rests_on"]}


def test_fixed_depth_graph_does_not_state_depth_coherence():
    graph = Graph()
    width = graph.dim("hidden", width=1)
    stream = graph.stream(graph.input("x", width), "stream", depth=Mono())
    graph.loss(graph.residual(stream, graph.linear(stream, width, "block"), "res", scale=Mono()), CROSS_ENTROPY)
    derivation = derive(graph)
    assert DEPTH_COHERENCE not in derivation.stated


BETAS = (Beta(0), Beta(1))


@pytest.mark.parametrize("field,vocabulary", [
    ("update_alignment", (*Structure, *BETAS)),
    ("activation_alignment", (Coherence.ALIGNED, Coherence.INDEPENDENT)),
    ("gradient_scale", tuple(GradientScale)),
])
def test_multivalued_knobs_enumerate_every_other_value(field, vocabulary):
    derivation = derive(_hand_graph())
    baselines = (*vocabulary, Beta("1/2")) if Beta(0) in vocabulary else vocabulary
    for value in baselines:
        baseline = replace(derivation, assumptions=replace(derivation.assumptions, **{field: value}))
        alternatives = [getattr(assumptions, field) for label, assumptions in _ablations(baseline)
                        if label.startswith(f"assumption:{field}:")]
        assert alternatives == [member for member in vocabulary if member != value]


@pytest.mark.parametrize("bad", [True, 1.0])
def test_exposure_constant_must_be_integer_rational(bad):
    derivation = derive(_hand_graph())
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    data["parameters"]["out"]["exposure"]["constant"]["numerator"] = bad
    with pytest.raises(ValueError, match=r"out\.exposure\.constant: malformed rational"):
        load_rules(data)


def test_export_never_serializes_a_rule_without_a_derived_role():
    d = derive(_hand_graph())
    rules = parameterize(d, ADAM)
    name = next(iter(rules))
    rules = {**rules, name: replace(rules[name], role=None)}
    with pytest.raises(ValueError, match="do not match the derivation"):
        export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})


@pytest.mark.parametrize("contract", [lambda c: None, lambda c: replace(c, update=c.update[1:])])
def test_export_refuses_a_rule_whose_contract_is_not_the_rendered_one(contract):
    """`Rule.contract` is no part of a rule's equality, so the export compares its update items on their own; the
    descriptor's name is a label for messages (`contract.mismatch` compares the same way), exported as the
    exported optimizer's."""
    d = derive_for(_hand_graph(), ADAM)
    rules = parameterize(d, ADAM)
    name = next(iter(rules))
    assert rules[name].contract is not None
    relabelled = {**rules, name: replace(rules[name], contract=replace(rules[name].contract, optimizer="LION"))}
    exported = export_rules(d, relabelled, optimizer=ADAM, base_sizes={"width": 32})["parameters"][name]["contract"]
    assert exported == {"optimizer": ADAM.name, "update": list(rules[name].contract.update)}
    rules = {**rules, name: replace(rules[name], contract=contract(rules[name].contract))}
    with pytest.raises(ValueError, match=rf"rules \['{name}'\]: their optimizer contract is not the rendered one"):
        export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})


def test_an_infinite_crossover_survives_strict_json():
    """An infinite crossover exports as "inf" and survives a strict JSON round trip."""
    clean, rules = _head_crossover_case()
    derivation = replace(clean, crossovers=clean.crossovers.copy())
    key = ("delta", "head")
    derivation.crossovers[key] = tuple(replace(c, crossover=math.inf) for c in derivation.crossovers[key])
    data = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32}),
                                 allow_nan=False))
    entry = next(e for e in data["crossovers"] if (e["quantity"], e["name"]) == key)
    assert {c["crossover"] for c in entry["crossovers"]} == {"inf"}
    assert load_rules(data).crossovers == derivation.crossovers


def test_a_malformed_crossover_ratio_is_rejected():
    data = deepcopy(_head_crossover_export())
    data["crossovers"][0]["crossovers"][0]["crossover"] = "foo"
    with pytest.raises(ValueError, match="malformed value"):
        load_rules(data)


def test_a_crossover_constant_round_trips_as_a_rational():
    """Schema 23: a crossover's constant is an exact rational ({numerator, denominator}), not a JSON number."""
    from fractions import Fraction

    from tensor_engine.crossover import Crossover
    from tensor_engine.rules_data import _crossover, _load_crossover
    c = Crossover("t", "delta", "width", "c", "identity", Fraction(1), Fraction(0), (), 4.0, 2, Fraction(7, 11), (),
                  False)
    data = json.loads(json.dumps(_crossover(c)))
    assert data["constant"] == {"numerator": 7, "denominator": 11} and _load_crossover(data) == c


@pytest.mark.parametrize("refused", ["", {}, None, [""], [3], "why"])
def test_a_malformed_refusal_is_rejected(refused):
    derivation = derive(_hand_graph())
    rules = parameterize(derivation, ADAM)
    raw = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})))
    name = next(iter(raw["parameters"]))
    raw["parameters"][name]["refused"] = refused
    with pytest.raises(ValueError, match=f"{name}.refused: expected a list of nonempty strings"):
        load_rules(raw)


def test_an_lr_envelope_names_its_crossovers_in_the_table_and_the_json():
    """The zoo MoE's routed down-projection lr is the sign crossover's two-branch envelope: its rule
    carries that crossover's claim, the JSON round-trips it, and `format_table` adds one declare-P_eff footnote line
    for it (none for a parameter whose lr is one monomial)."""
    from tensor_engine.claims import SIGN_UPDATE_COHERENCE
    from tensor_engine.exponents import is_envelope
    from tensor_engine.parameterization import format_table
    from tensor_engine.primitives.route import moe_block
    derivation = derive_for(moe_block(), ADAM)
    rules = parameterize(derivation, ADAM)
    enveloped = {name for name, rule in rules.items() if rule.lr is not None and is_envelope(rule.lr)}
    assert "W_down" in enveloped and SIGN_UPDATE_COHERENCE.name in rules["W_down"].lr_crossovers
    assert all(not rule.lr_crossovers for name, rule in rules.items() if name not in enveloped)
    raw = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32, "experts": 4, "granularity": 1})))
    assert load_rules(raw).rules["W_down"].lr_crossovers == rules["W_down"].lr_crossovers
    notes = [line for line in format_table(rules).splitlines() if "finite_width.moving decides the branch" in line]
    assert [line.split(":")[0] for line in notes] == sorted(enveloped, key=list(rules).index)
    assert SIGN_UPDATE_COHERENCE.name in notes[0] and "declare P_eff (finite_width.declare)" in notes[0]
