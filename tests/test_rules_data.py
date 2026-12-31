"""The versioned rules interchange is lossless and contains no Python-only values."""
import json
import math
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, LION, MUON, Assignment, Assumptions, Graph, Mono, Propagation, Structure, UnitInit,
                           Undetermined, derive, derive_for, export_rules, finite_width, load_rules, parameterize)
from tensor_engine.frontend import trace
from tensor_engine.solve import eps_sized_for, evaluate
from tensor_engine.errors import CertificateValidationError, DerivationError
from tensor_engine.assumptions import (AT_LEAST_ONE_STEP, DECAY_EQUILIBRIUM, DECAY_STEP_STATIONARITY, DEPTH_COHERENCE,
                                       EPS_DAMPED_ONSET, GROWN_MAP_NEAR_IDENTITY, PER_SAMPLE_NOISE, Beta, Checked,
                                       Coherence, DataLaw, Decided, Decision, GradientScale, UNIT_BASE_RATIOS, Verdict)
from tensor_engine.calculus import Chain, Elementwise
from tensor_engine.crossover import DIAGNOSTIC_CROSSOVER_CONSTANT, FLOORED_DIVISOR
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine.rules_data import SCHEMA_VERSION, _ablations, _load_stated, _stated
from tensor_engine.roles import ParamRole, blocks, parameter_roles
from tensor_engine.parameterization import Status, factor_branches, format_table, require_factor_branch
from tensor_engine.sde import ISO_HORIZON, BaseHyperparameters, TrainingScale
from tensor_engine.solve import resolve_assumptions
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape

from tensor_engine.model_zoo.models import hdit_graph, mlp
from .cached import cache, copied
from .patching import patch_depth_coherence
from tensor_engine.model_zoo.torch_models import GPT, MLP


def _hand_graph(hidden=True):
    graph = Graph()
    fixed = graph.dim("fixed")
    width = graph.dim("hidden", width=1) if hidden else fixed
    x = graph.input("x", fixed)
    h = graph.act(graph.linear(x, width, "in"), "relu")
    graph.loss(graph.linear(h, fixed, "out"), CROSS_ENTROPY)
    return graph


@cache
def _hand_case():
    derivation = derive(_hand_graph())
    return derivation, parameterize(derivation, ADAM)


@copied
def _hand_export():
    """Every malformed document starts with an independent copy of the same clean export."""
    derivation, rules = _hand_case()
    return export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})


def _check_rests_on(loaded, derivation, rules):
    """The export lists exactly the Adam-sized derivation's statements, its parameters' (an eps-damped onset is one
    parameter's), then the decay's (Adam derives every decay)."""
    assert all(rule.weight_decay is not None for rule in rules.values())
    sized = eps_sized_for(derivation, ADAM)
    per_param = (s for found in sized.param_stated.values() for s in found)
    assert loaded.derivation_rests_on == tuple(dict.fromkeys(
        (*sized.stated, *per_param, DECAY_STEP_STATIONARITY, DECAY_EQUILIBRIUM)))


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
    # every schedule answer reads K = D/B and the batch noise (`sde.schedule`), then its response source's premises
    assert assumptions[:3] == (AT_LEAST_ONE_STEP, PER_SAMPLE_NOISE, ISO_HORIZON)
    assert assumptions[3].name == "two-moment dominance"
    data = export_rules(derivation, rules, optimizer=ADAM, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules == rules


def test_conformed_rules_round_trip():
    """Each coefficient's executed conformance (`verification.conformed`) survives export and load; a failed cell is a
    miss on every coefficient, so the levels the loader expects hold."""
    from tensor_engine.coverage import Cell
    from tensor_engine.verification import Level, Outcome, conformed
    derivation, rules = _hand_case()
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
    data = _hand_export()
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


def test_derivation_conventions_reach_the_export_and_load_back_as_conventions():
    derivation, _ = _head_crossover_case()
    loaded = load_rules(_head_crossover_export()).derivation_conventions
    assert DIAGNOSTIC_CROSSOVER_CONSTANT in derivation.conventions
    assert ([(s.name, s.statement, s.convention) for s in loaded]
            == [(s.name, s.statement, True) for s in derivation.conventions])


def test_derivation_diagnostics_reach_the_export():
    graph = mlp(depth=2, biases=False)
    graph.linear(graph.tensors["h0"], graph.dims["hidden"], "W_unused")
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    data = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})))
    assert data["diagnostics"] == ["parameter W_unused does not reach the loss"]
    assert load_rules(data).diagnostics == ("parameter W_unused does not reach the loss",)


def test_unreached_parameter_exports_and_shows_no_init_and_no_coefficients():
    """Audit 2026-12-30 user path #3 too: `format_table` showed an unreached parameter's init std as 0 (zero init)."""
    graph = mlp(depth=2, biases=False)
    graph.linear(graph.tensors["h0"], graph.dims["hidden"], "W_unused")
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    row = next(line.split() for line in format_table(rules).splitlines() if line.startswith("W_unused"))
    assert row[-6:] == ["-"] * 6       # init std, lr, eps, wd, 1-beta1, 1-beta2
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


@copied
def _premised_document():
    with pytest.MonkeyPatch.context() as patch:
        return _premised_export(patch)


@pytest.mark.parametrize("damage,match", [
    (lambda data, name: data["parameters"][name]["premises"].clear(), r"\.init_std: invalid status"),
    (lambda data, name: data["parameters"][name]["premises"][0].update(statement="other"), r"premises: not among its"),
    (lambda data, name: data["parameters"][name]["premises"][0].update(name="other"), r"not qualifying premises"),
    (lambda data, name: data["factors"].update({name: {"expression": {"kind": "mono", "exponents": {}},
                                                       "premises": [], "past_crossover": []}}),
     r"named as parameters with other premises"),
], ids=["dropped", "not rested on", "wrong kind", "factor named as a parameter with other premises"])
def test_a_loaded_premise_must_agree_with_its_parameter(damage, match):
    """A parameter's premises qualify its entries and rest in its rests_on, of a qualifying kind; a factor named
    as a parameter has its premises. Each disagreement is refused on load."""
    data = _premised_document()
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


@cache
def _envelope_factor():
    derivation = derive_for(_free_gain(Mono.of(a=-1), Mono.of(b=-1)), ADAM)
    data = json.loads(json.dumps(export_rules(derivation, {}, optimizer=ADAM, base_sizes={"a": 4, "b": 8})))
    return derivation, data


def test_an_envelope_factor_round_trips():
    """The gain's input is max(a^-1, b^-1): its factor min(a, b) is no monomial, and is exported and loaded as is."""
    derivation, data = _envelope_factor()
    assert str(derivation.factors["gain"]) == "min(a, b)"
    assert load_rules(data).factors == derivation.factors


def test_a_factor_s_crossovers_round_trip_without_ray_limits():
    """Audit 2026-12-30 user path #1: crossovers were exported only with ray limits, so loaded rules of a free factor
    past a norm floor had no branches and could not be set up. They load back and refuse past the crossover."""
    from tests.plants.floors import _free
    derivation = _free()
    assert not derivation.ray_limits
    data = json.loads(json.dumps(export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM,
                                              base_sizes={"width": 1})))
    branches = load_rules(data).factor_branches
    assert branches == factor_branches(derivation) and branches["free"].past
    require_factor_branch(branches, ["free"], {"width": 2})
    with pytest.raises(DerivationError, match="derived factors at ratios"):
        require_factor_branch(branches, ["free"], {"width": 100})


@pytest.mark.parametrize("expression,match", [
    ("x", "unknown expression kind None"), ({}, "unknown expression kind None"),
    ({"kind": "mono"}, "expected an exponents mapping"), ({"kind": "min", "terms": []}, "nonempty list of terms"),
    ({"kind": "min", "terms": ["a"]}, r"terms\[0\]: unknown expression kind"),
], ids=["string", "no kind", "no exponents", "no terms", "bad term"])
def test_a_malformed_factor_expression_is_refused_by_its_field(expression, match):
    data = deepcopy(_envelope_factor()[1])
    data["factors"]["gain"]["expression"] = expression
    with pytest.raises(ValueError, match=r"factors\.gain\.expression.*" + match):
        load_rules(data)


def test_a_factor_s_past_crossovers_round_trip_without_ray_limits():
    """A factor with no joint-ray domain keeps its floored-divisor crossover: loaded it refuses where live does."""
    graph = Graph()
    d_in, n, d_out = graph.dim("in", base_size=16), graph.dim("hidden", base_size=32, width=1), graph.dim("out",
                                                                                                      base_size=8)
    h = graph.scale(graph.linear(graph.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled")
    gained = graph.scale(graph.norm(h, "norm", eps=1e-1), None, "free")
    graph.loss(graph.linear(gained, d_out, "W_out"), CROSS_ENTROPY)
    derivation = derive_for(graph, ADAM)
    assert not derivation.ray_limits and factor_branches(derivation)["free"]
    data = export_rules(derivation, parameterize(derivation, ADAM), optimizer=ADAM, base_sizes={"width": 32})
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.factor_branches == factor_branches(derivation)
    require_factor_branch(loaded.factor_branches, ["free"], {"width": 2})
    with pytest.raises(DerivationError, match="free: "):
        require_factor_branch(loaded.factor_branches, ["free"], {"width": 100})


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
    assert exported["gaussian"]["entries"] == exported["sign_symmetric"]["entries"] == exported[None]["entries"]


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
        "level": "undetermined",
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


def test_an_unasserted_duration_keeps_its_matched_horizon_through_export():
    training = TrainingScale.noise_dominated(duration_exponent=None)
    derivation = derive_for(mlp(biases=False), ADAM)
    rules = parameterize(derivation, ADAM, training=training)
    rule = rules["W_h1"]
    assert isinstance(rule.lr, Undetermined) and rule.lr.matched_horizon is not None
    data = export_rules(derivation, rules, optimizer=ADAM, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    entry = data["parameters"]["W_h1"]["entries"]["lr"]
    assert entry["matched_horizon"] == str(rule.lr.matched_horizon)
    assert load_rules(json.loads(json.dumps(data))).rules["W_h1"].lr == rule.lr
    for bad in (-0.5, "half", ""):
        entry["matched_horizon"] = bad
        with pytest.raises(ValueError, match=r"W_h1\.lr.*rational"):
            load_rules(data)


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
    assert data["schema_version"] == SCHEMA_VERSION == 39     # pinned: a format change bumps both
    assert data["provenance"]["computed"] is False
    assert "derivation_rests_on" in data
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.rules == rules
    assert loaded.base_sizes == traced.bases
    _check_rests_on(loaded, derivation, rules)
    assert any(item.special_cases for item in loaded.derivation_rests_on)    # links kept
    assert EPS_DAMPED_ONSET in loaded.derivation_rests_on       # an undeclared loss law's seed is not attained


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
    assert entries["lr"] == {"status": "not_applicable", "depends_on": []}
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
    assert _stated(decided) == {"name": decided.name, "statement": decided.statement,
                                "special_cases": [], "references": [], "check": "", "at": [], "kinds": [], "reasons": [],
                                "family": None, "convention": False,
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
    # the export carries the records of the derivation sized for its optimizer, as `parameterize` reads it
    sized = eps_sized_for(derivation, ADAM).decided
    assert sized[:2] == decided
    assert load_rules(json.loads(json.dumps(data))).derivation_decided == sized


def test_malformed_rational_names_coefficient():
    data = _hand_export()
    data["parameters"]["out"]["entries"]["lr"]["expression"]["exponents"]["width"] = "bad"
    with pytest.raises(ValueError, match=r"out\.lr\.width: malformed rational"):
        load_rules(data)


def test_structural_roles_round_trip_and_reject_malformed_gate_references():
    _, rules = _hand_case()
    data = _hand_export()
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
    data = _hand_export()
    data["parameters"]["out"]["entries"][coefficient] = {"status": status}
    with pytest.raises(ValueError, match=rf"out\.{coefficient}: invalid status"):
        load_rules(data)


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf")])
@pytest.mark.parametrize("operation", ["export", "load"])
@pytest.mark.parametrize("axis", ["width", "unused"])
def test_base_sizes_must_be_finite_positive_numbers(value, operation, axis):
    if operation == "export":
        derivation, rules = _hand_case()
        with pytest.raises(ValueError, match=rf"base_sizes.{axis}"):
            export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32, axis: value})
    else:
        data = _hand_export()
        data["base_sizes"][axis] = value
        with pytest.raises(ValueError, match=rf"base_sizes.{axis}"):
            load_rules(data)


def test_load_requires_referenced_base_and_nonempty_envelopes():
    data = _hand_export()
    data["base_sizes"] = {}
    with pytest.raises(ValueError, match="missing axes.*width"):
        load_rules(data)
    data = _hand_export()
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


def test_provenance_re_renders_each_ablation_with_the_export_s_base(monkeypatch):
    """Audit 2026-12-30 user path #2: ablations were rendered without ``base``, which exported rules are rendered
    with, so a coefficient decided at the base would differ in every ablation. Each rendering gets the export's."""
    from tensor_engine import rules_data, sde
    derivation, base = derive(_hand_graph()), sde.BaseHyperparameters((0.9, 0.999), 1e-8)
    training = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    rules, seen, render = parameterize(derivation, ADAM, training=training, base=base), [], rules_data.parameterize
    monkeypatch.setattr(rules_data, "parameterize", lambda *args: seen.append(args[-1]) or render(*args))
    export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32, "batch": 8, "tokens": 64},
                 training=training, base=base, include_provenance=True)
    assert len(seen) > 1 and all(found is base for found in seen)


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
    assert mlp_dependencies == {
        "in": {
            "init_std": set(), "multiplier": set(), "lr": set(),
            # eps at the run's smallest reading (`solve.size_eps`): the init one, which no alignment moves
            "eps": {"assumption:propagation"},
            "weight_decay": set(), "one_minus_beta1": set(), "one_minus_beta2": set(),
        },
        "out": {
            "init_std": {"assumption:propagation"}, "multiplier": set(),
            "lr": {"assumption:update_alignment", "assumption:structures"}, "eps": set(),
            "weight_decay": {"assumption:update_alignment", "assumption:structures"},
            "one_minus_beta1": set(), "one_minus_beta2": set(),
        },
    }
    loaded = load_rules(json.loads(json.dumps(mlp_data)))
    assert {name: {coefficient: set(dependencies) for coefficient, dependencies in entries.items()}
            for name, entries in loaded.provenance.items()} == mlp_dependencies
    assert mlp_data["provenance"]["method"] == "single-toggle ablation"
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
    """An eps crossover (here `attn_norm`'s fixed eps along seq, over values of dense features of their own) is no
    failure of an ablation: none is blocked by it, and the coefficients keep their dependencies."""
    from tensor_engine.model_zoo.models import attention_block
    d = derive_for(attention_block(output="norm", unit=True, own_values=True, value_encoding="dense"), ADAM)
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
    # a second source: over the start alone the read's weight is 1 and its query has no gradient (`DepthRead.flat_at`)
    graph.loss(graph.depth_read(stack, "read", partial=graph.input("partial", width)), CROSS_ENTROPY)
    assumptions = Assumptions(update_alignment=Structure.INDEPENDENT,
                              structures=(("read", Structure.ALIGNED),))
    derivation = derive(graph, assumptions, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    assert rules["read"].lr == Mono.of(width=-1)
    assert rules["read"].weight_decay == Mono.of(width=1)
    data = export_rules(derivation, rules, optimizer=ADAM,
                        base_sizes={"width": 32, "depth": 4}, include_provenance=True)
    assert data["parameters"]["read"]["entries"]["lr"]["depends_on"] == ["assumption:structures"]
    assert data["parameters"]["read"]["entries"]["weight_decay"]["depends_on"] == ["assumption:structures"]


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
    # eps rests on no ablatable assumption, not on the tie, and carries the grown map in `derivation_rests_on` only.
    assert dependencies["eps"] == set()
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

    def impossible(*args, **kwargs):
        raise DerivationError("impossible alternative")

    monkeypatch.setattr("tensor_engine.rules_data.derive", impossible)
    data = export_rules(derivation, parameterize(derivation, ADAM),
                        optimizer=ADAM, base_sizes={"width": 32},
                        include_provenance=True)
    diagnostic = next(iter(data["provenance"]["requires"].values()))
    assert diagnostic == ["solver failure: impossible alternative"]
    assert all(messages == diagnostic for messages in data["provenance"]["requires"].values())
    loaded = load_rules(json.loads(json.dumps(data)))
    assert loaded.provenance_computed is True
    assert loaded.provenance_requires == {label: tuple(messages)
                                          for label, messages in data["provenance"]["requires"].items()}


def test_provenance_renders_each_ablation_at_the_export_s_base(monkeypatch):
    """Lion's lr is undetermined at base beta2 = 0 and derived with no base: an ablation that changes nothing must
    attribute nothing, so it is rendered at the export's base."""
    derivation = derive_for(_hand_graph(), LION)
    options = {"training": TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)),
               "base": BaseHyperparameters((0.9, 0.0), 1e-8)}
    rules = parameterize(derivation, LION, **options)
    assert rules != parameterize(derivation, LION, training=options["training"])
    monkeypatch.setattr("tensor_engine.rules_data.derive", lambda *args, **kwargs: derivation)
    data = export_rules(derivation, rules, optimizer=LION, base_sizes={"width": 32}, include_provenance=True, **options)
    assert not data["provenance"]["requires"]
    assert {(name, coefficient) for name, parameter in data["parameters"].items()
            for coefficient, entry in parameter["entries"].items() if entry["depends_on"]} == set()


def test_default_export_does_not_derive_again(monkeypatch):
    derivation, rules = _hand_case()
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return derive(*args, **kwargs)

    monkeypatch.setattr("tensor_engine.rules_data.derive", counted)
    data = export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32})
    assert calls == 0
    assert data["provenance"]["computed"] is False
    assert not [why for whys in data["provenance"]["requires"].values() for why in whys
                if FLOORED_DIVISOR in why]


@pytest.mark.parametrize("error", [ValueError("implementation bug"), CertificateValidationError("bad certificate")])
def test_provenance_propagates_unexpected_derivation_errors(monkeypatch, error):
    derivation, rules = _hand_case()

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr("tensor_engine.rules_data.derive", broken)
    with pytest.raises(type(error), match=str(error)):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32},
                     include_provenance=True)


def test_provenance_derives_each_distinct_alternative_once(monkeypatch):
    derivation, rules = _hand_case()
    expected = [resolve_assumptions(derivation.graph, assumptions)
                for _, assumptions in _ablations(derivation)
                if resolve_assumptions(derivation.graph, assumptions) != derivation.assumptions]
    assert len(expected) == len(set(expected))
    calls = []

    def counted(graph, assumptions, *args):
        calls.append(resolve_assumptions(graph, assumptions))
        return derive(graph, assumptions, *args)

    monkeypatch.setattr("tensor_engine.rules_data.derive", counted)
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
    derivation, _ = _hand_case()
    baselines = (*vocabulary, Beta("1/2")) if Beta(0) in vocabulary else vocabulary
    for value in baselines:
        baseline = replace(derivation, assumptions=replace(derivation.assumptions, **{field: value}))
        alternatives = [getattr(assumptions, field) for label, assumptions in _ablations(baseline)
                        if label.startswith(f"assumption:{field}:")]
        assert alternatives == [member for member in vocabulary if member != value]


@pytest.mark.parametrize("bad", [True, 1.0])
def test_exposure_constant_must_be_integer_rational(bad):
    data = _hand_export()
    data["parameters"]["out"]["exposure"]["constant"]["numerator"] = bad
    with pytest.raises(ValueError, match=r"out\.exposure\.constant: malformed rational"):
        load_rules(data)


def test_export_never_serializes_a_rule_without_a_derived_role():
    d, rules = _hand_case()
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
    raw = json.loads(json.dumps(_hand_export()))
    name = next(iter(raw["parameters"]))
    raw["parameters"][name]["refused"] = refused
    with pytest.raises(ValueError, match=f"{name}.refused: expected a list of nonempty strings"):
        load_rules(raw)


def test_an_lr_envelope_names_its_crossovers_in_the_table_and_the_json():
    """The zoo MoE's routed down-projection lr is the sign crossover's two-branch envelope, its router init the crossed
    fans' (`finite_width.crossovers`): each rule carries its crossover, the JSON round-trips them, and `format_table`
    adds one declare-P_eff footnote line per such lr (none for a parameter whose lr is one monomial) and the init's."""
    from tensor_engine.claims import SIGN_UPDATE_COHERENCE
    from tensor_engine.exponents import is_envelope
    from tensor_engine.parameterization import format_table
    from tensor_engine.primitives.route import moe_block
    derivation = derive_for(moe_block(), ADAM)
    rules = parameterize(derivation, ADAM)
    enveloped = {name for name, rule in rules.items() if rule.lr is not None and is_envelope(rule.lr)}
    assert "W_down" in enveloped and ("lr", SIGN_UPDATE_COHERENCE.name) in rules["W_down"].crossovers
    assert all(c != "lr" for name, rule in rules.items() if name not in enveloped for c, _ in rule.crossovers)
    raw = json.loads(json.dumps(export_rules(derivation, rules, optimizer=ADAM, base_sizes={"width": 32, "experts": 4, "granularity": 1})))
    assert all(load_rules(raw).rules[name].crossovers == rule.crossovers for name, rule in rules.items())
    notes = [line for line in format_table(rules).splitlines() if "finite_width.moving decides the branch" in line]
    assert [line.split(":")[0] for line in notes] == sorted(enveloped, key=list(rules).index)
    assert SIGN_UPDATE_COHERENCE.name in notes[0] and "declare P_eff (finite_width.declare)" in notes[0]
    assert rules["W_router"].crossovers == (("init_std", finite_width.CROSSED_FANS),)
    assert ("W_router: its init_std's branch depends on the build's sizes (crossed fans crossover); init_ decides it"
            in format_table(rules))


def test_a_crossovers_other_counts_round_trip():
    """`Crossover.others` (an unknown base included) survives the JSON round trip."""
    from tensor_engine.crossover import BaseCount, Crossover
    from tensor_engine.rules_data import _crossover, _load_crossover
    count = BaseCount("fan_in", "fan-in n32", Mono.of(width=1, depth=1), 32)
    moment = BaseCount("moment", "a norm's eps moment", Mono.of(width=-1), None)
    c = Crossover("w", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2),
                  (BaseCount("positions", "uses", Mono(), 16),), 1.5, 1, Fraction(2, 3), (), False,
                  others=(count, moment))
    assert _load_crossover(json.loads(json.dumps(_crossover(c)))) == c


@cache
def _muon_export():
    derivation = derive_for(mlp(depth=1), MUON)
    rules = parameterize(derivation, MUON)
    return derivation, rules, json.loads(json.dumps(export_rules(derivation, rules, optimizer=MUON,
                                                                 base_sizes={"width": 32})))


def test_deduplicated_records_round_trip_with_their_parent_and_claim():
    derivation, rules, data = _muon_export()
    assert derivation.deduplicated
    loaded = load_rules(data).rules
    assert loaded == rules
    for name, records in derivation.deduplicated.items():
        assert loaded[name].deduplicated == records
        exported = data["parameters"][name]["deduplicated"]
        assert [(r["child"]["name"], r["parent"]["name"], r["claim"]) for r in exported] == [
            (r.child.name, r.parent.name, r.claim) for r in records]
        assert loaded[name].capture.stated == rules[name].capture.stated
        assert {r.child for r in records} & set(loaded[name].capture.stated) == set()


def _evidenced_parent(record, parameter, **evidence):
    """The record's parent, in it and in rests_on, given ``evidence`` that does not discharge the child."""
    for item in (record["parent"], *(s for s in parameter["rests_on"] if s == record["parent"])):
        item.update(evidence)


@pytest.mark.parametrize("tamper,message", [
    (lambda record, parameter: parameter["rests_on"].remove(record["parent"]), "not in the parameter's rests_on"),
    (lambda record, parameter: parameter["rests_on"].append(record["child"]), "dropped yet in the parameter's"),
    (lambda record, parameter: record.update(claim="capture_frame"), "does not declare"),
    (lambda record, parameter: record.update(claim="no_such_claim"), "does not declare"),
    (lambda record, parameter: record["child"].update(name="another assumption"), "does not declare"),
    (lambda record, parameter: _evidenced_parent(record, parameter, check="norm_eps_dominance"), "reported nowhere"),
    (lambda record, parameter: _evidenced_parent(record, parameter, references=["damped_entry_share"]),
     "reported nowhere"),
])
def test_a_tampered_deduplicated_record_is_refused(tamper, message):
    derivation, _, clean = _muon_export()
    data = deepcopy(clean)
    name = next(iter(derivation.deduplicated))
    parameter = data["parameters"][name]
    tamper(parameter["deduplicated"][0], parameter)
    with pytest.raises(ValueError, match=message):
        load_rules(data)


def test_undetermined_beta_clocks_round_trip_without_the_core(monkeypatch):
    """Without the compiled core every schedule coefficient is undetermined (`sde.schedule`), the beta clocks too: the
    conservative path's export loads, each coefficient the rule left undetermined undetermined again."""
    from tensor_engine import core
    monkeypatch.setattr(core, "_LIB", None)
    derivation = derive(_hand_graph())
    training = TrainingScale()
    rules = parameterize(derivation, ADAM, training=training)
    assert any(isinstance(rule.one_minus_beta1, Undetermined) for rule in rules.values())
    data = export_rules(derivation, rules, optimizer=ADAM, training=training,
                        base_sizes={"width": 32, "batch": 8, "tokens": 1024})
    assert load_rules(json.loads(json.dumps(data))).rules == rules
