"""Every public consumer of rules refuses a rule the derivation refuses (`Rule.refused`), or returns it marked
refused: none turns it into an applied number."""
import json
import re
from dataclasses import replace
from functools import cache

import pytest
import torch

from tensor_engine import ADAM, EngineOptimizer, Graph, Mono, derive_for, export_rules, load_rules, parameterize
from tensor_engine.assumptions import NotDerived
from tensor_engine.claims.coefficient_certificates import certify_derivation
from tensor_engine.codegen import generate
from tensor_engine.compounding import exponents
from tensor_engine.depth_law import depth_factors
from tensor_engine.errors import DerivationError
from tensor_engine.frontend import trace
from tensor_engine.min_width import min_widths_module
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import MultiplierFree, coefficient_premises, format_table
from tensor_engine.rescaling import NoPlacement, placements
from tensor_engine.sde import Undetermined
from tensor_engine.seeded import escape_scaling
from tensor_engine.torch_model import GraphModel, Shape

TEST_REFUSAL = "coefficients not derived: a test refusal"
SCALE = {"width": 128}


def _zero_head_bias(width):
    """`MLP` whose head bias is initialised to zero: its init is a constant, read before any rule."""
    model = MLP(width)
    torch.nn.init.zeros_(model.head.bias)
    return model


@cache
def _traced():
    """A traced MLP and its rules, the zero-initialised head bias refused."""
    traced = trace(_zero_head_bias, lambda m: (torch.randn(4, 32),), widths=(32, 64), layouts={"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    return traced, d, {**rules, "head.bias": replace(rules["head.bias"], refused=(TEST_REFUSAL,))}


@cache
def _routed(stack: bool = False):
    """Scores (a softmax of input logits) and values as graph inputs, routed at eps = 0.5 over growing members into
    a trainable readout W_out: the derivation itself refuses W_out (its selected mass vanishes). ``stack``: beside it,
    a pre-norm residual stack along depth read into the same logits (`depth_factors` needs a depth stream)."""
    g = Graph()
    members, hidden, classes = g.dim("members", base_size=4, experts=1), g.dim("hidden", width=1), g.dim("classes")
    scores = g.feature_softmax(g.input("logits", members, encoding="dense"), members, "scores")
    values = g.input("values", (members, hidden), encoding="dense")
    out = g.linear(g.route(scores, values, members, g.dim("top", base_size=2), "routed", eps=0.5), classes, "W_out")
    if stack:
        h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_e"), "stream",
                     depth=Mono.of(depth=1))
        h = g.residual(h, g.linear(g.act(g.linear(g.norm(h, "ln"), hidden, "W_a"), "relu", name="act"), hidden,
                                   "W_b"), "res")
        out = g.add(out, g.linear(g.norm(h, "ln_f"), classes, "W_side"), "out")
    g.loss(out, CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    (refused,) = [str(i) for i in d.issues if isinstance(i, NotDerived) and "W_out" in i.params]
    return g, d, refused


def _groups(traced, rules):
    return traced.param_groups(MLP(128), rules, SCALE, 1e-3, 1e-8, reference=traced.bases, base_betas=(0.9, 0.95),
                               stock=True)


def _raises(name, reason, call):
    with pytest.raises(DerivationError, match=re.escape(f"{name}: its coefficients are not derived: {reason}")):
        call()


def test_param_groups():
    traced, _, rules = _traced()
    _raises("head.bias", TEST_REFUSAL, lambda: _groups(traced, rules))


def test_engine_optimizer():
    traced, _, rules = _traced()
    _raises("head.bias", TEST_REFUSAL, lambda: EngineOptimizer(_groups(traced, rules)))


def test_init_of_a_zero_initialised_parameter():
    traced, _, rules = _traced()
    assert traced.base_init["head.bias"] == ("const", 0.0)
    _raises("head.bias", TEST_REFUSAL, lambda: traced.init_(_zero_head_bias(128), rules, SCALE))


def test_apply_multipliers():
    traced, _, rules = _traced()
    _raises("head.bias", TEST_REFUSAL, lambda: traced.apply_multipliers(MLP(128), rules, SCALE))


def test_codegen():
    traced, d, rules = _traced()
    _raises("head.bias", TEST_REFUSAL, lambda: generate(traced, MLP(128), rules, SCALE, 1e-3, 1e-8,
                                                       premises=coefficient_premises(d), reference=traced.bases,
                                                       base_betas=(0.9, 0.95)))


def test_graph_model():
    g, d, refused = _routed()
    _raises("W_out", refused, lambda: GraphModel(g, d, parameterize(d, ADAM),
                                                Shape({"members": 4, "hidden": 4, "classes": 2, "top": 2},
                                                      {"width": 1, "experts": 1}, {})))


def test_depth_factors():
    _, d, refused = _routed(stack=True)
    law = depth_factors(d, ADAM, 2, 8)
    assert not any(name == "W_out" for name, _ in law.factors)
    assert ("W_out", "lr") in law.undetermined and refused in law.issues


def test_export_and_load():
    _, d, refused = _routed()
    data = json.loads(json.dumps(export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes={"width": 4})))
    assert data["parameters"]["W_out"]["refused"] == [refused]
    assert load_rules(data).rules["W_out"].refused == (refused,)


def test_format_table():
    _, d, refused = _routed()
    lines = format_table(parameterize(d, ADAM)).splitlines()
    assert lines[2].startswith("W_out!") and f"! W_out: not derived, not to be applied: {refused}" in lines


def test_rescaling_placements():
    _, d, refused = _routed()
    assert placements(d, ADAM) == NoPlacement(f"W_out: its coefficients are not derived: {refused}", False)


def test_compounding_exponents():
    _, d, refused = _routed()
    found = exponents(d, ADAM)["W_out"]
    undetermined = Undetermined(f"W_out: its coefficients are not derived: {refused}")
    assert (found.update, found.freeze, found.flush, found.eps) == (undetermined,) * 4


def test_seeded_escape_scaling():
    traced, d, rules = _traced()
    with pytest.raises(DerivationError, match=re.escape(f"head.bias: lambda is undetermined: its coefficients are not "
                                                        f"derived: {TEST_REFUSAL}")):
        escape_scaling(d, ADAM, "fc2.weight", "head.bias", rules)


def test_min_widths():
    traced, d, rules = _traced()
    _raises("head.bias", TEST_REFUSAL, lambda: min_widths_module(traced, SCALE, 2.0, 0.1, rules, d))


def test_coefficient_certificates():
    g, _, refused = _routed()
    _, targets, certificate = certify_derivation(lambda: derive_for(g, ADAM), ADAM, MultiplierFree())
    assert targets and all(t.reason == f"not derived: W_out: {refused}" and not t.entries for t in targets)
    assert certificate.coefs == []
