from dataclasses import replace

import pytest

from tensor_engine.activations import (ACTIVATIONS, SCALE_CLASSES, USER_ACTIVATION_BINDING, Activation,
                                       claim_slots, resolve)


def test_an_unknown_scale_class_is_rejected():
    relu = ACTIVATIONS["relu"]
    assert relu.scale in SCALE_CLASSES
    with pytest.raises(ValueError, match="not one of"):
        Activation("homogenous", relu.torch, relu.numpy, lipschitz=relu.lipschitz, magnitude=relu.magnitude)


@pytest.mark.parametrize("name", ACTIVATIONS.shipped)
def test_shipped_claims_bind_to_the_executed_activation(name):
    import torch

    from tensor_engine import activations, claims, torch_ops

    activation = ACTIVATIONS.shipped[name]
    specific = activation.readout_bracket is not None
    for slot, label, argument in claim_slots(activation):
        claim = getattr(claims, label)
        assert claim.activation is None or claim.activation == name, (slot, claim.name)
        specific |= claim.activation is not None
        assert {variable for term in claim.terms for variable, _ in term} <= {argument}, (slot, claim.name)
        if slot == "second moment":
            assert "second_moment" in dict(claim.constants)
    if activation.readout_bracket is not None:
        bracket = claims.CLAIMS[f"smooth_readout_bracket_{name}"]
        assert bracket.activation == name
        assert activation.readout_bracket.derivative in bracket.lean_identity

    x = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0], dtype=torch.float64)
    if activation.floored:
        x = x.abs() + 1
    actual = torch_ops.act(x, name)
    torch.testing.assert_close(actual, torch.as_tensor(activation.numpy(x.numpy())))
    if specific:
        reference = (getattr(torch, name, None) or getattr(torch.nn.functional, name, None)
                     or getattr(activations, name))
        torch.testing.assert_close(actual, reference(x))
    options = dict(activation.options)
    for ref in activation.modules:
        torch.testing.assert_close(actual, resolve(ref)(**options)(x))
    for ref in activation.functions:
        torch.testing.assert_close(actual, resolve(ref)(x, **options))
    for formula in activation.formulas:
        torch.testing.assert_close(actual, formula(x))
    for method in activation.methods:
        torch.testing.assert_close(actual, getattr(x, method)(**options))


@pytest.mark.parametrize(("field", "label", "message"), [
    ("forward_claim", "ACT_BACKWARD", "for forward.*supplies only 'x'"),
    ("backward_claim", "ACT_ABS_FORWARD", "for backward.*supplies only 'g'"),
    ("lipschitz_claim", "ACT_ABS_FORWARD", "for change.*supplies only 'dx'"),
    ("homogeneity_claim", "ACT_BACKWARD", "for homogeneity.*supplies only 'x'"),
    ("second_moment_claim", "BOUNDED_DECAY_FORWARD", "supplies no second_moment"),
    ("subgaussian_claims", ("ACT_EXP_SUBGAUSSIAN_FORWARD", "ACT_ABS_FORWARD", "ACT_EXP_SUBGAUSSIAN_BACKWARD"),
     "for sub-Gaussian change.*supplies only 'dx'"),
    ("forward_claim", "UNKNOWN_CLAIM", "has no claim 'UNKNOWN_CLAIM'"),
])
def test_a_user_binding_refuses_a_claim_the_slot_cannot_read(field, label, message):
    activation = ACTIVATIONS["exp" if field == "subgaussian_claims" else "abs"]
    with pytest.raises(TypeError, match=message):
        ACTIVATIONS["probe"] = replace(activation, **{field: label})
    assert "probe" not in ACTIVATIONS


def test_cannot_override_a_parameterized_member():
    with pytest.raises(ValueError, match="reserved for parameterized members"):
        ACTIVATIONS["leaky_relu@0.5"] = ACTIVATIONS["relu"]


def test_user_parameter_member_refuses_a_claim_the_slot_cannot_read(monkeypatch):
    family = ACTIVATIONS["leaky_relu"]
    invalid = replace(family, backward_claim="ACT_ABS_FORWARD")
    monkeypatch.setitem(ACTIVATIONS, "probe", replace(family, parameter=replace(family.parameter,
                                                                          member=lambda _: invalid)))
    with pytest.raises(TypeError, match="'probe@0.5'.*for backward.*supplies only 'g'"):
        ACTIVATIONS["probe@0.5"]


def _graph_with_activation(name):
    from tensor_engine.graph import Graph

    graph = Graph()
    x = graph.input("x", graph.dim("in"), encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1), "W")
    activation = graph.act(h, name, "activation")
    graph.loss(graph.linear(activation, graph.dim("out"), "head"))
    return graph, activation.producer


@pytest.mark.parametrize(("name", "source", "slot", "label"), [
    ("probe", "identity", "forward_claim", "BOUNDED_DECAY_FORWARD"),
    ("bounded_decay", "bounded_decay", "forward_claim", "EXPAND_FORWARD"),
    ("relu", "relu", "homogeneity_claim", "BOUNDED_DECAY_FORWARD"),
])
def test_runtime_claim_bindings_are_stated_and_uncredited(monkeypatch, name, source, slot, label):
    from tensor_engine import claims, derive
    from tensor_engine.claims.core import claims_computed, regimes_read
    from tensor_engine.primitives import of

    activation = replace(ACTIVATIONS[source], **{slot: label})
    monkeypatch.setitem(ACTIVATIONS, name, activation)
    graph, op = _graph_with_activation(name)
    derivation = derive(graph)
    assert USER_ACTIVATION_BINDING in derivation.stated
    assert derivation.claims_read.isdisjoint(getattr(claims, claim).name for _, claim, _ in claim_slots(activation))
    if label == "EXPAND_FORWARD":
        assert label not in of(op).rule_set.claims("forward")
    if slot == "homogeneity_claim":
        with claims_computed() as credited, regimes_read(None) as regimes:
            instruction = of(op).netsor(op, None)
        assert instruction.homogeneity == label
        assert credited == set()
        assert regimes == [(None, USER_ACTIVATION_BINDING)]


def test_runtime_alias_executes_and_reads_its_moment_as_stated(monkeypatch):
    import torch

    from tensor_engine import constants, torch_ops
    from tensor_engine.claims.core import claims_computed, regimes_read

    name = "probe"
    monkeypatch.setitem(ACTIVATIONS, name, ACTIVATIONS["abs"])
    x = torch.tensor([-2.0, 1.0])
    torch.testing.assert_close(torch_ops.act(x, name), x.abs())
    with claims_computed() as credited, regimes_read(None) as regimes:
        assert constants.act_rms(name, 3.0) == 3.0
        assert constants.act_rms(name, 0.0) == 0.0
    assert credited == set()
    assert regimes == [(None, USER_ACTIVATION_BINDING)] * 2
    assert constants.act_moment(name, 1) == constants.act_moment("abs", 1)


@pytest.mark.parametrize("spelling", ["module", "function", "method"])
def test_a_traced_graph_reads_the_live_rebound_activation_as_stated(monkeypatch, spelling):
    import torch
    from torch import nn

    from tensor_engine import derive, torch_ops
    from tensor_engine.frontend import trace

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.hidden = nn.Linear(2, width, bias=False)
            self.activation = nn.ReLU()
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            h = self.hidden(x)
            if spelling == "module":
                y = self.activation(h)
            elif spelling == "function":
                y = torch.relu(h)
            else:
                y = h.relu()
            return self.head(y)

    x = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    traced = trace(Model, lambda _: (x,), (2, 4), {"x": "BF"}, check=True)
    (activation,) = (op for op in traced.graph.ops if op.kind == "act")
    assert activation.attrs["fn"] == "relu"
    shipped = derive(traced.graph)
    assert "act_relu_forward" in shipped.claims_read
    assert USER_ACTIVATION_BINDING not in shipped.stated

    monkeypatch.setitem(ACTIVATIONS, "relu", ACTIVATIONS["abs"])
    torch.testing.assert_close(torch_ops.act(x, activation.attrs["fn"]), x.abs())
    rebound = derive(traced.graph)
    assert USER_ACTIVATION_BINDING in rebound.stated
    assert rebound.claims_read.isdisjoint({"act_relu_forward", "act_abs_forward", "act_lipschitz", "act_backward"})


def test_frontend_traces_a_new_registry_entry(monkeypatch):
    import numpy as np
    import torch
    from torch import nn

    from tensor_engine.frontend import trace

    probe = replace(ACTIVATIONS["relu"], torch=nn.functional.elu,
                    numpy=lambda x: np.where(x > 0, x, np.expm1(x)),
                    modules=("torch.nn.ELU",), functions=(), methods=())
    monkeypatch.setitem(ACTIVATIONS, "probe", probe)

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(2, width), nn.ELU(), nn.Linear(width, 2))

        def forward(self, x):
            return self.layers(x)

    x = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    traced = trace(Model, lambda _: (x,), (2, 4), {"x": "BF"}, check=True)
    (activation,) = (op for op in traced.graph.ops if op.kind == "act")
    assert activation.attrs["fn"] == "probe"


@pytest.mark.parametrize("input_rms", [-1.0, float("inf"), float("nan")])
def test_exact_activation_moment_refuses_invalid_input_rms(input_rms):
    from tensor_engine.constants import act_rms

    with pytest.raises(ValueError, match="input RMS must be finite and nonnegative"):
        act_rms("abs", input_rms)
