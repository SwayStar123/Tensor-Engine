from dataclasses import replace

import pytest

from tensor_engine.activations import ACTIVATIONS, SCALE_CLASSES, Activation


def test_an_unknown_scale_class_is_rejected():
    relu = ACTIVATIONS["relu"]
    assert relu.scale in SCALE_CLASSES
    with pytest.raises(ValueError, match="not one of"):
        Activation("homogenous", relu.torch, relu.numpy, lipschitz=relu.lipschitz, magnitude=relu.magnitude)


@pytest.mark.parametrize("field", ["forward_claim", "second_moment_claim", "homogeneity_claim",
                                   "lipschitz_claim", "backward_claim"])
def test_activation_claim_refuses_a_different_operation(field):
    probe = replace(ACTIVATIONS["relu"], **{field: "ACT_ABS_FORWARD"})
    with pytest.raises(ValueError, match="'probe'.*'act_abs_forward'.*execute 'abs'"):
        ACTIVATIONS.update(probe=probe)
    assert "probe" not in ACTIVATIONS


def test_subgaussian_claim_refuses_a_different_operation():
    probe = replace(ACTIVATIONS["exp"], subgaussian_claims=("ACT_ABS_FORWARD",) * 3)
    with pytest.raises(ValueError, match="'probe'.*'act_abs_forward'.*execute 'abs'"):
        ACTIVATIONS["probe"] = probe


@pytest.mark.parametrize("field", ["torch", "numpy", "parameter"])
def test_replacement_cannot_keep_a_claim_when_execution_changes(field):
    shipped = ACTIVATIONS["abs"]
    probe = replace(shipped, **{field: getattr(ACTIVATIONS["leaky_relu"], field)})
    with pytest.raises(ValueError, match="'abs'.*'act_abs_forward'.*execute 'abs'"):
        ACTIVATIONS["abs"] = probe
    assert ACTIVATIONS["abs"] is shipped


def test_readout_bracket_refuses_a_different_operation():
    shipped = ACTIVATIONS["gelu"]
    with pytest.raises(ValueError, match="'gelu'.*'smooth_readout_bracket_gelu'.*execute 'gelu'"):
        ACTIVATIONS["gelu"] = replace(shipped, torch=ACTIVATIONS["silu"].torch)
    with pytest.raises(ValueError, match="'gelu'.*no matching readout bracket claim"):
        ACTIVATIONS["gelu"] = replace(shipped, readout_bracket=ACTIVATIONS["silu"].readout_bracket)
    assert ACTIVATIONS["gelu"] is shipped


def test_cannot_override_a_parameterized_member():
    with pytest.raises(ValueError, match="reserved for parameterized members"):
        ACTIVATIONS["leaky_relu@0.5"] = ACTIVATIONS["relu"]


def test_parameter_factory_cannot_return_an_unbound_claim(monkeypatch):
    family = ACTIVATIONS["leaky_relu"]
    probe = replace(ACTIVATIONS["relu"], second_moment_claim="ACT_ABS_FORWARD")
    monkeypatch.setitem(ACTIVATIONS, "probe", replace(
        family, forward_claim=None, parameter=replace(family.parameter, member=lambda _: probe)))
    with pytest.raises(ValueError, match="'probe@0.5'.*'act_abs_forward'.*execute 'abs'"):
        ACTIVATIONS["probe@0.5"]


def test_bound_claim_uses_the_registered_operation(monkeypatch):
    import torch

    from tensor_engine import constants, torch_ops

    name = "probe"
    monkeypatch.setitem(ACTIVATIONS, name, ACTIVATIONS["abs"])
    x = torch.tensor([-2.0, 1.0])
    assert torch.equal(torch_ops.act(x, name), x.abs())
    assert constants.act_rms(name, 3.0) == 3.0
    assert constants.act_rms(name, 0.0) == 0.0
    assert constants.act_moment(name, 1) == constants.act_moment("abs", 1)


def test_graph_refuses_an_identity_claiming_bounded_decay(monkeypatch):
    from tensor_engine.graph import Graph

    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    probe = replace(ACTIVATIONS["identity"], forward_claim="BOUNDED_DECAY_FORWARD")
    with pytest.raises(ValueError, match="'probe'.*'bounded_decay_forward'.*execute 'bounded_decay'"):
        monkeypatch.setitem(ACTIVATIONS, "probe", probe)
        g.act(x, "probe", "gate")
    assert "gate" not in g.tensors


@pytest.mark.parametrize("name", ["abs", "sigmoid"])
def test_graph_refuses_a_forward_claim_for_backward(monkeypatch, name):
    from tensor_engine.graph import Graph

    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    activation = ACTIVATIONS[name]
    probe = replace(activation, backward_claim=activation.forward_claim)
    with pytest.raises(ValueError, match="for backward.*'g'"):
        monkeypatch.setitem(ACTIVATIONS, "probe", probe)
        g.act(x, "probe", "result")
    assert "result" not in g.tensors


@pytest.mark.parametrize("updates", [{"modules": ("torch.nn.ReLU",)}, {"options": (("inplace", True),)}])
def test_claim_bound_activation_refuses_foreign_trace_bindings(updates):
    with pytest.raises(ValueError, match="'probe'.*'abs'"):
        ACTIVATIONS["probe"] = replace(ACTIVATIONS["abs"], **updates)


@pytest.mark.parametrize("spelling", ["module", "function", "method"])
def test_frontend_refuses_a_relu_whose_registry_entry_now_executes_abs(monkeypatch, spelling):
    import torch
    from torch import nn

    from tensor_engine.frontend import FrontendError, trace

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = nn.ReLU()

        def forward(self, x):
            if spelling == "module":
                return self.activation(x)
            if spelling == "function":
                return torch.relu(x)
            return x.relu()

    x = torch.tensor([[-1.0], [1.0]])
    traced = trace(lambda _: Model(), lambda _: (x,), (2, 4), {"x": "BF"}, check=True)
    assert any(op.kind == "act" and op.attrs["fn"] == "relu" for op in traced.graph.ops)
    monkeypatch.setitem(ACTIVATIONS, "relu", ACTIVATIONS["abs"])
    with pytest.raises(FrontendError, match="(?i)relu"):
        trace(lambda _: Model(), lambda _: (x.abs(),), (2, 4), {"x": "BF"}, check=False)


@pytest.mark.parametrize("input_rms", [-1.0, float("inf"), float("nan")])
def test_exact_activation_moment_refuses_invalid_input_rms(input_rms):
    from tensor_engine.constants import act_rms

    with pytest.raises(ValueError, match="input RMS must be finite and nonnegative"):
        act_rms("abs", input_rms)
