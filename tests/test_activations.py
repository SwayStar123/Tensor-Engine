from dataclasses import FrozenInstanceError, replace

import pytest

from tensor_engine.activations import (ACTIVATIONS, SCALE_CLASSES, USER_ACTIVATION_BINDING, Activation, Parameter,
                                       _Registry, claim_slots, resolve)
from tensor_engine.exponents import Mono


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
    slots = claim_slots(activation)
    for slot, label, argument in slots:
        claim = getattr(claims, label)
        covered = claim.activation if isinstance(claim.activation, tuple) else (claim.activation,)
        assert name in covered and slot in claim.activation_slots, (slot, claim.name)
        assert {variable for term in claim.terms for variable, _ in term} <= {argument}, (slot, claim.name)
        if slot == "forward" and activation.floored:
            assert claim.activation == name, (slot, claim.name)
        if slot == "backward" and label == "ACT_BACKWARD":
            assert f"backward_{name}" in dict(claim.constants), (slot, claim.name)
        if slot == "second moment":
            assert "second_moment" in dict(claim.constants)
        if slot not in ("second moment", "homogeneity"):
            assert claim.terms, (slot, claim.name)
    if activation.readout_bracket is not None:
        bracket = claims.CLAIMS[f"smooth_readout_bracket_{name}"]
        assert bracket.activation == name
        assert activation.readout_bracket.derivative in bracket.lean_identity

    x = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0], dtype=torch.float64)
    if activation.floored:
        x = x.abs() + 1
    actual = torch_ops.act(x, name)
    torch.testing.assert_close(actual, torch.as_tensor(activation.numpy(x.numpy())))
    reference = (getattr(torch, name, None) or getattr(torch.nn.functional, name, None)
                 or getattr(activations, name, None))
    if reference is not None:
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

    def rms(y):
        return y.square().mean().sqrt().item()

    def check_scaling(execute, label, argument, power):
        axis = Mono.of(width=power)
        reading = [axis] if label is None else getattr(claims, label).exponent(**{argument: axis})
        assert reading
        measured = rms(execute(256 ** power)) / rms(execute(65536 ** power))
        assert measured == pytest.approx(256 ** -float(max(r.get("width") for r in reading)), rel=0.03)

    forward = lambda scale: torch_ops.act(x * scale, name)
    for power in ((0,) if activation.floored else (-1, 1) if activation.scale == "homogeneous" else (-1,)):
        check_scaling(forward, activation.forward_claim, "x", power)
    inputs = x.requires_grad_()
    outputs = torch_ops.act(inputs, name)

    def backward(scale):
        return torch.autograd.grad(outputs, inputs, torch.full_like(outputs, scale), retain_graph=True)[0]

    for power in (-1, 1):
        check_scaling(backward, activation.backward_claim, "g", power)
    if activation.subgaussian_claims is not None:
        sg_forward, _, sg_backward = activation.subgaussian_claims
        check_scaling(forward, sg_forward, "x", -1)
        check_scaling(backward, sg_backward, "g", 1)


@pytest.mark.parametrize(("name", "slot", "label", "message"), [
    ("abs", "forward_claim", "EXPAND_FORWARD", "does not prove forward for 'abs'"),
    ("bounded_decay", "forward_claim", "ACT_SOFTPLUS_FORWARD", "does not prove forward for 'bounded_decay'"),
    ("tanh", "homogeneity_claim", "ACT_BOUNDED_FORWARD", "does not prove homogeneity for 'tanh'"),
    ("abs", "backward_claim", "", "has no claim '' for backward"),
])
def test_shipped_registration_rejects_unrelated_claims(name, slot, label, message):
    entry = replace(ACTIVATIONS[name], **{slot: label})
    registry = _Registry({**ACTIVATIONS.shipped, name: entry})
    with pytest.raises(TypeError, match=message):
        registry.validate_shipped()


@pytest.mark.parametrize(("field", "label", "message"), [
    ("forward_claim", "ACT_BACKWARD", "for forward.*supplies only 'x'"),
    ("backward_claim", "ACT_ABS_FORWARD", "for backward.*supplies only 'g'"),
    ("lipschitz_claim", "ACT_ABS_FORWARD", "for change.*supplies only 'dx'"),
    ("homogeneity_claim", "ACT_BACKWARD", "for homogeneity.*supplies only 'x'"),
    ("second_moment_claim", "BOUNDED_DECAY_FORWARD", "supplies no second_moment"),
    ("subgaussian_claims", ("ACT_EXP_SUBGAUSSIAN_FORWARD", "ACT_ABS_FORWARD", "ACT_EXP_SUBGAUSSIAN_BACKWARD"),
     "for sub-Gaussian change.*supplies only 'dx'"),
    ("forward_claim", "UNKNOWN_CLAIM", "has no claim 'UNKNOWN_CLAIM'"),
    ("backward_claim", "ORTHOGONAL_FULL_RANK_RMS", "supplies no exponent reading for backward"),
])
def test_a_user_binding_refuses_a_claim_the_slot_cannot_read(field, label, message):
    activation = ACTIVATIONS["exp" if field == "subgaussian_claims" else "abs"]
    with pytest.raises(TypeError, match=message):
        ACTIVATIONS["probe"] = replace(activation, **{field: label})
    assert "probe" not in ACTIVATIONS


def test_cannot_override_a_parameterized_member():
    with pytest.raises(ValueError, match="reserved for parameterized members"):
        ACTIVATIONS["leaky_relu@0.5"] = ACTIVATIONS["relu"]


@pytest.mark.parametrize("name", ACTIVATIONS.shipped)
def test_shipped_activations_cannot_be_replaced_or_removed(name):
    entry = ACTIVATIONS[name]
    with pytest.raises(TypeError, match="shipped activation.*immutable"):
        ACTIVATIONS[name] = entry
    with pytest.raises(TypeError, match="shipped activation.*immutable"):
        ACTIVATIONS.update({name: ACTIVATIONS["abs"]})
    with pytest.raises(TypeError, match="shipped activation.*immutable"):
        del ACTIVATIONS[name]
    with pytest.raises(TypeError, match="shipped activation.*immutable"):
        ACTIVATIONS.pop(name)
    assert ACTIVATIONS[name] is entry


def test_shipped_family_endpoints_and_factory_cannot_be_changed():
    family = ACTIVATIONS["leaky_relu"]
    with pytest.raises(FrozenInstanceError):
        family.parameter = None
    with pytest.raises(FrozenInstanceError):
        family.parameter.ends = ((0.0, "abs"),)
    with pytest.raises(FrozenInstanceError):
        family.parameter.member = lambda _: ACTIVATIONS["abs"]
    with pytest.raises(AttributeError):
        ACTIVATIONS.shipped = {}


def test_capped_activation_does_not_claim_strict_monotonicity():
    import torch

    decay = ACTIVATIONS["bounded_decay"]
    outputs = decay.torch(torch.tensor([-100.0, -200.0], dtype=torch.float64))
    assert outputs[0] == outputs[1]
    assert not decay.strictly_monotone


def test_user_parameter_member_refuses_a_claim_the_slot_cannot_read(monkeypatch):
    family = ACTIVATIONS["leaky_relu"]
    invalid = replace(family, backward_claim="ACT_ABS_FORWARD")
    monkeypatch.setitem(ACTIVATIONS, "probe", replace(family, parameter=replace(family.parameter,
                                                                          member=lambda _: invalid)))
    with pytest.raises(TypeError, match="'probe@0.5'.*for backward.*supplies only 'g'"):
        ACTIVATIONS["probe@0.5"]


def test_user_family_refuses_rebound_endpoints_even_before_their_first_read(monkeypatch):
    import torch

    from tensor_engine.errors import DerivationError

    family = ACTIVATIONS["leaky_relu"]
    ends = ((0.0, "endpoint_probe"), (1.0, "endpoint_probe"))
    monkeypatch.setitem(ACTIVATIONS, "endpoint_probe", ACTIVATIONS["abs"])
    monkeypatch.setitem(ACTIVATIONS, "family_probe", replace(family, parameter=replace(family.parameter, ends=ends)))
    x = torch.tensor([-1.0])
    assert resolve(ACTIVATIONS["family_probe@0"].torch)(x).item() == 1.0

    del ACTIVATIONS["endpoint_probe"]
    with pytest.raises(DerivationError, match="endpoint binding 'endpoint_probe' changed after family registration"):
        ACTIVATIONS["family_probe@0"]
    ACTIVATIONS["endpoint_probe"] = ACTIVATIONS["identity"]
    assert resolve(ACTIVATIONS["endpoint_probe"].torch)(x).item() == -1.0
    for endpoint in ("family_probe@0", "family_probe@1"):
        with pytest.raises(DerivationError, match="endpoint binding 'endpoint_probe' changed after family registration"):
            ACTIVATIONS[endpoint]


def _graph_with_activation(name):
    from tensor_engine.graph import Graph

    graph = Graph()
    x = graph.input("x", graph.dim("in"), encoding="dense")
    h = graph.linear(x, graph.dim("hidden", width=1), "W")
    activation = graph.act(h, name, "activation")
    graph.loss(graph.linear(activation, graph.dim("out"), "head"))
    return graph, activation.producer


def test_a_user_family_selects_the_resolved_members_rule_and_executor(monkeypatch):
    import torch

    from tensor_engine.claims.core import claims_computed, regimes_read
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    family = replace(ACTIVATIONS["sigmoid"], parameter=Parameter(
        "value", 0.25, 0.0, 1.0, "s", (), lambda _: ACTIVATIONS["abs"]))
    monkeypatch.setitem(ACTIVATIONS, "probe_family", family)
    graph = Graph()
    x = graph.input("x", graph.dim("in"))
    act = graph.act(x, "probe_family", value=0.5).producer
    primitive = of(act)
    example = torch.tensor([-1.0, 1.0])
    torch.testing.assert_close(primitive.run(act, [example], None, None), example.abs())
    small = Mono.of(width=-1)
    with claims_computed() as credited, regimes_read(None) as regimes:
        assert primitive.forward(act, [small], None, None) == [small]
    assert not credited
    assert regimes and set(regimes) == {(None, USER_ACTIVATION_BINDING)}


def test_a_user_family_member_requires_its_own_input_domain(monkeypatch):
    from tensor_engine.errors import DerivationError
    from tensor_engine.graph import Graph

    family = replace(ACTIVATIONS["sigmoid"], parameter=Parameter(
        "value", 0.25, 0.0, 1.0, "s", (), lambda _: ACTIVATIONS["sqrt"]))
    monkeypatch.setitem(ACTIVATIONS, "probe_family", family)
    graph = Graph()
    x = graph.input("x", graph.dim("in"))
    with pytest.raises(DerivationError, match="no positive floor"):
        graph.act(x, "probe_family", value=0.5)


def test_a_user_family_option_does_not_hide_a_shipped_variant(monkeypatch):
    from types import SimpleNamespace

    from torch.nn.functional import gelu

    from tensor_engine.activations import traced_functions
    from tensor_engine.frontend import _activation

    entry = replace(ACTIVATIONS["gelu"], options=(("other", True),), parameter=Parameter(
        "approximate", 0.25, 0.0, 1.0, "s", (), lambda _: ACTIVATIONS["gelu"]))
    monkeypatch.setitem(ACTIVATIONS, "probe_family", entry)
    assert _activation(SimpleNamespace(name="gelu"), traced_functions()[gelu], (("approximate", "tanh"),)) == (
        "gelu_tanh", {})


def test_a_traced_user_family_endpoint_keeps_its_binding(monkeypatch):
    import torch
    from torch import nn

    from tensor_engine import derive
    from tensor_engine.frontend import trace

    # ELU at alpha = 0 agrees with ReLU, including its derivative at zero.
    family = replace(ACTIVATIONS["relu"], modules=("torch.nn.ELU",), functions=(), methods=(),
                     parameter=Parameter("alpha", 1.0, 0.0, 2.0, "a", ((0.0, "relu"),),
                                         lambda _: ACTIVATIONS["relu"]))
    monkeypatch.setitem(ACTIVATIONS, "probe_family", family)

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(2, width), nn.ELU(alpha=0.0), nn.Linear(width, 2))

        def forward(self, x):
            return self.layers(x)

    x = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    traced = trace(Model, lambda _: (x,), (2, 4), {"x": "BF"}, check=True)
    (op,) = (op for op in traced.graph.ops if op.kind == "act")
    assert op.attrs["fn"] == "probe_family@0.0"
    derivation = derive(traced.graph)
    assert USER_ACTIVATION_BINDING in derivation.stated
    assert "act_relu_forward" not in derivation.claims_read


@pytest.mark.parametrize(("source", "slot", "label"), [
    ("identity", "forward_claim", "BOUNDED_DECAY_FORWARD"),
    ("bounded_decay", "forward_claim", "EXPAND_FORWARD"),
    ("relu", "homogeneity_claim", "ACT_ABS_FORWARD"),
])
def test_runtime_registration_refuses_unrelated_claims(source, slot, label):
    activation = replace(ACTIVATIONS[source], **{slot: label})
    with pytest.raises(TypeError, match="does not prove"):
        ACTIVATIONS["probe"] = activation
    assert "probe" not in ACTIVATIONS


def test_runtime_claim_bindings_are_stated_and_uncredited(monkeypatch):
    from tensor_engine import claims, derive
    from tensor_engine.claims.core import claims_computed, regimes_read
    from tensor_engine.netsor import Outside
    from tensor_engine.primitives import of

    name, activation = "probe", ACTIVATIONS["abs"]
    monkeypatch.setitem(ACTIVATIONS, name, activation)
    graph, op = _graph_with_activation(name)
    derivation = derive(graph)
    assert USER_ACTIVATION_BINDING in derivation.stated
    assert derivation.claims_read.isdisjoint(getattr(claims, claim).name for _, claim, _ in claim_slots(activation))
    with claims_computed() as credited, regimes_read(None) as regimes:
        instruction = of(op).netsor(op, None)
    assert isinstance(instruction, Outside)
    assert "no proved Lipschitz constant for user activation" in instruction.reason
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
    for r in (3.0, 0.0):
        with claims_computed() as credited, regimes_read(None) as regimes:
            assert constants.act_rms(name, r) == r
        assert not credited
        assert set(regimes) == {(None, USER_ACTIVATION_BINDING)}
    assert constants.act_moment(name, 1) == constants.act_moment("abs", 1)


@pytest.mark.parametrize("spelling", ["module", "function", "method"])
def test_a_checked_shipped_trace_keeps_its_binding(monkeypatch, spelling):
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
    relu = ACTIVATIONS["relu"]
    alias = replace(ACTIVATIONS["abs"], modules=relu.modules, functions=relu.functions, methods=relu.methods)
    monkeypatch.setitem(ACTIVATIONS, "relu_alias", alias)
    traced = trace(Model, lambda _: (x,), (2, 4), {"x": "BF"}, check=True)
    (activation,) = (op for op in traced.graph.ops if op.kind == "act")
    assert activation.attrs["fn"] == "relu"
    shipped = derive(traced.graph)
    assert "act_relu_forward" in shipped.claims_read
    assert USER_ACTIVATION_BINDING not in shipped.stated

    with pytest.raises(TypeError, match="shipped activation.*immutable"):
        ACTIVATIONS["relu"] = ACTIVATIONS["abs"]
    torch.testing.assert_close(torch_ops.act(x, activation.attrs["fn"]), x.relu())


def test_frontend_traces_a_new_registry_entry(monkeypatch):
    import numpy as np
    import torch
    from torch import nn

    from tensor_engine.frontend import trace
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives import of

    probe = Activation("bounded_input", nn.functional.elu, lambda x: np.where(x > 0, x, np.expm1(x)),
                       modules=("torch.nn.ELU",), lipschitz=1.0, magnitude=(0.0, 1.0, None))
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
    with pytest.raises(TypeError, match="already registered"):
        ACTIVATIONS["probe"] = ACTIVATIONS["abs"]
    del ACTIVATIONS["probe"]
    ACTIVATIONS["probe"] = ACTIVATIONS["abs"]
    with pytest.raises(DerivationError, match="binding 'probe' changed after graph construction"):
        of(activation).run(activation, [x], None, None)


def test_trace_refuses_a_wider_build_selecting_a_user_activation(monkeypatch):
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace

    entry = Activation("bounded_input", lambda x: F.softplus(x, beta=2),
                       lambda x: np.where(2 * x > 20, x, np.logaddexp(0, 2 * x) / 2),
                       functions=("torch.nn.functional.softplus",), options=(("beta", 2),), zero_at_zero=False,
                       lipschitz=1.0, magnitude=(1.0, 1.0, None))
    monkeypatch.setitem(ACTIVATIONS, "softplus_beta_two", entry)

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.hidden = nn.Linear(2, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)
            self.beta = 1 if width == 2 else 2

        def forward(self, x):
            return self.head(F.softplus(self.hidden(x), beta=self.beta))

    with pytest.raises(FrontendError, match="activation resolution differs between builds.*softplus_beta_two"):
        trace(Model, lambda _: (torch.zeros(2, 2),), (2, 4), {"x": "BF"}, check=True)


@pytest.mark.parametrize("spelling", ["function", "module"])
def test_trace_refuses_different_members_of_one_activation_family(spelling):
    import torch
    from torch import nn

    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.hidden = nn.Linear(2, width)
            self.head = nn.Linear(width, 2)
            self.slope = 0.25 if width == 2 else 0.5
            self.activation = nn.LeakyReLU(self.slope)

        def forward(self, x):
            h = self.hidden(x)
            y = self.activation(h) if spelling == "module" else nn.functional.leaky_relu(h, self.slope)
            return self.head(y)

    with pytest.raises(FrontendError, match=r"activation resolution differs between builds.*@0\.25.*@0\.5"):
        trace(Model, lambda _: (torch.ones(2, 2),), (2, 4), {"x": "BF"})


@pytest.mark.parametrize("base_activation", [False, True])
def test_trace_refuses_switching_between_activation_and_other_module(base_activation):
    import torch
    from torch import nn

    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.hidden = nn.Linear(2, width)
            self.head = nn.Linear(width, 2)
            self.layer = nn.ReLU() if (width == 2) == base_activation else nn.Dropout(0.0)

        def forward(self, x):
            return self.head(self.layer(self.hidden(x)))

    with pytest.raises(FrontendError, match="activation operation differs between builds"):
        trace(Model, lambda _: (torch.ones(2, 2),), (2, 4), {"x": "BF"})


def test_trace_refuses_an_activation_method_with_a_different_input_between_builds():
    import torch
    from torch import nn

    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.left = nn.Linear(2, width)
            self.right = nn.Linear(2, width)
            self.head = nn.Linear(width, 2)
            self.use_left = width == 2

        def forward(self, x):
            left, right = self.left(x), self.right(x)
            y = (left if self.use_left else right).relu()
            return self.head(y + left + right)

    with pytest.raises(FrontendError, match="activation resolution differs between builds.*left.*right"):
        trace(Model, lambda _: (torch.ones(2, 2),), (2, 4), {"x": "BF"})


@pytest.mark.parametrize("input_rms", [-1.0, float("inf"), float("nan")])
def test_exact_activation_moment_refuses_invalid_input_rms(input_rms):
    from tensor_engine.constants import act_rms

    with pytest.raises(ValueError, match="input RMS must be finite and nonnegative"):
        act_rms("abs", input_rms)


def test_fx_refuses_formula_that_would_lower_to_a_different_binding(monkeypatch):
    import torch

    from tensor_engine.errors import FrontendError
    from tensor_engine.fx_rewrites import canonical_activations

    formula = lambda x: x.relu()
    monkeypatch.setitem(ACTIVATIONS, "probe_formula", replace(ACTIVATIONS["abs"], formulas=(formula,)))
    traced = torch.fx.symbolic_trace(formula)
    assert traced(torch.tensor([1.0])).item() == 1.0
    assert traced(torch.tensor([-1.0])).item() == 0.0
    with pytest.raises(FrontendError, match="formula for 'probe_formula' has no unambiguous registry call"):
        canonical_activations(traced)


def test_fx_activation_formula_requires_matching_keywords_and_operand_order(monkeypatch):
    import torch

    from tensor_engine.fx_rewrites import canonical_activations

    def identity(x):
        return x

    def formula(x):
        return torch.add(x, x.neg(), alpha=0)

    monkeypatch.setitem(ACTIVATIONS, "formula_probe", replace(ACTIVATIONS["identity"],
                                                            functions=(identity,), formulas=(formula,)))
    x = torch.tensor([2.0])
    for source in (lambda x: torch.add(x, x.neg()),
                   lambda x: torch.add(x, x.neg(), alpha=1),
                   lambda x: torch.add(x.neg(), x, alpha=0), formula):
        traced = torch.fx.symbolic_trace(source)
        expected = traced(x)
        canonical_activations(traced)
        assert any(n.target is identity for n in traced.graph.nodes) is (source is formula)
        torch.testing.assert_close(traced(x), expected)


def test_fx_refuses_a_placeholder_only_activation_formula(monkeypatch):
    import torch

    from tensor_engine.errors import FrontendError
    from tensor_engine.fx_rewrites import canonical_activations

    def identity(x):
        return x

    monkeypatch.setitem(ACTIVATIONS, "bare_formula", replace(ACTIVATIONS["identity"],
                                                           functions=(identity,), formulas=(identity,)))
    traced = torch.fx.symbolic_trace(lambda x: x + 1)
    with pytest.raises(FrontendError, match="activation formula for 'bare_formula' is only a placeholder"):
        canonical_activations(traced)
    traced.graph.lint()


def test_trace_refuses_mixing_a_primitive_call_and_a_rewritten_activation(monkeypatch):
    import torch
    from torch import nn
    from torch.nn import functional as F

    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace

    def formula(x):
        return torch.add(x, x, alpha=0)

    entry = replace(ACTIVATIONS["identity"], functions=("torch.nn.functional.dropout",),
                    options=(("p", 0.0),), formulas=(formula,))
    monkeypatch.setitem(ACTIVATIONS, "formula_probe", entry)

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.hidden = nn.Linear(2, width)
            self.head = nn.Linear(width, 2)
            self.direct = width == 2

        def forward(self, x):
            h = self.hidden(x)
            return self.head(F.dropout(h, p=0.0) if self.direct else formula(h))

    with pytest.raises(FrontendError, match="activation operation differs between builds"):
        trace(Model, lambda _: (torch.ones(2, 2),), (2, 4), {"x": "BF"})


def test_fx_refuses_unbound_positional_activation_options(monkeypatch):
    from torch import fx

    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import _feature_activation

    monkeypatch.setitem(ACTIVATIONS, "probe_method", replace(ACTIVATIONS["tanh"], methods=("probe_method",)))
    graph = fx.Graph()
    call = graph.call_method("probe_method", (graph.placeholder("x"), 0.5))
    with pytest.raises(FrontendError, match="unsupported positional activation options for 'probe_method'"):
        _feature_activation(call, {})


def _sample_activation(x, value=0.25):
    return x if value == 0.5 else x.tanh()


@pytest.mark.parametrize("value", [0.25, 0.5])
def test_feature_map_tail_uses_the_executed_family_member(monkeypatch, value):
    import torch
    from torch import nn

    from tensor_engine.claims.core import regimes_read
    from tensor_engine.errors import DerivationError
    from tensor_engine.frontend import trace
    from tensor_engine.primitives.base import bounded, entry_tail

    family = replace(ACTIVATIONS["tanh"], modules=(), functions=(f"{__name__}._sample_activation",), methods=(),
                     parameter=Parameter("value", 0.25, 0.0, 1.0, "s", (), lambda _: ACTIVATIONS["identity"]))
    monkeypatch.setitem(ACTIVATIONS, "probe_feature_map", family)

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.fc = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            features = _sample_activation(x.unsqueeze(-1).expand(-1, self.width), value)
            return self.fc(features)

    traced = trace(Model, lambda _: (torch.tensor([1.0, 2.0]),), (2, 4), {"x": "B"})
    graph = traced.graph
    (feature,) = (t for t in graph.tensors.values() if t.origin in ("fixed_map", "capped_map"))
    assert feature.origin == ("fixed_map" if value == 0.5 else "capped_map")
    assert USER_ACTIVATION_BINDING in graph.stated
    with regimes_read(None) as premises:
        assert bounded(entry_tail(feature)) == (value == 0.25)
    assert premises == [(None, USER_ACTIVATION_BINDING)]
    if value == 0.5:
        with pytest.raises(DerivationError, match="neither a bounded range nor a sub-Gaussian law"):
            graph.act(feature, "exp")
    del ACTIVATIONS["probe_feature_map"]
    ACTIVATIONS["probe_feature_map"] = family
    with pytest.raises(DerivationError, match="changed after graph construction"):
        entry_tail(feature)


def test_memoized_entry_bounds_recheck_the_activation_binding(monkeypatch):
    from tensor_engine import rule_memo
    from tensor_engine.claims.core import regimes_read
    from tensor_engine.errors import DerivationError
    from tensor_engine.graph import Graph
    from tensor_engine.primitives.base import bounded, entry_floor, entry_tail, POSITIVE

    name = "probe_bounded"
    monkeypatch.setitem(ACTIVATIONS, name, ACTIVATIONS["bounded_decay"])
    graph = Graph()
    x = graph.input("x", graph.dim("features"))
    y = graph.act(x, name)
    shifted = graph.offset(y, "shifted", value=1.0)
    with rule_memo.scope():
        for _ in range(2):
            with regimes_read(None) as premises:
                assert bounded(entry_tail(shifted))
                assert entry_floor(shifted) == POSITIVE
            assert set(premises) == {(None, USER_ACTIVATION_BINDING)}
        del ACTIVATIONS[name]
        ACTIVATIONS[name] = ACTIVATIONS["identity"]
        for read in (entry_tail, entry_floor):
            with pytest.raises(DerivationError, match="changed after graph construction"):
                read(shifted)


def test_memoized_forward_refuses_a_stale_activation_binding(monkeypatch):
    from types import SimpleNamespace

    from tensor_engine import rule_memo
    from tensor_engine.errors import DerivationError
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    name = "probe_memo"
    monkeypatch.setitem(ACTIVATIONS, name, ACTIVATIONS["abs"])
    graph = Graph()
    op = graph.act(graph.input("x", graph.dim("features")), name).producer
    scale = Mono.of(width=-1)
    ctx = SimpleNamespace(assumptions=None, channel=None, deviation_axis=None)
    computed = []

    def forward(*args):
        computed.append(op)
        return of(op).forward(*args)

    def read():
        return rule_memo.forward_terms(forward, op, [scale], None, ctx)

    with rule_memo.scope():
        assert read() == read() == [scale]
        assert computed == [op]
        del ACTIVATIONS[name]
        ACTIVATIONS[name] = ACTIVATIONS["identity"]
        with pytest.raises(DerivationError, match="changed after graph construction"):
            read()


def test_netsor_reads_the_leaky_relu_family_bound_at_an_interior_member():
    from tensor_engine import claims
    from tensor_engine.claims.core import claims_computed
    from tensor_engine.graph import Graph
    from tensor_engine.netsor import Nonlin
    from tensor_engine.primitives import of

    graph = Graph()
    x = graph.input("x", graph.dim("features"))
    op = graph.act(x, "leaky_relu", negative_slope=0.5).producer
    constant = claims.ACT_LIPSCHITZ.value("lipschitz_leaky_relu")
    with claims_computed() as read:
        instruction = of(op).netsor(op, None)
    assert instruction == Nonlin("leaky_relu@0.5", constant, 0.0, None)
    assert claims.ACT_LIPSCHITZ.name in read


def test_scale_reads_use_the_user_ops_forward_regime(monkeypatch):
    from tensor_engine.graph import Graph
    from tensor_engine.primitives import of

    monkeypatch.setitem(ACTIVATIONS, "probe_tanh", ACTIVATIONS["tanh"])
    graph = Graph()
    x = graph.input("x", graph.dim("features"))
    scale = graph.scale(x, None, name="scale")
    shipped = graph.act(scale, "tanh")
    user = graph.act(scale, "probe_tanh")
    for result in (shipped, user):
        (regime,) = of(result.producer).regime_reads(result.producer)
        assert regime.input_index == 0
    assert graph._scale_reads()[id(scale)] == {
        (id(shipped.producer), 0, True), (id(user.producer), 0, True),
    }
