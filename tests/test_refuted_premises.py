"""A stated premise the traced graph refutes is never the ground a coefficient is emitted on
(`tensor_engine.premise_decisions`): the rule takes the branch that does not need it (a parameter whose gradient is
identically zero is not stepped, `Derivation.unstepped`), or the coefficients resting on it are refused with the
premise named. One model per kind of premise; a control beside each keeps its coefficients."""
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, parameterize, trace
from tensor_engine.activations import bounded_decay
from tensor_engine.assumptions import GRADIENT_CUT_PARAMETER, LOSS_INVARIANT_PARAMETER, Decision
from tensor_engine.errors import DerivationError

NOT_STEPPED = {GRADIENT_CUT_PARAMETER.name, LOSS_INVARIANT_PARAMETER.name}


class Net(nn.Module):
    """``head(body(a(x), b(x)))``: two width-wide linears and a readout."""

    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.a = nn.Linear(8, width, bias=False)
        self.b = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(self.body(self.a(x), self.b(x)))


def _derived(body, optimizer=ADAM):
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))
    traced = trace(lambda width: Net(width, body), lambda model: (x,), widths=(4, 8), layouts={"x": "BF"},
                   objective=MSE)
    d = derive_for(traced.graph, optimizer)
    return d, parameterize(d, optimizer)


def _coefficients(d, rules, name) -> str | None:
    """Why ``name`` has no applicable coefficients (not stepped, or refused), or None where it has them."""
    if name in d.unstepped:
        assert rules[name].lr is None and rules[name].eps is None
        return "not stepped: " + (", ".join(s.name for s in d.unstepped[name]) or GRADIENT_CUT_PARAMETER.name)
    return "; ".join(rules[name].refused) or None


def _gradient(body, name):
    model = Net(64, body).double()
    model(torch.randn(32, 8, dtype=torch.float64)).square().mean().backward()
    return float(getattr(model, name).weight.grad.abs().max())


# name -> (body, the parameter whose executed gradient is exactly zero, the stated premises its rule rested on)
DEAD = {
    "consumer sum": (lambda a, b: (lambda h: h + (1 - h))(torch.tanh(a)) + torch.tanh(b), "a",
                     ("consumer-sum noncancellation",)),
    "activation off its active range": (lambda a, b: torch.relu(-torch.relu(a)) + torch.tanh(b), "a",
                                        ("activation gradient independence",)),
    "change terms": (lambda a, b: (lambda u: torch.exp(u) * torch.exp(-u))(torch.tanh(a)) + torch.tanh(b), "a",
                     ("change terms not anticorrelated",)),
    "disjoint supports": (lambda a, b: torch.relu(a) * torch.relu(-a) + torch.tanh(b), "a",
                          ("monomial small ball",)),
}

# the same shapes with the refuting structure removed: the premise may be stated, the coefficients stay
LIVE = {
    "consumer sum": lambda a, b: torch.tanh(a) + (1 - torch.tanh(b)),
    "activation off its active range": lambda a, b: torch.relu(-torch.tanh(a)) + torch.tanh(b),
    "change terms": lambda a, b: torch.exp(torch.tanh(a)) * torch.exp(-torch.tanh(b)),
    "disjoint supports": lambda a, b: torch.relu(a) * torch.relu(a) + torch.tanh(b),
}


@pytest.mark.parametrize("kind", DEAD)
def test_a_parameter_with_an_identically_zero_gradient_gets_no_coefficients(kind):
    body, dead, premises = DEAD[kind]
    assert _gradient(body, dead) < 1e-15      # the graph's own refutation, executed
    try:
        d, rules = _derived(body)
    except DerivationError as refusal:
        assert any(p in str(refusal) for p in premises) or "identically zero" in str(refusal)
        return
    why = _coefficients(d, rules, f"{dead}.weight")
    assert why is not None, f"{dead}.weight keeps lr {rules[f'{dead}.weight'].lr} on a refuted premise"
    assert any(p in why for p in (*premises, *NOT_STEPPED))
    assert not any(s.name in premises for s in d.param_stated.get(f"{dead}.weight", ()))
    assert _coefficients(d, rules, "b.weight") is None      # the live branch beside it keeps its rule


@pytest.mark.parametrize("kind", LIVE)
def test_the_same_shape_without_the_refuting_structure_keeps_its_coefficients(kind):
    assert _gradient(LIVE[kind], "a") > 0
    d, rules = _derived(LIVE[kind])
    for name in ("a.weight", "b.weight", "head.weight"):
        assert _coefficients(d, rules, name) is None
        assert rules[name].lr is not None


class Twice(nn.Module):
    """``head(h[:, i] - h[:, j])`` of ``h = tanh(inp(x))[:, picks]`` over positions."""

    def __init__(self, width, picks):
        super().__init__()
        self.picks = picks
        self.inp = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = torch.tanh(self.inp(x))[:, self.picks]
        return self.head(h[:, 0] - h[:, 1])


def _twice(picks):
    x = torch.randn(16, 4, 8, generator=torch.Generator().manual_seed(0))
    model = Twice(32, picks)
    model(x).square().mean().backward()
    executed = float(model.inp.weight.grad.abs().max())
    return executed, lambda: trace(lambda width: Twice(width, picks), lambda m: (x,), (32, 64), {"x": "BTF"})


def test_one_position_selected_twice_and_differenced_is_refused():
    """`correlated operands do not cancel` at a difference of the same entries of one tensor: identically zero, so
    nothing is trained and no coefficient is emitted."""
    executed, traced = _twice([0, 0])
    assert executed == 0.0
    with pytest.raises(DerivationError, match="identically zero|no trainable|zero gradient"):
        d = derive_for(traced().graph, ADAM)
        parameterize(d, ADAM)


def test_two_positions_differenced_keep_their_coefficients():
    executed, traced = _twice([0, 1])
    assert executed > 0
    d = derive_for(traced().graph, ADAM)
    rules = parameterize(d, ADAM)
    assert all(_coefficients(d, rules, name) is None for name in ("inp.weight", "head.weight"))


GATE = ("attained gate gradient", "attained gate change")


@pytest.mark.parametrize("shift, refuted", [(25.0, True), (0.0, False)])
def test_a_gate_whose_input_never_enters_its_premised_range_is_read_as_an_upper_bound(shift, refuted):
    """The gate premises place the input in [-1, 1] (gradient) and [-2, 2] (change); tanh(.) - 25 lies in [-26, -24]:
    decided failed, the rows resting on them read unattained and the parameter's gradient an upper bound."""
    d, rules = _derived(lambda a, b: bounded_decay(torch.tanh(a) - shift) * torch.tanh(b))
    failed = {o.name for o in d.decided if o.outcome is Decision.FAILED}
    stated = {s.name for s in d.param_stated["a.weight"]}
    assert (set(GATE) <= failed) == refuted
    assert stated.isdisjoint(GATE) == refuted
    assert ("a.weight" in d.unattained_grads[0]) == refuted
    assert "b.weight" not in d.unattained_grads[0]
