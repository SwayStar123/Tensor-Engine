"""A stated premise the traced graph refutes is never the ground a coefficient is emitted on
(`tensor_engine.premise_decisions`): the coefficients resting on it are refused with the premise named, or, behind a
tensor the core decides cannot vary, the parameter is not stepped. One model per kind; a control beside each keeps its
coefficients."""
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, parameterize, trace
from tensor_engine.activations import bounded_decay
from tensor_engine.assumptions import GRADIENT_CUT_PARAMETER, Decision
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.parameterization import Status
from tensor_engine.provenance import NONCANCELLING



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
    """Why ``name``'s coefficients are refused, or None where it has them."""
    return "; ".join(rules[name].refused) or None


def _gradient(body, name):
    model = Net(64, body).double()
    model(torch.randn(32, 8, dtype=torch.float64)).square().mean().backward()
    return float(getattr(model, name).weight.grad.abs().max())


# name -> body: a.weight's every path to the loss passes a tensor that cannot vary (its executed gradient is exactly 0)
DEAD = {
    "consumer sum": lambda a, b: (lambda h: h + (1 - h))(torch.tanh(a)) + torch.tanh(b),
    "activation off its active range": lambda a, b: torch.relu(-torch.relu(a)) + torch.tanh(b),
    "change terms": lambda a, b: (lambda u: torch.exp(u) * torch.exp(-u))(torch.tanh(a)) + torch.tanh(b),
    "disjoint supports": lambda a, b: torch.relu(a) * torch.relu(-a) + torch.tanh(b),
}

# the same shapes with the refuting structure removed: the premise may be stated, the coefficients stay
LIVE = {
    "consumer sum": lambda a, b: torch.tanh(a) + (1 - torch.tanh(b)),
    "activation off its active range": lambda a, b: torch.relu(-torch.tanh(a)) + torch.tanh(b),
    "change terms": lambda a, b: torch.exp(torch.tanh(a)) * torch.exp(-torch.tanh(b)),
    "disjoint supports": lambda a, b: torch.relu(a) * torch.relu(a) + torch.tanh(b),
}


@pytest.mark.parametrize("kind", DEAD)
def test_a_parameter_behind_a_tensor_that_cannot_vary_is_left_unstepped(kind):
    """The core decides the tensor constant (`constancy.cut_uses`): the parameter gets no step, its gradient zero in
    exact arithmetic only (`GRADIENT_CUT_PARAMETER`), and no premise its rule would have rested on is stated."""
    assert _gradient(DEAD[kind], "a") < 1e-15      # the graph's own cancellation, executed
    d, rules = _derived(DEAD[kind])
    assert d.unstepped["a.weight"][0] == GRADIENT_CUT_PARAMETER
    assert rules["a.weight"].status is Status.UNSTEPPED and rules["a.weight"].lr is None
    assert not rules["a.weight"].refused
    assert _coefficients(d, rules, "b.weight") is None      # the live branch beside it keeps its rule


def test_a_zero_init_parameter_behind_a_constant_is_refused_as_any_gradient_free_one():
    """It never trains, so it is identically zero: refused as a stop-gradient's would be (`solve.unstepped_graph`)."""
    class Zero(Net):
        def __init__(self, width, body):
            super().__init__(width, body)
            nn.init.zeros_(self.a.weight)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))
    traced = trace(lambda width: Zero(width, DEAD["consumer sum"]), lambda model: (x,), widths=(4, 8),
                   layouts={"x": "BF"}, objective=MSE)
    with pytest.raises(DerivationError, match="a.weight: zero at init with an identically zero gradient"):
        derive_for(traced.graph, ADAM)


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
    every coefficient resting on it is refused with the premise named."""
    executed, traced = _twice([0, 0])
    assert executed == 0.0
    d = derive_for(traced().graph, ADAM)
    rules = parameterize(d, ADAM)
    assert any(o.name == NONCANCELLING.name and o.outcome is Decision.FAILED for o in d.decided)
    for name in ("inp.weight", "head.weight"):
        assert any(f"refuted premise: {NONCANCELLING.name}" in why for why in rules[name].refused)


def test_two_positions_differenced_keep_their_coefficients():
    executed, traced = _twice([0, 1])
    assert executed > 0
    d = derive_for(traced().graph, ADAM)
    rules = parameterize(d, ADAM)
    assert all(_coefficients(d, rules, name) is None for name in ("inp.weight", "head.weight"))


GATE = ("attained gate gradient", "attained gate change")


def _gated(shift):
    return _derived(lambda a, b: bounded_decay(torch.tanh(a) - shift) * torch.tanh(b))


@pytest.mark.parametrize("shift, refuted", [(25.0, True), (0.0, False)])
def test_a_gate_whose_input_never_enters_its_premised_range_is_refused(shift, refuted):
    """The gate premises place the input in [-1, 1] (gradient) and [-2, 2] (change); tanh(.) - 25 lies in [-26, -24]:
    the coefficients resting on them are refused, the premises named."""
    d, rules = _gated(shift)
    failed = {o.name for o in d.decided if o.outcome is Decision.FAILED}
    assert (set(GATE) <= failed) == refuted
    assert any(f"refuted premise: {name}" in why for why in rules["a.weight"].refused for name in GATE) == refuted


def _scaled(width, cancelling):
    """``head(u * tanh(b x) + tanh(b x))`` with ``u = 1 - (width / 16)^-1/2`` (zero at the base width only), or
    ``u = h - h``, ``h = tanh(a x)``."""
    def body(a, b):
        h = torch.tanh(a)
        one = h + (1 - h)
        return (h - h if cancelling else one - one * (width / 16) ** -0.5) * torch.tanh(b) + torch.tanh(b)
    return Net(width, body)


def test_a_constant_that_is_zero_at_the_base_size_only_keeps_what_it_scales_trained():
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    d = derive_for(trace(lambda width: _scaled(width, False), lambda m: (x,), (16, 64), {"x": "BF"}).graph, ADAM)
    rules = parameterize(d, ADAM)
    assert rules["b.weight"].lr is not None and not rules["b.weight"].refused


def test_a_sum_whose_only_correlated_operands_cancel_is_refused_though_nothing_states_the_premise():
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    d = derive_for(trace(lambda width: _scaled(width, True), lambda m: (x,), (16, 64), {"x": "BF"}).graph, ADAM)
    rules = parameterize(d, ADAM)
    assert any(f"refuted premise: {NONCANCELLING.name}" in why for why in rules["head.weight"].refused)


def test_a_position_pick_behind_another_op_is_its_own_lineage_source():
    """Picks compose only straight off their source (`affine_lineage.Term.positions`): an op between may move
    positions, so the same pick of a reordered copy is not read as the same entries."""
    from tensor_engine import Graph, affine_lineage
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("n", width=1), "W"), "tanh")
    moved = g.reshape(h, h.dims, "moved", order=(0,))
    first, again, behind = (g.slice(t, t.dims, name, position_index=(1, 0))
                            for t, name in ((h, "first"), (h, "again"), (moved, "behind")))
    same = g.add(first, g.scale(again, ONE, "minus", base_factor=-1.0), "same")
    other = g.add(first, g.scale(behind, ONE, "minus_behind", base_factor=-1.0), "other")
    assert affine_lineage.identically_zero(same)
    assert not affine_lineage.identically_zero(other)
