"""`tensor_engine.observed`: what an eager forward gives the nodes of its module's trace, as their consumers use them."""
import pytest
import torch
from torch import nn

from tensor_engine.frontend import _symbolic_trace, canonical_graph
from tensor_engine.observed import observation, observed
from tensor_engine.torch_ops import sinkhorn


class _Mixed(nn.Module):
    """Leaf modules (a linear, a norm), an engine function (`sinkhorn`) and plain torch calls between them;
    ``twice``: the eager forward calls the linear a second time, which a trace taken before the switch does not;
    ``swapped``: the norm reads the linear's output and its input in the other order (one call each way, at two call
    sites), so a count of calls cannot tell which is the traced one."""

    def __init__(self):
        super().__init__()
        self.lin, self.norm, self.twice, self.swapped = nn.Linear(4, 4), nn.LayerNorm(4), False, False

    def forward(self, x):
        h = self.lin(x)
        if self.twice:
            h = self.lin(h)
        if self.swapped:
            first = self.norm(x)
            healthy = self.norm(h)
        else:
            healthy = self.norm(h)
            first = self.norm(x)
        mixed = sinkhorn((healthy + 0 * first).unflatten(-1, (2, 2)), 5, 1e-6)
        return torch.tanh(mixed.flatten(-2) + 1)


def _found(model, x, consumers):
    raw = _symbolic_trace(model, (x,), stack_traces=True)
    return observation(model, raw, consumers)


def _read(model, x, consumers, autocast=False):
    found = _found(model, x, consumers)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast), observed(found) as forward:
        model(x)
    return forward


def test_an_observed_forward_gives_each_node_its_traced_value_as_its_consumer_receives_it():
    """Each node read at a leaf call consuming it gets the value the trace's own execution gives it; one whose
    consumer is a plain torch call (the add read by tanh) is unread, saying so."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    values = canonical_graph(model, (x,))[1]
    forward = _read(model, x, {"lin": {"norm"}, "unflatten": {"sinkhorn"}, "add_1": {"tanh"}})
    assert set(forward.values) == {"lin", "unflatten"}, forward.unread
    for name, value in forward.values.items():
        assert torch.equal(value, values[name]), name
    assert "is no call the trace keeps as a node" in forward.unread["add_1"]


def test_a_forward_making_other_calls_than_the_trace_leaves_their_nodes_unread():
    """The trace saw one call of the linear, the eager forward makes two: the nodes read at that call are unread (which
    call is the traced one is unknown), the rest still read."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    found = _found(model, x, {"x": {"lin"}, "unflatten": {"sinkhorn"}})
    model.twice = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert "x" not in forward.values and "the forward made 2 calls of lin, the trace 1" in forward.unread["x"]
    assert "unflatten" in forward.values


def test_calls_of_one_key_in_another_order_leave_their_operands_unread():
    """Codex's case: the norm consumes the healthy and the other tensor in the opposite order at run time, the count
    still matching: the call sites differ from the trace's, so neither operand is read."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    found = _found(model, x, {"lin": {"norm"}, "x": {"norm_1"}})
    model.swapped = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert not forward.values and all("is made at" in forward.unread[name] for name in ("lin", "x")), forward.unread


class _Narrowed(nn.Module):
    """A linear consuming its input, a norm consuming the linear's output: under BF16 autocast the linear rounds its
    operand to BF16 before using it, the norm runs in FP32."""

    def __init__(self):
        super().__init__()
        self.lin, self.norm = nn.Linear(4, 4), nn.LayerNorm(4)

    def forward(self, x):
        return self.norm(self.lin(x))


@pytest.mark.parametrize("autocast", [False, True])
def test_an_operand_a_call_narrows_is_read_narrowed(autocast):
    """Codex's case: copies [1.001, -1, 1, -1] have a nonzero mean in FP32 but none once rounded to BF16, which the
    linear uses under autocast: the operand read is what it uses."""
    model, x = _Narrowed(), torch.tensor([[1.001, -1.0, 1.0, -1.0]])
    forward = _read(model, x, {"x": {"lin"}}, autocast)
    assert forward.values["x"].sum().item() == (0.0 if autocast else pytest.approx(0.001, rel=1e-3))
    assert forward.values["x"].dtype == (torch.bfloat16 if autocast else torch.float32)


class _Both(nn.Module):
    """A call using its operand both as passed and narrowed: the add reads it in FP32, the linear in BF16."""

    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(4, 4)

    def forward(self, x):
        return self.inner(x) + x


class _Outer(nn.Module):
    def __init__(self):
        super().__init__()
        self.both = _Both()

    def forward(self, x):
        return self.both(x)


def test_an_operand_used_both_as_passed_and_narrowed_is_unread():
    model, x = _Outer(), torch.randn(2, 4)
    raw = _symbolic_trace(model, (x,), stack_traces=True, leaf_modules=("both",))
    found = observation(model, raw, {"x": {"both"}})
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16), observed(found) as forward:
        model(x)
    assert not forward.values and "used it as" in forward.unread["x"], forward.unread


class _Copied(nn.Module):
    """A call narrowing its operand with no cast: it copies it into a BF16 buffer, then works in FP32."""

    def forward(self, x):
        return torch.empty_like(x, dtype=torch.bfloat16).copy_(x).float() * 2


class _CopiedOuter(nn.Module):
    def __init__(self):
        super().__init__()
        self.copied = _Copied()

    def forward(self, x):
        return self.copied(x)


def test_an_operand_copied_into_a_narrower_tensor_is_read_narrowed():
    """Reviewer's case: only a cast counted as narrowing, so an operand copied into a BF16 tensor read as passed. Any
    op giving a floating result of lower precision from it narrows it."""
    model, x = _CopiedOuter(), torch.tensor([[1.001, -1.0, 1.0, -1.0]])
    raw = _symbolic_trace(model, (x,), stack_traces=True, leaf_modules=("copied",))
    with torch.no_grad(), observed(observation(model, raw, {"x": {"copied"}})) as forward:
        model(x)
    assert forward.values["x"].dtype == torch.bfloat16 and forward.values["x"].sum().item() == 0.0, forward.unread
