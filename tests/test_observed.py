"""`tensor_engine.observed`: what an eager forward gives the nodes of its module's trace."""
import torch
from torch import nn

from tensor_engine.frontend import _symbolic_trace, canonical_graph
from tensor_engine.observed import observation, observed
from tensor_engine.torch_ops import sinkhorn


class _Mixed(nn.Module):
    """Leaf modules (a linear, a norm), an engine function (`sinkhorn`) and plain torch calls between them;
    ``twice``: the eager forward calls the linear a second time, which a trace taken before the switch does not."""

    def __init__(self):
        super().__init__()
        self.lin, self.norm, self.twice = nn.Linear(4, 4), nn.LayerNorm(4), False

    def forward(self, x):
        h = self.lin(x)
        if self.twice:
            h = self.lin(h)
        mixed = sinkhorn(self.norm(h).unflatten(-1, (2, 2)), 5, 1e-6)
        return torch.tanh(mixed.flatten(-2) + 1)


def _observed(model, x):
    raw = _symbolic_trace(model, (x,))
    gm, values = canonical_graph(model, (x,))
    found = observation(model, raw, gm, [n.name for n in gm.graph.nodes if n.op not in ("placeholder", "output")])
    with torch.no_grad(), observed(found) as forward:
        model(x)
    return gm, values, forward


def test_an_observed_forward_gives_each_node_its_traced_value():
    """Every node a leaf call makes or reads as a positional argument gets the value the trace's own execution gives
    it (the unflatten read by the Sinkhorn); a node no observed call makes or reads (the add read only by tanh, a
    torch function) is unread, saying so."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    gm, values, forward = _observed(model, x)
    assert forward.values, forward.unread
    for name, value in forward.values.items():
        assert torch.equal(value, values[name]), name
    assert set(forward.values) | set(forward.unread) == {n.name for n in gm.graph.nodes
                                                         if n.op not in ("placeholder", "output")}
    assert set(forward.values) == {"lin", "norm", "unflatten", "sinkhorn"}
    assert all("no call the trace keeps as a node" in why for why in forward.unread.values()), forward.unread


def test_a_forward_making_other_calls_than_the_trace_leaves_their_nodes_unread():
    """The trace saw one call of the linear, the eager forward makes two: the nodes read at that call are unread (which
    call is the traced one is unknown), the rest still read."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    raw = _symbolic_trace(model, (x,))
    gm = canonical_graph(model, (x,))[0]
    found = observation(model, raw, gm, ["lin", "sinkhorn"])
    model.twice = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert "lin" not in forward.values and "the forward made 2 calls of lin, the trace 1" in forward.unread["lin"]
    assert "sinkhorn" in forward.values
