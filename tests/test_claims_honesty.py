"""Executed negative controls for rules the engine read beyond what their claims (or `positivity.ATTAINS`) prove."""
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.exponents import ONE
from tensor_engine.claims.attainment import attains_table
from tensor_engine.torch_model import GraphModel, Shape


# ----- a read tensor's forward scale counts only where ATTAINS attains it (`solve.attained_forward`) -------------------

def _grown_read(pretrained: bool) -> Graph:
    """tanh(W x + b) with W and b zero-init: the tanh's input has only grown parts (`bias` / `linear` forward 'grown',
    upper_only in ATTAINS: exactly 0 at init); pretrained: both frozen, so it has no change either."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    b = g.bias(g.linear(x, g.dim("hidden", width=1), "W_in", zero_init=True), "b", zero_init=True)
    g.loss(g.linear(g.act(b, "tanh", "a"), g.dim("out"), "W_out"))
    if pretrained:
        g.freeze("W_in", "b", pretrained=True)
    return g


def _read_of_b(d):
    (read,) = [r for r in d.reads if r.tensor == "b"]
    return read


def test_grown_forward_term_is_not_attained_at_init_executed():
    """The table's reason holds through the shipped ops: at the engine's init the tanh's input is exactly zero at two
    widths, while the derived forward scale of it (its grown terms) is Theta(1)."""
    assert attains_table()["bias", "forward", "add_forward", 1, "grown"][0] == "upper_only"
    graph = _grown_read(False)
    d = derive_for(graph, ADAM)
    assert d.forward["b"] == ONE
    for width in (64, 256):
        torch.manual_seed(0)
        model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"in": 8, "hidden": 64, "out": 4},
                                                                  {"width": width / 64}, {})).double()
        x = torch.randn(4, 3, 8, dtype=torch.float64)
        recorded = model(None, record=True, inputs={"x": x})[1]
        assert recorded["b"][0].shape[-1] == width
        assert recorded["b"][0].abs().max().item() == 0.0
        assert recorded["a"][0].abs().max().item() == 0.0


def test_unattained_forward_supports_no_read():
    """The derivation no longer reads that forward scale as attained: the read's attained scale is its change's alone,
    and without an attained change (pretrained, frozen) the read is open in the nondegenerate-reads statement."""
    d = derive_for(_grown_read(False), ADAM)
    read = _read_of_b(d)
    assert read.enforced and read.forward_attained
    assert "b" not in d.attained_forward()
    assert read.attained_scale(d) == d.attained_delta["b"] + read.gain

    frozen = derive_for(_grown_read(True), ADAM)
    read = _read_of_b(frozen)
    assert frozen.delta["b"] is None and frozen.forward["b"] == ONE
    assert "b" not in frozen.attained_forward()
    assert read.attained_scale(frozen) is None
    assert frozen.regimes()[read] == "unknown"
    (statement,) = [s for s in frozen.stated if s.name == "nondegenerate reads"]
    assert "open: b (read by a)." in statement.statement
