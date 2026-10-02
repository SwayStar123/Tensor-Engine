"""Frozen (non-trained) parameters, `Param.trainable`: no update, no lr, no optimizer group."""
import pytest
import torch
import torch.nn as nn

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.solve import DerivationError
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.compare import compare

from .models import mlp

n = Mono.of


def two_layer(frozen=()) -> Graph:
    """x (fixed) -> W_in -> relu -> W_out (fixed): an embedding-like and a readout-like matrix."""
    g = Graph()
    d_in, hidden, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), hidden, "W_in"), "relu", name="h")
    g.loss(g.linear(h, d_out, "W_out"))
    g.freeze(*frozen)
    return g


def lora(frozen=("W_in", "W", "W_out")) -> Graph:
    """A frozen base W (hidden x hidden) plus a zero-init adapter B A of fixed rank, between a frozen input
    matrix and a frozen readout."""
    g = Graph()
    d_in, hidden, rank, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("rank"), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), hidden, "W_in"), "relu", name="h")
    adapter = g.linear(g.linear(h, rank, "A"), hidden, "B", zero_init=True)
    y = g.act(g.add(g.linear(h, hidden, "W"), adapter, "sum"), "relu", name="y")
    g.loss(g.linear(y, d_out, "W_out"))
    g.freeze(*frozen)
    return g


def test_frozen_readout_changes_only_through_its_init_part():
    d = derive_for(two_layer(frozen=("W_out",)), ADAM)
    out = d.params["W_out"]
    assert d.issues == [] and out.mu is None and out.sigma == n(width=-1)
    # the logits' change is W_out's random part on the hidden change (spectral gain n): no update of its own
    logits = d.graph.loss_inputs[0].name
    assert d.delta[logits] == out.sigma + n(width=1) + d.delta["h"] == Mono()
    assert out.grad == Mono()                               # its gradient is still reported


def test_a_frozen_input_matrix_frees_the_next_init():
    trained = derive_for(two_layer(), ADAM)
    frozen = derive_for(two_layer(frozen=("W_in",)), ADAM)
    assert trained.params["W_out"].sigma == n(width=-1)    # the hidden layer changes by O(1): muP's 1/n readout
    assert frozen.delta["h"] is None                       # nothing upstream moves
    assert frozen.params["W_out"].sigma == n(width="-1/2")  # so the readout keeps its CLT init
    assert frozen.params["W_out"].mu == trained.params["W_out"].mu == n(width=-1)


@pytest.mark.parametrize("frozen", ["W_h1", "W_out"])
def test_engine_agrees_with_the_tp_limit(frozen):
    """The infinite-width limit never steps a frozen parameter; every forward / change / gradient / update order
    of the engine's derivation matches it."""
    g = mlp(depth=3, act="tanh")
    g.freeze(frozen)
    d = derive_for(g, ADAM)
    rows = compare(g, d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 8},
                   torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]]), virtual=64, sample=256)
    assert [str(r) for r in rows if r.verdict != "agree" and r.name != "x"] == []


def test_lora_adapters_get_rules():
    d = derive_for(lora(), ADAM)
    assert d.issues == []
    assert all(d.params[p].mu is None for p in ("W_in", "W", "W_out"))
    assert (d.params["A"].sigma, d.params["A"].mu) == (n(width="-1/2"), n(width=-1))
    assert (d.params["B"].sigma, d.params["B"].mu) == (None, Mono())
    rules = parameterize(d, ADAM)
    assert (rules["A"].lr, rules["B"].lr) == (n(width=-1), Mono())    # LoRA+'s Adam rates


def test_parameterize_gives_frozen_parameters_no_optimizer_hyperparameters():
    rules = parameterize(derive_for(lora(), ADAM), ADAM)
    r = rules["W"]
    assert (r.lr, r.eps, r.weight_decay, r.one_minus_beta) == (None, None, None, None)
    assert r.init_std == n(width="-1/2") and r.multiplier == Mono()


def _model() -> GraphModel:
    g = lora()
    d = derive_for(g, ADAM)
    return GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 4, "hidden": 8, "rank": 2, "out": 3}, {"width": 1.0}, {}))


def test_graph_model_freezes_and_param_groups_skip_frozen():
    model = _model()
    assert {k for k, p in model.params.items() if p.requires_grad} == {"A__0", "B__0"}
    groups = param_groups(model.params, model.rules, {"width": 1.0}, 1e-3, engine_name=lambda k: k.rsplit("__", 1)[0])
    assert [g["name"] for g in groups] == ["A__0", "B__0"]
    # the engine flag alone (lr None) also excludes a parameter that requires grad
    params = {k: nn.Parameter(p.detach().clone()) for k, p in model.params.items()}
    groups = param_groups(params, model.rules, {"width": 1.0}, 1e-3, engine_name=lambda k: k.rsplit("__", 1)[0])
    assert [g["name"] for g in groups] == ["A__0", "B__0"]


class Frozen(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(8, width), nn.Linear(width, 4)
        nn.init.zeros_(self.fc2.bias)
        self.fc1.requires_grad_(False)          # weight and (random) bias frozen
        self.fc2.bias.requires_grad_(False)     # frozen and zero: adds nothing

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_frontend_reads_requires_grad():
    t = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    trainable = {name: p.trainable for name, p in t.graph.params.items()}
    assert trainable == {"fc1.weight": False, "fc1.bias": False, "fc2.weight": True}
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    model = Frozen(32)
    t.init_(model, rules, 32)                                       # the dropped zero bias stays zero
    assert torch.all(model.fc2.bias == 0)
    assert [g["name"] for g in t.param_groups(model, rules, 32, 1e-3)] == ["fc2.weight"]


def test_frozen_zero_init_is_an_error():
    g = lora(frozen=("W_in", "B"))
    with pytest.raises(DerivationError, match="identically zero"):
        derive_for(g, ADAM)
