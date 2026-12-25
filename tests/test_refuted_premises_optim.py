"""Stated premises on the optimizer's step that the traced graph refutes: the engine takes the branch that does not
need them, or refuses naming them."""
import pytest
import torch
from torch import nn

from tensor_engine import (ADAM, ADAMUON, MSE, SGD, SHAMPOO, Chain, Elementwise, Graph, Orthogonal, Sphere,
                           derive_for, parameterize, trace)
from tensor_engine.calculus import CAPPED_RANK_GRADIENT, FULL_RANK_GRADIENT, RUN_MAX_SECOND_MOMENT, ExactRank
from tensor_engine.exponents import ONE, Mono
from tensor_engine.model_zoo.models import readout_into_stack
from tensor_engine.param_geometry import param_geometry
from tensor_engine.solve import NotMaximal

AMSGRAD = Chain(Elementwise(amsgrad=True), "amsgrad")
MUON_LINEAR = Chain(Orthogonal(branch="linear"), "muon_linear")


def peak_gaps(derivation):
    return {issue.params[0] for issue in derivation.issues if isinstance(issue, NotMaximal)}


def names(premises):
    return {s.name for s in premises}


def test_amsgrad_reads_the_runs_peak_where_it_is_above_the_training_gradient():
    """The run max keeps the init-scale gradient: those parameters are reported short of their update, as SGD's are,
    the premise still stated; the rules stay Adam's."""
    graph = readout_into_stack(final_norm=True)
    derivation, sgd = derive_for(graph, AMSGRAD), derive_for(graph, SGD)
    gaps = peak_gaps(derivation)
    # mid.up: zero at step one under these starts, so its run's peak is its training gradient
    assert gaps == peak_gaps(sgd) - {"mid.up"} == {"W_in", "W_a", "merge", "mid.down"}
    rules, adam = parameterize(derivation, AMSGRAD), parameterize(derive_for(graph, ADAM), ADAM)
    assert {n: (r.lr, r.eps) for n, r in rules.items()} == {n: (r.lr, r.eps) for n, r in adam.items()}
    for name in gaps:
        assert RUN_MAX_SECOND_MOMENT.name in names(rules[name].assumes)


def test_amsgrad_without_a_peak_gap_keeps_the_run_max_premise_stated():
    """A lone linear readout's gradient never exceeds its training scale: no gap, and the premise stays stated."""
    graph = Graph()
    x = graph.input("x", graph.dim("n", width=1), encoding="dense")
    graph.loss(graph.linear(x, graph.dim("out"), "down"))
    derivation = derive_for(graph, AMSGRAD)
    assert not peak_gaps(derivation)
    assert RUN_MAX_SECOND_MOMENT.name in names(derivation.stated)


def chain(activation=None, uses=ONE):
    """x (fixed dim) -> n -> n -> fixed dim; the middle gradient is W3^T dL/dy (W1 x)^T; ``uses`` per step."""
    graph = Graph(uses=uses)
    n = graph.dim("n", width=1)
    h = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), n, "fc1")
    if activation:
        h = graph.act(h, activation)
    h = graph.linear(h, n, "fc2")
    if activation:
        h = graph.act(h, activation)
    graph.loss(graph.linear(h, graph.dim("out"), "fc3"))
    return graph


@pytest.mark.parametrize("optimizer", [SHAMPOO, MUON_LINEAR, ADAMUON], ids=lambda o: o.name)
def test_a_gradient_spanned_by_fixed_dims_refuses_the_full_rank_premise(optimizer):
    """A linear chain's middle gradient has a fixed rank while both fans grow: its rule is refused, naming the premise."""
    rules = parameterize(derive_for(chain(), optimizer), optimizer)
    assert FULL_RANK_GRADIENT.name in str(rules["fc2"].refused)
    assert not rules["fc3"].refused


CAPPED = Sphere(Chain(Orthogonal(rank=ExactRank(Mono.of(width=1))), "capped"))


@pytest.mark.parametrize("activation, refuted", [(None, True), ("tanh", False)])
def test_a_span_below_a_declared_cap_and_the_uses_refuses_the_capped_rank_premise(activation, refuted):
    """Uses, fans and cap all grow with the width; a linear chain's spans stay fixed below them."""
    d = derive_for(chain(activation, uses=Mono.of(width=1)), CAPPED)
    rule = parameterize(d, CAPPED)["fc2"]
    assert (CAPPED_RANK_GRADIENT.name in str(rule.refused)) == refuted
    assert (CAPPED_RANK_GRADIENT in d.param_stated.get("fc2", ())) != refuted


@pytest.mark.parametrize("optimizer", [SHAMPOO, MUON_LINEAR], ids=lambda o: o.name)
def test_a_nonlinear_chain_keeps_the_full_rank_premise(optimizer):
    """An entrywise nonlinearity lifts the span to the use count: the premise stays stated and the rule is given."""
    rule = parameterize(derive_for(chain("tanh"), optimizer), optimizer)["fc2"]
    assert not rule.refused
    assert FULL_RANK_GRADIENT.name in names(rule.assumes)


class Chain3(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(4, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.fc3 = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x)))


def test_a_traced_chains_rank_is_read_off_its_spans():
    """The declared counts read a fixed rank of 3 (the output dim), not the growing fan below 64 uses."""
    x = torch.randn(64, 4)
    traced = trace(Chain3, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    reading = SHAMPOO.rank_reading(traced.graph.params["fc2.weight"], param_geometry(traced.graph)["fc2.weight"])
    assert (reading.base, reading.size) == (3, ONE)
    assert not reading.crossings
