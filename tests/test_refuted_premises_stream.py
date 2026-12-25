"""Stated premises about streams and recurrences that the traced graph itself refutes: the coefficients are refused,
or the rule takes the reading that does not need the premise."""
import pytest
import torch
from torch import nn

from tensor_engine import (ADAM, CROSS_ENTROPY, Assumptions, Coherence, Graph, derive_for, factor_branches,
                           parameterize, trace)
from tensor_engine.assumptions import CONTRACTION_PREMISE, UNCORRELATED_WRITES, Decision
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.frontend import multiplier
from tensor_engine.parameterization import rule_for
from tests.test_recurrence import _premise_graph, _times


def _refused(d, premise):
    assert any(p.name == premise.name and p.outcome is Decision.FAILED for p in d.decided)
    assert premise not in d.stated
    rules = parameterize(d, ADAM)
    refused = [name for name, rule in rules.items() if rule.refused]
    assert refused
    with pytest.raises(DerivationError, match=f"refuted premise: {premise.name}"):
        rule_for(rules, refused[0], trainable=True)


@pytest.mark.parametrize("key_map", [lambda g, k: g.add(k, k, "kk"), _times(2.0, "k2")], ids=["k + k", "2 k"])
def test_a_key_the_graph_makes_longer_than_the_contraction_refuses(key_map):
    """claims.DELTA_RULE_CONTRACTION: beta ||k||^2 = 4 > 2 at every step, decided from the exact maps."""
    graph, _ = _premise_graph(key_map=key_map)
    _refused(derive_for(graph, ADAM), CONTRACTION_PREMISE)


@pytest.mark.parametrize("key_map,beta,stated", [
    (lambda g, k: k, None, False), (_times(1.0, "k1"), None, True),
    (lambda g, k: g.add(k, k, "kk"), lambda g, b: b, True)], ids=["unit key", "unit factor", "k + k under a gate"])
def test_a_contraction_the_graph_does_not_refute_is_not_refused(key_map, beta, stated):
    """Control: a unit key is derived by the core; a key through a fixed factor, and k + k under a sigmoid gate
    (beta ||k||^2 in (0, 4)), keep the premise stated."""
    graph, _ = _premise_graph(key_map=key_map, beta=beta)
    d = derive_for(graph, ADAM)
    assert not d.refuted_premises
    assert (CONTRACTION_PREMISE in d.stated) is stated


def _ngpt(branch_of):
    g = Graph()
    d_in, d = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=64)
    x = g.linear(g.input("data", d_in, encoding="dense"), d, "W_in")
    x = g.stream(g.norm(x, "start", gain=False), "stream", depth=Mono.of(depth=1))

    def mlp():
        return g.linear(g.act(g.linear(x, d, "W_up"), "relu", name="hidden_act"), d, "W_down")

    y = g.residual(x, branch_of(g, x, mlp), "y", normalized="step")
    g.loss(g.linear(g.norm(y, "final", gain=False), g.dim("classes", base_size=8), "W_out"), CROSS_ENTROPY)
    return g


def _normed(g, b):
    return g.norm(b, "branch", gain=False)


CORRELATED = {
    "tanh(h) + mlp, normed": lambda g, x, mlp: _normed(g, g.add(g.act(x, "tanh", name="f"), mlp(), "w")),
    "tanh(h), normed": lambda g, x, mlp: _normed(g, g.act(x, "tanh", name="f")),
    "relu(h)": lambda g, x, mlp: g.act(x, "relu", name="f"),
    "h + mlp, normed": lambda g, x, mlp: _normed(g, g.add(x, mlp(), "w")),
    "tanh(-h), normed": lambda g, x, mlp: _normed(g, g.act(g.scale(x, ONE, "neg", base_factor=-1.0), "tanh",
                                                             name="f")),
}
OPEN = {
    "mlp, normed": lambda g, x, mlp: _normed(g, mlp()),
    "abs(h), normed": lambda g, x, mlp: _normed(g, g.act(x, "abs", name="f")),
    "tanh(h) - h, normed": lambda g, x, mlp: _normed(g, g.add(g.act(x, "tanh", name="f"),
                                                               g.scale(x, ONE, "neg", base_factor=-1.0), "w")),
}


@pytest.mark.parametrize("branch", CORRELATED)
def test_a_write_the_graph_correlates_with_its_normalised_stream_refuses(branch):
    """A monotone entrywise map (or copy) of the stream in the branch has E[x b] != 0 at the stream's scale."""
    _refused(derive_for(_ngpt(CORRELATED[branch]), ADAM), UNCORRELATED_WRITES)


@pytest.mark.parametrize("branch", OPEN)
def test_a_write_without_a_derived_cross_moment_keeps_the_premise_stated(branch):
    d = derive_for(_ngpt(OPEN[branch]), ADAM)
    assert not d.refuted_premises
    assert UNCORRELATED_WRITES in d.stated
    assert not any(rule.refused for rule in parameterize(d, ADAM).values())


def _branch_factor(act):
    """The derived depth factor of a traced block x + m act(W x) under independent depth coherence."""
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return x + multiplier(act(self.fc(x)), "branch")

    class Net(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.inp = nn.Linear(8, width, bias=False)
            self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            x = self.inp(x)
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    traced = trace(Net, lambda m: (torch.randn(4, 8),), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM, Assumptions(depth_coherence=Coherence.INDEPENDENT))
    factor, = factor_branches(d)
    return d.factors[factor], {s.name for s in d.stated}


@pytest.mark.parametrize("act", [torch.sigmoid, nn.functional.softplus], ids=["sigmoid", "softplus"])
def test_a_write_with_a_nonzero_mean_adds_coherently_over_depth(act):
    """The same mean in every block: L writes add to L, whatever the updates' depth coherence."""
    factor, stated = _branch_factor(act)
    assert factor == Mono.of(depth=-1)
    assert "writes mean zero over depth" not in stated


def test_an_odd_write_still_adds_as_a_random_sum():
    factor, stated = _branch_factor(torch.tanh)
    assert factor == Mono.of(depth=-1) / 2
    assert "writes mean zero over depth" not in stated
