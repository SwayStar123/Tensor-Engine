"""`validate.norm_eps_dominance` checks `assumptions.NORM_EPS_DOMINANCE` at init: it confirms the default epsilons, and it
refutes exactly where an epsilon passes the smallest row moment the null runs measure (the claim's eps <= ms)."""
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.assumptions import NORM_EPS_DOMINANCE, TRAINED_NORM_EPS_DOMINANCE, Rung
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.validate import module_norm_eps_dominance, norm_eps_dominance

SEEDS = 3
TRANSFORMER = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
NORM_MLP = {"in": 16, "hidden": 32, "out": 8}


def test_the_init_part_is_checked_and_the_trained_part_stated_beside_it():
    assert NORM_EPS_DOMINANCE.rung is Rung.CHECKED and TRAINED_NORM_EPS_DOMINANCE.rung is Rung.STATED
    names = [s.name for s in derive(deep_transformer(modern=True)).stated]
    assert NORM_EPS_DOMINANCE.name in names and TRAINED_NORM_EPS_DOMINANCE.name in names


@pytest.mark.parametrize("graph, base, depth", [
    (lambda: deep_transformer(modern=True), TRANSFORMER, {"stream": 2}),           # norms
    (lambda: deep_transformer(stream="normalized"), TRANSFORMER, {"stream": 2}),   # and renormalised residuals
    (attnres_graph, dict(ATTNRES_BASE), {"stack": 2}),                                # and a depth read's keys
], ids=["prenorm", "normalized", "attnres"])
def test_default_epsilons_are_dominated_on_every_op_resting_on_it(graph, base, depth):
    found = norm_eps_dominance(graph(), ADAM, base, depth, seeds=SEEDS, batch=2, seq=8)
    assert found.smallest and found.confirmed and not found.unmeasured
    assert all(len(seeds) == SEEDS for seeds in found.smallest.values())


def _norm_mlp(kind: str, eps: float) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in), n, "W_in"), "norm", kind=kind, eps=eps)
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def _bracket(read, eps, name):
    """The verdicts at the null's epsilon ``eps``, and at epsilons just past the smallest row moments of op ``name``
    it measured: below every seed's (half the least) and above every seed's (twice the largest)."""
    null = read(eps)
    moments = [ratio * eps for ratio in null.smallest[name]]
    return null, read(min(moments) / 2), read(max(moments) * 2)


@pytest.mark.parametrize("kind", ["rms", "layer", "l2"])
def test_the_graph_check_fires_where_an_epsilon_passes_the_moment(kind):
    def read(eps):
        return norm_eps_dominance(_norm_mlp(kind, eps), ADAM, NORM_MLP, seeds=SEEDS, batch=4, seq=4)
    null, below, above = _bracket(read, 1e-12, "norm")
    assert null.confirmed and below.confirmed
    assert above.refuted == ("norm",) and all(r < 1 for r in above.smallest["norm"])


class NormMLP(nn.Module):
    def __init__(self, width, norm):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.norm = norm(width)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(self.norm(self.up(x)))


EXAMPLE = lambda model: (torch.randn(8, 16),)  # noqa: E731


def _module_read(norm):
    def read(eps):
        def build(width):
            return NormMLP(width, lambda n: norm(n, eps=eps))
        traced = trace(build, EXAMPLE, (16, 32), {"x": "BF"})
        d = derive(traced.graph)
        return module_norm_eps_dominance(build, EXAMPLE, traced, d, parameterize(d, ADAM), seeds=SEEDS)
    return read


@pytest.mark.parametrize("norm", [nn.LayerNorm, nn.RMSNorm], ids=["layer", "rms"])
def test_the_module_check_fires_where_an_epsilon_passes_the_moment(norm):
    read = _module_read(norm)
    (name,) = read(1e-5).smallest
    null, below, above = _bracket(read, 1e-5, name)          # torch's default
    assert null.confirmed and below.confirmed
    assert above.refuted == (name,) and not above.unmeasured


def test_the_module_check_reads_a_default_epsilon_at_the_traced_dtype():
    found = _module_read(nn.RMSNorm)(None)       # torch.finfo(float32).eps
    assert found.confirmed and len(found.smallest) == 1
