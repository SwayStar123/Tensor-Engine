"""Kappa conformance and its planted learning-rate control at width ratio 16."""

from tensor_engine.objectives import CROSS_ENTROPY
import math
import pytest
from tensor_engine import SGD, Graph
from tensor_engine.tp.kappa import executed
from tests import bands
from .tp_kappa_helpers import MLP_BASE, PROBE, REPLICAS, _model, limit, readout


@pytest.mark.parametrize("optimizer", [SGD], ids=["sgd"])
def test_a_layer_norm_after_a_nonzero_mean_activation_matches_the_executed_first_step(optimizer):
    """sigmoid -> LayerNorm (eps 0.3) -> readout, whose closed-form first step over-states the readout's 2.7x (Adam) /
    7x (SGD): the limit's E[a] and kappa lie within their bounds of the executed ones at width ratio 16."""
    g = Graph()
    s = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "sigmoid", name="sg")
    g.loss(readout(g, g.norm(s, "ln", gain=False, kind="layer", eps=0.3), g.dim("out"), "W"), CROSS_ENTROPY)
    found = limit(g, optimizer, MLP_BASE, "W", REPLICAS)
    model = _model(g, optimizer, MLP_BASE, 16.0)
    run = executed(model, optimizer, "W", **PROBE, seeds=range(64))
    assert abs(run.a - found.a) <= bands.z(2) * math.hypot(run.a_se, found.a_se), (run, found)
    assert abs(run.kappa - found.kappa) - bands.z(2) * run.se <= found.error, (run, found)
