"""Finite energy readings used by unit scaling."""
import math

import pytest
from scipy.special import exp1

from tensor_engine.graph import Graph
from tensor_engine.objectives import MSE
from tests.lipschitz_harness import build


def test_a_two_coordinate_embedding_passes_the_exponential_energy_through_the_floor():
    """For m = chi²_2/2 the expected share is 1 - e E1(1), not the share 1/2 of the mean."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab", base_size=3)), d, "embed")
    z = g.act(g.norm(h, "y", eps=1, gain=False), "relu", "z")
    g.loss(g.linear(z, g.dim("out"), "head"), MSE)
    model = build(g, base={"d": 2, "out": 2})
    laws = model.predicted_rms(3, with_laws=True)
    share = 1 - math.e * exp1(1)
    assert laws["y"][0].rms ** 2 == pytest.approx(share)
    assert model.unit_op_scales(3)[z.producer, 0] == pytest.approx(math.sqrt(2 / share))


def test_normalising_all_exponential_scores_recovers_the_softmax_energy():
    """The selected length encloses the independent softmax integral, not the equal-weight lower bound."""
    from tensor_engine.primitives.softmax import mean_sum_p2

    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", base_size=2)
    raw = g.linear(g.input("tokens", g.dim("vocab", base_size=8)), n, "W")
    scores = g.act(raw, "exp", "s")
    y = g.route(scores, g.input("v", (n, d), encoding="dense"), n, n, "y")
    g.loss(g.linear(y, g.dim("out"), "head"), MSE)
    model = build(g, base={"d": 4, "out": 2})
    law = model.predicted_rms(3, with_laws=True)["y"][0]
    low, high = law.selected
    assert 1 / 2 < low <= mean_sum_p2(2, 1.0) <= high
    assert low <= law.rms ** 2 <= high
