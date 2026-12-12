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
