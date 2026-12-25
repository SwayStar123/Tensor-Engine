"""Adam's first-step gains through a short convolution against the executed step: the channel's tap norm is one scale
shared by every use of an entry (W_in's rows through the conv's backward, W_out's columns through its forward), and tap j
sums B (T - j) uses (`step_constants.expected_l1`). The scale passes a constant factor and a dropout mask (a factor
independent of the entry): a respelling reads the same law."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.solve import derive_for
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

BASE = {"width": 1024, "in": 16, "kernel": 3, "out": 8}
BATCH, SEQ, SEEDS, SEED_BLOCK = 4, 8, 200, 59
BUDGET = 0.04           # the ReLU MLP's Adam gain budget (tests/test_first_step_relu_mlp.py)
BETWEEN = {"plain": lambda g, y: y, "scaled": lambda g, y: g.scale(y, name="scaled"),
           "dropout": lambda g, y: g.dropout(y, 0.1)}


def _graph(between) -> Graph:
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W_in")
    y = g.act(between(g, g.shortconv(h, g.dim("kernel"), "conv")), "relu", name="act")
    g.loss(g.linear(y, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("between", BETWEEN)
def test_adams_first_step_gains_through_a_short_convolution(between):
    graph = _graph(BETWEEN[between])
    sc = predict(graph, ADAM, BASE, {}, BATCH, SEQ)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    ms = [measure_first_step(graph, ADAM, BASE, {}, batch=BATCH, seq=SEQ, seed=s, derivation=derivation,
                             groups={"all": sorted({k[0] for k in sc.params})})
          for s in hashed_seeds(SEEDS, SEED_BLOCK)]
    assert {key[0] for key in sc.params} == {"W_in", "conv", "W_out"}
    k = sampling_sds(len(ms), len(sc.params))
    failures = []
    for key, p in sc.params.items():
        values = np.array([m.gain[key] for m in ms])
        ratio, se = p.gain / values.mean(), values.std() / math.sqrt(len(values)) / values.mean()
        if k * se > BUDGET or abs(ratio - 1) > BUDGET + k * se:
            failures.append((key, ratio, se))
    assert not failures, failures
