"""Exact first-step constants for branches carrying a common coordinate permutation."""
from dataclasses import replace

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.primitives.mul import Mul
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape


def _permuted_product_model():
    graph = Graph()
    side, classes = graph.dim("side"), graph.dim("classes")
    x = graph.input("x", (side, side), encoding="dense")
    left = graph.reshape(x, (side, side), "left", order=(0, 1, 3, 2))
    right = graph.reshape(x, (side, side), "right")
    product = graph.mul(left, right, "product")
    graph.loss(graph.linear(product, classes, "readout"))
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"side": 2, "classes": 2}, {}, {}))
    return model


def test_common_permutation_wick_constant_reaches_first_step(monkeypatch):
    """Correlated coordinate maps retain their exact overlap rather than making the branches independent."""
    model = _permuted_product_model()
    predicted = step_constants(model, ADAM, batch=2, seq_len=2)
    product = predicted.forward["product"][0]

    # Deterministic Gauss-Hermite quadrature of the stated N(0, 1) input law.
    nodes, weights = np.polynomial.hermite.hermgauss(12)
    samples = np.sqrt(2.0) * nodes
    probabilities = weights / np.sqrt(np.pi)
    square_second = float(np.sum(probabilities * samples ** 4))
    square_fourth = float(np.sum(probabilities * samples ** 8))
    second = 0.5 * square_second + 0.5
    fourth = 0.5 * square_fourth + 0.5 * square_second ** 2
    assert product.rms == pytest.approx(np.sqrt(second), rel=1e-12)
    assert product.kurt == pytest.approx(fourth / second ** 2, rel=1e-12)
    assert product.rho_across == pytest.approx(0.25, rel=1e-12)

    gain = predicted.params[("readout", 0)].gain
    original = Mul.first_step

    def independent(self, op, xs, y, sc):
        return original(self, op, [replace(x, lineage=None) for x in xs], y, sc)

    monkeypatch.setattr(Mul, "first_step", independent)
    counterfactual = step_constants(model, ADAM, batch=2, seq_len=2)
    assert counterfactual.forward["product"][0].rms == pytest.approx(1.0)
    assert counterfactual.params[("readout", 0)].gain != pytest.approx(gain, rel=0.05)
    with pytest.raises(AssertionError):
        assert counterfactual.params[("readout", 0)].gain == pytest.approx(gain, rel=1e-12)
