"""Exact first-step constants for branches carrying a common coordinate permutation."""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.primitives.linear import Linear
from tensor_engine.primitives.mul import Mul
from tensor_engine.step_constants import Stat, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.use_kernels import Uses, dense
from tensor_engine.validate import measure_first_step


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


def _projected_permuted_product_model():
    graph = Graph()
    features, side, classes = graph.dim("features"), graph.dim("side"), graph.dim("classes")
    x = graph.input("x", features, encoding="dense")
    projected = graph.linear(x, (side, side), "projected")
    left = graph.reshape(projected, (side, side), "left", order=(0, 1, 3, 2))
    right = graph.reshape(projected, (side, side), "right")
    graph.loss(graph.linear(graph.mul(left, right, "product"), classes, "readout"))
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, ADAM),
                      Shape({"features": 3, "side": 2, "classes": 2}, {}, {}))


def test_common_permutation_wick_constant_reaches_first_step(monkeypatch):
    """Correlated coordinate maps retain their exact overlap rather than making the branches independent."""
    model = _permuted_product_model()
    predicted = step_constants(model, ADAM, batch=2, seq_len=2)
    product = predicted.forward["product"][0]

    # Tensor-product quadrature constructs the full transposed branches, rather than assuming their covariance.
    nodes, weights = np.polynomial.hermite.hermgauss(8)
    grid = np.stack(np.meshgrid(*([np.sqrt(2.0) * nodes] * 4), indexing="ij"), axis=-1).reshape(-1, 4)
    probabilities = np.prod(np.stack(np.meshgrid(*([weights / np.sqrt(np.pi)] * 4), indexing="ij"),
                                     axis=-1), axis=-1).reshape(-1)
    square = grid.reshape(-1, 2, 2)
    values = (square.transpose(0, 2, 1) * square).reshape(-1, 4)
    second = float(np.sum(probabilities[:, None] * values ** 2) / 4)
    fourth = float(np.sum(probabilities[:, None] * values ** 4) / 4)
    mean = np.sum(probabilities[:, None] * values, axis=0)
    across = float(np.mean(mean ** 2) / second)
    assert product.rms == pytest.approx(np.sqrt(second), rel=1e-12)
    assert product.kurt == pytest.approx(fourth / second ** 2, rel=1e-12)
    assert product.rho_across == pytest.approx(across, rel=1e-12)

    gain = predicted.params[("readout", 0)].gain
    law = predicted.params[("readout", 0)].law
    input_kernel = np.full((4, 4), across)
    np.fill_diagonal(input_kernel, 1.0)
    signal_kernel = dense(law.coherence.signals, law.coherence.batch)
    effective_uses = float(np.sum(input_kernel * signal_kernel))
    nu = law.delta.kurt * (fourth / second ** 2) / 3.0 - 1.0
    shape = effective_uses / nu
    root = math.sqrt(nu) * math.gamma(shape + 0.5) / math.gamma(shape)
    expected_gain = (law.rows * law.cols * math.sqrt(2 / math.pi) * law.delta.rms
                     * math.sqrt(second) * root)
    assert gain == pytest.approx(expected_gain, rel=1e-12)
    measured = np.asarray([
        measure_first_step(model.graph, ADAM, {"side": 2, "classes": 2}, {}, batch=2, seq=2, seed=seed).gain[
            ("readout", 0)
        ]
        for seed in range(512)
    ])
    standard_error = measured.std(ddof=1) / np.sqrt(measured.size)
    assert abs(gain - measured.mean()) < 5 * standard_error
    original = Mul.first_step

    def independent(self, op, xs, y, sc):
        return original(self, op, [replace(x, lineage=None) for x in xs], y, sc)

    monkeypatch.setattr(Mul, "first_step", independent)
    counterfactual = step_constants(model, ADAM, batch=2, seq_len=2)
    assert counterfactual.forward["product"][0].rms == pytest.approx(1.0)
    with pytest.raises(AssertionError):
        assert abs(counterfactual.params[("readout", 0)].gain - measured.mean()) < 5 * standard_error


def test_common_permutation_output_scale_composes_with_exact_rms():
    model = _permuted_product_model()
    product_op = next(op for op in model.graph.ops if op.output.name == "product")
    baseline = step_constants(model, ADAM, batch=2, seq_len=2)
    model.op_scale[(product_op, 0)] = -2.0
    scaled_result = step_constants(model, ADAM, batch=2, seq_len=2)

    assert scaled_result.forward["product"][0].rms == pytest.approx(
        2.0 * baseline.forward["product"][0].rms
    )


def test_position_dependent_correlated_permutation_variance_is_rejected():
    source = object()
    left_ids = np.array([[0, 1], [0, 1]])
    right_ids = np.array([[0, 1], [1, 0]])
    left = Stat(1.0, lineage=(source, "gaussian", left_ids, np.ones_like(left_ids)), uses=Uses(np.eye(2), 0.0))
    right = Stat(1.0, lineage=(source, "gaussian", right_ids, np.ones_like(right_ids)), uses=Uses(np.eye(2), 0.0))
    op = SimpleNamespace(output=SimpleNamespace(name="position-varying product"))
    context = SimpleNamespace(uses_of=lambda stat: stat.uses)

    message = "position-varying product: correlated permutations give position-dependent variance"
    with pytest.raises(ValueError, match=message):
        Mul().first_step(op, [left, right], None, context)


@pytest.mark.slow
def test_linear_starts_output_coordinate_lineage(monkeypatch):
    """A projection replaces input-coordinate lineage while retaining correlations between its output branches."""
    model = _projected_permuted_product_model()
    predicted = step_constants(model, ADAM, batch=2, seq_len=2)
    product = predicted.forward["product"][0]
    assert product.rms == pytest.approx(math.sqrt(2.0))
    assert product.kurt == pytest.approx(14.25)
    assert product.rho_across == pytest.approx(0.25)

    gain = predicted.params[("readout", 0)].gain
    measured = np.asarray([
        measure_first_step(model.graph, ADAM, {"features": 3, "side": 2, "classes": 2}, {},
                           batch=2, seq=2, seed=seed).gain[("readout", 0)]
        for seed in range(256)
    ])
    standard_error = measured.std(ddof=1) / np.sqrt(measured.size)
    assert abs(gain - measured.mean()) < 5 * standard_error

    original = Linear.first_step

    def independent(self, op, xs, y, sc):
        return replace(original(self, op, xs, y, sc), lineage=None)

    monkeypatch.setattr(Linear, "first_step", independent)
    counterfactual = step_constants(model, ADAM, batch=2, seq_len=2)
    assert counterfactual.forward["product"][0].rms == pytest.approx(1.0)
    with pytest.raises(AssertionError):
        assert counterfactual.forward["product"][0].rms == pytest.approx(math.sqrt(2.0))
