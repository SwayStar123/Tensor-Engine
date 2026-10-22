import _thread
import math
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import Graph, SGD, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.primitives.reshape import Reshape
from tensor_engine.primitives.scale import Scale
from tensor_engine.coordinate_moments import common_source_product, table_scaled
from tensor_engine.step_constants import Stat, product_stat, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.use_kernels import Uses, across_matrix, coherence, dense, finite_width, indicator_uses
from tensor_engine.validate import measure_first_step


class _Context:
    def uses_of(self, stat):
        return stat.uses

    def pair_correlation(self, stat):
        return float(np.mean(stat.uses.across))


def test_position_index_table_uses_deterministically_selected_entries():
    coordinates = np.tile(np.arange(2), (2, 1))
    base = Stat(1.0, abs_mean=1.0, kurt=1.0, uses=Uses(np.eye(2), np.eye(2)),
                lineage=(object(), "position_index", coordinates, np.ones((2, 2)), None))
    table = np.array([[2.0, 100.0], [100.0, 3.0]])

    actual = table_scaled(_Context(), base, table)
    selected = np.array([2.0, 3.0])
    second = np.mean(selected ** 2)
    assert actual.rms == pytest.approx(math.sqrt(second))
    assert actual.abs == pytest.approx(np.mean(selected))
    assert actual.kurt == pytest.approx(np.mean(selected ** 4) / second ** 2)


def test_composed_tables_keep_exact_between_sequence_covariance():
    base_uses = Uses(np.eye(3), 0.4)
    base = Stat(2.0, uses=base_uses)
    first = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]])
    second = np.array([[2.0, -1.0], [0.25, 3.0], [-2.0, 0.5]])

    actual = table_scaled(_Context(), table_scaled(_Context(), base, first), second)
    product = first * second
    power = np.mean(product ** 2)
    gram = np.mean(product[:, None, :] * product[None, :, :], axis=2) / power

    assert actual.rms == pytest.approx(base.rms * np.sqrt(power))
    np.testing.assert_allclose(actual.uses.within, base_uses.within * gram)
    np.testing.assert_allclose(actual.uses.across, 0.4 * gram)
    independent_projection = Uses(actual.uses.within, float(np.mean(actual.uses.across)))
    assert not np.isclose(
        coherence(independent_projection, Uses(np.eye(3), 0.0), batch=2).shared,
        coherence(actual.uses, Uses(np.eye(3), 0.0), batch=2).shared,
    )
    assert dense(actual.uses, 2)[0, 3] == pytest.approx(0.4 * gram[0, 0])


def test_zero_fixed_table_has_zero_executed_output_gradient_and_gain():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.register_buffer("table", torch.zeros(2, 1))
            self.readout = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.readout(x * self.table)

    traced = trace(Model, lambda m: (torch.randn(2, 2, m.readout.in_features),), (3, 6), {"x": "BTF"})
    graph = traced.graph
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)
    base = {name: size for name, size in traced.base_sizes.items() if name in graph.dims}
    ratios = traced.ratios(3)
    shape = Shape(base, ratios, {})
    model = GraphModel(graph, derivation, rules, shape).double()

    predicted = step_constants(model, SGD, batch=2, seq_len=2)
    inputs = {"x": torch.randn(2, 2, 3, dtype=torch.float64)}
    (logits,), recorded = model(None, record=True, retain_grad=True, inputs=inputs)
    targets = torch.zeros(2, 2, dtype=torch.long)
    F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").div(2).backward()
    measured = measure_first_step(graph, SGD, base, ratios, batch=2, seq=2, derivation=derivation)

    zero_stat = predicted.forward["mul"][0]
    assert zero_stat.rms == zero_stat.abs == 0.0
    np.testing.assert_array_equal(zero_stat.uses.within, np.zeros((2, 2)))
    np.testing.assert_array_equal(across_matrix(zero_stat.uses), np.zeros((2, 2)))
    torch.testing.assert_close(recorded["mul"][0], torch.zeros_like(recorded["mul"][0]))
    torch.testing.assert_close(logits, torch.zeros_like(logits))
    torch.testing.assert_close(model.params["readout.weight__0"].grad,
                               torch.zeros_like(model.params["readout.weight__0"].grad))
    key = ("readout.weight", 0)
    assert predicted.params[key].gain == measured.gain[key] == 0.0
    assert measured.grad_l1[key] == measured.grad_f2[key] == 0.0


def test_fixed_table_finite_width_uses_exact_fourth_cross_moment():
    base = Stat(1.0, uses=Uses(np.eye(2), 0.0))
    pattern = np.array([[2.0, 0.5], [1.0, 3.0]])
    table = np.tile(pattern, (1, 50))
    transformed = table_scaled(_Context(), base, table)

    actual = finite_width(transformed.uses, 100).spread_within[0, 1]
    power = np.mean(table ** 2)
    fourth_cross = np.mean(table[0] ** 2 * table[1] ** 2)
    expected = fourth_cross / power ** 2 / 100
    separate_row_powers = np.mean(table[0] ** 2) * np.mean(table[1] ** 2) / power ** 2 / 100

    assert actual == pytest.approx(expected)
    assert actual != pytest.approx(separate_row_powers)

    rng = np.random.default_rng(20261022)
    draws = rng.standard_normal((20_000, 2, 100))
    grams = np.mean(table[0] * table[1] * draws[:, 0] * draws[:, 1], axis=1) / power
    measured = np.var(grams, ddof=1)
    standard_error = measured * np.sqrt(2 / (grams.size - 1))
    assert abs(actual - measured) < 5 * standard_error
    with pytest.raises(AssertionError):
        assert abs(separate_row_powers - measured) < 5 * standard_error


def test_categorical_fixed_table_spread_is_exact_weighted_collision_variance():
    source = indicator_uses(2, 0.5, 0.5)
    coordinates = np.tile(np.arange(2), (2, 1))
    base = Stat(1.0, abs_mean=1.0, kurt=1.0, uses=source,
                lineage=(object(), "one_hot", coordinates, np.ones((2, 2)), np.full(2, 0.5)))

    actual = table_scaled(_Context(), base, np.array([[1.0, 2.0], [1.0, 2.0]]))
    pair_values = np.array([1.0, 4.0]) / 2.5
    expected_spread = 0.5 * np.mean(pair_values ** 2) - 0.5 ** 2

    assert actual.uses.spread_within[0, 1] == pytest.approx(expected_spread)
    assert actual.uses.spread_across[0, 1] == pytest.approx(expected_spread)
    assert expected_spread == pytest.approx(0.43)
    assert actual.uses.spread_within[0, 0] == pytest.approx(np.var(pair_values))
    with pytest.raises(AssertionError):
        assert actual.uses.spread_within[0, 1] == pytest.approx(source.spread_within[0, 1])


@pytest.mark.parametrize("left,right", [([1.0, 2.0], None), ([1.0, 2.0], [3.0, -1.0])])
def test_fixed_table_common_source_product_uses_weighted_wick_law(monkeypatch, left, right):
    graph = Graph()
    features, classes = graph.dim("features"), graph.dim("classes")
    x = graph.input("x", features, encoding="dense")
    a = graph.scale(x, Mono.of(), "left table")
    a.producer.attrs["table_value"] = left
    if right is None:
        b = a
        right = left
    else:
        b = graph.scale(x, Mono.of(), "right table")
        b.producer.attrs["table_value"] = right
    product = graph.mul(a, b, "table product")
    graph.loss(graph.linear(product, classes, "readout"))
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({"features": 2, "classes": 2}, {}, {}))

    expected = math.sqrt(3.0 * np.mean((np.asarray(left) * np.asarray(right)) ** 2))
    predicted = step_constants(model, SGD, batch=1, seq_len=1).forward["table product"][0].rms
    assert predicted == pytest.approx(expected)

    torch.manual_seed(20261022)
    samples = 100_000
    inputs = {"x": torch.randn(samples, 1, 2, dtype=torch.float64)}
    executed = GraphModel(graph, derivation, parameterize(derivation, SGD),
                          Shape({"features": 2, "classes": 2}, {}, {})).double()
    _, recorded = executed(None, inputs=inputs, record=True)
    squared = recorded["table product"][0].square().reshape(-1).numpy()
    measured = math.sqrt(float(np.mean(squared)))
    standard_error = float(np.std(squared, ddof=1) / math.sqrt(squared.size) / (2.0 * measured))
    assert abs(predicted - measured) < 5 * standard_error

    import tensor_engine.coordinate_moments as moments_module
    original = moments_module.table_scaled

    def discard_lineage(sc, stat, table):
        return replace(original(sc, stat, table), lineage=None)

    monkeypatch.setattr(moments_module, "table_scaled", discard_lineage)
    independent = math.sqrt(np.mean(np.asarray(left) ** 2) * np.mean(np.asarray(right) ** 2))
    counterfactual = step_constants(model, SGD, batch=1, seq_len=1).forward["table product"][0].rms
    assert counterfactual == pytest.approx(independent)
    with pytest.raises(AssertionError):
        assert abs(counterfactual - measured) < 5 * standard_error


@pytest.mark.parametrize("encoding", ["one_hot", "position_index"])
@pytest.mark.parametrize("tables", [
    (None, None),
    ([1.0, 2.0], [3.0, -1.0]),
])
def test_indicator_common_source_product_uses_exact_indicator_law(monkeypatch, encoding, tables):
    graph = Graph()
    features, classes = graph.dim("features"), graph.dim("classes")
    source = graph.input("indices", features, encoding=encoding)
    branches = []
    for name, table in zip(("left", "right"), tables):
        branch = source
        if table is not None:
            branch = graph.scale(source, Mono.of(), name)
            branch.producer.attrs["table_value"] = table
        branches.append(branch)
    product = graph.mul(*branches, "indicator product")
    graph.loss(graph.linear(product, classes, "readout"))
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({"features": 2, "classes": 2}, {}, {}))

    predicted = step_constants(model, SGD, batch=2, seq_len=2).forward["indicator product"][0]
    values = np.ones(2) if tables[0] is None else np.broadcast_to(
        np.asarray(tables[0]) * np.asarray(tables[1]), (2, 2)
    )
    if encoding == "position_index" and values.ndim == 2:
        values = np.diag(values)
    second = float(np.mean(values ** 2))
    fourth = float(np.mean(values ** 4))
    assert predicted.rms == pytest.approx(math.sqrt(second))
    assert predicted.abs == pytest.approx(float(np.mean(np.abs(values))))
    assert predicted.kurt == pytest.approx(fourth / second ** 2)
    if encoding == "one_hot" and tables == (None, None):
        expected = indicator_uses(2, 0.5, 0.5)
        np.testing.assert_allclose(predicted.uses.within, expected.within)
        np.testing.assert_allclose(predicted.uses.across, across_matrix(expected))
        np.testing.assert_allclose(predicted.uses.spread_within, expected.spread_within)
        np.testing.assert_allclose(predicted.uses.spread_across, across_matrix(expected, spread=True))
        np.testing.assert_array_equal(predicted.uses.width_within, np.zeros((2, 2)))
        np.testing.assert_array_equal(predicted.uses.width_across, np.zeros((2, 2)))
        exact_coherence = coherence(predicted.uses, Uses(np.eye(2), 0.0), batch=2).shared
        dropped = Uses(predicted.uses.within, predicted.uses.across)
        assert exact_coherence != pytest.approx(coherence(dropped, Uses(np.eye(2), 0.0), batch=2).shared)

    ids = torch.tensor([[0, 1], [1, 0]]) if encoding == "one_hot" else torch.tensor([[0, 1], [0, 1]])
    inputs = {"indices": F.one_hot(ids, 2).to(torch.float64)}
    executed = GraphModel(graph, derivation, parameterize(derivation, SGD),
                          Shape({"features": 2, "classes": 2}, {}, {})).double()
    _, recorded = executed(None, inputs=inputs, record=True)
    observed = recorded["indicator product"][0]
    selected = observed[observed != 0]
    observed_second = selected.square().mean()
    assert predicted.rms == pytest.approx(float(observed_second.sqrt()))
    assert predicted.abs == pytest.approx(float(selected.abs().mean()))
    assert predicted.kurt == pytest.approx(float(selected.pow(4).mean() / observed_second.square()))

    import tensor_engine.coordinate_moments as moments_module
    original = moments_module._indicator_product

    def drop_law_components(a, b, source_uses, name):
        result = original(a, b, source_uses, name)
        return replace(result, uses=Uses(result.uses.within, result.uses.across))

    monkeypatch.setattr(moments_module, "_indicator_product", drop_law_components)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=2).forward["indicator product"][0]
    if encoding == "one_hot":
        counterfactual_coherence = coherence(counterfactual.uses, Uses(np.eye(2), 0.0), batch=2).shared
        with pytest.raises(AssertionError):
            assert counterfactual_coherence == pytest.approx(
                coherence(predicted.uses, Uses(np.eye(2), 0.0), batch=2).shared
            )


@pytest.mark.parametrize("permuted", [False, True])
def test_gaussian_product_has_exact_finite_width_variance(permuted):
    n = 4
    correlation = 0.35
    source_uses = Uses(np.array([[1.0, correlation], [correlation, 1.0]]), 0.0)
    coordinates = np.tile(np.arange(n), (2, 1))
    right = coordinates[:, ::-1] if permuted else coordinates
    source = object()
    a = Stat(1.0, uses=source_uses,
             lineage=(source, "gaussian", coordinates, np.ones_like(coordinates, dtype=float), None))
    b = Stat(1.0, uses=source_uses,
             lineage=(source, "gaussian", right, np.ones_like(right, dtype=float), None))
    actual = common_source_product(_Context(), a, b, "product")

    rng = np.random.default_rng(20261022)
    draws = rng.multivariate_normal(np.zeros(2), source_uses.within, size=(150_000, n)).transpose(0, 2, 1)
    left = draws
    right_draws = draws[:, :, ::-1] if permuted else draws
    products = left * right_draws
    pair_grams = np.mean(products[:, 0] * products[:, 1], axis=1) / actual.rms ** 2
    measured = n * np.var(pair_grams, ddof=1)
    squared_deviations = n * (pair_grams - pair_grams.mean()) ** 2
    standard_error = np.std(squared_deviations, ddof=1) / math.sqrt(pair_grams.size)

    assert abs(actual.uses.width_within[0, 1] - measured) < 5 * standard_error
    independent_gaussian = 1.0 + actual.uses.within[0, 1] ** 2
    with pytest.raises(AssertionError):
        assert abs(independent_gaussian - measured) < 5 * standard_error

    other_draws = rng.multivariate_normal(np.zeros(2), source_uses.within, size=(150_000, n)).transpose(0, 2, 1)
    other_right = other_draws[:, :, ::-1] if permuted else other_draws
    across_grams = np.mean(products[:, 0] * (other_draws * other_right)[:, 1], axis=1) / actual.rms ** 2
    measured_across = n * np.var(across_grams, ddof=1)
    across_deviations = n * (across_grams - across_grams.mean()) ** 2
    across_standard_error = np.std(across_deviations, ddof=1) / math.sqrt(across_grams.size)

    assert abs(actual.uses.width_across[0, 1] - measured_across) < 5 * across_standard_error
    with pytest.raises(AssertionError):
        assert abs(0.0 - measured_across) < 5 * across_standard_error


def test_fixed_tables_compose_through_feature_permutation(monkeypatch):
    graph = Graph()
    side, classes = graph.dim("side"), graph.dim("classes")
    x = graph.input("x", (side, side), encoding="dense")
    first = graph.scale(x, Mono.of(), "first table")
    first.producer.attrs["table_value"] = [[1.0, 2.0], [3.0, 4.0]]
    permuted = graph.reshape(first, (side, side), "transpose", order=(0, 1, 3, 2))
    second = graph.scale(permuted, Mono.of(), "second table")
    second.producer.attrs["table_value"] = [[2.0, -1.0], [0.5, 3.0]]
    graph.loss(graph.linear(second, classes, "readout"))
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({"side": 2, "classes": 2}, {}, {}))

    predicted = step_constants(model, SGD, batch=2, seq_len=2)
    combined = np.array(first.producer.attrs["table_value"]).T * np.array(second.producer.attrs["table_value"])
    expected_rms = np.sqrt(np.mean(combined ** 2))
    separate_rms = np.sqrt(np.mean(np.array(first.producer.attrs["table_value"]) ** 2)
                           * np.mean(np.array(second.producer.attrs["table_value"]) ** 2))
    assert predicted.forward["second table"][0].rms == pytest.approx(expected_rms)
    assert expected_rms != pytest.approx(separate_rms)

    gain = predicted.params[("readout", 0)].gain
    measured = np.asarray([
        measure_first_step(graph, SGD, {"side": 2, "classes": 2}, {}, batch=2, seq=2, seed=seed).gain[
            ("readout", 0)
        ]
        for seed in range(256)
    ])
    standard_error = measured.std(ddof=1) / np.sqrt(measured.size)
    assert abs(gain - measured.mean()) < 5 * standard_error

    original = Reshape.first_step

    def forget_table(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)
        return replace(rule, table=None, table_base=None)

    monkeypatch.setattr(Reshape, "first_step", forget_table)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=2)
    assert counterfactual.forward["second table"][0].rms == pytest.approx(separate_rms)
    with pytest.raises(AssertionError):
        assert abs(counterfactual.params[("readout", 0)].gain - measured.mean()) < 5 * standard_error


def test_product_backward_preserves_matrix_across_kernel():
    gradient_across = np.array([[0.2, 0.4], [0.6, 0.8]])
    factor_across = np.array([[0.5, -0.25], [0.75, 1.0]])
    gradient = Stat(2.0, uses=Uses(np.eye(2), gradient_across))
    factor = Stat(3.0, uses=Uses(np.eye(2), factor_across))

    actual = product_stat(_Context(), gradient, factor)
    expected = gradient_across * factor_across

    np.testing.assert_allclose(actual.uses.across, expected)
    assert actual.rho_across == pytest.approx(float(np.mean(expected)))
    assert np.ndim(actual.rho_across) == 0


def test_traced_fixed_table_covariance_reaches_executed_first_step(monkeypatch):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.register_buffer("table", torch.tensor([[2.0], [-3.0], [0.5]]))
            self.head = nn.Linear(width, 2, bias=False)
            nn.init.zeros_(self.head.weight)

        def forward(self, x):
            return self.head(x * self.table)

    traced = trace(Model, lambda m: (torch.randn(2, 3, m.width),), (32, 64), {"x": "BTF"})
    derivation = derive_for(traced.graph, SGD)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    ratios = traced.ratios(32)
    rules = parameterize(derivation, SGD)
    model = GraphModel(traced.graph, derivation, rules, Shape(base, ratios, {}))
    uses = Uses(np.ones((3, 3)), 0.0)
    input_stats = {"x": Stat(1.0, uses=uses)}
    data = DataLaw(targets=(1.0, 0.0))
    key = ("head.weight", 0)
    predicted = step_constants(model, SGD, batch=2, seq_len=3, data=data,
                               input_stats=input_stats).params[key].gain
    measured = []
    for seed in range(128):
        torch.manual_seed(seed)
        executed = GraphModel(traced.graph, derivation, rules, Shape(base, ratios, {})).double()
        x = torch.randn(2, 1, 32, dtype=torch.float64).expand(-1, 3, -1)
        (logits,), _ = executed(None, inputs={"x": x})
        targets = torch.zeros(2, 3, dtype=torch.long)
        F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").div(2).backward()
        measured.append(executed.params["head.weight__0"].grad.square().sum().item())
    measured = np.asarray(measured)
    standard_error = measured.std(ddof=1) / np.sqrt(measured.size)

    assert abs(predicted - measured.mean()) < 5 * standard_error

    import tensor_engine.coordinate_moments as moments_module
    original = moments_module.table_scaled

    def independent(sc, stat, table):
        result = original(sc, stat, table)
        independent_uses = Uses(np.diag(np.diag(result.uses.within)), 0.0)
        return replace(result, uses=independent_uses, rho=0.0, rho_across=0.0)

    monkeypatch.setattr(moments_module, "table_scaled", independent)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=3, data=data,
                                    input_stats=input_stats).params[key].gain
    with pytest.raises(AssertionError):
        assert abs(counterfactual - measured.mean()) < 5 * standard_error


def test_fixed_tables_compose_through_scalar_scale(monkeypatch):
    graph = Graph()
    features, classes = graph.dim("features"), graph.dim("classes")
    x = graph.input("x", features, encoding="dense")
    first = graph.scale(x, Mono.of(), "first table")
    first.producer.attrs["table_value"] = [2.0, -3.0, 0.5, 1.0]
    scaled = graph.scale(first, Mono.of(), "scalar")
    scaled.producer.attrs["base_factor"] = 2.0
    second = graph.scale(scaled, Mono.of(), "second table")
    second.producer.attrs["table_value"] = [-1.0, 0.25, 4.0, 2.0]
    graph.loss(graph.linear(second, classes, "readout"))
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({"features": 4, "classes": 2}, {}, {}))
    expected = 2.0 * math.sqrt((4.0 + 0.5625 + 4.0 + 4.0) / 4.0)
    predicted = step_constants(model, SGD, batch=2, seq_len=3)
    assert predicted.forward["second table"][0].rms == pytest.approx(expected)

    original = Scale.first_step

    def discard(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)
        return replace(rule, table=None, table_base=None) if "table_value" not in op.attrs else rule

    monkeypatch.setattr(Scale, "first_step", discard)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=3)
    separate = (2.0 * math.sqrt((4.0 + 9.0 + 0.25 + 1.0) / 4.0)
                * math.sqrt((1.0 + 0.0625 + 16.0 + 4.0) / 4.0))
    assert counterfactual.forward["second table"][0].rms == pytest.approx(separate)
    with pytest.raises(AssertionError):
        assert counterfactual.forward["second table"][0].rms == pytest.approx(expected)


def test_fixed_table_output_scale_composes_with_exact_rms_and_pending_table():
    graph = Graph()
    features, classes = graph.dim("features"), graph.dim("classes")
    x = graph.input("x", features, encoding="dense")
    first = graph.scale(x, Mono.of(), "first table")
    first.producer.attrs["table_value"] = [1.0, 2.0]
    second = graph.scale(first, Mono.of(), "second table")
    second.producer.attrs["table_value"] = [3.0, 4.0]
    graph.loss(graph.linear(second, classes, "readout"))
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({"features": 2, "classes": 2}, {}, {}))

    baseline = step_constants(model, SGD)
    model.op_scale[(first.producer, 0)] = 2.0
    scaled_result = step_constants(model, SGD)

    assert baseline.forward["first table"][0].rms == pytest.approx(math.sqrt(2.5))
    assert scaled_result.forward["first table"][0].rms == pytest.approx(math.sqrt(10.0))
    assert scaled_result.forward["second table"][0].rms == pytest.approx(2.0 * math.sqrt(36.5))


def test_one_hot_tables_use_declared_categorical_law(monkeypatch):
    graph = Graph()
    features, classes = graph.dim("features"), graph.dim("classes")
    source = graph.input("tokens", features)
    left = graph.scale(source, Mono.of(), "left")
    left.producer.attrs["table_value"] = [1.0, 3.0]
    right = graph.scale(source, Mono.of(), "right")
    right.producer.attrs["table_value"] = [2.0, 4.0]
    product = graph.mul(left, right, "product")
    graph.loss(graph.linear(product, classes, "readout"))
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                       Shape({"features": 2, "classes": 2}, {}, {}))
    data = DataLaw(tokens=(0.9, 0.1))

    predicted = step_constants(model, SGD, batch=2, seq_len=2, data=data)
    table_stat = predicted.forward["left"][0]
    assert table_stat.rms == pytest.approx(math.sqrt(1.8))
    assert table_stat.abs == pytest.approx(1.2)
    assert table_stat.kurt == pytest.approx(9.0 / 1.8 ** 2)
    np.testing.assert_allclose(table_stat.uses.within, [[1.0, 0.5], [0.5, 1.0]])
    np.testing.assert_allclose(table_stat.uses.across, np.full((2, 2), 0.5))
    np.testing.assert_array_equal(table_stat.uses.width_within, np.zeros((2, 2)))
    np.testing.assert_array_equal(table_stat.uses.width_across, np.zeros((2, 2)))
    product_statistic = predicted.forward["product"][0]
    assert product_statistic.rms == pytest.approx(math.sqrt(18.0))
    assert product_statistic.abs == pytest.approx(3.0)
    assert product_statistic.kurt == pytest.approx(2088.0 / 18.0 ** 2)
    gain = predicted.params[("readout", 0)].gain

    import tensor_engine.step_constants as constants_module
    original = constants_module._input_stat

    def uniform_categorical_law(tensor, context):
        stat = original(tensor, context)
        if stat.lineage is None or stat.lineage[1] != "one_hot":
            return stat
        source_id, law, coordinates, weights, probabilities = stat.lineage
        uniform = np.full_like(probabilities, 1.0 / len(probabilities))
        return replace(stat, lineage=(source_id, law, coordinates, weights, uniform))

    monkeypatch.setattr(constants_module, "_input_stat", uniform_categorical_law)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=2, data=data)
    with pytest.raises(AssertionError):
        assert counterfactual.forward["left"][0].rms == pytest.approx(math.sqrt(1.8))
    with pytest.raises(AssertionError):
        assert counterfactual.forward["product"][0].rms == pytest.approx(math.sqrt(18.0))
    with pytest.raises(AssertionError):
        assert counterfactual.params[("readout", 0)].gain == pytest.approx(gain)


def _chained_product_model(encoding):
    graph = Graph()
    features, classes = graph.dim("features"), graph.dim("classes")
    source = graph.input("source", features, encoding=encoding)
    square = graph.mul(source, source, "square")
    cube = graph.mul(square, source, "cube")
    graph.loss(graph.linear(cube, classes, "readout"))
    derivation = derive_for(graph, SGD)
    return GraphModel(graph, derivation, parameterize(derivation, SGD),
                      Shape({"features": 2, "classes": 2}, {}, {}))


def test_gaussian_chained_product_keeps_exact_monomial_and_finite_width(monkeypatch):
    model = _chained_product_model("dense")
    predicted = step_constants(model, SGD, batch=2, seq_len=2)
    cube = predicted.forward["cube"][0]
    assert cube.rms == pytest.approx(math.sqrt(15.0))
    assert cube.abs == pytest.approx(2.0 * math.sqrt(2.0 / math.pi))
    assert cube.kurt == pytest.approx(10395.0 / 225.0)
    np.testing.assert_allclose(cube.uses.within, np.eye(2))
    np.testing.assert_allclose(cube.uses.across, np.zeros((2, 2)))
    np.testing.assert_allclose(cube.uses.width_within, [[45.2, 1.0], [1.0, 45.2]])
    np.testing.assert_allclose(cube.uses.width_across, np.ones((2, 2)))
    gain = predicted.params[("readout", 0)].gain

    from tensor_engine.primitives.mul import Mul
    original = Mul.first_step

    def discard_product_source(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)
        return replace(rule, lineage=None, source_power=None, product_sources=()) if op.output.name == "square" else rule

    monkeypatch.setattr(Mul, "first_step", discard_product_source)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=2)
    with pytest.raises(AssertionError):
        assert counterfactual.forward["cube"][0].rms == pytest.approx(math.sqrt(15.0))
    with pytest.raises(AssertionError):
        assert counterfactual.params[("readout", 0)].gain == pytest.approx(gain)


def test_gaussian_fourth_power_associations_finish_with_exact_statistics():
    predictions = []
    expired = threading.Event()

    def interrupt():
        expired.set()
        _thread.interrupt_main()

    timer = threading.Timer(5.0, interrupt)
    timer.start()
    try:
        for balanced in (True, False):
            graph = Graph()
            features, classes = graph.dim("features"), graph.dim("classes")
            source = graph.input("source", features, encoding="dense")
            square = graph.mul(source, source, "square")
            if balanced:
                fourth = graph.mul(square, square, "fourth")
            else:
                cube = graph.mul(square, source, "cube")
                fourth = graph.mul(cube, source, "fourth")
            graph.loss(graph.linear(fourth, classes, "readout"))
            derivation = derive_for(graph, SGD)
            model = GraphModel(graph, derivation, parameterize(derivation, SGD),
                               Shape({"features": 2, "classes": 2}, {}, {}))
            predictions.append(step_constants(model, SGD, batch=2, seq_len=2))
    except KeyboardInterrupt:
        if expired.is_set():
            raise TimeoutError("fourth-power first-step derivation exceeded five seconds") from None
        raise
    finally:
        timer.cancel()
        timer.join()

    for predicted in predictions:
        fourth = predicted.forward["fourth"][0]
        assert fourth.rms == pytest.approx(math.sqrt(105.0))
        assert fourth.kurt == pytest.approx(2027025.0 / 105.0 ** 2)
    gains = [predicted.params[("readout", 0)].gain for predicted in predictions]
    assert gains[0] > 0.0
    assert math.isfinite(gains[0])
    assert gains[0] == pytest.approx(gains[1])


def test_one_hot_chained_product_preserves_complete_use_law(monkeypatch):
    model = _chained_product_model("one_hot")
    predicted = step_constants(model, SGD, batch=2, seq_len=2)
    cube = predicted.forward["cube"][0]
    expected = indicator_uses(2, 0.5, 0.5)
    assert cube.rms == pytest.approx(1.0)
    assert cube.abs == pytest.approx(1.0)
    assert cube.kurt == pytest.approx(1.0)
    for actual, wanted in ((cube.uses.within, expected.within),
                           (across_matrix(cube.uses), across_matrix(expected)),
                           (cube.uses.spread_within, expected.spread_within),
                           (across_matrix(cube.uses, spread=True), across_matrix(expected, spread=True))):
        np.testing.assert_allclose(actual, wanted)
    np.testing.assert_array_equal(cube.uses.width_within, np.zeros((2, 2)))
    np.testing.assert_array_equal(cube.uses.width_across, np.zeros((2, 2)))
    exact_coherence = coherence(cube.uses, Uses(np.eye(2), 0.0), batch=2).shared
    gain = predicted.params[("readout", 0)].gain

    from tensor_engine.primitives.mul import Mul
    original = Mul.first_step

    def discard_product_source(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)
        return replace(rule, lineage=None, source_power=None, product_sources=()) if op.output.name == "square" else rule

    monkeypatch.setattr(Mul, "first_step", discard_product_source)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=2)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(counterfactual.forward["cube"][0].uses.within, expected.within)
    with pytest.raises(AssertionError):
        assert coherence(counterfactual.forward["cube"][0].uses, Uses(np.eye(2), 0.0), batch=2).shared == pytest.approx(
            exact_coherence)
    with pytest.raises(AssertionError):
        assert counterfactual.params[("readout", 0)].gain == pytest.approx(gain)
