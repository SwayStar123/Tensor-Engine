from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.frontend import trace
from tensor_engine.step_constants import Stat, product_stat, step_constants, table_scaled
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.use_kernels import Uses, across_matrix, coherence, dense


class _Context:
    def uses_of(self, stat):
        return stat.uses

    def pair_correlation(self, stat):
        return float(np.mean(stat.uses.across))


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


def test_zero_power_table_is_rejected_without_resetting_metadata():
    stat = Stat(1.0, share=0.25, mixed=True, uses=Uses(np.eye(2), 0.0))
    with pytest.raises(ValueError, match="zero mean-square multiplier"):
        table_scaled(_Context(), stat, np.zeros((2, 3)))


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

    import tensor_engine.step_constants as constants_module
    original = constants_module.table_scaled

    def independent(sc, stat, table):
        result = original(sc, stat, table)
        independent_uses = Uses(np.diag(np.diag(result.uses.within)), 0.0)
        return replace(result, uses=independent_uses, rho=0.0, rho_across=0.0)

    monkeypatch.setattr(constants_module, "table_scaled", independent)
    counterfactual = step_constants(model, SGD, batch=2, seq_len=3, data=data,
                                    input_stats=input_stats).params[key].gain
    with pytest.raises(AssertionError):
        assert abs(counterfactual - measured.mean()) < 5 * standard_error
