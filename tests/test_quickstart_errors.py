"""Mistakes a new user makes on the README quickstart are refused with what to do instead."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MSE, derive_for, format_table, parameterize, trace
from tensor_engine.errors import FrontendError
from tests.test_batch_norm_statistics import Stack, _rows


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc(x)))


class OwnLoss(MLP):
    def forward(self, x, y):
        return F.mse_loss(super().forward(x), y)


class MaskedScores(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width, bias=False)
        self.register_buffer("bias", torch.full((4, 4), float("-inf")).triu(1))

    def forward(self, x):
        return (self.q(x) @ x.transpose(-1, -2) + self.bias).softmax(-1) @ x


def example(model):
    return (torch.randn(2, 8),)


@pytest.fixture(scope="module")
def traced():
    return trace(MLP, example, (4, 8), {"x": "BF"}, objective=MSE)


@pytest.mark.parametrize("widths, axes, error, match", [
    ((8,), None, ValueError, r"two sizes \(low, high\)"),
    ((4, 8, 16), None, ValueError, r"two sizes \(low, high\)"),
    (8, None, ValueError, r"two sizes \(low, high\)"),
    ((4, 8), {"width": (4, 8)}, TypeError, "or widths=None and axes"),
    (None, None, TypeError, "or widths=None and axes"),
])
def test_trace_names_the_widths_it_takes(widths, axes, error, match):
    with pytest.raises(error, match=match):
        trace(MLP, example, widths, {"x": "BF"}, axes=axes, objective=MSE)


def test_trace_takes_a_list_of_widths():
    assert trace(MLP, example, [4, 8], {"x": "BF"}, objective=MSE).bases == {"width": 4}


def test_trace_takes_an_objective_not_its_name():
    with pytest.raises(TypeError, match="tensor_engine.MSE"):
        trace(MLP, example, (4, 8), {"x": "BF"}, objective="mse")


def test_a_library_loss_names_the_objective_route():
    with pytest.raises(FrontendError, match=r"return the prediction and pass trace\(\.\.\., objective=MSE\)"):
        trace(OwnLoss, lambda model: (torch.randn(2, 8), torch.randn(2, 2)), (4, 8), {"x": "BF", "y": "BF"})


def test_an_additive_score_mask_names_the_attention_mask_route():
    with pytest.raises(FrontendError, match=r"F\.scaled_dot_product_attention with is_causal=True .*"
                                            r"causal-window attn_mask \(True means visible\)"):
        trace(MaskedScores, lambda model: (torch.randn(2, 4, model.q.in_features),), (4, 8), {"x": "BTF"},
              objective=MSE)


def test_derive_parameterize_and_format_name_their_arguments(traced):
    with pytest.raises(TypeError, match=r"traced\.graph"):
        derive_for(traced, ADAM)
    with pytest.raises(TypeError, match="tensor_engine.ADAM"):
        derive_for(traced.graph, torch.optim.Adam)
    derivation = derive_for(traced.graph, ADAM)
    with pytest.raises(TypeError, match="tensor_engine.ADAM"):
        parameterize(derivation, "adam")
    with pytest.raises(TypeError, match=r"parameterize\(derivation, optimizer\)"):
        format_table(derivation)


def test_a_scale_is_a_mapping(traced):
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    with pytest.raises(TypeError, match=r"\{'width': 64\}"):
        traced.init_(MLP(64), rules, 64)


def test_equal_widths_are_refused_at_trace_time():
    with pytest.raises(FrontendError, match=r"two distinct widths needed, got \(4, 4\)"):
        trace(MLP, example, (4, 4), {"x": "BF"}, objective=MSE)


def test_a_builder_whose_first_parameter_is_not_the_width_says_how_build_is_called():
    class Swapped(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.fc = nn.Linear(d_in, 4, bias=False)

        def forward(self, x):
            return self.fc(x)

    with pytest.raises(FrontendError, match=r"(?s)the width=16 build, not the base build, was refused.*calls build\(width\)"):
        trace(Swapped, example, (8, 16), {"x": "BF"}, objective=MSE)


def test_a_reference_without_a_scale_axis_says_to_add_it():
    deep = trace(Stack, _rows(8), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    rules = parameterize(derive_for(deep.graph, ADAM), ADAM)
    scale = {"width": 32, "depth": 3}
    with pytest.raises(ValueError, match=r"missing scaling axis 'depth' in reference: add it"):
        deep.param_groups(Stack(**scale), rules, scale, 1e-3, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99),
                          reference={"width": 16})
