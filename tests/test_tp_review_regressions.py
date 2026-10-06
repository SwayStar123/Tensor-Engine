"""Regression checks for repeated parameters and unsupported rare dropout limits."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.tp.program import LimitModel
from .models import dropout_mlp, prenorm_mlp_stack


def test_depth_tied_parameters_share_one_update_state():
    graph = prenorm_mlp_stack(gain=True)
    graph.tie_depth("W_a", "W_b", "ln")
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "d_model": 4, "d_ff": 8, "out": 3},
                       {"stream": 3}, virtual=16, sample=32)
    for name in graph.depth_tied:
        op = next(op for op in graph.ops if op.param is not None and op.param.name == name)
        assert model.param(op, 0) is model.param(op, 1)
        assert model.param(op, 0) is model.param(op, 2)
        assert f"{name}__1" not in model.state
    trace = model.train(torch.zeros(2, 1, dtype=torch.long), torch.zeros(2, 1, dtype=torch.long), 1,
                        inputs={"x": torch.randn(2, 1, 4, dtype=torch.float64)})
    assert set(trace.updates[0]) == set(model.params)
    assert all(f"{name}__0" in trace.updates[0] for name in graph.depth_tied)
    for name in ("W_a", "W_b"):
        assert len(model.params[f"{name}__0"].history[0]) == 3


@pytest.mark.parametrize("per", ["coordinate", "example"])
@pytest.mark.parametrize("exponent", [Fraction(-1, 4), Fraction(1, 4)])
def test_width_varying_dropout_is_explicitly_unsupported(per, exponent):
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=exponent), per=per)
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "hidden": 4, "out": 3}, virtual=16, sample=32)
    with pytest.raises(NotImplementedError, match="noise ratio"):
        model.forward(torch.zeros(2, 1, dtype=torch.long),
                      inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})


def test_fading_dropout_in_eval_mode_is_identity():
    graph = dropout_mlp(p=0.2, ratio=Mono.of(width=-Fraction(1, 4)))
    derivation = derive_for(graph, ADAM)
    model = LimitModel(graph, derivation, parameterize(derivation, ADAM), ADAM,
                       {"in": 4, "hidden": 4, "out": 3}, virtual=16, sample=32, training=False)
    model.forward(torch.zeros(2, 1, dtype=torch.long),
                  inputs={"x": torch.ones(2, 1, 4, dtype=torch.float64)})


def test_nulltest_guarantee_is_scoped_to_symmetric_null_terms():
    """A rare centered Bernoulli is mean zero but the symmetric bound can fail badly."""
    from tensor_engine.tp.nulltest import Resolution

    terms, probability = 64, 0.001
    resolution = Resolution()
    # On the event all Bernoulli draws are zero, every centered term equals -p.
    total = torch.tensor([-terms * probability], dtype=torch.float64)
    second = torch.tensor([terms * probability ** 2], dtype=torch.float64)
    assert resolution.resolved("asymmetric", total, second, terms).item()
    assert (1 - probability) ** terms > resolution.alpha
    assert "independent symmetric null terms" in str(resolution)
    assert "heuristic otherwise" in str(resolution)
