from __future__ import annotations

import torch

from experiments.hdepth_adversary import (DTYPE, SearchConfig, _adam_update, _kappa, _linear_channels,
                                            _propagated_parts, run)
from tensor_engine.calculus import transform_named
from tensor_engine.torch_optim import EngineOptimizer


def test_kappa_is_the_exact_aggregate_over_diagonal_ratio():
    a = torch.tensor([1.0, 2.0], dtype=DTYPE)
    b = torch.tensor([-3.0, 4.0], dtype=DTYPE)
    expected = (a + b).square().mean() / (a.square().mean() + b.square().mean())
    assert _kappa((a, b)) == expected


def test_functional_adam_matches_engine_for_zero_and_small_gradients():
    gradients = (torch.zeros(2, 2, dtype=DTYPE),
                 torch.full((2, 2), 1e-20, dtype=DTYPE),
                 torch.tensor([[0.2, -0.4], [0.0, 0.7]], dtype=DTYPE))
    parameter = torch.nn.Parameter(torch.tensor([[1.0, -2.0], [3.0, -4.0]], dtype=DTYPE))
    expected = parameter.detach().clone()
    moment = torch.zeros_like(expected)
    variance = torch.zeros_like(expected)
    lr, eps = 0.03, 1e-8
    optimizer = EngineOptimizer([{"params": [parameter], "lr": lr, "transform": transform_named("adam"),
                                  "sphere": False, "step": "raw"}], betas=(0.9, 0.99), eps=eps)
    for step, gradient in enumerate(gradients, 1):
        expected, moment, variance = _adam_update(expected, gradient, moment, variance, step, lr, eps)
        parameter.grad = gradient.clone()
        optimizer.step()
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def test_channel_recurrence_uses_all_three_channels():
    w0 = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=DTYPE)
    grown = torch.tensor([[0.2, -0.1], [0.3, 0.4]], dtype=DTYPE)
    delta = torch.tensor([[-0.4, 0.5], [0.1, -0.2]], dtype=DTYPE)
    value = torch.tensor([0.7, -1.2], dtype=DTYPE)
    changes = tuple(torch.tensor(v, dtype=DTYPE) for v in ([0.1, 0.2], [-0.3, 0.4], [0.5, -0.6]))
    actual = _linear_channels(w0, grown, delta, value, changes)
    expected = (delta @ value + delta @ changes[0] + grown @ changes[0],
                w0 @ changes[1] + grown @ changes[1] + w0 @ changes[0],
                w0 @ changes[2] + grown @ changes[2])
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


def test_propagated_recurrence_advances_by_channel_sum():
    cfg = SearchConfig(depths=(2,), width=2, steps=1, epochs=0, restarts=1, search_seeds=1)
    initial = ((torch.eye(2, dtype=DTYPE), torch.eye(2, dtype=DTYPE)),) * 2
    previous = tuple((a + 0.1, b - 0.2) for a, b in initial)
    final = tuple((a + 0.03, b + 0.04) for a, b in previous)
    _, channels = _propagated_parts(initial, (initial, previous, final),
                                    torch.tensor([1.0, -0.5], dtype=DTYPE), cfg, return_channels=True)
    # A nonzero shared channel from block zero must enter block one's propagated input.
    assert channels[0][0].abs().sum() > 0
    assert channels[1][2].abs().sum() > 0


def test_search_is_null_calibrated_and_detects_coherent_control():
    cfg = SearchConfig(depths=(3,), width=4, steps=2, epochs=1, restarts=1,
                       search_seeds=3, heldout_seeds=1, seed=17)
    first = run(cfg)
    assert first == run(cfg)
    row = first["rows"][0]
    assert len(row["searches"]) == 3
    assert all(search["baseline_kappas"] for search in row["searches"])
    assert [control["kappa"] for control in row["coherent_controls"]] == [3.0, 3.0]
    assert all(search["heldout"][0]["diagonal"] > 0 for search in row["searches"])
