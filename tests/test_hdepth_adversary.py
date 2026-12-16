from __future__ import annotations

import pytest
import torch

from experiments.hdepth_adversary import (DTYPE, SearchConfig, _adam_history, _adam_update, _engine, _forward, _initial_weights, _norm)
from tensor_engine.calculus import transform_named
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine import ADAM


def test_functional_adam_matches_engine_for_zero_and_small_gradients():
    gradients = (torch.zeros(2, 2, dtype=DTYPE),
                 torch.full((2, 2), 1e-20, dtype=DTYPE),
                 torch.tensor([[0.2, -0.4], [0.0, 0.7]], dtype=DTYPE))
    parameter = torch.nn.Parameter(torch.tensor([[1.0, -2.0], [3.0, -4.0]], dtype=DTYPE))
    expected = parameter.detach().clone()
    moment = torch.zeros_like(expected)
    variance = torch.zeros_like(expected)
    lr, eps = 0.03, 1e-8
    optimizer = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [parameter], "lr": lr, "eps": eps,
                                  "transform": transform_named("adam"),
                                  "sphere": False, "step": "raw"}])
    for step, gradient in enumerate(gradients, 1):
        expected, moment, variance = _adam_update(expected, gradient, moment, variance, step, lr, eps)
        parameter.grad = gradient.clone()
        optimizer.step()
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tied", [False, True])
def test_engine_derived_history_matches_executed_network_each_step(tied):
    cfg = SearchConfig(depths=(3,), width=4, steps=3, train_lr=0.08, adam_eps=1e-8)
    model, optimizer, engine_weights, scale = _engine(3, 4, 123, cfg, tied=tied)
    x = torch.tensor([0.8, -0.4, 1.2, -0.7], dtype=DTYPE)
    probe = torch.tensor([-0.3, 0.9, 0.2, -1.1], dtype=DTYPE)
    initial = _initial_weights(4, 3, 123, cfg, tied=tied)
    expected, expected_states = _adam_history(initial, x, probe, cfg, return_states=True)
    model.params["head__0"].data.copy_(-_norm(probe, cfg.norm_eps)[None] / cfg.width)
    torch.testing.assert_close(torch.tensor(scale), torch.tensor(3 ** -0.5), rtol=2e-15, atol=0)
    torch.testing.assert_close(torch.tensor(optimizer.param_groups[0]["lr"]),
                               torch.tensor(cfg.train_lr / (cfg.width * 3 ** 0.5)), rtol=2e-15, atol=0)
    torch.testing.assert_close(torch.tensor(optimizer.param_groups[0]["eps"]),
                               torch.tensor(cfg.adam_eps / (cfg.width * 3 ** 0.5)), rtol=2e-15, atol=0)
    for step in range(1, cfg.steps + 1):
        optimizer.zero_grad()
        output, _ = model(None, inputs={"x": _norm(x, cfg.norm_eps)[None, None]})
        output[0].sum().backward()
        actual_gradients = tuple(p.grad for p in {id(p): p for pair in engine_weights for p in pair}.values())
        for actual, wanted in zip(actual_gradients, expected_states[step - 1][0]):
            torch.testing.assert_close(actual, wanted, rtol=5e-14, atol=5e-15)
        optimizer.step()
        output, _ = model(None, inputs={"x": _norm(x, cfg.norm_eps)[None, None]})
        functional = _forward(expected[step], _norm(x, cfg.norm_eps), scale, cfg.norm_eps)
        loss = -(_norm(probe, cfg.norm_eps) * _norm(functional, cfg.norm_eps)).mean()
        torch.testing.assert_close(output[0].sum(), loss, rtol=5e-14, atol=5e-15)
        if tied:
            assert len(optimizer.state) == 2
            for snapshot in (initial, expected[step], engine_weights):
                assert all(a is snapshot[0][0] and b is snapshot[0][1] for a, b in snapshot)
        for block, (pair, expected_pair) in enumerate(zip(engine_weights, expected[step])):
            for side, (parameter, wanted) in enumerate(zip(pair, expected_pair)):
                torch.testing.assert_close(parameter, wanted, rtol=5e-14, atol=5e-15)
                state = optimizer.state[parameter]
                expected_moments = expected_states[step - 1][1][block]
                torch.testing.assert_close(state["m"], expected_moments[2 * side], rtol=5e-14, atol=5e-15)
                torch.testing.assert_close(state["v"], expected_moments[2 * side + 1], rtol=5e-14, atol=5e-15)
