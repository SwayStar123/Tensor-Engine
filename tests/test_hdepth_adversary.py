from __future__ import annotations

import pytest
import torch

from experiments.hdepth_adversary import (DTYPE, SearchConfig, _adam_history, _adam_update, _engine, _kappa,
                                            _forward, _initial_weights, _linear_channels, _norm, _propagated_parts, run)
from tensor_engine.calculus import transform_named
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine import ADAM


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
    optimizer = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [parameter], "lr": lr, "eps": eps,
                                  "transform": transform_named("adam"),
                                  "sphere": False, "step": "raw"}])
    for step, gradient in enumerate(gradients, 1):
        expected, moment, variance = _adam_update(expected, gradient, moment, variance, step, lr, eps)
        parameter.grad = gradient.clone()
        optimizer.step()
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def test_functional_adam_has_finite_outer_gradient_at_masked_coordinates():
    parameter = torch.tensor([1.0, -2.0], dtype=DTYPE, requires_grad=True)
    gradient = torch.stack((parameter[0] * 0, parameter[1].square()))
    updated, _, _ = _adam_update(parameter, gradient, torch.zeros_like(parameter),
                                  torch.zeros_like(parameter), 1, 0.03, 1e-8)
    updated.sum().backward()
    assert torch.isfinite(parameter.grad).all()
    assert parameter.grad[0] == 1
    assert parameter.grad[1] == 1.000000000075


def test_channel_recurrence_uses_all_four_channels():
    w0 = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=DTYPE)
    grown = torch.tensor([[0.2, -0.1], [0.3, 0.4]], dtype=DTYPE)
    delta = torch.tensor([[-0.4, 0.5], [0.1, -0.2]], dtype=DTYPE)
    value = torch.tensor([0.7, -1.2], dtype=DTYPE)
    changes = tuple(torch.tensor(v, dtype=DTYPE) for v in ([0.1, 0.2], [-0.3, 0.4], [0.5, -0.6], [0.25, 0.8]))
    actual = _linear_channels(w0, grown, delta, value, changes)
    expected = (delta @ value + delta @ changes[0] + grown @ changes[0],
                w0 @ changes[1] + grown @ changes[1] + w0 @ changes[0],
                w0 @ (changes[2] + changes[3]), grown @ (changes[2] + changes[3]))
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


def test_propagated_recurrence_advances_by_channel_sum():
    cfg = SearchConfig(depths=(2,), width=2, steps=1, epochs=0, restarts=1, search_seeds=1)
    initial = ((torch.eye(2, dtype=DTYPE), torch.eye(2, dtype=DTYPE)),) * 2
    previous = tuple((a + 0.1, b - 0.2) for a, b in initial)
    final = tuple((a + 0.03, b + 0.04) for a, b in previous)
    _, channels = _propagated_parts(initial, (initial, previous, final),
                                    torch.tensor([1.0, -0.5], dtype=DTYPE), cfg, return_channels=True)
    expected = (((0.04756041820363114, 0.047560418203631105), (0.018973571091874142, 0.0), (0.0, 0.0), (0.0, 0.0)),
                ((0.04968129362290543, 0.04968129362290538), (0.028790450244721377, 0.0), (0.011115491392206023, 0.0),
                 (-0.002223098278441204, -0.0022230982784412047)))
    for block, wanted in zip(channels, expected):
        for actual, values in zip(block, wanted):
            torch.testing.assert_close(actual, torch.tensor(values, dtype=DTYPE), rtol=0, atol=1e-15)


def test_propagated_recurrence_crosses_relu_gates_in_both_directions():
    cfg = SearchConfig(depths=(2,), width=2, steps=1, epochs=0, restarts=1, search_seeds=1, norm_eps=0.2)
    initial = ((torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=DTYPE),
                torch.tensor([[0.7, -0.3], [0.2, 0.9]], dtype=DTYPE)),) * 2
    previous = tuple((a + torch.tensor([[-3.0, -0.8], [0.3, -0.8]], dtype=DTYPE),
                      b + torch.tensor([[0.2, -0.1], [-0.4, 0.3]], dtype=DTYPE)) for a, b in initial)
    final = tuple((a + torch.tensor([[-2.0, 0.0], [0.0, -2.0]], dtype=DTYPE),
                   b + torch.tensor([[-0.5, 0.8], [0.6, -0.2]], dtype=DTYPE)) for a, b in previous)
    x = torch.tensor([0.4, -0.7], dtype=DTYPE)
    _, actual = _propagated_parts(initial, (initial, previous, final), x, cfg, return_channels=True)

    stream, change = _norm(x, cfg.norm_eps), torch.zeros_like(x)
    expected, masks = [], []
    for (wa0, wb0), (wap, wbp), (waf, wbf) in zip(initial, previous, final):
        ga, gb, dwa, dwb = wap - wa0, wbp - wb0, waf - wap, wbf - wbp
        u = _norm(stream, cfg.norm_eps)
        du = _norm(stream + change, cfg.norm_eps) - u
        da = (dwa @ u, wa0 @ torch.zeros_like(u), wa0 @ du, ga @ du)
        pre = wa0 @ u
        dh = tuple(torch.relu(pre + d) - torch.relu(pre) for d in da)
        block = (dwb @ torch.relu(pre) + dwb @ dh[0] + gb @ dh[0],
                 wb0 @ dh[1] + gb @ dh[1] + wb0 @ dh[0],
                 wb0 @ (dh[2] + dh[3]), gb @ (dh[2] + dh[3]))
        expected.append(block)
        masks.append((pre > 0, pre + da[0] > 0, pre + da[2] > 0, pre + da[3] > 0))
        stream = stream + len(initial) ** -0.5 * (wb0 @ torch.relu(pre))
        change = change + len(initial) ** -0.5 * sum(block)
    # each channel's gate (masks[1:]: shared, prop, prop_grown) against the init gate (masks[0]): which flips occur
    for channel, (turns_off, turns_on) in {1: (True, True), 2: (False, True), 3: (True, False)}.items():
        assert turns_off == any(torch.any(mask[0] & ~mask[channel]) for mask in masks)
        assert turns_on == any(torch.any(~mask[0] & mask[channel]) for mask in masks)
    for got_block, want_block in zip(actual, expected):
        for got, want in zip(got_block, want_block):
            torch.testing.assert_close(got, want, rtol=2e-15, atol=2e-15)
    torch.testing.assert_close(sum(actual[-1]), sum(expected[-1]), rtol=2e-15, atol=2e-15)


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


def test_search_paired_null_smoke():
    cfg = SearchConfig(depths=(3,), width=4, steps=2, epochs=1, restarts=1,
                       search_seeds=3, heldout_seeds=1, seed=17)
    first = run(cfg)
    assert first == run(cfg)
    row = first["rows"][0]
    assert len(row["searches"]) == 3
    assert all(search["baseline_kappas"] for search in row["searches"])
    assert row["heldout_kappa_mean"] > row["baseline_kappa_mean"]
    assert row["paired_difference_mean"] > 0
    assert all(control["coherent"]["kappa"] > control["independent"]["kappa"]
               for control in row["coherent_controls"])
    disabled = run(SearchConfig(**{**cfg.__dict__, "outer_lr": 0.0}))
    assert abs(disabled["rows"][0]["paired_difference_mean"]) < row["paired_difference_mean"]
    torch.testing.assert_close(torch.tensor(row["heldout_kappa_mean"]),
                               torch.tensor(sum(s["heldout"][0]["kappa"] for s in row["searches"]) / 3),
                               rtol=2e-15, atol=2e-15)
    assert all("baseline_adversary" in search for search in row["searches"])
    assert all("heldout" in control["coherent"] and "adversary" in control["coherent"]
               for control in row["coherent_controls"])
