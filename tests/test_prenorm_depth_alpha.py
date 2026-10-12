import pytest

import torch

from experiments.prenorm_depth_alpha import (
    BASE_EPS,
    BASE_LR,
    _parameter_groups,
    engine_coefficients,
    run_case,
)


def test_gained_experiment_uses_engine_coefficients_and_exact_split():
    hp = engine_coefficients(0.5, 64, 16)
    assert hp["ln"][1] == pytest.approx(BASE_LR)
    assert hp["ln"][2] == pytest.approx(BASE_EPS / (16 * 64))
    assert hp["W_a"][1] == pytest.approx(BASE_LR / 64)
    assert hp["W_b"][1] == pytest.approx(BASE_LR / (64 * 16 ** 0.5))
    for steps in (1, 2):
        assert run_case(16, 4, 0.5, "engine", 0, steps)["residual"] < 1e-10


def test_executed_groups_keep_folded_engine_coordinates():
    theta = {key: [torch.tensor(0.0, requires_grad=True)] for key in ("u", "v", "A", "W_b", "gain")}
    hp = {
        name: (1.0, float(i + 1), float(i + 1) / 10)
        for i, name in enumerate(("W_e", "W_out", "W_a", "W_b", "ln"))
    }
    groups = _parameter_groups(theta, hp, depth=16, alpha=0.5, arm="engine")
    executed = {group["rule_name"]: (group["lr"], group["eps"]) for group in groups}
    assert executed == {name: values[1:] for name, values in hp.items()}


def test_adam_coordinate_change_requires_both_coefficient_transforms():
    c, lr_q, eps_q = 0.25, 0.3, 0.2

    def step(value, lr, eps, gradient):
        parameter = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([{"params": [parameter], "lr": lr, "eps": eps}])
        parameter.grad = torch.tensor(gradient, dtype=torch.float64)
        optimizer.step()
        return parameter.detach()

    q0 = 1.2
    folded = step(q0, lr_q, eps_q, 0.7)
    explicit = c * step(q0 / c, lr_q / c, c * eps_q, c * 0.7)
    raw_lr = c * step(q0 / c, lr_q, c * eps_q, c * 0.7)
    raw_eps = c * step(q0 / c, lr_q / c, eps_q, c * 0.7)
    assert explicit == pytest.approx(folded)
    assert not torch.isclose(raw_lr, folded)
    assert not torch.isclose(raw_eps, folded)
