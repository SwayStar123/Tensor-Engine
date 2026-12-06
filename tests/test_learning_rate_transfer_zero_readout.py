"""ZeroReadout Lean theorems: the shipped zero-init tanh MLP and its first SGD step."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_optim import EngineOptimizer

pytestmark = pytest.mark.on_change("tensor_engine/claims/", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")


def _rules():
    return parameterize(derive_for(mlp(depth=2, act="tanh", biases=False), SGD,
                                  init={"W_out": "zero"}), SGD)


def _initial(n, seed, rules):
    gen = torch.Generator().manual_seed(seed)
    return {
        "W_in": torch.randn(n, 2, generator=gen, dtype=torch.float64)
                * rules["W_in"].init_std.value({"width": n}),
        "W_h1": torch.randn(n, n, generator=gen, dtype=torch.float64)
                * rules["W_h1"].init_std.value({"width": n}),
        "W_out": torch.zeros(1, n, dtype=torch.float64),
    }


def _features(params):
    x = torch.tensor([1.0, 0.0], dtype=torch.float64)
    h1 = torch.tanh(torch_ops.linear(x, params["W_in"], 1, 1))
    return torch.tanh(torch_ops.linear(h1, params["W_h1"], 1, 1))


def _output(params):
    return torch_ops.linear(_features(params), params["W_out"], 1, 1)[0]


def _step(initial, eta, rules, changed=None, exponent_shift=0):
    n = initial["W_in"].shape[0]
    params = {name: p.clone().requires_grad_(True) for name, p in initial.items()}
    groups = []
    for name, p in params.items():
        lr = eta * rules[name].lr.value({"width": n})
        if name == changed:
            lr *= n ** exponent_shift
        groups.append(dict(optimizer=SGD, params=[p], lr=lr, direction="sgd", betas=(0.0, 0.0)))
    optimizer = EngineOptimizer(groups)
    ((_output(params) - 1).square() / 2).backward()
    for name in ("W_in", "W_h1"):
        assert torch.count_nonzero(params[name].grad) == 0
    assert torch.count_nonzero(params["W_out"].grad) > 0
    optimizer.step()
    return {name: p.detach() for name, p in params.items()}


def test_zero_readout_engine_exponents():
    rules = _rules()
    assert {name: r.lr for name, r in rules.items()} == {
        "W_in": Mono.of(width=1), "W_h1": Mono(), "W_out": Mono.of(width=-1),
    }
    assert rules["W_in"].init_std == Mono()
    assert rules["W_h1"].init_std == Mono.of(width=Fraction(-1, 2))
    assert rules["W_out"].init_std is None
    assert all(r.multiplier == Mono() for r in rules.values())


@pytest.mark.parametrize("changed", ["W_in", "W_h1"])
@pytest.mark.parametrize("exponent_shift", [-1, 1])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_executed_loss_ignores_hidden_lr_exponent(changed, exponent_shift, seed):
    rules = _rules()
    for n in (17, 41):
        initial = _initial(n, seed, rules)
        moment = _features(initial).square().mean()
        assert 0 < moment < 1
        eta_star = 1 / moment.item()
        # Nonzero learning and a unique loss minimum; these are not a zero-loss history.
        for fraction in (0.4, 1.0, 1.6):
            eta = fraction * eta_star
            reference = _step(initial, eta, rules)
            changed_step = _step(initial, eta, rules, changed, exponent_shift)
            for name in initial:
                assert torch.equal(changed_step[name], reference[name])
            for name in ("W_in", "W_h1"):
                assert torch.equal(changed_step[name], initial[name])
            assert torch.count_nonzero(changed_step["W_out"]) > 0
            output = _output(changed_step)
            torch.testing.assert_close(output, eta * moment, rtol=1e-12, atol=1e-14)
            torch.testing.assert_close((output - 1).square() / 2,
                                       torch.tensor((fraction - 1) ** 2 / 2, dtype=torch.float64),
                                       rtol=1e-12, atol=1e-14)


def test_readout_exponent_change_is_detected():
    rules = _rules()
    initial = _initial(17, 7, rules)
    moment = _features(initial).square().mean()
    eta = 0.4 / moment.item()
    baseline = _output(_step(initial, eta, rules))
    changed = _output(_step(initial, eta, rules, "W_out", 1))
    torch.testing.assert_close(changed, 17 * baseline, rtol=1e-12, atol=1e-14)
    assert abs(changed - baseline) > 1
