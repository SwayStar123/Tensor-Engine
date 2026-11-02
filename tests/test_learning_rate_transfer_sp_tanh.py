"""`SPTanh`: the engine's init stds at SP (fan-in W_out) with one shared `EngineOptimizer` SGD lr, on a hand-built
forward of the `mlp` graph, step like a torch twin of `Programs.GenX` at raw rates eta/n, eta, eta n."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_optim import EngineOptimizer

TARGET = 1 / 512
D = torch.float64
FAN_IN = Mono.of(width=Fraction(-1, 2))


def _graph():
    return mlp(depth=2, act="tanh", biases=False)


def _mup_rules():
    return parameterize(derive_for(_graph(), SGD), SGD)


def _sp_init_rules():
    """The engine at SP's init (`init=` override: W_out at the fan-in scale)."""
    return parameterize(derive_for(_graph(), SGD, init={"W_in": Mono(), "W_h1": FAN_IN, "W_out": FAN_IN}), SGD)


def _draws(n, seed):
    """N(0, 1) draws for W_in, W_h1, W_out."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 2, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))


def _genx_raw(draws):
    """GenX raw weights U, W and w = n v, where v = the SP readout (std n^-1/2), so w = sqrt(n) g."""
    n = draws[0].shape[0]
    return draws[0], draws[1], draws[2] * n ** 0.5


def _genx_output(U, W, w, n):
    h2 = torch.tanh(U @ torch.tensor([1.0, 0.0], dtype=D)) @ W.T / n ** 0.5
    return (w * torch.tanh(h2)).sum() / n


def _genx_steps(raw, eta, steps):
    """GenX's steps by autograd of its forward, loss (f - y)^2 / 2: raw rates (eta/n, eta, eta n) on (U, W, w) times
    GenX's factor n give the scales (eta, eta n, eta n^2)."""
    n = raw[0].shape[0]
    scale = [eta, eta * n, eta * n * n]
    params = list(raw)
    for _ in range(steps):
        params = [p.clone().requires_grad_(True) for p in params]
        ((_genx_output(*params, n) - TARGET).square() / 2).backward()
        with torch.no_grad():
            params = [p - s * p.grad for p, s in zip(params, scale)]
    return _genx_output(*params, n)


def _engine_params(draws, rules):
    """Engine-gauge parameters: the draws times the rules' init stds."""
    n = draws[0].shape[0]
    return {"W_in": draws[0] * rules["W_in"].init_std.value({"width": n}),
            "W_h1": draws[1] * rules["W_h1"].init_std.value({"width": n}),
            "W_out": (draws[2] * rules["W_out"].init_std.value({"width": n}))[None]}


def _engine_output(params):
    x = torch.tensor([1.0, 0.0], dtype=D)
    h1 = torch.tanh(torch_ops.linear(x, params["W_in"], 1, 1))
    h2 = torch.tanh(torch_ops.linear(h1, params["W_h1"], 1, 1))
    return torch_ops.linear(h2, params["W_out"], 1, 1)[0]


def _engine_steps(draws, eta, steps, rules):
    """EngineOptimizer SGD steps with the one shared lr eta on every group (SP's lr exponent 0 everywhere)."""
    params = {k: p.requires_grad_(True) for k, p in _engine_params(draws, rules).items()}
    optimizer = EngineOptimizer([dict(params=[p], lr=eta, direction="sgd", betas=(0.0, 0.0)) for p in params.values()])
    for _ in range(steps):
        optimizer.zero_grad()
        ((_engine_output(params) - TARGET).square() / 2).backward()
        optimizer.step()
    return {k: p.detach() for k, p in params.items()}


def test_sp_shares_init_with_engine_and_changes_readout_and_lr():
    """The engine emits SP's init (override) but not SP's lr: it has no shared-lr option, so SP's lr is the
    explicit exponent 0 on every group, which the engine's rule for the same init does not give."""
    mup, sp = _mup_rules(), _sp_init_rules()
    assert {k: r.init_std for k, r in mup.items()} == {"W_in": Mono(), "W_h1": FAN_IN, "W_out": Mono.of(width=-1)}
    assert {k: r.init_std for k, r in sp.items()} == {"W_in": Mono(), "W_h1": FAN_IN, "W_out": FAN_IN}
    assert {k: r.lr for k, r in mup.items()} == {"W_in": Mono.of(width=1), "W_h1": Mono(), "W_out": Mono.of(width=-1)}
    assert {k: r.lr for k, r in sp.items()} == {"W_in": Mono(), "W_h1": Mono.of(width=-1), "W_out": Mono.of(width=-1)}
    assert all(r.multiplier == Mono() for r in sp.values())


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("kappa", [0.5, 2.0, 6.0])
@pytest.mark.parametrize("steps", [1, 2, 3])
def test_engine_sp_steps_are_genx_steps(steps, kappa, seed):
    """T shared-lr SGD steps (eta = kappa / n) give GenX's output after its T steps at rates eta/n, eta, eta n."""
    rules = _sp_init_rules()
    for n in (17, 41, 96):
        draws, eta = _draws(n, seed), kappa / n
        initial = _engine_output(_engine_params(draws, rules))
        torch.testing.assert_close(initial, _genx_output(*_genx_raw(draws), n), rtol=1e-12, atol=1e-14)
        reference = _genx_steps(_genx_raw(draws), eta, steps)
        assert abs(reference - initial) > 1e-3
        after = _engine_output(_engine_steps(draws, eta, steps, rules))
        torch.testing.assert_close(after, reference, rtol=1e-11, atol=1e-13)
