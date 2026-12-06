"""`SPTanh`: SP on the engine's `mlp` graph (the engine's W_in / W_h1 init, SP's fan-in W_out init and one shared
`EngineOptimizer` SGD lr, set by hand) steps like a torch twin of `Programs.GenX` at raw rates eta/n, eta, eta n."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_optim import EngineOptimizer

pytestmark = pytest.mark.on_change("tensor_engine/claims/", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

TARGET = 1 / 512
D = torch.float64
FAN_IN = Mono.of(width=Fraction(-1, 2))


def _graph():
    return mlp(depth=2, act="tanh", biases=False)


def _rules():
    return parameterize(derive_for(_graph(), SGD), SGD)


def _sp_init_stds(rules, n):
    """The engine's W_in / W_h1 init stds; SP's W_out std is fan-in, n^-1/2 (the engine's μP gives n^-1)."""
    return {"W_in": rules["W_in"].init_std.value({"width": n}), "W_h1": rules["W_h1"].init_std.value({"width": n}),
            "W_out": FAN_IN.value({"width": n})}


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
    """Engine-gauge parameters: the draws times SP's init stds."""
    std = _sp_init_stds(rules, draws[0].shape[0])
    return {"W_in": draws[0] * std["W_in"], "W_h1": draws[1] * std["W_h1"], "W_out": (draws[2] * std["W_out"])[None]}


def _engine_output(params, rules):
    """The `mlp` forward with the rules' multipliers."""
    n = params["W_h1"].shape[0]
    mult = {k: r.multiplier.value({"width": n}) for k, r in rules.items()}
    x = torch.tensor([1.0, 0.0], dtype=D)
    h1 = torch.tanh(torch_ops.linear(x, params["W_in"], 1, 1, mult["W_in"]))
    h2 = torch.tanh(torch_ops.linear(h1, params["W_h1"], 1, 1, mult["W_h1"]))
    return torch_ops.linear(h2, params["W_out"], 1, 1, mult["W_out"])[0]


def _engine_steps(draws, eta, steps, rules):
    """EngineOptimizer SGD steps with the one shared lr eta on every group (SP's lr exponent 0 everywhere)."""
    params = {k: p.requires_grad_(True) for k, p in _engine_params(draws, rules).items()}
    optimizer = EngineOptimizer([dict(optimizer=SGD, params=[p], lr=eta, direction="sgd", betas=(0.0, 0.0)) for p in params.values()])
    for _ in range(steps):
        optimizer.zero_grad()
        ((_engine_output(params, rules) - TARGET).square() / 2).backward()
        optimizer.step()
    return {k: p.detach() for k, p in params.items()}


def test_sp_differs_from_engine_in_readout_init_and_lr():
    """SP keeps the engine's W_in / W_h1 init and unit multipliers; it changes
    the W_out init (n^-1 to n^-1/2) and the lr exponents (1, 0, -1 to one shared constant)."""
    rules = _rules()
    assert {k: r.init_std for k, r in rules.items()} == {"W_in": Mono(), "W_h1": FAN_IN, "W_out": Mono.of(width=-1)}
    assert {k: r.lr for k, r in rules.items()} == {"W_in": Mono.of(width=1), "W_h1": Mono(), "W_out": Mono.of(width=-1)}
    assert all(r.multiplier == Mono() for r in rules.values())


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("kappa", [0.5, 2.0, 6.0])
@pytest.mark.parametrize("steps", [1, 2, 3])
def test_engine_sp_steps_are_genx_steps(steps, kappa, seed):
    """T shared-lr SGD steps (eta = kappa / n) give GenX's output after its T steps at rates eta/n, eta, eta n."""
    rules = _rules()
    for n in (17, 41, 96):
        draws, eta = _draws(n, seed), kappa / n
        initial = _engine_output(_engine_params(draws, rules), rules)
        torch.testing.assert_close(initial, _genx_output(*_genx_raw(draws), n), rtol=1e-12, atol=1e-14)
        reference = _genx_steps(_genx_raw(draws), eta, steps)
        assert abs(reference - initial) > 1e-3
        after = _engine_output(_engine_steps(draws, eta, steps, rules), rules)
        torch.testing.assert_close(after, reference, rtol=1e-11, atol=1e-13)
