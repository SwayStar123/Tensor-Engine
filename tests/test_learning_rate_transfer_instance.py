"""The GenX MLP of the `LrTransfer` claims is the engine's SGD-trained `mlp` for every activation
`lr_transfer_activations` covers: the shipped Gaussian-init MLP's SGD steps match a torch twin of GenX."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import SGD, Mono, derive_for, parameterize, torch_ops
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.claims.lr_transfer import LR_TRANSFER_ACTIVATIONS, LR_TRANSFER_UNCOVERED
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_optim import EngineOptimizer

TARGETS = (1 / 512, 1.0)
D = torch.float64
COVERED = [name for name, *_ in LR_TRANSFER_ACTIVATIONS]
MOVED = 1e-6   # a step moves the output by more than this: 10^7 times the comparisons' atol, so they are not vacuous


def _rules(act):
    return parameterize(derive_for(mlp(depth=2, act=act, biases=False), SGD), SGD)


def _raw(n, seed):
    """GenX weights U, W, v, all N(0, 1)."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 2, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
            torch.randn(n, generator=gen, dtype=D))


def _genx_output(U, W, v, n, act):
    h2 = torch_ops.act(U @ torch.tensor([1.0, 0.0], dtype=D), act) @ W.T / n ** 0.5
    return (v * torch_ops.act(h2, act)).sum() / n


def _genx_outputs(raw, eta, target, steps, act):
    """GenX's outputs after each of `steps` SGD steps by autograd of its forward (lr eta n on every raw weight, loss
    (f - y)^2 / 2); `netGradU/W/V` are these gradients (MlpNet.lean)."""
    n = raw[0].shape[0]
    params = [p.clone() for p in raw]
    outputs = []
    for _ in range(steps):
        params = [p.requires_grad_(True) for p in params]
        grads = torch.autograd.grad((_genx_output(*params, n, act) - target).square() / 2, params)
        params = [(p - eta * n * g).detach() for p, g in zip(params, grads)]
        outputs.append(_genx_output(*params, n, act))
    return outputs


def _engine_params(raw, rules):
    n = raw[0].shape[0]
    return {"W_in": raw[0] * rules["W_in"].init_std.value({"width": n}),
            "W_h1": raw[1] * rules["W_h1"].init_std.value({"width": n}),
            "W_out": (raw[2] * rules["W_out"].init_std.value({"width": n}))[None]}


def _engine_output(params, act):
    x = torch.tensor([1.0, 0.0], dtype=D)
    h1 = torch_ops.act(torch_ops.linear(x, params["W_in"], 1, 1), act)
    h2 = torch_ops.act(torch_ops.linear(h1, params["W_h1"], 1, 1), act)
    return torch_ops.linear(h2, params["W_out"], 1, 1)[0]


def _engine_outputs(raw, eta, rules, target, steps, act):
    """Outputs after each of `steps` EngineOptimizer SGD steps, per-group lr = eta (the base constant) * the rule's
    width monomial."""
    n = raw[0].shape[0]
    params = {k: p.requires_grad_(True) for k, p in _engine_params(raw, rules).items()}
    groups = [dict(optimizer=SGD, params=[p], lr=eta * rules[k].lr.value({"width": n}), direction="sgd", betas=(0.0, 0.0))
              for k, p in params.items()]
    optimizer = EngineOptimizer(groups)
    outputs = []
    for _ in range(steps):
        optimizer.zero_grad()
        ((_engine_output(params, act) - target).square() / 2).backward()
        optimizer.step()
        outputs.append(_engine_output({k: p.detach() for k, p in params.items()}, act))
    return outputs


@pytest.mark.parametrize("name, regular", [(name, regular) for name, _, _, regular in LR_TRANSFER_ACTIVATIONS])
def test_covered_activations_read_the_registry(name, regular):
    """A covered activation's executed backward has no jump (no breakpoint), and the claims read it bounded
    (`UniformRegular`) exactly where the registry caps its magnitude."""
    activation = ACTIVATIONS[name]
    assert activation.breakpoints == () and activation.lipschitz is not None
    assert (regular == "UniformRegular") == (activation.magnitude[2] is not None)


def test_every_smooth_registry_activation_is_covered_or_excused():
    """Every registry activation Lipschitz everywhere with no breakpoint is covered, or `LR_TRANSFER_UNCOVERED` says
    why not; the excuses name only such activations."""
    smooth = {name for name, a in ACTIVATIONS.items() if a.breakpoints == () and a.lipschitz is not None}
    assert set(COVERED) | set(LR_TRANSFER_UNCOVERED) == smooth
    assert not set(COVERED) & set(LR_TRANSFER_UNCOVERED)


@pytest.mark.parametrize("act", COVERED)
def test_engine_exponents_are_genx_parametrization(act):
    """Engine W_in = U, W_h1 = W/sqrt(n) (std n^-1/2, lr n^0), W_out = v/n (std n^-1, lr n^-1): the SGD abc-symmetry."""
    rules = _rules(act)
    assert {k: r.init_std for k, r in rules.items()} == {
        "W_in": Mono(), "W_h1": Mono.of(width=Fraction(-1, 2)), "W_out": Mono.of(width=-1)}
    # w_engine = c * w_raw (c = 1, n^-1/2, n^-1) turns SGD lr eta n into eta n c^2: n, 1, n^-1.
    assert {k: r.lr for k, r in rules.items()} == {
        "W_in": Mono.of(width=1), "W_h1": Mono(), "W_out": Mono.of(width=-1)}
    assert all(r.multiplier == Mono() for r in rules.values())


@pytest.mark.parametrize("act", COVERED)
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("eta", [0.5, 1.0, 2.0, 4.0])
def test_engine_step_is_genx_step(eta, seed, target, act):
    """One shipped SGD step (one base constant eta for all three groups) gives GenX's output after its step."""
    rules = _rules(act)
    for n in (17, 41, 96):
        raw = _raw(n, seed)
        initial = _engine_params(raw, rules)
        torch.testing.assert_close(_engine_output(initial, act), _genx_output(*raw, n, act), rtol=1e-12, atol=1e-14)
        (after,) = _engine_outputs(raw, eta, rules, target, 1, act)
        (reference,) = _genx_outputs(raw, eta, target, 1, act)
        assert abs(reference - _genx_output(*raw, n, act)) > MOVED
        torch.testing.assert_close(after, reference, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("act", COVERED)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("eta", [0.25, 1.0, 4.0])
def test_engine_two_steps_are_genx_two_steps(eta, seed, act):
    """Two shipped SGD steps at target 1, one base constant eta in [1/4, 5], give GenX's outputs after each step."""
    rules = _rules(act)
    for n in (17, 41, 96):
        raw = _raw(n, seed)
        engine = _engine_outputs(raw, eta, rules, 1.0, 2, act)
        reference = _genx_outputs(raw, eta, 1.0, 2, act)
        assert abs(reference[0] - _genx_output(*raw, n, act)) > MOVED
        assert abs(reference[1] - reference[0]) > MOVED
        for got, want in zip(engine, reference):
            torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-13)
