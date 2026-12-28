"""Covariance of executed optimizer updates under fixed parameter storage maps."""
from fractions import Fraction

import pytest
import torch

from tensor_engine.calculus import transform_named, Chain
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize

D = torch.float64


def _trajectory(direction, scale, *, lr=0.037, eps=0.013, decay=0.021, steps=7):
    """Compare W with the storage coordinate V defined by W = scale * V."""
    initial = torch.tensor([[0.7, -1.1], [0.2, 0.9]], dtype=D)
    w = initial.clone().requires_grad_()
    v = (initial / scale).clone().requires_grad_()
    magnitude = abs(scale)
    if direction == "adam":
        mapped_lr, mapped_eps, mapped_decay = lr / magnitude, eps * magnitude, decay * magnitude
    else:
        mapped_lr, mapped_eps, mapped_decay = lr / scale**2, eps, decay * scale**2
    ow = EngineOptimizer([dict(optimizer=Chain(transform_named(direction)), params=[w], direction=direction, lr=lr, eps=eps, weight_decay=decay,
                               betas=(0.73, 0.81))], momentum=0.64)
    ov = EngineOptimizer([dict(optimizer=Chain(transform_named(direction)), params=[v], direction=direction, lr=mapped_lr, eps=mapped_eps,
                               weight_decay=mapped_decay, betas=(0.73, 0.81))], momentum=0.64)
    for step in range(steps):
        # This varying linear loss gives exactly related gradients: dL/dV = scale dL/dW.
        gradient = torch.tensor([[1 + step / 7, (-1) ** step * 0.4],
                                 [-0.3 + step / 11, 0.8 - step / 13]], dtype=D)
        w.grad = gradient.clone()
        v.grad = scale * gradient
        ow.step()
        ov.step()
        torch.testing.assert_close(w, scale * v, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("direction", ["adam", "sgd"])
@pytest.mark.parametrize("scale", [3.0, -2.5, 0.4])
def test_scalar_storage_covariance(direction, scale):
    """Adam uses lr/|s|, eps*|s|, wd*|s|; SGD uses lr/s² and wd*s².

    EngineOptimizer applies decay as AdamW-style lr-coupled decoupled decay before the
    transformed gradient step, so the mapped lr*wd product is invariant.
    """
    _trajectory(direction, scale)


def test_dense_rotation_is_not_an_adam_storage_symmetry():
    rotation = torch.tensor([[2**-0.5, -2**-0.5], [2**-0.5, 2**-0.5]], dtype=D)
    w = torch.tensor([[0.8, -0.2], [0.3, 1.1]], dtype=D, requires_grad=True)
    v = (rotation.T @ w.detach()).requires_grad_()
    ow = EngineOptimizer([dict(optimizer=ADAM, params=[w], direction="adam", lr=0.04, eps=0.01, betas=(0.7, 0.8))])
    ov = EngineOptimizer([dict(optimizer=ADAM, params=[v], direction="adam", lr=0.04, eps=0.01, betas=(0.7, 0.8))])
    for step in range(5):
        gradient = torch.tensor([[1 + step, -0.3], [0.2, 0.7 - step / 9]], dtype=D)
        w.grad = gradient
        v.grad = rotation.T @ gradient
        ow.step()
        ov.step()
    assert not torch.allclose(w, rotation @ v, rtol=1e-6, atol=1e-8)


def _storage_rules(optimizer_name, scale):
    optimizer = ADAM if optimizer_name == "adam" else SGD
    g = Graph()
    inp, out = g.dim("in", width=1), g.dim("out")
    x = g.input("x", inp)
    target = g.linear(x, out, "target", scale=scale)
    control = g.linear(x, out, "control")
    g.loss(g.add(target, control, "sum"))
    return parameterize(derive_for(g, optimizer), optimizer)


@pytest.fixture(scope="module")
def direct(optimizer_name):
    return _storage_rules(optimizer_name, Mono())


@pytest.mark.parametrize("optimizer_name", ["adam", "sgd"], scope="module")
@pytest.mark.parametrize("axis,power", [("width", -2), ("width", -0.5), ("depth", 1), ("depth", 1.5)])
def test_engine_rules_are_covariant_under_fixed_scalar_storage(optimizer_name, axis, power, direct):
    """A fused fixed scale is the storage map W=sV; effective coefficients are invariant."""
    shift = Mono.from_dict({axis: Fraction(str(power))})
    stored = _storage_rules(optimizer_name, shift)
    assert stored["control"] == direct["control"]
    a, b = direct["target"], stored["target"]
    assert shift + b.init_std == a.init_std
    if optimizer_name == "adam":
        assert shift + b.lr == a.lr
        assert b.eps - shift == a.eps
        assert b.weight_decay - shift == a.weight_decay
        assert b.lr + b.weight_decay == a.lr + a.weight_decay
    else:
        assert b.lr + shift * 2 == a.lr
        assert b.weight_decay - shift * 2 == a.weight_decay
