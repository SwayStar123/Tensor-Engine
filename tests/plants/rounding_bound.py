"""Plants for the rounding bound's refusals (`tensor_engine.rounding_bound`)."""
import math

import torch

from tensor_engine import rounding_bound
from tensor_engine.rounding_bound import Refusal
from tests.plants import Plant

ROWS, CLASSES = torch.tensor([0, 0, 1]), torch.tensor([0, 1, 2])
X = torch.linspace(0.1, 1.2, 12, dtype=torch.float64).reshape(3, 4)


def _recorded(program):
    """(recording, ``program``'s value) on one recorded 3 x 4 leaf."""
    x = X.clone().requires_grad_()
    with rounding_bound.Recording() as recording:
        return recording, program(x)


def _bound(program):
    recording, value = _recorded(program)
    return rounding_bound.Values(recording, value).bound(0)


def _sketched(program):
    recording, value = _recorded(program)
    return rounding_bound.Values(recording, value).sketches(0, 2)


def _fields(program):
    """The backward terms of ``program``'s gradient."""
    recording, _ = _recorded(lambda x: torch.autograd.grad(program(x).sum(), x))
    return recording.gradients[0].fields()


def _gathered(**scaled):
    return _bound(lambda x: torch.zeros(2, 4, dtype=x.dtype).index_add(0, ROWS, x, **scaled))


def _constant_rounded_in_place(x):
    with torch.no_grad():
        scale = torch.arange(4, dtype=x.dtype).mul_(0.1)
    return (x * scale).sum()


def _symmetric_eigenvalues(x):
    return torch.linalg.eigvalsh(x[:, :3] + x[:, :3].T)


def _twice(x):
    (first,) = torch.autograd.grad((x ** 3).sum(), x, create_graph=True)
    return torch.autograd.grad(first.sum(), x)[0]


def _attended_gradient(x, batch):
    """On a batch torch's CPU attention is the fused kernel, whose backward has no derivative."""
    keys = x[batch] * 0.5
    attended = torch.nn.functional.scaled_dot_product_attention(keys, keys, keys)
    return torch.autograd.grad((attended * x).sum(), x)[0]


def _with_unused(**allowed):
    return _bound(lambda x: torch.autograd.grad(x.sum(), [x, torch.ones(1, requires_grad=True)], **allowed)[0])


def _refused(fault, clean, raises=Refusal) -> Plant:
    return Plant(fault, clean, raises=raises)


PLANTS = {
    "tensor_engine.rounding_bound:Reduction.forward": _refused(lambda: _gathered(alpha=2.0), _gathered),
    "tensor_engine.rounding_bound:_cross_entropy": _refused(
        lambda: rounding_bound._cross_entropy(X, CLASSES, label_smoothing=0.1),
        lambda: rounding_bound._cross_entropy(X, CLASSES)),
    "tensor_engine.rounding_bound:_mse_loss": _refused(
        lambda: rounding_bound._mse_loss(X, X, weight=X), lambda: rounding_bound._mse_loss(X, X)),
    "tensor_engine.rounding_bound:_weighted": tuple(
        _refused(lambda a=a, weight=weight: rounding_bound._weighted(torch.tensor([a]), torch.tensor([weight]),
                                                                     torch.ones(1)),
                 lambda: rounding_bound._weighted(torch.ones(1), torch.ones(1), torch.ones(1)))
        for a, weight in ((math.inf, 1.0), (1.0, math.inf))),
    "tensor_engine.rounding_bound:Recording.read": _refused(
        lambda: _bound(_symmetric_eigenvalues), lambda: _bound(torch.sum)),
    "tensor_engine.rounding_bound:Recording.forward_terms": _refused(
        lambda: _bound(_constant_rounded_in_place), lambda: _bound(torch.sum)),
    "tensor_engine.rounding_bound:_derived": tuple(
        _refused(lambda read=read: read(lambda x: _attended_gradient(x, None)),
                 lambda read=read: read(lambda x: _attended_gradient(x, ...)))
        for read in (_bound, _sketched)),
    "tensor_engine.rounding_bound:Recording.user_gradient": _refused(
        _with_unused, lambda: _with_unused(allow_unused=True), RuntimeError),
    "tensor_engine.rounding_bound:Gradient.__init__": _refused(
        lambda: _bound(_twice), lambda: _bound(lambda x: torch.autograd.grad((x ** 3).sum(), x)[0])),
    "tensor_engine.rounding_bound:Gradient.fields": _refused(
        lambda: _fields(_symmetric_eigenvalues), lambda: _fields(torch.exp)),
}
