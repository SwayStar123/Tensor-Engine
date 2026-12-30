"""Loss gradients through reconverging, differently indexed paths."""
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MSE, Mono, certificate, core, derive_for, solve
from tensor_engine.frontend import trace


def antisymmetric(z):
    return z - z.transpose(1, 2)


def matrix(z):
    z = z.permute(0, 3, 1, 2)
    return z - z.mT


def example(read, rows=False):
    class Module(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.W = nn.Linear(width, 3, bias=False)

        def forward(self, x, y):
            a = self.W(x)
            z = y + (a[:, :, None, :] if rows else a[:, None, None, :])
            return read(z)

    def inputs(m):
        size = (2, 3) if rows else (2,)
        return torch.arange(1, m.W.in_features + 1).float().expand(*size, -1) + torch.arange(
            3 if rows else 1).reshape(-1, 1), torch.randn(2, 3, 3, 3)

    m = Module(8)
    out = m(*inputs(m))
    seed = torch.arange(out.numel(), dtype=out.dtype).reshape_as(out)
    grad, = torch.autograd.grad(out, m.W.weight, seed)
    graph = trace(Module, inputs, (8, 16), dict(x="BHF" if rows else "BF", y="BHWF"), objective=MSE).graph
    return graph, grad


@pytest.mark.parametrize("read", [
    antisymmetric, matrix, lambda z: z.transpose(1, 2) - z, lambda z: torch.sub(z, z.transpose(1, 2)),
    lambda z: z + (-1) * z.permute(0, 2, 1, 3), lambda z: z - z.flip(1),
])
def test_cancelled_broadcast_gets_no_gradient_or_step(read):
    graph, grad = example(read)
    assert not grad.any()
    d, emitted = certificate.emit(lambda: derive_for(graph, ADAM))
    w = d.params["W.weight"]
    assert (d.grad["W.weight"], w.grad, w.mu) == (None, None, None)
    assert "W.weight" in d.unstepped and "W.weight" not in d.gradient_uses
    assert solve.position_reads(graph)[0][graph.tensors["W.weight"]].unread
    assert all(v.kind != "mu" for e in emitted for v in e.variables)


@pytest.mark.parametrize("read, rows", [(lambda z: z - 2 * z.transpose(1, 2), False), (antisymmetric, True)])
def test_surviving_broadcast_keeps_its_conditional_gradient(read, rows):
    graph, grad = example(read, rows)
    assert grad.any()
    d = derive_for(graph, ADAM)
    assert d.params["W.weight"].grad == Mono() and d.params["W.weight"].mu is not None
    assert "consumer-sum noncancellation" in {s.name for s in d.param_stated["W.weight"]}
