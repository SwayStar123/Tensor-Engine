"""Differential test for area Linear: the executable Lean backward map `Ops.linearT` (the shared exe `primcheck`,
op `linearT`; formal/TensorEngine/Ops.lean) against the vector-Jacobian product torch autograd computes for
`torch_ops.linear` w.r.t. its input x.

`linear_backward_adjoint` (Lean) proves `linearT` is the exact adjoint of `linear`; this test ties `linearT` to what
the engine's graph executes in the backward pass. The torch side is `torch.autograd.grad` of the torch_ops function
itself, never a reimplementation. Tolerance as in tests/test_lean_differential.py (summation-order rounding only);
the cases include multi-dim weights (flattened row-major by torch_ops), a factor != 1, and non-square shapes, so a
transposition or flattening mistake would show.
"""
import pytest
import torch

from tensor_engine import torch_ops
from tests.lean_runner import LAKE, floats, runner
from tests.lean_runner import check as _check
from tests.lean_runner import randn as _randn

pytestmark = pytest.mark.skipif(LAKE is None, reason="Lean toolchain (lake) not installed")


@pytest.fixture(scope="module")
def lean():
    return runner("primcheck")


def _vjp(w, x, g, n_out, n_in, factor):
    """torch autograd: the gradient w.r.t. x of <g, linear(x)>, for torch_ops.linear (the executed forward)."""
    x = x.clone().requires_grad_(True)
    y = torch_ops.linear(x, w, n_out, n_in, factor)
    (grad,) = torch.autograd.grad(y, x, grad_outputs=g)
    return grad


def test_linear_backward_is_autograd_of_linear(lean):
    gen = torch.Generator().manual_seed(10)
    cases, refs = [], []
    for m, n in [(1, 1), (3, 5), (8, 16), (16, 7), (1, 9)]:
        w, x, g, k = _randn(gen, m, n), _randn(gen, 1, 1, n), _randn(gen, 1, 1, m), _randn(gen, 1).item()
        cases.append(["linearT", str(m), str(n), *floats(k), *floats(w), *floats(g)])
        refs.append(_vjp(w, x, g, 1, 1, k))
    # multi-dim weights: out dims (2, 3), in dims (4, 2), flattened row-major as torch_ops does
    w, x, g = _randn(gen, 2, 3, 4, 2), _randn(gen, 1, 1, 4, 2), _randn(gen, 1, 1, 2, 3)
    cases.append(["linearT", "6", "8", *floats(0.5), *floats(w), *floats(g)])
    refs.append(_vjp(w, x, g, 2, 2, 0.5))
    # out dims (3,), in dims (2, 2)
    w, x, g = _randn(gen, 3, 2, 2), _randn(gen, 1, 1, 2, 2), _randn(gen, 1, 1, 3)
    cases.append(["linearT", "3", "4", *floats(-1.5), *floats(w), *floats(g)])
    refs.append(_vjp(w, x, g, 1, 2, -1.5))
    # out dims (2, 2), in dims (5,)
    w, x, g = _randn(gen, 2, 2, 5), _randn(gen, 1, 1, 5), _randn(gen, 1, 1, 2, 2)
    cases.append(["linearT", "4", "5", *floats(2.0), *floats(w), *floats(g)])
    refs.append(_vjp(w, x, g, 2, 1, 2.0))
    # a batch of gradients: each row of g is a separate position, so a case per row
    w, x, g = _randn(gen, 4, 6), _randn(gen, 1, 3, 6), _randn(gen, 1, 3, 4)
    full = _vjp(w, x, g, 1, 1, 0.25)
    for t in range(3):
        cases.append(["linearT", "4", "6", *floats(0.25), *floats(w), *floats(g[0, t])])
        refs.append(full[0, t])
    _check(lean(cases), refs, "linear backward (linearT vs autograd of torch_ops.linear)")


def test_linear_backward_distinguishes_the_transpose(lean):
    """The comparison can see a transposition: for a square W, (W^T g) differs from (W g) at O(1)."""
    gen = torch.Generator().manual_seed(11)
    w, g = _randn(gen, 5, 5), _randn(gen, 5)
    (out,) = lean([["linearT", "5", "5", *floats(1.0), *floats(w), *floats(g)]])
    assert (out - w @ g).abs().max() > 1e-3
    assert (out - w.T @ g).abs().max() < 1e-12
