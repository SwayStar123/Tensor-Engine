"""Area NonSmooth (tensor_engine/claims/nonsmooth.py): the relu MLP program against torch autograd.
  * `test_mlp_program_is_backprop` (`netsor_relu_mlp_init`): the program's backward G-vars ARE torch autograd's backprop
    of n.<v, relu(h^D)>_n for a deep relu MLP (D = 3 hidden n x n layers) at init, float64 on CPU, with the executed ops
    (`torch_ops.linear` at factor 1/sqrt(n), `torch_ops.act(., "relu")`; relu' = 1[x > 0], torch's convention)."""
import math

import torch

from tensor_engine import torch_ops

DT = torch.float64
D_HID, S0, SW = 3, 1.0, 1.4


def _relu_t(x):
    return torch_ops.act(x, "relu")


def _drelu_t(x):
    return (x > 0).to(x.dtype)


def _run_mlp(n, gen):
    """The program `mlpMat`, `mlpTr`, `mlpSig`, `mlpPhiE` with the executed ops; returns the 2D + 2 G-vars and the
    weights (for the autograd check)."""
    v = torch_ops.linear(torch.ones(n, dtype=DT), torch.randn(n, n, generator=gen, dtype=DT), 1, 1,
                         factor=1 / math.sqrt(n))
    h = [S0 * torch_ops.linear(torch.ones(n, dtype=DT), torch.randn(n, n, generator=gen, dtype=DT), 1, 1,
                               factor=1 / math.sqrt(n))]
    ws = []
    for _ in range(D_HID):
        w = torch.randn(n, n, generator=gen, dtype=DT)
        ws.append(w)
        h.append(torch_ops.linear(SW * _relu_t(h[-1]), w, 1, 1, factor=1 / math.sqrt(n)))
    g = [v] + h
    delta = v * _drelu_t(h[D_HID])                                   # δ^D = v relu'(h^D)
    for j in range(D_HID):
        w = ws[D_HID - 1 - j]                                        # W_(D-j)
        back = torch_ops.linear(SW * delta, w, 1, 1, factor=1 / math.sqrt(n), transpose=True)
        g.append(back)
        delta = back * _drelu_t(h[D_HID - 1 - j])                    # δ^(D-j-1)
    return g, ws, h


def test_mlp_program_is_backprop():
    """The backward instructions are the chain rule: σw W_lᵀ δ^l/√n equals autograd's ∂(n·f)/∂relu(h^(l-1)) where
    f = ⟨v, relu(h^D)⟩_n (relu' = 1[x > 0], torch's convention)."""
    n = 64
    g, ws, h = _run_mlp(n, torch.Generator().manual_seed(3))
    x = [_relu_t(h[0]).clone().requires_grad_(True)]
    hh = []
    for l in range(D_HID):
        hh.append(torch_ops.linear(SW * x[-1], ws[l], 1, 1, factor=1 / math.sqrt(n)))
        x.append(_relu_t(hh[-1]))
    f = (g[0] * x[-1]).sum()                                         # n·f
    for j in range(D_HID):
        l = D_HID - j                                                # W_l
        grad = torch.autograd.grad(f, x[l - 1], retain_graph=True)[0]
        assert torch.allclose(grad, g[D_HID + 2 + j], atol=1e-10), (j, float((grad - g[D_HID + 2 + j]).abs().max()))
