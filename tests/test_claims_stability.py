"""Area Stability: the operator norm of a Gaussian matrix and the stability of programs under mean-square
perturbations of their inputs, tensor_engine/claims/stability.py.

No engine rule computes from these claims (no exponent reading). The tests check the proved statements numerically,
float64 on CPU, with the executed op (`torch_ops.linear`, factor 1/sqrt(n), also transposed):
  * `gaussian_matrix_operator_norm`: ‖W/√n‖ for iid N(0, 1) W is ≈ 2 (the sharp constant) for n = 64..512, far
    below the proved constant 8; the proved finite-n bound (81 e^-8)^n on the failure probability is < 1;
  * the inequality behind `program_stability`: ms(W δ/√n) ≤ ‖W/√n‖² ms(δ) ≤ 64 ms(δ), forward and transposed,
    also for the worst direction δ (the top singular vector);
  * `program_stability` (1): a program whose inputs are perturbed by O(n^-1/2) in mean square (not rowwise) has
    G-var differences → 0 in mean square, per instruction ≤ ‖W/√n‖² ≤ 64 times the input differences; (2): the deterministic estimate behind
    the transfer of averages, |avg f(G') − avg f(G)|² ≤ L² · 3 (1 + 4 S + Δ) Δ, and averages of a pseudo-Lipschitz
    f of the two programs approach each other.
"""
import math

import pytest
import torch

from tensor_engine import torch_ops

pytestmark = pytest.mark.on_change("tensor_engine/claims/stability.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")


@pytest.fixture(autouse=True)
def _float64():
    """float64 for this module's tensors, restoring the previous default (global torch state must not leak)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _gauss(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, n, generator=g)


def _ms(v: torch.Tensor) -> float:
    return float(v.pow(2).mean())


def test_operator_norm_near_two_below_eight():
    for n in (64, 128, 256, 512):
        a = _gauss(n, n) / math.sqrt(n)
        op = float(torch.linalg.matrix_norm(a, ord=2))
        assert 1.7 < op < 2.3, (n, op)
        assert op < 8.0
    assert 81 * math.exp(-8) < 1          # the proved bound (81 e^-8)^n → 0


def test_ms_of_matrix_vector_product_bounded():
    for n in (64, 256):
        w = _gauss(n, 7 + n)
        a = w / math.sqrt(n)
        op2 = float(torch.linalg.matrix_norm(a, ord=2)) ** 2
        g = torch.Generator().manual_seed(n)
        u, s, vh = torch.linalg.svd(a)
        deltas = [torch.randn(n, generator=g), vh[0], u[:, 0]]
        for d in deltas:
            for transpose in (False, True):
                y = torch_ops.linear(d, w, 1, 1, factor=1 / math.sqrt(n), transpose=transpose)
                assert _ms(y) <= op2 * _ms(d) * (1 + 1e-9)
                assert _ms(y) <= 64 * _ms(d)
        # the worst direction attains ‖A‖²
        y = torch_ops.linear(vh[0], w, 1, 1, factor=1 / math.sqrt(n))
        assert abs(_ms(y) / _ms(vh[0]) - op2) < 1e-9


def _run(ws: list[torch.Tensor], n: int, perturb: float, seed: int):
    """g0 = W0 1, g1 = W1 tanh(g0) (+ perturbation), g2 = W0ᵀ (g1 * tanh'(g0)) (+ perturbation): inputs read the
    earlier G-vars; the perturbation is a non-rowwise vector of mean square perturb². Returns the G-vars (n x 3),
    the inputs x̃^k and, per instruction, (matrix index, transposed)."""
    gen = torch.Generator().manual_seed(seed)
    f = 1 / math.sqrt(n)
    x0 = torch.ones(n)
    g0 = torch_ops.linear(x0, ws[0], 1, 1, factor=f)
    x1 = torch.tanh(g0) + perturb * torch.randn(n, generator=gen)
    g1 = torch_ops.linear(x1, ws[1], 1, 1, factor=f)
    x2 = g1 * (1 - torch.tanh(g0) ** 2) + perturb * torch.randn(n, generator=gen)
    g2 = torch_ops.linear(x2, ws[0], 1, 1, factor=f, transpose=True)
    uses = [(0, False), (1, False), (0, True)]
    return torch.stack([g0, g1, g2], dim=1), [x0, x1, x2], uses


def test_program_stability_and_transfer():
    def f(u: torch.Tensor) -> torch.Tensor:          # pseudo-Lipschitz of degree 1 (L = 1, sup norm)
        return u[:, 1] * u[:, 2] + torch.sin(u[:, 0])

    prev_delta = prev_diff = None
    for n in (128, 512, 2048):
        ws = [_gauss(n, 100 + n), _gauss(n, 200 + n)]
        # ||W/sqrt(n)||^2, 4x cheaper than an SVD
        op2 = [float(torch.linalg.eigvalsh(w64.T @ w64 / n)[-1]) for w64 in (w.double() for w in ws)]
        g, xs, uses = _run(ws, n, 0.0, 1)
        big_s = float(g.abs().amax(dim=1).pow(2).mean())
        deltas, diffs = [], []
        for seed in range(1, 7):                  # perturbation draws (the averages fluctuate; use their rms)
            gp, xps, _ = _run(ws, n, n ** -0.5, seed)
            ms_cols = [_ms(g[:, s] - gp[:, s]) for s in range(3)]
            # per instruction: ms(Δg_k) ≤ ‖W_(mat k)/√n‖² ms(Δx̃_k) ≤ 64 ms(Δx̃_k)
            for k, (m, _transposed) in enumerate(uses):
                dx = _ms(xs[k] - xps[k])
                assert ms_cols[k] <= op2[m] * dx * (1 + 1e-9) + 1e-300
                assert ms_cols[k] <= 64 * dx + 1e-300
            # deterministic transfer estimate
            delta = sum(ms_cols)
            diff = float(f(gp).mean() - f(g).mean())
            assert diff ** 2 <= 1.0 * 3 * (1 + 4 * big_s + delta) * delta + 1e-15
            deltas.append(delta)
            diffs.append(diff ** 2)
        delta, diff = sum(deltas) / len(deltas), math.sqrt(sum(diffs) / len(diffs))
        if prev_delta is not None:
            assert delta < prev_delta
            assert diff < prev_diff                # the averages approach each other (rms over draws)
        prev_delta, prev_diff = delta, diff
    assert prev_delta * 2048 < 10                   # Δ = O(1/n): the inputs differ by O(1/n) in mean square
