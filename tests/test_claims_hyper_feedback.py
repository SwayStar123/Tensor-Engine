"""Area HyperFeedback: the claims in tensor_engine/claims/hyper_feedback.py.

(a) the secant split of the shipped `torch_ops.hyper_update` block, with mixing, write and branch read from the stream:
    transport-plus-write and feedback maps integrated along the segment of two executed trajectories; the shipped
    `torch_ops.sinkhorn` is C^1 across softmax max ties;
(b) the expansion over feedback passes against two executed forward passes, the Gram polynomial of the squared norm and
    of the state's RMS, its coefficients recovered from the curve, and the nonnegative-mixture bound on the norm;
(c) the truncation bounds, with the operator bounds computed as spectral norms of the secant operators, and each secant
    operator's norm at most the largest of its integrand's norms on the segment.
The secant operators are those of the executed trajectories: the claims take them as given, nothing here derives them.
The pass parts V_(L,k) in (b) and (c) come from `coefficients`, a Python reimplementation of the Lean recurrence.
"""
from __future__ import annotations

from math import factorial

import numpy as np
import pytest
import torch
from torch.autograd.functional import jacobian

from tensor_engine import torch_ops

pytestmark = pytest.mark.on_change("tensor_engine/claims/hyper_feedback.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

DT = torch.float64
N, D, SIGMA = 3, 4, 0.7
def _quadrature(nodes):
    points, weights = np.polynomial.legendre.leggauss(nodes)
    return (points + 1) / 2, weights / 2


# ----- the executed stack ---------------------------------------------------------------------------------------------

class Block:
    """One layer: mixing (softmax over sources of a stream-read score), write and branch read from the stream."""

    def __init__(self, gen, scale):
        self.wm = scale * torch.randn(N, N, D, generator=gen, dtype=DT)
        self.bm = scale * torch.randn(N, N, generator=gen, dtype=DT)
        self.wc = scale * torch.randn(N, N, generator=gen, dtype=DT)
        self.wb = scale * torch.randn(D, D, generator=gen, dtype=DT)

    def mixing(self, x):
        return torch.softmax(torch.einsum("jkd,jd->jk", self.wm, x) + self.bm, dim=0)

    def write(self, x):
        return torch.tanh(self.wc @ x.mean(1))

    def branch(self, x):
        return torch.tanh(self.wb @ x.mean(0))

    def forward(self, x):
        return torch_ops.hyper_update(x, self.mixing(x), self.write(x), self.branch(x), SIGMA)

    def transport(self, y, x):
        """The stream argument and the write's inputs at y, the mixing held at its value on x."""
        return torch_ops.hyper_update(y, self.mixing(x), self.write(y), self.branch(y), SIGMA)

    def feedback(self, y, x):
        """The mixing read at y acting on the stream x."""
        return torch_ops.mix_streams(self.mixing(y), x)


def _flat_jacobian(fn, point):
    return jacobian(lambda v: fn(v.reshape(N, D)).reshape(-1), point.reshape(-1))


def secant_operators(block, x, delta, nodes=32):
    """A = integral of the transport-plus-write Jacobians, B = integral of the feedback Jacobians along x + t delta."""
    a = torch.zeros(N * D, N * D, dtype=DT)
    b = torch.zeros(N * D, N * D, dtype=DT)
    for t, w in zip(*_quadrature(nodes)):
        xt = x + float(t) * delta
        a += float(w) * _flat_jacobian(lambda y: block.transport(y, xt), xt)
        b += float(w) * _flat_jacobian(lambda y: block.feedback(y, xt), xt)
    return a, b


def run_stack(depth, seed, scale=0.8, size=0.4):
    """Two executed trajectories, the secant operators per block, and the step differences."""
    gen = torch.Generator().manual_seed(seed)
    blocks = [Block(gen, scale) for _ in range(depth)]
    x_minus = torch.randn(N, D, generator=gen, dtype=DT)
    x_plus = x_minus + size * torch.randn(N, D, generator=gen, dtype=DT)
    start = (x_plus - x_minus).reshape(-1)
    ops, deltas = [], [start]
    for block in blocks:
        ops.append(secant_operators(block, x_minus, x_plus - x_minus))
        x_minus, x_plus = block.forward(x_minus), block.forward(x_plus)
        deltas.append((x_plus - x_minus).reshape(-1))
    return ops, deltas


def coefficients(ops, start, sources=None):
    """V[L][k]: the part of the stack difference after L blocks with k feedback passes (zero source)."""
    sources = sources or [torch.zeros_like(start)] * len(ops)
    rows = [[start] + [torch.zeros_like(start)] * len(ops)]
    for (a, b), source in zip(ops, sources):
        prev = rows[-1]
        rows.append([a @ prev[0] + source] + [a @ prev[k + 1] + b @ prev[k] for k in range(len(ops))])
    return rows


# ----- (a) the secant split ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_block_change_is_transport_plus_write_plus_feedback(seed):
    gen = torch.Generator().manual_seed(seed)
    block = Block(gen, 0.8)
    x = torch.randn(N, D, generator=gen, dtype=DT)
    delta = 0.4 * torch.randn(N, D, generator=gen, dtype=DT)
    a16, b16 = secant_operators(block, x, delta, nodes=16)
    a, b = secant_operators(block, x, delta, nodes=32)
    executed = (block.forward(x + delta) - block.forward(x)).reshape(-1)
    quadrature_error = float(((a - a16) + (b - b16)).mv(delta.reshape(-1)).abs().max())
    assert quadrature_error < 2e-11
    assert torch.allclose(executed, (a + b) @ delta.reshape(-1), rtol=0,
                          atol=max(1e-12, 2 * quadrature_error))
    # the pointwise split: the full Jacobian along the segment is the sum of the two maps
    t = 0.3
    xt = x + t * delta
    full = _flat_jacobian(block.forward, xt)
    split = _flat_jacobian(lambda y: block.transport(y, xt), xt) + _flat_jacobian(lambda y: block.feedback(y, xt), xt)
    assert torch.allclose(full, split, rtol=0, atol=1e-12)
    # the feedback map (the mixing's derivative acting on the stream) is not trivially zero
    assert b.abs().max() > 1e-3


def test_stack_with_different_pass_parameters_has_parameter_source():
    gen = torch.Generator().manual_seed(41)
    plus = [Block(gen, 0.7) for _ in range(3)]
    minus = [Block(gen, 0.7) for _ in range(3)]
    x_minus = torch.randn(N, D, generator=gen, dtype=DT)
    x_plus = x_minus + 0.3 * torch.randn(N, D, generator=gen, dtype=DT)
    start = (x_plus - x_minus).reshape(-1)
    ops, sources = [], []
    for bp, bm in zip(plus, minus):
        ops.append(secant_operators(bp, x_minus, x_plus - x_minus))
        sources.append((bp.forward(x_minus) - bm.forward(x_minus)).reshape(-1))
        x_plus, x_minus = bp.forward(x_plus), bm.forward(x_minus)
    assert sources[0].norm() > 1e-3
    parts = coefficients(ops, start, sources)[len(ops)]
    assert torch.allclose(sum(parts), (x_plus - x_minus).reshape(-1), rtol=0, atol=2e-10)


def test_sinkhorn_jacobian_is_continuous_across_max_ties():
    gen = torch.Generator().manual_seed(5)
    tie = torch.randn(N, N, generator=gen, dtype=DT)
    tie[:, 1] = tie[:, 0]                                           # every row's max shift switches here
    tie[:, 0] += 3.0
    tie[:, 1] += 3.0
    jac = jacobian(lambda v: torch_ops.sinkhorn(v.reshape(N, N), eps=1e-3).reshape(-1), tie.reshape(-1))
    for sign in (1.0, -1.0):
        moved = tie.clone()
        moved[:, 0] += sign * 1e-7
        near = jacobian(lambda v: torch_ops.sinkhorn(v.reshape(N, N), eps=1e-3).reshape(-1), moved.reshape(-1))
        assert torch.allclose(near, jac, rtol=0, atol=1e-5)


# ----- (b) the expansion --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed,depth", [(0, 1), (1, 3), (2, 6)])
def test_stack_difference_is_the_sum_of_the_feedback_pass_parts(seed, depth):
    ops, deltas = run_stack(depth, seed)
    parts = coefficients(ops, deltas[0])
    for L in range(depth + 1):
        # per-block secants are exact; the accumulated error is the quadrature's, far below this tolerance
        total = sum(parts[L][k] for k in range(L + 1))
        assert torch.allclose(total, deltas[L], rtol=0, atol=1e-9 * (1 + L))


@pytest.mark.parametrize("seed", range(3))
def test_gram_polynomial_of_the_squared_norm(seed):
    depth = 3
    ops, deltas = run_stack(depth, seed)
    parts = coefficients(ops, deltas[0])[depth]
    gram = torch.stack(parts) @ torch.stack(parts).T
    for z in (-1.3, 0.0, 0.5, 1.0, 2.0):
        # z-marked stack: blocks (A + z B), the same operators
        state = deltas[0]
        for a, b in ops:
            state = (a + z * b) @ state
        curve = sum(z ** k * parts[k] for k in range(depth + 1))
        assert torch.allclose(state, curve, rtol=1e-10, atol=1e-12)
        poly = sum(gram[i, j] * z ** (i + j) for i in range(depth + 1) for j in range(depth + 1))
        assert float(state @ state) == pytest.approx(float(poly), rel=1e-9)
        rms = float(state.reshape(N, D).pow(2).mean().sqrt())
        assert rms ** 2 == pytest.approx(float(poly) / (N * D), rel=1e-9)
        rms_mixture = sum(abs(z) ** k * float(parts[k].pow(2).mean().sqrt()) for k in range(depth + 1))
        assert rms <= rms_mixture * (1 + 1e-12)
        mixture = sum(abs(z) ** k * float(parts[k].norm()) for k in range(depth + 1))
        assert float(state.norm()) <= mixture * (1 + 1e-12)
    # the coefficients h_s = sum_(i+j=s) <V_i, V_j> are recovered from the curve on an interval
    zs = 0.8 * np.cos((2 * np.arange(2 * depth + 1) + 1) * np.pi / (2 * (2 * depth + 1)))
    curve = []
    for z in zs:
        state = deltas[0]
        for a, b in ops:
            state = (a + float(z) * b) @ state
        curve.append(float(state @ state))
    vandermonde = np.vander(zs, 2 * depth + 1, increasing=True)
    h = np.linalg.solve(vandermonde, np.array(curve))
    expected = [sum(float(gram[i, s - i]) for i in range(depth + 1) if 0 <= s - i <= depth)
                for s in range(2 * depth + 1)]
    # Backward error is amplified by κ(V); this tolerance is 100 κ(V) eps times the coefficient scale.
    atol = 100 * np.linalg.cond(vandermonde) * np.finfo(float).eps * max(1.0, max(abs(e) for e in expected))
    assert np.allclose(h, expected, rtol=0, atol=atol)



# ----- (c) the truncation -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(3))
def test_secant_norm_is_at_most_the_segment_sup(seed):
    gen = torch.Generator().manual_seed(seed + 20)
    block = Block(gen, 0.8)
    x = torch.randn(N, D, generator=gen, dtype=DT)
    delta = 0.4 * torch.randn(N, D, generator=gen, dtype=DT)
    a, b = secant_operators(block, x, delta)
    grid = [x + float(t) * delta for t in np.linspace(0.0, 1.0, 65)]
    sup_a = max(float(torch.linalg.matrix_norm(_flat_jacobian(lambda y: block.transport(y, xt), xt), 2))
                for xt in grid)
    sup_b = max(float(torch.linalg.matrix_norm(_flat_jacobian(lambda y: block.feedback(y, xt), xt), 2))
                for xt in grid)
    assert float(torch.linalg.matrix_norm(a, 2)) <= sup_a * (1 + 1e-9)
    assert float(torch.linalg.matrix_norm(b, 2)) <= sup_b * (1 + 1e-9)


def _bounds(ops):
    a = [max(1.0, float(torch.linalg.matrix_norm(a_l, 2))) for a_l, _ in ops]
    b = [float(torch.linalg.matrix_norm(b_l, 2)) for _, b_l in ops]
    return a, b


@pytest.mark.parametrize("seed,depth", [(0, 2), (1, 4), (2, 7)])
def test_truncation_bounds(seed, depth):
    ops, deltas = run_stack(depth, seed)
    a, b = _bounds(ops)
    gen = torch.Generator().manual_seed(seed + 100)
    sources = [0.05 * torch.randn(deltas[0].shape, generator=gen, dtype=DT) for _ in ops]
    parts = coefficients(ops, deltas[0], sources)[depth]
    size = float(deltas[0].norm()) + sum(float(source.norm()) for source in sources)
    assert sources[0].norm() > 0
    prod_a, lam = float(np.prod(a)), sum(bl / al for al, bl in zip(a, b))
    a0, b0 = sum(al - 1 for al in a), sum(b)
    for k in range(depth + 1):
        assert float(parts[k].norm()) <= size * prod_a * lam ** k / factorial(k) * (1 + 1e-12)
    errors = {}
    for z in (0.0, 0.5, 1.0, 1.5):
        for r in range(depth + 1):
            error = float((sum(z ** k * parts[k] for k in range(depth + 1))
                           - sum(z ** k * parts[k] for k in range(r + 1))).norm())
            errors[z, r] = error
            exact = size * prod_a * np.exp(z * lam) * (z * lam) ** (r + 1) / factorial(r + 1)
            uniform = size * np.exp(a0 + z * b0) * (z * b0) ** (r + 1) / factorial(r + 1)
            assert error <= exact * (1 + 1e-12) + 1e-14
            assert exact <= uniform * (1 + 1e-12) + 1e-14
    executed = deltas[0]
    for (a_l, b_l), source in zip(ops, sources):
        executed = (a_l + b_l) @ executed + source
    assert torch.allclose(sum(parts), executed, rtol=0, atol=1e-11)
    assert errors[1.0, 0] > 1e-6                                    # omitting feedback is not vacuous
    assert errors[0.0, 0] == 0.0                                    # z = 0 has no feedback
