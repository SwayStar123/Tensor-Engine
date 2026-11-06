"""Area HyperFeedback: the claims in tensor_engine/claims/hyper_feedback.py.

(a) names and Lean templates;
(b) the secant split of the shipped `torch_ops.hyper_update` block, with mixing, write and branch read from the stream:
    transport-plus-write and feedback maps integrated along the segment of two executed trajectories;
(c) the expansion over feedback passes against two executed forward passes, the Gram polynomial of the squared norm,
    its coefficients recovered from the curve, and the realisation of Gram triples;
(d) the truncation bounds, with the operator bounds computed as spectral norms of the secant operators.
The secant operators are those of the executed trajectories: the claims take them as given, nothing here derives them.
"""
from __future__ import annotations

from math import factorial

import numpy as np
import pytest
import torch
from torch.autograd.functional import jacobian

from tensor_engine import torch_ops
from tensor_engine.claims.hyper_feedback import (AREA, CLAIMS, HYPER_FEEDBACK_EXPANSION, HYPER_FEEDBACK_SECANT,
                                                 HYPER_FEEDBACK_TRUNCATION)

DT = torch.float64
N, D, SIGMA = 3, 4, 0.7
NODES, WEIGHTS = np.polynomial.legendre.leggauss(16)
NODES, WEIGHTS = (NODES + 1) / 2, WEIGHTS / 2          # Gauss-Legendre on [0, 1]; exact to rounding for these smooth maps


# ----- (a) names and templates ---------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "HyperFeedback"
    assert [c.name for c in CLAIMS] == ["hyper_feedback_expansion", "hyper_feedback_secant",
                                         "hyper_feedback_truncation"]
    assert all(not c.terms and not c.facts for c in CLAIMS)


def test_lean_templates_fill_and_name_the_proved_theorems():
    for claim in CLAIMS:
        assert "{c" not in claim._fill(claim.lean_identity)
        assert f"def {claim.name}_identity : Prop" in claim.lean()
        assert claim.lean().count("(") == claim.lean().count(")")
    assert "HyperFeedback.feedbackCoeff" in HYPER_FEEDBACK_EXPANSION.lean()
    assert "Ops.hyperUpdate" in HYPER_FEEDBACK_SECANT.lean()
    assert "Real.exp (A0 + z * B0)" in HYPER_FEEDBACK_TRUNCATION.lean()
    assert "no such bound is derived" in HYPER_FEEDBACK_TRUNCATION.statement and "not proved" in HYPER_FEEDBACK_TRUNCATION.statement
    assert "none is derived" in HYPER_FEEDBACK_EXPANSION.statement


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


def secant_operators(block, x, delta):
    """A = integral of the transport-plus-write Jacobians, B = integral of the feedback Jacobians along x + t delta."""
    a = torch.zeros(N * D, N * D, dtype=DT)
    b = torch.zeros(N * D, N * D, dtype=DT)
    for t, w in zip(NODES, WEIGHTS):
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


def coefficients(ops, start):
    """V[L][k]: the part of the stack difference after L blocks with k feedback passes (zero source)."""
    rows = [[start] + [torch.zeros_like(start)] * len(ops)]
    for a, b in ops:
        prev = rows[-1]
        rows.append([a @ prev[0]] + [a @ prev[k + 1] + b @ prev[k] for k in range(len(ops))])
    return rows


# ----- (b) the secant split ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_block_change_is_transport_plus_write_plus_feedback(seed):
    gen = torch.Generator().manual_seed(seed)
    block = Block(gen, 0.8)
    x = torch.randn(N, D, generator=gen, dtype=DT)
    delta = 0.4 * torch.randn(N, D, generator=gen, dtype=DT)
    a, b = secant_operators(block, x, delta)
    executed = (block.forward(x + delta) - block.forward(x)).reshape(-1)
    assert torch.allclose(executed, (a + b) @ delta.reshape(-1), rtol=0, atol=1e-11)
    # the pointwise split: the full Jacobian along the segment is the sum of the two maps
    t = 0.3
    xt = x + t * delta
    full = _flat_jacobian(block.forward, xt)
    split = _flat_jacobian(lambda y: block.transport(y, xt), xt) + _flat_jacobian(lambda y: block.feedback(y, xt), xt)
    assert torch.allclose(full, split, rtol=0, atol=1e-12)
    # the feedback map (the mixing's derivative acting on the stream) is not trivially zero
    assert b.abs().max() > 1e-3


# ----- (c) the expansion --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed,depth", [(0, 1), (1, 3), (2, 6)])
def test_stack_difference_is_the_sum_of_the_feedback_pass_parts(seed, depth):
    ops, deltas = run_stack(depth, seed)
    parts = coefficients(ops, deltas[0])
    for L in range(depth + 1):
        assert all(torch.equal(parts[L][k], torch.zeros_like(parts[L][k])) for k in range(L + 1, depth + 1))
        # per-block secants are exact; the accumulated error is the quadrature's, far below this tolerance
        total = sum(parts[L][k] for k in range(L + 1))
        assert torch.allclose(total, deltas[L], rtol=0, atol=1e-9 * (1 + L))


@pytest.mark.parametrize("seed", range(3))
def test_gram_polynomial_of_the_squared_norm(seed):
    depth = 5
    ops, deltas = run_stack(depth, seed)
    parts = coefficients(ops, deltas[0])[depth]
    gram = torch.stack(parts) @ torch.stack(parts).T
    assert torch.linalg.eigvalsh(gram).min() >= -1e-12 * gram.abs().max()
    for z in (-1.3, 0.0, 0.5, 1.0, 2.0):
        # z-marked stack: blocks (A + z B), the same operators
        state = deltas[0]
        for a, b in ops:
            state = (a + z * b) @ state
        curve = sum(z ** k * parts[k] for k in range(depth + 1))
        assert torch.allclose(state, curve, rtol=1e-10, atol=1e-12)
        poly = sum(gram[i, j] * z ** (i + j) for i in range(depth + 1) for j in range(depth + 1))
        assert float(state @ state) == pytest.approx(float(poly), rel=1e-9)
    # the coefficients h_s = sum_(i+j=s) <V_i, V_j> are recovered from the curve on an interval
    zs = np.linspace(0.1, 0.9, 2 * depth + 1)
    curve = []
    for z in zs:
        state = deltas[0]
        for a, b in ops:
            state = (a + float(z) * b) @ state
        curve.append(float(state @ state))
    h = np.linalg.solve(np.vander(zs, 2 * depth + 1, increasing=True), np.array(curve))
    expected = [sum(float(gram[i, s - i]) for i in range(depth + 1) if 0 <= s - i <= depth) for s in range(2 * depth + 1)]
    assert np.allclose(h, expected, rtol=1e-4, atol=1e-6 * max(abs(e) for e in expected))


def test_two_part_curve_and_every_feasible_gram_triple_is_realised():
    rng = np.random.default_rng(0)
    for _ in range(20):
        u, v, z = rng.standard_normal(5), rng.standard_normal(5), rng.standard_normal()
        a, b, c = u @ u, v @ v, u @ v
        assert np.linalg.norm(u + z * v) ** 2 == pytest.approx(a + 2 * c * z + b * z ** 2)
        # the plane construction of the claim: U = (sqrt A, 0), V = (C / sqrt A, sqrt(B - C^2 / A))
        pu, pv = np.array([np.sqrt(a), 0.0]), np.array([c / np.sqrt(a), np.sqrt(b - c ** 2 / a)])
        assert (pu @ pu, pv @ pv, pu @ pv) == pytest.approx((a, b, c))
    # a cross term of either sign, up to the Cauchy-Schwarz limit
    for c in (-1.0, 0.0, 1.0):
        a = b = 1.0
        pu, pv = np.array([1.0, 0.0]), np.array([c, np.sqrt(1 - c ** 2)])
        assert (pu @ pu, pv @ pv, pu @ pv) == pytest.approx((a, b, c))


# ----- (d) the truncation -------------------------------------------------------------------------------------------

def _bounds(ops):
    a = [max(1.0, float(torch.linalg.matrix_norm(a_l, 2))) for a_l, _ in ops]
    b = [float(torch.linalg.matrix_norm(b_l, 2)) for _, b_l in ops]
    return a, b


@pytest.mark.parametrize("seed,depth", [(0, 2), (1, 4), (2, 7)])
def test_truncation_bounds(seed, depth):
    ops, deltas = run_stack(depth, seed)
    a, b = _bounds(ops)
    parts = coefficients(ops, deltas[0])[depth]
    size = float(deltas[0].norm())                                  # no source: S = ||x||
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
    assert errors[1.0, depth] == 0.0 and errors[1.0, 0] > 1e-6      # all passes kept is exact; the bound is not vacuous
    assert errors[0.0, 0] == 0.0                                    # z = 0 has no feedback
