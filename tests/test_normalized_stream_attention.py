import pytest
import torch

from experiments.normalized_stream_attention import (
    CORNERS,
    EXPECTED_ISSUES,
    block_jacobian,
    block_tangent_jacobians,
    build,
    derive,
    interval_sup,
    residuals,
    segment,
    stream_states,
    token_tangent,
)
from experiments.normalized_stream_transport import _tangent


@pytest.fixture(scope="module")
def attention_case():
    model, inputs, _, _ = build(32, 2, 0, 0.01)
    with torch.no_grad():
        states, recorded = stream_states(model, inputs)
    return model, states, len(recorded[residuals(model)[0].output.name])


@pytest.fixture(scope="module")
def tangent_maps(attention_case):
    model, states, _ = attention_case
    return block_tangent_jacobians(model, states)


def test_token_tangent_projection(attention_case):
    """P is the orthogonal projection killing exactly each token's radial direction, and the shipped block's
    Jacobian lands in the output's per-token tangent space."""
    model, states, _ = attention_case
    left, right = states[0], states[1]
    tokens, width = left.shape[-2:]
    projection = token_tangent(right)
    assert torch.allclose(projection, projection.T, atol=1e-14)
    assert torch.allclose(projection @ projection, projection, atol=1e-13)
    assert round(float(torch.trace(projection))) == tokens * (width - 1)
    radial = torch.zeros(tokens, tokens, width, dtype=right.dtype)
    for t in range(tokens):
        radial[t, t] = right[0, t] / right[0, t].norm()
    radial = radial.reshape(tokens, -1).T
    assert torch.allclose(projection @ radial, torch.zeros_like(radial), atol=1e-12)
    jacobian = block_jacobian(segment(model, 0, 0), left)
    assert torch.allclose(projection @ jacobian, jacobian, atol=1e-10)
    # One sphere for the flattened state keeps every per-token radial direction but their mean.
    kept = radial.T @ _tangent(right) @ radial
    assert torch.allclose(kept, torch.eye(tokens, dtype=kept.dtype) - 1 / tokens, atol=1e-10)


def test_block_jacobian_matches_autograd(attention_case, tangent_maps):
    model, states, recorded_depth = attention_case
    count = len(residuals(model))
    assert len(states) == 1 + count * recorded_depth
    for position in range(len(states) - 1):
        run = segment(model, position % count, position // count)
        left = states[position]
        assert torch.allclose(run(left), states[position + 1], atol=1e-12)
        expected = torch.autograd.functional.jacobian(lambda x: run(x.reshape(left.shape)).reshape(-1),
                                                      left.reshape(-1))
        assert torch.allclose(block_jacobian(run, left), expected, atol=1e-11)
    first = block_jacobian(segment(model, 0, 0), states[0])
    assert len(tangent_maps) == len(states) - 1
    assert torch.equal(tangent_maps[0], token_tangent(states[1]) @ first @ token_tangent(states[0]))


def test_interval_sup_matches_svd():
    generator = torch.Generator().manual_seed(0)
    maps = [torch.eye(12, dtype=torch.float64) + 0.3 * torch.randn(12, 12, generator=generator, dtype=torch.float64)
            for _ in range(5)]
    expected, length = -1.0, 0
    for start in range(5):
        for stop in range(start, 5):
            product = torch.linalg.multi_dot(maps[start:stop + 1][::-1]) if stop > start else maps[start]
            norm = float(torch.linalg.matrix_norm(product, ord=2))
            if norm > expected:
                expected, length = norm, stop - start + 1
    sup, sup_length = interval_sup(maps)
    assert abs(sup - expected) <= 1e-12 * expected
    assert sup_length == length


def test_interval_sup_on_shipped_blocks(tangent_maps):
    """The exact sup over all intervals of the shipped tangent maps (n = 32, L = 2: four 124-rank maps on R^128)."""
    maps = tangent_maps
    assert len(maps) == 4
    expected, length = -1.0, 0
    for start in range(4):
        product = torch.eye(maps[0].shape[0], dtype=maps[0].dtype)
        for stop in range(start, 4):
            product = maps[stop] @ product
            norm = float(torch.linalg.matrix_norm(product, ord=2))
            if norm > expected:
                expected, length = norm, stop - start + 1
    sup, sup_length = interval_sup(maps)
    assert abs(sup - expected) <= 1e-10 * expected
    assert sup_length == length


def test_both_corners_derive_with_their_exact_issues():
    for corner in CORNERS:
        _, derivation = derive(corner)
        assert derivation.issues == EXPECTED_ISSUES[corner]
