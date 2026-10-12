"""Numerical term-attainment audit with a calibrated null."""
import dataclasses

import pytest
import torch

from tensor_engine.claims import SINKHORN_STEP_DERIVATIVE
from tensor_engine.claims.core import claims_used
from tensor_engine import Mono
from tensor_engine.primitives.sinkhorn import sinkhorn_project


def _gain(n: int, seed: int, *, adjoint: bool, null: bool) -> float:
    generator = torch.Generator().manual_seed(seed + n)
    logits = torch.randn(n, n, generator=generator, dtype=torch.float64, requires_grad=True)
    direction = torch.ones_like(logits) if null else torch.randn(n, n, generator=generator, dtype=torch.float64)
    if not null:
        direction = direction - direction.mean(dim=-1, keepdim=True)
    direction = direction / direction.square().mean().sqrt()
    if adjoint:
        output = sinkhorn_project(logits, iters=4, eps=0.0)
        (result,) = torch.autograd.grad(output, logits, direction)
    else:
        result = torch.autograd.functional.jvp(
            lambda value: sinkhorn_project(value, iters=4, eps=0.0), logits, direction
        )[1]
    return float(result.square().mean() / direction.square().mean())


def test_sinkhorn_derivative_term_attainment_is_reproducible_and_calibrated():
    """The claimed v/n term is bounded above and below after multiplying squared gain by n^2."""
    assert len(SINKHORN_STEP_DERIVATIVE.terms) == 1
    assert dict(SINKHORN_STEP_DERIVATIVE.term_witnesses)[0]
    for adjoint in (False, True):
        measured = [n * n * _gain(n, seed, adjoint=adjoint, null=False)
                    for seed in (1729, 1730, 1731) for n in (8, 16, 32, 64)]
        assert min(measured) > 0.1
        assert max(measured) < 4.0

        null = [n * n * _gain(n, seed, adjoint=adjoint, null=True)
                for seed in (1729, 1730, 1731) for n in (8, 16, 32, 64)]
        assert max(null) < 1e-20


def test_required_witness_controls_lower_bound_eligibility():
    missing = dataclasses.replace(SINKHORN_STEP_DERIVATIVE, term_witnesses=())
    with claims_used() as used:
        missing.exponent_terms((0,), v=Mono(), size=Mono())
    assert "no audited witness" in used[0][2]


def test_term_witness_indices_are_validated():
    with pytest.raises(ValueError, match="out of range"):
        dataclasses.replace(SINKHORN_STEP_DERIVATIVE, term_witnesses=((1, "bad"),))
    with pytest.raises(ValueError, match="duplicate"):
        SINKHORN_STEP_DERIVATIVE.exponent_terms((0, 0), v=Mono(), size=Mono())
