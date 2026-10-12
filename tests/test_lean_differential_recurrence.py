"""Differential check of Lean's executable delta-rule scan against the shipped torch operation."""
import pytest
import torch

from tensor_engine import torch_ops
from tests.lean_runner import check, floats, randn, requires_lean, runner

pytestmark = requires_lean


@pytest.fixture(scope="module")
def lean():
    return runner("primcheck_recurrence")


@pytest.mark.parametrize("decay_mode", [0, 1, 2])
@pytest.mark.parametrize("has_beta", [False, True])
@pytest.mark.parametrize("erase", [False, True])
def test_delta_rule_scan(lean, decay_mode, has_beta, erase):
    g = torch.Generator().manual_seed(100 * decay_mode + 10 * has_beta + erase)
    cases, refs = [], []
    for t, dk, dv in [(1, 1, 1), (4, 3, 2), (6, 4, 5)]:
        q = randn(g, 1, t, 1, dk, scale=0.4)
        k = randn(g, 1, t, 1, dk, scale=0.3)
        v = randn(g, 1, t, 1, dv, scale=0.5)
        decay = None
        decay_tokens = []
        if decay_mode == 1:
            decay = torch.sigmoid(randn(g, 1, t, 1))
            decay_tokens = floats(decay[0, :, 0])
        elif decay_mode == 2:
            decay = torch.sigmoid(randn(g, 1, t, 1, dk))
            decay_tokens = floats(decay[0, :, 0])
        beta = torch.sigmoid(randn(g, 1, t, 1)) if has_beta else None
        beta_tokens = floats(beta[0, :, 0]) if beta is not None else []
        cases.append(["deltaRule", str(t), str(dk), str(dv), str(decay_mode), str(int(has_beta)),
                      str(int(erase)), *floats(q[0, :, 0]), *floats(k[0, :, 0]), *floats(v[0, :, 0]),
                      *decay_tokens, *beta_tokens])
        refs.append(torch_ops.delta_rule(q, k, v, decay, beta, erase=erase)[0, :, 0])
    # The shipped scan deliberately computes in float32; Lean Float evaluates the same formula in binary64.
    check(lean(cases), refs, "delta-rule scan", tol=2e-6)
