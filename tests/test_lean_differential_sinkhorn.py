"""Compare the Lean-executed Sinkhorn projection with the engine's torch operation."""
import pytest
import torch

from tensor_engine import torch_ops
from tests.lean_runner import check, floats, randn, requires_lean, runner

pytestmark = requires_lean


@pytest.fixture(scope="module")
def lean():
    return runner("primcheck_sinkhorn")


def test_sinkhorn_forward(lean):
    gen = torch.Generator().manual_seed(41)
    cases = []
    refs = []
    for n, iters, eps, scale in [(1, 1, 1e-6, 1.0), (2, 1, 1e-6, 1.0),
                                  (3, 2, 1e-6, 2.0), (4, 5, 1e-4, 0.5)]:
        logits = randn(gen, n, n, scale=scale)
        cases.append(["sinkhorn", str(n), str(iters), *floats(eps), *floats(logits)])
        refs.append(torch_ops.sinkhorn(logits, iters, eps))
    check(lean(cases), refs, "sinkhorn", tol=2e-12)
