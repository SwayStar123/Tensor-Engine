"""Compare the Lean-executed Sinkhorn projection and unmasked row softmax (`Ops.softmaxRow`, the op
`claims.KEY_POSITION_NULL` proves shift-invariant) with the engine's torch operations."""
import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.primitives.softmax import softmax
from tests.lean_runner import check, floats, randn, lean, requires_lean

pytestmark = [requires_lean, pytest.mark.on_change("formal/TensorEngine/Ops/", "formal/PrimCheck/",
                                                   "formal/PrimCheck.lean", "tensor_engine/torch_ops.py",
                                                   "formal/TensorEngine/OpsReal/")]
PRIMCHECK = "primcheck_sinkhorn"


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


def test_unmasked_softmax_forward(lean):
    """`Ops.softmaxRow` per query row is the engine's mask='none' softmax over the keys (dim 2)."""
    gen = torch.Generator().manual_seed(43)
    cases = []
    refs = []
    for tq, tk, scale in [(1, 1, 1.0), (2, 3, 1.0), (4, 4, 3.0), (3, 5, 30.0)]:
        scores = randn(gen, tq, tk, scale=scale)
        cases.append(["softmax", str(tq), str(tk), *floats(scores)])
        refs.append(softmax(scores.view(1, tq, tk), "none")[0])
    check(lean(cases), refs, "unmasked softmax", tol=2e-12)
