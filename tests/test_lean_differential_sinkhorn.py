"""Compare the Lean-executed Sinkhorn projection and unmasked row softmax (`Ops.softmaxRow`, the op
`claims.KEY_POSITION_NULL` proves shift-invariant) with the engine's torch operations."""
import torch

from tensor_engine import torch_ops
from tensor_engine.primitives.softmax import softmax
from tests.lean_runner import check, floats, randn, lean, requires_lean

pytestmark = requires_lean
PRIMCHECK = "primcheck_sinkhorn"


def test_sinkhorn_and_unmasked_softmax_forward(lean):
    """Both projections share one executable. Unmasked softmax acts over the keys (dim 2)."""
    gen = torch.Generator().manual_seed(41)
    cases = []
    refs = []
    for n, iters, eps, scale in [(1, 1, 1e-6, 1.0), (2, 1, 1e-6, 1.0),
                                  (3, 2, 1e-6, 2.0), (4, 5, 1e-4, 0.5)]:
        logits = randn(gen, n, n, scale=scale)
        cases.append(["sinkhorn", str(n), str(iters), *floats(eps), *floats(logits)])
        refs.append(torch_ops.sinkhorn(logits, iters, eps))
    split = len(cases)
    gen = torch.Generator().manual_seed(43)
    for tq, tk, scale in [(1, 1, 1.0), (2, 3, 1.0), (4, 4, 3.0), (3, 5, 30.0)]:
        scores = randn(gen, tq, tk, scale=scale)
        cases.append(["softmax", str(tq), str(tk), *floats(scores)])
        refs.append(softmax(scores.view(1, tq, tk), "none")[0])
    outputs = lean(cases)
    check(outputs[:split], refs[:split], "sinkhorn", tol=2e-12)
    check(outputs[split:], refs[split:], "unmasked softmax", tol=2e-12)
