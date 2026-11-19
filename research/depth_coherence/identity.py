"""Control C (PREREGISTRATION.md): Block AttnRes at zero queries is its pre-norm twin. Float64, identical shared
parameters, L = 4 and 16: the largest relative difference of the logits and of every shared parameter's gradient, and
the query gradients' norms.

    python research/depth_coherence/identity.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent.parent / "attnres_depth")]

from models import VOCAB, Net  # noqa: E402

torch.set_default_dtype(torch.float64)


def rel(a, b) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


for depth in (4, 16):
    torch.manual_seed(0)
    stream, stack = Net(64, depth, False), Net(64, depth, True)
    print(stack.load_state_dict(stream.state_dict(), strict=False).missing_keys[:2], "... (queries, zero)")
    idx = torch.randint(0, VOCAB, (4, 32))
    target = torch.randint(0, VOCAB, (4, 32))
    logits = [net(idx) for net in (stream, stack)]
    for net, out in zip((stream, stack), logits):
        F.cross_entropy(out.flatten(0, 1), target.flatten()).backward()
    shared = dict(stream.named_parameters())
    grads = max(rel(p.grad, shared[n].grad) for n, p in stack.named_parameters() if n in shared)
    queries = [p.grad.norm().item() for n, p in stack.named_parameters() if n not in shared]
    print(f"L={depth}: logits rel diff {rel(logits[1], logits[0]):.1e}; shared gradients max rel diff {grads:.1e}; "
          f"query gradient norms min {min(queries):.1e} max {max(queries):.1e} ({len(queries)} queries)")
