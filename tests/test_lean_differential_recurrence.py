"""Differential check of Lean's executable sequence-mixing ops against the shipped torch operations: the delta-rule
scan (`Ops/Recurrence.lean`, `torch_ops.delta_rule`) and the short causal convolution (`Ops/ShortConv.lean`,
`primitives.shortconv.short_conv`)."""
import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.primitives.shortconv import short_conv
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


def test_short_conv_forward(lean):
    """`primitives.shortconv.short_conv` (the function GraphModel executes) on batched multi-channel tensors, one Lean
    case per sequence: K = 1 (a per-channel gain), T < K (every window padded), T = K, T > K, several channel dims."""
    g = torch.Generator().manual_seed(17)
    cases, refs = [], []
    # (T, channel dims, K)
    for T, dims, K in [(5, (3,), 1), (2, (4,), 4), (4, (2, 3), 4), (7, (5,), 3), (6, (2, 2), 2)]:
        x, w = randn(g, 2, T, *dims), randn(g, *dims, K)
        out = short_conv(x, w)                                       # (2, T, *dims)
        C = int(torch.tensor(dims).prod())
        for b in range(2):
            cases.append(["shortConv", str(T), str(C), str(K), *floats(x[b].reshape(T, C)), *floats(w.reshape(C, K))])
            refs.append(out[b])
    check(lean(cases), refs, "short_conv")
    # the tap order matters: the unflipped taps differ from torch
    x, w = randn(g, 1, 5, 3), randn(g, 3, 3)
    (got,) = lean([["shortConv", "5", "3", "3", *floats(x[0]), *floats(w.flip(-1))]])
    assert (got - short_conv(x, w)[0].reshape(-1)).abs().max() > 1e-3
