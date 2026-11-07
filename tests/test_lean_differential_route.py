"""Differential test for executable Lean top-k routing against the shipped torch op."""
from tensor_engine import torch_ops

import pytest
import torch

from tests.lean_runner import check, floats, randn, requires_lean, runner

pytestmark = requires_lean


@pytest.fixture(scope="module")
def lean():
    return runner("primcheck_route")


def test_route(lean):
    g = torch.Generator().manual_seed(47)
    cases, refs = [], []
    for n, d, k in [(1, 3, 1), (3, 5, 1), (4, 2, 3), (6, 7, 6)]:
        for normalize in (False, True):
            for with_bias in (False, True):
                # distinct keys in a random order: a permuted offset ladder plus noise below its spacing
                ladder = torch.randperm(n, generator=g).to(torch.float64) * 10
                scores = randn(g, n)
                bias = randn(g, n) + ladder if with_bias else None
                if bias is None:
                    scores = scores + ladder
                if normalize:
                    scores = scores.abs() + 0.25
                keys = scores if bias is None else scores + bias
                assert torch.unique(keys).numel() == n
                values = randn(g, n, d)
                scale = -0.75
                out = torch_ops.route(scores, values, k, normalize=normalize, scale=scale, bias=bias)
                cases.append(["route", str(n), str(d), str(k), str(int(normalize)), str(int(with_bias)),
                              *floats(scale), *floats(scores), *floats(values),
                              *([] if bias is None else floats(bias))])
                refs.append(out)
    check(lean(cases), refs, "route")
