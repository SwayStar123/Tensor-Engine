"""Differential test for executable Lean hyper-residual mixing against the shipped torch op."""
from tensor_engine import torch_ops

import pytest
import torch

from tests.lean_runner import check, floats, randn, requires_lean, runner

pytestmark = requires_lean


@pytest.fixture(scope="module")
def lean():
    return runner("primcheck_hyper_residual")


def test_hyper_update(lean):
    g = torch.Generator().manual_seed(31)
    cases, refs = [], []
    for n, features, leading, factor in [
        (1, (3,), (), 1.0),
        (2, (5,), (3,), 0.25),
        (4, (2, 3), (2,), -1.5),
        (7, (1,), (), 0.0),
    ]:
        stream = randn(g, *leading, n, *features)
        mixing = randn(g, *leading, n, n)
        write = randn(g, *leading, n)
        branch = randn(g, *leading, *features)
        out = torch_ops.hyper_update(stream, mixing, write, branch, factor)
        batches = 1 if not leading else leading[0]
        for batch in range(batches):
            index = () if not leading else (batch,)
            d = branch[index].numel()
            cases.append([
                "hyperUpdate", str(n), str(d), *floats(factor),
                *floats(stream[index].reshape(n, d)), *floats(mixing[index]),
                *floats(write[index]), *floats(branch[index].reshape(d)),
            ])
            refs.append(out[index].reshape(n, d))
    check(lean(cases), refs, "hyper update")


def test_hyper_residual_is_unit_factor(lean):
    g = torch.Generator().manual_seed(32)
    n, d = 3, 8
    stream, mixing = randn(g, n, d), randn(g, n, n)
    write, branch = randn(g, n), randn(g, d)
    case = ["hyperUpdate", str(n), str(d), *floats(1.0), *floats(stream), *floats(mixing),
            *floats(write), *floats(branch)]
    check(lean([case]), [torch_ops.hyper_residual(stream, mixing, write, branch)], "hyper residual")
