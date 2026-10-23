"""Init laws (`init_law`): orthogonal init leaves every derived exponent in place and changes only O(1) constants,
the operator norm's above all. The unit-scaling constants under both laws: `tests/test_constants.py`; the generated
file's orthogonal init: `tests/test_codegen.py`."""
import math

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MUON, derive, parameterize, trace, validate
from tensor_engine.init_law import orthogonal_
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.validate import conformance, expected_quantities, measured

TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}


def off(checks, tol, expected=()):
    return [str(c) for c in checks if c.exceeds(tol) and (c.quantity, c.name) not in expected]


@pytest.mark.parametrize("members, rows, cols", [(1, 64, 16), (1, 16, 64), (1, 32, 32), (3, 24, 8)])
def test_orthogonal_draw_has_the_entry_scale_and_an_exact_gram_matrix(members, rows, cols):
    std = 0.3
    w = orthogonal_(torch.empty(members, rows, cols, dtype=torch.float64), std, members, rows)
    assert w.pow(2).mean().sqrt().item() == pytest.approx(std, rel=1e-12)
    for member in w:
        gram = member.T @ member if rows >= cols else member @ member.T
        identity = torch.eye(min(rows, cols), dtype=torch.float64)
        assert torch.allclose(gram, std ** 2 * max(rows, cols) * identity, atol=1e-12)
    with pytest.raises(ValueError, match="is not 2 matrices of 5 rows"):
        orthogonal_(torch.empty(3, 4), std, 2, 5)


def test_operator_norm_constant_is_what_changes():
    """The rules' operator-norm reads, at fan-in m > fan-out p: ||W||_op (`rules.propagation_gain` with the whole change
    built, the RMS gain ||W||_op sqrt(m / p)) and the coherent gain on a change built through W^T (W W^T dy,
    `claims.TRANSPOSE_REUSE_ACTION`). Both are std sqrt(max(m, p)) to leading order under both laws, so the exponents
    agree; the constant is exactly 1 under orthogonal init, 1 + sqrt(p / m) and sqrt((m + p + 1) / m) under
    Gaussian init (Bai-Yin, approached from below as size^-2/3; the transpose-reuse second moment)."""
    torch.manual_seed(0)
    p, m = 512, 2048
    gaussian = torch.randn(p, m, dtype=torch.float64)
    orthogonal = orthogonal_(torch.empty(p, m, dtype=torch.float64), 1.0, 1, p)
    dy = torch.randn(p, 64, dtype=torch.float64)

    def operator(w):
        return torch.linalg.matrix_norm(w, 2).item() / math.sqrt(m)

    def built(w):
        return (w @ w.T @ dy).norm().item() / (m * dy.norm().item())

    assert operator(orthogonal) == pytest.approx(1, rel=1e-10)
    assert operator(gaussian) == pytest.approx(1 + math.sqrt(p / m), rel=0.02)
    assert built(orthogonal) == pytest.approx(1, rel=1e-10)
    assert built(gaussian) == pytest.approx(math.sqrt((m + p + 1) / m), rel=0.02)


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_mlp_exponents_hold_under_orthogonal_init(opt):
    """`test_conformance.test_mlp_width`'s check, executed with orthogonal matrices (and biases)."""
    checks = conformance(mlp(), opt, "width", ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32},
                         batch=1, seq=1, seeds=4, init_law="orthogonal")
    assert measured(checks) == expected_quantities(mlp())
    assert off(checks, 0.15) == []


def test_transformer_exponents_hold_under_orthogonal_init():
    """`test_conformance.test_transformer_width`'s Adam check (the same explained deviation), orthogonal init."""
    checks = conformance(deep_transformer(modern=True), ADAM, "width", ratios=(1, 2, 4, 8), base=TRANSFORMER,
                         base_depth={"stream": 2}, batch=1, seq=4, seeds=3, gradient_scale="init",
                         init_law="orthogonal")
    assert measured(checks) == expected_quantities(deep_transformer(modern=True))
    assert off(checks, 0.3, expected={("delta", "unembed")}) == []


class MLP(nn.Module):
    """The README's library-workflow model."""
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def test_traced_module_exponents_hold_under_orthogonal_init():
    """The library path: `Traced.init_(law="orthogonal")` on the user's own module, checked by `module_conformance`
    as the README checks the Gaussian init."""
    def example(model):
        return (torch.randn(2, 8),)

    traced = trace(MLP, example, widths=(4, 8), layouts={"x": "BF"})
    d = derive(traced.graph)
    checks = validate.module_conformance(MLP, example, traced, d, parameterize(d, ADAM), ADAM, ratios=(4, 8, 16),
                                         seeds=8, init_law="orthogonal")
    assert expected_quantities(traced.graph) <= measured(checks["width"])
    assert off(checks["width"], 0.4) == []
