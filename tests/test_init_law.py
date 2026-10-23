"""Init laws (`init_law`): orthogonal init leaves every derived exponent in place and changes only O(1) constants,
the operator norm's above all. The unit-scaling constants under both laws: `tests/test_constants.py`; the generated
file's orthogonal init: `tests/test_codegen.py`."""
import math

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MUON, Graph, derive, parameterize, trace, validate
from tensor_engine.init_law import orthogonal_
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.model_zoo.torch_models import GPT
from tensor_engine.primitives.base import base_std
from tensor_engine.torch_model import GraphModel, Shape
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


def _assert_orthogonal(w, members, rows, std=None, tol=1e-5):
    """Each of ``members`` stacked matrices of ``rows`` rows in ``w`` has every singular value equal to its entry RMS
    times sqrt(max(rows, cols)) (``tol``: the storage precision's; a Gaussian draw is off by O(1))."""
    for member in w.detach().double().reshape(members, rows, -1):
        rms = member.pow(2).mean().sqrt()
        values = torch.linalg.svdvals(member) / (rms * max(member.shape) ** 0.5)
        assert torch.allclose(values, torch.ones_like(values), atol=tol), values
        if std is not None:
            assert rms.item() == pytest.approx(std, rel=tol)


class Convolutions(nn.Module):
    def __init__(self, width, dtype=torch.float32):
        super().__init__()
        self.c1 = nn.Conv2d(3, width, 3, padding=1, dtype=dtype)
        self.c2 = nn.Conv2d(width, width, 3, padding=1, groups=4, dtype=dtype)
        self.c3 = nn.Conv2d(width, width, 3, padding=1, dtype=dtype)
        self.head = nn.Linear(width, 10, dtype=dtype)

    def forward(self, x):
        h = torch.relu(self.c3(torch.relu(self.c2(torch.relu(self.c1(x))))))
        return self.head(h.mean((2, 3)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_traced_init_draws_each_stored_layout_orthogonal(dtype):
    """Conv weights (out x in x kh x kw: one out x (in kh kw) matrix), a grouped conv (one matrix per group), a linear
    head and the biases (one column each), at any storage precision."""
    traced = trace(Convolutions, lambda m: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"})
    rules = parameterize(derive(traced.graph), ADAM)
    model = Convolutions(32, dtype)
    traced.init_(model, rules, {"width": 32}, "orthogonal")
    plan = {name: value for name, kind, value in traced.init_plan(model, rules, {"width": 32}, "orthogonal")}
    for name, p in model.named_parameters():
        std, members, rows = plan[name]
        assert (members, rows) == ((4, 8) if name == "c2.weight" else (1, p.shape[0])), name
        _assert_orthogonal(p, members, rows, std, 1e-5 if dtype == torch.float32 else 1e-2)


def test_traced_init_draws_a_transposed_embedding_orthogonal():
    """nn.Embedding stores the engine's (d, vocab) matrix as (vocab, d); a tied head reads the same matrix."""
    traced = trace(lambda w: GPT(w, tied=True), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"})
    rules = parameterize(derive(traced.graph), ADAM)
    model = GPT(256, tied=True)
    traced.init_(model, rules, {"width": 256}, "orthogonal")
    for name, p in model.named_parameters():
        if p.dim() == 2:
            _assert_orthogonal(p, 1, p.shape[0])


def test_graph_model_draws_group_members_orthogonal_and_keeps_its_gaussian_draw():
    g = Graph()
    d, experts = g.dim("d", width=1), g.dim("experts", width=1)
    h = g.grouped(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), experts, d, "W_e")
    g.loss(g.linear(g.reshape(h, (g.dim("flat", width=2),), "flat"), g.dim("out"), "head"))
    d_ = derive(g)
    rules = parameterize(d_, ADAM)
    shape = Shape({"vocab": 16, "d": 32, "experts": 4, "flat": 128, "out": 8}, {"width": 1.0}, {})
    model = GraphModel(g, d_, rules, shape, init_law="orthogonal")
    _assert_orthogonal(model.params["W_e__0"], 4, 32)
    _assert_orthogonal(model.params["head__0"], 1, 8)
    torch.manual_seed(0)
    gaussian = GraphModel(g, d_, rules, shape)
    ops = {op.output.name: op for op in g.ops}
    torch.manual_seed(0)
    for name in ("embed", "W_e", "head"):          # parameter creation order
        op = ops[name]
        expected = torch.randn([shape.size(g, dim.name) for dim in op.param.shape]) * base_std(op, gaussian.ctx) \
            * gaussian.ctx.init_scale(op)
        assert torch.equal(gaussian.params[f"{name}__0"].detach(), expected), name


def test_operator_norm_constant_is_what_changes():
    """The O(1) constants the rules' operator-norm reads drop, at fan-in m > fan-out p: ||W||_op / (std sqrt(max)) and
    |W W^T dy| / (std^2 m |dy|) (a change built through W^T). Exactly 1 under orthogonal init; 1 + sqrt(p / m) and
    sqrt((m + p + 1) / m) under Gaussian init (Bai-Yin, approached from below as size^-2/3; the transpose-reuse
    second moment). Same order, so the exponents agree."""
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
    """`test_conformance.test_mlp_width`'s check, executed with orthogonal matrices."""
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
    assert measured(checks["width"]) - expected_quantities(traced.graph) == {("forward", "x")}   # plus the input
    assert off(checks["width"], 0.4) == []
