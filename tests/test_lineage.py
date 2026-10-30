"""Source lineage (`tensor_engine.lineage`): an op whose rules read two operands as independent rejects them when they
read one source entry at the same coordinates (`Primitive.independent_inputs`), at trace time and on the model zoo."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine.frontend import FrontendError, trace


def _trace(body, tied: bool = False):
    """``body(module, x)`` on a width-n projection ``x`` of a fixed-size input, read out to a fixed size."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inp = nn.Linear(5, width, bias=False)
            self.a = nn.Linear(width, width, bias=False)
            self.b = nn.Linear(width, width, bias=False)
            self.packed = nn.Linear(width, 2 * width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)
            if tied:
                self.b.weight = self.a.weight

        def forward(self, x):
            return self.out(body(self, self.inp(x)))

    return trace(Model, lambda _: (torch.randn(2, 4, 5),), (8, 16), {"x": "BTF"})


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), -1)


def _swap_first_quarters(x):
    quarter = x.shape[-1] // 4
    return torch.cat((x[..., quarter:2 * quarter], x[..., :quarter], x[..., 2 * quarter:]), -1)


def _correlated(op: str, kind: str, a: str, b: str, source: str) -> str:
    return (f"{op}: {kind} reads {a} and {b} as independent at init, but both read {source!r} at the same coordinates "
            "(correlated operands have no rule)")


@pytest.mark.parametrize("body, message", [
    (lambda m, x: x + F.gelu(x), _correlated("add", "add", "inp.weight", "gelu", "inp.weight")),
    (lambda m, x: x * F.rms_norm(x, (m.width,)), _correlated("mul", "mul", "inp.weight", "rms_norm", "inp.weight")),
], ids=["residual_branch", "normalised_gate"])
def test_a_branch_without_a_fresh_weight_is_rejected(body, message):
    with pytest.raises(FrontendError) as error:
        _trace(body)
    assert str(error.value) == message


def test_a_permutation_with_fixed_coordinates_is_rejected():
    """Swapping the first two quarters keeps the second half in place: there the sum reads each entry twice."""
    with pytest.raises(FrontendError) as error:
        _trace(lambda m, x: x + _swap_first_quarters(x))
    assert str(error.value) == _correlated("add", "add", "inp.weight", "cat", "inp.weight")


def test_tied_weights_on_one_input_are_one_source():
    with pytest.raises(FrontendError) as error:
        _trace(lambda m, x: m.a(x) * m.b(x), tied=True)
    assert str(error.value) == _correlated("mul", "mul", "a.weight", "b", "a.weight")


@pytest.mark.parametrize("body", [
    lambda m, x: 2.0 * x + _rotate_half(x),
    lambda m, x: (lambda u, v: F.silu(u) * v)(*m.packed(x).chunk(2, -1)),
], ids=["rotate_half", "packed_glu"])
def test_distinct_coordinates_of_one_source_trace_with_the_assumption_stated(body):
    from tensor_engine.lineage import DISTINCT_COORDINATES
    assert DISTINCT_COORDINATES in _trace(body).graph.stated


@pytest.mark.parametrize("body", [
    lambda m, x: F.silu(m.a(x)) * m.b(x),
    lambda m, x: x + m.b(F.gelu(m.a(x))),
], ids=["glu", "branch_through_fresh_weights"])
def test_operands_separated_by_fresh_weights_trace_without_an_assumption(body):
    from tensor_engine.lineage import DISTINCT_COORDINATES
    assert DISTINCT_COORDINATES not in _trace(body).graph.stated


def test_model_zoo_reads_no_correlated_operands_but_completep_squared_relu():
    """Every shipped zoo graph and torch model passes, except CompleteP's squared ReLU ``mul(u, u)``, whose product
    claims.MUL_FORWARD does not cover (E[u^4] is not E[u^2]^2)."""
    from tensor_engine.lineage import correlated_operands
    from tools.desiderata_scan import MODEL_ZOO, _frontend_graph
    found = {name: correlated_operands(build())[0] for name, build in MODEL_ZOO.items()}
    assert found.pop("completep_transformer") == [_correlated("act_squared", "mul", "act", "act", "W_up")]
    assert found == dict.fromkeys(found, [])
    for name in ("cnn", "gpt", "llama", "mlp"):
        assert correlated_operands(_frontend_graph(name))[0] == []
