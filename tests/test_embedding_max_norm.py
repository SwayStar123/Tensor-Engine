"""Embedding ``max_norm`` as a column norm ball: exact forward-time execution and the rule for when it binds."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import derive, torch_ops
from tensor_engine.frontend import FrontendError, trace

TOKENS = torch.tensor([[0, 1, 1, 2], [1, 3, 0, 2]])      # rows 4..6 are never looked up


class Table(nn.Module):
    """A vocabulary table (7 rows) of width ``dim`` read by ``F.embedding`` or ``nn.Embedding``, then a linear map."""

    def __init__(self, width, dim=None, max_norm=None, norm_type=2.0, functional=True):
        super().__init__()
        self.max_norm, self.norm_type, self.functional = max_norm, norm_type, functional
        dim = width if dim is None else dim
        self.embed = nn.Embedding(7, dim, max_norm=max_norm, norm_type=norm_type)
        self.head = nn.Linear(dim, width, bias=False)

    def forward(self, tokens):
        if self.functional:
            h = F.embedding(tokens, self.embed.weight, max_norm=self.max_norm, norm_type=self.norm_type)
        else:
            h = self.embed(tokens)
        return self.head(h)


def _trace(functional=True, **options):
    built = []

    def build(width):
        built.append(Table(width, functional=functional, **options))
        return built[-1]

    return trace(build, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"}), built[0]


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("norm_type", [1.0, 2.0, 3.0, float("inf")])
@pytest.mark.parametrize("max_norm", [0.5, 1e6], ids=["binds", "inactive"])
def test_max_norm_traces_and_checks_binding_and_inactive_tables(functional, norm_type, max_norm):
    """The default trace-time check runs the module and the graph from the same weights and compares the outputs, the
    gradients and the weights after the forward pass."""
    torch.manual_seed(0)
    traced, module = _trace(functional, max_norm=max_norm, norm_type=norm_type)
    assert next(op for op in traced.graph.ops if "renorm" in op.attrs).param.ball.radius == max_norm
    norms = torch.linalg.vector_norm(module.embed.weight.detach(), norm_type, dim=1)
    assert bool((norms > max_norm).any()) == (max_norm < 1)      # the table did or did not exceed the radius


def test_tracing_does_not_renormalise_the_callers_module():
    torch.manual_seed(1)
    built = []

    def build(width):
        built.append(Table(width, max_norm=0.5))
        return built[-1]

    snapshot = []

    def example(model):
        snapshot.append(model.embed.weight.detach().clone())
        return (TOKENS,)

    trace(build, example, (4, 8), {"tokens": "BT"})
    assert torch.equal(built[0].embed.weight.detach(), snapshot[0])


@pytest.mark.parametrize("norm_type", [1.0, 2.0, 3.5, float("inf")])
@pytest.mark.parametrize("multiplier", [1.0, 0.37])
def test_renorm_columns_matches_torch_embedding_renorm(norm_type, multiplier):
    torch.manual_seed(2)
    table = torch.randn(9, 5, dtype=torch.float64)
    looked_up = torch.tensor([0, 3, 3, 7])
    reference = multiplier * table
    torch.embedding_renorm_(reference, looked_up, 0.3, norm_type)
    stored = table.t().contiguous()                          # the engine stores (width, vocab)
    columns = torch.zeros(9, dtype=torch.bool)
    columns[looked_up] = True
    torch_ops.renorm_columns_(stored, columns, multiplier, 0.3, norm_type)
    assert torch.allclose(multiplier * stored.t(), reference, rtol=1e-14, atol=0)
    assert not torch.equal(multiplier * stored.t(), multiplier * table)       # some looked-up row was clipped
    assert torch.equal(stored.t()[~columns], table[~columns])


def test_renorming_every_row_instead_of_the_looked_up_ones_fails_the_check(monkeypatch):
    original = torch_ops.renorm_columns_
    monkeypatch.setattr(torch_ops, "renorm_columns_", lambda stored, columns, *rest: original(stored, None, *rest))
    torch.manual_seed(0)
    with pytest.raises(FrontendError, match="constrained parameter .* after the forward pass differs"):
        _trace(max_norm=0.5)


def test_skipping_the_renormalisation_fails_the_check(monkeypatch):
    monkeypatch.setattr(torch_ops, "renorm_columns_", lambda *args: None)
    torch.manual_seed(0)
    with pytest.raises(FrontendError, match="graph check"):
        _trace(max_norm=0.5)


def test_conflicting_balls_on_one_table_reject():
    class Twice(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))

        def forward(self, tokens):
            return F.embedding(tokens, self.weight, max_norm=1.0) + F.embedding(tokens, self.weight, max_norm=2.0)

    with pytest.raises(FrontendError, match="already has the norm ball"):
        trace(Twice, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})


def test_embedding_options_must_not_vary_with_the_scaling_axis():
    class Varying(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))
            self.max_norm = 1.0 * width

        def forward(self, tokens):
            return F.embedding(tokens, self.weight, max_norm=self.max_norm)

    with pytest.raises(FrontendError, match="must not vary with a scaling axis"):
        trace(Varying, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})


# ----- the rule: when the ball binds along a scaling axis --------------------------------------------------------

def _ball_issues(derivation):
    return [issue for issue in derivation.issues if "norm ball" in issue]


def test_a_table_with_a_growing_fan_out_hits_a_fixed_radius_along_width():
    """Theta(1) entries over width coordinates have 2-norm scale width^(1/2), so a fixed radius binds."""
    torch.manual_seed(0)
    (issue,) = _ball_issues(derive(_trace(max_norm=1e6)[0].graph))
    assert "embed.weight" in issue and "2-norm scale n^(1/2)" in issue and "binds along width" in issue


def test_the_binding_exponent_follows_the_norm_type():
    torch.manual_seed(0)
    (issue,) = _ball_issues(derive(_trace(max_norm=1e6, norm_type=1.0)[0].graph))
    assert "1-norm scale n against" in issue


def test_the_sup_norm_of_theta_one_entries_is_theta_one_so_the_ball_is_inactive_at_every_width():
    torch.manual_seed(0)
    derivation = derive(_trace(max_norm=1e6, norm_type=float("inf"))[0].graph)
    assert not _ball_issues(derivation)
    assert any(s.name == "norm ball inactive" for s in derivation.stated)


def test_a_fixed_width_table_is_inactive_and_leaves_every_coefficient_unchanged():
    def trace_fixed(max_norm):
        return trace(lambda width: Table(width, dim=5, max_norm=max_norm), lambda _m: (TOKENS,), (4, 8),
                     {"tokens": "BT"})

    constrained, plain = derive(trace_fixed(3.0).graph), derive(trace_fixed(None).graph)
    assert not _ball_issues(constrained) and constrained.issues == plain.issues
    assert any(s.name == "norm ball inactive" for s in constrained.stated)
    assert not any(s.name == "norm ball inactive" for s in plain.stated)
    for name, result in plain.params.items():
        assert (constrained.params[name].sigma, constrained.params[name].mu) == (result.sigma, result.mu)
