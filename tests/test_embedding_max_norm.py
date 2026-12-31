"""Embedding ``max_norm`` as a column norm ball: exact forward-time execution and the rule for when it binds."""
import copy
import dataclasses
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine.parameterization import coefficient_premises
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, SGD, Sphere, derive, derive_for, torch_ops
from tensor_engine import frontend
from tensor_engine.codegen import generate
from tensor_engine.exponents import Mono, mono_min
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import _build_check_graph, trace
from tensor_engine.graph import Graph, Param
from tensor_engine.parameterization import UnitInit, parameterize
from tensor_engine.rules import ParamScales
from tensor_engine.solve import evaluate
from tensor_engine.norm_ball import NormBall, ball_effects
from tensor_engine.errors import LimitRefusal

TOKENS = torch.tensor([[0, 1, 1, 2], [1, 3, 0, 2]])      # rows 4..6 are never looked up


class Table(nn.Module):
    """A vocabulary table (7 rows) of width ``dim`` read by ``F.embedding`` or ``nn.Embedding``, then a linear map."""

    def __init__(self, width, dim=None, max_norm=None, norm_type=2.0, functional=True, padding_idx=None):
        super().__init__()
        self.max_norm, self.norm_type, self.functional, self.padding_idx = max_norm, norm_type, functional, padding_idx
        dim = width if dim is None else dim
        self.embed = nn.Embedding(7, dim, max_norm=max_norm, norm_type=norm_type, padding_idx=padding_idx)
        self.head = nn.Linear(dim, width, bias=False)

    def forward(self, tokens):
        if self.functional:
            h = F.embedding(tokens, self.embed.weight, self.padding_idx, self.max_norm, self.norm_type)
        else:
            h = self.embed(tokens)
        return self.head(h)


def _trace(functional=True, **options):
    built = []

    def build(width):
        built.append(Table(width, functional=functional, **options))
        return built[-1]

    return trace(build, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"}, objective=CROSS_ENTROPY), built[0]


@pytest.fixture
def compared(monkeypatch):
    """What the trace-time check compares, in order."""
    seen = []
    original = frontend._compare_check_tensor

    def spy(module, graph, what, scale):
        seen.append(what)
        original(module, graph, what, scale)

    monkeypatch.setattr(frontend, "_compare_check_tensor", spy)
    return seen


def _engine_table_around_forward(traced, module, multiplier=1.0):
    """The engine's stored table (vocab x width: the module's layout, read through a transpose map) before and after one
    forward pass, at the effective multiplier."""
    ratios = {**traced.ratios({"width": 4}), "scale": multiplier}
    engine, _ = _build_check_graph(traced, copy.deepcopy(module).double(), ratios)
    key = engine.key("embed.weight", 0)
    engine.rules["embed.weight"] = dataclasses.replace(engine.rules["embed.weight"], multiplier=Mono.of(scale=1))
    before = engine.params[key].detach().clone()
    engine(TOKENS)
    assert before.shape == (7, 4)
    return before, engine.params[key].detach()


@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("norm_type", [1.0, 2.0, 3.0, float("inf")])
@pytest.mark.parametrize("max_norm", [0.5, 1e6], ids=["binds", "inactive"])
def test_max_norm_traces_and_checks_binding_and_inactive_tables(functional, norm_type, max_norm):
    """The default trace-time check runs the module and the graph from the same weights and compares the outputs, the
    gradients and the weights after the forward pass; the engine changes exactly the looked-up rows, and only if the
    ball binds."""
    torch.manual_seed(0)
    traced, module = _trace(functional, max_norm=max_norm, norm_type=norm_type)
    assert traced.graph.params["embed.weight"].ball == NormBall(max_norm, norm_type)
    before, after = _engine_table_around_forward(traced, module)
    looked_up = torch.zeros(7, dtype=torch.bool)
    looked_up[TOKENS.flatten()] = True
    assert torch.equal(after[~looked_up], before[~looked_up])
    changed = (after != before).any(1)
    assert torch.equal(changed, looked_up if max_norm < 1 else torch.zeros_like(looked_up))


@pytest.mark.parametrize("norm_type", [2.0, float("inf")])
def test_the_engine_renormalises_the_effective_weight_under_a_multiplier(norm_type):
    """With a rule multiplier of 3 the ball constrains 3 x stored, as torch constrains the weight it reads."""
    torch.manual_seed(0)
    traced, module = _trace(max_norm=0.5, norm_type=norm_type)
    before, after = _engine_table_around_forward(traced, module, multiplier=3.0)
    expected = 3.0 * before
    torch.embedding_renorm_(expected, TOKENS.flatten(), 0.5, norm_type)
    assert torch.allclose(3.0 * after, expected, rtol=1e-12, atol=0)
    assert not torch.equal(after, before)


@pytest.mark.parametrize("generated", [False, True])
def test_a_gauge_multiplier_on_a_balled_table_rejects_on_the_users_module(generated):
    """torch's max_norm would renormalise the multiplier's temporary, not the stored table the engine clips; under the
    unit gauge the fixed ball binds along width, so the derivation already refuses the table's coefficients."""
    torch.manual_seed(0)
    traced, _ = _trace(max_norm=0.5)
    derivation = derive_for(traced.graph, ADAM, init={"embed.weight": Mono.of(width=Fraction(-1, 2))})
    rules = parameterize(derivation, ADAM, gauge=UnitInit())
    model = Table(64, max_norm=0.5)
    with pytest.raises(DerivationError, match="embed.weight: its coefficients are not derived: .* norm ball, which "
                                               "binds along width"):
        if generated:
            generate(traced, model, rules, {"width": 64}, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                     base_betas=(0.9, 0.99), derivation=derivation, seq_len=TOKENS.shape[1],
                     reference=traced.bases)
        else:
            traced.apply_multipliers(model, rules, {"width": 64}, derivation=derivation, seq_len=TOKENS.shape[1])
    assert not parametrize.is_parametrized(model.embed) and not parametrize.is_parametrized(model.head)


@pytest.mark.parametrize("generated", [False, True])
def test_a_multiplier_on_an_unrefused_balled_table_rejects_on_the_users_module(generated):
    """A table of fixed width keeps its columns' norm Theta(1) along width, so the derivation accepts it; a rule
    multiplier on it (torch's max_norm would renormalise the scaled temporary, not the stored table) is refused."""
    torch.manual_seed(0)
    built = []

    def build(width):
        built.append(Table(width, dim=8, max_norm=0.5))
        return built[-1]

    traced = trace(build, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    rules["embed.weight"] = dataclasses.replace(rules["embed.weight"], multiplier=Mono.of(width=Fraction(1, 2)))
    model = Table(64, dim=8, max_norm=0.5)
    with pytest.raises(FrontendError, match="embed.weight: a parameter with a norm ball .* requires a unit multiplier"):
        if generated:
            generate(traced, model, rules, {"width": 64}, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                     base_betas=(0.9, 0.99), derivation=derivation, seq_len=TOKENS.shape[1],
                     reference=traced.bases)
        else:
            traced.apply_multipliers(model, rules, {"width": 64}, derivation=derivation, seq_len=TOKENS.shape[1])
    assert not parametrize.is_parametrized(model.embed) and not parametrize.is_parametrized(model.head)


class TiedHead(nn.Module):
    """A table whose weight also is the output head (a transposed read of the clipped table)."""

    def __init__(self, width, max_norm=0.5):
        super().__init__()
        self.embed = nn.Embedding(7, width, max_norm=max_norm)
        self.head = nn.Linear(width, 7, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, tokens):
        return self.head(self.embed(tokens))


def test_a_tied_head_reads_the_clipped_table():
    """The trace-time check compares the logits, the gradients and the weights after the forward pass with the head
    reading the table the lookup clipped; the engine changes exactly the looked-up rows."""
    torch.manual_seed(0)
    module = []

    def build(width):
        module.append(TiedHead(width))
        return module[-1]

    traced = trace(build, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})
    assert traced.graph.params["embed.weight"].ball is not None
    before, after = _engine_table_around_forward(traced, module[0])
    looked_up = torch.zeros(7, dtype=torch.bool)
    looked_up[TOKENS.flatten()] = True
    assert torch.equal((after != before).any(1), looked_up)


class ViewedHead(nn.Module):
    """A head reading a view of the table taken (under the trace's no_grad) before the lookup renormalises it."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(7, width, max_norm=0.5)

    def forward(self, tokens):
        head = self.embed.weight.view(7, -1)
        return F.linear(self.embed(tokens), head)


def test_a_head_viewing_the_table_before_its_renormalisation_passes_the_full_check(compared):
    torch.manual_seed(0)
    traced = trace(ViewedHead, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})
    assert traced.graph.params["embed.weight"].ball == NormBall(0.5)
    assert "constrained parameter 'embed.weight' after the forward pass" in compared


class RescaledTable(ViewedHead):
    def forward(self, tokens):
        head = self.embed.weight.view(7, -1)
        y = self.embed(tokens)
        self.embed.weight.data.mul_(0.5)
        return F.linear(y, head)


def test_another_write_to_a_renormalised_table_is_refused():
    """Only the lookup's own renormalisation is modelled (a `NormBall`); any other write to its table is not."""
    with pytest.raises(FrontendError, match=r"\(mul_\) writes in place while another node reads it"):
        trace(RescaledTable, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})


class BlockWithTable(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(7, width, max_norm=0.5)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x, tokens):
        return x + self.proj(torch.relu(x)) + self.embed(tokens)


class StackedTables(nn.Module):
    """A repeated block (``blocks``, the depth stack) with its own balled table."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(7, width)
        self.blocks = nn.ModuleList([BlockWithTable(width)])
        self.head = nn.Linear(width, 7, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, tokens)
        return self.head(x)


def test_a_balled_table_in_a_repeated_block_is_compared_at_its_stack_layer(compared):
    torch.manual_seed(0)
    traced = trace(StackedTables, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"}, stacks={"blocks": "depth"})
    assert {name for name, param in traced.graph.params.items() if param.ball} == {"blocks.0.embed.weight"}
    assert [what for what in compared if what.startswith("constrained")] == [
        "constrained parameter 'blocks.0.embed.weight' after the forward pass"]


def test_tracing_does_not_renormalise_the_callers_module():
    """Recording runs restore the caller's tables after in-place renormalisation."""
    torch.manual_seed(1)
    built = []

    def build(width):
        built.append(Table(width, max_norm=0.5))
        return built[-1]

    snapshot = []

    def example(model):
        snapshot.append(model.embed.weight.detach().clone())
        return (TOKENS,)

    trace(build, example, (4, 8), {"tokens": "BT"}, objective=CROSS_ENTROPY)
    assert all(torch.equal(model.embed.weight.detach(), table) for model, table in zip(built, snapshot))
    assert len(snapshot) == 3          # the base build, its pair and its third (`frontend._third_value`)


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


class FailsAfterTheLookup(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(7, width, max_norm=0.5)

    def forward(self, tokens):
        return self.embed(tokens) @ torch.ones(3, 3)        # a shape error after the in-place renormalisation


def test_the_callers_table_is_restored_when_the_recording_run_raises():
    torch.manual_seed(0)
    built = []

    def build(width):
        built.append(FailsAfterTheLookup(width))
        return built[-1]

    snapshot = []

    def example(model):
        snapshot.append(model.embed.weight.detach().clone())
        return (TOKENS,)

    with pytest.raises(FrontendError, match="failed"):
        trace(build, example, (4, 8), {"tokens": "BT"})
    assert snapshot and all(torch.equal(model.embed.weight.detach(), table) for model, table in zip(built, snapshot))
    clipped = torch.embedding_renorm_(snapshot[0].clone(), TOKENS.flatten(), 0.5, 2.0)
    assert not torch.equal(clipped, snapshot[0])          # the failed run did clip the table before raising


class TwoLookups(nn.Module):
    """One balled table looked up on two token inputs: the restore must keep the first snapshot."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(7, width))

    def forward(self, tokens, other):
        return F.embedding(tokens, self.weight, max_norm=0.5) + F.embedding(other, self.weight, max_norm=0.5)


class Bag(nn.Module):
    def __init__(self, width, functional):
        super().__init__()
        self.functional = functional
        self.bag = nn.EmbeddingBag(7, width, max_norm=0.5)

    def forward(self, tokens):
        if self.functional:
            return F.embedding_bag(tokens, self.bag.weight, max_norm=0.5)
        return self.bag(tokens)


@pytest.mark.parametrize("module, inputs, layouts, rejected", [
    (TwoLookups, (TOKENS, TOKENS.flip(0)), {"tokens": "BT", "other": "BT"}, None),
    (lambda width: Bag(width, False), (TOKENS,), {"tokens": "BT"}, "embedding_bag .*lowered call reads computed"),
    (lambda width: Bag(width, True), (TOKENS,), {"tokens": "BT"}, "embedding_bag .*lowered call reads computed"),
], ids=["two-lookups", "embedding-bag", "functional-embedding-bag"])
def test_the_callers_table_is_unchanged_after_a_trace_that_renormalises_it(module, inputs, layouts, rejected):
    """Twice-looked-up tables keep their first snapshot; EmbeddingBag (rejected by the builder after the recording run
    clipped it) is restored too."""
    torch.manual_seed(0)
    built, snapshot = [], []

    def build(width):
        built.append(module(width))
        snapshot.append(next(built[-1].parameters()).detach().clone())
        return built[-1]

    if rejected is None:
        trace(build, lambda _m: inputs, (4, 8), layouts, objective=CROSS_ENTROPY)
    else:
        with pytest.raises(FrontendError, match=rejected):
            trace(build, lambda _m: inputs, (4, 8), layouts, objective=CROSS_ENTROPY)
    assert all(torch.equal(next(model.parameters()).detach(), table) for model, table in zip(built, snapshot))
    assert not torch.equal(torch.embedding_renorm_(snapshot[0].clone(), TOKENS.flatten(), 0.5, 2.0), snapshot[0])


def test_a_norm_ball_needs_a_column_lookup():
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    y = g.linear(x, g.dim("hidden", width=1), "W")
    with pytest.raises(ValueError, match="lookup"):
        g.limit_columns(y, NormBall(1.0))


def test_the_limit_calculator_rejects_a_parameter_with_a_norm_ball():
    from tensor_engine.tp.program import LimitModel
    torch.manual_seed(0)
    graph = _trace(max_norm=1.0)[0].graph
    with pytest.raises(LimitRefusal, match="norm ball"):
        LimitModel(graph, None, {}, None, {})


def test_renorming_every_row_instead_of_the_looked_up_ones_fails_the_check(monkeypatch):
    original = torch_ops.renorm_columns_
    monkeypatch.setattr(torch_ops, "renorm_columns_",
                        lambda stored, columns, *rest: original(stored, torch.ones_like(columns), *rest))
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


@pytest.mark.parametrize("first", [True, False])
def test_a_table_looked_up_with_and_without_max_norm_rejects(first):
    class Mixed(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(7, width))

        def forward(self, tokens, other):
            clipped = F.embedding(tokens, self.weight, max_norm=0.5)
            plain = F.embedding(other, self.weight)
            return clipped + plain if first else plain + clipped

    with pytest.raises(FrontendError, match="both with and without max_norm"):
        trace(Mixed, lambda _m: (TOKENS, TOKENS.flip(0)), (4, 8), {"tokens": "BT", "other": "BT"})


def test_a_norm_ball_needs_a_norm_type_of_at_least_one():
    with pytest.raises(ValueError, match="p >= 1"):
        NormBall(1.0, 0.5)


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


def test_nn_embedding_options_must_not_vary_with_the_scaling_axis():
    class Varying(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(7, width, max_norm=1.0, norm_type=float(width))

        def forward(self, tokens):
            return self.embed(tokens)

    with pytest.raises(FrontendError, match="must not vary with a scaling axis"):
        trace(Varying, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})


@pytest.mark.parametrize("max_norm, norm_type, message", [(1.0, 0.5, "p >= 1"), (float("inf"), 2.0, "finite radius")])
def test_an_nn_embedding_ball_without_a_finite_radius_or_with_p_below_one_rejects(max_norm, norm_type, message):
    with pytest.raises(FrontendError, match=message):
        _trace(functional=False, max_norm=max_norm, norm_type=norm_type)


# ----- the rule: when the ball binds along a scaling axis --------------------------------------------------------

def _ball_issues(derivation):
    return [issue for issue in derivation.issues if "norm ball" in issue]


def test_a_norm_ball_on_a_weight_manifold_is_not_derived():
    torch.manual_seed(0)
    graph = _trace(max_norm=1.0)[0].graph
    sphere = [i for i in derive_for(graph, Sphere(ADAM)).issues if "weight manifold" in i]
    assert len(sphere) == 1 and "embed.weight" in sphere[0]
    assert not [i for i in derive_for(graph, Sphere(ADAM, exclude_input=True)).issues if "weight manifold" in i]
    assert not [i for i in derive_for(graph, ADAM).issues if "weight manifold" in i]


def test_a_table_with_a_growing_fan_out_hits_a_fixed_radius_along_width():
    """Theta(1) entries over width coordinates have 2-norm scale width^(1/2), so a fixed radius binds."""
    torch.manual_seed(0)
    derivation = derive(_trace(max_norm=1e6)[0].graph)
    (issue,) = _ball_issues(derivation)
    assert not any(s.name == "norm ball inactive" for s in derivation.stated)
    assert "embed.weight" in issue and "2-norm scale n^(1/2)" in issue and "binds along width" in issue
    assert "coefficients not derived" in issue


def test_the_binding_exponent_follows_the_norm_type():
    torch.manual_seed(0)
    (issue,) = _ball_issues(derive(_trace(max_norm=1e6, norm_type=1.0)[0].graph))
    assert "1-norm scale n against" in issue


def test_the_sup_norm_of_theta_one_entries_grows_like_sqrt_log_so_the_ball_effect_is_not_derived():
    torch.manual_seed(0)
    derivation = derive(_trace(max_norm=1e6, norm_type=float("inf"))[0].graph)
    (issue,) = _ball_issues(derivation)
    assert "coefficients not derived" in issue and "sqrt(log n) along width" in issue
    assert not any(s.name == "norm ball inactive" for s in derivation.stated)


def _ball_outcome(p, sigma, mu=None, grown=None, depth=False):
    """(issues, stated names) of a hand-built table whose columns have width-many entries of the given scales (the
    effective weight's, which the ball constrains; a lookup's output factor acts after the renormalisation). Scales of
    given parts cannot be set independently through ``derive``, where updates keep mu = 1."""
    graph = Graph()
    graph.params["W"] = Param("W", (graph.dim("width", width=1),), (graph.dim("vocab"),), ball=NormBall(1.0, p))
    if depth:
        graph.dim("layers", depth=1)
    issues, stated = ball_effects(graph, {"W": ParamScales(sigma, mu, grown)})
    return issues, [s.name for s in stated]


def _w(exponent, **others):
    return Mono.of(width=exponent, **others)


def test_a_sup_norm_ball_is_inactive_where_the_entries_shrink_along_every_axis():
    assert _ball_outcome(float("inf"), _w(-1)) == ([], ["norm ball inactive"])


def test_a_strictly_shrinking_column_norm_is_inactive():
    assert _ball_outcome(2.0, _w(-1)) == ([], ["norm ball inactive"])


@pytest.mark.parametrize("p, sigma", [(2.0, Fraction(-1, 2)), (3.3, Fraction(-10, 33)), (1.0, Fraction(-1))])
def test_a_theta_one_column_norm_clips_by_at_most_a_constant_without_an_issue(p, sigma):
    """The decimal p = 3.3 gives n^(10/33) exactly, so entries n^(-10/33) cancel it."""
    assert _ball_outcome(p, _w(sigma)) == ([], ["norm ball clips at most O(1)"])


def test_a_norm_that_shrinks_in_width_but_not_in_depth_clips_at_most_a_constant():
    assert _ball_outcome(2.0, _w(-1), depth=True) == ([], ["norm ball clips at most O(1)"])
    assert _ball_outcome(2.0, _w(-1, depth=-1), depth=True) == ([], ["norm ball inactive"])


def test_a_ball_that_clips_less_as_some_axis_grows_states_that_tuned_constants_do_not_transfer():
    graph = Graph()
    graph.params["W"] = Param("W", (graph.dim("width", width=1),), (graph.dim("vocab"),), ball=NormBall(1.0))
    graph.dim("layers", depth=1)
    cases = ((_w(Fraction(-1, 2)), True), (_w(Fraction(-1, 2), depth=-1), False), (_w(-1), False),
             (_w(-1, depth=-1), False))     # the last is inactive, the others clip at most O(1)
    for sigma, transfers in cases:
        (stated,) = ball_effects(graph, {"W": ParamScales(sigma, None, None)})[1]
        assert "the graph's scaling axes" in stated.statement
        assert ("do not transfer" not in stated.statement) is transfers


def test_an_update_part_that_dominates_the_init_raises_the_norm():
    (issue,) = _ball_outcome(2.0, _w(-1), mu=_w(Fraction(-1, 4)))[0]
    assert "scale n^(1/4)" in issue and "binds along width" in issue
    (issue,) = _ball_outcome(2.0, _w(-1), grown=_w(Fraction(-1, 4)))[0]
    assert "binds along width" in issue


def test_the_norm_takes_the_largest_part_along_each_axis():
    """mu shrinks in depth but not in width, so the max over parts still grows along width."""
    (issue,) = _ball_outcome(2.0, _w(-1), mu=Mono.of(depth=-1), depth=True)[0]
    assert "binds along width" in issue


def test_a_frozen_or_grown_only_table_is_read_from_its_remaining_parts():
    assert _ball_outcome(2.0, _w(-1), mu=None, grown=None) == ([], ["norm ball inactive"])
    assert _ball_outcome(2.0, None, grown=_w(Fraction(-1, 2))) == ([], ["norm ball clips at most O(1)"])
    assert _ball_outcome(2.0, None) == ([], ["norm ball inactive on a zero table"])


@pytest.mark.parametrize("sigma, grown", [(_w(-1), _w(0)), (_w(0), _w(-1))], ids=["update-led", "init-led"])
def test_a_theta_one_sup_norm_over_a_growing_length_is_not_derived_whatever_part_leads(sigma, grown):
    """An SGD or Muon update has Gaussian-like entries over width, so its sup grows like sqrt(log n) as the init's."""
    issues, stated = _ball_outcome(float("inf"), sigma, grown=grown)
    (issue,) = issues
    assert "coefficients not derived" in issue and "sqrt(log n) along width" in issue and not stated


def test_a_zero_init_table_under_sgd_reports_the_sup_norm_ball():
    torch.manual_seed(0)
    graph = _trace(max_norm=1e6, norm_type=float("inf"))[0].graph
    derivation = derive_for(graph, SGD, init={"embed.weight": "zero"})
    (issue,) = _ball_issues(derivation)
    assert "sqrt(log n) along width" in issue
    assert not any("norm ball" in s.name for s in derivation.stated)


def _min_of(*monos):
    return mono_min([Mono.of(**m) for m in monos])


def test_a_ball_that_binds_only_where_axes_grow_together_is_not_stated_inactive():
    """min(2w - d, 2d - w) falls along each axis alone and grows along width = depth."""
    sigma = _min_of({"width": Fraction(3, 2), "depth": -1}, {"width": Fraction(-3, 2), "depth": 2})
    issues, stated = _ball_outcome(2.0, sigma, depth=True)
    (issue,) = issues
    assert "coefficients not derived" in issue and not stated
    assert "binds along the joint ray depth=1, width=1" in issue
    shrinking = _min_of({"width": Fraction(1, 2), "depth": -2}, {"width": Fraction(-5, 2), "depth": 1})
    assert _ball_outcome(2.0, shrinking, depth=True) == ([], ["norm ball inactive"])


def test_a_norm_that_is_theta_one_only_where_axes_grow_together_clips_at_most_a_constant():
    sigma = _min_of({"width": Fraction(1, 2), "depth": -1}, {"width": Fraction(-3, 2), "depth": 1})
    assert _ball_outcome(2.0, sigma, depth=True) == ([], ["norm ball clips at most O(1)"])


def test_a_sup_norm_that_is_theta_one_on_a_joint_ray_of_growing_length_is_not_derived():
    """min(w - d, d - w) is Theta(1) only along width = depth, where the columns' length grows."""
    issues, stated = _ball_outcome(float("inf"), _min_of({"width": 1, "depth": -1}, {"width": -1, "depth": 1}),
                                   depth=True)
    (issue,) = issues
    assert "sqrt(log n) along the joint ray depth=1, width=1" in issue and not stated
    shrinking = _min_of({"width": 1, "depth": -2}, {"width": -2, "depth": 1})
    assert _ball_outcome(float("inf"), shrinking, depth=True) == ([], ["norm ball inactive"])


def test_a_norm_ball_needs_a_finite_radius():
    with pytest.raises(ValueError, match="finite radius"):
        NormBall(float("inf"))


def test_a_non_dyadic_norm_type_uses_its_exact_rational():
    torch.manual_seed(0)
    (issue,) = _ball_issues(derive(_trace(max_norm=1e6, norm_type=1.5)[0].graph))
    assert "1.5-norm scale n^(2/3) against" in issue
    assert NormBall(1.0, 1.1).exponent == Fraction(10, 11)


def _coupled_mlp(ball):
    """A looked-up table feeding an MLP over positions, whose hidden and output rules are coupled (sampled)."""
    graph = Graph(positions=Mono.of(positions=1))
    hidden = graph.dim("hidden", width=1)
    table = graph.linear(graph.input("ids", graph.dim("vocab")), hidden, "W_in")
    if ball is not None:
        graph.limit_columns(table, ball)
    value = graph.act(graph.linear(graph.act(table, "relu"), hidden, "W_h"), "relu")
    graph.loss(graph.linear(value, graph.dim("out"), "W_out"))
    return graph


def test_a_norm_ball_is_a_report_that_leaves_the_returned_coupled_rules_unchanged():
    """A regression pin, not a demonstration of the flip it guards against: that needs a balled table whose own rule is
    coupled, and none was found (a lookup's update is pinned by its own output's change: mu = 1 under Adam, SGD, Lion
    and Muon, tied or not, over vocabulary or positions)."""
    plain, balled = derive_for(_coupled_mlp(None), ADAM), derive_for(_coupled_mlp(NormBall(1.0)), ADAM)
    assert set(balled.coupled) == set(plain.coupled) == {"mu[W_h]", "mu[W_out]"}
    assert balled.joint_optimality_unchecked == plain.joint_optimality_unchecked == []
    def rules(derivation):
        return {name: (r.sigma, r.mu) for name, r in derivation.params.items()}

    assert rules(balled) == rules(plain)
    (issue,) = _ball_issues(balled)
    assert "W_in" in issue and "binds along width" in issue
    assert [i for i in balled.issues if i != issue] == plain.issues


def test_evaluating_a_hand_written_parameterization_reports_a_binding_ball():
    torch.manual_seed(0)
    graph = _trace(max_norm=0.5)[0].graph
    derived = derive(graph)
    evaluated = evaluate(graph, derived.scales, derived.assumptions, derived.factors)
    (issue,) = _ball_issues(evaluated)
    assert "binds along width" in issue and _ball_issues(derived) == [issue]


def test_a_fixed_width_table_clips_at_most_a_constant_and_leaves_every_coefficient_unchanged():
    def trace_fixed(max_norm):
        return trace(lambda width: Table(width, dim=5, max_norm=max_norm), lambda _m: (TOKENS,), (4, 8),
                     {"tokens": "BT"}, objective=CROSS_ENTROPY)

    constrained, plain = derive(trace_fixed(3.0).graph), derive(trace_fixed(None).graph)
    assert not _ball_issues(constrained) and constrained.issues == plain.issues
    assert any(s.name == "norm ball clips at most O(1)" for s in constrained.stated)
    assert not any("norm ball" in s.name for s in plain.stated)
    for name, result in plain.params.items():
        assert (constrained.params[name].sigma, constrained.params[name].mu) == (result.sigma, result.mu)


def test_padding_idx_row_is_renormalised_like_any_looked_up_row():
    """torch clips the padding row too when it is looked up; the engine equals torch, and the check passes."""
    torch.manual_seed(0)
    built = []

    def build(width):
        built.append(Table(width, max_norm=0.5, padding_idx=0))
        built[-1].embed.weight.data[0] = 1.0                 # nn.Embedding zeroes the padding row
        return built[-1]

    traced = trace(build, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"}, objective=CROSS_ENTROPY)
    module = built[0]
    before, after = _engine_table_around_forward(traced, module)
    expected = before.clone()
    torch.embedding_renorm_(expected, TOKENS.flatten(), 0.5, 2.0)
    assert torch.allclose(after, expected, rtol=1e-12, atol=0)
    assert not torch.equal(after[0], before[0])


def test_a_column_is_clipped_only_when_its_norm_strictly_exceeds_the_radius():
    radius = 0.3
    columns = torch.ones(2, dtype=torch.bool)
    for norm, clipped in ((radius * (1 - 1e-9), False), (radius * (1 + 1e-9), True)):
        stored = torch.tensor([[norm, norm], [0.0, 0.0]], dtype=torch.float64)
        reference = stored.t().clone()
        torch.embedding_renorm_(reference, torch.tensor([0, 1]), radius, 2.0)
        torch_ops.renorm_columns_(stored, columns, 1.0, radius, 2.0)
        assert torch.equal(stored.t(), reference)
        assert (not torch.equal(stored[0], torch.full((2,), norm, dtype=torch.float64))) is clipped


def _table_and_transposed_lookup():
    """A table W (hidden x vocab) read by a lookup of ids, and its tied transpose reading one-hot ids over hidden."""
    graph = Graph()
    vocab, hidden = graph.dim("vocab"), graph.dim("hidden", width=1)
    read = graph.linear(graph.input("ids", vocab), hidden, "W")
    transposed = graph.linear(graph.input("hidden_ids", hidden), vocab, "W2", shared="W")
    return graph, read, transposed


def test_a_norm_ball_rejects_a_transposed_lookup():
    graph, _, transposed = _table_and_transposed_lookup()
    with pytest.raises(ValueError, match="untransposed lookup"):
        graph.limit_columns(transposed, NormBall(1.0))


class ViewedTable(nn.Module):
    """``F.embedding`` reading a layout view of the stored table: (width, 7) transposed, (7, 7) transposed (square), or
    a flat (7 * width) reshaped."""

    def __init__(self, width, view):
        super().__init__()
        self.view = view
        shape = {"transpose": (width, 7), "square transpose": (7, 7), "reshape": (7 * width,)}[view]
        self.weight = nn.Parameter(torch.randn(shape))
        self.head = nn.Linear(7 if view == "square transpose" else width, width, bias=False)

    def forward(self, tokens):
        table = self.weight.reshape(7, -1) if self.view == "reshape" else self.weight.t()
        return self.head(F.embedding(tokens, table))


@pytest.mark.parametrize("view", ["transpose", "square transpose"])
def test_f_embedding_of_a_transposed_table_is_a_parameter_view(view):
    """A transposed table is a recorded parameter view (P0.10.1), so the lookup reads the stored parameter through its
    map and passes the default graph check."""
    traced = trace(lambda width: ViewedTable(width, view), lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"},
                   objective=CROSS_ENTROPY)
    (lookup,) = [op for op in traced.graph.ops if op.param is not None and op.param.name == "weight"]
    assert lookup.attrs["parameter_map"].source_shape == {"transpose": (4, 7), "square transpose": (7, 7)}[view]


def test_f_embedding_of_a_flattened_table_rejects_even_without_the_check():
    with pytest.raises(FrontendError, match="parameter view of 'weight' does not preserve its matrix axes"):
        trace(lambda width: ViewedTable(width, "reshape"), lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"}, check=False)


def test_a_norm_ball_on_a_parameter_map_rejects():
    class Mapped(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(7, width))

        def forward(self, tokens):
            return F.embedding(tokens, 2 * self.weight, max_norm=1.0)

    with pytest.raises(FrontendError, match="parameter map"):
        trace(Mapped, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})


def test_both_precision_replays_start_before_the_forward_and_clip_again(monkeypatch):
    """The roundoff replays (`_CheckRun.emulated`) start from the module and graph as the native check's forward found
    them: an over-cap looked-up row planted in the built module, before the check, is clipped again from the untouched
    snapshot, by the module and by the graph, at both precisions (a copy of either taken after the forward would see
    it at the cap)."""
    from tensor_engine import roundoff, torch_ops
    runs = []
    original = frontend._compare_check_gradients
    monkeypatch.setattr(frontend, "_compare_check_gradients", lambda *args: (runs.append(args[-1]), original(*args)))

    def build(width):
        table = Table(width, max_norm=0.5)
        with torch.no_grad():
            table.embed.weight[1] = 3.0      # planted: row 1 is looked up, far over the cap
        return table

    torch.manual_seed(0)
    trace(build, lambda _m: (TOKENS,), (4, 8), {"tokens": "BT"})
    run = runs[-1]
    assert float(run.model.embed.weight[1].norm()) <= 0.5      # the native forward clipped it
    renorm, columns = torch.embedding_renorm_, torch_ops.renorm_columns_
    seen = []

    def module_renorm(weight, indices, max_norm, norm_type):
        seen.append(("module", float(weight[1].norm())))
        return renorm(weight, indices, max_norm, norm_type)

    def graph_renorm(stored, cols, multiplier, radius, p, axis=-1):
        seen.append(("graph", float(abs(multiplier) * stored.movedim(axis, -1)[..., 1].norm())))
        return columns(stored, cols, multiplier, radius, p, axis)

    monkeypatch.setattr(torch, "embedding_renorm_", module_renorm)
    monkeypatch.setattr(torch_ops, "renorm_columns_", graph_renorm)
    parameters = list(run.model.parameters())
    size = sum(output.numel() for output in frontend._module_outputs(copy.deepcopy(run.start[0]), run.inputs, run.gm,
                                                                          run.recorded))
    projection = torch.ones(size, dtype=torch.float64) / size
    for lost in roundoff.PRECISIONS:
        seen.clear()
        run.emulated(projection, parameters, roundoff.seeds(lost)[0], lost)
        assert sorted(kind for kind, _ in seen) == ["graph", "module"]
        assert all(norm > 0.5 for _, norm in seen), (lost, seen)
