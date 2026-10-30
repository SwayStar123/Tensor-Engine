"""Source lineage (`tensor_engine.lineage`, tracked by `provenance.init_provenance`): an op whose rules read two
operands as independent while they read one source entry at the same coordinates (`Primitive.independent_inputs`) is
found on any graph; its exponents derive under a stated non-cancellation and every constant read from its independence
rejects. A contraction over operands that read one source only at distinct coordinates is a CLT sum."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, provenance
from tensor_engine.frontend import trace
from tensor_engine.primitives.keymask import keymask, objective
from tensor_engine.provenance import (INDEPENDENT_DATA, PRETRAINED_SOURCES, UNCOUPLED_STATISTIC, correlated_operands,
                                      noncancelling)
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape


def _trace(body, setup=None, **options):
    """``body(module, x)`` on a width-n projection ``x`` of a fixed-size input, read out to a fixed size; ``setup``
    adjusts the module (ties, zero inits, freezing), ``options`` go to `trace`."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inp = nn.Linear(5, width, bias=False)
            self.a = nn.Linear(width, width, bias=False)
            self.b = nn.Linear(width, width, bias=False)
            self.packed = nn.Linear(width, 2 * width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)
            self.mix = nn.Parameter(torch.tensor(0.5))
            if setup is not None:
                setup(self)

        def forward(self, x):
            return self.out(body(self, self.inp(x)))

    return trace(Model, lambda _: (torch.randn(2, 4, 5),), (8, 16), {"x": "BTF"}, **options)


def _trace_inputs(body, fan_in=None):
    """``body(module, x, y)`` on two graph inputs (of width n, or of ``fan_in`` features through ``module.inp``)."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inp = nn.Linear(fan_in or width, width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x, y):
            return self.out(body(self, x, y))

    return trace(Model, lambda m: (torch.randn(2, 4, fan_in or m.width), torch.randn(2, 4, fan_in or m.width)),
                 (8, 16), {"x": "BTF", "y": "BTF"})


def _tie(m):
    m.b.weight = m.a.weight


def _zero(m):
    nn.init.zeros_(m.a.weight)


def _frozen(m):
    m.a.weight.requires_grad_(False)


def _frozen_zero(m):
    _zero(m)
    _frozen(m)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), -1)


def _swap_first_quarters(x):
    quarter = x.shape[-1] // 4
    return torch.cat((x[..., quarter:2 * quarter], x[..., :quarter], x[..., 2 * quarter:]), -1)


def _halves_product(h):
    """The first half of ``h``'s last axis times its second half, beside the second half."""
    half = h.shape[-1] // 2
    return torch.cat((h[..., :half] * h[..., half:], h[..., half:]), -1)


def _correlated(op: str, kind: str, a: str, b: str, *sources: str) -> str:
    return (f"{op}: {kind} reads {a} and {b} as independent at init, but both read {', '.join(map(repr, sources))} at "
            "the same coordinates")


def _found(traced) -> list[str]:
    return [str(c) for c in correlated_operands(traced.graph)[0]]


def _stated(traced) -> tuple:
    return correlated_operands(traced.graph)[1]


@pytest.mark.parametrize("body, message", [
    (lambda m, x: x + F.gelu(x), _correlated("add", "add", "inp.weight", "gelu", "inp.weight")),
    (lambda m, x: x * F.rms_norm(x, (m.width,)), _correlated("mul", "mul", "inp.weight", "rms_norm", "inp.weight")),
    (lambda m, x: torch.lerp(x, F.gelu(x), m.mix), _correlated("lerp", "lerp", "inp.weight", "gelu", "inp.weight")),
    (lambda m, x: F.scaled_dot_product_attention(m.a(x), m.b(x), m.b(x)),
     _correlated("scaled_dot_product_attention", "attend", "scaled_dot_product_attention_probs", "b_1", "b.weight")),
    (lambda m, x: x + _swap_first_quarters(x), _correlated("add", "add", "inp.weight", "cat", "inp.weight")),
    (lambda m, x: _halves_product(F.rms_norm(x.view(2, 4, -1, 4), (4,))).flatten(-2) + F.gelu(x),
     _correlated("add", "add", "flatten", "gelu", "inp.weight")),
], ids=["residual_branch", "normalised_gate", "lerp", "attention_keys_as_values", "fixed_coordinates_permutation",
        "group_statistic"])
def test_operands_without_a_fresh_weight_between_them_are_correlated(body, message):
    traced = _trace(body)
    assert _found(traced) == [message]
    assert noncancelling(correlated_operands(traced.graph)[0]) in _stated(traced)


def test_tied_weights_on_one_input_are_one_source():
    assert _found(_trace(lambda m, x: m.a(x) * m.b(x), _tie)) == [_correlated("mul", "mul", "a.weight", "b", "a.weight")]


@pytest.mark.parametrize("body, message", [
    (lambda m, x: x + m.a(F.linear(x, m.a.weight.t())), _correlated("add", "add", "inp.weight", "a", "inp.weight")),
    (lambda m, x: x * m.a(F.linear(x, m.a.weight.t())), _correlated("mul", "mul", "inp.weight", "a", "inp.weight")),
], ids=["sum", "product"])
def test_a_matrix_after_its_transpose_reads_the_vectors_fed_to_it(body, message):
    """A A^T x carries x coordinate by coordinate (the Z-dot term)."""
    assert _found(_trace(body)) == [message]


@pytest.mark.parametrize("setup, options", [(_zero, {}), (_frozen_zero, {"pretrained": True})],
                         ids=["trainable", "pretrained"])
def test_a_zero_initialised_matrix_that_is_not_identically_zero_is_a_source(setup, options):
    """Trainable, its updates build it; pretrained, the engine reads it as the grown part pretraining gave it."""
    traced = _trace(lambda m, x: m.a(x) * m.a(x), setup, **options)
    assert _found(traced) == [_correlated("mul", "mul", "a.weight", "a_1", "a.weight")]


def test_a_pretrained_weight_rests_on_the_stated_reading_of_its_grown_part():
    assert _stated(_trace(lambda m, x: x + m.a(x), _frozen, pretrained=True)) == (PRETRAINED_SOURCES,)
    assert _stated(_trace(lambda m, x: x + m.a(x), _frozen)) == ()        # a frozen random init: exact


def test_one_matrix_on_two_graph_inputs_is_one_source():
    """Over a fixed fan-in the uses stay correlated whatever the inputs; over a growing one E[x y] need not vanish for
    data inputs."""
    assert _found(_trace_inputs(lambda m, x, y: m.inp(x) * m.inp(y), 5)) == [
        _correlated("mul", "mul", "inp.weight", "inp_1", "inp.weight")]
    assert _found(_trace_inputs(lambda m, x, y: m.inp(x) + m.inp(y))) == [
        _correlated("add", "add", "inp.weight", "inp_1", "inp.weight")]


def test_uses_on_inputs_with_an_odd_product_are_independent():
    """E[x . b(x)] = 0 exactly (odd in b): a(x) and a(b(x)) are independent Gaussians in the width limit."""
    assert correlated_operands(_trace(lambda m, x: m.a(x) + m.a(m.b(x))).graph) == ([], ())


@pytest.mark.parametrize("body", [
    lambda m, x: 2.0 * x + _rotate_half(x),
    lambda m, x: (lambda u, v: F.silu(u) * v)(*m.packed(x).chunk(2, -1)),
    lambda m, x: _halves_product(F.rms_norm(x, (m.width,))),
], ids=["rotate_half", "packed_glu", "growing_statistic"])
def test_distinct_rows_of_one_matrix_are_independent_without_an_assumption(body):
    assert correlated_operands(_trace(body).graph) == ([], ())


def test_distinct_coordinates_rest_on_the_data_and_group_statistic_assumptions():
    """Of a graph input: the data law's; of a group a fixed-size norm read: coupled at O(1 / size)."""
    assert _stated(_trace_inputs(lambda m, x, y: 2.0 * x + _rotate_half(x) + m.inp(y))) == (INDEPENDENT_DATA,)
    grouped = _trace(lambda m, x: _halves_product(F.rms_norm(x.view(2, 4, -1, 4), (4,))).flatten(-2))
    assert correlated_operands(grouped.graph) == ([], (UNCOUPLED_STATISTIC,))


def test_a_top_k_selector_read_from_its_own_scores_is_correlated():
    def body(m, x):
        scores = m.a(x) @ m.b(x).transpose(-1, -2)
        selected = keymask(scores, "topk", count=2, selector=objective(scores.detach()))
        return F.softmax(selected, dim=-1) @ m.packed(x)[..., :m.width]
    (found,) = correlated_operands(_trace(body).graph)[0]
    assert (found.kind, found.sources) == ("keymask", ("a.weight", "b.weight"))


def test_a_correlated_product_derives_exponents_and_rejects_its_constants():
    """x * rms_norm(x): its exponents rest on the stated non-cancellation; its init moment and first-step constants,
    which read the product as one of independent factors, reject naming the shared source."""
    traced = _trace(lambda m, x: x * F.rms_norm(x, (m.width,)))
    derivation = derive_for(traced.graph, ADAM)
    found = correlated_operands(traced.graph)[0]
    assert noncancelling(found) in derivation.stated and derivation.issues == []
    assert derivation.forward["mul"] == derivation.forward["inp.weight"]          # a product of Theta(1) factors
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"width": 8}), {}))
    message = _correlated("mul", "mul", "inp.weight", "rms_norm", "inp.weight")
    with pytest.raises(NotImplementedError) as error:
        model.predicted_rms(4)
    assert str(error.value) == message + ": its init moment has no rule for correlated operands"
    with pytest.raises(NotImplementedError) as error:
        model.unit_op_scales(4)
    assert str(error.value) == message + ": its init moment has no rule for correlated operands"
    with pytest.raises(NotImplementedError) as error:
        step_constants(model, ADAM, batch=2, seq_len=4)
    assert str(error.value) == message + ": its first-step constant has no rule for correlated operands"


def test_completep_s_squared_relu_derives_exponents_and_rejects_its_constants():
    """The zoo's ReLU^2 is mul(u, u), which claims.MUL_FORWARD does not cover (E[u^4] is not E[u^2]^2): its exponents
    derive under the stated non-cancellation, its constants reject (the walk stops earlier, at the ALiBi table, which
    is not executed)."""
    from tensor_engine.model_zoo.models import completep_transformer
    graph = completep_transformer()
    found, stated = correlated_operands(graph)
    assert [str(c) for c in found] == [_correlated("act_squared", "mul", "act", "act", "W_up")]
    assert stated == (noncancelling(found),)
    derivation = derive_for(graph, ADAM)
    assert noncancelling(found) in derivation.stated
    assert derivation.forward["act_squared"] == derivation.forward["act"] * 2
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    assert model.correlated == {"act_squared": found[0]}


def test_a_packed_projection_s_query_and_key_rows_contract_as_a_clt_sum():
    """q and k from distinct rows of one matrix: E[q_i k_i] = 0 (odd under flipping q's rows); one projection's rows
    for both: coherent."""
    def contraction(body):
        graph = _trace(lambda m, x: F.scaled_dot_product_attention(*body(m, x), m.b(x))).graph
        (scores,) = [c for c in provenance.init_coherence(graph) if c.kind == "contract"]
        return scores
    packed = contraction(lambda m, x: m.packed(x).chunk(2, -1))
    assert not packed.coherent and "other entries of packed.weight" in packed.reason
    assert contraction(lambda m, x: (m.a(x), m.a(x))).coherent


def test_model_zoo_reads_no_correlated_operands_but_completep_squared_relu():
    """Every other shipped zoo graph and torch model has no correlated operands and nothing stated."""
    from tools.desiderata_scan import MODEL_ZOO, _frontend_graph
    found = {name: correlated_operands(build()) for name, build in MODEL_ZOO.items() if name != "completep_transformer"}
    assert found == dict.fromkeys(found, ([], ()))
    for name in ("cnn", "gpt", "llama", "mlp"):
        assert correlated_operands(_frontend_graph(name)) == ([], ())
