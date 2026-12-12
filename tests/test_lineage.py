"""Source lineage (`tensor_engine.lineage`, tracked by `provenance.init_provenance`): an op whose rules read two
operands as independent while they read one source entry at the same coordinates (`Primitive.dependence`) is
found on any graph; its exponents derive under a stated non-cancellation and every constant read from its independence
rejects, but the init moment of a scalar function of one zero-mean tensor (`scalar_maps`). A contraction over operands
that read one source only at distinct coordinates is a CLT sum."""
import itertools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine.errors import DerivationError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, derive_for, lineage, parameterize, provenance, validate
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.primitives.keymask import keymask, objective
from tensor_engine.provenance import (DILUTED_READS, GIVEN_INPUT, INDEPENDENT_DATA, NONCANCELLING, PRETRAINED_SOURCES,
                                      FINITE_PRODUCT_MOMENTS, UNCORRELATED_COORDINATES, correlated_operands,
                                      noncancelling)
from tensor_engine.rules import coherent_average_names
from tensor_engine.scalar_maps import GAUSSIAN_SOURCE
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import rope_angles
from tests import bands
from tests.cached import cache
from tests.known_misses import listed
from tests.slope_null import expected_miss


VOCAB = 4096
SEEDS = 16      # draws of the weights behind an executed statistic: its band is read from their spread
POSITIONS = 8       # tokens per sequence of an executed forward
EMBED_DIM = 16      # width of the embedding the growth builds read
GROWTH_SEEDS = 256  # draws for a growth (64 left a 3.3 sigma null miss: findings 2026-11-25)
# the executed growths a lineage reading misses, by graph (tests/known_misses.py)
GROWTH_MISSES = listed("lineage growth")


def _trace(body, setup=None, **options):
    """``body(module, x)`` on a width-n embedding ``x`` of tokens (a lookup: no input norm read, `Linear.lineage`), read
    out to a fixed size; ``setup`` adjusts the module (ties, zero inits, freezing), ``options`` go to `trace`."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inp = nn.Embedding(VOCAB, width)
            self.a = nn.Linear(width, width, bias=False)
            self.b = nn.Linear(width, width, bias=False)
            self.packed = nn.Linear(width, 2 * width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)
            self.mix = nn.Parameter(torch.tensor(0.5))
            if setup is not None:
                setup(self)

        def forward(self, x):
            return self.out(body(self, self.inp(x)))

    return trace(Model, lambda _: (torch.randint(0, VOCAB, (2, 4)),), (8, 16), {"x": "BT"}, **options,
                 objective=CROSS_ENTROPY)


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


def _frozen_packed(m):
    m.packed.weight.requires_grad_(False)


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


def _coherent(axis: str) -> str:
    """The reason's ending of a coherent average over a count growing along ``axis`` (`provenance.COHERENT_AVERAGE`)."""
    return (f", averaged over a count growing along {axis}: read as a coherent (LLN) sum whose size, the operands' "
            "cross moment, is a statistic of the data and init laws")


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
], ids=["residual_branch", "normalised_gate", "lerp", "attention_keys_as_values", "fixed_coordinates_permutation"])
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
    """A A^T x carries x coordinate by coordinate (the Z-dot term), and A's sum over A^T x has the mean f s^2 x."""
    assert _found(_trace(body)) == [message, "a: linear reads its sum as a CLT sum, but it is coherent at init "
                                             "(input shares source a.weight)"]


@pytest.mark.parametrize("setup, options", [(_zero, {}), (_frozen_zero, {"pretrained": True})],
                         ids=["trainable", "pretrained"])
def test_a_zero_initialised_matrix_is_a_source_only_when_pretrained(setup, options):
    """Trainable, its uses are zero at init and meet nothing there (its updates meet through the change rules);
    pretrained, the engine reads it as the grown part pretraining gave it."""
    traced = _trace(lambda m, x: m.a(x) * m.a(x), setup, **options)
    assert _found(traced) == ([] if setup is _zero else [_correlated("mul", "mul", "a.weight", "a_1", "a.weight")])


@pytest.mark.parametrize("body", [lambda m, x: m.a(x) + m.a(x), lambda m, x: torch.sigmoid(m.a(x)) + m.a(x)],
                         ids=["sum", "gated_sum"])
def test_operands_of_a_zero_initialised_trainable_matrix_meet_nothing_at_init(body):
    """Zero, or a function of zero (sigmoid(0) = 1/2): deterministic at init either way."""
    assert correlated_operands(_trace(body, _zero).graph)[0] == []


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


def test_distinct_coordinates_of_a_graph_input_rest_on_the_data_assumption():
    traced = _trace_inputs(lambda m, x, y: 2.0 * x + _rotate_half(x) + m.inp(y))
    assert _stated(traced) == (INDEPENDENT_DATA,)
    assert INDEPENDENT_DATA in derive_for(traced.graph, ADAM).stated


def test_a_pretrained_weight_s_stated_reading_reaches_the_derivation():
    assert PRETRAINED_SOURCES in derive_for(_trace(lambda m, x: x + m.a(x), _frozen, pretrained=True).graph,
                                            ADAM).stated


def test_coordinates_a_fixed_size_statistic_couples_are_correlated():
    """Normalised over groups of 4 features, the halves of a group are dependent at O(1)."""
    traced = _trace(lambda m, x: _halves_product(F.rms_norm(x.view(2, 4, -1, 4), (4,))).flatten(-2))
    assert _found(traced) == ["mul: mul reads getitem_1 and getitem_2 as independent at init, but both read "
                              "'inp.weight' within one group a fixed-size statistic couples"]


def test_rope_reads_each_entry_and_its_pair():
    """A rotated entry reads its own and its pair's (i +- d/2): x + rope(x) reads one source entry at the same
    coordinates, and each half of rope(x) meets the other half of x."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    g.loss(g.linear(g.add(x, g.rope(x, "rot", over=d), "sum"), vocab, "head"))
    assert [str(c) for c in correlated_operands(g)[0]] == [_correlated("sum", "add", "embed", "rot", "embed")]
    read = provenance.init_provenance(g).lineage
    half = Fraction(1, 2)
    first, second = {0: (Fraction(0), half)}, {0: (half, Fraction(1))}
    assert [any(lineage.meet(p, q) for p in lineage.sliced(read["rot"], a)["embed"]
                for q in lineage.sliced(read["embed"], b)["embed"])
            for a, b in ((first, second), (second, first))] == [True, True]


def test_a_top_k_selector_read_from_its_own_scores_is_correlated():
    def body(m, x):
        scores = m.a(x) @ m.b(x).transpose(-1, -2)
        selected = keymask(scores, "topk", count=2, selector=objective(scores.detach()))
        return F.softmax(selected, dim=-1) @ m.packed(x)[..., :m.width]
    (found,) = correlated_operands(_trace(body).graph)[0]
    assert (found.kind, found.sources) == ("keymask", ("a.weight", "b.weight"))


def _model(traced, derivation, **scale):
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    return GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                      Shape(base, traced.ratios({"width": 8, **scale}), {}))


def test_a_correlated_product_derives_exponents_and_rejects_its_constants():
    """x * rms_norm(x): its exponents rest on the stated non-cancellation; its init moment and first-step constants,
    which read the product as one of independent factors, reject naming the shared source."""
    traced = _trace(lambda m, x: x * F.rms_norm(x, (m.width,)))
    derivation = derive_for(traced.graph, ADAM)
    found = correlated_operands(traced.graph)[0]
    assert noncancelling(found) in derivation.stated and derivation.issues == []
    assert noncancelling(found).at == ("mul",)
    assert derivation.forward["mul"] == derivation.forward["inp.weight"]          # a product of Theta(1) factors
    model = _model(traced, derivation)
    message = _correlated("mul", "mul", "inp.weight", "rms_norm", "inp.weight")
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(4)
    assert str(error.value) == message + ": its init moment has no rule for correlated operands"
    with pytest.raises(DerivationError) as error:
        model.unit_op_scales(4)
    assert str(error.value) == message + ": its init moment has no rule for correlated operands"
    with pytest.raises(DerivationError) as error:
        step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    assert str(error.value) == message + ": its first-step constant has no rule for correlated operands"


def _gaussian(f, r: float, kinks=(0.0,)) -> float:
    """E[f(r Z)], Z ~ N(0, 1), by adaptive quadrature split at f's ``kinks`` (independent of the engine's composite
    Gauss-Legendre)."""
    from scipy.integrate import quad
    return quad(lambda z: f(r * z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -12, 12,
                points=[k / r for k in kinks], epsabs=1e-13, epsrel=1e-12, limit=400)[0]


def _gaussian_pair(f, r: float, rho: float, kinks) -> float:
    """E[f(x) f(y)] / E[f(x)^2] for x, y ~ N(0, r^2) of correlation rho, by nested adaptive quadrature split at f's
    ``kinks`` in both variables (independent of the engine's 2-D panel rule)."""
    from scipy.integrate import quad
    c = math.sqrt(1 - rho * rho)

    def density(z):
        return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    def outer(z):
        points = [q for k in kinks for q in [(k / r - rho * z) / c] if -12 < q < 12]
        inner = quad(lambda q: f(r * (rho * z + c * q)) * density(q), -12, 12, points=points or None,
                     epsabs=1e-12, epsrel=1e-12, limit=400)[0]
        return f(r * z) * inner * density(z)
    cross = quad(outer, -12, 12, points=[k / r for k in kinks], epsabs=1e-12, epsrel=1e-12, limit=400)[0]
    return cross / _gaussian(lambda z: f(z) ** 2, r, kinks)


def _measured_rms(model, batch: int = 512, positions: int = POSITIONS, names=None) -> dict[str, list[float]]:
    """The executed module's RMS of every tensor at init (per layer), or of those in ``names``, over a random batch."""
    from tensor_engine.validate import draw_inputs
    model.tape = []
    with torch.no_grad():
        model(torch.randint(0, model.shape.size(model.graph, "vocab"), (batch, positions))
              if "vocab" in model.graph.dims else None, inputs=None if "vocab" in model.graph.dims else
              draw_inputs(model, batch, positions))
    out = {}
    for op, _, _, value in model.tape:
        if names is None or op.output.name in names:
            out.setdefault(op.output.name, []).append(value.double().pow(2).mean().sqrt().item())
    model.tape = None
    return out


def _agrees(errors, tests: int = 1) -> None:
    """The mean of the per-draw relative errors of a mean square is zero within its band."""
    assert abs(np.mean(errors)) <= bands.mean(errors, tests), errors


def _gelu(x: float) -> float:
    return 0.5 * x * (1 + math.erf(x / math.sqrt(2)))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@pytest.mark.parametrize("body, op, f, kinks", [
    (lambda m, x: x + F.gelu(x), "add", lambda z: z + _gelu(z), ()),
    (lambda m, x: torch.tanh(x / 2) * torch.sigmoid(x), "mul", lambda z: math.tanh(z / 2) * _sigmoid(z), ()),
    (lambda m, x: F.relu(x) * F.relu(x), "mul", lambda z: max(z, 0.0) ** 2, (0.0,)),
    (lambda m, x: x * F.relu6(x * 2.5), "mul_1", lambda z: z * min(max(2.5 * z, 0.0), 6.0), (0.0, 2.4)),
], ids=["residual_branch", "two_activations", "relu_squared", "kink_off_the_panel_grid"])
def test_a_scalar_function_of_one_tensor_has_its_gaussian_init_moment(body, op, f, kinks):
    """x + gelu(x), tanh(a / 2) * sigmoid(a), relu(a) * relu(a), a * relu6(2.5 a) (relu6's kink at 6 pulled back
    through the scale to a = 2.4): y = F(z) at each coordinate for one zero-mean z read as Gaussian (`scalar_maps`), so
    its init moment and cross-position correlation are E[F(z)^2] and E[F(x) F(y)] (against independent quadrature, also
    at a correlated z, and the executed module), where it rejected; its first-step constants still reject."""
    traced = _trace(body)
    derivation = derive_for(traced.graph, ADAM)
    torch.manual_seed(0)
    model = _model(traced, derivation).double()
    (found,) = correlated_operands(traced.graph)[0]
    scalar = model.scalar_maps[op]
    assert scalar.source.name == "inp.weight"
    assert scalar.kinks(model.ctx, lambda o: 1.0) == pytest.approx(kinks, rel=1e-15, abs=0)
    predicted = model.predicted_rms(8, with_rho=True)
    (r, rho_z), ((rms, rho),) = predicted["inp.weight"][0], predicted[op]
    assert rho_z == pytest.approx(1 / VOCAB, rel=1e-12)            # two positions hold one token
    assert rms == pytest.approx(math.sqrt(_gaussian(lambda z: f(z) ** 2, r, kinks + (0.0,))), rel=1e-12)
    assert rho == pytest.approx(_gaussian_pair(f, r, rho_z, kinks + (0.0,)), rel=1e-5)
    rms_0, rho_0 = scalar.moments((r, 0.0), model.ctx, lambda o: 1.0)
    assert rms_0 == rms and rho_0 == pytest.approx(_gaussian(f, r, kinks + (0.0,)) ** 2 / rms ** 2, rel=1e-10)
    # a correlated z: the 2-D panel rule, whose error for a kink is that of act_corr (up to 3e-6 for relu at r ~ 1)
    rms_c, rho_c = scalar.moments((1.3, 0.4), model.ctx, lambda o: 1.0)
    assert rms_c == pytest.approx(math.sqrt(_gaussian(lambda z: f(z) ** 2, 1.3, kinks + (0.0,))), rel=1e-12)
    assert rho_c == pytest.approx(_gaussian_pair(f, 1.3, 0.4, kinks + (0.0,)), rel=1e-5)
    measured = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        measured.append((_measured_rms(_model(traced, derivation).double())[op][0] / rms) ** 2 - 1)
    _agrees(measured)
    with pytest.raises(DerivationError) as error:
        step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    assert str(error.value) == str(found) + ": its first-step constant has no rule for correlated operands"


def test_a_scalar_function_s_init_moment_reads_the_unit_scaled_activation_inside_it():
    """Under unit scaling gelu is divided by its init RMS, so x + gelu(x) is x + gelu(x) / rms: the executed one."""
    traced = _trace(lambda m, x: x + F.gelu(x))
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}

    def drawn(seed):
        torch.manual_seed(seed)
        return GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                          Shape(base, traced.ratios({"width": 8}), {}), unit=True, seq_len=8).double()

    model = drawn(0)
    gelu = model.graph.tensors["gelu"].producer
    scale = model.op_scale[(gelu, 0)]
    r = model.predicted_rms(8)["inp.weight"][0]
    assert scale == pytest.approx(1 / math.sqrt(_gaussian(lambda z: _gelu(z) ** 2, r)), rel=1e-12)
    predicted = model.predicted_rms(8)["add"][0]
    assert predicted == pytest.approx(math.sqrt(_gaussian(lambda z: (z + scale * _gelu(z)) ** 2, r)), rel=1e-12)
    measured = [_measured_rms(drawn(seed)) for seed in range(SEEDS)]
    _agrees([m["gelu"][0] ** 2 - 1 for m in measured], tests=2)
    _agrees([(m["add"][0] / predicted) ** 2 - 1 for m in measured], tests=2)


def _relu_squared_transformer():
    """`completep_transformer` without its ALiBi table and biases: a pre-norm stream whose MLP is W_down relu(u)^2, as
    mul(act, act)."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, d_ff = g.dim("heads", width=1), g.dim("head_dim"), g.dim("d_ff", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = g.norm(h, "ln_attn", kind="layer")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{name}") for name in "qkv")
    o = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=Mono.of(width=-1)), "probs"), v, "attn")
    h = g.residual(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    u = g.act(g.linear(g.norm(h, "ln_mlp", kind="layer"), d_ff, "W_up"), "relu", name="act")
    h = g.residual(h, g.linear(g.mul(u, u, "act_squared"), d, "W_down"), "res_mlp")
    g.loss(g.linear(g.norm(h, "ln_f", kind="layer"), vocab, "unembed"))
    return g


def _relu_squared_model(graph, derivation):
    return GraphModel(graph, derivation, parameterize(derivation, ADAM),
                      Shape({"vocab": 64, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256},
                            {"width": 1.0, "depth": 1.0}, {"stream": 2})).double()


def test_relu_squared_as_a_product_has_the_exact_init_moment():
    """mul(relu(u), relu(u)) is relu(u)^2: E[relu(z)^4] = 3/2 r^4 for z ~ N(0, r^2) (claims.MUL_FORWARD's E[u^2]^2 would
    give 1/4 r^4), per layer, as executed (its first-step rejection is tested on a traced relu(a) * relu(a))."""
    graph = _relu_squared_transformer()
    (found,) = correlated_operands(graph)[0]
    assert str(found) == _correlated("act_squared", "mul", "act", "act", "W_up")
    derivation = derive_for(graph, ADAM)
    torch.manual_seed(0)
    model = _relu_squared_model(graph, derivation)
    assert model.scalar_maps["act_squared"].source.name == "W_up"
    predicted = model.predicted_rms(8)
    for z, rms in zip(predicted["W_up"], predicted["act_squared"]):
        assert rms == pytest.approx(math.sqrt(1.5) * z ** 2, rel=1e-12)
    errors = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        measured = _measured_rms(_relu_squared_model(graph, derivation))["act_squared"]
        errors.append([(m / rms) ** 2 - 1 for m, rms in zip(measured, predicted["act_squared"])])
    for layer_errors in zip(*errors):
        _agrees(layer_errors, tests=len(predicted["act_squared"]))


@pytest.mark.parametrize("build", [
    lambda: _trace(lambda m, x: m.a(x) * m.b(x), _tie),
    lambda: _trace(lambda m, x: x + _swap_first_quarters(x)),
    lambda: _trace_inputs(lambda m, x, y: x + F.gelu(x)),
], ids=["tied_matrix", "permuted_coordinates", "graph_input"])
def test_operands_sharing_a_source_not_as_a_scalar_function_of_a_zero_mean_tensor_still_reject(build):
    """W x * W x (two uses of a tied matrix: no single tensor both are functions of), x + swap_quarters(x) (a function
    of other coordinates), a graph input plus its gelu (no Gaussian law is assumed for data): the init moment
    rejects."""
    traced = build()
    (found,) = correlated_operands(traced.graph)[0]
    model = _model(traced, derive_for(traced.graph, ADAM))
    assert model.scalar_maps == {}
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(4)
    assert str(error.value) == str(found) + ": its init moment has no rule for correlated operands"


def test_a_kink_whose_input_is_not_affine_in_the_tensor_rejects():
    """z + relu(1 - K (z - A)^2), K = 1e6: relu's kinks sit 1e-3 apart around A, where its input is a product of z (no
    affine pull-back): it rejects; the kink-free (z - A) * (z - A) before it is read under z's Gaussian law
    (E[(z - A)^4], 3 r^4 + 6 r^2 A^2 + A^4)."""
    traced = _trace(lambda m, x: x + F.relu((x + -0.3025) * (x + -0.3025) * -1e6 + 1))
    found = {c.op: c for c in correlated_operands(traced.graph)[0]}
    model = _model(traced, derive_for(traced.graph, ADAM))
    assert set(found) == {"mul", "add_3"} and set(model.scalar_maps) == {"mul"}
    rms, _ = model.scalar_maps["mul"].moments((1.0, 0.0), model.ctx, lambda o: 1.0)
    assert rms == pytest.approx(math.sqrt(3 + 6 * 0.3025 ** 2 + 0.3025 ** 4), rel=1e-12)
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(4)
    assert str(error.value) == str(found["add_3"]) + ": its init moment has no rule for correlated operands"


def test_a_sum_of_attends_sharing_their_weights_keeps_its_moment_and_rejects_its_first_step():
    """Two attends of one softmax over independent values: dependent (one weight matrix scales both) but with a
    vanishing cross moment (odd in either value projection), so the sum's init moment, a sum of second moments, holds;
    its first-step kurtosis and use mixing read the summands as independent (`step_constants.sum_kurtosis`,
    `mix_uses`), so its first-step constants reject."""
    from tensor_engine.graph import Graph
    from tensor_engine.validate import draw_inputs
    g = Graph()
    width, head, classes = g.dim("width", width=1), g.dim("head", width=1), g.dim("classes")
    x = g.linear(g.input("x", g.dim("vocab"), encoding="one_hot"), width, "emb")
    q, k, v = (g.linear(x, head, name) for name in ("W_q", "W_k", "W_v"))
    probs = g.softmax(g.contract(q, k, over=head, name="scores"), "probs", mask="causal")
    dense = g.linear(g.input("y", width, encoding="dense"), head, "W_v2")
    g.loss(g.linear(g.add(g.attend(probs, v, "attended"), g.attend(probs, dense, "attended2"), "sum"), classes,
                    "W_out"), CROSS_ENTROPY)
    (found,) = correlated_operands(g)[0]
    assert str(found) == _correlated("sum", "add", "attended", "attended2", "W_k", "W_q") and found.uncorrelated
    derivation = derive_for(g, ADAM)
    errors = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                           Shape({"width": 16, "head": 16, "classes": 4, "vocab": 64}, {"width": 8.0}, {})).double()
        model.tape = []
        with torch.no_grad():
            model(None, inputs=draw_inputs(model, 256, 8))
        ms = {op.output.name: out.double().pow(2).mean().item() for op, _, _, out in model.tape}
        errors.append(ms["sum"] / (ms["attended"] + ms["attended2"]) - 1)
    _agrees(errors)     # no cross moment
    predicted = model.predicted_rms(8, batch=256)
    assert predicted["sum"][0] ** 2 == pytest.approx(predicted["attended"][0] ** 2 + predicted["attended2"][0] ** 2)
    with pytest.raises(DerivationError) as error:
        step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    assert str(error.value) == str(found) + ": its first-step constant has no rule for correlated operands"


@pytest.mark.parametrize("body", [
    lambda m, x: F.scaled_dot_product_attention(m.a(x), m.a(x), m.b(x)),
    lambda m, x: F.scaled_dot_product_attention(*(2 * [m.a(x)]), m.b(x)),
], ids=["tied_projection", "one_operand"])
def test_a_coherent_contraction_derives_its_exponents_and_rejects_its_constants(body):
    """Queries and keys from one projection's rows: the score sums coherently (LLN), which the derivation reads
    (`init_coherence`) but the contraction's CLT moment does not; no non-cancellation is stated for it."""
    traced = _trace(body)
    derivation = derive_for(traced.graph, ADAM)
    (found,) = correlated_operands(traced.graph)[0]
    assert found.derived and str(found).startswith("scaled_dot_product_attention_scores: contract reads its sum as a "
                                                   "CLT sum, but it is coherent at init")
    assert not any(s.name == NONCANCELLING.name for s in derivation.stated)
    with pytest.raises(DerivationError, match=r"^scaled_dot_product_attention_scores: .* init moment has no rule"):
        _model(traced, derivation).predicted_rms(4)


def test_a_branch_reading_the_multi_stream_without_a_fresh_weight_is_correlated():
    """hyper_residual's stream and branch, and mix over stream copies (the entries along the summed streams of
    `expand`'s copies are one source entry)."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "stream",
                 depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)
    A = g.act(g.linear(xh, (n,), "W_pre"), "sigmoid", name="A")
    C = g.act(g.linear(xh, (n,), "W_post"), "sigmoid", name="C")
    B = g.sinkhorn(g.linear(xh, (n, n), "W_res"), n, n, "B")
    X = g.hyper_residual(X, B, C, g.act(g.norm(g.mix(A, X, n, "read"), "ln"), "tanh", name="act"), "res")
    g.loss(g.linear(g.norm(g.mix(A, X, n, "collapse"), "ln_f"), vocab, "head"))
    found = {c.op: str(c) for c in correlated_operands(g)[0]}
    assert found["res"] == _correlated("res", "hyper_residual", "stream", "act", "embed")
    assert found["read"] == ("read: mix reads the entries of stream along n as uncorrelated at init, but they read "
                             "'embed' at more than one coordinate along it")


def test_a_depth_push_of_an_entry_built_from_its_stack_s_start_is_correlated():
    """A push adds its entry to the stack's state as a residual adds its branch (`depth_push`): an entry built from the
    stack's start reads it at the same coordinates."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    d, vocab = g.dim("d", width=1), g.dim("vocab")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    stack = g.depth_push(g.depth_stack(x, "stack", depth=Mono.of(depth=1)), g.act(x, "tanh", name="act"), "push")
    g.loss(g.linear(g.depth_read(stack, "read"), vocab, "head"))
    (found,) = correlated_operands(g)[0]
    assert str(found) == _correlated("push", "depth_push", "stack", "act", "embed") and not found.uncorrelated


def _block_stack(tied: bool = False, shared: bool = False):
    """A pre-norm MLP stream (`prenorm_mlp_stack`'s block); ``tied``: its weights shared over depth; ``shared``: each
    layer's branch also adds a tensor computed once before the stream."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("d_ff", width=1)
    c = g.act(g.linear(g.input("cond", vocab), d, "W_c"), "tanh", name="c")
    h = g.stream(g.linear(g.input("tokens", vocab), d, "W_e"), "stream", depth=Mono.of(depth=1))
    b = g.linear(g.act(g.linear(g.norm(h, "ln"), d_ff, "W_a"), "relu", name="act"), d, "W_b")
    h = g.residual(h, g.add(b, c, "branch") if shared else b, "res")
    g.loss(g.add(g.linear(g.norm(h, "ln_f"), vocab, "head"), g.linear(c, vocab, "cond_head"), "logits"))
    if tied:
        g.tie_depth("W_a", "W_b")
    return g


def test_the_stream_carries_what_the_other_layers_write():
    """Each layer's own weights are sources of their own, so an untied stack finds nothing; a depth-tied weight or a
    tensor computed before the stream is one source across layers."""
    assert correlated_operands(_block_stack())[0] == []
    assert [str(c) for c in correlated_operands(_block_stack(tied=True))[0]] == [
        _correlated("res", "residual", "stream", "W_b", "W_b")]
    assert [str(c) for c in correlated_operands(_block_stack(shared=True))[0]] == [
        _correlated("res", "residual", "stream", "branch", "W_c")]


def test_a_depth_tied_stream_carries_the_tied_weights_parity():
    """The other layers' writes through the tied W_b make the stream mixed in W_b: the residual pair is correlated (not
    odd in W_b), so its moment and unit-scaling constants reject."""
    g = _block_stack(tied=True)
    (found,) = correlated_operands(g)[0]
    assert not found.uncorrelated
    derivation = derive_for(g, ADAM)
    base, ratios = {"vocab": 16, "d": 32, "d_ff": 64}, {"width": 1.0, "depth": 1.0}
    message = str(found) + ": its init moment has no rule for correlated operands"
    for unit in (False, True):
        with pytest.raises(DerivationError) as error:
            GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(base, ratios, {"stream": 4}), unit=unit,
                       seq_len=4).predicted_rms(4)
        assert str(error.value) == message


def _readout(tied):
    """A stream read out by W_r to a fixed size k and written back through its transpose."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d", width=1), g.dim("k")
    h = g.stream(g.linear(g.input("tokens", vocab), d, "W_e"), "stream", depth=Mono.of(depth=1))
    z = g.act(g.linear(h, k, "W_r"), "tanh", name="z")
    g.loss(g.linear(g.norm(g.residual(h, g.linear(z, d, "W_w", shared="W_r"), "res"), "ln_f"), vocab, "head"))
    if tied:
        g.tie_depth("W_r")
    return g


def test_a_fixed_side_matrix_after_its_transpose_carries_what_was_fed_to_it():
    """W_r^T tanh(W_r h) is correlated with h at O(k / n)^1/2 (13% in z's, 6% in res's moment at n = 1024, k = 8):
    the write reads the stream's sources, the residual pair is correlated and its constants reject."""
    g = _readout(False)
    (found,) = correlated_operands(g)[0]
    assert str(found) == _correlated("res", "residual", "stream", "W_w", "W_e") and not found.uncorrelated
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape({"vocab": 32, "d": 64, "k": 8}, {"width": 1.0, "depth": 1.0}, {"stream": 4}))
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(2)
    assert str(error.value) == str(found) + ": its init moment has no rule for correlated operands"


def test_a_tied_readout_of_the_stream_written_back_through_its_transpose_is_coherent():
    """The stream holds the tied W_r's transpose writes, so W_r's sum over it is coherent (LLN): z is Theta(1)."""
    from tensor_engine.exponents import Mono
    coherence = {tied: {c.op: c.coherent == c.over for c in provenance.init_coherence(_readout(tied))}
                 for tied in (False, True)}
    assert coherence == {False: {"W_r": False, "head": False}, True: {"W_r": True, "head": False}}
    assert derive_for(_readout(True), ADAM).forward["z"] == Mono()


def test_a_weight_shared_with_an_op_outside_the_block_is_one_source_across_layers():
    """Every layer's branch adds W_s applied to a tensor computed before the stream: the other layers' writes of it are
    the same source as this layer's."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    c = g.linear(g.linear(g.input("cond", vocab), d, "E_c"), d, "W_s")
    h = g.stream(g.linear(g.input("tokens", vocab), d, "W_e"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.add(g.linear(g.norm(h, "ln"), d, "W_branch", shared="W_s"), c, "branch"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    assert [str(c) for c in correlated_operands(g)[0]] == [_correlated("res", "residual", "stream", "branch", "W_s")]


def _rolled_stream(width: int = 16, halves: bool = False):
    """A block rolling the stream's features by one: its writes reach every coordinate after ``width`` layers.
    ``halves``: the final norm's halves also contract (a CLT sum `apart` decides)."""
    from fractions import Fraction
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1, base_size=width)
    head, tail = g.dim("head", width=1, base_size=1), g.dim("tail", width=1, base_size=width - 1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "W_e"), "stream", depth=Mono.of(depth=1))
    hn = g.norm(h, "ln", gain=False)
    one = Fraction(1, width)
    rolled = g.concat([g.slice(hn, (tail,), "rest", select={0: (one, Fraction(1))}),
                       g.slice(hn, (head,), "first", select={0: (Fraction(0), one)})], (d,), "rolled")
    h = g.residual(h, g.mul(g.act(rolled, "tanh", name="t"), g.linear(hn, d, "W_g"), "branch"), "res")
    hf = g.norm(h, "ln_f", gain=False)
    g.loss(g.linear(hf, vocab, "head_out"))
    if halves:
        half = g.dim("half", width=1, base_size=width // 2)
        x1 = g.slice(hf, (half,), "x1", select={0: (Fraction(0), Fraction(1, 2))})
        x2 = g.slice(hf, (half,), "x2", select={0: (Fraction(1, 2), Fraction(1))})
        g.loss(g.softmax(g.contract(x1, x2, (half,), "scores", scale=None), "probs"))
    return g


def test_a_rolled_stream_s_branch_reads_the_stream():
    """The roll's writes reach every coordinate: the stream and the branch read W_e at one coordinate (its 16 features
    take more sweeps than the budget: the branch's gate, whose input reads the unsettled W_e, is refused too)."""
    found, stated = correlated_operands(_rolled_stream())
    unsettled = "they read 'W_e', which do not settle within 16 sweeps"
    assert [str(c) for c in found] == [f"branch: mul reads t and W_g as independent at init, but {unsettled}",
                                       _correlated("res", "residual", "stream", "branch", "W_e")]
    assert stated == (noncancelling(found),)


def test_a_stream_still_changing_at_the_sweep_budget_only_refuses(monkeypatch):
    """At width 64 the roll would need 127 sweeps: after SWEEP_BUDGET (one sweep more to read what it wrote) the
    still-changing source is undetermined, read as meeting every entry (constants reject, once swept); a sum of
    operands' products reading it refuses."""
    from tensor_engine.errors import DerivationError
    sweeps = []
    original = provenance._sweep

    def counted(*args):
        sweeps.append(1)
        return original(*args)
    monkeypatch.setattr(provenance, "_sweep", counted)
    graph = _rolled_stream(64)
    with provenance.memoized({}):
        found, _ = correlated_operands(graph)
        assert provenance.init_provenance(graph).unsettled == {"stream": ["W_e"]}
    assert len(sweeps) == provenance.SWEEP_BUDGET + 1
    assert {c.op: c.uncorrelated for c in found} == {"branch": False, "res": False}
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"vocab": 16, "d": 64, "head": 1, "tail": 63}, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    with pytest.raises(DerivationError, match=r"^branch: mul .* init moment has no rule"):
        model.predicted_rms(2)
    halves = _rolled_stream(64, halves=True)
    message = r"^lineage of stream stream does not settle within 16 sweeps: sources W_e undetermined, which scores's"
    with provenance.memoized({}):
        sweeps.clear()
        for _ in range(2):
            with pytest.raises(DerivationError, match=message):
                provenance.init_provenance(halves)
    assert len(sweeps) == provenance.SWEEP_BUDGET + 1          # the refusal reads the cached sweep


def test_a_parity_still_changing_at_the_sweep_budget_refuses_the_derivation(monkeypatch):
    """Every coherence verdict reads parities, so none may be left changing at the budget (one stream's settle within
    two sweeps; chained streams may take more, which the refusal guards)."""
    from tensor_engine.errors import DerivationError
    monkeypatch.setattr(provenance, "SWEEP_BUDGET", 1)
    monkeypatch.setattr(provenance, "_changed", lambda before, after: {"W_e"})
    with pytest.raises(DerivationError, match=r"^init parities of W_e do not settle within 1 sweeps"):
        provenance.init_provenance(_rolled_stream(16))


def _quarter_stream(width: int, step: int, read):
    """A stream started by W_e in its first quarter only (zero elsewhere), rolled by ``step`` features per layer;
    ``read(g, quarter)`` reads the final norm's quarters (``quarter(i)``: the i-th, from 1), which W_e reaches after
    many layers."""
    from fractions import Fraction
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1, base_size=width)
    q, rest_q = g.dim("q", width=1, base_size=width // 4), g.dim("zq", width=1, base_size=3 * width // 4)
    h0 = g.linear(g.input("tokens", vocab), d, "W_e")
    start = g.concat([g.slice(h0, (q,), "a", select={0: (Fraction(0), Fraction(1, 4))}),
                      g.zero(g.slice(h0, (rest_q,), "zs", select={0: (Fraction(1, 4), Fraction(1))}), "z")], (d,),
                     "start")
    h = g.stream(start, "stream", depth=Mono.of(depth=1))
    hn = g.norm(h, "ln", gain=False)
    last, rest = g.dim("last", width=1, base_size=step), g.dim("rest", width=1, base_size=width - step)
    cut = Fraction(width - step, width)
    rolled = g.concat([g.slice(hn, (last,), "lastf", select={0: (cut, Fraction(1))}),
                       g.slice(hn, (rest,), "restf", select={0: (Fraction(0), cut)})], (d,), "rolled")
    hf = g.norm(g.residual(h, g.act(rolled, "tanh", name="t"), "res"), "ln_f", gain=False)
    g.loss(g.linear(hf, vocab, "head_out"))
    read(g, lambda i: g.slice(hf, (q,), f"x{i}", select={0: (Fraction(i - 1, 4), Fraction(i, 4))}))
    return g


def test_a_source_reaching_one_operand_within_the_budget_is_undetermined_for_both():
    """W_e's lineage reaches the last quarter only after the budget, its parity at once: the product of the quarters
    is found (constants reject) whichever its lineage has reached."""
    graph = _quarter_stream(128, 1, lambda g, quarter: g.loss(g.mul(quarter(1), quarter(4), "prod"), CROSS_ENTROPY))
    with provenance.memoized({}):
        found = {c.op: c for c in correlated_operands(graph)[0]}
        assert set(provenance.init_provenance(graph).lineage["x4"]) == set()     # W_e not reached by lineage
    assert str(found["prod"]) == ("prod: mul reads x1 and x4 as independent at init, but they read 'W_e', which do not "
                                  "settle within 16 sweeps") and not found["prod"].uncorrelated


def test_a_contraction_s_coherent_verdict_through_an_unsettled_source_refuses():
    """The quarters' contraction reads W_e coherent at the budget and a CLT sum once W_e's rows settle apart: any
    verdict through it refuses."""
    from tensor_engine.errors import DerivationError
    def read(g, quarter):
        x1 = quarter(1)
        g.loss(g.softmax(g.contract(x1, quarter(4), (x1.dims[0],), "scores", scale=None), "probs"))
    graph = _quarter_stream(132, 2, read)
    with pytest.raises(DerivationError, match=r"^lineage of stream stream does not settle within 16 sweeps: sources W_e "
                                              r"undetermined, which scores's coherence may read$"):
        provenance.init_provenance(graph)


def test_a_lineage_fed_through_a_transposed_use_is_undetermined_off_the_stream():
    """A W^T use reads what was fed to W's other orientation, here the stream (unsettled W_e), though its own input is
    not the stream's descendant: the quarters' contraction of its output refuses."""
    from fractions import Fraction
    from tensor_engine.errors import DerivationError

    def read(g, quarter):
        hf = g.tensors["ln_f"]
        x = g.linear(g.linear(g.input("other", g.dims["vocab"]), hf.dims[0], "W_o"), hf.dims[0], "Wz")
        g.loss(g.linear(hf, hf.dims[0], "u", shared="Wz"), CROSS_ENTROPY)
        y = g.linear(x, hf.dims[0], "y", shared="Wz", parameter_transpose=True)
        q = quarter(1).dims[0]
        y1, y4 = (g.slice(y, (q,), f"y{i}", select={0: (Fraction(i - 1, 4), Fraction(i, 4))}) for i in (1, 4))
        g.loss(g.softmax(g.contract(y1, y4, (q,), "scores", scale=None), "probs"))
    graph = _quarter_stream(132, 2, read)
    with pytest.raises(DerivationError, match=r"^lineage of stream stream does not settle within 16 sweeps: sources W_e "
                                              r"undetermined, which scores's coherence may read$"):
        provenance.init_provenance(graph)


def test_an_even_product_of_a_stream_reading_an_unsettled_source_is_undetermined():
    """Squaring a quarter drops W_e's parity and its lineage has not arrived at the budget: the squares' product still
    reads W_e through the stream (found, constants reject), as it does once W_e reaches both quarters."""
    def read(g, quarter):
        x3, x4 = quarter(3), quarter(4)
        g.loss(g.mul(g.mul(x3, x3, "x3sq"), g.mul(x4, x4, "x4sq"), "prod"), CROSS_ENTROPY)
    graph = _quarter_stream(128, 1, read)
    with provenance.memoized({}):
        found = {c.op: c for c in correlated_operands(graph)[0]}
        prov = provenance.init_provenance(graph)
        assert (prov.parity["x3sq"], set(prov.lineage["x3sq"]), set(prov.lineage["x4sq"])) == ({}, set(), set())
    assert str(found["prod"]) == ("prod: mul reads x3sq and x4sq as independent at init, but they read 'W_e', which do "
                                  "not settle within 16 sweeps") and not found["prod"].uncorrelated


def test_halves_a_block_never_mixes_contract_as_a_clt_sum():
    """A block rotating only the stream's first half (by 1/16 of d): W_e's entries grow for 7 sweeps and settle, the
    second half never reads first-half rows, so the halves of the final norm contract as a CLT sum (n^-1/2; measured
    rms(x1 . x2) / sqrt(n) ~ 0.5 for n = 256 .. 16384) and their product is no correlated pair."""
    from fractions import Fraction
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, half = g.dim("vocab"), g.dim("d", width=1, base_size=16), g.dim("half", width=1, base_size=8)
    a, b = g.dim("a", width=1, base_size=1), g.dim("b", width=1, base_size=7)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "W_e"), "stream", depth=Mono.of(depth=1))
    hn = g.norm(h, "ln", gain=False)
    first = g.slice(hn, (half,), "first", select={0: (Fraction(0), Fraction(1, 2))})
    second = g.slice(hn, (half,), "second", select={0: (Fraction(1, 2), Fraction(1))})
    rot = g.concat([g.slice(first, (b,), "fb", select={0: (Fraction(1, 8), Fraction(1))}),
                    g.slice(first, (a,), "fa", select={0: (Fraction(0), Fraction(1, 8))})], (half,), "rot")
    h = g.residual(h, g.act(g.concat([rot, second], (d,), "rolled"), "tanh", name="t"), "res")
    hf = g.norm(h, "ln_f", gain=False)
    x1 = g.slice(hf, (half,), "x1", select={0: (Fraction(0), Fraction(1, 2))})
    x2 = g.slice(hf, (half,), "x2", select={0: (Fraction(1, 2), Fraction(1))})
    g.loss(g.softmax(g.contract(x1, x2, (half,), "scores", scale=None), "probs"))
    g.loss(g.linear(g.mul(x1, x2, "pair"), vocab, "head"))
    g.freeze("W_e")
    (scores,) = [c for c in provenance.init_coherence(g) if c.kind == "contract"]
    assert not scores.coherent
    assert "pair" not in {c.op for c in correlated_operands(g)[0]}
    assert derive_for(g, ADAM).factors["scores"] == Mono.of(width="-1/2")


def test_disjoint_rows_of_a_tied_projection_contract_as_a_clt_sum():
    """q and k: disjoint row halves of the depth-tied W_p over the normalised stream, q + ln contracted with k:
    flipping W_p's second-half rows negates k and leaves q + ln, so the score is a CLT sum (n^-1/2), as measured
    (10.3, 4.2, 1.9 at n = 64, 256, 1024)."""
    from fractions import Fraction
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, d2 = g.dim("vocab"), g.dim("d", width=1), g.dim("d2", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "W_e"), "stream", depth=Mono.of(depth=1))
    hn = g.norm(h, "ln", gain=False)
    p = g.linear(hn, d2, "W_p")
    q = g.slice(p, (d,), "q", select={0: (Fraction(0), Fraction(1, 2))})
    k = g.slice(p, (d,), "k", select={0: (Fraction(1, 2), Fraction(1))})
    g.contract(g.add(q, hn, "qq"), k, (d,), "scores")
    g.loss(g.linear(g.norm(g.residual(h, g.act(q, "tanh", name="w"), "res"), "ln_f"), vocab, "head"))
    g.loss(g.softmax(g.tensors["scores"], "probs"))
    g.tie_depth("W_p")
    (scores,) = [c for c in provenance.init_coherence(g) if c.kind == "contract"]
    assert not scores.coherent
    assert derive_for(g, ADAM).forward["scores"] == Mono.of(width="-1/2")


def test_a_pretrained_sign_flip_does_not_make_a_contraction_a_clt_sum():
    """a(x^2) . b(x^2): odd under a and b, symmetries of a random init but not of pretrained weights' law."""
    def scores(**options):
        def frozen(m):
            m.a.weight.requires_grad_(False)
            m.b.weight.requires_grad_(False)
        graph = _trace(lambda m, x: F.scaled_dot_product_attention(m.a(x * x), m.b(x * x), m.b(x)), frozen,
                       **options).graph
        (contraction,) = [c for c in provenance.init_coherence(graph) if c.kind == "contract"]
        return contraction.coherent == contraction.over, contraction.reason
    assert not scores()[0]
    assert scores(pretrained=True) == (True, "operands read pretrained a.weight, pretrained b.weight")


def test_a_stack_every_layer_writes_through_tied_weights_carries_the_tied_weights():
    """With the block's weights tied over depth every layer writes one source into the stack: the push's pair (the
    state and the new entry) reads it at the same coordinates, and the derivation reads the L entries as one vector,
    a coherent sum within the start (untied: a CLT sum, `depth_push.UNCORRELATED`); a read is the state over n
    either way."""
    from tensor_engine import primitives
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    from tensor_engine.primitives.depth_push import UNCORRELATED
    g = Graph()
    vocab, d, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("d_ff", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=Mono.of(depth=1))
    m = g.norm(g.depth_read(stack, "read0"), "ln0")
    stack = g.depth_push(stack, g.linear(g.act(g.linear(m, d_ff, "W_up"), "gelu", name="act"), d, "W_down"), "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out"), "ln_f"), vocab, "unembed"))
    assert correlated_operands(g)[0] == []
    untied = derive_for(g, ADAM)
    g.tie_depth("W_up", "W_down", "ln0", "read0")
    assert [str(c) for c in correlated_operands(g)[0]] == [_correlated("push", "depth_push", "stack", "W_down", "W_down")]
    tied = derive_for(g, ADAM)
    assert (untied.assumptions.depth_tied, tied.assumptions.depth_tied) == ((), ("push",))
    assert (UNCORRELATED in untied.stated, UNCORRELATED in tied.stated) == (True, False)
    push = g.tensors["push"].producer
    for d, summed in ((untied, Mono.of(depth="1/2")), (tied, Mono.of(depth=1))):       # the L entries: CLT, coherent
        assert primitives.of(push).depth_share(push, d).init == d.forward["W_down"] + summed
    assert untied.forward["read0"] == tied.forward["read0"]


def test_a_pretrained_source_does_not_make_a_pair_uncorrelated():
    """u + u * u with u = a(x * x): their product u^3 is odd in a only, which is no symmetry of a pretrained weight's
    law."""
    def found(*setup, **options):
        def body(m, x):
            u = m.a(x * x)
            return u + u * u
        found, stated = correlated_operands(_trace(body, *setup, **options).graph)
        (record,) = [c for c in found if c.kind == "add"]
        return record, stated
    fresh, _ = found(_frozen)
    pretrained, stated = found(_frozen, pretrained=True)
    assert fresh.uncorrelated and not pretrained.uncorrelated and PRETRAINED_SOURCES in stated


def test_queries_and_keys_of_one_projection_over_a_fixed_head_dim_are_correlated():
    """Over a fixed head dim the score is no width-limit sum: its CLT moment reads q and k as independent."""
    def heads(t):
        return t.view(*t.shape[:-1], -1, 4).transpose(-3, -2)

    def body(m, x):
        q = heads(m.a(x))
        return F.scaled_dot_product_attention(q, q, heads(m.b(x))).transpose(-3, -2).flatten(-2)
    traced = _trace(body)
    (found,) = correlated_operands(traced.graph)[0]
    assert str(found).startswith("scaled_dot_product_attention_scores: contract reads ") and not found.derived
    with pytest.raises(DerivationError, match=r"^scaled_dot_product_attention_scores: .* init moment"):
        _model(traced, derive_for(traced.graph, ADAM)).predicted_rms(4)


def test_an_average_of_correlated_operands_over_a_growing_count_is_coherent():
    """Values = keys over a growing number of positions: the average is read coherent (`COHERENT_AVERAGE`), its init
    moment refuses; over a fixed number of keys it is kept under the stated non-cancellation."""
    from tensor_engine.provenance import COHERENT_AVERAGE

    class Shared(nn.Module):
        def __init__(self, width, length):
            super().__init__()
            self.length = length
            self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            k = self.b(x)
            return self.out(F.scaled_dot_product_attention(self.a(x), k, k))

    def traced(lengths):
        return trace(Shared, lambda m: (torch.randn(2, 4 * m.length, m.a.in_features),), None, {"x": "BTF"},
                     axes={"width": (8, 16), "length": lengths}, objective=CROSS_ENTROPY)
    growing = traced((1, 2))
    derivation = derive_for(growing.graph, ADAM)
    assert coherent_average_names(derivation.assumptions) == ("scaled_dot_product_attention",)
    assert [s.name for s in derivation.stated].count(COHERENT_AVERAGE.name) == 1
    (record,) = [c for c in correlated_operands(growing.graph)[0] if c.op == "scaled_dot_product_attention"]
    assert str(record) == (_correlated("scaled_dot_product_attention", "attend", "scaled_dot_product_attention_probs",
                                       "b.weight", "b.weight") + _coherent("length"))
    with pytest.raises(DerivationError, match=r"^scaled_dot_product_attention: .*: its init moment has no rule"):
        _model(growing, derivation, length=1).predicted_rms(4)
    found = correlated_operands(traced((1, 1)).graph)[0]
    assert noncancelling(found) in derive_for(traced((1, 1)).graph, ADAM).stated


def test_completep_s_squared_relu_derives_exponents_and_reads_its_init_moment_as_relu_z_squared():
    """The zoo's ReLU^2 is mul(u, u), which claims.MUL_FORWARD does not cover (E[u^4] is not E[u^2]^2): its exponents
    derive under the stated non-cancellation, its init moment is relu(z)^2's for its pre-activation z, sqrt(3/2) r^2
    (`scalar_maps`; the walk stops earlier, at the ALiBi table, which is not executed)."""
    from tensor_engine.model_zoo.models import completep_transformer
    graph = completep_transformer()
    found, stated = correlated_operands(graph)
    assert [str(c) for c in found] == [_correlated("act_squared", "mul", "act", "act", "W_up", "b_up")]
    assert stated == (noncancelling(found), GAUSSIAN_SOURCE)
    derivation = derive_for(graph, ADAM)
    assert noncancelling(found) in derivation.stated
    assert derivation.forward["act_squared"] == derivation.forward["act"] * 2
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    assert model.correlated == {"act_squared": [found[0]]}
    scalar = model.scalar_maps["act_squared"]
    assert scalar.source.name == "b_up" and [op.output.name for op in scalar.ops] == ["act", "act_squared"]
    rms, rho = scalar.moments((0.8, 0.0), model.ctx, lambda o: 1.0)
    assert rms == pytest.approx(math.sqrt(1.5) * 0.8 ** 2, rel=1e-12) and rho == pytest.approx(1 / 6, rel=1e-12)


def test_a_packed_projection_s_query_and_key_rows_contract_as_a_clt_sum():
    """q and k from distinct rows of one matrix: E[q_i k_i] = 0 (odd under flipping q's rows); one projection's rows
    for both: coherent. A pretrained matrix's rows are not independent: never apart."""
    def contraction(body, *setup, **options):
        graph = _trace(lambda m, x: F.scaled_dot_product_attention(*body(m, x), m.b(x)), *setup, **options).graph
        (scores,) = [c for c in provenance.init_coherence(graph) if c.kind == "contract"]
        return scores
    packed = contraction(lambda m, x: m.packed(x).chunk(2, -1))
    assert not packed.coherent and "other entries of packed.weight" in packed.reason
    same = contraction(lambda m, x: (m.a(x), m.a(x)))
    assert same.coherent == same.over
    frozen_packed = contraction(lambda m, x: m.packed(x).chunk(2, -1), _frozen_packed, pretrained=True)
    assert frozen_packed.coherent == frozen_packed.over and frozen_packed.reason == "operands share inp.weight, pretrained packed.weight"


def test_model_zoo_reads_correlated_operands_where_its_structure_has_them():
    """CompleteP's ReLU^2; the tied head on a stream holding its own columns (coherent); the depth-tied stacks'
    branches, which the stream already carries; the attentions' weights and values of one token input; the multi-stream
    graphs' reads and mixings over copied streams; the roundtrips' two maps of one W^T c, which share c's norm (a fixed
    code), and the tied one's W on W^T c (coherent). Every other shipped graph and torch model: nothing found; RoPE's
    rotated q, k and GQA's normed, repeated keys (the zoo's) are certified uncorrelated along head_dim
    (`measurable.uncorrelated_along`, stating its finite moments); the torch llama's hand-written rotation (an add of rotate_half, no rope op) and
    its regrouped heads are not, so it states them."""
    from tools.desiderata_scan import MODEL_ZOO, _frontend_graph
    found = {name: {c.op for c in correlated_operands(build())[0]} for name, build in MODEL_ZOO.items()}
    copies = {f"{op}{i}" for i in range(3) for op in ("read", "mixed")} | {"collapse"}
    expected = {"completep_transformer": {"act_squared"}, "deep_transformer_tied": {"unembed"},
                "deep_transformer_tied_depth": {"res_attn", "res_mlp"},
                "deep_transformer_modern_tied_depth": {"res_attn", "res_mlp"},
                "multi_stream": copies, "multi_stream_sigmoid": copies,
                "tied_roundtrip": {"Wf", "logits"}, "untied_roundtrip": {"logits"}}
    # an attention whose weights and values read one token input meets across the keys (`Dependence.across`)
    expected.update({name: {"attn"} for name in ("attention_heads", "attention_head_dim", "attention_norm_unit",
                                                 "attention_scaled", "dropout_attention", "dropout_attention_example")})
    assert found == {name: expected.get(name, set()) for name in found}
    stated = {name: [s.name for s in correlated_operands(build())[1]] for name, build in MODEL_ZOO.items()
              if name not in expected}
    certified = {"deep_transformer_gqa", "deep_transformer_modern"}
    assert stated == {name: [FINITE_PRODUCT_MOMENTS.name] if name in certified else [] for name in stated}
    for name in ("cnn", "gpt", "mlp"):
        assert correlated_operands(_frontend_graph(name)) == ([], ())
    found, stated = correlated_operands(_frontend_graph("llama"))
    assert found == [] and [s.name for s in stated] == [UNCORRELATED_COORDINATES.name]


def test_one_derivation_sweeps_the_graph_once(monkeypatch):
    """`derive` reads the analysis (its coherences, refusals and stated assumptions) from one sweep per graph."""
    from tensor_engine import derive
    graph = _block_stack(tied=True)
    sweeps = []
    original = provenance._init_provenance

    def counted(g, *args):
        sweeps.append(g)
        return original(g, *args)
    monkeypatch.setattr(provenance, "_init_provenance", counted)
    derive(graph)
    assert sum(g is graph for g in sweeps) == 1


def test_a_pretrained_zero_initialised_matrix_is_a_random_source():
    """Its grown part is not zero: its output is odd in it and its use rests on the random-matrix readings
    (VANISHING_Z_DOT), unlike a fresh zero-initialised matrix."""
    from tensor_engine import measurable
    from tensor_engine.assumptions import VANISHING_Z_DOT

    def reading(*setup, **options):
        graph = _trace(lambda m, x: m.a(x), *setup, **options).graph
        (op,) = [op for op in graph.ops if op.param is not None and op.param.name == "a.weight"]
        parity = provenance.init_provenance(graph).parity[op.output.name]
        return "a.weight" in parity, VANISHING_Z_DOT in measurable.stated(op, measurable.analyse(graph))
    assert reading(_frozen_zero, pretrained=True) == (True, True)
    assert reading(_zero) == (False, False)


@pytest.mark.parametrize("kind", ["delta_rule", "mix"])
def test_a_sum_over_pretrained_operands_is_coherent_naming_them(kind):
    """The delta rule's q . k and mix's weights . values over a growing dim, from pretrained projections: no sign
    symmetry makes them odd, so they are coherent, and the reason names the pretrained sources."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    a, b = g.linear(x, d, "A"), g.linear(x, d, "B")
    if kind == "delta_rule":
        g.loss(g.delta_rule(a, b, g.linear(x, d, "V"), None, None, "scan"), CROSS_ENTROPY)
        subject = "q and k"
    else:
        g.loss(g.mix(a, b, d, "sum"))
        subject = "weights and values"
    g.freeze("A", "B", pretrained=True)
    (contraction,) = [c for c in provenance.init_coherence(g) if c.kind == kind]
    assert contraction.coherent == contraction.over
    assert contraction.reason == f"{subject} share embed; {subject} read pretrained A, pretrained B"


def _routed_softmax(duplicated: bool):
    """Router probabilities over 4 experts, from a linear map of the stream or from two copies of one 2-wide map."""
    from tensor_engine.graph import Graph
    g = Graph()
    feats, d, classes = g.dim("feats"), g.dim("d", width=1), g.dim("classes")
    experts, half = g.dim("experts", base_size=4), g.dim("half", base_size=2)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
    if duplicated:
        a = g.linear(h, half, "W_a")
        logits = g.concat([a, a], (experts,), "logits")
    else:
        logits = g.linear(h, experts, "W_r")
    g.loss(g.linear(g.feature_softmax(logits, experts, "probs"), classes, "W_out"))
    return g


def test_a_feature_softmax_over_repeated_logits_rejects_its_init_moment():
    """`predict` draws the logits along ``over`` i.i.d.: a router's distinct rows pass, two copies of one map do not
    (found along the experts, its init moment rejects)."""
    assert correlated_operands(_routed_softmax(False))[0] == []
    g = _routed_softmax(True)
    (found,) = correlated_operands(g)[0]
    assert str(found) == ("probs: feature_softmax reads the entries of logits along experts as uncorrelated at init, "
                          "but they read 'W_a', 'x' at more than one coordinate along it")
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape({"feats": 8, "d": 16, "classes": 4, "experts": 4, "half": 2}, {"width": 4.0}, {}))
    with pytest.raises(DerivationError, match=r"^probs: feature_softmax .* init moment has no rule"):
        model.predicted_rms(4)


@pytest.mark.parametrize("zero, skips, law", [(False, True, None), (True, True, "gaussian"),
                                               (False, False, "gaussian")])
def test_a_score_bias_keeps_its_input_law_unless_a_random_table_skips_pairs(zero, skips, law):
    """A random table read at some pairs only (-1) adds its variance there and not elsewhere: no one law; a zero table,
    or one read at every pair, keeps a Gaussian input's (Bias's rule)."""
    from types import SimpleNamespace
    from tensor_engine.primitives import of
    from tensor_engine.primitives.score_bias import conformance_graph
    op = conformance_graph().tensors["biased"].producer
    if not skips:
        op.attrs["index_table"] = tuple(tuple(max(row, 0) for row in keys) for keys in op.attrs["index_table"])
    sweep = SimpleNamespace(out=SimpleNamespace(zero=frozenset({op.param.name} if zero else ()),
                                                pretrained=frozenset(), reread=frozenset()))
    assert of(op).law(op, ["gaussian"], sweep) == law


def test_a_random_score_bias_adds_its_table_and_shares_rows_only_where_queries_read_one():
    """T5's bucket table read at min(q - k, 3): no operand pair (nothing found); the scores add the table's variance on
    the visible pairs (executed, mean over seeds), and two queries share an entry at a key only where both read one
    row (1 of the 20 visible pairs: q = 3, 4 at k = 0)."""
    from tensor_engine.primitives.score_bias import conformance_graph, shared_row
    from tensor_engine.validate import draw_inputs
    g = conformance_graph()
    index = g.tensors["biased"].producer.attrs["index_table"]
    assert correlated_operands(g)[0] == []
    assert shared_row(index) == pytest.approx(1 / 20)
    derivation = derive_for(g, ADAM)
    visible = torch.tensor(index) >= 0
    errors = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                           Shape({"feats": 16, "d_model": 32, "heads": 2, "head_dim": 16, "buckets": 4, "classes": 8},
                                 {"width": 16.0}, {})).double()
        predicted = model.predicted_rms(5, batch=256)
        table = model.weight_std(g.tensors["biased"].producer)
        assert predicted["biased"][0] == pytest.approx(math.hypot(predicted["scores"][0], table), rel=1e-12)
        model.tape = []
        with torch.no_grad():
            model(None, inputs=draw_inputs(model, 256, 5))
        biased = next(value for op, _, _, value in model.tape if op.output.name == "biased")
        errors.append(biased[:, visible].pow(2).mean().item() / predicted["biased"][0] ** 2 - 1)
    assert table == 1.0
    _agrees(errors)


def test_every_primitive_declares_what_its_rules_read_as_independent():
    """No default: a primitive whose rules read operands or entries as independent cannot go unchecked by omission."""
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.primitives.base import Primitive
    assert [kind for kind, p in PRIMITIVES.items() if type(p).dependence is Primitive.dependence] == []
    with pytest.raises(NotImplementedError, match="^custom: dependence$"):
        type("Custom", (Primitive,), {"kind": "custom"})().dependence(None)


def _rms_at(traced, derivation, width: int, seed: int = 0, batch: int = 512) -> dict[str, list[float]]:
    """The executed module's init RMS of every tensor at ``width`` over a batch of tokens, and the model."""
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    torch.manual_seed(seed)
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"width": width}), {})).double()
    return _measured_rms(model, batch), model


def _reduced(reduce, size=lambda width: 1):
    """``reduce(module, z)`` of a width-n projection ``z`` of an embedding, to ``size(n)`` features, read out to a fixed
    size; ``module.b`` maps z to n / 4 features."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.inp = nn.Embedding(VOCAB, width)
            self.a = nn.Linear(width, width, bias=False)
            self.b = nn.Linear(width, width // 4, bias=False)
            self.out = nn.Linear(size(width), 3, bias=False)

        def forward(self, x):
            return self.out(reduce(self, self.a(self.inp(x))))
    return trace(Model, lambda _: (torch.randint(0, VOCAB, (2, 4)),), (8, 16), {"x": "BT"})


def _groups(x):
    return x.view(2, 4, -1, 4)


def _quarter(width):
    return width // 4


@pytest.mark.parametrize("reduce, message", [
    (lambda m, x: x.unsqueeze(-1).expand(*x.shape, 4).sum(-1),
     "reads the entries of expand along f4 as uncorrelated at init, but they read 'a.weight' at more than one "
     "coordinate along it"),
    (lambda m, x: F.layer_norm(_groups(x), (4,)).sum(-1) + m.b(x),
     "reads the entries of layer_norm along f4 as uncorrelated at init, but they read 'a.weight' at more than one "
     "coordinate along it"),
    (lambda m, x: F.relu(_groups(x)).sum(-1),
     "reads the entries of relu along f4 as uncorrelated at init, but no flip of 'a.weight' makes them odd: they may "
     "share a nonzero mean"),
], ids=["copies", "centred_group", "shared_mean"])
def test_a_sum_of_correlated_entries_over_a_fixed_dim_rejects_its_init_moment(reduce, message):
    """sum over 4 copies (executed rms 4 r, CLT read 2 r), a layer-normed group (executed exactly 0, read 2), relu's 4
    entries of mean E relu(z) (executed sqrt(4 E[relu^2] + 12 E[relu]^2)): the CLT moment rejects."""
    traced = _reduced(reduce, (lambda width: width) if "expand" in message else _quarter)
    (found,) = correlated_operands(traced.graph)[0]
    assert (found.kind, found.reason) == ("feature_reduce", message)
    with pytest.raises(DerivationError) as error:
        _model(traced, derive_for(traced.graph, ADAM)).predicted_rms(8)
    assert str(error.value) == f"{found}: its init moment has no rule for correlated operands"


def test_a_sum_over_a_group_an_rms_norm_scales_keeps_its_clt_moment():
    """rms_norm over groups of 4 couples their entries only through the scale (sign-symmetric: uncorrelated), so the
    sum's CLT moment sqrt(4) holds, as executed."""
    traced = _reduced(lambda m, x: F.rms_norm(_groups(x), (4,)).sum(-1), _quarter)
    assert _found(traced) == []
    derivation = derive_for(traced.graph, ADAM)
    runs = [_rms_at(traced, derivation, 256, seed) for seed in range(SEEDS)]
    predicted = runs[0][1].predicted_rms(8)["sum_1"][0]
    assert predicted == pytest.approx(2.0, rel=4 * torch.finfo(torch.float64).eps)    # round-off of a sum of 4 unit terms
    _agrees([(measured["sum_1"][0] / predicted) ** 2 - 1 for measured, _ in runs])


def test_a_mean_of_entries_sharing_a_mean_over_the_width_is_a_law_of_large_numbers_sum():
    """mean(relu(z)) over the width tends to E relu(z) (Theta(1)), not n^-1/2: the derivation reads it coherent, as
    executed (mean square ratio ~1 from width 64 to 1024, up to the finite-width k / n); its CLT init moment rejects."""
    from tensor_engine.exponents import ONE
    traced = _reduced(lambda m, x: F.relu(x).mean(-1, keepdim=True))
    derivation = derive_for(traced.graph, ADAM)
    assert derivation.forward["mean"] == ONE == derivation.forward["a.weight"]
    (found,) = correlated_operands(traced.graph)[0]
    assert found.derived and str(found) == ("mean: feature_reduce reads its sum as a CLT sum, but it is coherent at "
                                            "init (no flip of a.weight makes its entries odd)")
    small, large = ([_rms_at(traced, derivation, width, seed, batch=16)[0]["mean"][0] ** 2 for seed in range(SEEDS)]
                    for width in (64, 1024))
    k = math.pi - 1     # Var relu(z) / E[relu(z)]^2: a mean over n entries has mean square mu^2 (1 + k / n)
    expected = (1 + k / 1024) / (1 + k / 64)
    assert abs(np.mean(large) / np.mean(small) - expected) <= bands.ratio(large, small, expected)
    model = _rms_at(traced, derivation, 64, batch=1)[1]
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(8)
    assert str(error.value) == f"{found}: its init moment has no rule for correlated operands"


def test_a_contraction_over_a_growing_dim_reads_its_operands_as_independent_per_coordinate():
    """a . (a * c) over n: odd in c, so a CLT sum, but its CLT moment needs E[a_i^2 b_i^2] = E[a^2] E[b^2] (here
    E[a^4] E[c^2] = 3 r^6: the self-attended score is sqrt(3) above): it rejects."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.linear(x, d, "W_a")
    s = g.contract(a, g.mul(a, g.linear(x, d, "W_c"), "b"), over=(d,), name="scores")
    g.loss(g.linear(g.attend(g.softmax(s, "probs"), g.linear(x, d, "W_v"), "attn"), vocab, "head"))
    assert not next(c for c in provenance.init_coherence(g) if c.op == "scores").coherent
    found = {c.op: c for c in correlated_operands(g)[0]}
    assert str(found["scores"]) == _correlated("scores", "contract", "W_a", "b", "W_a")
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape({"vocab": 32, "d": 64}, {"width": 1.0}, {}))
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(8)
    assert str(error.value) == f"{found['scores']}: its init moment has no rule for correlated operands"


def _two_maps(maps, layout="BTF", inputs=lambda: torch.randn(2, 4, 5)):
    """``maps(module, x)`` of one input through two maps of it, ``module.u`` and ``module.v``, multiplied."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.u, self.v = maps(width), maps(width)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.out(self.u(x) * self.v(x))
    return trace(Model, lambda _: (inputs(),), (8, 16), {"x": layout})


def test_two_maps_over_a_fixed_fan_in_share_its_input_s_norm():
    """u = W x, v = W' x over 5 Gaussian features: uncorrelated, but E[u^2 v^2] = E|x|^4 = (1 + 2/5) E[u^2] E[v^2]
    (executed): the product's moment rejects naming the input. A one-hot input has |x| = 1: exact, as executed."""
    dense = _two_maps(lambda width: nn.Linear(5, width, bias=False))
    message = _correlated("mul", "mul", "u.weight", "v.weight", "x")
    assert _found(dense) == [message]
    derivation = derive_for(dense.graph, ADAM)
    draws = [_rms_at(dense, derivation, 256, seed) for seed in range(SEEDS)]
    ratios = [m["mul"][0] ** 2 / (m["u.weight"][0] * m["v.weight"][0]) ** 2 for m, _ in draws]
    assert abs(np.mean(ratios) - (1 + 2 / 5)) <= bands.mean(ratios)
    model = draws[0][1]
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(8)
    assert str(error.value) == message + ": its init moment has no rule for correlated operands"
    lookup = _two_maps(lambda width: nn.Embedding(VOCAB, width), "BT", lambda: torch.randint(0, VOCAB, (2, 4)))
    assert _found(lookup) == []
    measured, model = _rms_at(lookup, derive_for(lookup.graph, ADAM), 256)
    tokens = 512 * 8        # `_measured_rms`'s draws of table rows: a row drawn m times counts m^2 in the variance
    rows = tokens / (1 + (tokens - 1) / VOCAB)
    error = (measured["mul"][0] / model.predicted_rms(8)["mul"][0]) ** 2 - 1
    assert abs(error) <= bands.second_moment_rel(round(rows) * 256, 9, sixth=225)    # mean of (u v)^2, rows' entries iid


def test_two_uses_of_a_matrix_over_a_fixed_side_on_inputs_of_odd_product_are_one_source():
    """W (R a) and W (R' a), R, R' to 4 features: E[(R a) . (R' a)] = 0, but over the fixed side the uses stay
    dependent (E[(w.u)^2 (w.v)^2] carries (u.v)^2)."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d", width=1), g.dim("k")
    a = g.linear(g.input("tokens", vocab), d, "embed")
    u = g.linear(g.linear(a, k, "R"), d, "W")
    v = g.linear(g.linear(a, k, "R2"), d, "W_2", shared="W")
    g.loss(g.linear(g.mul(u, v, "prod"), vocab, "head"))
    assert [str(c) for c in correlated_operands(g)[0]] == [_correlated("prod", "mul", "W", "W_2", "W")]


def test_two_uses_of_a_pretrained_matrix_on_inputs_of_odd_product_are_one_source():
    """a(x) and a(b(x)): independent for a random a (`test_uses_on_inputs_with_an_odd_product_are_independent`), not
    for a pretrained one, whose rows are not independent (as `apart`)."""
    traced = _trace(lambda m, x: m.a(x) + m.a(m.b(x)), _frozen, pretrained=True)
    assert _found(traced) == [_correlated("add", "add", "a.weight", "a_1", "a.weight")]


@pytest.mark.parametrize("body, source", [
    (lambda m, x: (lambda n: n * n)(F.rms_norm(x.view(2, 4, -1, 4), (4,))).flatten(-2), "rms_norm"),
    (lambda m, x: (lambda z: z * z)(F.scaled_dot_product_attention(m.a(x), m.b(x), m.packed(x)[..., :m.width])),
     "scaled_dot_product_attention"),
], ids=["normalised_group", "attention_output"])
def test_a_scalar_function_of_a_tensor_not_gaussian_at_init_rejects(body, source):
    """A group of 4 normalised by its RMS (a Beta law: n * n executed rms sqrt(2), not 3^1/2), an attention output (a
    scale mixture): no Gaussian law for them, so the product's init moment rejects."""
    traced = _trace(body)
    found = {c.op: c for c in correlated_operands(traced.graph)[0]}
    model = _model(traced, derive_for(traced.graph, ADAM))
    assert set(found) == {"mul"} and model.scalar_maps == {}
    assert provenance.init_provenance(traced.graph).law.get(source) != "gaussian"
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(8)
    assert str(error.value) == f"{found['mul']}: its init moment has no rule for correlated operands"


def test_a_scalar_function_of_a_fixed_fan_in_projection_rejects():
    """W x over 5 Gaussian features is a Gaussian scale mixture (kurtosis 3 (1 + 2/5)), not Gaussian: relu(u)^2's moment
    rejects."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.inp, self.out = nn.Linear(5, width, bias=False), nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.out(F.relu(self.inp(x)) * F.relu(self.inp(x)))
    traced = trace(Model, lambda _: (torch.randn(2, 4, 5),), (8, 16), {"x": "BTF"})
    model = _model(traced, derive_for(traced.graph, ADAM))
    assert model.scalar_maps == {}
    with pytest.raises(DerivationError, match=r"^mul: mul reads relu and relu_1 .* init moment has no rule"):
        model.predicted_rms(8)


def test_a_mix_reads_its_weights_and_values_as_independent():
    """sum_i tanh(u_i) u_i over 4 fixed terms: E[tanh(u) u] > 0, so not the orthogonal terms `predict` reads."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    u = g.linear(g.linear(g.input("tokens", vocab), d, "embed"), n, "W")
    g.loss(g.mix(g.act(u, "tanh", name="w"), u, n, "sum"))
    (found,) = correlated_operands(g)[0]
    assert str(found) == _correlated("sum", "mix", "w", "W", "W")


def _over_prefix(source: str, weight: str, consumer: str):
    """rows[c, b] = sum_a W[b, a] u[c, a] (``weight`` "shared": one W along c; "grouped": W[c, b, a], one per c) summed
    over c (``consumer`` "sum": plainly; "mix": with sigmoid weights), a, b, c growing. ``source``: u's c entries are
    "copies" of one map of a token embedding, relu's of independent maps of it ("shared_mean"), or those maps
    ("centred")."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d")
    a, b, c = (g.dim(name, width=1) for name in "abc")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    if source == "copies":
        u = g.expand(g.linear(x, a, "W_in"), (c, a), "u", new=(0,))
    else:
        u = g.linear(x, (c, a), "W_in")
        u = g.act(u, "relu", name="u") if source == "shared_mean" else u
    rows = g.linear(u, b, "W", over=(a,)) if weight == "shared" else g.grouped(u, c, b, "W")
    if consumer == "sum":
        out = g.feature_reduce(rows, (c,), (b,), "summed", "sum", (2,), False)
    else:
        out = g.mix(g.act(g.linear(g.input("other", vocab), c, "W_w"), "sigmoid", name="w"), rows, c, "summed")
    g.loss(g.linear(out, vocab, "head"))
    return g


@pytest.mark.parametrize("source, weight, consumer, coherent", [
    ("copies", "shared", "sum", True), ("shared_mean", "shared", "sum", True), ("shared_mean", "shared", "mix", True),
    ("centred", "shared", "sum", False), ("shared_mean", "grouped", "sum", False),
    ("shared_mean", "grouped", "mix", False)])
def test_a_sum_along_an_axis_one_weight_is_applied_along_follows_its_input_s_correlation(source, weight, consumer,
                                                                                        coherent):
    """sum_c W u_c = W sum_c u_c: every c reads the same entries of W, so the sum over c is coherent where u's entries
    along c are (copies: exactly C rows; relu's shared mean: W (C mu + O(sqrt C)), rms x C) and a CLT sum where they
    are not (centred u: sum_c u_c ~ sqrt C). A weight per c (grouped) is a CLT sum whatever u: its terms are
    independent and odd in their own W_c. The executed growth of rms(sum) / rms(rows) from C = 32 to 256 is the
    derivation's (a relu sum's finite-C deficit sqrt((C^2 mu^2 + C var) ratio) is 3% of it)."""
    from fractions import Fraction
    g = _over_prefix(source, weight, consumer)
    (verdict,) = [c for c in provenance.init_coherence(g) if c.op == "summed"]
    assert verdict.coherent == (verdict.over if coherent else ())
    derivation = derive_for(g, ADAM)
    count = g.dims["c"].size.get("width")
    exponent = (derivation.forward["summed"] - derivation.forward["W"]).get("width")
    assert exponent == (count if coherent else count * Fraction(1, 2))
    noise = math.pi - 1 if coherent and source == "shared_mean" else 0.0     # Var relu(z) / E[relu(z)]^2
    _grows_as(8 ** float(exponent), g, derivation, "summed", "W", {"a": 4, "b": 32},
              excess=lambda count: 1 + noise / count)


def _growth_squares(g, derivation, out: str, ref: str, sizes: dict, const: dict | None, draws: int,
                    ratios: tuple) -> list[np.ndarray]:
    """Per width in ``ratios`` (base c = 16), the squared rms(out) / rms(ref) of ``draws`` draws of the weights (one
    draw of W: a sum's mean square over 64 entries is 18% off at C = 32); ``const``: parameters filled with a value (a
    "const" init law, which the executor does not draw)."""
    squares, rules = [], parameterize(derivation, ADAM)
    for ratio in ratios:
        squares.append([])
        model = GraphModel(g, derivation, rules,
                           Shape({"vocab": 256, "d": EMBED_DIM, "c": 16, **sizes}, {"width": ratio}, {})).double()
        for seed in range(draws):
            torch.default_generator.manual_seed(seed)       # torch.manual_seed's CPU stream, without its device seeding
            for key, value in model.initial_params().items():     # the draws of a model built at this seed
                model.params[key].data.copy_(value)
            for name, value in (const or {}).items():
                model.params[model.key(name, 0)].data.fill_(value)
            measured = _measured_rms(model, batch=4, names=(out, ref))
            squares[-1].append((measured[out][0] / measured[ref][0]) ** 2)
    return [np.array(values) for values in squares]


def _growth(g, derivation, out: str, ref: str, sizes: dict, const: dict | None = None, draws: int = 4,
            ratios: tuple = (2, 16)) -> float:
    """The executed growth of rms(out) / rms(ref) between the width ``ratios``, its square averaged over ``draws``."""
    small, large = _growth_squares(g, derivation, out, ref, sizes, const, draws, ratios)
    return math.sqrt(large.mean() / small.mean())


def _gram_square(c: int, positions: int, d: int, rotated: bool) -> float:
    """E S_pq^2 over the (p, q) of the position Gram S_pq = sum_c k_pc k_qc, k = W x for C unit Gaussian columns of W
    over iid unit Gaussian rows x_p in R^d, each c-pair rotated by RoPE's angles when ``rotated``: a pair adds
    u^T R v ((u, v) its rows of k at p, q) of mean tr(R) rho and variance 2 |x_p|^2 |x_q|^2 + tr(R^2) rho^2
    (rho = x_p . x_q), so off the diagonal E S^2 = d (sum 2 cos th)^2 + C d^2 + 2 d sum cos 2 th; on it
    (C^2 + 2 C)(d^2 + 2 d)."""
    angles = rope_angles(positions, c) if rotated else torch.zeros(positions, c // 2, dtype=torch.float64)
    turn = angles[None] - angles[:, None]
    square = d * (2 * turn.cos().sum(-1)) ** 2 + c * d * d + 2 * d * (2 * turn).cos().sum(-1)
    square.diagonal().fill_((c * c + 2 * c) * (d * d + 2 * d))
    return square.mean().item()


def _grows_as(expected: float, g, derivation, out: str, ref: str, sizes: dict, const: dict | None = None,
              draws: int = GROWTH_SEEDS, ratios: tuple = (2, 16), excess=lambda count: 1.0) -> None:
    """The executed growth of rms(out) / rms(ref) is ``expected`` within its band (its square, a ratio of mean squares
    over the draws, against expected^2, by the bootstrap-t: at 16 draws the t band rejected a normed copy sum at 1.7x
    its level) plus the round-off of a ratio of float64 sums over up to 2^20 terms. ``excess``:
    the mean square of ``out`` over its large-size form, as a function of C = 16 x ratio (a coherent sum of N terms of
    mean mu and variance k mu^2 has N^2 mu^2 (1 + k / N)); the growth is ``expected`` times sqrt(excess) at the last
    ratio over the first."""
    small, large = _growth_squares(g, derivation, out, ref, sizes, const, draws, ratios)
    first, last = (16 * ratio for ratio in (ratios[0], ratios[-1]))
    squared = expected ** 2 * excess(last) / excess(first)
    rounding = 40 * torch.finfo(torch.float64).eps      # twice the root's: a square's
    growth = large.mean() / small.mean()
    low, high = bands.ratio_bootstrap(large, small, squared)
    assert low / squared - rounding <= growth / squared <= high / squared + rounding, (math.sqrt(growth), low, high)


def test_growth_squares_redraws_execute_as_models_built_at_each_seed():
    """`_growth_squares` redraws one model's parameters per seed (`GraphModel.initial_params`, construction's draws in
    its order: no init reads the model's dtype) and reads only out and ref: bit for bit the squares of a model built
    at each seed."""
    g = _over_two("mix", "shared_mean")
    derivation = derive_for(g, ADAM)
    sizes = {"b": 16, "a": 16, "h": 2, "o": 16}
    built = []
    for seed in range(3):
        torch.manual_seed(seed)
        model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                           Shape({"vocab": 256, "d": EMBED_DIM, "c": 16, **sizes}, {"width": 2}, {})).double()
        measured = _measured_rms(model, batch=4)
        built.append((measured["summed"][0] / measured["t"][0]) ** 2)
    (redrawn,) = _growth_squares(g, derivation, "summed", "t", sizes, None, 3, (2,))
    assert redrawn.tolist() == built


def test_an_axis_one_weight_is_applied_along_is_a_copy_axis_of_it_where_its_input_correlates():
    """`Linear.lineage` on rows[c, b] = sum_a W[b, a] u[c, a]: W repeats along c for correlated u (never along its own
    b), reads as distinct entries for a centred u, and a weight per c is its own entries at every c."""
    def repeats(source, weight):
        g = _over_prefix(source, weight, "sum")
        read = provenance.init_provenance(g).lineage["W"]
        return [lineage.repeated_along(read, axis, None) for axis in (0, 1)]
    assert repeats("copies", "shared") == repeats("shared_mean", "shared") == [["W"], []]
    assert repeats("centred", "shared") == repeats("shared_mean", "grouped") == repeats("copies", "grouped") == [[], []]


def test_a_regrouping_after_the_copy_axis_keeps_the_weight_s_entries_distinct():
    """rows[c, b] of copies regrouped to (c, b1, b2): W still repeats along c only (a sum over b2 is a CLT sum)."""
    g = _over_prefix("copies", "shared", "sum")
    b1, b2 = g.dim("b1"), g.dim("b2", width=1)
    split = g.reshape(g.tensors["W"], (g.dims["c"], b1, b2), "split")
    g.loss(g.linear(g.feature_reduce(split, (b2,), (g.dims["c"], b1), "split_sum", "sum", (4,), False),
                    g.dims["vocab"], "split_head"))
    read = provenance.init_provenance(g).lineage["split"]
    assert [lineage.repeated_along(read, axis, None) for axis in range(3)] == [["W"], [], []]
    (verdict,) = [c for c in provenance.init_coherence(g) if c.op == "split_sum"]
    assert not verdict.coherent


class _Unbound(nn.Module):
    """A fused map's two halves unbound (one entry of a fixed axis selected and dropped), each summed over width (the
    first half and its sum pass the taps ``part`` and ``summed``)."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.uv = nn.Linear(width, 2 * width, bias=False)
        self.head = nn.Linear(1, 2, bias=False)
        self.part, self.summed = nn.Identity(), nn.Identity()

    def forward(self, x):
        h = self.uv(x)
        u, v = h.reshape(*h.shape[:-1], 2, -1).unbind(-2)
        return self.head(self.summed(self.part(u).sum(-1, keepdim=True)) + v.sum(-1, keepdim=True))


def test_an_unbound_half_of_a_fused_map_keeps_its_rows_distinct():
    """Each half of a fused map reads its own block of the map's rows (not spread): sum_d u_d is a CLT sum, derived
    rms(sum) / rms(u) ~ n^1/2 as executed by the module (width-n inputs, from width 32 to 512)."""
    traced = trace(_Unbound, lambda model: (torch.randn(4, model.width),), (32, 64), {"x": "BF"})
    read = provenance.init_provenance(traced.graph).lineage
    (u,), (v,) = read["u"]["uv.weight"], read["v"]["uv.weight"]
    assert u.own and v.own and (u.frame.block, v.frame.block) == ((0, Fraction(1, 2)), (Fraction(1, 2), 1))
    derived = derive_for(traced.graph, ADAM)

    def squares(width):
        draws = []
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model, seen = _Unbound(width).double(), {}
            for name in ("part", "summed"):
                getattr(model, name).register_forward_hook(lambda m, i, out, name=name: seen.update({name: out}))
            model(torch.randn(256, width, dtype=torch.float64))
            draws.append((seen["summed"].square().mean() / seen["part"].square().mean()).item())
        return np.array(draws)
    for summed in ("sum_1", "sum_2"):
        (verdict,) = [c for c in provenance.init_coherence(traced.graph) if c.op == summed]
        assert not verdict.coherent, verdict
    exponent = (derived.forward["sum_1"] - derived.forward["u"]).get("width")
    small, large = squares(32), squares(512)
    expected = 16.0 ** (2 * float(exponent))         # the mean squares' ratio at the width ratio 16
    assert abs(large.mean() / small.mean() - expected) <= bands.ratio(large, small, expected), large.mean() / small.mean()


def test_slices_of_a_repeated_axis_read_exactly_their_groups():
    """A source of g entries repeated r times along an axis, sliced once or twice (every slice), then spread: the frame
    entries the pieces read (`lineage.read_entries`) are exactly the groups of the heads kept (never fewer: an
    under-stated sharing)."""
    from tensor_engine.graph import Dim
    for groups, factor in itertools.product(range(1, 4), range(2, 4)):
        frame = lineage.copied(lineage.source("W", (Dim("g", Mono.from_dict({}), groups),)), (0,), frozenset({0}))

        def check(read, heads):
            ((piece,),) = read.values()
            lo, hi = lineage.read_entries(piece)[0]
            assert {k for k in range(groups) if Fraction(k, groups) < hi and Fraction(k + 1, groups) > lo} \
                == {h // factor for h in heads}, (groups, factor, heads)
        heads = list(range(groups * factor))
        for first in itertools.combinations(range(len(heads) + 1), 2):
            once = lineage.sliced(frame, {0: tuple(Fraction(i, len(heads)) for i in first)})
            kept = heads[slice(*first)]
            check(once, kept)
            check(lineage.spread(once, (None,)), kept)
            for second in itertools.combinations(range(len(kept) + 1), 2):
                check(lineage.sliced(once, {0: tuple(Fraction(i, len(kept)) for i in second)}), kept[slice(*second)])


def _gqa_heads(i, j, op, broadcast=False):
    """Two groups of keys repeated to four heads (repeat_interleave, or group 0 broadcast by expand), heads i and j
    unbound and combined by ``op``."""
    def body(m, x):
        k = m.packed(x).reshape(*x.shape[:-1], 2, -1)
        k = k[..., :1, :].expand(*x.shape[:-1], 4, -1) if broadcast else k.repeat_interleave(2, dim=-2)
        heads = k.unbind(-2)
        return heads[i] * heads[j] if op == "mul" else heads[i] + heads[j]
    return _trace(body)


def _measured_gqa_rms(traced, op):
    derivation = derive_for(traced.graph, ADAM)
    squares = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        squares.append(_measured_rms(_model(traced, derivation).double())[op][0] ** 2)
    return np.array(squares), _model(traced, derivation)


@cache
def _distinct_gqa_rms(op):
    apart = _gqa_heads(0, 2, op)
    assert correlated_operands(apart.graph)[0] == []
    squares, model = _measured_gqa_rms(apart, op)
    model.predicted_rms(8)
    return squares


@pytest.mark.parametrize("broadcast", [False, True], ids=["repeat_interleave", "expand"])
@pytest.mark.parametrize("op, factor", [("mul", math.sqrt(3)), ("add", math.sqrt(2))])
def test_two_heads_of_one_repeated_group_read_one_entry(op, factor, broadcast):
    """Unbound heads 0 and 1 of a repeated group are one tensor: they meet (the init moment rejects naming the source,
    not read independent), executed rms sqrt(3) (k^2) or sqrt(2) (2 k) times that of heads of different groups,
    whose moment is read independent."""
    same = _gqa_heads(0, 1, op, broadcast)
    (found,) = correlated_operands(same.graph)[0]
    assert "'packed.weight'" in str(found)
    same_squares, model = _measured_gqa_rms(same, op)
    apart_squares = _distinct_gqa_rms(op)
    with pytest.raises(DerivationError):
        model.predicted_rms(8)
    ratio = same_squares.mean() / apart_squares.mean()
    assert abs(ratio / factor ** 2 - 1) <= bands.ratio_rel(same_squares, apart_squares, factor ** 2), ratio


def _contracted_copies(g, x, c):
    """S[a] = sum_c u[a] v[a] = C u[a] v[a]: u, v maps of x copied along c, contracted over c (coherent)."""
    a = g.dim("a", width=1)
    u, v = (g.expand(g.linear(x, a, f"W_{name}"), (a, c), name, new=(1,)) for name in "uv")
    return g.contract(u, v, over=(c,), name="summed"), "u"


def _normed_copies(g, x, c):
    """Copies along c of a map to a fixed head h, rms-normed over h, then one W along c: summed over c, coherent."""
    h, b = g.dim("h"), g.dim("b", width=1)
    normed = g.norm(g.expand(g.linear(x, h, "W_u"), (c, h), "u", new=(0,)), "n", gain=False, over=(h,))
    rows = g.linear(normed, b, "W", over=(h,))
    return g.feature_reduce(rows, (c,), (b,), "summed", "sum", (2,), False), "W"


def _rotated_normed_copies(g, x, c):
    """`_normed_copies` rotated over h first (rope: a spread piece, not a copy one): the fixed-head norm must not hide
    the spread's repetition along c."""
    h, b = g.dim("h"), g.dim("b", width=1)
    u = g.expand(g.linear(x, h, "W_u"), (c, h), "u", new=(0,))
    normed = g.norm(g.rope(u, "ru", over=h), "n", gain=False, over=(h,))
    rows = g.linear(normed, b, "W", over=(h,))
    return g.feature_reduce(rows, (c,), (b,), "summed", "sum", (2,), False), "W"


def _rotated_normed_heads(g, x, c):
    """`_rotated_normed_copies` on independent heads (a map to (c, h)): a rotated entry reads only its pair within its
    head, so the sum over c is a CLT sum."""
    h, b = g.dim("h"), g.dim("b", width=1)
    normed = g.norm(g.rope(g.linear(x, (c, h), "W_u"), "ru", over=h), "n", gain=False, over=(h,))
    rows = g.linear(normed, b, "W", over=(h,))
    return g.feature_reduce(rows, (c,), (b,), "summed", "sum", (2,), False), "W"


def _rotated_self(g, x, c):
    """S[a] = sum_c rope(k)[a, c]^2 (rotated over c): the rotation keeps |k[a]|, coherent."""
    a = g.dim("a", width=1)
    k = g.linear(x, (a, c), "W_k")
    rot = g.rope(k, "rk", over=c)
    return g.contract(rot, rot, over=(c,), name="summed"), k.name


def _tied_scaled_heads(g, x, c):
    """t = (W z) (W (s z)) on (c, h) (W tied over a growing e, s a random scalar copied along e), one V along c over
    the fixed h: V t_c has the mean s sigma^2 |z|^2 sum_h V[b, h] at every c, so its sum over c is coherent."""
    h, b, one, e = g.dim("h"), g.dim("b", width=1), g.dim("one", base_size=1), g.dim("e", width=1)
    z = g.linear(x, e, "W_e")
    s = g.expand(g.linear(x, one, "W_s"), (e,), "s", new=())
    t = g.mul(g.linear(z, (c, h), "W_t"), g.linear(g.mul(z, s, "sz"), (c, h), "t2", shared="W_t"), "t")
    rows = g.linear(t, b, "W", over=(h,))
    return g.feature_reduce(rows, (c,), (b,), "summed", "sum", (2,), False), "W"


def _broadcast_bias(g, x, c):
    """sum_c (z[c, b] + B[b]) = sum_c z[c, b] + C B[b]: one random bias along c (coherent)."""
    b = g.dim("b", width=1)
    y = g.bias(g.linear(x, (c, b), "W_in"), "B", dims=(b,), zero_init=False)
    return g.feature_reduce(y, (c,), (b,), "summed", "sum", (2,), False), y.name


def _scaled_self(g, x, c):
    """S[a] = sum_c s[a] k[a, c]^2 (s a map of x copied along c): odd in s alone, coherent."""
    a = g.dim("a", width=1)
    s = g.expand(g.linear(x, a, "W_s"), (a, c), "s", new=(1,))
    k = g.linear(x, (a, c), "W_k")
    return g.contract(g.mul(s, k, "sk"), k, over=(c,), name="summed"), k.name


def _scaled_pair(g, x, c):
    """S[a] = s[a] t[a] sum_c q[a, c] k[a, c] (s, t copied along c; q, k independent): a CLT sum."""
    a = g.dim("a", width=1)
    s, t = (g.expand(g.linear(x, a, f"W_{name}"), (a, c), name, new=(1,)) for name in "st")
    q, k = (g.linear(x, (a, c), f"W_{name}") for name in "qk")
    return g.contract(g.mul(s, q, "sq"), g.mul(t, k, "tk"), over=(c,), name="summed"), q.name


def _scaled_sum(g, x, c):
    """S[a] = sum_c s[a] q[a, c] (s copied along c, q independent and centred): a CLT sum."""
    a = g.dim("a", width=1)
    s = g.expand(g.linear(x, a, "W_s"), (a, c), "s", new=(1,))
    q = g.linear(x, (a, c), "W_q")
    return g.feature_reduce(g.mul(s, q, "sq"), (c,), (a,), "summed", "sum", (3,), False), q.name


def _repeated_self(g, x, c):
    """S[a] = sum_c s[a] k[a, c]^2 (s's size-1 axis repeated along c): odd in s alone, coherent."""
    a, one = g.dim("a", width=1), g.dim("one", base_size=1)
    s = g.expand(g.linear(x, (a, one), "W_s"), (a, c), "s", new=())
    k = g.linear(x, (a, c), "W_k")
    return g.contract(g.mul(s, k, "sk"), k, over=(c,), name="summed"), k.name


def _copied_and_repeated(g, x, c):
    """S[a] = sum_c s[a] s[a]: s copied along c in one operand, its size-1 axis repeated along c in the other."""
    a, one = g.dim("a", width=1), g.dim("one", base_size=1)
    s = g.linear(x, (a, one), "W_s")
    copied = g.expand(g.reshape(s, (a,), "flat"), (a, c), "copied", new=(1,))
    return g.contract(copied, g.expand(s, (a, c), "repeated", new=()), over=(c,), name="summed"), "W_s"


@pytest.mark.parametrize("build, coherent", [
    (_contracted_copies, True), (_normed_copies, True), (_rotated_normed_copies, True),
    (_rotated_normed_heads, False), (_rotated_self, True), (_tied_scaled_heads, True), (_broadcast_bias, True),
    (_scaled_self, True), (_scaled_pair, False), (_scaled_sum, False), (_repeated_self, True),
    (_copied_and_repeated, True)])
def test_a_sum_over_a_copy_axis_is_read_at_its_executed_size(build, coherent):
    """A sum over an axis its terms repeat one source entry along (copies contracted, copies through a fixed-head norm,
    rotated or not, a rotated self product, two uses of one tied weight multiplied, a broadcast random bias, a copied
    or repeated scale of a self product, one copied and one repeated) is coherent; independent rotated heads through a fixed-head norm or copied scales of
    independent operands leave a CLT sum: the derived growth of rms(summed) / rms(reference) is the executed one."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, c = g.dim("vocab"), g.dim("d"), g.dim("c", width=1)
    summed, ref = build(g, g.linear(g.input("tokens", vocab), d, "embed"), c)
    g.loss(g.linear(summed, vocab, "head"))
    derivation = derive_for(g, ADAM)
    exponent = (derivation.forward["summed"] - derivation.forward[ref]).get("width")
    # a self Gram's finite-C excess (an odd scale leaves its square alone), rotated or not
    gram = build in (_scaled_self, _repeated_self, _rotated_self)
    excess = (lambda count: _gram_square(count, POSITIONS, EMBED_DIM, build is _rotated_self) / count ** 2) if gram \
        else (lambda count: 1 + 2 / count) if build is _tied_scaled_heads else (lambda count: 1.0)
    # tied heads: each c adds s (w.z)^2 terms over h, variance 2 sum_h V_h^2 against (sum_h V_h)^2 in mean: k = 2
    _grows_as(8 ** float(exponent), g, derivation, "summed", ref, {"a": 16, "b": 16, "e": 16, "h": 4, "one": 1},
              excess=excess)
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "summed"]
    assert verdict.coherent == (verdict.over if coherent else ())


def _over_two(op: str, source: str):
    """A sum over the growing c and b together of terms t (with a fixed h), by ``op``: "feature_reduce" sums t,
    "contract" t times a second tensor built alike from its own weights, "mix" sigmoid weights w[c, b, h] times t[c, b],
    "linear" a weight W[o, (c, b)] times t (o fixed). ``source``: t is a map of the tokens copied along c ("copy_c"),
    one map to (h, a) copied along c and then one W over a ("prefix": W's rows along b, copies along c), a map to h
    copied along c and b ("copies"), a map to all of t's dims ("centred") or its relu ("shared_mean")."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, h, o = g.dim("vocab"), g.dim("d"), g.dim("h"), g.dim("o")
    c, b, a = (g.dim(name, width=1) for name in "cba")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    dims = (c, b) if op == "mix" else (h, c, b)

    def term(name):
        if source == "copy_c":
            return g.expand(g.linear(x, tuple(k for k in dims if k is not c), f"W_{name}"), dims, name,
                            new=(dims.index(c),))
        if source == "prefix":
            u = g.expand(g.linear(x, (h, a), f"U_{name}"), (h, c, a), f"u_{name}", new=(1,))
            return g.linear(u, b, name, over=(a,))
        if source == "copies":
            return g.expand(g.linear(x, h, f"W_{name}"), dims, name, new=(1, 2))
        if source == "shared_mean":
            return g.act(g.linear(x, dims, f"W_{name}"), "relu", name=name)
        return g.linear(x, dims, name)
    t = term("t")
    if op == "feature_reduce":
        out = g.feature_reduce(t, (c, b), (h,), "summed", "sum", (3, 4), False)
    elif op == "contract":
        out = g.contract(t, term("s"), over=(c, b), name="summed")
    elif op == "mix":
        out = g.mix(g.act(g.linear(g.input("other", vocab), (c, b, h), "W_w"), "sigmoid", name="w"), t, (c, b),
                    "summed")
    else:
        out = g.linear(t, o, "summed", over=(c, b))
    g.loss(g.linear(out, vocab, "head"))
    return g


# the summed dims a sum's terms correlate along: c alone where they copy one entry along it and read distinct ones
# along b, both where they copy along both or share a nonzero mean, none where they read distinct entries; a linear's
# weight entries are independent, so its terms correlate only through a shared mean, none here
_COHERENT = {"copy_c": "c", "prefix": "c", "copies": "cb", "centred": "", "shared_mean": "cb"}
_TWO_AXES = ([("feature_reduce", source) for source in _COHERENT] + [("contract", source) for source in _COHERENT]
             + [("mix", source) for source in ("copy_c", "centred", "shared_mean")]
             + [("linear", source) for source in ("copy_c", "copies", "shared_mean")])


@pytest.mark.parametrize("op, source", _TWO_AXES)
def test_a_sum_over_a_copy_axis_and_a_clt_axis_is_coherent_along_the_copy_axis_alone(op, source):
    """A sum over c and b together whose terms copy one entry along c but read distinct entries along b is C sqrt(B)
    (exponent 3/2 at c, b ~ width), not the C B of one verdict for the whole sum: the per-dim verdict reads c coherent
    and b CLT. Controls: terms copied along both (C B) or sharing a nonzero mean (a relu's: every dim coherent), terms
    reading distinct entries (sqrt(C B)); a linear's independent weight entries leave its sum CLT along both whatever
    its input. The derived growth of rms(summed) / rms(t) is the executed one (a sum over C B terms of few draws: 8
    of them)."""
    g = _over_two(op, source)
    coherent = "" if op == "linear" else _COHERENT[source]
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "summed"]
    assert [d.name for d in verdict.over] == ["c", "b"] and "".join(d.name for d in verdict.coherent) == coherent
    derivation = derive_for(g, ADAM)
    assert dict((t.name, dims) for t, dims in derivation.assumptions.init_coherent).get("summed", ()) == tuple(coherent)
    exponent = (derivation.forward["summed"] - derivation.forward["t"]).get("width")
    # a relu's shared mean over C B = C^2 terms: Var / mean^2 is pi - 1 for relu(z), pi^2 - 1 for relu(z) relu(z'),
    # E[s^2] E[relu^2] / (E[s] E[relu])^2 - 1 = 4 pi E[sigmoid(u)^2] - 1 for sigmoid(u) relu(z) (u, z independent)
    noise = {"feature_reduce": lambda: math.pi - 1, "contract": lambda: math.pi ** 2 - 1,
             "mix": lambda: 4 * math.pi * _gaussian(lambda u: 1 / (1 + math.exp(-u)) ** 2, 1.0, ()) - 1
             }.get(op, float)() if source == "shared_mean" else 0.0
    _grows_as(8 ** float(exponent), g, derivation, "summed", "t", {"b": 16, "a": 16, "h": 2, "o": 16},
              excess=lambda count: 1 + noise / count ** 2)



def test_a_contract_of_maps_plus_a_bias_broadcast_along_c_is_coherent_along_c():
    """t = W_t x + beta_t[b], s = W_s x + beta_s[b] (random biases broadcast along c), contracted over (c, b): the
    biases' part C sum_b beta_t beta_s is C sqrt(B), coherent along c. A bias read once is recorded odd under W by a joint
    flip with it (`Bias.init_parity`), so dropping the biases (copies along c) must not leave the product odd under W
    alone. The derived growth of rms(summed) / rms(t) bounds the executed one (its CLT part crosses over below the
    asymptote 1/2; 32 draws: the coherent part is one scalar per draw)."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, h = g.dim("vocab"), g.dim("d"), g.dim("h")
    c, b = g.dim("c", width=1), g.dim("b", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    t, s = (g.bias(g.linear(x, (h, c, b), f"W_{name}"), name, dims=(b,), zero_init=False) for name in "ts")
    g.loss(g.linear(g.contract(t, s, over=(c, b), name="summed"), vocab, "head"))
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "summed"]
    assert [d.name for d in verdict.coherent] == ["c"]
    derivation = derive_for(g, ADAM)
    exponent = (derivation.forward["summed"] - derivation.forward["t"]).get("width")
    assert _growth(g, derivation, "summed", "t", {"c": 16, "b": 16, "h": 2}, draws=32) / 8 ** float(exponent) < 1.15


def test_a_mix_of_a_map_with_its_product_by_a_copy_along_b_is_coherent_along_b():
    """Weights T[c, b] and values T[c, b] R[c, h] (R copied along b): sum_c R_ch sum_b T_cb^2 is sqrt(C) B. The terms
    share T, so E[w_i x_i w_j x_j] is not E[w_i w_j] E[x_i x_j]: terms differing along b (same c) correlate through
    T^2 R^2 though the weights alone do not. The per-dim verdict reads b coherent, c CLT: the derived growth of
    rms(summed) / rms(v) is the executed one."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, h = g.dim("vocab"), g.dim("d"), g.dim("h")
    c, b = g.dim("c", width=1), g.dim("b", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    t = g.linear(x, (c, b), "T")
    r = g.expand(g.linear(x, (c, h), "R"), (c, b, h), "r", new=(1,))
    v = g.mul(g.expand(t, (c, b, h), "t3", new=(2,)), r, "v")
    g.loss(g.linear(g.mix(t, v, (c, b), "summed"), vocab, "head"))
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "summed"]
    assert [d.name for d in verdict.coherent] == ["b"]
    derivation = derive_for(g, ADAM)
    exponent = (derivation.forward["summed"] - derivation.forward["v"]).get("width")
    _grows_as(8 ** float(exponent), g, derivation, "summed", "v", {"c": 16, "b": 16, "h": 2})


def _attention_rereading_its_key(reread: bool):
    """first = softmax(q . k) source; with ``reread``, first . k scores a second attention over the same source."""
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q, self.k = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 5, bias=False)

        def forward(self, x, source):
            key = self.k(source).transpose(-2, -1)
            first = torch.softmax(self.q(x) @ key, dim=-1) @ source
            return self.head(torch.softmax(first @ key, dim=-1) @ source if reread else first)

    return trace(Attention, lambda model: (torch.randn(2, 5, model.q.in_features),
                                           torch.randn(2, 3, model.q.in_features)),
                 (8, 16), {"x": "BTF", "source": "BTF"})


def test_a_query_read_through_attention_scores_over_the_key_is_a_clt_sum_with_it():
    """first = softmax(q . k) source reads k only through scores summed over the width (`lineage.diluted`): one entry
    of k moves it by O(n^-1/2), so first . k stays a CLT sum (odd under k), as executed: the derived growth of
    rms(first . k) / rms(first) is the executed one (width 32 -> 512: its O(1) coherent part crosses over below)."""
    traced = _attention_rereading_its_key(True)
    (verdict,) = [r for r in provenance.init_coherence(traced.graph) if r.op == "matmul_2"]
    assert verdict.coherent == ()
    derivation = derive_for(traced.graph, ADAM)
    exponent = (derivation.forward["matmul_2"] - derivation.forward["matmul_1"]).get("width")
    _grows_as(16 ** float(exponent), traced.graph, derivation, "matmul_2", "matmul_1", traced.base_sizes,
              ratios=(4, 64))


def test_a_score_summed_by_a_feature_reduce_dilutes_its_reads_as_a_contract_does():
    """s = sum_a q_a k_a per position as a feature_reduce of q * k reads k as a contract over the width does (one entry
    moves s by O(n^-1/2), `lineage.diluted`), so (s source) . k is a CLT sum as executed: the derived growth of
    rms((s source) . k) / rms(s source) is the executed one (width 32 -> 512), whichever primitive sums the score."""
    class Scaled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q, self.k = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 5, bias=False)

        def forward(self, source):
            key = self.k(source)
            first = (self.q(source) * key).sum(-1, keepdim=True) * source
            return self.head(torch.softmax(first @ key.transpose(-2, -1), dim=-1) @ source)

    traced = trace(Scaled, lambda model: (torch.randn(2, 3, model.q.in_features),), (8, 16), {"source": "BTF"})
    derivation = derive_for(traced.graph, ADAM)
    exponent = (derivation.forward["matmul"] - derivation.forward["mul_1"]).get("width")
    _grows_as(16 ** float(exponent), traced.graph, derivation, "matmul", "mul_1", traced.base_sizes,
              ratios=(4, 64))


def test_a_clt_verdict_resting_on_a_diluted_read_states_it():
    """first . k reads CLT only through the dilution of k (`Contraction.diluted`), whose non-saturating premise is
    stated for it alone (`DILUTED_READS`); not where a supplied `init_coherent` names it coherent or where nothing is
    read through a dilution (no second attention)."""
    from tensor_engine.assumptions import Assumptions

    def labels(graph, assumptions=None):
        stated = derive_for(graph, ADAM, assumptions=assumptions or Assumptions()).stated
        return [", ".join(s.reasons) for s in stated if s.name == DILUTED_READS.name]
    graph = _attention_rereading_its_key(True).graph
    (verdict,) = [r for r in provenance.init_coherence(graph) if r.op == "matmul_2"]
    (dim,) = verdict.diluted
    assert labels(graph) == [f"matmul_2: along {dim.name}"]
    assert labels(graph, Assumptions(init_coherent=((graph.tensors["matmul_2"], (dim.name,)),))) == []
    plain = _attention_rereading_its_key(False).graph
    assert all(not r.diluted for r in provenance.init_coherence(plain)) and labels(plain) == []


def test_a_supplied_reading_differs_from_a_diluted_verdict_by_how_often_it_names_a_repeated_dim(monkeypatch):
    """A mix over (n, n) read coherent along one n axis and CLT (diluted) along the other: a supplied init_coherent
    naming n twice is the user's reading (no `DILUTED_READS`), naming it once is the derived one (stated)."""
    from tensor_engine import solve
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.graph import Graph

    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    x = g.input("x", one, encoding="dense")
    s = g.mix(*(g.linear(x, (n, n), w) for w in ("Wa", "Wb")), (n, n), "s")
    g.loss(s)
    verdict = provenance.Contraction("s", "mix", (n, n), (n,), (n,), "", diluted=(n,))
    monkeypatch.setattr(solve, "init_coherence", lambda graph: [verdict])
    assert solve._diluted_reads(g, Assumptions(init_coherent=((s, ("n", "n")),))) == ()
    assert solve._diluted_reads(g, Assumptions(init_coherent=((s, ("n",)),)))


def test_a_mix_read_clt_only_through_a_diluted_read_states_it():
    """s[h] = sum_d q[d, h] (K e)[d] (a mix into no growing dim) reads K and Q diluted, so the mix of w[d, h] =
    x[d] s[h] with k = K x over d is a CLT sum, s[h] (x . K x), odd under Q only through the dilution (`DILUTED_READS`
    stated for it): the derived growth of rms(out) / rms(w) is the executed one (width 64 -> 1024)."""
    from tensor_engine.graph import Graph
    g = Graph()
    d, h = g.dim("d", width=1), g.dim("h")
    x, e = g.input("x", d, encoding="dense"), g.act(g.input("z", d, encoding="dense"), "relu", name="e")
    k = g.linear(x, d, "K")
    s = g.mix(g.linear(e, (d, h), "Q"), g.linear(e, d, "K_e", shared="K"), d, "s")
    w = g.mul(g.expand(x, (d, h), "x2", new=(1,)), g.expand(s, (d, h), "s2", new=(0,)), "w")
    g.loss(g.linear(g.mix(w, k, d, "out"), g.dim("logits"), "head"))
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "out"]
    assert verdict.coherent == () and [dim.name for dim in verdict.diluted] == ["d"]
    derivation = derive_for(g, ADAM)
    assert [(s.at, s.reasons) for s in derivation.stated if s.name == DILUTED_READS.name] == [
        (("out",), ("out: along d",))]
    exponent = (derivation.forward["out"] - derivation.forward["w"]).get("width")
    _grows_as(16 ** float(exponent), g, derivation, "out", "w", {"h": 2, "logits": 4}, ratios=(4, 64))


def test_a_contract_of_repeats_of_a_growing_frame_is_not_read_clt():
    """a, b: maps to k ~ width^1/2 entries each repeated n / k times along n ~ width (repeat_interleave), contracted
    over n: sum_j (n / k) u_j v_j is n / sqrt(k), not the CLT sqrt(n) (each term correlates with the n / k terms of its
    repeat; a repeat of any frame axis shares its entries along the axis, `lineage.repeated_along`); the derived
    growth of rms(summed) / rms(a) bounds the executed one (width 4 -> 64, k 8 -> 32: integer repeats)."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, h = g.dim("vocab"), g.dim("d"), g.dim("h")
    k, n = g.dim("k", width=Fraction(1, 2)), g.dim("n", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    a, b = (g.expand(g.linear(x, (h, k), f"W_{name}"), (h, n), name, new=()) for name in "ab")
    g.loss(g.linear(g.contract(a, b, over=(n,), name="summed"), vocab, "head"))
    derivation = derive_for(g, ADAM)
    exponent = (derivation.forward["summed"] - derivation.forward["a"]).get("width")
    growth = _growth(g, derivation, "summed", "a", {"k": 4, "n": 16, "h": 2}, ratios=(4, 64))
    assert growth / 16 ** float(exponent) < 1.15


@pytest.mark.parametrize("dims", [("h",), ("c", "c")])
def test_a_supplied_init_coherent_names_distinct_summed_dims(dims):
    """`Assumptions.init_coherent` names dims the contraction sums over, each once: a kept dim (h) or a repeated one
    would enter the coherent size (`rules.coherent_size`) as a count the sum does not have."""
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.errors import DerivationError
    g = _over_two("contract", "centred")
    with pytest.raises((DerivationError, ValueError)):
        derive_for(g, ADAM, assumptions=Assumptions(init_coherent=((g.tensors["summed"], dims),)))


def test_a_partly_coherent_contract_states_the_premises_of_its_clt_part():
    """A contract read coherent along c and CLT along b reads its b sum as uncorrelated terms of operands read given
    their shared input, which the parity shows only in mean, as a fully CLT contract does (`CONTRACT_FORWARD_MOMENTS`,
    `GIVEN_INPUT`; `Contract.stated` and `correlated_operands` drop them for any coherent dim); a partly coherent mix
    states its counterpart (`ORTHOGONAL_TERMS`)."""
    from tensor_engine.assumptions import CONTRACT_FORWARD_MOMENTS
    from tensor_engine.primitives.mix import ORTHOGONAL_TERMS
    assert ORTHOGONAL_TERMS in derive_for(_over_two("mix", "copy_c"), ADAM).stated
    for case in ("centred", "copy_c"):
        stated = derive_for(_over_two("contract", case), ADAM).stated
        assert CONTRACT_FORWARD_MOMENTS in stated
        assert any(s.name == GIVEN_INPUT.name and s.at[0] == "summed" for s in stated)     # its ops


def _biased_pair(t_bias: str, s_bias: str):
    """t = W_t x + beta_t, s = W_s x + beta_s on (h, c, b), contracted over (c, b); a bias's dims are the letters of
    ``*_bias`` ("" none, "0" a zero-init one over b)."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, h = g.dim("vocab"), g.dim("d"), g.dim("h")
    c, b = g.dim("c", width=1), g.dim("b", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")

    def term(name, kind):
        if not kind:
            return g.linear(x, (h, c, b), name)
        y = g.linear(x, (h, c, b), f"W_{name}")
        dims = (b,) if kind == "0" else tuple({"c": c, "b": b}[k] for k in kind)
        return g.bias(y, name, dims=dims, zero_init=kind == "0")
    g.loss(g.linear(g.contract(term("t", t_bias), term("s", s_bias), over=(c, b), name="summed"), vocab, "head"))
    return g


@pytest.mark.parametrize("t_bias, s_bias", [("b", ""), ("b", "cb"), ("cb", "cb"), ("0", "0")])
def test_a_bias_copied_along_c_on_one_operand_leaves_a_clt_contract(t_bias, s_bias):
    """The read-once guard (`provenance.product_coherence`) turns only the operand reading the copied bias generic: the
    other's oddness under its own weight keeps both dims CLT, as executed (sum_b beta_b sum_c s_cb is CLT along c); a
    bias over every summed dim or a zero-init one shares nothing. The derived growth of rms(summed) / rms(t) is the
    executed one (32 draws: the biases' part is a few scalars per draw)."""
    g = _biased_pair(t_bias, s_bias)
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "summed"]
    assert verdict.coherent == ()
    derivation = derive_for(g, ADAM)
    exponent = (derivation.forward["summed"] - derivation.forward["t"]).get("width")
    _grows_as(8 ** float(exponent), g, derivation, "summed", "t", {"c": 16, "b": 16, "h": 2})


def _two_maps_along_c(shared_input: bool, h_size: dict):
    """y = W x_c, s = U x_c (or x'_c, an independent map of the same embedding) over h, applied at every c of
    x[o, c, h], contracted over (c, b): (graph, derivation, derived growth exponent of rms(summed) / rms(y))."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, h, o = g.dim("vocab"), g.dim("d"), g.dim("h", **h_size), g.dim("o")
    c, b = g.dim("c", width=1), g.dim("b", width=1)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    xx = g.linear(e, (o, c, h), "X")
    y = g.linear(xx, b, "y", over=(h,))
    s = g.linear(xx if shared_input else g.linear(e, (o, c, h), "X2"), b, "s", over=(h,))
    g.loss(g.linear(g.contract(y, s, over=(c, b), name="summed"), vocab, "head"))
    derivation = derive_for(g, ADAM)
    return g, derivation, (derivation.forward["summed"] - derivation.forward["y"]).get("width")


@pytest.mark.parametrize("shared_input", (True, False), ids=("one_input", "two_inputs"))
def test_two_maps_applied_along_c_over_a_fixed_side_contract_coherent_along_c(shared_input):
    """sum_{h, h'} W_bh U_bh' sum_c x_ch x_ch' ~ C sum_h W_bh U_bh, coherent along c (E[T_c T_c'] = E[(x_c . x_c')^2]
    sigma^4 > 0, though each map's entries along c are uncorrelated: over the fixed h they stay copies along c). Over
    two inputs the terms are centred given the weights: CLT. The executed growth of rms(summed) / rms(y) is the derived
    one; one input's mean square is C (C + H + 1) against its C^2 form."""
    g, derivation, exponent = _two_maps_along_c(shared_input, {})
    sizes = {"c": 16, "b": 16, "h": 2, "o": 2}
    _grows_as(8 ** float(exponent), g, derivation, "summed", "y", sizes,
              excess=(lambda count: (count + sizes["h"] + 1) / count) if shared_input else lambda count: 1.0)


def test_two_maps_along_c_over_a_slower_growing_side_are_bounded():
    """h ~ width^1/2 below c ~ width: the pairs' h^-1/2 correlation still leads (1/2 - 1/4 asymptotically), read as
    copies along c, an upper bound; a listed miss (tests/known_misses.py) xfails while the bound is not attained."""
    g, derivation, exponent = _two_maps_along_c(True, {"width": Fraction(1, 2)})
    growth = _growth(g, derivation, "summed", "y", {"c": 16, "b": 16, "h": 2, "o": 2}, draws=64)
    assert growth / 8 ** float(exponent) < 1.15, (growth, exponent)
    missed = [] if growth / 8 ** float(exponent) > 1 / 1.15 else [(growth, exponent)]
    if "two maps along c" in GROWTH_MISSES:
        expected_miss(missed, "two maps along c (tests/known_misses.py)")
    assert missed == []


def _shifted_slices(g, vocab, x):
    """sum_i y_i y_{i + n/4} of y = W x: rows read at two coordinates, every pair of terms still apart in one row."""
    n, m, h = g.dim("n", width=1, base_size=16), g.dim("m", width=1, base_size=12), g.dim("h")
    y = g.linear(x, n, "W")
    a, s = (g.expand(g.slice(y, (m,), f"{name}0", select={0: span}), (h, m), name, new=(0,))
            for name, span in (("t", (Fraction(0), Fraction(3, 4))), ("s", (Fraction(1, 4), Fraction(1)))))
    return g.contract(a, s, over=(m,), name="summed")


def _even_scaled(g, vocab, x):
    """(W_t x) r^2 . (W_s x) r^2 over (c, b), r = R x copied along c: each operand even in R."""
    h, c, b = g.dim("h"), g.dim("c", width=1), g.dim("b", width=1)
    r = g.expand(g.linear(x, (h, b), "R"), (h, c, b), "r", new=(1,))
    r2 = g.mul(r, r, "r2")
    t, s = (g.mul(g.linear(x, (h, c, b), f"W_{name}"), r2, name) for name in "ts")
    return g.contract(t, s, over=(c, b), name="summed")


@pytest.mark.parametrize("build", [_shifted_slices, _even_scaled])
def test_a_product_odd_under_a_flip_one_of_two_terms_reads_is_clt(build):
    """Shifted overlapping slices of one map (terms i and i + n/4 share row i + n/4, but row i flips the first alone)
    and operands scaled by an even copy (a flip of W_t alone flips t) are CLT sums, as executed: the derived growth of
    rms(summed) / rms(t) is the executed one; a listed miss (tests/known_misses.py) xfails while it misses."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d")
    summed = build(g, vocab, g.linear(g.input("tokens", vocab), d, "embed"))
    g.loss(g.linear(summed, vocab, "head"))
    derivation = derive_for(g, ADAM)
    exponent = (derivation.forward["summed"] - derivation.forward["t"]).get("width")
    growth = _growth(g, derivation, "summed", "t", {"n": 16, "m": 12, "c": 16, "b": 16, "h": 2}, draws=8)
    missed = [] if abs(growth / 8 ** float(exponent) - 1) < 0.15 else [(growth, exponent)]
    if build.__name__ in GROWTH_MISSES:
        expected_miss(missed, f"{build.__name__} (tests/known_misses.py)")
    assert missed == []


def _data_map(case: str):
    """mean_c y[c, b] of a map y of dense data x[c, b] (c growing): relu(x), x * x, relu(x + B[c, b]) (B a random
    bias), x + B[b] (B constant, broadcast along c), tanh(x) or a constant (exp(tanh(0 x)) = 1, reading no source); read
    out to a fixed size."""
    from tensor_engine.graph import Graph
    g = Graph()
    b, c, o = g.dim("b"), g.dim("c", width=1), g.dim("o")
    x = g.input("x", (c, b), encoding="dense")
    if case in ("relu", "tanh"):
        y = g.act(x, case, name="y")
    elif case == "square":
        y = g.mul(x, x, "y")
    elif case == "constant":
        y = g.act(g.act(g.zero(x, "zero"), "tanh", name="t"), "exp", name="y")
    elif case == "shifted_relu":
        y = g.act(g.bias(x, "B", dims=(c, b), zero_init=False), "relu", name="y")
    else:
        y = g.bias(x, "B", dims=(b,), zero_init=False)
        g.params["B"].init_law = "const"
    g.loss(g.linear(g.feature_reduce(y, (c,), (b,), "summed", "mean", (2,), False), o, "head"))
    return g, y.name


def _relu_moments(beta: float) -> tuple:
    """(E relu(x + beta)^j), j = 1..4, x ~ N(0, 1), in closed form."""
    cdf, pdf = (1 + math.erf(beta / math.sqrt(2))) / 2, math.exp(-beta * beta / 2) / math.sqrt(2 * math.pi)
    return (beta * cdf + pdf, (1 + beta ** 2) * cdf + beta * pdf, (beta ** 3 + 3 * beta) * cdf + (beta ** 2 + 2) * pdf,
            (beta ** 4 + 6 * beta ** 2 + 3) * cdf + (beta ** 3 + 5 * beta) * pdf)


def _per_draw_excess(cell, samples: int, rows: int):
    """``excess`` of S = mean_c y over C cells (c, row) of ``samples`` entries each, read per draw as mean S^2 /
    mean y^2 over the samples and ``rows``: E of that ratio over its limit, to first order in 1/C (delta method on the
    ratio; a numpy draw of the law matches it within 1e-4 at C = 32). ``cell(beta)``: (E[y^j | beta]), j = 1..4, given
    a draw beta ~ N(0, 1) a cell's samples share (a random bias), so a cell's sum of y^2 varies by more than its
    samples' own noise."""
    def moment(f):
        return _gaussian(f, 1.0, ())
    mu1, mu2, mu3, mu4 = (moment(lambda z, j=j: cell(z)[j]) for j in range(4))
    # per cell: Cov(y_n, sum_n' y_n'^2) and Var(sum_n y_n^2) over samples (their cross-sample parts through beta)
    lead = mu3 - mu1 * mu2 + (samples - 1) * (moment(lambda z: cell(z)[0] * cell(z)[1]) - mu1 * mu2)
    spread = mu4 - mu2 ** 2 + (samples - 1) * (moment(lambda z: cell(z)[1] ** 2) - mu2 ** 2)

    def excess(count: int) -> float:
        square = mu1 ** 2 + (mu2 - mu1 ** 2) / count      # E S^2
        var = spread / (samples * rows * count * mu2 ** 2)       # Var / E^2 of the denominator
        cov = (2 * (count - 1) * mu1 * lead + spread) / (samples * rows * count ** 2 * square * mu2)
        return square / mu1 ** 2 * (1 + var - cov)
    return excess


@pytest.mark.parametrize("case, coherent", [
    ("relu", True), ("square", True), ("shifted_relu", True), ("const_bias", True), ("constant", True),
    ("tanh", False)])
def test_a_mean_over_a_map_of_dense_data_is_coherent_unless_the_map_is_odd(case, coherent):
    """Dense data is sign-symmetric (INDEPENDENT_DATA): a mean over c of an odd map of it (tanh) is a CLT sum (-1/2);
    a non-odd map (relu, x * x, relu after a random bias), a constant shift or a constant reading no source shares a
    nonzero mean, so the mean stays O(1): the derived exponent of rms(summed) / rms(y) is the executed one."""
    g, ref = _data_map(case)
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "summed"]
    assert verdict.coherent == (verdict.over if coherent else ())
    derivation = derive_for(g, ADAM)
    exponent = (derivation.forward["summed"] - derivation.forward[ref]).get("width")
    assert exponent == (0 if coherent else Fraction(-1, 2))
    assert (INDEPENDENT_DATA in derivation.stated) == (not coherent)
    const = {"B": 1.0} if case == "const_bias" else None
    # E[y^j], j = 1..4, given the cell's bias beta for unit Gaussian x: relu(x), x^2, x + 1, relu(x + beta)
    cell = {"relu": lambda beta: (1 / math.sqrt(2 * math.pi), 0.5, math.sqrt(2 / math.pi), 1.5),
            "square": lambda beta: (1.0, 3.0, 15.0, 105.0), "const_bias": lambda beta: (1.0, 2.0, 4.0, 10.0),
            "shifted_relu": _relu_moments}.get(case)
    _grows_as(8 ** float(exponent), g, derivation, "summed", ref, {"b": 4, "o": 4}, const,
              **({"excess": _per_draw_excess(cell, 4 * POSITIONS, 4)} if cell else {}))


def test_a_constant_read_as_zero_mean_is_refuted_by_execution(monkeypatch):
    """Negative control: reading the constant's entries as of mean zero (the former reading of entries of no source)
    gives a CLT mean (-1/2), which execution (0) refutes."""
    monkeypatch.setattr(provenance, "feature_mean", lambda t, out: (provenance.ZERO, [], ()))
    g, ref = _data_map("constant")
    derivation = derive_for(g, ADAM)
    assert (derivation.forward["summed"] - derivation.forward[ref]).get("width") == Fraction(-1, 2)
    _grows_as(1.0, g, derivation, "summed", ref, {"b": 4, "o": 4})


@pytest.mark.parametrize("origin", ["fixed_map", "capped_map"])
def test_a_mean_over_an_input_of_no_declared_symmetry_is_coherent(origin):
    """A frontend-made input's law is not declared sign-symmetric (INDEPENDENT_DATA covers dense data only), so even
    an odd map of it may share a mean: a mean over c of tanh(z) is read coherent (0), the safe over-statement, and
    rests on no data statement."""
    from tensor_engine.graph import Graph
    g = Graph()
    b, c, o = g.dim("b"), g.dim("c", width=1), g.dim("o")
    y = g.act(g.input("z", (c, b), encoding="dense", origin=origin), "tanh", name="y")
    g.loss(g.linear(g.feature_reduce(y, (c,), (b,), "summed", "mean", (2,), False), o, "head"))
    (verdict,) = [r for r in provenance.init_coherence(g) if r.op == "summed"]
    assert verdict.coherent == verdict.over
    derivation = derive_for(g, ADAM)
    assert (derivation.forward["summed"] - derivation.forward["y"]).get("width") == 0
    assert INDEPENDENT_DATA not in derivation.stated


def test_a_mix_of_copies_over_a_growing_count_is_a_law_of_large_numbers_sum():
    """sum_i w_i x over n copies of x with sigmoid weights (independent of x): x sum_i w_i ~ n E[w] x, not the CLT
    sqrt(n) the parity alone reads (odd in the values' source): the derivation reads it coherent, as executed (rms x16
    from n = 64 to 1024)."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d"), g.dim("n", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    w = g.act(g.linear(g.input("other", vocab), n, "W"), "sigmoid", name="w")
    out = g.mix(w, g.expand(x, (n, d), "copies", new=(0,)), n, "sum")
    g.loss(g.linear(out, vocab, "head"))
    (contraction,) = [c for c in provenance.init_coherence(g) if c.kind == "mix"]
    assert contraction.coherent == contraction.over and contraction.reason == "terms read embed at several coordinates"
    derivation = derive_for(g, ADAM)
    assert derivation.forward["sum"] == derivation.forward["embed"] + Mono.of(width=1)
    squares = []
    for size in (64, 1024):
        squares.append([])
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                               Shape({"vocab": 256, "d": 16, "n": 64}, {"width": size / 64}, {})).double()
            measured = _measured_rms(model, batch=256)
            squares[-1].append((measured["sum"][0] / measured["embed"][0]) ** 2)
    small, large = map(np.array, squares)
    growth = large.mean() / small.mean()
    assert abs(growth / 256 - 1) <= bands.ratio_rel(large, small, 256.0), growth


def _dense_input(body, vocab=False):
    """``body(module, h)`` on ``h`` = a width-n projection of 5 Gaussian features (or of a token embedding)."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inp = nn.Embedding(VOCAB, width) if vocab else nn.Linear(5, width, bias=False)
            self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.packed = nn.Linear(width, 2 * width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.out(body(self, self.inp(x)))
    example = (lambda _: (torch.randint(0, VOCAB, (2, 4)),)) if vocab else (lambda _: (torch.randn(2, 4, 5),))
    return trace(Model, example, (8, 16), {"x": "BT" if vocab else "BTF"})


def _relu_squared(z):
    return F.relu(z) * F.relu(z)


@pytest.mark.parametrize("body, vocab, message", [
    (lambda m, h: m.a(h) * m.b(h), False, _correlated("mul", "mul", "a.weight", "b.weight", "x")),
    (lambda m, h: _relu_squared(m.a(h)), False, _correlated("mul", "mul", "relu", "relu_1", "a.weight", "x")),
    (lambda m, h: _relu_squared(m.b(F.scaled_dot_product_attention(m.a(h), m.packed(h)[..., :m.width], h,
                                                                     is_causal=True))),
     True, _correlated("mul", "mul", "relu", "relu_1", "b.weight")),
], ids=["fixed_fan_in_two_layers_deep", "fixed_fan_in_scalar_map", "causal_attention_scalar_map"])
def test_a_fixed_size_input_s_norm_and_a_position_mixture_reach_through_growing_maps(body, vocab, message):
    """h = inp(x) over 5 features: a(h) b(h) share |x| through two growing maps (executed 1.31x of the independent
    moment), and a(h) is no Gaussian of one variance (relu(a(h))^2 executed 1.30x); after causal attention each position
    averages a different count (relu(b(attn))^2 executed 1.145x): the init moment rejects, no scalar map."""
    traced = _dense_input(body, vocab)
    assert _found(traced) == [message]
    model = _model(traced, derive_for(traced.graph, ADAM))
    assert model.scalar_maps == {}
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(8)
    assert str(error.value) == message + ": its init moment has no rule for correlated operands"


def test_operands_read_given_a_shared_fixed_size_input_are_stated():
    """Attention on 5 Gaussian features: q, k, v share |x| (self-scores executed 1.40x their independent moment, 1 + 2/5),
    which its claims read given x: nothing is found and the reading is stated, naming the ops and the input."""
    from tests.step_constants_cases import _attention_graph
    found, stated = correlated_operands(_attention_graph())
    assert found == [] and [s.name for s in stated] == [GIVEN_INPUT.name]
    assert stated[0].at[:2] == ("scores", "attended")
    assert stated[0].reasons[:2] == ("scores: 'x'", "attended: 'x'")
    assert stated[0] in derive_for(_attention_graph(), ADAM).stated


def _recurrence():
    """A delta rule over a memory growing along seq, its q, k, v, beta, decay maps of one fixed-size input h."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph(seq=Mono.of(seq=1))
    d_in, d, heads, dk, hv, out = (g.dim(s) for s in ("in", "d", "heads", "dk", "hv", "out"))
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in"), "h")
    q, k, v = (g.linear(h, (heads, dk), f"W_{c}") for c in "qkv")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, decay, beta, "o", memory=Mono.of(seq=1), erase=False)
    g.loss(g.linear(g.reshape(o, (hv,), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


def _routed():
    """Sigmoid scores routing the top k of the experts, both maps of h = V x over a fixed-size x."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph(positions=Mono.of(positions=1))
    d_in, n, out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    group, top = g.dim("experts", base_size=8, experts=1, top=1), g.dim("top", base_size=2, top=1)
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "V")
    scores = g.act(g.linear(h, group, "W_r"), "sigmoid", "scores")
    g.loss(g.linear(g.route(scores, g.grouped(h, group, n, "W_e"), group, top, "routed"), out, "R"))
    return g


def test_a_route_reads_its_operands_given_their_shared_fixed_size_input():
    """claims.ROUTE_FORWARD reads the weights given the members (and the input): per position a weighted average of
    the top k members, maps of one fixed-size input sharing only its norm, so it is stated (GIVEN_INPUT), not
    refused."""
    found, stated = correlated_operands(_routed())
    assert found == [] and [s.name for s in stated] == [GIVEN_INPUT.name]
    assert stated[0].at[0] == "routed" and stated[0].reasons[0] == "routed: 'x'"
    assert stated[0] in derive_for(_routed(), ADAM).stated


# Finite-size allowance (`validate.off`): positions 16-256 around a weighted read, its subleading terms; and the seeds
# giving the check k se within it (`validate.off`'s power rule)
READ_SIZES, READ_SEEDS = 0.15, 24


def _conformance(graph, axis: str, base: dict, out: str, **kwargs):
    """The engine's and the executed exponent of ``out``'s RMS along ``axis`` at init (`validate.conformance`)."""
    from tensor_engine.validate import conformance
    checks = conformance(graph, ADAM, axis, ratios=(1, 4, 16), base=base, batch=4, seeds=READ_SEEDS,
                         gradient_scale="init", **kwargs)
    return next(c for c in checks if (c.quantity, c.name) == ("forward", out))


def test_a_delta_rule_over_maps_of_one_fixed_size_input_reads_a_growing_memory_coherently():
    """Scores and values of one fixed-size input meet at each position (E[(q . k_s) v_s] does not vanish with T): the
    read over a memory of T positions is a coherent sum (claims.DELTA_RULE_READOUT_MOMENT (1): T, not the CLT T^1/2;
    executed in `test_recurrence`), every pair but the contraction q . k recorded, its init moment refused."""
    from itertools import combinations
    from tensor_engine.provenance import COHERENT_AVERAGE
    found = correlated_operands(_recurrence())[0]
    pairs = [p for p in combinations(("W_q", "W_k", "W_v", "beta", "decay"), 2) if p != ("W_q", "W_k")]
    assert [str(c) for c in found] == [_correlated("o", "delta_rule", a, b, "W_in", "x") + _coherent("seq")
                                       for a, b in pairs]
    derivation = derive_for(_recurrence(), ADAM)
    assert coherent_average_names(derivation.assumptions) == ("o",) and COHERENT_AVERAGE.name in [s.name for s in
                                                                                          derivation.stated]
    model = GraphModel(_recurrence(), derivation, parameterize(derivation, ADAM),
                       Shape({"in": 4, "d": 8, "heads": 1, "dk": 4, "hv": 4, "out": 3}, {"seq": 1.0}, {}))
    with pytest.raises(DerivationError, match=r"^o: delta_rule .*cross moment, is a statistic of the data and init "
                                                  r"laws: its init moment has no rule for correlated operands$"):
        model.predicted_rms(8)


def _weighted_read(kind: str, zero_logits: bool = False, shared: bool = True):
    """Attention over keys growing along seq, or a pool over a block growing along compression; weights and values are
    maps of one fixed-size input h (``zero_logits``: the pool's logits map starts at zero; not ``shared``: the values
    map an input of their own)."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph(seq=Mono.of(seq=1))
    d_in, d, out = g.dim("in"), g.dim("d"), g.dim("out")

    def normed(name):
        return g.norm(g.linear(g.input(name, d_in, encoding="dense"), d, f"W_{name}"), f"h_{name}")
    h = normed("x")
    v = g.linear(h if shared else normed("y"), d, "W_v")
    if kind == "attend":
        scores = g.contract(g.linear(h, d, "W_q"), g.linear(h, d, "W_k"), over=d, name="scores")
        read = g.attend(g.softmax(scores, "probs", mask="none"), v, "read")
    else:
        read = g.pool(v, g.linear(h, d, "W_z", zero_init=zero_logits), g.dim("block", compression=1), "read",
                      bias=False)
    g.loss(g.linear(read, out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("kind, weights, values, axis, kwargs", [
    ("attend", "probs", "W_v", "seq", {"seq": 16, "positions": Mono.of(seq=1)}),
    ("pool", "W_v", "W_z", "compression", {"seq": 256})])
def test_a_weighted_read_over_maps_of_one_fixed_size_input_is_coherent_over_a_growing_count(kind, weights, values,
                                                                                            axis, kwargs):
    """Weights and values meet at each position (E[p_s v_s] does not vanish with the count): the normalised read is a
    coherent sum, Theta(1) in the count as executed; values of an input of their own average down by the CLT's
    count^-1/2, as executed. The coherent read's init moment refuses."""
    base = {"in": 4, "d": 32, "out": 3, "block": 4}
    found = correlated_operands(_weighted_read(kind))[0]
    assert [str(c) for c in found] == [_correlated("read", kind, weights, values, "W_x", "x") + _coherent(axis)]
    derivation = derive_for(_weighted_read(kind), ADAM)
    assert coherent_average_names(derivation.assumptions) == ("read",)
    for shared, engine in ((True, 0), (False, -0.5)):
        check = _conformance(_weighted_read(kind, shared=shared), axis, base, "read", **kwargs)
        assert check.engine == pytest.approx(engine) and validate.off([check], READ_SIZES) == []
    model = GraphModel(_weighted_read(kind), derivation, parameterize(derivation, ADAM), Shape(base, {axis: 1.0}, {}))
    with pytest.raises(DerivationError, match=r"^read: .*: its init moment has no rule for correlated operands$"):
        model.predicted_rms(16)


def test_an_averaged_count_in_init_coherent_overrides_the_derived_reading():
    """Leaving out a meeting average's averaged count refuses, in a derivation and an evaluation alike (its independent
    reading has no rule); naming the count of one lineage sees no meeting in reads it coherent and states it; naming it
    on an op that averages nothing refuses."""
    from tensor_engine import Assumptions
    from tensor_engine.errors import DerivationError
    from tensor_engine.graph import AVERAGED
    from tensor_engine.provenance import COHERENT_AVERAGE
    from tensor_engine.solve import evaluate
    meeting = _weighted_read("attend")
    refusal = (r"^init_coherent leaves out the averaged count of \['read'\], averages over a growing count whose "
               r"operands meet at init: their independent reading has no exponent rule \(leave init_coherent None to "
               r"derive the coherent one\)$")
    with pytest.raises(DerivationError, match=refusal):
        derive_for(meeting, ADAM, Assumptions(init_coherent=()))
    with pytest.raises(DerivationError, match=refusal):
        evaluate(meeting, derive_for(meeting, ADAM).scales, Assumptions(init_coherent=()))
    independent = _weighted_read("attend", shared=False)
    assert derive_for(independent, ADAM).forward["read"] == Mono.of(seq="-1/2")
    listed = derive_for(independent, ADAM, Assumptions(init_coherent=((independent.tensors["read"], (AVERAGED,)),)))
    assert listed.forward["read"] == Mono() and replace(COHERENT_AVERAGE, at=("read",)) in listed.stated
    with pytest.raises(DerivationError, match=r"^init_coherent 'W_v': \['#averaged'\] name dims it does not sum or "
                                              r"average over"):
        derive_for(independent, ADAM, Assumptions(init_coherent=((independent.tensors["W_v"], (AVERAGED,)),)))


def test_a_pool_with_zero_init_logits_meets_nothing_at_init():
    """Logits identically zero at init read no source (`init_provenance`): uniform weights meet no value, so the block
    is neither refused nor read given the input though it grows."""
    assert correlated_operands(_weighted_read("pool", zero_logits=True)) == ([], ())


def _mla(*zero: str, own_values: bool = False):
    """Multi-head latent attention: keys and values maps of one latent c = norm(W_a h) of fixed size (DeepSeek-V2 / V3,
    Kimi K2), queries of h, causal over a sequence growing along seq (``zero``: the maps among W_q, W_vb that start at
    zero; ``own_values``: the values map a latent of an independent dense input instead, unmasked)."""
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import Graph
    g = Graph(seq=Mono.of(seq=1))
    width, latent, heads, hd = g.dim("width", width=1), g.dim("latent"), g.dim("heads", width=1), g.dim("hd")
    x = g.linear(g.input("idx", g.dim("vocab")), width, "E")
    h = g.norm(x, "h")
    c = g.norm(g.linear(h, latent, "W_a"), "c")
    cv = g.norm(g.linear(g.norm(g.input("y", width, encoding="dense"), "hy"), latent, "W_ay"), "cv") if own_values else c
    k = g.linear(c, (heads, hd), "W_kb", zero_init="W_kb" in zero)
    v = g.linear(cv, (heads, hd), "W_vb", zero_init="W_vb" in zero)
    q = g.linear(h, (heads, hd), "W_q", zero_init="W_q" in zero)
    probs = g.softmax(g.contract(q, k, over=hd, name="scores"), "probs", mask="none" if own_values else "causal")
    g.loss(g.linear(g.add(x, g.linear(g.attend(probs, v, "o"), width, "W_o"), "res"), g.dim("out"), "R"), CROSS_ENTROPY)
    return g


def test_mla_with_a_fixed_size_latent_reads_a_growing_sequence_coherently():
    """Weights and values both map the fixed-size latent: they meet at each key (E[p_s v_s] does not vanish with T),
    so the average over the keys is a coherent sum, Theta(1) in T as executed (the CLT reading's T^-1/2 is off); values
    of a latent of an independent input average down by T^-1/2, as executed."""
    found = correlated_operands(_mla())[0]
    assert [str(c) for c in found] == [_correlated("o", "attend", "probs", "W_vb", "W_a") + _coherent("seq")]
    assert coherent_average_names(derive_for(_mla(), ADAM).assumptions) == ("o",)
    assert coherent_average_names(derive_for(_mla(own_values=True), ADAM).assumptions) == ()
    base = {"width": 16, "latent": 4, "heads": 1, "hd": 8, "vocab": 64, "out": 3}
    for graph, engine in ((_mla(), 0), (_mla(own_values=True), -0.5)):
        check = _conformance(graph, "seq", base, "o", seq=16, positions=Mono.of(seq=1))
        assert check.engine == pytest.approx(engine) and validate.off([check], READ_SIZES) == []


@pytest.mark.parametrize("zero", [("W_vb",), ("W_q", "W_vb")])
def test_attention_with_zero_init_values_meets_nothing_at_init(zero):
    """Zero values, with zero queries or not: a zero operand meets nothing and shares no mean at init, so the attention
    derives over the growing sequence."""
    assert correlated_operands(_mla(*zero)) == ([], ())
    assert derive_for(_mla(*zero), ADAM).issues == []


def test_uniform_weights_over_values_of_ids_are_read_coherent():
    """Zero queries (the muP recipe: uniform weights reading no source) average values of a fixed vocabulary's ids, whose
    mean no sign flip cancels: read coherent, as executed past the crossover (4 ids; at 64, T^-0.3 lies below it)."""
    (found,) = correlated_operands(_mla("W_q"))[0]
    assert (found.op, found.growing) == ("o", ("seq",)) and "averaged terms (W_vb)" in found.reason
    base = {"width": 16, "latent": 4, "heads": 1, "hd": 8, "vocab": 4, "out": 3}
    check = _conformance(_mla("W_q"), "seq", base, "o", seq=16, positions=Mono.of(seq=1))
    assert check.engine == 0 and validate.off([check], READ_SIZES) == []


def test_copies_along_a_fixed_contracted_dim_are_stated():
    """q, k copied twice along a fixed dim and contracted over it: the score's moment is 2x the CLT reading, which lineage
    cannot tell from a rotation (RoPE's q, k read alike): stated, naming the operands, the copied dim (not half, whose
    coordinates the copies keep) and sources."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, half, two = g.dim("vocab"), g.dim("d", width=1), g.dim("half"), g.dim("two")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    q, k = (g.expand(g.linear(x, half, f"W_{n}"), (half, two), n, new=(1,)) for n in "qk")
    scores = g.contract(q, k, over=(half, two), name="scores")
    g.loss(g.linear(g.attend(g.softmax(scores, "probs"), g.linear(x, d, "W_v"), "attn"), vocab, "head"))
    found, stated = correlated_operands(g)
    assert found == [] and [s.name for s in stated] == [UNCORRELATED_COORDINATES.name]
    assert stated[0].at[0] == "scores"
    assert stated[0].reasons[:2] == ("scores: q along two: 'W_q'", "scores: k along two: 'W_k'")
    derivation = derive_for(g, ADAM)
    assert stated[0] in derivation.stated
    errors = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                           Shape({"vocab": 256, "d": 256, "half": 8, "two": 2}, {"width": 1.0}, {})).double()
        ratio = _measured_rms(model, batch=64)["scores"][0] / model.predicted_rms(8)["scores"][0]
        errors.append(ratio ** 2 / 2 - 1)
    _agrees(errors)


def test_copies_along_a_fixed_contracted_dim_held_free_too_are_stated():
    """As above with the free axis holding the contracted dim too (q: (two, two), contracted over its second axis,
    copied along it): the copies are read along the contracted axis, not the first one holding the dim."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, two = g.dim("vocab"), g.dim("d", width=1), g.dim("two")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    q, k = (g.expand(g.linear(x, two, f"W_{n}"), (two, two), n, new=(1,)) for n in "qk")
    scores = g.contract(q, k, over=(two,), name="scores")
    g.loss(g.linear(g.attend(g.softmax(scores, "probs"), g.linear(x, (two, d), "W_v"), "attn"), vocab, "head"))
    found, stated = correlated_operands(g)
    assert found == [] and [s.name for s in stated] == [UNCORRELATED_COORDINATES.name]
    assert stated[0].at[0] == "scores"
    assert stated[0].reasons[:2] == ("scores: q along two: 'W_q'", "scores: k along two: 'W_k'")


def test_a_fixed_reduction_over_a_repeated_axis_is_recorded_where_it_is_summed():
    """h_ij = (W x)_i copied along j, summed over j (fixed, the free axis holding the same dim): its entries along the
    summed axis read one W entry, recorded by `correlated_operands`' read of the reduction, not by its `init_parity`
    (no growing sum)."""
    from tensor_engine.graph import Graph
    g = Graph()
    one, two = g.dim("one", base_size=1), g.dim("two")
    h = g.expand(g.linear(g.input("x", one, encoding="dense"), two, "W"), (two, two), "h", new=(1,))
    g.loss(g.feature_reduce(h, (two,), (two,), "s", "sum", (3,), False))
    assert not [c for c in provenance.init_provenance(g).contractions if c.op == "s"]
    found, _ = correlated_operands(g)
    assert [(c.op, c.reason, c.sources) for c in found] == [
        ("s", "reads the entries of h along two as uncorrelated at init, but they read 'W' at more than one "
              "coordinate along it", ("W",))]


def _on_width_input(body):
    """``body(module, x)`` on a dense graph input ``x`` of width n, read out to a fixed size."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.a, self.b = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.c = nn.Linear(width, width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.out(body(self, x))
    return trace(Model, lambda m: (torch.randn(2, 4, m.width),), (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("body", [
    lambda m, x: _relu_squared(m.a(x)),
    lambda m, x: _relu_squared(m.b(torch.cat([m.a(x)[..., :m.width // 2], m.a(x)[..., m.width // 2:]], -1))),
    lambda m, x: _relu_squared(m.b(m.a(x).reshape(2, 4, 2, -1).reshape(2, 4, -1))),
], ids=["data_input", "concatenated_halves", "reshaped"])
def test_a_scalar_map_reads_data_of_a_growing_width_and_layout_ops_as_steady(body):
    """relu(z)^2 with z a growing map of i.i.d. data coordinates (INDEPENDENT_DATA), also after a concatenation of one
    tensor's halves or a reshape round trip: z is Gaussian of one variance, E[relu(z)^4] = 3/2 r^4, as executed."""
    traced = _on_width_input(body)
    derivation = derive_for(traced.graph, ADAM)
    draws = [_rms_at(traced, derivation, 256, seed) for seed in range(SEEDS)]
    model = draws[0][1]
    (name,) = model.scalar_maps
    z = model.scalar_maps[name].source.name
    predicted = model.predicted_rms(8)
    assert predicted[name][0] == pytest.approx(math.sqrt(1.5) * predicted[z][0] ** 2, rel=1e-12)
    _agrees([(measured[name][0] / predicted[name][0]) ** 2 - 1 for measured, _ in draws])


def test_a_scalar_function_of_a_normalised_position_mixture_is_no_gaussian():
    """rms_norm of causal attention's output has one mean square per position but not one law: relu of it is not steady,
    so e(relu(.)) is no Gaussian source (relu(e)^2 executed 1.19 against the 0.61 a Gaussian reading gives): rejects."""
    def body(m, x):
        attended = F.scaled_dot_product_attention(m.a(x), m.b(x), F.relu(m.c(x)), is_causal=True)
        return _relu_squared(m.a(F.relu(F.rms_norm(attended, (m.width,)))))
    traced = _on_width_input(body)
    model = _model(traced, derive_for(traced.graph, ADAM))
    assert model.scalar_maps == {}
    with pytest.raises(DerivationError, match=r"^mul: mul reads relu_\d and relu_\d .* init moment has no rule"):
        model.predicted_rms(8)


@pytest.mark.parametrize("tied", [True, False])
def test_two_fixed_size_readouts_of_one_fixed_code_s_transpose_reject_their_sum_s_constants(tied):
    """The roundtrips' logits add readouts of a = W^T c, c a fixed code: they share |c| (`lineage.normed`), so the sum's
    first-step kurtosis, which reads them as independent at fourth order, is wrong (as `mul`'s 1 + 2/k) and rejects. Its
    init moment needs only a vanishing cross moment, which R's sign flip gives, but a fixed-size readout's parity is its
    LLN limit's (`Linear.init_parity`), which records no flip: it rejects too (conservative; todo 10.1)."""
    from tensor_engine.model_zoo.models import tied_roundtrip
    graph = tied_roundtrip(tied)
    (found,) = [c for c in correlated_operands(graph)[0] if c.op == "logits"]
    assert str(found) == _correlated("logits", "add", "s12", "R", "V1") and not found.uncorrelated
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"in": 4, "hidden": 64, "code": 4}, {"width": 1.0}, {}))
    with pytest.raises(DerivationError) as error:
        model.predicted_rms(4)
    assert str(error.value) == f"{found}: its init moment has no rule for correlated operands"


def test_a_diluted_clt_reading_the_user_did_not_change_keeps_its_premise():
    """A supplied `init_coherent` that only adds another contraction (matmul) leaves matmul_2's entry the engine's
    derivation (CLT along the width through the dilution of k): its premise (`DILUTED_READS`) is still stated."""
    from tensor_engine.assumptions import Assumptions
    graph = _attention_rereading_its_key(True).graph
    (verdict,) = [r for r in provenance.init_coherence(graph) if r.op == "matmul_2"]
    (dim,) = verdict.diluted
    derived = tuple((graph.tensors[c.op], tuple(d.name for d in c.coherent))
                    for c in provenance.init_coherence(graph) if c.coherent)
    supplied = Assumptions(init_coherent=derived + ((graph.tensors["matmul"], (dim.name,)),))
    stated = derive_for(graph, ADAM, assumptions=supplied).stated
    assert [(s.at, s.reasons) for s in stated if s.name == DILUTED_READS.name] == [
        (("matmul_2",), (f"matmul_2: along {dim.name}",))]


def test_a_hyper_residual_mixes_every_stream():
    """X'_k = sum_j B_jk X_j: a stream W_s x of distinct rows per stream is repeated along n after the mixing."""
    from tensor_engine.graph import Graph
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    stream = g.stream(g.linear(x, (n, d), "W_s"), "stream", depth=Mono.of(depth=1))
    xh = g.norm(stream, "xh", gain=False)
    c = g.act(g.linear(xh, (n,), "W_post"), "sigmoid", name="c")
    mixing = g.sinkhorn(g.linear(xh, (n, n), "W_res"), n, n, "B")
    branch = g.linear(g.norm(g.mix(c, stream, n, "read"), "ln"), d, "W_down")
    out = g.hyper_residual(stream, mixing, c, branch, "res")
    g.loss(g.linear(g.norm(g.mix(c, out, n, "collapse"), "ln_f"), vocab, "head"))
    assert "W_s" in lineage.repeated_along(provenance.init_provenance(g).lineage["res"], 0, 4)


@pytest.mark.parametrize(("transform", "shape", "spreads"), (
    (("pad", (1, 1), 0.0), ("batch", 2, 2, "width"), True),                      # the feature Dim padded
    (("pad", (1, 1), 0.0), ("batch", "width", 2, 2), False),                     # a fixed-size axis
    (("pad", (0, 0, 0, 0, 0, 0, 1, 1), 0.0), ("batch", "width", 2, 2), False),   # the batch axis
    (("interpolate", (2, 2)), ("batch", 2, "width", 2), True),              # the feature Dim resized
    (("interpolate", (2, 2)), ("batch", "width", 2, 2), False)))            # fixed-size spatial axes
def test_a_spatial_transform_spreads_only_a_moved_dim(transform, shape, spreads):
    """Lineage indexes the graph's Dims: padding or resizing one moves its entries, a batch or fixed-size axis not."""
    from tensor_engine.graph import Graph
    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W")
    out = g.spatial_transform(h, "t", transform, input_shape=tuple(width if a == "width" else a for a in shape))
    g.loss(g.linear(out, g.dim("out"), "W_out"), CROSS_ENTROPY)
    lineages = provenance.init_provenance(g).lineage
    spread = lineage.spread(lineages[h.name], out.dims)
    assert spread != lineages[h.name]
    assert lineages["t"] == (spread if spreads else lineages[h.name])


def test_an_unknown_spatial_transform_is_refused():
    from tensor_engine.graph import Graph
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W")
    g.loss(g.linear(g.spatial_transform(h, "t", ("shear", 1), input_shape=("batch", 4)), g.dim("out"), "W_out"),
           CROSS_ENTROPY)
    with pytest.raises(ValueError, match="unknown spatial transform"):
        provenance.init_provenance(g)


def _hourglass_skip(skip_branch):
    """`model_zoo.hourglass` with ``skip_branch(g, m, h)`` added to the skip ``h``."""
    from tensor_engine.graph import Graph
    g = Graph()
    outer, inner, d_in, d_out = g.dim("a", outer=1), g.dim("b", inner=1), g.dim("in"), g.dim("out")
    h = g.act(g.linear(g.act(g.linear(g.input("x", d_in), outer, "W_in"), "tanh"), outer, "W_a"), "tanh")
    m = g.act(g.linear(g.act(g.linear(h, inner, "merge"), "tanh"), inner, "W_b"), "tanh")
    g.loss(g.linear(g.act(g.add(skip_branch(g, m, h), h, "skip"), "tanh"), d_out, "W_out"), CROSS_ENTROPY)
    return g


HOURGLASS_DRAWS, HOURGLASS_LEVEL = 32, 1e-3


@pytest.mark.parametrize("skip_branch", (lambda g, m, h: g.linear(m, h.dims[0], "split"),
                                         lambda g, m, h: g.act(h, "tanh", "split")), ids=("hourglass", "no fresh map"))
def test_hourglass_skip_cancellation_is_stated_as_executed(skip_branch):
    """The skip's operands are found correlated (`NONCANCELLING` stated) exactly where their executed cross moment
    E[a_i b_i] is beyond its null over independent draws: split's fresh Gaussian weight makes it exactly zero."""
    from scipy.stats import t as student_t
    from tensor_engine.torch_model import AxisRatios
    from tensor_engine.validate import draw_inputs
    d = derive_for(_hourglass_skip(skip_branch), ADAM)
    a, b = (t.name for t in d.graph.tensors["skip"].producer.inputs)
    units = []
    for seed in range(HOURGLASS_DRAWS):
        torch.manual_seed(seed)
        model = GraphModel(d.graph, d, parameterize(d, ADAM),
                           Shape({"a": 32, "b": 32, "in": 8, "out": 8}, AxisRatios(), {})).double()
        torch.manual_seed(100 + seed)
        run = model(None, record=True, inputs=draw_inputs(model, 4, 3))[1]
        units.append(run[a][0].mul(run[b][0]).mean().item())
    units = torch.tensor(units)
    t = (units.mean() / (units.std() / units.numel() ** 0.5)).item()
    beyond = abs(t) > student_t.ppf(1 - HOURGLASS_LEVEL / 2, HOURGLASS_DRAWS - 1)
    assert any(s.name == NONCANCELLING.name for s in d.stated) == beyond, t
