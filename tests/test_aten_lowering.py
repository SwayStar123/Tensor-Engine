"""Calls no frontend arm reads, lowered to Core ATen and read as terms (`aten_lowering`): each definition over
existing leaves against the torch op it replaces, the registry's ATen keys, and coefficient probes (novel ops and
respellings)."""
import functools
import math
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, Graph, aten_lowering, core, derive_for, parameterize, trace
from tensor_engine.defn import correspondence, regions, term
from tensor_engine.defn.run import interpret
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import (Axis, Value, _Builder, _check_graph, _exact_record, _replay,
                                   _symbolic_trace)
from tensor_engine.objectives import CROSS_ENTROPY

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
_GRAPH = Graph()
_D = _GRAPH.dim("d", base_size=6)
_LABELS = (term.B, term.P, term.feature(_D))


@functools.cache
def _dim(sizes):
    """A fixed-count dim for a new feature axis of ``sizes``, as the frontend's `_Builder.dim`."""
    return _GRAPH.dim(f"n{sizes[0]}", base_size=sizes[0])


def _evaluate(fn, *xs):
    """``fn`` lowered and read as a term, executed by the engine's term interpreter."""
    gm = aten_lowering.lower(fn, [x.detach() for x in xs])
    out = aten_lowering.to_term([gm], [aten_lowering.Lowered(term.Input(_LABELS, i), list(_LABELS))
                                       for i in range(len(xs))], _dim)
    port = SimpleNamespace(dims=(_D,))
    output = SimpleNamespace(dims=tuple(lab.dim for lab in out.term.labels if lab.sort == term.FEATURE))
    op = SimpleNamespace(inputs=(port,) * len(xs), output=output, attrs={})
    return interpret(term.Defn(out.term), op, list(xs), None,
                     SimpleNamespace(dtype=torch.float64, size=lambda d: d.base_size))


# a torch call per `SCALAR` law and reduction; each is read by that law (`test_every_law_is_spot_checked`)
SPOT = {
    "add": lambda x, y: torch.add(x, y, alpha=-0.5), "sub": lambda x, y: torch.sub(x, 2.0, alpha=3),
    "mul": torch.mul, "div": lambda x, y: x / (y.abs() + 1), "neg": lambda x, y: -x, "cos": lambda x, y: x.cos(),
    "rsqrt": lambda x, y: (x * x + 1).rsqrt(), "reciprocal": lambda x, y: (x * x + 1).reciprocal(),
    "log": lambda x, y: (x * x + 1).log(), "expm1": lambda x, y: x.expm1(), "sinh": lambda x, y: x.sinh(),
    "cosh": lambda x, y: x.cosh(), "elu": lambda x, y: F.elu(x, 0.7), "selu": lambda x, y: F.selu(x),
    "elu_input_scale": lambda x, y: torch.ops.aten.elu(x, 0.7, 1.0, 2.0),
    "elu_negative_input_scale": lambda x, y: torch.ops.aten.elu(x, 0.7, 1.0, -1.0),
    "hardtanh": lambda x, y: F.hardtanh(x, -0.5, 1.5), "clamp": lambda x, y: x.clamp(-1, 0.5),
    "clamp_tensor": lambda x, y: x.clamp(min=y), "maximum": torch.maximum, "minimum": torch.minimum,
    "pow": lambda x, y: x ** 3, "pow_base": lambda x, y: 3 ** x, "clone": lambda x, y: x.clone(),
    "detach": lambda x, y: x * x.detach(), "sum": lambda x, y: x.sum(-1, keepdim=True) * y,
    "mean": lambda x, y: x - x.mean(-1, keepdim=True), "mean_two_axes": lambda x, y: x.mean((1, 2)),
    "amax": lambda x, y: x - x.amax(-1, keepdim=True),
    "amin": lambda x, y: x.amin(-1), "var": lambda x, y: x.var(-1, keepdim=True),
    "var0": lambda x, y: x.var(-1, correction=0),
    # step leaves: a bool is its 0/1 indicator, rounding is the identity plus a bounded residual, both with zero VJP
    "gt": lambda x, y: x * (x > y), "lt": lambda x, y: x * (x < 0.3), "ge": lambda x, y: y * (x >= y),
    "le": lambda x, y: x * (x <= y), "eq": lambda x, y: x * (x.round() == y.round()),
    "ne": lambda x, y: x * (x.round() != y.round()), "_to_copy": lambda x, y: x * (x > y).to(x.dtype),
    "scalar_tensor": lambda x, y: torch.where(x > y, x, 0.5), "where": lambda x, y: torch.where(x > 0, x.cos(), y),
    "sign": lambda x, y: x * x.sign() + y.sign(), "floor": lambda x, y: x + x.floor(),
    "ceil": lambda x, y: x * x.ceil(),
    "trunc": lambda x, y: x - x.trunc(), "round": lambda x, y: x + (3 * x).round(),
    "div_rounding": lambda x, y: x + torch.div(x, y.abs() + 1, rounding_mode="floor"),
    "fmod": lambda x, y: torch.fmod(x, y.abs() + 0.5), "remainder": lambda x, y: torch.remainder(x, y.abs() + 0.5),
    "heaviside": lambda x, y: x * torch.heaviside(y.detach(), x.detach().abs()),
    "logical_and": lambda x, y: x * torch.logical_and(x > 0, y),
    "logical_or": lambda x, y: x * torch.logical_or(x, y > 0),
    "logical_xor": lambda x, y: x * torch.logical_xor(x > 0, y > 0),
    "logical_not": lambda x, y: x * torch.logical_not(x),
    "bitwise_and": lambda x, y: x * ((x > 0) & (y > 0)), "bitwise_or": lambda x, y: x * ((x > 0) | (y > 0)),
    "bitwise_xor": lambda x, y: x * ((x > 0) ^ (y > 0)), "bitwise_not": lambda x, y: x * ~(x > y),
    "any": lambda x, y: x * (x > 1).any(-1, keepdim=True) + y.any(-1, keepdim=True),
    "pow_tensors": lambda x, y: (x * x + 1) ** y, "erf": lambda x, y: x.erf(),
    "asinh": lambda x, y: x.asinh(), "log1p": lambda x, y: (x * x).log1p(), "log2": lambda x, y: (x * x + 1).log2(),
    "log10": lambda x, y: (x * x + 1).log10(), "atanh": lambda x, y: (x / 3).atanh(),
    "acosh": lambda x, y: (x * x + 1.5).acosh(), "atan": lambda x, y: x.atan(),
    "asin": lambda x, y: (x.tanh() * 0.9).asin(), "acos": lambda x, y: (x.tanh() * 0.9).acos(),
    "_log_softmax": lambda x, y: x.log_softmax(-1),
    "aliased_write": lambda x, y: _aliased_write(x),
    # arithmetic on bools is torch's logical one: a sum saturates
    "bool_add": lambda x, y: x * ((x > 0) + (y > 0)), "bool_mul": lambda x, y: x * ((x > 0) * (y > 0)),
    "bool_max": lambda x, y: x * torch.maximum(x > 0, y > 0),
}


@pytest.mark.parametrize("case", SPOT)
def test_definitions_match_the_torch_op(case):
    """Each definition over existing leaves (`SCALAR`, `_reduce`) has torch's value and VJP off its kinks."""
    gen = torch.Generator().manual_seed(0)
    xs = [(torch.randn(2, 3, 6, generator=gen, dtype=torch.float64) + 0.05).requires_grad_() for _ in range(2)]
    got, want = _evaluate(SPOT[case], *xs), SPOT[case](*xs)
    want = want.reshape(got.shape)          # a kept reduced axis is a label the term lacks
    cotangent = torch.randn_like(want)
    torch.testing.assert_close(got, want)
    for a, b in zip(torch.autograd.grad(got, xs, cotangent, allow_unused=True, materialize_grads=True),
                    torch.autograd.grad(want, xs, cotangent, allow_unused=True, materialize_grads=True)):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("body", [lambda x: x - x.mean(1, keepdim=True), lambda x: x.var(1, correction=0)])
def test_a_reduced_position_axis_is_not_broadcast_back(body):
    """A `Bc` from a position axis to itself would read as a peer broadcast, which rules strip."""
    with pytest.raises(FrontendError, match="a broadcast along the non-feature axis"):
        _evaluate(body, torch.randn(2, 3, 6))


@pytest.mark.parametrize("body", [
    lambda v: v.clamp(-1, 0.5), lambda v: v.clamp(min=-1), lambda v: v.clamp(max=0.5), lambda v: (v * 1).clamp_(-1, 0.5),
    lambda v: F.hardtanh(v, -1, 0.5), lambda v: F.hardtanh(v * 1, -1, 0.5, inplace=True)])
def test_a_clamp_tie_splits_the_gradient_as_its_premise_states(body):
    """At an input exactly on a Scalar bound the lowered clamp passes 1/2 where torch's passes none or all
    (`aten_lowering.TIES`); off the bounds it is torch's."""
    x = torch.randn(2, 3, 6, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    x[..., 0], x[..., 1] = -1.0, 0.5
    x.requires_grad_()
    gm = aten_lowering.lower(body, [x.detach()])
    assert aten_lowering.to_term([gm], [aten_lowering.Lowered(term.Input(_LABELS, 0), list(_LABELS))], _dim).stated == {
        aten_lowering.TIES}
    got, want = _evaluate(body, x), body(x)
    torch.testing.assert_close(got, want)
    tie = (x == -1) | (x == 0.5)
    (law,), (native,) = torch.autograd.grad(got.sum(), x), torch.autograd.grad(want.sum(), x)
    split = law[tie] == 0.5
    assert split.any() and ((native[tie] == 0) | (native[tie] == 1))[split].all()
    assert (law[tie] == native[tie])[~split].all()      # the bound a one-sided clamp lacks
    torch.testing.assert_close(law[~tie], native[~tie])


def test_a_sum_in_bool_is_refused():
    """torch's saturates at True where the sum law counts."""
    gm = aten_lowering.lower(lambda v: v * (v > 0).sum(-1, keepdim=True, dtype=torch.bool), [torch.ones(2, 3, 6)])
    with pytest.raises(FrontendError, match="or in bool"):
        aten_lowering.to_term([gm], [aten_lowering.Lowered(term.Input(_LABELS, 0), list(_LABELS))], _dim)


@pytest.mark.parametrize("argument", ["self", "x"])
def test_a_law_is_read_for_an_aten_op_only(argument):
    """An op of another namespace named as a law's packet (here the zero-gradient `round`) is refused."""
    name = f"te_lowering_{argument}::round"
    torch.library.define(name, f"(Tensor {argument}) -> Tensor")
    torch.library.impl(name, "default")(lambda v: v * 3)
    torch.library.register_fake(name)(torch.empty_like)
    op = getattr(torch.ops, name.split("::")[0]).round
    gm = aten_lowering.lower(lambda v: op(v), [torch.randn(2, 3, 6)])
    with pytest.raises(FrontendError, match=r"round.default \(Core ATen\) has no scalar law"):
        aten_lowering.to_term([gm], [aten_lowering.Lowered(term.Input(_LABELS, 0), list(_LABELS))], _dim)


@pytest.mark.parametrize("body", [
    lambda x, c: c * 2, lambda x, c: x + c.sum(), lambda x, c: x + c.sum(-1, keepdim=True),
    lambda x, c: x * c.mean(-1, keepdim=True), lambda x, c: x + c.view(18).view(3, 6), lambda x, c: x + c.permute(1, 0).T,
    lambda x, c: x + c.select(0, 0), lambda x, c: x + c.expand(2, 3, 6), lambda x, c: torch.matmul(x, c.T)])
def test_an_operand_whose_term_lacks_its_torch_axes_is_refused(body):
    """A literal standing for a tensor of extents above 1 has no axes to reduce or broadcast."""
    gm = aten_lowering.lower(body, [torch.randn(2, 3, 6), torch.full((3, 6), 2.0)])
    operands = [aten_lowering.Lowered(term.Input(_LABELS, 0), list(_LABELS)),
                aten_lowering.Lowered(aten_lowering.literal(2.0), [])]
    with pytest.raises(FrontendError, match=r"labels 0 of the axes of its torch shape \[3, 6\]"):
        aten_lowering.to_term([gm], operands, _dim)


def test_signature_reads_a_tensor_constant_by_value():
    tables = torch.tensor([1.0, 2, 3]), torch.tensor([1.0, 2, 4])
    graphs = [aten_lowering.lower(lambda v: v + tables[k], [torch.randn(3)]) for k in range(2)]
    assert aten_lowering.signature(graphs[0]) != aten_lowering.signature(graphs[1])


# a torch call per index-only law (`aten_lowering.INDEX`), each certified by the core's `index.table`
INDEX_SPOT = {
    "view": lambda x: torch.ops.aten._unsafe_view(x, [2, 3, 3, 2]),     # Core ATen decomposes it to a view
    "permute": lambda x: x.view(2, 3, 2, 3).permute(0, 1, 3, 2), "unsqueeze": lambda x: x.unsqueeze(2) * 2,
    "squeeze": lambda x: (x.unsqueeze(-1) * 2).squeeze(-1), "expand": lambda x: x.unsqueeze(2).expand(2, 3, 4, 6),
    "select": lambda x: x.view(2, 3, 2, 3).select(-1, 1), "alias": torch.ops.aten.alias,
}


@pytest.mark.parametrize("case", INDEX_SPOT)
def test_index_laws_read_what_torch_reads(case):
    """The engine's executor runs the certified moves: torch's values and VJP (the core certifies the index map, this
    checks the term interpreter's `Move` execution against torch's op)."""
    x = torch.randn(2, 3, 6, generator=torch.Generator().manual_seed(0), dtype=torch.float64, requires_grad=True)
    got, want = _evaluate(INDEX_SPOT[case], x), INDEX_SPOT[case](x)
    torch.testing.assert_close(got.reshape(-1), want.reshape(-1))
    cotangent = torch.randn(want.shape, dtype=torch.float64)
    torch.testing.assert_close(torch.autograd.grad(got, x, cotangent.reshape(got.shape))[0],
                               torch.autograd.grad(want, x, cotangent)[0])


def test_every_index_law_is_spot_checked():
    seen = set()
    for fn in INDEX_SPOT.values():
        gm = aten_lowering.lower(fn, [torch.randn(2, 3, 6)])
        seen |= {n.target for n in gm.graph.nodes if n.op == "call_function"}
    assert set(aten_lowering.INDEX) <= seen


def test_every_law_is_spot_checked():
    """A new `SCALAR` law or reduction joins `SPOT`: its torch spelling lowers to it."""
    seen = set()
    for fn in SPOT.values():
        gm = aten_lowering.lower(fn, [torch.randn(2, 3, 6)] * 2)
        seen |= {aten_lowering.packet(n.target) for n in gm.graph.nodes if n.op == "call_function"}
    assert set(aten_lowering.SCALAR) | set(aten_lowering.REDUCTIONS) | set(aten_lowering.NORMALISERS) <= seen


def test_registered_activations_keep_their_registry_name():
    """An activation's public spelling lowers to the one ATen call the registry keys it by, at its options; a family
    member to the member at its parameter."""
    assert {name: key for key, name in aten_lowering.registered().items()}.items() >= {
        "relu6": ("hardtanh", (("max_val", 6), ("min_val", 0))), "gelu_tanh": ("gelu", (("approximate", "tanh"),)),
        "silu": ("silu", ()), "leaky_relu": ("leaky_relu", ())}.items()
    for fn, name in ((lambda x: F.leaky_relu(x, 0.2), "leaky_relu@0.2"), (lambda x: F.relu6(x), "relu6"),
                     (lambda x: F.silu(x), "silu"),
                     (lambda x: F.gelu(x, approximate="tanh"), "gelu_tanh")):
        call, = (n for n in aten_lowering.lower(fn, [torch.randn(4)]).graph.nodes if n.op == "call_function")
        assert aten_lowering.activation(call) == name


class _Net(nn.Module):
    """``body`` of one or two projections of the input, read out."""

    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.inputs = nn.ModuleList(nn.Linear(8, width) for _ in range(body.__code__.co_argcount))
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        return self.out(self.body(*(linear(x) for linear in self.inputs)))


def _rules(body):
    traced = trace(lambda width: _Net(width, body), lambda m: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"},
                   objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    assert not d.issues and not d.unsound
    return {name: tuple(getattr(r, c) for c in COEFFICIENTS) for name, r in parameterize(d, ADAM).items()}


def _relu_exp(x):
    r = torch.relu(x)
    return r + torch.exp(x - r) - 1


def _grouped(a):
    """The width as (width / 4, 4): a fixed-count trailing axis."""
    return a.view(*a.shape[:-1], -1, 4)


def _centred(a, dims):
    return a - a.mean(dims, keepdim=True)


_ATEN = torch.ops.aten      # an ATen call no frontend arm reads: always lowered


def _aliased_write(x):
    """An in-place write seen through a view taken before it."""
    base = x * 1
    view = base.view(x.shape)
    base.add_(1)
    return view * 2


def _fold(pair, g):
    """``pair`` folded over the trailing axis of four, kept as a singleton."""
    picks = [g.select(-1, i) for i in range(4)]
    return pair(pair(picks[0], picks[1]), pair(picks[2], picks[3])).unsqueeze(-1)


def _inside(a):
    """A value in [-1/2, 1/2] by its scalar definition."""
    return torch.sigmoid(a) - 0.5


# (lowered spelling, a spelling the shipped arms trace); each pair derives the same rules
SAME = {
    "mean": (lambda a: a - _ATEN.mean.dim(a, [-1], True), lambda a: _centred(a, -1)),
    "mean_as_sum": (lambda a: a - _ATEN.mean.dim(a, [-1], True), lambda a: a - a.sum(-1, keepdim=True) / a.shape[-1]),
    "var": (lambda a: a * torch.var(a, -1, keepdim=True, correction=0),
            lambda a: a * (_centred(a, -1) ** 2).mean(-1, keepdim=True)),
    "centre_two_axes": (lambda a: (_grouped(a) - _ATEN.mean.dim(_grouped(a), [-2, -1], True)).flatten(-2),
                        lambda a: _centred(_grouped(a), (-2, -1)).flatten(-2)),
    "var_two_axes": (lambda a: (_grouped(a) * torch.var(_grouped(a), (-2, -1), keepdim=True, correction=0)).flatten(-2),
                     lambda a: (_grouped(a) * (_centred(_grouped(a), (-2, -1)) ** 2).mean((-2, -1), keepdim=True))
                     .flatten(-2)),
    "expm1": (lambda a: torch.expm1(a), lambda a: torch.exp(a) - 1),
    "sinh": (lambda a: torch.sinh(a), lambda a: (torch.exp(a) - torch.exp(-a)) / 2),
    "cosh": (lambda a: torch.cosh(a), lambda a: (torch.exp(a) + torch.exp(-a)) / 2),
    "elu": (lambda a: F.elu(a), _relu_exp),
    "gelu": (lambda a: a * (1 + torch.erf(a / math.sqrt(2))) / 2, lambda a: F.gelu(a)),
    "maximum": (lambda a, b: torch.maximum(a, b), lambda a, b: (a + b + (a - b).abs()) / 2),
    "minimum": (lambda a, b: torch.minimum(a, b), lambda a, b: -torch.maximum(-a, -b)),
    # a mask selects: its value reads through the step leaves, its gradient flows to the selected branch only
    "gate": (lambda a: a * (a > 0), lambda a: torch.relu(a)),
    "where": (lambda a: torch.where(a > 0, a, 0.0), lambda a: torch.relu(a)),
    "leaky": (lambda a: torch.where(a > 0, a, 0.1 * a), lambda a: F.leaky_relu(a, 0.1)),
    "sign": (lambda a: a * torch.sign(a), lambda a: a.abs()),
    "and": (lambda a, b: a * torch.logical_and(a > 0, b > 0) + b, lambda a, b: a * (a > 0) * (b > 0) + b),
    # a domain the chart certifies on the scalar definitions producing the input (`regions.ground`)
    "log1p": (lambda a: torch.log1p(torch.exp(a)), lambda a: F.softplus(a)),
    "log2": (lambda a: torch.log2(torch.sigmoid(a) + 1), lambda a: torch.log(torch.sigmoid(a) + 1) / math.log(2)),
    "log10": (lambda a: torch.log10(a * a + 1), lambda a: torch.log(a * a + 1) / math.log(10)),
    "rsqrt": (lambda a: torch.rsqrt(1 + a * a), lambda a: (1 + a * a) ** -0.5),
    # a fold over a fixed-count axis is its pairwise law on the literal picks
    "amax": (lambda a: (_grouped(a) - torch.amax(_grouped(a), -1, keepdim=True)).flatten(-2),
             lambda a: (_grouped(a) - _fold(lambda u, v: (u + v + (u - v).abs()) / 2, _grouped(a))).flatten(-2)),
    "log_softmax": (lambda a: torch.log_softmax(_grouped(a), -1).flatten(-2),
                    lambda a: (_grouped(a) - _fold(lambda u, v: u + F.softplus(v - u), _grouped(a))).flatten(-2)),
}


@pytest.mark.parametrize("case", SAME)
def test_lowered_ops_derive_as_their_spelled_out_forms(case):
    lowered, spelled = SAME[case]
    assert _rules(lowered) == _rules(spelled)


@pytest.mark.parametrize("body", [
    lambda a: torch.asin(_inside(a)), lambda a: torch.acos(_inside(a)), lambda a: torch.atanh(_inside(a)),
    lambda a: torch.acosh(torch.sigmoid(a) + 1.5),
    lambda a: a + a.unsqueeze(-1).amax(-1),         # a reduced singleton axis is dropped
])
def test_a_domain_law_derives_on_an_input_its_definition_bounds(body):
    """Their spelled-out forms negate through the engine's multiplier, which bounds do not cross (`regions.ground`)."""
    _rules(body)


def test_a_pulled_back_region_leaves_the_other_readers_of_its_input():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    s = g.act(h, "sigmoid", "s")
    here, there = (term.B, term.P, *term.features(h.dims)), (term.B, term.P, term.feature(d, ":e"))
    out = term.Ein((*here, there[-1]), (term.co("log", term.Input(here, 0)), term.Input(there, 0)))
    pulled, inputs = regions.ground(out, [s])
    read = {x.labels: inputs[x.index] for x in term.walk(pulled) if isinstance(x, term.Input)}
    assert read == {here: h, there: s}


def _heads(a):
    return _ATEN.view(a, [a.shape[0], a.shape[1], -1, 4])


def _pair(a):
    return _ATEN.view(a, [a.shape[0], a.shape[1], 2, -1])


def _copies(n):
    """A body summing a softmax over n literal copies of each group of 4 features."""
    return lambda a: torch.softmax(_ATEN.expand(_ATEN.unsqueeze(_grouped(a), 3), [a.shape[0], a.shape[1], -1, n, 4]),
                                   -1).sum(3).flatten(-2)


def _halves(a):
    return a.unflatten(-1, (2, -1))


# index-only calls certified by the core's `index.table` (respellings of shipped arms, then novel layouts each against
# an arm spelling of the same computation)
INDEX = {
    "head_split_view": (lambda a: _ATEN.view(_centred(_heads(a), -1), [a.shape[0], a.shape[1], -1]),
                        lambda a: _centred(_grouped(a), -1).flatten(-2)),
    "head_split_permute": (lambda a: _ATEN.permute(_centred(_ATEN.permute(_heads(a), [0, 2, 1, 3]), -1),
                                                   [0, 2, 1, 3]).flatten(-2),
                           lambda a: _centred(_grouped(a).transpose(1, 2), -1).transpose(1, 2).flatten(-2)),
    "swapaxes": (lambda a: torch.swapaxes(torch.softmax(torch.swapaxes(_grouped(a), 1, 2), -1), 1, 2).flatten(-2),
                 lambda a: torch.softmax(_grouped(a).transpose(1, 2), -1).transpose(1, 2).flatten(-2)),
    "select_pair": (lambda a: torch.cat([_ATEN.select(_pair(a), 2, 0) * torch.sigmoid(_ATEN.select(_pair(a), 2, 1)),
                                         _ATEN.select(_pair(a), 2, 1)], -1),
                    lambda a: torch.cat([_halves(a)[:, :, 0] * torch.sigmoid(_halves(a)[:, :, 1]),
                                         _halves(a)[:, :, 1]], -1)),
    "expand_sum": (lambda a: torch.softmax(_ATEN.expand(_ATEN.unsqueeze(_grouped(a), 3),
                                                        [a.shape[0], a.shape[1], -1, 3, 4]), -1).sum(3).flatten(-2),
                   lambda a: (3 * torch.softmax(_grouped(a), -1)).flatten(-2)),
    # no arm reorders two feature axes: a softmax over strided groups of width / 4 against one over contiguous groups
    "feature_transpose": (lambda a: torch.softmax(_ATEN.permute(_grouped(a), [0, 1, 3, 2]), -1).transpose(-1, -2)
                          .flatten(-2), lambda a: torch.softmax(a.view(*a.shape[:-1], 4, -1), -1).flatten(-2)),
    "select_gate": (lambda a: a * torch.sigmoid(_ATEN.select(_pair(a), 2, 1)).repeat_interleave(2, -1),
                    lambda a: a * torch.sigmoid(_halves(a)[:, :, 1]).repeat_interleave(2, -1)),
    "expand_copies": (lambda a: (_ATEN.expand(_ATEN.unsqueeze(_grouped(a), 3), [a.shape[0], a.shape[1], -1, 3, 4])
                                 * torch.softmax(_grouped(a), -1).unsqueeze(3)).mean(3).flatten(-2),
                      lambda a: (_grouped(a).unsqueeze(3).expand(-1, -1, -1, 3, -1)
                                 * torch.softmax(_grouped(a), -1).unsqueeze(3)).mean(3).flatten(-2)),
    "unsqueeze_squeeze": (lambda a: _ATEN.squeeze.dim(_ATEN.unsqueeze(a, 2) * 2, 2), lambda a: a * 2),
}


@pytest.mark.parametrize("case", INDEX)
def test_index_only_calls_derive_as_their_arm_spellings(case):
    lowered, spelled = INDEX[case]
    assert _rules(lowered) == _rules(spelled)


@pytest.mark.parametrize("body,reason", [
    (lambda a: a * _ATEN.slice(_grouped(a), 3, 0, 2).sum(-1).repeat_interleave(4, -1),
     r"aten\.slice\.Tensor \(Core ATen\) has no scalar law"),
    (lambda a: a * _ATEN.view(a, [a.shape[0], -1]).mean(-1, keepdim=True).unsqueeze(1),
     r"a view regrouping the batch or a position axis"),
    (lambda a: _ATEN.view(_centred(_ATEN.view(a, [2, 5, -1, 4]), -1), [2, 5, -1]),
     r"does not certify its proposed index map Move at the build of operand shape \[5, 5, 8\]"),
    (lambda a: a * _ATEN.select(_pair(a), 2, a.shape[1] - 4).repeat_interleave(2, -1),
     r"sub is computed from the runtime position extent"),
    *((_copies(n), rf"copies {n} times along a new axis, a batch or position") for n in (2, 5)),
])
def test_index_only_calls_off_the_certified_maps_are_refused(body, reason):
    """Slices have no law yet; a view merging the batch or a position axis, a shape baked at the traced extents (its
    map refused at a replayed batch extent) and an index computed from an extent are not index maps of the shipped
    kind, nor is a copy count equal to the trace's batch or position extent."""
    with pytest.raises(FrontendError, match=reason):
        _rules(body)


_A3, _B2 = term.feature(_dim((3,))), term.feature(_dim((2,)))


def _index_table(out_labels):
    """The core's `index.table` reply for ``Bc``-copying a 3-entry feature along a 2-entry one against the identity
    table of an output whose torch axes carry ``out_labels``."""
    from tensor_engine.defn import reads
    t = term.move([_A3, _B2], term.Bc(_B2, _B2.dim), term.Input((_A3,), 0))
    wire, labels = reads.valued(SimpleNamespace(inputs=[SimpleNamespace(dims=(_A3.dim,))],
                                                output=SimpleNamespace(dims=(_A3.dim, _B2.dim)), attrs={}),
                                term.Defn(t), "")
    extents = {_A3: 3, _B2: 2}
    entries = [k // 2 if _B2 in out_labels else k for k in range(math.prod(extents[lab] for lab in out_labels))]
    return core.ask(" ".join(["index.table" + wire, str(len(labels)), *(str(extents[lab]) for lab in labels),
                              str(len(out_labels)), *(f"{labels.index(lab)} {extents[lab]}" for lab in out_labels),
                              "1", f"1 {labels.index(_A3)} 3", str(len(entries)), *(f"0 {k}" for k in entries)]))


def test_the_index_table_refuses_a_term_with_an_axis_the_output_lacks():
    """`check_sound` ties the term's labels to the output's: a copy along a second axis the output lacks is refused
    (the check before read only its 0-slice), the same copy onto an output with that axis certified."""
    assert _index_table((_A3,)) == "0"
    assert _index_table((_A3, _B2)) == "1"


def test_a_feature_regroup_executes_as_a_reshape_only_in_place():
    """(a, b, c) viewed as (o, c) regroups (a, b) into o in place (`reshape.regrouped`) and executes as a row-major
    reshape; the same regroup labelled (c, o) would need a permute first and is refused."""
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.reshape import regrouped
    g = Graph()
    dims = [g.dim(name, base_size=n) for name, n in (("a", 2), ("b", 3), ("c", 4), ("o", 6))]
    a, b, c, o = term.features(tuple(dims))
    x = g.input("x", tuple(dims[:3]), encoding="dense")
    in_place = regrouped(term.Input((term.B, term.P, a, b, c), 0), tuple(dims[:3]), (dims[3], dims[2]),
                         (o, c), (dims[3], dims[2]))
    assert in_place.labels[2:] == (o, c)
    assert g.define(term.Defn(in_place), [x], "regrouped").dims == (dims[3], dims[2])
    moved = term.move((term.B, term.P, c, o), in_place.ix, in_place.args[0])
    with pytest.raises(DerivationError, match="a feature regroup in place"):
        g.define(term.Defn(moved), [x], "moved")


class _Block(nn.Module):
    def __init__(self, width, body):
        super().__init__()
        self.body, self.a, self.b = body, nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, h):
        return h + self.b(self.body(self.a(h)))


class _Stack(nn.Module):
    """A residual stack of ``depth`` blocks applying ``body`` between two projections."""

    def __init__(self, width, depth, body):
        super().__init__()
        self.inp, self.out = nn.Linear(8, width), nn.Linear(width, 4)
        self.blocks = nn.ModuleList(_Block(width, body) for _ in range(depth))

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


def _depth_rules(body):
    traced = trace(lambda width, depth: _Stack(width, depth, body), lambda m: (torch.randn(2, 5, 8),), None,
                   {"x": "BTF"}, objective=CROSS_ENTROPY, axes={"width": (8, 16), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    assert not d.issues and not d.unsound
    return {name: tuple(getattr(r, c) for c in COEFFICIENTS) for name, r in parameterize(d, ADAM).items()}


def test_a_gate_by_an_indicator_in_a_residual_stack_derives_as_relu():
    """x 1[x > 0] with a depth axis: the indicator's O(1) change row (it reads no continuity at 0) loosens no block's
    rules, and its unit change term reaches the LP as an affine row (it once crashed `read_vars`)."""
    assert _depth_rules(lambda a: a * (a > 0)) == _depth_rules(torch.relu)


@pytest.mark.parametrize("body,reason", [
    (lambda a: a - torch.amin(a, -1, keepdim=True), r"amin .*input law's tail \(a logarithmic order statistic\)"),
    (lambda a: torch.exp(a - torch.amax(a, -1, keepdim=True)), r"amax .*input law's tail"),
    (lambda a: a - torch.amax(a, 1, keepdim=True), r"amax .*a maximum over a position axis"),
    (lambda a: a.view(*a.shape[:-1], -1, 32).amax(-1), r"amax .*a maximum over 32 entries: a pairwise fold"),
    (lambda a: torch.log_softmax(a, -1), r"log_softmax .*a log-sum-exp over a count that differs between builds"),
    (lambda a: a * torch.var(a, -1, keepdim=True), r"var .*extent-dependent n / \(n - c\)"),
    (lambda a: (_grouped(a) * torch.var(_grouped(a), -1, keepdim=True)).flatten(-2),
     r"var .*need a literal represented exactly by the binary64 reference executor"),
    # x ** y is exp(y log x): log's domain needs x > 0, which the chart cannot read off a raw input
    (lambda a, b: a ** b, r"pow .*Co\(log\).*need a value and derivative in the verified scalar chart calculus"),
    (lambda a: torch.log(a), r"log .*need a value and derivative in the verified scalar chart calculus"),
    # a domain is certified on the scalar definitions producing the input, never on an input law or across the
    # engine's multiplier (a literal scale is one: its value is the derivation's)
    (lambda a: torch.asin(a), r"asin .*Co\(sqrt\).*certified neither on this term nor on the scalar "
                              r"definitions producing"),
    (lambda a: torch.asin(torch.tanh(a) * 0.5), r"asin .*Co\(sqrt\).*certified neither on this term .* producing mul"),
    (lambda a: torch.atanh(torch.tanh(a)), r"atanh .*Co\(log\).*certified neither on this term .* producing tanh"),
    (lambda a: torch.acosh(a * a + 0.5), r"acosh .*Co\(sqrt\).*certified neither on this term .* producing add"),
    (lambda a: torch.log(F.softplus(a) + 1), r"log .*Co\(log\).*certified neither on this term .* producing add"),
    (lambda a: 2 ** a, r"Co\(exp\).*bounded range law for a computed argument"),
    (lambda a: torch.tan(a), r"aten\.tan\.default \(Core ATen\) has no scalar law"),
    # where's c x + (1 - c) y is exact at finite branches only: an unselected entry outside log's or the reciprocal's
    # domain gives 0 NaN, so the safe-log and safe-divide idioms are refused by those leaves' domains
    (lambda a: torch.where(a > 0, a.log(), 0.0), r"log .*need a value and derivative in the verified scalar chart"),
    (lambda a, b: torch.where(b != 0, b.reciprocal(), 0.0) * a,
     r"reciprocal .*need a value and derivative in the verified scalar chart"),
    (lambda a, b: torch.where(b != 0, a / b, 0.0), r"truediv: division of two tensors is not supported"),
    # a comparison reads the indicator of a difference, exact on reals only: an infinite literal is refused
    (lambda a: a * (a < math.inf), r"lt .*the non-finite literal inf: a term states finite rationals only"),
    (lambda a: a * F.one_hot(a.argmax(-1), a.shape[-1]), r"aten\.argmax\.default \(Core ATen\) has no scalar law"),
    (lambda a: F.elu(a, alpha=a.shape[1]), r"elu: getitem is computed from the runtime position extent"),
    (lambda a, b: a.shape[1] ** b, r"pow_1: getitem is computed from the runtime position extent"),
    (lambda a: F.elu(a, alpha=a.shape[0]), r"elu: getitem is computed from the runtime batch extent"),
    (lambda a, b: a.shape[0] ** b, r"pow_1: getitem is computed from the runtime batch extent"),
    (lambda a: a / a.shape[0], r"truediv: getitem is computed from the runtime batch extent"),
    (lambda a: torch.maximum(a, torch.tensor(-math.inf)), r"maximum lowered to Core ATen reads .*, a fixed table whose entries are not one finite literal"),
    *[(body, r"maximum: \w+ is computed from the runtime batch extent") for body in (
        lambda a: torch.maximum(a, a.new_full((), a.shape[0])),
        lambda a: torch.maximum(a, torch.ones(()) * a.shape[0]),
        lambda a: torch.maximum(a, torch.ones(a.shape[0]).sum()),
        lambda a: torch.maximum(a, torch.ones_like(a).sum()),
        lambda a: torch.maximum(a, torch.arange(a.shape[0]).sum()))],
    *[(body, r"maximum: \w+ is computed from the runtime position extent") for body in (
        lambda a: torch.maximum(a, torch.ones(a.shape[1]).sum()),
        lambda a: torch.maximum(a, (torch.arange(a.shape[1]) + 0).sum()))],
    (lambda a: torch.maximum(a, a.new_full((), a.shape[1])), r"new_full: getitem is computed from the runtime position"),
    *[(body, r"\w+: \w+ is computed from the runtime batch extent") for body in (     # the arithmetic arms' tables
        lambda a: a / a.new_full((), a.shape[0]), lambda a: a * (torch.ones(()) * a.shape[0]),
        lambda a: a + torch.ones(a.shape[0]).sum(),
        lambda a: a * torch.ones(a.shape[0]).cumsum(0).reshape(-1, 1, 1),      # a batch-index table: not equivariant
        lambda a: a.masked_fill(torch.ones(1, 1, 1, dtype=torch.bool), torch.numel(a)),     # the literal path's scalars
        lambda a: torch.where(torch.ones(1, 1, 1, dtype=torch.bool), a, torch.numel(a) * 2))],
    *[(body, r"Co\(abs\).*across a registry boundary") for body in (     # the table is certified and read
        lambda a: torch.maximum(a, torch.zeros_like(a)), lambda a: torch.maximum(a, torch.zeros_like(a) + 1),
        lambda a: torch.maximum(a, torch.zeros_like(a).float()), lambda a: torch.maximum(a, torch.tensor(0.5)))],
    *[(body, r"random draw") for body in (     # one sample of a draw is not a constant
        lambda a: a * torch.bernoulli(torch.full((), 0.5)),
        lambda a: torch.maximum(a, torch.poisson(torch.full((), 4.0))),
        lambda a: a / a.new_full((), torch.rand(()).item()),
        lambda a: torch.maximum(a, a.new_full((), torch.rand(()).item())))],
    # copies sized by a runtime extent, however spelled, onto an axis the value does not give that role
    *[(body, r"by the batch extent are the batch axis only for an inserted size-1 axis .* of a value with no batch "
       r"axis") for body in (
        lambda a: a[:, :, None].expand(-1, -1, a.shape[0], -1).sum(2),
        lambda a: a.unsqueeze(2).repeat(1, 1, a.shape[0], 1).mean(2),
        lambda a: a.unsqueeze(2).repeat_interleave(a.shape[0], dim=2).sum(2),
        lambda a: a.unsqueeze(2).expand(-1, -1, a.new_ones(a.shape[0]).sum().long().item(), -1).sum(2))],
    *[(body, r"sizes output axis 2 by the runtime batch extent, but it is traced as a feat axis") for body in (
        lambda a: a * a.sum(-1, keepdim=True).repeat(1, 1, a.shape[0]).sum(-1, keepdim=True),
        lambda a: a * a.sum(-1, keepdim=True).expand(torch.ones(a.shape[0], a.shape[1], a.shape[0]).shape)
        .sum(-1, keepdim=True),
        lambda a: a * a.sum(-1, keepdim=True).repeat_interleave(torch.full((), a.shape[0]), dim=-1)
        .sum(-1, keepdim=True))],
    *[(body, r"sizes output axis 2 by the runtime position extent, but it is traced as a feat axis") for body in (
        lambda a: a * a.sum(-1, keepdim=True).expand(-1, -1, a.shape[1]).sum(-1, keepdim=True),
        lambda a: a.repeat_interleave(a.shape[1], dim=-1).sum(-1, keepdim=True) * a)],
    (lambda a: a * a.sum(-1, keepdim=True).expand(-1, -1, a.shape[0] * a.shape[1]).sum(-1, keepdim=True),
     r"output axis 2 is not the source's.* changes with the runtime batch and position extent"),
    (lambda a: a * a.sum(-1, keepdim=True).expand(-1, -1, a.shape[0] + 1).sum(-1, keepdim=True),
     r"output axis 2 is not the source's.* changes with the runtime batch extent"),
])
def test_lowered_ops_without_a_law_are_refused_naming_it(body, reason):
    with pytest.raises(FrontendError, match=reason):
        _rules(body)


class _Attention(nn.Module):
    """Attention over the projected input: ``scores`` of ``heads`` query-key pairs softmaxed and mixed into the values by ``mix``."""

    def __init__(self, width, scores, mix, heads):
        super().__init__()
        self.scores, self.mix = scores, mix
        self.inp, self.out, self.v = nn.Linear(8, width), nn.Linear(width, 4), nn.Linear(width, width, bias=False)
        self.qk = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(2 * heads))

    def forward(self, x):
        h = self.inp(x)
        p = self.scores(*(f(h) for f in self.qk)).softmax(-1)
        return self.out(self.mix(p, self.v(h)))


class _Projected(nn.Module):
    """``body(h, W, b)`` of the projected input h and a square parameter W with bias b, read out."""

    def __init__(self, width, body):
        super().__init__()
        self.body, self.inp, self.out = body, nn.Linear(8, width), nn.Linear(width, 4)
        self.W, self.b = nn.Parameter(torch.randn(width, width) / width ** 0.5), nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return self.out(self.body(self.inp(x), self.W, self.b))


def _coefficients(model):
    traced = trace(model, lambda m: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    assert not d.issues and not d.unsound
    return {name: tuple(getattr(r, c) for c in COEFFICIENTS) for name, r in parameterize(d, ADAM).items()}


def _attention(scores, mix=lambda p, v: p @ v, heads=1):
    return lambda width: _Attention(width, scores, mix, heads)


def _projected(body):
    return lambda width: _Projected(width, body)


def _rows(h):
    return h.reshape(-1, h.shape[-1])


def _scores(q, k):
    return q @ k.transpose(-1, -2)


# (a spelling the shipped arms trace, one lowered to a Core ATen contraction read by `aten_lowering.CONTRACTIONS`)
CONTRACTED = {
    "bmm_scores": (_attention(_scores), _attention(lambda q, k: torch.bmm(q, k.transpose(1, 2)))),     # Gram law
    "bmm_values": (_attention(_scores), _attention(_scores, torch.bmm)),                                   # key sum
    "baddbmm_alpha": (_attention(lambda q, k: _scores(q, k) * 0.25),          # a literal fused into the contract
                      _attention(lambda q, k: torch.baddbmm(torch.zeros(()), q, k.transpose(1, 2), beta=0,
                                                                alpha=0.25))),
    "bmm_divided": (_attention(lambda q, k: _scores(q, k) / 2),
                    _attention(lambda q, k: torch.bmm(q, k.transpose(1, 2)) / 2)),
    "baddbmm_sum": (_attention(lambda q, k, q2, k2: _scores(q, k) + _scores(q2, k2), heads=2),
                    _attention(lambda q, k, q2, k2: torch.baddbmm(_scores(q2, k2), q, k.transpose(1, 2)), heads=2)),
    # a parameter's matrix action and bias, bound as F.linear's
    "mm": (_projected(F.linear), _projected(lambda h, W, b: torch.mm(_rows(h), W.t()).view(h.shape) + b)),
    "addmm": (_projected(F.linear), _projected(lambda h, W, b: torch.addmm(b, _rows(h), W.t()).view(h.shape))),
    "addmm_alpha": (_projected(lambda h, W, b: 2 * F.linear(h, W) + b),
                    _projected(lambda h, W, b: torch.addmm(b, _rows(h), W.t(), alpha=2.0).view(h.shape))),
}


@pytest.mark.parametrize("case", CONTRACTED)
def test_lowered_contractions_derive_as_the_shipped_contraction(case):
    shipped, lowered = CONTRACTED[case]
    assert _coefficients(lowered) == _coefficients(shipped)


@pytest.mark.parametrize("body,reason", [
    (lambda h, W, b: torch.mm(W, _rows(h).t()).t().reshape(h.shape),
     r"mm .*reads a parameter other than as a matrix acting on its other operand's trailing axis"),
    (lambda h, W, b: torch.addmm(b, _rows(h), W.t(), beta=0.5).view(h.shape),
     r"addmm .*reads parameter 'b' other than as a contraction's bound weight or an F.linear bias"),
    (lambda h, W, b: h * torch.bmm(h.transpose(1, 2), h).sum(-1).unsqueeze(1),
     r"bmm .*result holds the axis \w+ twice: only a second position is read, as the keys of pairwise scores"),
])
def test_lowered_contractions_without_a_law_are_refused_naming_it(body, reason):
    with pytest.raises(FrontendError, match=reason):
        _coefficients(_projected(body))


def test_without_the_core_lowered_contractions_answer_as_their_shipped_spelling(monkeypatch):
    """A parameter's matrix action reads no core reply (as ``F.linear``); the scores refuse as the shipped ``@``'s."""
    monkeypatch.setattr(core, "_LIB", None)
    shipped, lowered = CONTRACTED["addmm"]
    assert _coefficients(lowered) == _coefficients(shipped)
    for model in CONTRACTED["bmm_scores"]:
        with pytest.raises(FrontendError, match="keeps_entries` undeclared"):
            _coefficients(model)


class _Cross(nn.Module):
    """``query`` positions attending a ``key``-position context (a fixed 77-token one unless grown): ``scores`` softmaxed
    and mixed into the context's values by ``mix``."""

    def __init__(self, width, scores, mix, query=6, key=77):
        super().__init__()
        self.scores, self.mix, self.extents = scores, mix, (query, key)
        self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))

    def forward(self, query, context):
        return self.mix(self.scores(self.q(query), self.k(context)).softmax(-1), self.v(context))


def _pairs(scores, grown, mix=lambda p, v: p @ v):
    """Each pairwise op's (keys, queries, finite key count) and the derivation's coefficients (else its issues, named
    by what they read), ``grown`` positions growing."""
    axes = {"width": (8, 16), grown: (6, 12) if grown == "query" else (77, 154)}
    traced = trace(lambda **config: _Cross(scores=scores, mix=mix, **config),
                   lambda m: tuple(torch.randn(2, extent, m.q.in_features) for extent in m.extents), widths=None,
                   axes=axes, layouts={"query": "BTF", "context": "BTF"}, objective=CROSS_ENTROPY)
    counts = [(op.kind, op.attrs["keys"], op.attrs["queries"], op.attrs.get("position_count"))
              for op in traced.graph.ops if "keys" in op.attrs]
    d = derive_for(traced.graph, ADAM)
    if d.issues:
        return counts, [str(issue).split(":", 1)[1] for issue in d.issues]
    return counts, {name: tuple(getattr(r, c) for c in COEFFICIENTS) for name, r in parameterize(d, ADAM).items()}


@pytest.mark.parametrize("grown", ["query", "key"])
def test_lowered_cross_attention_scores_count_their_keys_as_the_shipped_scores(grown):
    """bmm scores of growing decoder queries against a fixed context (or the reverse) record the traced key and query
    counts and the context's finite key count, as ``@`` does."""
    assert _pairs(lambda q, k: torch.bmm(q, k.transpose(1, 2)), grown) == _pairs(_scores, grown)


def test_lowered_cross_attention_values_refuse_their_uncarried_key_count():
    with pytest.raises(FrontendError, match="bmm.*need an attend recording a finite key count"):
        _pairs(_scores, "query", torch.bmm)


@pytest.mark.parametrize("case", ["bmm_scores", "bmm_values"])
def test_lowered_self_attention_over_a_growing_sequence_derives_as_the_shipped_one(case):
    def coefficients(model):
        def build(width, length):
            m = model(width)
            m.length = length
            return m
        traced = trace(build, lambda m: (torch.randn(2, m.length, 8),), None, {"x": "BTF"},
                       axes={"width": (8, 16), "length": (5, 10)}, objective=CROSS_ENTROPY)
        return {name: tuple(getattr(r, c) for c in COEFFICIENTS)
                for name, r in parameterize(derive_for(traced.graph, ADAM), ADAM).items()}
    shipped, lowered = CONTRACTED[case]
    assert coefficients(lowered) == coefficients(shipped)


def test_only_a_key_operand_or_a_pairwise_key_axis_is_read_as_keys():
    """A term reads a stored position as keys where it is a key operand's one sequence or a pairwise tensor's key axis,
    never a grid's second position, and a pairwise tensor's key axis never as a plain position."""
    g = Graph()
    d = g.dim("d", width=1)
    x, y, grid = (g.input(name, (d,)) for name in ("x", "y", "grid"))
    grid.placement = ("batch", ("input", "grid", 1), ("input", "grid", 2), d)
    scores = g.contract(x, y, d, "scores")
    f, key, second = term.feature(d), term.Label("k", term.KEY), term.Label("p1", term.POSITION, width=1)
    assert correspondence.placed(y, term.Input((term.B, key, f), 0))
    assert correspondence.placed(scores, term.Input((term.B, term.P, key), 0))
    assert correspondence.placed(grid, term.Input((term.B, term.P, second, f), 0))
    assert not correspondence.placed(grid, term.Input((term.B, term.P, key, f), 0))
    assert not correspondence.placed(scores, term.Input((term.B, term.P, second), 0))


class _Gained(nn.Module):
    """The projected input scaled by ``copy(gain, h)``, a copy of a row of gains."""

    def __init__(self, width, copy):
        super().__init__()
        self.copy, self.a, self.out = copy, nn.Linear(8, width), nn.Linear(width, 4)
        self.gain = nn.Parameter(torch.ones(1, width))

    def forward(self, x):
        h = self.a(x)
        return self.out(self.copy(self.gain, h))


def _gained(copy):
    return trace(lambda width: _Gained(width, copy), lambda m: (torch.randn(3, 5, 8),), (8, 16), {"x": "BTF"},
                 objective=CROSS_ENTROPY)


@pytest.mark.parametrize("copy", [
    lambda gain, h: h + gain.view(1, 1, -1).expand(h.shape[0], 1, -1),
    lambda gain, h: h + gain.view(1, 1, -1).broadcast_to(h.shape[0], 1, h.shape[2]),
    lambda gain, h: h + gain.view(1, 1, -1).expand(torch.ones(h.shape[0], 1, h.shape[2]).shape)])
def test_a_parameter_copied_along_the_batch_axis_executes_at_other_batch_extents(copy):
    _executes_at_other_extents(lambda width: _Gained(width, copy), _gained(copy))


@pytest.mark.parametrize("copy", [
    lambda gain, h: (h.unsqueeze(2) * gain.expand(h.shape[0], -1)).sum(2),
    lambda gain, h: (h.unsqueeze(2) * gain.expand(torch.ones(h.shape[0], h.shape[2]).shape)).sum(2)])
def test_a_parameter_copied_by_the_batch_extent_onto_another_axis_is_refused(copy):
    with pytest.raises(FrontendError, match=r"copies by the runtime batch extent along an axis that mul does not"):
        _gained(copy)


def test_a_parameter_copied_by_a_position_extent_is_refused():
    with pytest.raises(FrontendError, match=r"resolving a runtime position extent"):
        _gained(lambda gain, h: h * gain.expand(torch.ones(h.shape[1], h.shape[2]).shape))


def test_a_batch_copy_read_by_a_use_of_lower_rank_is_refused():
    """A use with fewer axes than the copy's axis from the end is refused, not indexed past its axes."""
    user = SimpleNamespace(name="einsum", op="call_function", target=torch.einsum)
    copy = SimpleNamespace(name="expand", op="call_method", target="expand", users=[user])
    builder = SimpleNamespace(batch_copies=[(copy, -2)], values={"einsum": Value(None, [Axis("batch")], "float")},
                              shapes=lambda node: [(3,)])
    with pytest.raises(FrontendError, match=r"does not read as the batch"):
        _Builder.check_batch_copies(builder)


class _Positioned(nn.Module):
    """The projected input plus a learned position table read at ``arange(T)``, broadcast over the batch."""

    def __init__(self, width, copy):
        super().__init__()
        self.copy, self.a, self.out, self.wpe = copy, nn.Linear(8, width), nn.Linear(width, 4), nn.Embedding(16, width)

    def forward(self, x):
        h = self.a(x)
        return self.out(self.copy(h, self.wpe(torch.arange(h.shape[1])).unsqueeze(0)))


@pytest.mark.parametrize("copy", [lambda h, table: h + table.expand(h.shape[0], -1, -1),
                                  lambda h, table: h * table.repeat(h.shape[0], 1, 1),
                                  lambda h, table: h + table.expand(h.shape), lambda h, table: h + table.expand_as(h)])
def test_a_position_table_broadcast_over_the_batch_executes_at_other_extents(copy):
    build = lambda width: _Positioned(width, copy)  # noqa: E731
    _executes_at_other_extents(build, trace(build, lambda m: (torch.randn(3, 5, 8),), (8, 16), {"x": "BTF"},
                                            objective=CROSS_ENTROPY))


def test_a_position_table_copied_by_the_batch_extent_into_a_concatenation_is_refused():
    with pytest.raises(FrontendError, match=r"broadcast by elementwise uses"):
        copy = lambda h, t: torch.cat([t.expand(h.shape[0], -1, -1), h], -1)[..., : h.shape[2]]  # noqa: E731
        trace(lambda width: _Positioned(width, copy), lambda m: (torch.randn(3, 5, 8),), (8, 16), {"x": "BTF"},
              objective=CROSS_ENTROPY)


def _executes_at_other_extents(build, traced):
    """The graph-equals-model check at batch and position extents other than the trace's."""
    for shape in ((2, 5, 8), (1, 9, 8)):
        model, inputs = build(8), (torch.randn(*shape),)
        gm = _symbolic_trace(model, inputs)
        _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs), None)


@pytest.mark.parametrize("body", [lambda a: a / a.new_full((), a.abs().amax()),
                                  lambda a: a * torch.full_like(a, a.abs().amax())])
def test_the_extent_certificate_reads_a_factory_s_fill_value(body):
    """A fill computed from the input: unchanged by the replay's repeated rows, so only the value-input walk sees it
    (end to end the reduction is refused first)."""
    fill = next(n for n in fx.symbolic_trace(body).graph.nodes if "full" in n.name)
    with pytest.raises(FrontendError, match=r"computed from a model input's values"):
        _Builder.value_free(SimpleNamespace(), [fill], "fill")


def _noised(x):
    return x + torch.randn_like(x)


def test_the_extent_certificate_s_replay_leaves_the_global_rng_as_it_was():
    gm = fx.symbolic_trace(_noised)
    before = torch.random.get_rng_state()
    _replay(gm, set(gm.graph.nodes), list(gm.graph.nodes)[-2:-1], {"x": torch.zeros(3)}, {})
    assert torch.equal(before, torch.random.get_rng_state())


class _Counted(nn.Module):
    """A projection of the input maxed with ``fill(h, x)``."""

    def __init__(self, width, fill):
        super().__init__()
        self.fill, self.a, self.out = fill, nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        h = self.a(x)
        return self.out(torch.maximum(h, self.fill(h, x)))


@pytest.mark.parametrize("fill", [lambda h, x: h.new_full((), torch.numel(x[..., 0])),
                                  lambda h, x: h.new_full((), x.numel())])
def test_a_lowered_constant_counting_the_input_is_refused(fill):
    with pytest.raises(FrontendError, match=r"is computed from the runtime batch extent"):
        trace(lambda width: _Counted(width, fill), lambda m: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"},
              objective=CROSS_ENTROPY)


@pytest.mark.parametrize("body, reason", [
    (lambda a: a * a.sum(-1, keepdim=True).repeat(1, 1, min(a.shape[0], 4)).sum(-1, keepdim=True),
     r"output axis 2 is not the source's.* changes with the runtime batch extent"),
    (lambda a: a * a.sum(-1, keepdim=True).expand(-1, -1, min(a.shape[0], 4)).sum(-1, keepdim=True),
     r"output axis 2 is not the source's.* changes with the runtime batch extent"),
    (lambda a: torch.maximum(a, a.new_full((), min(a.shape[0], 4))), r"is computed from the runtime batch extent"),
])
def test_a_count_saturating_at_the_traced_batch_is_refused(body, reason):
    """``min(B, 4)`` traced at B = 4 is unchanged by the grown batch; the shrunk one moves it."""
    class Saturated(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)

        def forward(self, x):
            return self.out(body(self.a(x)))

    with pytest.raises(FrontendError, match=reason):
        trace(Saturated, lambda m: (torch.randn(4, 5, 8),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("body", [lambda a: torch.repeat_interleave(a.new_full((2,), 2).long(), output_size=4),
                                  lambda a: torch.repeat_interleave(a.new_full((2,), 2).long())])
def test_repeat_interleave_of_counts_alone_is_refused(body):
    """Its length is the sum of the counts' values, which no certificate reads."""
    with pytest.raises(FrontendError, match=r"repeat_interleave of counts alone"):
        _rules(lambda a: a * body(a).sum())


def test_a_call_lowering_differently_between_builds_is_refused():
    class Scaled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width, self.a, self.out = width, nn.Linear(8, width), nn.Linear(width, 4)

        def forward(self, x):
            return self.out(F.elu(self.a(x), alpha=self.width / 8))

    with pytest.raises(FrontendError, match="lowers to different Core ATen graphs in different builds"):
        trace(Scaled, lambda m: (torch.randn(2, 5, 8),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("body,reason", [
    (lambda a: torch.expm1(a), r"expm1 .*need a support and cotangent transfer across a registry"),
    (SAME["mean"][0], r"mean.*verified core unavailable: cannot establish mean correspondence"),
    (SAME["var"][0], r"var .*verified core unavailable: cannot establish mean correspondence"),
    (lambda a: a * (a > 0), r"step leaf positive needs its range from the verified core"),
    (INDEX["head_split_permute"][0], r"view.*needs the verified core's index-table certificate"),
])
def test_without_the_core_a_lowered_region_is_refused(monkeypatch, body, reason):
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(FrontendError, match=reason):
        _rules(body)


def test_step_kernels_stay_in_the_cores_ranges():
    """torch's step kernels, at and around every breakpoint and at NaN, keep phi(x) - slope x inside the range the
    core proves for each leaf's real semantics (`Core/Step.lean`), keep the sign the scalar kernel contract states
    (`Scalar.activation`) and have a zero tangent (the core jet's step-leaf equation, `Proofs/Core/ScalarSweep.lean`),
    so the Lean model is torch's."""
    from tensor_engine.activations import resolve
    from tensor_engine.steps import STEPS
    half = torch.arange(-12, 13, dtype=torch.float64) / 4
    x = torch.cat([half, half + 1e-9, half - 1e-9, torch.tensor([float("nan")], dtype=torch.float64)])
    for fn, leaf in STEPS.items():
        slope, low, high = core.step_leaf(fn)
        y, tangent = torch.func.jvp(resolve(leaf.torch), (x,), (torch.ones_like(x),))
        assert not tangent.any(), fn
        assert y.dtype == x.dtype and slope == leaf.slope
        real, y, at_nan = x[:-1], y[:-1], y[-1]
        if slope:       # a rounding keeps a sign; an indicator's [0, 1] is its residual range
            assert bool((y[real >= 0] >= 0).all() and (y[real <= 0] <= 0).all()), fn
        else:
            assert at_nan == 0
        residual = y - float(slope) * real
        assert bool(((residual >= float(low)) & (residual <= float(high))).all()), fn


class _Scaled(nn.Module):
    """The projected input and a 0-dim gain handed to ``body(m, h)``, which reads out by ``m.out``."""

    def __init__(self, width, body):
        super().__init__()
        self.body, self.inp, self.out = body, nn.Linear(8, width), nn.Linear(width, 4)
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return self.body(self, self.inp(x))


def _addmm_out(m, h, mat2=None, **kwargs):
    """``m.out`` of ``h`` as addmm of ``m.scale`` over ``mat2`` (``m.out.weight.t()``), ``m.out.bias`` added after."""
    mat2 = m.out.weight.t() if mat2 is None else mat2
    return torch.addmm(m.scale, _rows(h), mat2, **kwargs).view(*h.shape[:-1], 4) + m.out.bias


_UNBOUND = (r"lowered to Core ATen: it reads parameter '{}' other than as a contraction's bound weight or an "
            r"F.linear bias")


@pytest.mark.parametrize("body, reason", [
    (lambda m, h: m.out(torch.maximum(h, m.scale)), _UNBOUND.format("scale")),
    (lambda m, h: m.out(torch.maximum(h, m.inp.bias) * m.scale), _UNBOUND.format("inp.bias")),
    (_addmm_out, _UNBOUND.format("scale")),
    (functools.partial(_addmm_out, alpha=2), _UNBOUND.format("scale")),
    (lambda m, h: _addmm_out(m, h, m.out.weight.t() * 2), _UNBOUND.format("scale")),
    (lambda m, h: m.out(h + m.scale.view(1, 1, 1)),
     r"parameter scale added as a bias must vary along trailing features")])
def test_a_parameter_a_lowered_call_does_not_bind_is_refused_by_name(body, reason):
    """By its value's kind, 0-dim included (it has no axis to mark it): addmm's ``self`` outside a bias, a scalar op's
    operand; the bias arm refuses a 0-dim one by its shape."""
    with pytest.raises(FrontendError, match=reason):
        _coefficients(lambda width: _Scaled(width, body))


@pytest.mark.parametrize("lowered", [
    lambda m, h: (torch.addmm(m.out.bias, _rows(h), m.out.weight.t()).view(*h.shape[:-1], 4)) * m.scale,
    lambda m, h: (torch.mm(_rows(h), m.out.weight.t()).view(*h.shape[:-1], 4) + m.out.bias) * m.scale])
def test_a_bound_non_square_weight_and_its_bias_derive_as_f_linear(lowered):
    """The bound matrix action's output feature is the weight's rows, not its columns."""
    assert _coefficients(lambda width: _Scaled(width, lowered)) == _coefficients(
        lambda width: _Scaled(width, lambda m, h: m.out(h) * m.scale))
