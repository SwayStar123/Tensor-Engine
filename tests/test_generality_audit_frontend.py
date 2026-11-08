"""Generality audit 2, frontend area: xfail demonstrations of what fails today, and tests of the fixed findings.

Most tests assert an op kind only (value agreement comes from the default graph-equals-model check)."""
from dataclasses import replace

import torch
import torch.nn.functional as F
import pytest
from torch import nn

from tensor_engine import ADAM, derive, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import _symbolic_trace, stack_stream
from tensor_engine.validate import _ModuleRecorder, _node_positions

TOKENS = lambda m: (torch.randn(3, 8, m.a.in_features),)  # noqa: E731


def _kinds(build, example=TOKENS, layouts=None, **options):
    traced = trace(build, example, (16, 32), layouts or {"x": "BTF"}, **options)
    return [op.kind for op in traced.graph.ops]


class _Body(nn.Module):
    """Linear in, a variation on the hidden state, linear out (5 classes)."""

    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.biased = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 1, bias=False)
        self.out = nn.Linear(width, 5, bias=False)
        self.softmax = nn.Softmax(-1)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.register_buffer("table", torch.ones(width))
        self.gain = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        h = self.a(x)
        how = self.how
        if how == "sub":
            h = h - self.b(x)
        elif how == "manual_layer_norm":
            mean = h.mean(-1, keepdim=True)
            variance = ((h - mean) ** 2).mean(-1, keepdim=True)
            h = (h - mean) / torch.sqrt(variance + 1e-5) * self.gain + self.bias
        elif how == "softmax_module":
            return self.softmax(self.out(h))
        elif how == "softmax_function":
            return F.softmax(self.out(h), dim=-1)
        elif how == "shared_biased_linear":
            h = self.biased(self.biased(h))
        elif how == "shared_layer_norm":
            h = self.norm(self.b(self.norm(h)))
        elif how == "token_gate":
            h = h * torch.sigmoid(self.gate(h))
        elif how == "buffer_product":
            h = h * self.table
        elif how == "gru":
            h = self.gru(h)[0]
        elif how == "position_numbers":
            h = h * torch.arange(x.shape[1]).float()[None, :, None]
        elif how == "leaky_relu":
            h = F.leaky_relu(h, 0.1)
        return self.out(h)


def _body(how):
    return lambda width: _Body(width, how)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-F-1 (merges UD10): module_conformance backpropagates the output sum: rank-one head gradient")
def test_module_conformance_loss_is_not_rank_one_across_rows():
    """Cross-entropy at init with independent labels gives a head gradient of rank min(rows, classes - 1) = 4; the
    module recorder's loss (`_ModuleRecorder.loss`, sum of the returned values) gives rank 1."""
    build = _body("none")
    traced = trace(build, TOKENS, (16, 32), {"x": "BTF"})
    model = build(16)
    inputs = (torch.randn(4, 8, 16),)
    positions = _node_positions(_symbolic_trace(model, inputs), traced.stack_siblings)
    roles_at = {positions[node]: roles for node, roles in traced.loss_roles.items()}
    recorder = _ModuleRecorder(model, inputs, traced.stack_siblings)
    recorder.run(*inputs)
    recorder.loss(roles_at).backward()
    assert torch.linalg.matrix_rank(model.out.weight.grad) > 1


def _fails(reason):
    return pytest.mark.xfail(strict=True, raises=FrontendError, reason=reason)


@pytest.mark.parametrize("how, kind", [
    ("sub", "add"),
    ("shared_biased_linear", "bias"),
    ("shared_layer_norm", "norm"),
    ("token_gate", "mul"),
    pytest.param("buffer_product", "mul",
                 marks=_fails("GA2-F-10 (rank 4): a growing fixed table is accepted added but refused multiplied")),
    ("leaky_relu", "act"),        # GA2-F-12's demonstration: leaky_relu is a registry family (task 80)
])
def test_variation_traces_to_its_op(how, kind):
    """Each variation of the hidden state traces to its op kind (values come from the graph-equals-model check)."""
    assert kind in _kinds(_body(how))


def test_softmax_module_traces_like_the_function():
    """GA2-F-5's demonstration: nn.Softmax has no module rule, so the trace goes through its forward."""
    assert _kinds(_body("softmax_function"))           # the function spelling traces today
    assert _kinds(_body("softmax_module")) == _kinds(_body("softmax_function"))


class _Applied(nn.Module):
    def __init__(self, width, f):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.f = f
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        return self.out(self.f(self.a(x)))


@pytest.mark.parametrize("module, function", [
    (nn.Softplus, lambda: F.softplus),
    (lambda: nn.Sequential(nn.Softplus(), nn.Sequential(nn.Softplus())), lambda: lambda h: F.softplus(F.softplus(h))),
], ids=["softplus", "nested-containers"])
def test_a_torch_module_without_a_rule_traces_like_its_forward(module, function):
    """GA2-F-5: a torch.nn module the frontend has no module rule for is traced through, so it gives its forward's
    functional ops and rules."""
    traced = [trace(lambda width: _Applied(width, f()), TOKENS, (16, 32), {"x": "BTF"}) for f in (function, module)]
    assert "act" in [op.kind for op in traced[0].graph.ops]
    assert [(op.kind, op.attrs) for op in traced[1].graph.ops] == [(op.kind, op.attrs) for op in traced[0].graph.ops]


def test_a_torch_module_without_a_rule_whose_forward_does_not_trace_is_named():
    with pytest.raises(FrontendError, match="gru: GRU has no module rule and its forward does not trace"):
        trace(_body("gru"), TOKENS, (16, 32), {"x": "BTF"})


def test_depth_stack_found_by_structure_not_by_numbered_names():
    names = ("alpha", "beta", "gamma")

    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.f = nn.Linear(width, width, bias=False)

        def forward(self, x):
            return x + self.f(F.gelu(x))

    class Net(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.a = nn.Linear(width, width, bias=False)
            self.blocks = nn.ModuleDict({name: Block(width) for name in names[:depth]})
            self.out = nn.Linear(width, 5, bias=False)

        def forward(self, x):
            h = self.a(x)
            for block in self.blocks.values():
                h = block(h)
            return self.out(h)

    traced = trace(Net, TOKENS, None, {"x": "BTF"}, axes={"width": (16, 32), "depth": (1, 2)})
    assert traced.stacks == {"blocks": "depth"}
    assert traced.stack_members == {"blocks": ("alpha", "beta")} and traced.stack_blocks == {"blocks": "alpha"}
    assert traced.engine_name("blocks.gamma.f.weight") == "blocks.alpha.f.weight"
    assert traced.graph.tensors["blocks.stream"].producer.kind == "stream"


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + self.f(F.gelu(x))


class _Listed(nn.Module):
    """The reference layout: ``depth`` residual blocks in a container module holding only them."""

    def __init__(self, width, depth):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.blocks = nn.ModuleList(_Residual(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x)
        for block in self.blocks:
            h = block(h)
        return self.out(self.norm(h))


class _AtRoot(nn.Module):
    """``_Listed`` with its blocks registered on the model beside the input layer, final norm and head."""

    def __init__(self, width, depth):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.layers = [f"layer{i}" for i in range(depth)]
        for name in self.layers:
            self.add_module(name, _Residual(width))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x)
        for name in self.layers:
            h = getattr(self, name)(h)
        return self.out(self.norm(h))


class _LayersAndNorm(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.layers = [f"layer{i}" for i in range(depth)]
        for name in self.layers:
            self.add_module(name, _Residual(width))
        self.norm = nn.LayerNorm(width)

    def forward(self, h):
        for name in self.layers:
            h = getattr(self, name)(h)
        return self.norm(h)


class _BodyWithNorm(nn.Module):
    """``_Listed`` with its blocks and final norm children of one module."""

    def __init__(self, width, depth):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.body = _LayersAndNorm(width, depth)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        return self.out(self.body(self.a(x)))


def _found(build):
    return trace(build, TOKENS, None, {"x": "BTF"}, axes={"width": (16, 32), "depth": (1, 2)})


@pytest.mark.parametrize("build, stack, siblings, block", [
    (_AtRoot, "", {"a", "norm", "out"}, "layer0"),
    (_BodyWithNorm, "body", {"norm"}, "body.layer0"),
], ids=["model-root", "container-with-final-norm"])
def test_a_stack_beside_other_children_of_its_container(build, stack, siblings, block):
    """Blocks found by structure in a module that also holds non-block children trace as one stack whose members are
    the blocks only: the same rules, and parameter groups at depth 4, as the blocks in a container of their own."""
    traced, reference = _found(build), _found(_Listed)
    assert traced.stacks == {stack: "depth"} and traced.stack_siblings == {stack: frozenset(siblings)}
    assert traced.stack_members == {stack: ("layer0", "layer1")} and traced.stack_blocks == {stack: "layer0"}
    assert traced.engine_name(block.replace("layer0", "layer3") + ".f.weight") == block + ".f.weight"
    assert traced.graph.tensors[stack_stream(stack)].producer.kind == "stream"
    rename = {block: "blocks.0"} | ({"body.norm": "norm"} if stack else {})

    def renamed(name):
        return next((new + name[len(old):] for old, new in rename.items() if name == old or name.startswith(old + ".")),
                    name)

    derived = [parameterize(derive(t.graph), ADAM) for t in (traced, reference)]
    assert {renamed(name) for name in derived[0]} == set(derived[1])
    for name, rule in derived[0].items():      # assumption statements name the tensors they concern
        listed = derived[1][renamed(name)]
        assert replace(rule, param=renamed(name), assumes=()) == replace(listed, assumes=()), name
        assert [s.name for s in rule.assumes] == [s.name for s in listed.assumes], name
    scale = {"width": 32, "depth": 4}
    groups = [[(group["lr"], group["eps"], group["params"][0].shape) for group in t.param_groups(
        model, rules, scale, base_lr=1e-2, base_eps=1e-8, base_betas=(0.9, 0.99))]
        for t, model, rules in ((traced, build(32, 4), derived[0]), (reference, _Listed(32, 4), derived[1]))]
    assert groups[0] == groups[1]


def test_repeat_kv_expand_with_equal_group_and_repeat_counts():
    """Llama's repeat_kv: kv[:, :, None].expand(B, n_kv, n_rep, T, hd).reshape(B, n_kv * n_rep, T, hd). The copy axis
    is the inserted size-1 axis whatever the counts, equal ones included (values: the graph-equals-model check)."""
    class Repeat(nn.Module):
        def __init__(self, width, n_kv, n_rep):
            super().__init__()
            hd = width // 4
            self.a = nn.Linear(width, n_kv * hd, bias=False)
            self.out = nn.Linear(n_kv * n_rep * hd, 5, bias=False)
            self.n_kv, self.n_rep, self.hd = n_kv, n_rep, hd

        def forward(self, x):
            B, T, _ = x.shape
            kv = self.a(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
            y = kv[:, :, None].expand(B, self.n_kv, self.n_rep, T, self.hd).reshape(B, self.n_kv * self.n_rep, T, self.hd)
            return self.out(y.transpose(1, 2).reshape(B, T, -1))

    for n_kv, n_rep in ((2, 3), (3, 2), (2, 2), (3, 3), (4, 1)):
        trace(lambda width: Repeat(width, n_kv, n_rep), TOKENS, (16, 32), {"x": "BTF"})


@pytest.mark.parametrize("how, what", [
    ("gru", "an unsupported module with a tuple output"),
    ("position_numbers", "position numbers used as data"),
])
def test_unsupported_construct_is_a_frontend_error(how, what):
    """``what`` is refused with a FrontendError, not an AttributeError."""
    with pytest.raises(FrontendError):
        trace(_body(how), TOKENS, (16, 32), {"x": "BTF"})


class _SharedTensors(nn.Module):
    """One bias tensor in two Linear modules, one gain tensor in two LayerNorms."""

    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.p, self.q = nn.Linear(width, width), nn.Linear(width, width)
        self.q.bias = self.p.bias
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.n2.weight = self.n1.weight
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        return self.out(self.n2(self.q(self.n1(self.p(self.a(x))))))


def test_a_bias_or_gain_tensor_read_by_two_modules_is_one_parameter():
    """GA2-F-7: a parameter tensor is one engine parameter whatever op reads it, under its first reader's name."""
    traced = trace(_SharedTensors, TOKENS, (16, 32), {"x": "BTF"})
    readers = [op.param.name for op in traced.graph.ops if op.param is not None]
    assert (readers.count("p.bias"), readers.count("n1.weight")) == (2, 2)
    assert {"q.bias", "n2.weight"}.isdisjoint(traced.graph.params)
    assert traced.aliases == {"q.bias": "p.bias", "n2.weight": "n1.weight"}


class _TwiceConv(nn.Module):
    """One convolution module applied twice, plain and grouped."""

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Conv1d(5, width, 3, padding=1, bias=False)
        self.conv = nn.Conv1d(width, width, 3, padding=1, bias=False)
        self.grouped = nn.Conv1d(width, width, 3, padding=1, groups=2, bias=False)

    def forward(self, x):
        return self.grouped(self.grouped(self.conv(self.conv(self.inp(x)))))


def test_a_convolution_module_applied_twice_is_one_parameter():
    """GA2-F-7: a conv weight read by two ops is one engine parameter, as a tied linear weight is."""
    traced = trace(_TwiceConv, lambda _: (torch.randn(2, 5, 7),), (16, 32), {"x": "BCT"})
    reads = [(op.kind, op.param.name) for op in traced.graph.ops if op.param is not None]
    assert reads.count(("linear", "conv.weight")) == 2
    assert [name for kind, name in reads if kind == "grouped"] == ["grouped.weight"] * 2
    assert traced.graph.params["conv.weight"].tied and traced.graph.params["grouped.weight"].tied
