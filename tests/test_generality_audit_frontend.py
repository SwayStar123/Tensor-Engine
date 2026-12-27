"""Generality audit 2, frontend area: regression tests, with xfails for what is still open.

Most tests assert an op kind only (value agreement comes from the default graph-equals-model check)."""
from dataclasses import replace

import torch
import torch.nn.functional as F
import pytest
from torch import nn

from tensor_engine import ADAM, Graph, derive_for, parameterize, trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import canonical_graph, stack_stream
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.validate import _HeldObjective, _ModuleRecorder, _node_positions
from tests.test_frontend_cases import rendered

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


@pytest.mark.parametrize("objective", [CROSS_ENTROPY, None], ids=["declared", "undeclared"])
def test_module_conformance_loss_is_not_rank_one_across_rows(objective):
    """GA2-F-1: cross-entropy at init with independent labels gives a head gradient of rank min(rows, classes - 1) = 4;
    the module recorder's loss (`_ModuleRecorder.loss`) reads the declared cross-entropy, or with none declared a
    class-centred cotangent per entry (`validate._cotangent`), not the returned values' sum (rank 1)."""
    build = _body("none")
    traced = trace(build, TOKENS, (16, 32), {"x": "BTF"}, objective=objective)
    model = build(16)
    inputs = (torch.randn(4, 8, 16),)
    graph = canonical_graph(model, inputs)[0]
    positions = _node_positions(graph, traced.stack_outside)
    roles_at = {positions[node]: roles for node, roles in traced.loss_roles.items()}
    recorder = _ModuleRecorder(graph, traced)
    recorder.run(*inputs)
    recorder.loss(roles_at, _HeldObjective(traced.graph, traced.graph.return_inputs[0], 1.0, 0), {}).backward()
    assert torch.linalg.matrix_rank(model.out.weight.grad) == 4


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


class _Named(nn.Module):
    """A residual block whose linear map is the attribute ``name``."""

    def __init__(self, width, name, activation=F.gelu):
        super().__init__()
        self.name, self.activation = name, activation
        self.add_module(name, nn.Linear(width, width, bias=False))

    def forward(self, x):
        return x + getattr(self, self.name)(self.activation(x))


@pytest.mark.parametrize("second, match", [
    ({"name": "g"}, r"block '1' executes the same operations as base block '0' on differently named attributes "
                    r"\(\('g', \('g.weight',\)\) for \('f', \('f.weight',\)\)\)"),
    ({"name": "g", "activation": F.relu}, "added blocks do not execute the same operations"),
    ({"name": "f", "activation": F.relu}, "added blocks do not execute the same operations"),
], ids=["renamed", "renamed-and-different", "different"])
def test_blocks_pair_by_structure_and_are_refused_by_attribute_name(second, match):
    """Blocks pair by the operations they execute, not by attribute names; a stack whose structurally equal blocks
    name their parameters differently is refused by name (engine names are block-relative paths)."""

    class Net(nn.Module):
        def __init__(self, width, depth):
            super().__init__()
            self.a = nn.Linear(width, width, bias=False)
            self.blocks = nn.ModuleList([_Named(width, "f"), _Named(width, **second)][:depth])

        def forward(self, x):
            h = self.a(x)
            for block in self.blocks:
                h = block(h)
            return h

    with pytest.raises(FrontendError, match=match):
        trace(Net, TOKENS, None, {"x": "BTF"}, axes={"width": (16, 32), "depth": (1, 2)})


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
    assert traced.stacks == {stack: "depth"} and traced.stack_outside == {stack: frozenset(siblings)}
    assert traced.stack_members == {stack: ("layer0", "layer1")} and traced.stack_blocks == {stack: "layer0"}
    assert traced.engine_name(block.replace("layer0", "layer3") + ".f.weight") == block + ".f.weight"
    assert traced.graph.tensors[stack_stream(stack)].producer.kind == "stream"
    rename = {block: "blocks.0"} | ({"body.norm": "norm"} if stack else {})

    def renamed(name):
        return next((new + name[len(old):] for old, new in rename.items() if name == old or name.startswith(old + ".")),
                    name)

    derived = [parameterize(derive_for(t.graph, ADAM), ADAM) for t in (traced, reference)]
    assert {renamed(name) for name in derived[0]} == set(derived[1])
    for name, rule in derived[0].items():      # assumption statements name the tensors they concern
        listed = derived[1][renamed(name)]
        assert replace(rule, param=renamed(name), assumes=()) == replace(listed, assumes=()), name
        assert [s.name for s in rule.assumes] == [s.name for s in listed.assumes], name
    scale = {"width": 32, "depth": 4}
    groups = [[(group["lr"], group["eps"], group["params"][0].shape) for group in t.param_groups(
        model, rules, scale, base_lr=1e-2, base_eps=1e-8, base_betas=(0.9, 0.99), reference=t.bases, stock=True)]
        for t, model, rules in ((traced, build(32, 4), derived[0]), (reference, _Listed(32, 4), derived[1]))]
    assert groups[0] == groups[1]


class _RootTensors(_AtRoot):
    """``_AtRoot`` reading a parameter and a buffer registered on the model itself, beside its blocks."""

    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.pos = nn.Parameter(torch.randn(width))
        self.register_buffer("shift", torch.ones(width))

    def forward(self, x):
        h = self.a(x) + self.pos + self.shift
        for name in self.layers:
            h = getattr(self, name)(h)
        return self.out(self.norm(h))


class _BodyTensor(_LayersAndNorm):
    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, h):
        return super().forward(h) * self.scale


class _BodyWithTensor(_BodyWithNorm):
    """``_BodyWithNorm`` whose stack container also holds a parameter it reads after its blocks."""

    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.body = _BodyTensor(width, depth)


@pytest.mark.parametrize("build, stack, outside", [
    (_RootTensors, "", ("pos", "shift")),
    (_BodyWithTensor, "body", ("body.scale",)),
], ids=["model-root", "container"])
def test_parameters_and_buffers_on_a_stack_container_are_outside_its_blocks(build, stack, outside):
    """A block is a child module of the stack's container; tensors registered on the container itself are not."""
    traced = _found(build)
    assert traced.stack_members == {stack: ("layer0", "layer1")}
    assert all(traced.engine_name(name) == name for name in outside)
    model = build(32, 4)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    groups = traced.param_groups(model, rules, {"width": 32, "depth": 4}, base_lr=1e-2, base_eps=1e-8,
                                 base_betas=(0.9, 0.99), reference=traced.bases, stock=True)
    assert {id(p) for group in groups for p in group["params"]} == {id(p) for p in model.parameters()}


class _Stem(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, width, bias=False)

    def forward(self, x, project=True):
        return self.lin(x) if project else x       # alone, fx makes ``project`` a proxy it cannot branch on


class _UntraceableSibling(_AtRoot):
    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.stem = _Stem(width)

    def forward(self, x):
        h = self.stem(self.a(x), True)
        for name in self.layers:
            h = getattr(self, name)(h)
        return self.out(self.norm(h))


def test_a_sibling_that_does_not_trace_alone_does_not_block_stack_discovery():
    traced = _found(_UntraceableSibling)
    assert traced.stack_members == {"": ("layer0", "layer1")} and traced.stack_blocks == {"": "layer0"}


class _StreamChild(_AtRoot):
    def __init__(self, width, depth):
        super().__init__(width, depth)
        self.stream = nn.GELU()

    def forward(self, x):
        h = self.stream(self.a(x))
        for name in self.layers:
            h = getattr(self, name)(h)
        return self.out(self.norm(h))


def test_a_root_stack_stream_does_not_collide_with_a_node_named_stream():
    traced = _found(_StreamChild)
    assert traced.graph.tensors[stack_stream("")].producer.kind == "stream"
    assert "stream" in traced.tensor_nodes.values()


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

    for n_kv, n_rep in ((2, 3), (3, 2), (2, 2), (3, 3), (4, 1), (1, 4)):
        trace(lambda width: Repeat(width, n_kv, n_rep), TOKENS, (16, 32), {"x": "BTF"})


class _OneKeyHead(nn.Module):
    """Multi-query attention: 4 query heads, one key / value head shared by all of them."""

    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.a = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width // 4, bias=False)
        self.v = nn.Linear(width, width // 4, bias=False)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        h = self.a(x)
        q, k, v = h.view(B, T, 4, -1).transpose(1, 2), self.k(h)[:, None], self.v(h)[:, None]
        if self.how == "expand":
            k, v = k.expand(B, 4, T, D // 4), v.expand(B, 4, T, D // 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # "broadcast": SDPA broadcasts the head axis
        return self.out(y.transpose(1, 2).reshape(B, T, D))


@pytest.mark.parametrize("how", ["expand", "broadcast"])
def test_one_key_head_copied_to_every_query_head(how):
    """k[:, None] is an inserted head axis: copied to the query heads, explicitly or by SDPA's broadcasting."""
    kinds = _kinds(lambda width: _OneKeyHead(width, how))
    assert kinds.count("expand") == 2 and "attend" in kinds


class _Conditioned(nn.Module):
    """DiT-style conditioning: a per-sample vector (no position axis) broadcast over a fixed number of positions."""

    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.a = nn.Linear(width, width, bias=False)
        self.c = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        c = self.c(x.mean(1))[:, None, :]
        if self.how == "expand":
            c = c.expand(-1, 8, -1)
        elif self.how == "unsqueeze_expand":
            c = self.c(x.mean(1)).unsqueeze(1).expand(x.shape[0], 8, x.shape[2])
        return self.out(self.a(x) * c)


@pytest.mark.parametrize("how", ["expand", "unsqueeze_expand"])
def test_copies_of_a_position_free_value_are_ambiguous(how):
    """An inserted axis copied a fixed count with no position axis elsewhere could be positions (this broadcast over
    tokens) or features: refused as ambiguous, not misread as features."""
    with pytest.raises(FrontendError, match="ambiguous .*has no position axis"):
        trace(lambda width: _Conditioned(width, how), TOKENS, (16, 32), {"x": "BTF"})


class _ReducedCopiedBack(nn.Module):
    """A position axis reduced (keepdim, or unsqueezed back) and copied back to its runtime extent."""

    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.a = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x)
        m = h.mean(2).unsqueeze(2) if "unsqueeze" in self.how else h.mean(2, keepdim=True)
        return self.out(h * (m if "implicit" in self.how else m.expand(-1, -1, h.shape[2], -1)))


def _reduced_copied_back(how):
    traced = trace(lambda width: _ReducedCopiedBack(width, how), lambda m: (torch.randn(2, 3, 4, m.a.in_features),),
                   (16, 32), {"x": "BTTF"})
    return rendered(derive_for(traced.graph, ADAM))


@pytest.fixture(scope="module")
def implicit_broadcast():
    return _reduced_copied_back("keepdim_implicit")


@pytest.mark.parametrize("how", ["keepdim", "unsqueeze", "unsqueeze_implicit"])
def test_copies_to_a_runtime_position_extent_are_positions(how, implicit_broadcast):
    """Copies to a runtime position extent that only an elementwise op with a full operand reads are that op's
    broadcast over positions, whether the reduced axis was kept or unsqueezed back."""
    assert _reduced_copied_back(how) == implicit_broadcast


class _ChannelsFirstConditioned(nn.Module):
    """A per-sample vector given two trailing axes (after its channels) and copied to the 8 x 8 image."""

    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.a = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.c = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x)
        c = self.c(h.mean((2, 3)))[:, :, None, None]
        if self.how != "implicit":
            c = c.expand(-1, -1, 8, 8) if self.how == "literal" else c.expand(-1, -1, h.shape[2], h.shape[3])
        return self.out((h * c).mean((2, 3)))


def _channels_first_conditioned(how):
    return trace(lambda width: _ChannelsFirstConditioned(width, how), lambda m: (torch.randn(2, 3, 8, 8),), (16, 32),
                 {"x": "BCHW"})


def test_literal_copies_after_the_channels_of_a_position_free_value_are_ambiguous():
    """A literal count of copies of a position-free value after its channels could be positions: refused, not read as
    features."""
    with pytest.raises(FrontendError, match="ambiguous .*has no position axis"):
        _channels_first_conditioned("literal")


def test_runtime_copies_after_the_channels_of_a_position_free_value_are_its_broadcast():
    """Copied to the image's runtime extents and read only by a product with the image: the implicit broadcast."""
    rules = [rendered(derive_for(_channels_first_conditioned(how).graph, ADAM)) for how in ("runtime", "implicit")]
    assert rules[0] == rules[1]


@pytest.mark.parametrize("copy", [lambda h: h[:, :, None].expand(-1, -1, 2, -1),
                                  lambda h: h[:, :, None].expand(size=(-1, -1, 2, -1))])
def test_expand_sizes_by_keyword_trace_as_positional_ones(copy):
    """Sizes are certified from the copy's replayed shape (`copy_extents`), whatever their spelling."""
    class Copied(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a = nn.Linear(width, width, bias=False)
            self.out = nn.Linear(width, 5, bias=False)

        def forward(self, x):
            return self.out(copy(self.a(x)).sum(2))

    assert "expand" in [op.kind for op in trace(Copied, TOKENS, (16, 32), {"x": "BTF"}).graph.ops]


def test_a_position_free_value_broadcast_implicitly_over_positions():
    """The refusal's advice: the same conditioning broadcast by the multiply traces."""
    assert "mul" in _kinds(lambda width: _Conditioned(width, "broadcast"))


@pytest.mark.parametrize("how, what, message", [
    ("gru", "an unsupported module with a tuple output", "gru: GRU has no module rule and its forward does not trace"),
    ("position_numbers", "position numbers used as data", "ids .* used as data"),
])
def test_unsupported_construct_is_a_frontend_error(how, what, message):
    """``what`` is refused with a FrontendError, not an AttributeError."""
    with pytest.raises(FrontendError, match=message):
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


class _DirectReads(nn.Module):
    """A parameter added twice directly, and a Linear's bias read directly as well as by its module."""

    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.p = nn.Parameter(torch.randn(width))
        self.lin = nn.Linear(width, width)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x) + self.p
        h = self.lin(h) + self.p
        return self.out(h + self.lin.bias)


def test_a_parameter_added_directly_twice_or_beside_its_module_is_one_parameter():
    """GA2-F-7: `x + P` reads, like module reads, are uses of one engine parameter."""
    traced = trace(_DirectReads, TOKENS, (16, 32), {"x": "BTF"})
    readers = [op.param.name for op in traced.graph.ops if op.param is not None]
    assert (readers.count("p"), readers.count("lin.bias")) == (2, 2)
    assert traced.aliases == {}


class _TiedAttention(nn.Module):
    """Two MultiheadAttention modules sharing in_proj_bias, bias_k and bias_v."""

    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.m1 = nn.MultiheadAttention(width, 2, add_bias_kv=True, batch_first=True)
        self.m2 = nn.MultiheadAttention(width, 2, add_bias_kv=True, batch_first=True)
        self.m2.in_proj_bias, self.m2.bias_k, self.m2.bias_v = self.m1.in_proj_bias, self.m1.bias_k, self.m1.bias_v
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x)
        h = self.m1(h, h, h, need_weights=False)[0]
        return self.out(self.m2(h, h, h, need_weights=False)[0])


def test_multihead_attention_biases_read_by_two_modules_are_one_parameter():
    """GA2-F-7: in_proj_bias, bias_k and bias_v tied between two attention modules are one parameter each."""
    traced = trace(_TiedAttention, TOKENS, (16, 32), {"x": "BTF"})
    readers = [op.param.name for op in traced.graph.ops if op.param is not None]
    for leaf in ("in_proj_bias", "bias_k", "bias_v"):
        assert f"m2.{leaf}" not in traced.graph.params
        assert traced.aliases[f"m2.{leaf}"] == f"m1.{leaf}"
        assert readers.count(f"m1.{leaf}") == 2 * (3 if leaf == "in_proj_bias" else 1)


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
    traced = trace(_TwiceConv, lambda _: (torch.randn(2, 5, 7),), (16, 32), {"x": "BCT"}, objective=CROSS_ENTROPY)
    reads = [(op.kind, op.param.name) for op in traced.graph.ops if op.param is not None]
    assert reads.count(("linear", "conv.weight")) == 2
    assert [name for kind, name in reads if kind == "grouped"] == ["grouped.weight"] * 2
    assert traced.graph.params["conv.weight"].tied and traced.graph.params["grouped.weight"].tied


class _SubtractingBlock(nn.Module):
    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.f = nn.Linear(width, width, bias=False)
        self.g = nn.Linear(width, width, bias=False)

    def forward(self, x):
        z = self.g(x)
        g = torch.sigmoid(z)
        return {"sub": lambda: x - self.f(F.gelu(x)),
                "neg": lambda: x + torch.neg(self.f(F.gelu(x))),
                "interpolate": lambda: x + g * (self.f(x) - x),
                "interpolate_neg": lambda: x + g * (self.f(x) + torch.neg(x)),
                "highway": lambda: x * (1 - g) + g * self.f(x),
                "highway_sigmoid": lambda: x * torch.sigmoid(-z) + g * self.f(x)}[self.how]()


class _SubtractingStack(nn.Module):
    def __init__(self, width, depth, how):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.blocks = nn.ModuleList(_SubtractingBlock(width, how) for _ in range(depth))
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


def _stack(how):
    return trace(lambda width, depth: _SubtractingStack(width, depth, how), TOKENS, None, {"x": "BTF"},
                 axes={"width": (16, 32), "depth": (1, 2)})


@pytest.mark.parametrize("how, negated", [("sub", "neg"), ("interpolate", "interpolate_neg")])
def test_a_subtraction_in_a_depth_stack_lowers_as_the_addition_of_a_negation(how, negated):
    """GA2-F-3: ``a - b`` in a repeated block traces as ``a + neg(b)``, the stream update included."""
    ops = [[(op.kind, op.attrs) for op in _stack(name).graph.ops] for name in (how, negated)]
    assert "residual" in [kind for kind, _ in ops[0]]
    assert ops[0] == ops[1]


def test_a_highway_update_with_a_subtraction_is_refused_as_its_subtraction_free_form():
    """``x * (1 - g) + g * f(x)`` is no residual add, with or without the subtraction (1 - sigmoid(z) = sigmoid(-z))."""
    errors = []
    for how in ("highway", "highway_sigmoid"):
        with pytest.raises(FrontendError) as error:
            _stack(how)
        errors.append(str(error.value))
    assert errors[0] == errors[1]


class _ParameterSubtraction(nn.Module):
    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.a = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)
        self.al = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        h = self.a(x)
        if self.how == "one_minus":
            h = h * (1 - self.al)
        elif self.how == "minus":
            h = h - self.al
        elif self.how == "node_alpha":
            h = torch.sub(h, self.a(h), alpha=h.shape[-1] // 16)
        elif self.how == "keyword":
            h = torch.sub(h, other=self.a(h))
        elif self.how == "add_keyword":
            h = torch.add(h, other=self.a(h))
        return self.out(h)


def test_one_minus_a_zero_initialised_parameter_is_one_map_of_it():
    """``1 - p`` is one value-changing map of p, O(1) at p = 0 (the parameter-map classifier reads it whole)."""
    assert _kinds(lambda width: _ParameterSubtraction(width, "one_minus")) == ["linear", "gain", "linear"]


def test_a_subtracted_zero_initialised_parameter_is_a_bias():
    traced = trace(lambda width: _ParameterSubtraction(width, "minus"), TOKENS, (16, 32), {"x": "BTF"})
    assert [op.kind for op in traced.graph.ops if op.param is not None and op.param.name == "al"] == ["bias"]


@pytest.mark.parametrize("how, match", [("node_alpha", "alpha"), ("keyword", "positionally"),
                                        ("add_keyword", "positionally")])
def test_an_alpha_or_operand_the_frontend_cannot_read_is_a_frontend_error(how, match):
    with pytest.raises(FrontendError, match=match):
        trace(lambda width: _ParameterSubtraction(width, how), TOKENS, (16, 32), {"x": "BTF"})


class _TiedRelativeTables(nn.Module):
    """Two nn.Embedding relative-position tables, tied or one module read twice, as attention score biases."""

    def __init__(self, width, tied):
        super().__init__()
        self.a = nn.Linear(3, width)
        self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.rel, self.rel2 = nn.Embedding(4, 2), nn.Embedding(4, 2)
        if tied:
            self.rel2.weight = self.rel.weight
        self.tied = tied
        self.out = nn.Linear(width, 5)

    def forward(self, x):
        h = self.a(x)
        B, T, D = h.shape
        q, k, v = (f(h).view(B, T, 2, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        pos = torch.arange(T)
        bucket = (pos[None, :] - pos[:, None]).abs().clamp(max=3)
        first = self.rel(bucket).permute(2, 0, 1).unsqueeze(0)
        second = (self.rel2 if self.tied else self.rel)(bucket).permute(2, 0, 1).unsqueeze(0)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=first)
        att = F.scaled_dot_product_attention(q, k, att, attn_mask=second)
        return self.out(att.transpose(1, 2).reshape(B, T, D))


@pytest.mark.parametrize("tied, aliases", [(True, {"rel2.weight": "rel.weight"}), (False, {})])
def test_tied_fixed_index_tables_are_one_parameter(tied, aliases):
    """GA2-F-7: a table looked up at a fixed index table is read under its first reader's name when tied, as one
    module read twice is."""
    traced = trace(lambda width: _TiedRelativeTables(width, tied), lambda m: (torch.randn(2, 4, 3),), (8, 16),
                   {"x": "BTF"})
    biases = [op.param.name for op in traced.graph.ops if op.kind == "score_bias"]
    assert biases == ["rel.weight"] * 2 and traced.aliases == aliases


class _Experts(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, width, width) / width ** 0.5)


class _TiedGroupedWeights(nn.Module):
    """A grouped weight read twice: one module's, or two modules' tied to one."""

    def __init__(self, width, tied):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.e1, self.e2 = _Experts(width), _Experts(width)
        if tied:
            self.e2.weight = self.e1.weight
        self.tied = tied
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        y = grouped_linear(self.a(x).view(-1, d), self.e1.weight).view(b, t, 2, d).sum(2)
        second = (self.e2 if self.tied else self.e1).weight
        return self.out(grouped_linear(y.view(-1, d), second).view(b, t, 2, d).sum(2))


@pytest.mark.parametrize("tied, aliases", [(True, {"e2.weight": "e1.weight"}), (False, {})])
def test_a_grouped_weight_read_twice_is_one_parameter(tied, aliases):
    traced = trace(lambda width: _TiedGroupedWeights(width, tied), TOKENS, (8, 16), {"x": "BTF"})
    assert [op.param.name for op in traced.graph.ops if op.kind == "grouped"] == ["e1.weight"] * 2
    assert traced.aliases == aliases


def _grouped_reuse(second_group: int):
    """A graph whose grouped weight W (2 members) is read again, grouped with ``second_group`` members of the same
    (out, in)."""
    g = Graph()
    n, out = g.dim("n", width=1, base_size=4), g.dim("out", base_size=4)
    x = g.input("x", (n,))
    groups = {size: g.dim(f"g{size}", base_size=size) for size in {2, second_group}}
    first = g.grouped(x, groups[2], out, "W")
    second = g.grouped(x, groups[second_group], out, "W_again", param_name="W")
    return g, first, second


def test_a_reused_grouped_weight_read_with_other_members_is_refused():
    """F-7: a reuse agrees on the parameter's whole declared shape, its group dims included (else the IR output and
    the executed stack disagree)."""
    with pytest.raises(ValueError, match=r"shared parameter 'W' is declared with \(group, out, in\)"):
        _grouped_reuse(3)


def test_a_reused_grouped_weight_read_with_its_members_is_one_parameter():
    g, first, second = _grouped_reuse(2)
    assert first.producer.param is second.producer.param and second.dims == first.dims and first.producer.param.tied


class _TiedGroupedConvs(nn.Module):
    """One (12, 2, 3) conv weight read with 2 groups (4 -> 12 channels) and with 3 (6 -> 12)."""

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Conv1d(5, 4, 1, bias=False)
        self.two = nn.Conv1d(4, 12, 3, padding=1, groups=2, bias=False)
        self.mid = nn.Conv1d(12, 6, 1, bias=False)
        self.three = nn.Conv1d(6, 12, 3, padding=1, groups=3, bias=False)
        self.three.weight = self.two.weight
        self.out = nn.Conv1d(12, width, 1, bias=False)

    def forward(self, x):
        return self.out(self.three(self.mid(self.two(self.inp(x)))))


def test_a_conv_weight_tied_across_group_counts_is_a_frontend_error():
    with pytest.raises(FrontendError, match="shared parameter 'two.weight' is declared with"):
        trace(_TiedGroupedConvs, lambda _: (torch.randn(2, 5, 7),), (16, 32), {"x": "BCT"})


class _AddAlpha(nn.Module):
    def __init__(self, width, how):
        super().__init__()
        self.how, self.width = how, width
        self.a = nn.Linear(width, width, bias=False)
        self.f = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.a(x)
        f = self.f(F.gelu(h))
        return self.out({"alpha": lambda: torch.add(h, f, alpha=2), "sub": lambda: torch.sub(h, f, alpha=-2),
                         "width_alpha": lambda: torch.add(h, f, alpha=self.width // 16)}[self.how]())


def test_add_with_alpha_is_one_rule_with_subtraction_with_alpha():
    ops = [[(op.kind, op.attrs) for op in trace(lambda width: _AddAlpha(width, how), TOKENS, (16, 32),
                                                {"x": "BTF"}).graph.ops] for how in ("alpha", "sub")]
    assert ops[0] == ops[1] and ("scale", 2.0) in [(kind, a.get("base_factor")) for kind, a in ops[0]]


def test_an_alpha_of_one_in_the_first_build_only_is_refused():
    """alpha = width / 16 is 1 at width 16: still a multiplier varying across builds, not a plain add."""
    with pytest.raises(FrontendError, match="alpha must be one nonzero python number in every build"):
        trace(lambda width: _AddAlpha(width, "width_alpha"), TOKENS, (16, 32), {"x": "BTF"})


class _PositionShift(nn.Module):
    def __init__(self, width, how):
        super().__init__()
        self.how = how
        self.a = nn.Linear(width, width, bias=False)
        self.pos = nn.Embedding(8, width)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        ids = torch.arange(x.shape[1])
        ids = {"operator": lambda: ids + 1 - 1, "subtract": lambda: torch.subtract(ids + 1, 1)}[self.how]()
        return self.out(self.a(x) + self.pos(ids))


def test_a_subtracted_position_number_stays_a_position_index():
    kinds = [[op.kind for op in trace(lambda width: _PositionShift(width, how), TOKENS, (16, 32),
                                      {"x": "BTF"}).graph.ops] for how in ("operator", "subtract")]
    assert kinds[0] == kinds[1]


class _TiedNorms(nn.Module):
    """Two LayerNorms whose gains are one tensor in the builds ``tied`` selects."""

    def __init__(self, width, tied):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.out = nn.Linear(width, 5, bias=False)
        if tied(width):
            self.n2.weight = self.n1.weight

    def forward(self, x):
        return self.out(self.n2(self.a(self.n1(x))))


@pytest.mark.parametrize("tied, base, other", [
    (lambda width: width == 16, "one storage with n1.weight, n2.weight", "its own storage"),
    (lambda width: width == 32, "its own storage", "one storage with n1.weight, n2.weight")],
    ids=["tied_at_base", "tied_at_other"])
def test_parameter_sharing_that_changes_across_builds_is_refused(tied, base, other):
    with pytest.raises(FrontendError, match=f"parameter 'n1.weight' is {base} in the base build but {other} in the "
                                            "width=32 build: parameter sharing must be the same in every build"):
        trace(lambda width: _TiedNorms(width, tied), TOKENS, (16, 32), {"x": "BTF"})


class _TiedBlock(nn.Module):
    def __init__(self, width, tied):
        super().__init__()
        self.g = nn.Linear(width, width, bias=False)
        self.f = nn.Linear(width, width, bias=False)
        if tied:
            self.f.weight = self.g.weight

    def forward(self, x):
        return x + self.f(F.gelu(self.g(x)))


class _TiedStack(nn.Module):
    """Blocks whose two linears share a weight when ``tied_blocks(width)``; LayerNorm gains around the stack shared
    when ``tied_norms(depth)``."""

    def __init__(self, width, depth, tied_blocks, tied_norms):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.n1 = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(_TiedBlock(width, tied_blocks(width)) for _ in range(depth))
        self.n2 = nn.LayerNorm(width)
        self.out = nn.Linear(width, 5, bias=False)
        if tied_norms(depth):
            self.n2.weight = self.n1.weight

    def forward(self, x):
        h = self.n1(self.a(x))
        for block in self.blocks:
            h = block(h)
        return self.out(self.n2(h))


def _tied_stack(tied_blocks, tied_norms):
    return trace(lambda width, depth: _TiedStack(width, depth, tied_blocks, tied_norms), TOKENS, None, {"x": "BTF"},
                 axes={"width": (16, 32), "depth": (1, 2)})


def test_parameter_sharing_kept_in_every_build_traces_as_one_parameter():
    traced = _tied_stack(lambda width: True, lambda depth: True)
    assert traced.aliases == {"blocks.0.f.weight": "blocks.0.g.weight", "n2.weight": "n1.weight"}
    assert {"blocks.0.f.weight", "n2.weight"}.isdisjoint(traced.graph.params)


def test_parameter_sharing_that_changes_in_a_depth_build_is_refused():
    with pytest.raises(FrontendError, match="parameter 'n1.weight' is its own storage in the base build but one storage "
                                            "with n1.weight, n2.weight in the depth=2 build"):
        _tied_stack(lambda width: False, lambda depth: depth > 1)


def test_parameter_sharing_in_a_stack_block_that_changes_with_width_is_refused():
    with pytest.raises(FrontendError, match=r"parameter 'blocks\.\*\.f\.weight' is one storage with blocks\.\*\.f\.weight, "
                                            r"blocks\.\*\.g\.weight in the base build but its own storage in the "
                                            r"width=32 build"):
        _tied_stack(lambda width: width == 16, lambda depth: False)
