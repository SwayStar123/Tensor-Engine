"""Generality audit 2, frontend area: xfail demonstrations. Each asserts the general behaviour and fails today."""
import torch
import torch.nn.functional as F
import pytest
from torch import nn

from tensor_engine import trace
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import _symbolic_trace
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
        self.gate = nn.Linear(width, 1, bias=False)
        self.out = nn.Linear(width, 5, bias=False)
        self.softmax = nn.Softmax(-1)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.register_buffer("table", torch.ones(width))
        self.gain = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.width = width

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
            h = self.softmax(h)
        elif how == "softmax_function":
            h = F.softmax(h, dim=-1)
        elif how == "shared_biased_linear":
            h = self.biased(self.biased(h))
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
        elif how == "write_zero":
            h = h.clone()
            h[:, 0] = 0
        return self.out(h)


def _body(how):
    return lambda width: _Body(width, how)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-F-1: module_conformance backpropagates the sum of the outputs: rank-one head gradient")
def test_module_conformance_loss_is_not_rank_one_across_rows():
    """Cross-entropy at init with independent labels gives a head gradient of rank min(rows, classes - 1) = 4; the
    module recorder's loss (`_ModuleRecorder.loss`, sum of the returned values) gives rank 1."""
    build = _body("none")
    traced = trace(build, TOKENS, (16, 32), {"x": "BTF"})
    model = build(16)
    positions = _node_positions(_symbolic_trace(model), traced.stacks)
    roles_at = {positions[node]: roles for node, roles in traced.loss_roles.items()}
    recorder = _ModuleRecorder(model, traced.stacks)
    recorder.run(torch.randn(4, 8, 16))
    recorder.loss(roles_at).backward()
    assert torch.linalg.matrix_rank(model.out.weight.grad) > 1


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="GA2-F-2: an op returning no tensor (setitem) is skipped, not refused or traced")
def test_in_place_write_is_not_silently_dropped():
    """The write zeroes a row the example happens to hold at zero, so the graph check passes; the op still changes the
    model on other data. A node the frontend does not model must be refused, here as a mutation."""
    def example(m):
        x = torch.randn(3, 8, m.a.in_features)
        x[:, 0] = 0
        return (x,)

    with pytest.raises(FrontendError):
        trace(_body("write_zero"), example, (16, 32), {"x": "BTF"})


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-3: float subtraction is unsupported though add and neg are")
def test_subtraction_traces_as_add_of_a_negation():
    assert "add" in _kinds(_body("sub"))


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-4: a hand-written LayerNorm is not read as a norm (only the RMS spelling is matched)")
def test_hand_written_layer_norm_is_a_norm():
    """(x - mean) / sqrt(var + eps) * g + b equals F.layer_norm in value, so it is the same graph."""
    assert "norm" in _kinds(_body("manual_layer_norm"))


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-5: nn.Softmax is an unsupported module though F.softmax traces")
def test_softmax_module_traces_like_the_function():
    assert _kinds(_body("softmax_function"))           # the function spelling traces today
    assert _kinds(_body("softmax_module")) == _kinds(_body("softmax_function"))


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-6: a stack is found only through an integer in a module name")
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
    assert "stream" in [op.kind for op in traced.graph.ops]


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-7: a module applied twice is refused when it has a bias (weights share, biases do not)")
def test_shared_biased_linear_traces():
    assert "bias" in _kinds(_body("shared_biased_linear"))


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-8: a per-token scalar (size-1 feature axis) cannot broadcast over features")
def test_per_token_scalar_gate_traces():
    assert "mul" in _kinds(_body("token_gate"))


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-9: an expand's copy axis is misread when its neighbour has the same size (n_kv == n_rep)")
def test_repeat_kv_expand_with_equal_group_and_repeat_counts():
    """Llama's repeat_kv: kv[:, :, None].expand(B, n_kv, n_rep, T, hd).reshape(B, n_kv * n_rep, T, hd). It traces for
    (n_kv, n_rep) = (2, 3), (3, 2), (2, 4), (4, 2); (2, 2) is the same computation."""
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

    for n_kv, n_rep in ((2, 3), (3, 2)):
        trace(lambda width: Repeat(width, n_kv, n_rep), TOKENS, (16, 32), {"x": "BTF"})
    trace(lambda width: Repeat(width, 2, 2), TOKENS, (16, 32), {"x": "BTF"})


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-10: a growing fixed table is accepted added (Θ(1) entries stated) but refused multiplied")
def test_growing_buffer_product_follows_the_added_table_rule():
    assert "mul" in _kinds(_body("buffer_product"))


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="GA2-F-11: an unsupported module with a tuple output crashes with AttributeError")
def test_unsupported_tuple_module_is_a_frontend_error():
    with pytest.raises(FrontendError):
        trace(_body("gru"), TOKENS, (16, 32), {"x": "BTF"})


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="GA2-F-11: position numbers used as data crash with AttributeError")
def test_position_numbers_as_data_is_a_frontend_error_or_traces():
    with pytest.raises(FrontendError):
        trace(_body("position_numbers"), TOKENS, (16, 32), {"x": "BTF"})


@pytest.mark.xfail(strict=True, raises=FrontendError,
                   reason="GA2-F-12: an elementwise map is recognised only if listed (leaky_relu is not)")
def test_homogeneous_elementwise_map_traces():
    assert "act" in _kinds(_body("leaky_relu"))
