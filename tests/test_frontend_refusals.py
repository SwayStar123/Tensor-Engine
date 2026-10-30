"""Options and forms of supported ops that the traced graph cannot represent: refused with a precise error under
``check=False`` (where no graph check would catch them), or traced exactly as torch executes them."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine.frontend import FrontendError, _canonical_rms_norms, _record, _symbolic_trace, trace

TOKENS = lambda m: (torch.randn(2, 5, m.width),)  # noqa: E731


class _Block(nn.Module):
    """Two projections of the input handed to ``body(self, x, y)``."""

    def __init__(self, width, body):
        super().__init__()
        self.width = width
        self.body = body
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)

    def forward(self, x):
        return self.body(self, self.q(x), self.k(x))


def _trace(body, **options):
    return trace(lambda width: _Block(width, body), TOKENS, (8, 16), {"x": "BTF"}, **options)


def _scores(m, q, k):
    heads = lambda y: y.view(2, 5, 2, m.width // 2).transpose(1, 2)  # noqa: E731
    return heads(q) @ heads(k).transpose(-2, -1), heads(q)


@pytest.mark.parametrize("body", [
    lambda m, q, k: torch.div(q, 2.0, rounding_mode="floor"),
    lambda m, q, k: q.div(2.0, rounding_mode="trunc"),
], ids=["function", "method"])
def test_division_with_a_rounding_mode_is_refused(body):
    with pytest.raises(FrontendError, match="rounding_mode"):
        _trace(body, check=False)


def test_a_hand_written_rms_norm_divided_with_a_rounding_mode_is_not_canonicalised():
    class Floored(nn.Module):
        def forward(self, x):
            return torch.div(x, torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6), rounding_mode="floor")

    inputs = (torch.randn(2, 5, 8),)
    gm = _symbolic_trace(Floored(), inputs)
    assert not _canonical_rms_norms(gm, _record(gm, inputs))
    assert F.rms_norm not in {node.target for node in gm.graph.nodes}


@pytest.mark.parametrize("use_export", [False, True])
def test_softmax_without_a_dim_is_refused(use_export):
    def body(m, q, k):
        scores, values = _scores(m, q, k)
        return (F.softmax(scores) @ values).transpose(1, 2).flatten(2)

    with pytest.raises(FrontendError, match="softmax without an explicit dim"):
        _trace(body, check=False, use_export=use_export)


def test_layer_norm_default_eps_is_torchs_under_export():
    traced = _trace(lambda m, q, k: F.layer_norm(q, (m.width,)), use_export=True)     # runs the graph check
    (norm,) = [op for op in traced.graph.ops if op.kind == "norm"]
    assert norm.attrs["eps"] == 1e-5 and not norm.attrs.get("default_eps")


@pytest.mark.parametrize("norm", [F.layer_norm, F.rms_norm])
def test_a_computed_norm_gain_is_refused(norm):
    with pytest.raises(FrontendError, match="computed .* gain"):
        _trace(lambda m, q, k: norm(q, (m.width,), k[0, 0]), check=False)


def test_tensor_repeats_are_refused():
    def body(m, q, k):
        heads = q.view(2, 5, 2, m.width // 2)
        return heads.repeat_interleave(torch.tensor([1, 3]), dim=2).flatten(2)

    with pytest.raises(FrontendError, match="tensor of repeats"):
        _trace(body, check=False)


def test_a_fixed_projection_of_a_learned_value_is_refused():
    class Fourier(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.proj = nn.Linear(width, width)
            self.register_buffer("frequencies", torch.randn(width, width))

        def forward(self, x):
            return (self.proj(x) @ self.frequencies).sin()

    with pytest.raises(FrontendError, match="computed from 'proj"):
        trace(Fourier, TOKENS, (8, 16), {"x": "BTF"}, check=False)


def test_a_cast_to_a_non_floating_dtype_is_refused():
    with pytest.raises(FrontendError, match="casts a float tensor to torch.int64"):
        _trace(lambda m, q, k: q.to(torch.long).to(torch.float32), check=False)


class _Square(nn.Module):
    def forward(self, weight):
        return weight * weight


@pytest.mark.parametrize("module, example, layout", [
    (lambda width: nn.Linear(width, width), TOKENS, "BTF"),
    (lambda width: nn.LayerNorm(width), TOKENS, "BTF"),
    (lambda width: nn.Conv2d(3, width, 3), lambda m: (torch.randn(2, 3, 6, 6),), "BCHW"),
    (lambda width: nn.Embedding(11, width), lambda m: (torch.randint(0, 11, (2, 5)),), "BT"),
], ids=["linear", "layer_norm", "conv2d", "embedding"])
def test_a_parametrized_module_is_refused(module, example, layout):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inner = module(width)
            parametrize.register_parametrization(self.inner, "weight", _Square())

        def forward(self, x):
            return self.inner(x)

    with pytest.raises(FrontendError, match="inner: torch parametrizations"):
        trace(Model, example, (8, 16), {"x": layout}, check=False)


@pytest.mark.parametrize("layout", ["BT", "BTFF"])
def test_an_input_layout_names_every_axis(layout):
    with pytest.raises(FrontendError, match=f"layout '{layout}' names {len(layout)} axes, the input has 3"):
        trace(lambda width: _Block(width, lambda m, q, k: q), TOKENS, (8, 16), {"x": layout}, check=False)
