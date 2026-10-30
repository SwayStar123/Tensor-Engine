"""Frontend rules for the code paths current community models trace through (`test_community_model_corpus.py`):
runtime-built masks, hand-written norms and activations, KV-cache and GQA shapes, token flattening, Dynamo-inlined
modules and integer-input feature maps. Every trace runs the graph-equals-model check."""
import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import Mono
from tensor_engine.frontend import FrontendError, _exact_record, _symbolic_trace, trace
from tensor_engine.graph import Count, Dim

TOKENS = lambda m: (torch.randn(2, 4, m.width),)  # noqa: E731


class _Block(nn.Module):
    """A projection followed by ``body(self, y)``, read out by a linear map."""

    def __init__(self, width, body):
        super().__init__()
        self.width = width
        self.body = body
        self.proj = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        return self.out(self.body(self, self.proj(x)))


def _trace(body, **options):
    return trace(lambda width: _Block(width, body), TOKENS, (8, 16), {"x": "BTF"}, **options)


def _kinds(traced):
    return [op.kind for op in traced.graph.ops]


def _attention(mask_of):
    def body(self, y):
        b, t, _ = y.shape
        q = k = v = y.view(b, t, 2, -1).transpose(1, 2)
        positions = torch.arange(t)
        mask = mask_of(positions[None, None, :, None], positions[None, None, None, :]).expand(b, -1, t, t)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, t, -1)
    return body


def test_runtime_built_causal_mask_is_a_fixed_causal_table():
    traced = _trace(_attention(lambda q, k: k <= q))
    assert next(op for op in traced.graph.ops if op.kind == "softmax").attrs["mask"] == "causal"


def test_runtime_built_window_mask_is_a_keymask():
    """transformers' sliding window: ``kv > q - window`` and ``kv <= q``, combined with ``&``."""
    traced = _trace(_attention(lambda q, k: (k > q - 2) & (k <= q)))
    assert next(op for op in traced.graph.ops if op.kind == "keymask").attrs["count"] == 2


def test_position_index_arithmetic_is_a_fixed_table():
    """Rotary angles: position indices times a frequency buffer, through cos."""
    def body(self, y):
        angles = torch.arange(y.shape[1])[:, None].float() * torch.full((1,), 0.5)
        return y * angles.cos()
    traced = _trace(body)
    assert any(op.kind == "scale" and "table_value" in op.attrs for op in traced.graph.ops)


@pytest.mark.parametrize("spelling", ["rsqrt", "sqrt", "square", "self_product", "eps_first", "positional"])
def test_hand_written_rms_norm_is_an_rms_norm(spelling):
    def body(self, y):
        z = y.to(torch.float32)
        square = z.square() if spelling == "square" else z * z if spelling == "self_product" else z.pow(2)
        mean = torch.mean(square, -1, True) if spelling == "positional" else square.mean(-1, keepdim=True)
        variance = 1e-6 + mean if spelling == "eps_first" else mean + 1e-6
        return z / torch.sqrt(variance) if spelling == "sqrt" else torch.rsqrt(variance) * z
    traced = _trace(body)
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["norm_kind"] == "rms" and norm.attrs["eps"] == 1e-6


def test_mean_square_without_keepdim_is_not_an_rms_norm():
    def body(self, y):
        return y * torch.rsqrt(y.pow(2).mean(-1) + 1e-6)[..., None]
    with pytest.raises(FrontendError, match="pow"):
        _trace(body)


def test_concatenating_an_empty_cache_is_the_identity():
    def body(self, y):
        b, t, _ = y.shape
        q = y.view(b, t, 2, -1).transpose(1, 2)
        k = torch.cat([torch.tensor([]), q], dim=-2)
        return F.scaled_dot_product_attention(q, k, k).transpose(1, 2).reshape(b, t, -1)
    assert "concat" not in _kinds(_trace(body))


def test_grouped_query_heads_copied_per_query_head():
    """transformers' ``repeat_kv``: each of width / 8 key heads copied to the 2 query heads of its group."""
    class Grouped(_Block):
        def __init__(self, width):
            super().__init__(width, Grouped.attend)
            self.key = nn.Linear(width, width // 2, bias=False)

        @staticmethod
        def attend(self, y):
            b, t, _ = y.shape
            q = y.view(b, t, -1, 4).transpose(1, 2)
            k = self.key(y).view(b, t, -1, 4).transpose(1, 2)
            k = k[:, :, None].expand(b, k.shape[1], 2, t, 4).reshape(b, -1, t, 4)
            return F.scaled_dot_product_attention(q, k, k).transpose(1, 2).reshape(b, t, -1)

    traced = trace(Grouped, TOKENS, (8, 16), {"x": "BTF"})
    assert "expand" in _kinds(traced)


def test_copies_over_a_runtime_extent_stay_ambiguous():
    def body(self, y):
        return y.transpose(1, 2)[:, :, None, :].expand(-1, -1, y.shape[1], -1).sum(2).transpose(1, 2)
    with pytest.raises(FrontendError, match="ambiguous"):
        _trace(body)


def test_check_computes_through_explicit_float32_casts():
    """The module computes in float32 inside a float64 check; the graph models casts as identity."""
    def body(self, y):
        return torch.tanh(y.to(torch.float32) * 0.3).to(y.dtype)
    _trace(body)


def test_one_element_buffer_is_a_scalar_constant():
    """Gemma's embedding scale: a 0-d buffer sqrt(width)."""
    class Scaled(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y * self.scale)
            self.register_buffer("scale", torch.tensor(width ** 0.5))

    traced = trace(Scaled, TOKENS, (8, 16), {"x": "BTF"})
    linear = next(op for op in traced.graph.ops if op.param is traced.graph.params["proj.weight"])
    assert linear.attrs["factor"] == Mono.of(width=Fraction(1, 2))


def test_width_dependent_table_rejects_with_its_reason():
    class Rotated(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y * self.table)
            self.register_buffer("table", torch.linspace(0.5, 1.0, width))

    with pytest.raises(FrontendError, match="table that grows with a scaling axis"):
        trace(Rotated, TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("form", ["function", "module"])
def test_tanh_gelu_option_selects_its_activation(form):
    class Gelu(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: F.gelu(y, approximate="tanh") if form == "function"
                             else self.gelu(y))
            self.gelu = nn.GELU(approximate="tanh")

    traced = trace(Gelu, TOKENS, (8, 16), {"x": "BTF"})
    assert next(op for op in traced.graph.ops if op.kind == "act").attrs["fn"] == "gelu_tanh"


def test_unregistered_activation_option_rejects():
    with pytest.raises(FrontendError, match="select no registry activation"):
        _trace(lambda self, y: F.softplus(y, beta=2.0))


def test_hand_written_tanh_gelu_is_its_activation():
    """GPT-2's ``gelu_new``, operands in another order than the registry formula."""
    def body(self, y):
        inner = (y + torch.pow(y, 3.0) * 0.044715) * math.sqrt(2.0 / math.pi)
        return y * 0.5 * (torch.tanh(inner) + 1.0)
    traced = _trace(body)
    assert [op.attrs["fn"] for op in traced.graph.ops if op.kind == "act"] == ["gelu_tanh"]


def test_formula_with_a_shared_intermediate_is_not_rewritten():
    def body(self, y):
        cube = torch.pow(y, 3.0)
        gelu = 0.5 * y * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (y + 0.044715 * cube)))
        return gelu + cube
    with pytest.raises(FrontendError, match="pow"):
        _trace(body)


class _Patches(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 2, stride=2)
        self.cls = nn.Parameter(torch.randn(1, 1, width))
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, image):
        image = self.conv(image).flatten(2).transpose(1, 2)    # rebinds the argument name, as diffusers does
        image = torch.cat((self.cls.expand(image.shape[0], -1, -1), image), dim=1)
        return self.out(F.scaled_dot_product_attention(image, image, image))


@pytest.mark.parametrize("use_export", [False, True])
def test_patches_with_a_class_token_trace_under_fx_and_dynamo(use_export):
    """Dynamo inlines the Conv2d into torch.conv2d (refolded to the module) and names values after variables."""
    traced = trace(_Patches, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"image": "BCHW"},
                   use_export=use_export)
    assert any("spatial" in op.attrs for op in traced.graph.ops)
    concat = next(op for op in traced.graph.ops if op.kind == "concat")
    assert concat.attrs["source_extent"][1] == 1          # the class token, not the patch count


def test_addmm_with_flattened_tokens_is_a_linear_map():
    """GPT-2's Conv1D: rows of flattened tokens times a stored (in, out) weight."""
    class Conv1D(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.weight = nn.Parameter(torch.randn(width, 2 * width) * 0.1)
            self.bias = nn.Parameter(torch.zeros(2 * width))
            self.out = nn.Linear(2 * width, 3, bias=False)

        def forward(self, x):
            rows = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
            return self.out(rows.view(x.size()[:-1] + (2 * self.width,)))

    traced = trace(Conv1D, TOKENS, (8, 16), {"x": "BTF"}, use_export=True)
    assert [op.kind for op in traced.graph.ops][:2] == ["linear", "bias"]


class _Timestep(nn.Module):
    def __init__(self, width, consume=False):
        super().__init__()
        self.consume = consume
        self.register_buffer("frequencies", torch.exp(-torch.arange(4) / 4.0))
        self.embed = nn.Linear(8, width)
        self.proj = nn.Linear(8, width)
        self.out = nn.Linear(width, 3)

    def forward(self, x, timestep):
        angles = timestep[None].float()[:, None] * self.frequencies[None]
        features = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.consume:
            return self.out(self.proj(x) + features.sum())
        return self.out(self.proj(x) + self.embed(features)[:, None])


def test_integer_input_feature_map_enters_through_a_linear_map():
    """A diffusion timestep's sinusoidal embedding is a dense input of the time-embedding linear map."""
    example = lambda m: (torch.randn(1, 4, 8), torch.tensor(7))  # noqa: E731
    traced = trace(_Timestep, example, (8, 16), {"x": "BTF", "timestep": ""})
    assert any(s.name == "integer-input feature map" for s in traced.graph.stated)
    with pytest.raises(FrontendError, match="only through a linear map"):
        trace(lambda width: _Timestep(width, consume=True), example, (8, 16), {"x": "BTF", "timestep": ""})


def test_identity_dropout_reads_any_layout():
    class Pooled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 1)
            self.drop = nn.Dropout(0.0)
            self.out = nn.Linear(width, 3)

        def forward(self, image):
            return self.out(self.drop(self.conv(image).mean((2, 3))))

    trace(Pooled, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"image": "BCHW"})


def test_runtime_extent_selector_of_a_fixed_table_rejects():
    """SD3's cropped position table: the crop's bounds are computed from the input's size."""
    class Cropped(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.table[: y.shape[1] // 2 * 2])
            self.register_buffer("table", torch.linspace(-1.0, 1.0, 8)[:, None])

    with pytest.raises(FrontendError, match="selector computed from a runtime extent"):
        trace(Cropped, TOKENS, (8, 16), {"x": "BTF"})


def test_embedding_at_a_fixed_index_table_rejects():
    """T5's relative-position bias."""
    class Relative(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.bias(
                torch.arange(y.shape[1])[:, None] - torch.arange(y.shape[1])[None] + 4).mean(1))
            self.bias = nn.Embedding(8, 1)

    with pytest.raises(FrontendError, match="learned position bias"):
        trace(Relative, TOKENS, (8, 16), {"x": "BTF"})


def test_constant_minus_a_tensor_rejects_as_an_unsupported_op():
    with pytest.raises(FrontendError, match="unsupported op .*sub"):
        _trace(lambda self, y: 1 - torch.sigmoid(y))


def test_exact_record_computes_default_dtype_factories_in_float64():
    """A float32 table built in forward meets the float64 module of the exact records."""
    class Projected(nn.Module):
        def forward(self, x):
            return x @ torch.full((3, 3), 0.5)

    gm = _symbolic_trace(Projected())
    record = _exact_record(gm, (torch.randn(2, 3),))
    assert record["matmul"].dtype == torch.float64


def test_softmax_over_flattened_tokens_rejects():
    with pytest.raises(FrontendError, match="flattened batch and position"):
        _trace(lambda self, y: y.view(-1, y.shape[-1]).softmax(0).view(y.shape))


def test_group_norm_input_passed_by_keyword():
    trace(lambda width: _Keyword(width), lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"image": "BCHW"},
          use_export=True)


class _Keyword(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 1)
        self.out = nn.Linear(width, 3)

    def forward(self, image):
        return self.out(F.group_norm(input=self.conv(image), num_groups=4).mean((2, 3)))


def test_conv_with_a_buffer_bias_is_not_its_module_call():
    """Refolding conv2d into the module would drop a bias the module does not own."""
    class BufferBias(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 3, padding=1, bias=False)
            self.register_buffer("shift", torch.linspace(-1.0, 1.0, width))
            self.out = nn.Linear(width, 3)

        def forward(self, image):
            return self.out(F.conv2d(image, self.conv.weight, self.shift, padding=1).mean((2, 3)))

    with pytest.raises(FrontendError, match="conv2d"):
        trace(BufferBias, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"image": "BCHW"}, use_export=True)


def test_activation_input_passed_by_keyword():
    traced = _trace(lambda self, y: F.gelu(approximate="tanh", input=y))
    assert next(op for op in traced.graph.ops if op.kind == "act").attrs["fn"] == "gelu_tanh"


class _Grouped(nn.Module):
    def __init__(self, width, affine=True):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, padding=1)
        self.norm = nn.GroupNorm(4, width, affine=affine)
        if affine:          # not the identity gain and zero bias, so a misplaced gain or bias shows
            nn.init.normal_(self.norm.weight)
            nn.init.normal_(self.norm.bias)
        self.out = nn.Linear(width, 3)

    def forward(self, image):
        return self.out(F.silu(self.norm(self.conv(image))).mean((2, 3)))


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("affine", [True, False])
def test_group_norm_is_a_norm_over_each_channel_group_and_the_positions(use_export, affine):
    """nn.GroupNorm under FX, F.group_norm under Dynamo: a fixed group count, growing channels per group."""
    traced = trace(lambda width: _Grouped(width, affine), lambda m: (torch.randn(2, 3, 4, 4),), (8, 16),
                   {"image": "BCHW"}, use_export=use_export)
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    over = norm.attrs["over"]
    assert (over.groups, norm.attrs["norm_kind"], norm.attrs["channel_axis"]) == (4, "layer", 1)
    assert isinstance(over.extents[0], Dim) and all(isinstance(e, Count) for e in over.extents[1:])
    assert over.axes == (1, 2, 3) and len(over.extents) == 3
    assert (norm.param is not None) == affine


class _Spatial(nn.Module):
    """diffusers' UNet pieces: tokens back to an image after a transpose, a skip concat, nearest upsampling by 2.0."""

    def __init__(self, width, piece):
        super().__init__()
        self.piece = piece
        self.conv = nn.Conv2d(3, width, 3, padding=1)
        self.skip = nn.Conv2d(3, width, 1)
        self.proj = nn.Linear(width, width)
        self.mix = nn.Conv2d(2 * width if piece == "concat" else width, width, 3, padding=1)
        self.out = nn.Linear(width, 3)

    def forward(self, image):
        h = self.conv(image)
        b, c, height, width = h.shape
        if self.piece == "tokens":
            tokens = self.proj(h.view(b, c, height * width).transpose(1, 2))
            h = tokens.transpose(-1, -2).reshape(b, c, height, width) + h
        elif self.piece == "concat":
            h = torch.cat([h, self.skip(image)], dim=1)
        elif self.piece == "dropout":       # an entrywise mask on a conv layout, then on transposed tokens
            tokens = F.dropout(F.dropout(h, 0.1).view(b, c, height * width).transpose(1, 2), 0.1)
            h = tokens.transpose(-1, -2).reshape(b, c, height, width)
        else:
            h = F.interpolate(h, scale_factor=2.0, mode="nearest")
        return self.out(self.mix(h).mean((2, 3)))


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("piece", ["tokens", "concat", "upsample", "dropout"])
def test_spatial_layout_pieces_execute_exactly(piece, use_export):
    trace(lambda width: _Spatial(width, piece), lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"image": "BCHW"},
          use_export=use_export)


class _GroupedStack(nn.Module):
    """Bias-free, so every quantity is observed (a pre-bias output has no FX node): an affine norm's bias is a frozen
    zero, which the trace leaves out."""

    def __init__(self, width, affine):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(4, width, affine=affine)
        if affine:
            self.norm.bias.requires_grad_(False)
        self.mix = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, image):
        return self.out(self.mix(F.silu(self.norm(self.conv(image)))).mean((2, 3)))


@pytest.mark.slow
@pytest.mark.parametrize("affine", [False, True])
def test_group_norm_coefficients_conform_across_widths(affine):
    from tensor_engine import ADAM, derive, parameterize, validate
    build = lambda width: _GroupedStack(width, affine)  # noqa: E731
    example = lambda m: (torch.randn(4, 3, 4, 4),)  # noqa: E731
    traced = trace(build, example, (8, 16), {"image": "BCHW"})
    derivation = derive(traced.graph)
    checks = validate.module_conformance(build, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                         ratios=(4, 8, 16), seeds=8, device="cpu")
    norm = "norm.weight" if affine else "norm"
    assert {(check.quantity, check.name) for check in checks["width"]} >= {
        ("forward", norm), ("grad", norm), ("delta", norm), ("forward", "mix.weight")}
    failures = [check for axis_checks in checks.values() for check in axis_checks if check.exceeds(0.15)]
    assert not failures, "\n".join(map(str, failures))


class _Convolutions1d(nn.Module):
    """Whisper's front end: a stride-1 and a stride-2 Conv1d over (batch, channel, time), then token features."""

    def __init__(self, width, stride, padding):
        super().__init__()
        self.first = nn.Conv1d(4, width, 3, padding=padding)
        self.second = nn.Conv1d(width, width, 3, stride=stride, padding=padding)
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        h = F.gelu(self.second(F.gelu(self.first(x))))
        return self.out(h.permute(0, 2, 1))


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("stride, padding", [(1, 0), (1, 1), (2, 1)])
def test_conv1d_traces_with_a_time_axis_and_derives(stride, padding, use_export):
    from tensor_engine import ADAM, derive, parameterize
    traced = trace(lambda width: _Convolutions1d(width, stride, padding), lambda m: (torch.randn(2, 4, 9),), (8, 16),
                   {"x": "BCT"}, use_export=use_export)
    second = next(op for op in traced.graph.ops if op.param is traced.graph.params["second.weight"])
    expected = {"kernel_size": (3,)} | ({"stride": (stride,)} if stride != 1 else {}) \
        | ({"padding": (padding,)} if padding else {})
    assert second.attrs["spatial"] == expected
    assert set(parameterize(derive(traced.graph), ADAM)) == set(traced.graph.params)


class _PositionTable(nn.Module):
    """Whisper's decoder: token embeddings plus a learned table read at position ids replicated over an extent read
    in one of several ways, then split into heads (which needs a replicated batch axis to be the batch)."""

    def __init__(self, width, replicate, extent, reduce=False):
        super().__init__()
        self.width = width
        self.replicate = replicate
        self.extent = extent
        self.reduce = reduce
        self.embedding = nn.Embedding(16, width)
        self.table = nn.Parameter(torch.randn(8, width))
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, tokens):
        ids = torch.arange(tokens.shape[1]).unsqueeze(0)
        if self.extent == "unpack":
            count, _ = tokens.shape[:2]
        elif self.extent == "arithmetic":
            count = tokens.shape[0] * 1
        elif self.extent == "literal":
            count = 2
        elif self.extent == "mixed":
            count = tokens.shape[0] * tokens.shape[1]
        elif self.extent == "size_call":
            count = tokens.size(0)
        else:
            count = tokens.shape[0] if self.extent in ("batch", "keyword") else tokens.shape[1]
        if self.extent == "shape_slice":
            ids = ids.expand(tokens.shape[:2])
        elif self.extent == "size_slice":
            ids = ids.expand(tokens.size()[:2])
        elif self.extent == "torch_size":
            ids = ids.expand(torch.Size([tokens.shape[0], tokens.shape[1]]))
        elif self.extent == "keyword":
            ids = ids.expand(size=(count, -1)) if self.replicate == "expand" else ids.repeat(repeats=(count, 1))
        else:
            ids = ids.repeat(count, 1) if self.replicate == "repeat" else ids.expand(count, -1)
        if self.reduce:
            return self.out(self.table[ids].mean(0))
        h = self.embedding(tokens) + self.table[ids]
        heads = h.view(tokens.shape[0], tokens.shape[1], 2, -1).transpose(1, 2)
        return self.out(heads.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[1], -1))


def _trace_positions(replicate, extent, use_export, **options):
    return trace(lambda width: _PositionTable(width, replicate, extent, **options),
                 lambda m: (torch.randint(0, 16, (2, 4)),), (8, 16), {"tokens": "BT"}, use_export=use_export)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("replicate", ["repeat", "expand"])
@pytest.mark.parametrize("extent", ["batch", "unpack", "arithmetic", "size_call"])
def test_position_ids_replicated_over_the_batch_index_a_table(extent, replicate, use_export):
    """The replicated axis's extent reads the batch (directly, through ``b, t = x.shape[:2]`` or arithmetic), so it is
    the batch axis (fails as a position axis), and a mean over it is rejected as a batch reduction."""
    _trace_positions(replicate, extent, use_export)
    with pytest.raises(FrontendError, match="mean over the batch axis is not supported"):
        _trace_positions(replicate, extent, use_export, reduce=True)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("extent", ["shape_slice", "size_slice", "torch_size"])
def test_position_ids_expanded_to_a_shape_slice_index_a_table(extent, use_export):
    _trace_positions("expand", extent, use_export)
    with pytest.raises(FrontendError, match="mean over the batch axis is not supported"):
        _trace_positions("expand", extent, use_export, reduce=True)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("replicate", ["repeat", "expand"])
def test_position_ids_replicated_by_keyword_sizes(replicate, use_export):
    _trace_positions(replicate, "keyword", use_export)


@pytest.mark.parametrize("use_export", [False, True])
def test_position_ids_replicated_over_another_inputs_batch_extent(use_export):
    class TwoInputs(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.table = nn.Parameter(torch.randn(8, width))
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x, y):
            ids = torch.arange(x.shape[1]).unsqueeze(0).expand(y.shape[0], -1)
            return self.out(x + self.table[ids] + y).mean(1)

    trace(TwoInputs, lambda m: (torch.randn(2, 4, m.width), torch.randn(2, 4, m.width)), (8, 16),
          {"x": "BTF", "y": "BTF"}, use_export=use_export)


@pytest.mark.parametrize("replicate", ["repeat", "expand"])
def test_a_batch_of_one_keeps_its_role_under_fx_and_rejects_under_export(replicate):
    """FX keeps the batch extent's lineage; Dynamo erases a size-1 extent to a literal, so the replicated axis cannot
    be told from a position axis and the example is rejected rather than traced differently."""
    def build(use_export, **options):
        return trace(lambda width: _PositionTable(width, replicate, "batch", **options),
                     lambda m: (torch.randint(0, 16, (1, 4)),), (8, 16), {"tokens": "BT"}, use_export=use_export)

    build(False)
    with pytest.raises(FrontendError, match="mean over the batch axis is not supported"):
        build(False, reduce=True)
    with pytest.raises(FrontendError, match="keeps a size-1 axis of ids at a literal extent"):
        build(True)


def test_position_ids_replicated_over_a_mix_of_roles_reject():
    with pytest.raises(FrontendError, match=r"to extent \(tokens.shape\[0\] \* tokens.shape\[1\]\), which mixes the "
                                            r"roles \['batch', 'pos'\]"):
        _trace_positions("expand", "mixed", False, reduce=True)


def test_position_id_sizes_that_do_not_list_the_output_axes_reject():
    class Sized(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.table = nn.Parameter(torch.randn(8, width))

        def forward(self, x):
            ids = torch.arange(x.shape[1])[None, :, None]
            return self.table[ids.expand(x.shape[:2] + (1,))]

    with pytest.raises(FrontendError, match="do not list the 3 axes of its output"):
        trace(Sized, TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("replicate", ["repeat", "expand"])
def test_position_ids_replicated_over_a_position_extent_stay_a_position_axis(replicate, use_export):
    """A T x T grid of ids (the replicated axis reads the position extent) is a position axis: a mean over it is a
    position reduction, not a batch reduction."""
    class Grid(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.table = nn.Parameter(torch.randn(8, width))
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            ids = torch.arange(x.shape[1]).unsqueeze(0)
            ids = ids.repeat(x.shape[1], 1) if replicate == "repeat" else ids.expand(x.shape[1], -1)
            return self.out(self.table[ids].mean(0))

    traced = trace(Grid, TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    assert [op.kind for op in traced.graph.ops] == ["linear", "position_reduce", "linear"]


def test_position_ids_tiled_along_a_position_axis_reject():
    class Tiled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.table = nn.Parameter(torch.randn(8, width))

        def forward(self, x):
            return x + self.table[torch.arange(x.shape[1]).repeat(2)[:x.shape[1]]]

    with pytest.raises(FrontendError, match="repeat: repeat tiles a non-singleton axis of ids"):
        trace(Tiled, TOKENS, (8, 16), {"x": "BTF"}, use_export=True)


class _RandomBranch(nn.Module):
    """LayerDrop: skips the layer on a random draw in training."""

    def __init__(self, width, probability):
        super().__init__()
        self.width = width
        self.probability = probability
        self.layer = nn.Linear(width, width)

    def forward(self, x):
        if self.training and torch.rand([]) < self.probability:
            return x
        return self.layer(x)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("probability", [0.0, 0.5])
def test_random_control_flow_rejects_in_training_and_traces_in_eval(probability, use_export):
    build = lambda train: lambda width: _RandomBranch(width, probability).train(train)  # noqa: E731
    traced = trace(build(False), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    assert set(traced.graph.params) == {"layer.weight", "layer.bias"}
    with pytest.raises(FrontendError) as error:
        trace(build(True), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    assert str(error.value) == (
        "the forward branches on a random draw (e.g. LayerDrop: `if torch.rand([]) < p`); torch reports its condition "
        "computed by rand, lt: no single graph describes both outcomes, so no trace is made (trace with the branch "
        "off, e.g. in eval mode, or write it without Python control flow)")


def test_data_dependent_control_flow_on_activations_names_the_ops():
    class Branch(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.layer = nn.Linear(width, width)

        def forward(self, x):
            return self.layer(x) if x.sum() > 0 else x

    with pytest.raises(FrontendError) as error:
        trace(Branch, TOKENS, (8, 16), {"x": "BTF"})
    assert str(error.value) == (
        "the forward branches on tensor values; torch reports its condition computed by gt: no single graph "
        "describes both outcomes, so no trace is made (trace with the branch off, e.g. in eval mode, or write it "
        "without Python control flow)")


def test_conv3d_traces_and_is_live_at_its_executed_sizes():
    from tensor_engine import lint

    class Volume(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv3d(2, width, (2, 3, 1), stride=(1, 2, 1), padding=(1, 0, 0))
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.out(self.conv(x).mean((2, 3, 4)))

    traced = trace(Volume, lambda m: (torch.randn(2, 2, 3, 5, 2),), (8, 16), {"x": "BCDHW"})
    assert next(op for op in traced.graph.ops if "kernel" in op.attrs).attrs["spatial"] == {
        "kernel_size": (2, 3, 1), "stride": (1, 2, 1), "padding": (1, 0, 0)}
    assert [finding.kind for finding in lint(traced)] == []


def test_the_random_state_survives_the_fallback_from_fx_to_dynamo():
    """FX ran the draw concretely; the fallback restores the default generator, so a failed trace leaves no trace."""
    model = _RandomBranch(8, 0.5).train()
    inputs = TOKENS(model)
    state = torch.get_rng_state()
    with pytest.raises(FrontendError, match="random draw"):
        _symbolic_trace(model, inputs)
    assert torch.equal(torch.get_rng_state(), state)


def test_a_branch_report_without_ops_says_so_and_claims_no_random_draw():
    from tensor_engine.frontend import _data_dependent_branch

    class Report(Exception):
        gb_type = "Data-dependent branching"

    assert _data_dependent_branch(Report("Data-dependent branching\n  Explanation: ...")) == (
        "the forward branches on tensor values; torch's report lists no ops for its condition: no single graph "
        "describes both outcomes, so no trace is made (trace with the branch off, e.g. in eval mode, or write it "
        "without Python control flow)")
    assert _data_dependent_branch(RuntimeError("something else")) is None


@pytest.mark.parametrize("use_export", [False, True])
def test_same_padded_convolution_is_live_at_its_executed_sizes(use_export):
    from tensor_engine import lint

    class Same(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = nn.Conv2d(3, width, 3, padding="same")
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.out(self.conv(x).mean((2, 3)))

    traced = trace(Same, lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"}, use_export=use_export)
    assert [finding.kind for finding in lint(traced)] == []


def test_a_pretrained_frozen_lookup_table_summed_into_a_normalised_stream_derives():
    """The table's grown part has value 1, which equals `propagation_split`'s second term; the claim has no forward
    classification for it, so the term is classified by its role, as a dense pretrained weight's is."""
    from tensor_engine import ADAM, derive, parameterize

    class Positions(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.table = nn.Parameter(torch.randn(8, width), requires_grad=False)
            self.proj = nn.Linear(width, width, bias=False)
            self.norm = nn.LayerNorm(width)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            return self.out(self.norm(self.proj(x + self.table[torch.arange(x.shape[1])].unsqueeze(0))))

    traced = trace(Positions, TOKENS, (8, 16), {"x": "BTF"}, pretrained=True)
    rules = parameterize(derive(traced.graph), ADAM)
    assert set(rules) == set(traced.graph.params)
    assert rules["table"].lr is None
