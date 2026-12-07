"""Frontend rules for the code paths current community models trace through (`test_community_model_corpus.py`):
runtime-built masks, hand-written norms and activations, KV-cache and GQA shapes, token flattening, Dynamo-inlined
modules and input feature maps. Every trace runs the graph-equals-model check."""
import math
import operator
import random
import re
from fractions import Fraction
from types import SimpleNamespace

import numpy
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, Mono, derive, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import LOADED_COMPARISON_SDS, bounded_data, subgaussian_input
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import (_canonical_norms, _check_graph, _exact_record, _record, _symbolic_trace,
                                    node_block, trace)
from tensor_engine.fx_rewrites import (canonical_activations, explicit_equation, narrows_as_slices, stacks_as_cat,
                                       summed_stacks_promote_nothing)
from tensor_engine.graph import Count, Dim
from tensor_engine.primitives.act import range_claims
from tensor_engine.primitives.concat import Concat
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.rope import rotary
from tensor_engine.validate import _node_positions
from tensor_engine.index_maps import extents
from tests.cached import cache
from tests.metamorphic import COMPARED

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
    """A mean square without keepdim is not the RMS norm's statistic, so the norm rewrite leaves it, and the rsqrt of
    the per-token statistic it leaves is refused."""
    def body(self, y):
        return y * torch.rsqrt(y.pow(2).mean(-1) + 1e-6)[..., None]
    with pytest.raises(FrontendError, match="rsqrt: rsqrt of a computed tensor has no scale rule"):
        _trace(body)


def test_concatenating_an_empty_cache_is_the_identity():
    def body(self, y):
        b, t, _ = y.shape
        q = y.view(b, t, 2, -1).transpose(1, 2)
        k = torch.cat([torch.tensor([]), q], dim=-2)
        return F.scaled_dot_product_attention(q, k, k).transpose(1, 2).reshape(b, t, -1)
    assert "concat" not in _kinds(_trace(body))


def test_grouped_query_heads_copied_per_query_head():
    """transformers' ``repeat_kv``: each of width / 8 key heads copied to the 2 query heads of its group; the copies'
    source is laid out at the runtime position extent, so it executes at other lengths."""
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
    (source,) = [op for op in traced.graph.ops if op.output.name.endswith("_copies_source")]
    assert ("input", "x", 1) in source.attrs["physical_shape"] and 4 not in source.attrs["physical_shape"]
    for positions in (1, 3, 6):
        _check_at(Grouped(8), (torch.randn(2, positions, 8),), traced)


def test_copies_over_a_runtime_extent_stay_ambiguous():
    def body(self, y):
        return y.transpose(1, 2)[:, :, None, :].expand(-1, -1, y.shape[1], -1).sum(2).transpose(1, 2)
    with pytest.raises(FrontendError, match="ambiguous"):
        _trace(body)


@pytest.mark.parametrize("cast", ["to", "type"])
def test_check_computes_through_explicit_float32_casts(cast):
    """The module computes in float32 inside a float64 check; the graph models casts as identity."""
    def body(self, y):
        return getattr(torch.tanh(getattr(y, cast)(torch.float32) * 0.3), cast)(y.dtype)
    _trace(body)


def test_a_parameter_cast_reads_like_to():
    """transformers' routers read ``weight.type(torch.float32)``: the same use as ``weight.to(torch.float32)``."""
    def body(cast):
        return lambda self, y: F.linear(y, getattr(self.proj.weight, cast)(torch.float32))
    uses = [[(op.kind, sorted(op.attrs)) for op in _trace(body(cast)).graph.ops if op.param is not None]
            for cast in ("to", "type")]
    assert uses[0] == uses[1]


class _Latent(_Block):
    """Multi-head latent attention (DeepSeek-V3's MLA): keys and values up-projected from a normed low-rank latent,
    split per head (``split_first``: before the heads are moved ahead of the positions) into an unrotated key part and
    the value; a key part shared by every head, joined to the keys by ``join``."""

    def __init__(self, width, join, split_first=False):
        super().__init__(width, _Latent.attend)
        self.down = nn.Linear(width, 8 + 4, bias=False)         # the latent and the shared key part
        self.gain = nn.Parameter(torch.ones(8))                 # the latent's RMS norm, as transformers writes it
        self.up = nn.Linear(8, width // 8 * 12, bias=False)      # per head: a key part of 4, a value of 8
        self.join, self.split_first = join, split_first

    @staticmethod
    def attend(self, y):
        b, t, _ = y.shape
        q = y.view(b, t, -1, 8).transpose(1, 2)
        latent, shared = self.down(y).split([8, 4], dim=-1)
        latent = self.gain * (latent * torch.rsqrt(latent.pow(2).mean(-1, keepdim=True) + 1e-6))
        kv = self.up(latent).view(b, t, -1, 12)
        if self.split_first:
            key, value = (part.transpose(1, 2) for part in kv.split([4, 8], dim=-1))
        else:
            key, value = kv.transpose(1, 2).split([4, 8], dim=-1)
        keys = self.join(key, shared.view(b, 1, t, 4).expand(-1, key.shape[1], -1, -1))
        return F.scaled_dot_product_attention(q, keys, value).transpose(1, 2).reshape(b, t, -1)


def _written(key, shared):
    """transformers' DeepSeek-V3 ``expand_kv``: both parts copied into slices of a fresh tensor."""
    keys = key.new_empty(*key.shape[:-1], 8)
    keys[..., :4].copy_(key)
    keys[..., 4:].copy_(shared)
    return keys


def _joined(key, shared):
    return torch.cat([key, shared], dim=-1)


def _latent_rules(join, split_first=False):
    from tensor_engine import ADAM, parameterize
    traced = trace(lambda width: _Latent(width, join, split_first), TOKENS, (16, 32), {"x": "BTF"})
    rules = {name: (r.init_std, r.lr, r.eps) for name, r in parameterize(derive(traced.graph), ADAM).items()}
    return _kinds(traced), rules


class _Extents(nn.Module):
    """Tensors whose extents are literals, or follow the input's shape."""

    def forward(self, x):
        rows = x.shape[0]
        grouped = x.view(-1, 2, 3)
        best = grouped.topk(2, dim=-1)[0].sum(dim=-1)
        return {"viewed": grouped, "summed": best, "like": torch.zeros_like(best).bool(),
                "kept": grouped.amax(1, keepdim=True), "paired": x.view((rows, 2, -1)).max(dim=1).values,
                "sized": x.new_empty((rows, 6)), "sliced": x[:, :rows], "stored": x.new_zeros(4)}


@pytest.mark.parametrize("name, axis, fixed", [
    ("viewed", 1, True), ("viewed", -1, True), ("viewed", 0, False),      # a reshape's literal sizes, not its -1
    ("summed", 1, True), ("summed", -2, False), ("like", -1, True),        # through a top-k, a reduction, a like, a cast
    ("kept", 1, True), ("kept", 2, True), ("kept", 0, False),              # a kept reduced axis is 1
    ("paired", 0, False), ("paired", 1, False),                           # a size read from the input, a -1
    ("sized", 1, True), ("sized", 0, False), ("sliced", 1, False), ("stored", 0, True)])
def test_an_extent_is_fixed_only_where_a_literal_or_a_stored_shape_sets_it(name, axis, fixed):
    from tensor_engine.frontend import _Recorder
    from tensor_engine.fx_ops import fixed_extent
    gm = _symbolic_trace(_Extents(), (torch.randn(4, 6),))
    recorder = _Recorder(gm)
    recorder.run(torch.randn(4, 6))
    (output,) = [node for node in gm.graph.nodes if node.op == "output"]
    assert fixed_extent(output.args[0][name], axis, recorder.values) is fixed


def test_keys_written_into_slices_of_a_fresh_tensor_trace_as_their_concatenation():
    assert _latent_rules(_written) == _latent_rules(_joined)


def test_heads_split_after_moving_them_ahead_of_the_positions_keep_their_storage():
    """The value split off after the transpose is stored as before it: the attention reads it as split first."""
    assert _latent_rules(_joined)[1] == _latent_rules(_joined, split_first=True)[1]


def test_slices_written_with_an_overlap_are_not_a_concatenation():
    def overlapping(key, shared):
        keys = key.new_empty(*key.shape[:-1], 8)
        keys[..., :5].copy_(torch.cat([key, shared[..., :1]], dim=-1))
        keys[..., 4:].copy_(shared)
        return keys
    with pytest.raises(FrontendError) as error:
        _latent_rules(overlapping)
    assert str(error.value) == SLICE_WRITES


def _scalar_written(key, shared):
    keys = key.new_empty(*key.shape[:-1], 8)
    keys[..., :4].copy_(1.0)
    keys[..., 4:].copy_(shared)
    return keys


def _written_twice(key, shared):
    keys = key.new_empty(*key.shape[:-1], 8)
    keys[..., :4].copy_(key)
    keys[..., :4].copy_(key * 2)
    keys[..., 4:].copy_(shared)
    return keys


def _slice_read_too(key, shared):
    keys = key.new_empty(*key.shape[:-1], 8)
    part = keys[..., :4]
    part.copy_(key)
    keys[..., 4:].copy_(shared + part)
    return keys


def _cast_by_the_write(key, shared):
    keys = key.new_empty(*key.shape[:-1], 8)
    keys[..., :4].copy_(key.double())
    keys[..., 4:].copy_(shared)
    return keys


def _extent_from_the_input(key, shared):
    keys = key.new_zeros(*key.shape[:-1], 2 * key.shape[-2])        # 8 at the traced 4 positions, a zero tail past them
    keys[..., :4].copy_(key)
    keys[..., 4:8].copy_(shared)
    return keys


def _source_written_between(key, shared):
    keys, key = key.new_empty(*key.shape[:-1], 8), key.clone()
    keys[..., :4].copy_(key)
    key.mul_(2)                                                     # the concatenation would read the doubled keys
    keys[..., 4:].copy_(shared)
    return keys


SLICE_WRITES = ("keys: slices of a fresh tensor written by copy_ trace only as copies of same-shaped tensors "
                "tiling one axis of fixed extent, read after the last write, no source written before it (their "
                "torch.cat)")


@pytest.mark.parametrize("join", [_scalar_written, _written_twice, _slice_read_too, _cast_by_the_write,
                                  _extent_from_the_input, _source_written_between])
def test_slice_writes_that_are_no_tiling_by_tensors_reject(join):
    """A scalar source, a span written twice, a written slice also read, a source the write casts, an extent the input
    sets (tiled at the traced length only), a source written before the last write: no concatenation."""
    with pytest.raises(FrontendError) as error:
        _latent_rules(join)
    assert str(error.value) == SLICE_WRITES


def _halves(parts):
    """Both halves of a fresh (batch, positions, 2 width) tensor written from ``parts(y)``, then summed."""
    def body(self, y):
        w = self.width
        halves = y.new_zeros(y.shape[0], y.shape[1], 2 * w)
        first, second = parts(y)
        halves[..., :w].copy_(first)
        halves[..., w:].copy_(second)
        return halves[..., :w] + halves[..., w:]
    return body


def test_slices_written_from_tokens_trace_as_a_concatenation_at_every_length():
    """Sources with the destination's extent on every axis (the tokens, a linear map of them) are its tiles at any
    length, not only the traced one."""
    body = _halves(lambda y: (y, y * 2))
    joined = lambda self, y: (lambda halves: halves[..., :self.width] + halves[..., self.width:])(  # noqa: E731
        torch.cat([y, y * 2], dim=-1))
    traced = trace(lambda width: _Block(width, body), TOKENS, (8, 16), {"x": "BTF"})
    assert _kinds(traced) == _kinds(trace(lambda width: _Block(width, joined), TOKENS, (8, 16), {"x": "BTF"}))
    for positions in (1, 3, 6):
        _check_at(_Block(8, body), (torch.randn(2, positions, 8),), traced)


@pytest.mark.parametrize("use_export", [False, True])
def test_pooled_features_written_into_every_position_are_not_a_concatenation(use_export):
    """Two (batch, 1, width) features copied into a (batch, positions, 2 width) tensor pass the shape checks at one
    position; at more, copy_ broadcasts them over the positions where the concatenation stays one position long."""
    body = _halves(lambda y: (y.mean(1, keepdim=True), y.amax(1, keepdim=True)))
    one_position = lambda m: (torch.randn(2, 1, m.width),)  # noqa: E731
    with pytest.raises(FrontendError, match="copy_ into a slice .* on axis 1 provably equals"):
        trace(lambda width: _Block(width, body), one_position, (8, 16), {"x": "BTF"}, use_export=use_export)


@pytest.mark.parametrize("use_export", [False, True])
def test_tokens_written_into_fixed_length_slices_are_not_a_concatenation(use_export):
    """(B, T, D) tokens and twice them copied into two length-2 token slices of a fresh (B, 4, D) tensor tile it at
    T = 2; at T = 1, copy_ broadcasts each over its slice where the concatenation is two tokens long."""
    def body(self, y):
        tiles = y.new_zeros(y.shape[0], 4, y.shape[2])
        tiles[:, :2].copy_(y)
        tiles[:, 2:].copy_(2 * y)
        return tiles.sum(1, keepdim=True) + y
    two_positions = lambda m: (torch.randn(2, 2, m.width),)  # noqa: E731
    with pytest.raises(FrontendError, match="copy_ into a slice .* on axis 1 provably equals the tensor's \\(the "
                                            "slice's"):
        trace(lambda width: _Block(width, body), two_positions, (8, 16), {"x": "BTF"}, use_export=use_export)


@pytest.mark.parametrize("from_input", [False, True], ids=["literal_destination", "destination_from_the_input"])
def test_a_token_axis_dynamo_keeps_static_is_not_proven_to_tile_the_slices(from_input):
    """With the token axis static at T = 2, Dynamo records T (and a destination length written from it) as integers: a
    specialisation of the traced input, not a literal of the module; at T = 1, copy_ broadcasts each source."""
    def body(self, y):
        tiles = y.new_zeros(y.shape[0], 2 * y.shape[1] if from_input else 4, y.shape[2])
        tiles[:, :2].copy_(y)
        tiles[:, 2:].copy_(2 * y)
        return tiles.sum(1, keepdim=True) + y

    def static_tokens(m):
        tokens = torch.randn(2, 2, m.width)
        torch._dynamo.mark_static(tokens, 1)
        return (tokens,)

    with pytest.raises(FrontendError, match="copy_ into a slice .* on axis 1 provably equals the tensor's \\(the "
                                            "slice's"):
        trace(lambda width: _Block(width, body), static_tokens, (8, 16), {"x": "BTF"}, use_export=True)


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


class _HandWrittenBlock(nn.Module):
    """A residual block with a hand-written RMS norm and tanh GELU (both rewritten by the canonical graph)."""

    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width, bias=False)

    def forward(self, x):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        y = self.fc(y)
        return x + 0.5 * y * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (y + 0.044715 * torch.pow(y, 3.0))))


class _HandWrittenStack(nn.Module):
    def __init__(self, depth, width=8):
        super().__init__()
        self.blocks = nn.ModuleList(_HandWrittenBlock(width) for _ in range(depth))
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def test_rewritten_nodes_keep_their_block():
    """The norm and activation a rewrite inserts stay in their block: outside the stack each build has the same nodes,
    so the returned value's structural position is the same at every depth (P420 gemma: conformance refused it)."""
    outside = []
    for depth in (1, 3):
        x = (torch.randn(2, 4, 8),)
        gm = _symbolic_trace(_HandWrittenStack(depth), x)
        canonical_activations(gm)
        _canonical_norms(gm, _record(gm, x))
        rewritten = [n for n in gm.graph.nodes if n.target in (F.rms_norm, F.gelu)]
        assert all(node_block(n, {"blocks": frozenset()}) is not None for n in rewritten)
        assert len(rewritten) == 2 * depth
        positions = _node_positions(gm, {"blocks": frozenset()})
        outside.append([n.op for n in gm.graph.nodes if positions[n.name][0] == "outside"])
    assert outside[0] == outside[1]


class _ConstantBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + self.fc(x) * torch.tensor(0.5)


class _ConstantStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(_ConstantBlock(8) for _ in range(2))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_blocks_lifting_a_tensor_constant_each_have_one_structure():
    """The tracer names each block's lifted constant apart (``_tensor_constant0``, ``1``): one structural op."""
    gm = _symbolic_trace(_ConstantStack(), (torch.randn(2, 8),))
    assert len({n.target for n in gm.graph.nodes if n.op == "get_attr" and "constant" in n.target}) == 2
    positions = _node_positions(gm, {"blocks": frozenset()})
    assert [p for p in positions.values() if p[0] == "stack"].count(("stack", "blocks", 0)) == 2


@pytest.mark.parametrize("shared", [True, False])
def test_formula_with_a_shared_intermediate_is_not_rewritten(shared):
    """The tanh GELU formula is rewritten to its activation, unless another node reads its cube: then it traces op by
    op (the graph check passes either way)."""
    def body(self, y):
        cube = torch.pow(y, 3.0)
        gelu = 0.5 * y * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (y + 0.044715 * cube)))
        return gelu + cube if shared else gelu
    activations = [op.attrs["fn"] for op in _trace(body).graph.ops if op.kind == "act"]
    assert activations == (["tanh"] if shared else ["gelu_tanh"])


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
    assert extents(traced.graph)[concat.output].axis[1] == 1        # the class token, not the patch count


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


def test_flattened_tokens_flattened_again_are_the_same_rows():
    """Mixtral flattens the tokens for its MoE block, and its router flattens them again (a same-shape reshape)."""
    def body(self, y):
        b, t, d = y.shape
        return self.proj(y.view(-1, d).reshape(-1, d)).view(b, t, d)
    assert _kinds(_trace(body)) == ["linear", "linear", "linear"]


def test_new_feature_axes_of_flattened_tokens_keep_their_token_storage():
    """A map that adds a feature axis to flattened token rows (a group of matrices) is stored per (batch, position),
    so its rows unflatten back to them."""
    class Members(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.weight = nn.Parameter(torch.randn(2, width, width) / width ** 0.5)
            self.out = nn.Linear(width, 3, bias=False)

        def forward(self, x):
            b, t, d = x.shape
            return self.out(grouped_linear(x.view(-1, d), self.weight).view(b, t, 2, d).sum(2))

    assert _kinds(trace(Members, TOKENS, (8, 16), {"x": "BTF"}))[:1] == ["grouped"]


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


class _PerSample(_Timestep):
    """SD3's timestep: one float per sample (layout "B"), embedded sin-cos."""

    def forward(self, x, timestep):
        angles = timestep[:, None].float() * self.frequencies[None]
        features = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.consume:
            return self.out(self.proj(x) + features.sum())
        return self.out(self.proj(x) + self.embed(features)[:, None])


class _ScalarMap(nn.Module):
    """A per-sample scalar ``sig`` mapped to width features by ``feature(self, sig)``, read by a linear map."""

    def __init__(self, width, feature):
        super().__init__()
        self.width, self.feature = width, feature
        self.register_buffer("frequencies", _inverse_frequencies(width))
        self.embed = nn.Linear(width, width)
        self.out = nn.Linear(width, 3)

    def forward(self, x, sig):
        return self.out(x + self.embed(self.feature(self, sig))[:, None])


def _sin_cos(self, sig):
    angles = sig[:, None] * self.frequencies[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


SCALAR = lambda m: (torch.randn(2, 4, m.width), torch.rand(2))  # noqa: E731


def _scalar_trace(feature, module=_ScalarMap):
    return trace(lambda width: module(width, feature), SCALAR, (8, 16), {"x": "BTF", "sig": "B"})


@pytest.mark.parametrize("feature", [
    lambda self, sig: sig[:, None] * torch.arange(self.width).float()[None],
    lambda self, sig: sig[:, None] * torch.ones(self.width)[None] / self.width,
    lambda self, sig: F.one_hot((sig * 3).long(), self.width).float(),
], ids=["ramp", "shrinking", "one-hot"])
def test_input_feature_map_whose_rms_changes_with_the_width_rejects(feature):
    """Each build's map is compared on the base build's draw of ``sig`` (drawn anew per build here), so the draw
    cannot hide a ramp; a map shrinking with the width, or sparse like a one-hot, rejects as well."""
    for seed in range(10):
        torch.manual_seed(seed)
        with pytest.raises(FrontendError, match="the input feature map's RMS changes with width"):
            _scalar_trace(feature)


@pytest.mark.parametrize("ratio, accepted", [(1 + 1e-8, True), (1.015, False), (1 / (1 + 1e-8), True),
                                             (1 / 1.015, False)])
def test_input_feature_map_rms_drift_is_accepted_only_within_a_relative_1e_6(ratio, accepted):
    """Compared on the same data in every build, the RMS must equal the base build's to a relative 1e-6: a 1.5% drift
    (which reads as exponent 0 at denominator 16) is refused."""
    def feature(self, sig):
        return (1 + sig)[:, None] * torch.full((self.width,), ratio if self.width == 16 else 1.0)[None]

    if accepted:
        assert any(s.name == "input feature map" for s in _scalar_trace(feature).graph.stated)
    else:
        with pytest.raises(FrontendError, match="the input feature map's RMS changes with width"):
            _scalar_trace(feature)


def test_input_feature_map_that_is_zero_rejects():
    with pytest.raises(FrontendError, match="the input feature map is zero on the traced draw"):
        _scalar_trace(lambda self, sig: sig[:, None] * torch.zeros(self.width)[None])


def _sin_cos_matmul(self, sig):
    """transformers' spelling: a float32 matmul of the scalar column and the frequency row."""
    angles = sig[:, None].float() @ self.frequencies[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def test_input_feature_map_is_reevaluated_in_float64():
    assert any(s.name == "input feature map" for s in _scalar_trace(_sin_cos_matmul).graph.stated)


def test_input_feature_map_of_an_input_scaling_with_the_batch_keeps_each_builds_draw():
    """``sig`` has the batch's extent, which differs between the builds: each build reads its own draw."""
    class Batched(_ScalarMap):
        def __init__(self, width, batch):
            super().__init__(width, lambda self, sig: _sin_cos(self, sig.reshape(self.batch)))
            self.batch = batch

    traced = trace(Batched, lambda m: (torch.randn(m.batch, 4, m.width), torch.rand(m.batch)), None,
                   {"x": "BTF", "sig": "B"}, axes={"width": (8, 16), "batch": (2, 4)})
    assert any(s.name == "input feature map" for s in traced.graph.stated)


def test_sin_cos_input_feature_map_enters_as_a_dense_input():
    """Its mean square is 1/2 at every width, on any draw of ``sig``."""
    for seed in range(10):
        torch.manual_seed(seed)
        traced = _scalar_trace(_sin_cos)
        assert any(s.name == "input feature map" for s in traced.graph.stated)
        embed = next(op for op in traced.graph.ops if op.param is traced.graph.params["embed.weight"])
        assert embed.inputs[0].producer is None and embed.inputs[0].encoding == "dense"
        assert embed.inputs[0].origin == "capped_map"


class _ExpMap(_ScalarMap):
    def forward(self, x, sig):
        return self.out(x + torch.exp(self.embed(self.feature(self, sig)))[:, None])


def test_exp_of_a_capped_feature_map_needs_no_data_premise():
    """sin and cos cap the feature map's entries at 1 (`frontend._capped_node`): exp of a linear map of it reads a
    sub-Gaussian input at init, resting on no data premise (the map is the frontend's, not data)."""
    d = derive(_scalar_trace(_sin_cos, _ExpMap).graph)
    premises = {s for s in d.stated if s.name.startswith(("bounded input range", "sub-Gaussian input", "bounded data"))}
    assert premises == {subgaussian_input("exp", "exp", range_claims("exp"))}


def test_exp_of_a_per_sample_scalar_input_rests_on_bounded_data():
    """A per-sample scalar input used as features through a view is the caller's data (`frontend._placeholder_view`):
    exp of a linear map of it reads a sub-Gaussian input resting on its bounded data premise."""
    class OneFeature(_ExpMap):
        def __init__(self, width, feature):
            super().__init__(width, feature)
            self.embed = nn.Linear(1, width)

    t = _scalar_trace(lambda self, sig: sig[:, None], OneFeature)
    (data,) = [x for op in t.graph.ops for x in op.inputs if x.producer is None and x.encoding == "dense"
               and x.origin == "data" and x.name != "x"]
    premises = {s for s in derive(t.graph).stated if s.name.startswith(("sub-Gaussian input", "bounded data"))}
    assert premises == {subgaussian_input("exp", "exp", range_claims("exp")), bounded_data(data.name)}


def test_exp_of_an_uncapped_feature_map_is_refused():
    """A feature map of fixed tables whose last ops cap nothing (a scaled ones row) has no derived entry tail and is
    not data either: exp of a linear map of it is refused."""
    feature = lambda self, sig: (1 + sig)[:, None] * torch.ones(self.width)[None]  # noqa: E731
    with pytest.raises(FrontendError, match="derives neither a bounded range nor a sub-Gaussian law at init"):
        _scalar_trace(feature, _ExpMap)


def test_graph_check_compares_input_gradients():
    """A module equal in value and parameter gradients but not in its input's gradient fails the check."""
    class Shifted(_Block):
        def forward(self, x):
            return super().forward(x) + (x - x.detach()).sum()

    traced = _trace(lambda self, y: y)
    model, inputs = Shifted(8, lambda self, y: y), (torch.randn(2, 4, 8),)
    gm = _symbolic_trace(model, inputs)
    with pytest.raises(FrontendError, match="graph check input gradient for input 0 differs"):
        _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs))


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("timestep, layout", [(torch.tensor(7), ""), (torch.tensor([0.3, 2.5]), "B")],
                         ids=["integer", "per-sample float"])
def test_input_feature_map_enters_through_a_linear_map(timestep, layout, use_export):
    """A diffusion timestep's sinusoidal embedding (an integer, or SD3's float per sample) is a dense input of the
    time-embedding linear map; any other use rejects."""
    module = _Timestep if layout == "" else _PerSample
    example = lambda m: (torch.randn(len(timestep.reshape(-1)), 4, 8), timestep)  # noqa: E731
    traced = trace(module, example, (8, 16), {"x": "BTF", "timestep": layout}, use_export=use_export)
    assert any(s.name == "input feature map" for s in traced.graph.stated)
    with pytest.raises(FrontendError, match="only through a linear map"):
        trace(lambda width: module(width, consume=True), example, (8, 16), {"x": "BTF", "timestep": layout},
              use_export=use_export)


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


class _Cropped(_Block):
    """A fixed table of 8 positions (not growing with the width) cropped by bounds computed from the input's extent."""

    def __init__(self, width, body):
        super().__init__(width, body)
        self.register_buffer("table", torch.linspace(-1.0, 1.0, 8)[:, None])


def _centred(self, y):
    top = (8 - y.shape[1]) // 2
    return self.table[top: top + y.shape[1]]


def _check_at(model, inputs, traced, ratios=None):
    """The graph-equals-model check at other inputs (and with ``ratios`` other scales) than the trace's."""
    gm = _symbolic_trace(model, inputs)
    _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs), ratios)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("body, extents", [
    pytest.param(lambda self, y: y + self.table[: y.shape[1] // 2 * 2], (6, 2), id="prefix"),
    pytest.param(lambda self, y: y + _centred(self, y), (6, 3, 9, 10), id="centred"),
    pytest.param(lambda self, y: y * _centred(self, y), (6, 3, 9, 10), id="scaled"),
    pytest.param(lambda self, y: y + self.table.reshape(2, 4, 1)[1, : y.shape[1]].reshape(y.shape[1], -1), (3, 2),
                 id="viewed"),
    pytest.param(lambda self, y: y + self.table[8 + -y.shape[1]:], (6, 3), id="negated"),
    pytest.param(lambda self, y: y + self.table[y.shape[1] % 2: y.shape[1] % 2 + y.shape[1]], (5, 6, 3), id="mod"),
    pytest.param(lambda self, y: y + self.table[: y.shape[1]].float().contiguous(), (6, 3), id="cast"),
    pytest.param(lambda self, y: y + self.table[: y.shape[1]].unsqueeze(0).expand(2, -1, -1), (6, 3), id="expanded"),
])
def test_runtime_cropped_fixed_table_executes_at_other_extents(body, extents, use_export):
    """A crop's bounds are re-evaluated from the runtime extent: a selection frozen at the traced 4 positions fails the
    check at other extents (an odd one floors the centred crop's offset; past 8 its start is negative, so it keeps the
    last row, broadcast over the positions)."""
    traced = trace(lambda width: _Cropped(width, body), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    assert any("table_selection" in op.attrs for op in traced.graph.ops)
    for positions in extents:
        _check_at(_Cropped(8, body), (torch.randn(2, positions, 8),), traced)


def test_runtime_cropped_table_expanded_to_the_batch_extent_rejects():
    """Only position extents are runtime selectors: a size read from the batch axis would freeze at the traced one."""
    body = lambda self, y: y + self.table[: y.shape[1]].unsqueeze(0).expand(y.shape[0], -1, -1)  # noqa: E731
    with pytest.raises(FrontendError, match="expand: the table selector sym_size_int is not an integer expression"):
        trace(lambda width: _Cropped(width, body), TOKENS, (8, 16), {"x": "BTF"}, use_export=True)


def test_table_cropped_by_an_integer_input_extent_reads_its_encoded_input():
    """The crop reads the ids' extent before they are embedded: its lineage moves to the embedded graph input."""
    class Embedded(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(32, width)
            self.out = nn.Linear(width, 3, bias=False)
            self.register_buffer("table", torch.linspace(-1.0, 1.0, 8)[:, None])

        def forward(self, tokens):
            positions = self.table[: tokens.shape[1]]
            return self.out(self.embed(tokens) + positions)

    ids = lambda m: (torch.randint(0, 32, (2, 4)),)  # noqa: E731
    traced = trace(Embedded, ids, (8, 16), {"tokens": "BT"})
    _check_at(Embedded(8), (torch.randint(0, 32, (2, 7)),), traced)


class _PatchCrop(nn.Module):
    """SD3's ``PatchEmbed.cropped_pos_embed``: a fixed 6 x 6 table cropped, centred, to the runtime patch grid."""

    def __init__(self, width, scale):
        super().__init__()
        self.scale = scale
        self.patch = nn.Conv2d(3, width, 2, stride=2)
        self.out = nn.Linear(width, 3, bias=False)
        self.register_buffer("table", torch.linspace(-1.0, 1.0, 36).reshape(1, 36, 1))

    def forward(self, image):
        height, width = image.shape[-2] // 2, image.shape[-1] // 2
        top, left = (6 - height) // 2, (6 - width) // 2
        tokens = self.patch(image).flatten(2).transpose(1, 2)
        table = self.table.reshape(1, 6, 6, -1)[:, top:top + height, left:left + width, :].reshape(1, -1, 1)
        return self.out(tokens * table if self.scale else tokens + table)


@pytest.mark.parametrize("scale", [False, True])
def test_two_dimensional_crop_executes_at_other_extents(scale):
    """Traced on a square image, run on rectangular ones: equal extents keep their own lineage (Dynamo's duck shaping
    would read the height for the width)."""
    traced = trace(lambda width: _PatchCrop(width, scale), lambda m: (torch.randn(2, 3, 8, 8),), (8, 16),
                   {"image": "BCHW"})
    for height, width in ((12, 4), (4, 10)):
        _check_at(_PatchCrop(8, scale), (torch.randn(2, 3, height, width),), traced)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("body, message", [
    (lambda self, y: y + self.table[8 // y.shape[1] - 2: 8 // y.shape[1] - 2 + y.shape[1]],
     r"the table selector floordiv\w* is not"),
    (lambda self, y: y + self.table[y.shape[0] - 2: y.shape[0] - 2 + y.shape[1]], r"the table selector \w+ is not"),
    (lambda self, y: y + self.table[: y.shape[0]].unsqueeze(1), r"the table selector \w+ is not"),
    (lambda self, y: y + self.table[self.width // 8: self.width // 8 + y.shape[1]],
     "the runtime selection of a fixed table differs between builds"),
    (lambda self, y: y + self.table[: y.shape[1]] * 2, r"mul\w* reads a fixed table selected by runtime extents"),
    (lambda self, y: y + self.table[: y.shape[1]].to(torch.float16),
     r"to\w* rounds the entries of a runtime-selected fixed table \(torch.float32 to torch.float16\)"),
], ids=["divided-by-extent", "batch-extent", "batch-only", "width-dependent", "arithmetic", "rounding-cast"])
def test_runtime_table_selection_outside_its_class_rejects(body, message, use_export):
    """Selectors are integer expressions of runtime position extents (+, -, negation, *, and floor division or remainder
    by a positive constant), the same in every build; a selector reading the batch extent alone rejects too (it was
    frozen at the traced batch). The selected table is viewed, selected, cast exactly, added or multiplied, nothing
    else."""
    with pytest.raises(FrontendError, match=message):
        trace(lambda width: _Cropped(width, body), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)


class _GrowingCrop(nn.Module):
    """SD3's position table: a sin-cos buffer over an 8 x 8 grid and the width, centre-cropped to the input's grid
    and added to its patch tokens (width-valued reshapes, ``sincos`` 2-D)."""

    def __init__(self, width, view="2d"):
        super().__init__()
        self.width, self.view = width, view
        self.proj = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 3, bias=False)
        self.register_buffer("table", _sincos(64, width)[None])

    def forward(self, x):
        b, h, w, _ = x.shape
        if self.view == "prefix":
            crop = self.table[:, : h * w]
        else:
            top, left = (8 - h) // 2, (8 - w) // 2
            grid = self.table.reshape(1, 8, 8, -1)[:, top: top + h, left: left + w, :]
            crop = grid.reshape(1, -1, grid.shape[-1])
        return self.out(self.proj(x).reshape(b, h * w, -1) + crop)


GRID = lambda m: (torch.randn(2, 2, 3, m.width),)  # noqa: E731


@pytest.mark.parametrize("view", ["2d", "prefix"])
def test_runtime_selection_of_a_growing_buffer_replays_on_the_loaded_buffer(view):
    """The crop is replayed at the runtime grid on the buffer loaded at each width; the width-valued reshape reads the
    feature `Dim` (8, 16 and 32 in the three builds)."""
    traced = trace(lambda width: _GrowingCrop(width, view), GRID, (8, 16), {"x": "BHWF"}, use_export=True)
    offset = next(op for op in traced.graph.ops if op.kind == "offset")
    assert offset.attrs["buffer"] == "table" and "table_value" not in offset.attrs
    assert any(isinstance(arg, Dim) for _, args in offset.attrs["table_selection"] for arg in args) == (view == "2d")
    for width, h, w in ((8, 2, 3), (16, 2, 3), (8, 5, 4), (16, 3, 3)):
        _check_at(_GrowingCrop(width, view), (torch.randn(2, h, w, width),), traced, traced.ratios({"width": width}))


class GrowingAttribute(_Block):
    """A growing table held as a plain attribute, cropped to the positions."""

    def __init__(self, width):
        super().__init__(width, lambda self, y: y + self.table[: y.shape[1]])
        self.table = torch.linspace(-1.0, 1.0, 8 * width).reshape(8, width)


@pytest.mark.parametrize("use_export", [False, True])
def test_runtime_selection_of_a_growing_table_that_is_no_buffer_rejects(use_export):
    """A growing table that is a plain attribute has no values at other scales to replay the selection on."""
    with pytest.raises(FrontendError, match=r"a fixed table selected by runtime extents grows with a scaling axis "
                                            r"\[\(8, 8\), \(8, 16\), \(8, 32\)\] and is not a module buffer"):
        trace(GrowingAttribute, TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)


def test_runtime_selection_differing_by_other_than_a_feature_size_rejects():
    """A crop to width / 2 + 1 features (5 and 9) names no feature size."""
    class Shifted(_GrowingCrop):
        def forward(self, x):
            b, h, w, _ = x.shape
            crop = self.table[:, : h * w, : self.width // 2 + 1]
            return self.out(self.proj(x).reshape(b, h * w, -1) + crop.sum(-1, True))

    with pytest.raises(FrontendError, match="differs between builds other than by a feature size"):
        trace(Shifted, GRID, (8, 16), {"x": "BHWF"}, use_export=True)


@pytest.mark.parametrize("factory", ["zeros", "ones"])
def test_a_factory_sized_by_runtime_extents_is_a_fixed_table(factory):
    """An all-zero additive mask and an all-true boolean one, both sized by the input's positions."""
    def attend(self, y):
        size = (1, 1, y.shape[1], y.shape[1])
        mask = torch.zeros(size) if factory == "zeros" else torch.ones(size, dtype=torch.bool)
        return F.scaled_dot_product_attention(y, y, y, attn_mask=mask)

    traced = trace(lambda width: _Block(width, attend), TOKENS, (8, 16), {"x": "BTF"})
    (softmax,) = [op for op in traced.graph.ops if op.kind == "softmax"]
    assert softmax.attrs["mask"] == "none"


def test_embedding_at_a_fixed_index_table_rejects_outside_a_score_bias():
    """A table looked up at relative-position buckets, averaged over keys and added to the tokens: not a score bias."""
    class Relative(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.bias(
                torch.arange(y.shape[1])[:, None] - torch.arange(y.shape[1])[None] + 4).mean(1))
            self.bias = nn.Embedding(8, 1)

    with pytest.raises(FrontendError, match="mean: an op on a parameter table read at a fixed index table must copy"):
        trace(Relative, TOKENS, (8, 16), {"x": "BTF"})


def test_constant_minus_a_tensor_traces_as_the_constant_plus_its_negation():
    """GA2-F-3: ``1 - s`` is ``-s + 1``."""
    ops = [[(op.kind, op.attrs) for op in _trace(body).graph.ops]
           for body in (lambda self, y: 1 - torch.sigmoid(y), lambda self, y: torch.neg(torch.sigmoid(y)) + 1)]
    assert "offset" in [kind for kind, _ in ops[0]]
    assert ops[0] == ops[1]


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


def test_softmax_over_the_features_of_flattened_tokens():
    """A router's softmax over the scores of flattened token rows (stored per batch and position) is executed last."""
    class Router(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.router = nn.Linear(width, 4, bias=False)
            self.out = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.out(self.router(x.view(-1, x.shape[-1])).softmax(-1)).view(*x.shape[:-1], 3)

    assert "feature_softmax" in _kinds(trace(Router, TOKENS, (8, 16), {"x": "BTF"}))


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


# Finite-size allowance (`validate.off`): widths 32-128 through a 3x3 conv, a group norm and a pooled head, the pooled
# map's subleading terms; and the seeds giving every check k se within it (`validate.off`'s power rule)
GROUP_NORM_SIZES, GROUP_NORM_SEEDS = 0.15, 80


@cache
def _group_norm_setup(affine):
    build = lambda width: _GroupedStack(width, affine)  # noqa: E731
    example = lambda m: (torch.randn(4, 3, 4, 4),)  # noqa: E731
    traced = trace(build, example, (8, 16), {"image": "BCHW"})
    return build, example, traced, derive_for(traced.graph, ADAM)


def _group_norm_checks(affine, seeds, edit=lambda rules: rules):
    from tensor_engine import ADAM, parameterize, validate
    build, example, traced, derivation = _group_norm_setup(affine)
    return validate.module_conformance(build, example, traced, derivation, edit(parameterize(derivation, ADAM)), ADAM,
                                       ratios=(4, 8, 16), seeds=seeds, device="cpu")


@pytest.mark.slow
def test_the_group_norm_gate_fires_on_a_mutated_init():
    """The mixing conv's init raised by n^1/2: its forward scale leaves the engine's exponent."""
    from dataclasses import replace

    from tensor_engine import validate

    def mutate(rules):
        rule = rules["mix.weight"]
        rules["mix.weight"] = replace(rule, init_std=rule.init_std + Mono.of(width=Fraction(1, 2)))
        return rules

    checks = _group_norm_checks(False, 8, mutate)
    assert any(f.startswith("forward mix.weight ") for f in validate.fired(checks["width"], GROUP_NORM_SIZES))


@pytest.mark.slow
@pytest.mark.parametrize("affine", [False, True])
def test_group_norm_coefficients_conform_across_widths(affine):
    from tensor_engine import validate
    checks = _group_norm_checks(affine, GROUP_NORM_SEEDS)
    norm = "norm.weight" if affine else "norm"
    assert {(check.quantity, check.name) for check in checks["width"]} >= {
        ("forward", norm), ("grad", norm), ("delta", norm), ("forward", "mix.weight")}
    failures = [f for axis_checks in checks.values() for f in validate.off(axis_checks, GROUP_NORM_SIZES)]
    assert not failures, "\n".join(map(str, failures))



def _rotate_half(x, sign=1):
    half = x.shape[-1] // 2
    return torch.cat((-sign * x[..., half:], sign * x[..., :half]), dim=-1)


def _inverse_rotate_half(x):
    return _rotate_half(x, -1)


def _inverse_frequencies(dim, base=10000.0):
    """transformers' float32 inverse frequencies."""
    return 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))


def _times(positions, frequencies):
    return positions[:, None].float() * frequencies


class _Rotary(_Block):
    """transformers' RoPE (two heads by default): cos / sin tables of ``angles(positions, frequencies)`` (positions
    times ``position_scale``; frequencies ``law(dim)``, a buffer or, ``in_forward``, computed in forward), scaled by
    ``factor``, and ``q * cos + rotate(q) * sin`` over (batch, heads, positions, head_dim), on the first ``rotated``
    dims of each head (all by default); ``leaf`` calls `rotary` instead."""

    def __init__(self, width, head_dim=None, rotate=_rotate_half, tables=(torch.cos, torch.sin), leaf=False,
                 law=_inverse_frequencies, in_forward=False, angles=_times, position_scale=1, factor=1, rotated=None):
        super().__init__(width, _Rotary.attend)
        self.head_dim = head_dim or width // 2
        self.rotated = rotated or self.head_dim
        self.law, self.in_forward, self.angles = law, in_forward, angles
        self.position_scale, self.factor = position_scale, factor
        self.register_buffer("inv_freq", law(self.rotated))
        self.rotate, self.tables, self.leaf = rotate, tables, leaf

    @staticmethod
    def attend(self, y):
        b, t, _ = y.shape
        q = y.view(b, t, -1, self.head_dim).transpose(1, 2)
        partial = self.rotated < self.head_dim
        q, rest = (q[..., :self.rotated], q[..., self.rotated:]) if partial else (q, None)
        if self.leaf:
            q = rotary(q.transpose(1, 2), inverse=self.rotate is _inverse_rotate_half).transpose(1, 2)
        else:
            positions = torch.arange(t) * self.position_scale if self.position_scale != 1 else torch.arange(t)
            freqs = self.angles(positions, self.law(q.shape[-1]) if self.in_forward else self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = self.tables
            q = q * (cos(emb) * self.factor)[None, None] + self.rotate(q) * (sin(emb) * self.factor)[None, None]
        q = torch.cat((q, rest), dim=-1) if partial else q
        return F.scaled_dot_product_attention(q, q, q).transpose(1, 2).reshape(b, t, -1)


def _coefficients(traced):
    from tensor_engine import ADAM, derive, parameterize
    rules = parameterize(derive(traced.graph), ADAM)
    return {name: (r.multiplier, r.init_std, r.lr, r.eps, r.weight_decay) for name, r in rules.items()}


def _rope(use_export=False, **options):
    traced = trace(lambda width: _Rotary(width, **options), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    return traced, next(op for op in traced.graph.ops if op.kind == "rope")


@cache
def _rotary_leaf_coefficients(rotate):
    leaf = trace(lambda width: _Rotary(width, rotate=rotate, leaf=True), TOKENS, (8, 16), {"x": "BTF"})
    return _coefficients(leaf)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("rotate", [_rotate_half, _inverse_rotate_half])
def test_rotary_tables_over_a_growing_head_dim_are_rope(use_export, rotate):
    """The rope op reads the module's frequency buffer at each scale; the coefficients are the `rotary` leaf's."""
    traced = trace(lambda width: _Rotary(width, rotate=rotate), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    rope = next(op for op in traced.graph.ops if op.kind == "rope")
    assert rope.attrs["over"].size == Mono.of(width=1) and rope.attrs["buffer"] == "inv_freq"
    assert rope.attrs.get("inverse", False) == (rotate is _inverse_rotate_half)
    assert not any("table_value" in op.attrs for op in traced.graph.ops)
    assert _coefficients(traced) == _rotary_leaf_coefficients(rotate)
    for width in (24, 32):          # the buffer is loaded at widths between and beyond the two traced
        model = _Rotary(width, rotate=rotate)
        _check_at(model, TOKENS(model), traced, traced.ratios({"width": width}))


def test_rotary_frequencies_of_a_fixed_head_dim_are_recorded():
    _, rope = _rope(head_dim=4)
    assert rope.attrs["frequencies"] == tuple(_Rotary(8, head_dim=4).inv_freq.tolist()) and "buffer" not in rope.attrs


@pytest.mark.parametrize("base", [5e5, 5e4, 1e6])
def test_rotary_base_computed_in_forward_is_read_from_its_pow(base):
    """Exact at head_dim 4 / 8, where float32 frequencies of neighbouring bases coincide."""
    law = lambda dim: _inverse_frequencies(dim, base)  # noqa: E731
    assert _rope(law=law, in_forward=True)[1].attrs["base"] == base


@pytest.mark.parametrize("angles", [
    lambda positions, frequencies: torch.outer(positions.float(), frequencies),
    lambda positions, frequencies: torch.einsum("i,j->ij", positions.float(), frequencies),
    lambda positions, frequencies: (frequencies[:, None] @ positions[None, :].float()).transpose(0, 1),
], ids=["outer", "einsum", "matmul"])
def test_rotary_angles_as_an_outer_product_are_rope(angles):
    """transformers' ``inv_freq_expanded @ position_ids_expanded``: a contraction over a size-1 axis (traced by Dynamo,
    which keeps the indexed buffer)."""
    assert _rope(angles=angles, use_export=True)[1].attrs["buffer"] == "inv_freq"


def test_rotary_position_scale_is_read_from_its_literal():
    assert _rope(position_scale=0.5)[1].attrs["position_scale"] == 0.5


def test_scaled_rotary_tables_are_rope_times_their_factor():
    """YaRN's attention factor scales cos and sin."""
    traced, _ = _rope(factor=1.25)
    assert any(op.kind == "scale" and op.inputs[0].producer.kind == "rope" for op in traced.graph.ops)


def test_partial_rotary_is_rope_on_its_slice():
    """GPT-NeoX's partial rotary: rope on the first half of each head, the rest passed through."""
    traced = trace(lambda width: _Rotary(width, rotated=width // 4), TOKENS, (8, 16), {"x": "BTF"})
    rope = next(op for op in traced.graph.ops if op.kind == "rope")
    assert rope.attrs["over"].size == Mono.of(width=1) and rope.attrs["over"].base_size == 2


def test_rotary_tables_read_from_a_parameter_are_not_rope():
    """An embedding module holding cos / sin is trainable: its tables are not fixed, so they keep their own reason."""
    class Learned(_Rotary):
        def __init__(self, width):
            super().__init__(width, head_dim=4)
            angles = torch.arange(4)[:, None] * torch.cat([self.inv_freq, self.inv_freq])
            self.cos, self.sin = (nn.Embedding.from_pretrained(f(angles), freeze=False) for f in (torch.cos, torch.sin))
            self.tables = tuple(lambda emb, table=table: table(torch.arange(emb.shape[0])) for table in (self.cos,
                                                                                                         self.sin))

    with pytest.raises(FrontendError, match="mul_2: a parameter table read at a fixed index table .* enters the "
                                            "network only added to attention scores"):
        trace(Learned, TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("near_miss, reason", [
    ({"tables": (torch.sin, torch.cos)}, "its tables are not computed as cos and sin of an angle law"),
    ({"tables": (torch.cos, lambda emb: 2 * torch.sin(emb))}, "its cos and sin tables have different factors"),
    ({"tables": (torch.cos, lambda emb: torch.sin(emb * 1))}, "its cos and sin read different angle tables"),
    ({"angles": lambda positions, frequencies: _times(positions, frequencies) ** 2},
     "its angle table is not cat.f, f. over the last axis"),
    ({"angles": lambda positions, frequencies: _times(positions, frequencies) * 2.0},
     "its positions are not arange.T. times a literal"),
    ({"law": lambda dim: 1.0 / (torch.tensor(1e4) ** (torch.arange(0, dim, 2).float() / dim)), "in_forward": True},
     "its frequencies are neither a module buffer nor computed from one literal pow base"),
    ({"law": lambda dim: 1.0 / (1e4 ** (torch.arange(0, dim, 2).float() / (2 * dim))), "in_forward": True},
     "its tables differ from c . cos and c . sin of positions times its frequencies"),
    ({"rotate": lambda x: torch.cat((x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)},
     "a multiplied table that grows"),
], ids=["swapped tables", "two factors", "two angle tables", "angles not linear in position", "scaled angles",
        "non-literal base", "not base^(-2i/d)", "unsigned rotation"])
def test_rotary_near_miss_is_not_rope(near_miss, reason):
    """At a fixed head_dim the tables stay fixed-table scales; growing, they reject with the reason."""
    fixed = trace(lambda width: _Rotary(width, head_dim=4, **near_miss), TOKENS, (8, 16), {"x": "BTF"})
    assert "rope" not in _kinds(fixed) and any("table_value" in op.attrs for op in fixed.graph.ops)
    with pytest.raises(FrontendError, match=reason):
        trace(lambda width: _Rotary(width, **near_miss), TOKENS, (8, 16), {"x": "BTF"})


def test_rotary_tables_read_from_cached_buffers_over_a_growing_head_dim_reject():
    """GPT-NeoX's cached cos / sin buffers, cropped to the positions: stored values, no angle law to rebuild at other
    head dims; at a fixed head_dim they stay fixed tables."""
    class Cached(_Block):
        def __init__(self, width, head_dim=None):
            super().__init__(width, Cached.attend)
            self.head_dim = head_dim or width // 2
            angles = torch.arange(8)[:, None] * torch.ones(self.head_dim)
            self.register_buffer("cos_cached", angles.cos())
            self.register_buffer("sin_cached", angles.sin())

        @staticmethod
        def attend(self, y):
            b, t, _ = y.shape
            q = y.view(b, t, -1, self.head_dim).transpose(1, 2)
            q = q * self.cos_cached[:t][None, None] + _rotate_half(q) * self.sin_cached[:t][None, None]
            return F.scaled_dot_product_attention(q, q, q).transpose(1, 2).reshape(b, t, -1)

    fixed = trace(lambda width: Cached(width, head_dim=4), TOKENS, (8, 16), {"x": "BTF"})
    assert "rope" not in _kinds(fixed)
    with pytest.raises(FrontendError, match="its tables are not computed as cos and sin of an angle law .e.g. they "
                                            "are read from cached buffers"):
        trace(Cached, TOKENS, (8, 16), {"x": "BTF"})


def test_rotary_tables_that_do_not_grow_stay_fixed_tables_over_a_growing_head_dim():
    """One angle per position, broadcast over the features: not rope, and nothing grows to reject."""
    first = (lambda emb: torch.cos(emb[:, :1]), lambda emb: torch.sin(emb[:, :1]))
    traced = trace(lambda width: _Rotary(width, tables=first), TOKENS, (8, 16), {"x": "BTF"})
    assert "rope" not in _kinds(traced) and any("table_value" in op.attrs for op in traced.graph.ops)


class _SharedRotation(_Rotary):
    """RoPE whose ``shared`` intermediate (the rotated tensor, the cos product or the cos table) is also read
    elsewhere."""

    def __init__(self, width, shared, head_dim=None):
        super().__init__(width, head_dim=head_dim)
        self.shared, self.body = shared, _SharedRotation.attend

    @staticmethod
    def attend(self, y):
        b, t, _ = y.shape
        q = y.view(b, t, -1, self.head_dim).transpose(1, 2)
        freqs = _times(torch.arange(t), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        rotated, product = _rotate_half(q), q * cos
        q = product + rotated * sin + {"rotated": rotated, "product": product, "table": cos}[self.shared] * 3.0
        return F.scaled_dot_product_attention(q, q, q).transpose(1, 2).reshape(b, t, -1)


@pytest.mark.parametrize("shared", ["rotated", "product", "table"])
def test_rotary_intermediates_read_elsewhere_stay_computed(shared):
    """Only nodes the rotation alone reads are left out: at a fixed head_dim every variant is rope plus its other
    reads; growing, the shared rotation is still rope and a shared product or table rejects as on its own."""
    fixed = trace(lambda width: _SharedRotation(width, shared, head_dim=4), TOKENS, (8, 16), {"x": "BTF"})
    assert "rope" in _kinds(fixed)
    if shared == "rotated":
        assert "rope" in _kinds(trace(lambda width: _SharedRotation(width, shared), TOKENS, (8, 16), {"x": "BTF"}))
    else:
        reason = "a multiplied table that grows" if shared == "product" else "is not read from a module buffer"
        with pytest.raises(FrontendError, match=reason):
            trace(lambda width: _SharedRotation(width, shared), TOKENS, (8, 16), {"x": "BTF"})


def test_rotary_tables_along_the_batch_axis_stay_fixed_tables():
    """Angles over the batch rows (arange over the batch axis): not a rotation along positions."""
    class Rows(_Rotary):
        def __init__(self, width):
            super().__init__(width, head_dim=4)
            self.body = Rows.attend

        @staticmethod
        def attend(self, y):
            b, t, _ = y.shape
            q = y.view(b, t, -1, 4)
            freqs = _times(torch.arange(b), self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            return (q * emb.cos()[:, None, None] + _rotate_half(q) * emb.sin()[:, None, None]).reshape(b, t, -1)

    traced = trace(Rows, TOKENS, (8, 16), {"x": "BTF"})
    assert "rope" not in _kinds(traced) and any("table_value" in op.attrs for op in traced.graph.ops)


def test_fixed_table_reads_no_parameter_of_a_called_module():
    from tensor_engine.frontend import _fixed_table

    class Tables(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.ones(4))
            self.scale = nn.Linear(4, 4)

        def forward(self, x):
            return x * self.table, x * self.scale(self.table)

    gm = torch.fx.symbolic_trace(Tables())
    products = {node.name: node.args[1] for node in gm.graph.nodes if node.target is operator.mul}
    assert [_fixed_table(gm, table) for table in products.values()] == [True, False]


def _sincos(positions, width):
    """A 1-D sin-cos position table (`diffusers.models.embeddings.get_1d_sincos_pos_embed_from_grid`)."""
    omega = 1.0 / 10000 ** (torch.arange(width // 2, dtype=torch.float64) / (width / 2.0))
    angles = torch.arange(positions, dtype=torch.float64)[:, None] * omega
    return torch.cat([angles.sin(), angles.cos()], dim=1).float()


class _Positioned(_Block):
    """A sin-cos table over the width added to the tokens: a buffer read as stored or through ``[None]``, or
    (``attribute``) a plain tensor attribute."""

    def __init__(self, width, view=False, attribute=False):
        super().__init__(width, lambda self, y: y + (self.table[None] if view else self.table))
        table = _sincos(4, width) if view else _sincos(4, width)[None]
        if attribute:
            self.table = table
        else:
            self.register_buffer("table", table)


@pytest.mark.parametrize("use_export, view", [(False, False), (True, False), (True, True)])
def test_added_sin_cos_buffer_over_the_width_is_loaded_at_each_scale(use_export, view):
    """The graph adds the module's own table at each width and states the bound on its entries; Dynamo keeps a view
    of the buffer, which FX folds to a constant (rejected below)."""
    from tensor_engine import derive
    from tensor_engine.assumptions import LOADED_TABLE_ENTRIES

    traced = trace(lambda width: _Positioned(width, view), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    offset = next(op for op in traced.graph.ops if op.kind == "offset")
    assert offset.attrs["buffer"] == "table" and "table_value" not in offset.attrs
    assert LOADED_TABLE_ENTRIES in derive(traced.graph).stated
    for width in (24, 32):
        model = _Positioned(width, view)
        _check_at(model, TOKENS(model), traced, traced.ratios({"width": width}))


@pytest.mark.parametrize("use_export", [False, True])
def test_added_sin_cos_table_that_is_no_module_buffer_rejects(use_export):
    """Computed in forward, a plain attribute (a constant of either graph), or a buffer view FX folds."""
    reason = "grows with a scaling axis .* is not read from a module buffer"
    with pytest.raises(FrontendError, match=reason):
        _trace(lambda self, y: y + _sincos(y.shape[1], y.shape[2]), use_export=use_export)
    with pytest.raises(FrontendError, match=reason):
        trace(lambda width: _Positioned(width, attribute=True), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    with pytest.raises(FrontendError, match=reason + ".* FX folded from a buffer view"):
        trace(lambda width: _Positioned(width, view=True), TOKENS, (8, 16), {"x": "BTF"})


def test_added_buffer_growing_along_positions_rejects():
    class Rows(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.table)
            self.register_buffer("table", torch.ones(1 if width == 8 else 4, width))

    with pytest.raises(FrontendError, match="grows along axis 1 \\(pos\\), not as a feature axis"):
        trace(Rows, TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("entries", [lambda width: torch.arange(width).float() * width,
                                     lambda width: torch.ones(width) / width], ids=["growing", "shrinking"])
@pytest.mark.parametrize("use_export", [False, True])
def test_added_buffer_whose_rms_changes_with_the_width_rejects(entries, use_export):
    """The loaded table's entries are stated Theta(1): its RMS is compared between the builds, in either direction (at
    widths whose sampling noise, 3 / sqrt(n) of the log RMS, is below the drift)."""
    class Entries(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.table)
            self.register_buffer("table", entries(width))

    with pytest.raises(FrontendError, match="the growing buffer 'table' has RMS .* that changes with width; its "
                                            "entries are stated Θ\\(1\\)"):
        trace(Entries, TOKENS, (128, 256), {"x": "BTF"}, use_export=use_export)


def _two_value_table(width, rms_ratio, at):
    """Alternating 1 and 2 scaled so the ``at``-wide build's RMS is ``rms_ratio`` times the others'."""
    return torch.tensor([1.0, 2.0] * (width // 2)) * (rms_ratio if width == at else 1.0)


def _sampling_band(at):
    """`LOADED_COMPARISON_SDS` sampling standard deviations of the log RMS ratio of 8 and ``at`` entries (relative sd
    1 / sqrt(2 n) per build, Gaussian entries as `LOADED_TABLE_ENTRIES` states)."""
    return LOADED_COMPARISON_SDS * math.sqrt(1 / 16 + 1 / (2 * at))


@pytest.mark.parametrize("at", [16, 32], ids=["pair", "third"])
@pytest.mark.parametrize("side, within", [(1, True), (1, False), (-1, True), (-1, False)])
def test_added_buffer_rms_drift_is_accepted_inside_its_sampling_noise_only(side, within, at):
    """A table of 8 and 16 (the pair) or 32 (the third build) entries cannot resolve an RMS ratio inside its sampling
    band, in either direction; beyond that band the drift is refused."""
    class Entries(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.table)
            self.register_buffer("table", _two_value_table(width, math.exp(side * _sampling_band(at) * (
                0.9 if within else 1.1)), at))

    if within:
        assert next(op for op in trace(Entries, TOKENS, (8, 16), {"x": "BTF"}).graph.ops
                    if op.kind == "offset").attrs["buffer"] == "table"
    else:
        with pytest.raises(FrontendError, match="the growing buffer 'table' has RMS .* that changes with width"):
            trace(Entries, TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("entries, accepted", [
    (lambda width: torch.full((width,), 0.1), True),            # equal RMS up to rounding: inside any band
    (lambda width: F.one_hot(torch.tensor(3), width).float(), False),    # RMS ~ width^-1/2, kurtosis n: not hidden by it
], ids=["constant", "one-hot"])
def test_added_constant_and_sparse_buffers_are_judged_against_the_stated_gaussian_noise(entries, accepted):
    class Entries(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.table)
            self.register_buffer("table", entries(width))

    if accepted:
        assert trace(Entries, TOKENS, (128, 256), {"x": "BTF"})
    else:
        with pytest.raises(FrontendError, match="the growing buffer 'table' has RMS .* that changes with width"):
            trace(Entries, TOKENS, (128, 256), {"x": "BTF"})


@pytest.mark.parametrize("use_export", [False, True])
def test_added_random_buffer_with_a_constant_rms_law_traces(use_export):
    """Each width draws its own entries: their RMS differs by sampling noise, not by a power of the width."""
    class Random(_Block):
        def __init__(self, width):
            super().__init__(width, lambda self, y: y + self.table)
            draw = torch.Generator().manual_seed(width)
            self.register_buffer("table", torch.rand(width, generator=draw) + 0.5)

    traced = trace(Random, TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export)
    assert next(op for op in traced.graph.ops if op.kind == "offset").attrs["buffer"] == "table"


def test_eval_batch_norm_whose_running_variance_grows_with_the_width_rejects():
    class Norm(nn.Module):
        def __init__(self, width, variance):
            super().__init__()
            self.norm = nn.BatchNorm1d(width).eval()
            self.norm.running_var.fill_(variance(width))

        def forward(self, x):
            return self.norm(x)

    def traced(variance):
        return trace(lambda width: Norm(width, variance), lambda m: (torch.randn(4, m.norm.num_features),),
                     (128, 256), {"x": "BF"}, objective=CROSS_ENTROPY)

    assert traced(lambda width: 1.0)
    with pytest.raises(FrontendError, match="norm: the running variance's inverse deviation has RMS .* changes with "
                                            "width"):
        traced(lambda width: float(width) ** 2)


class _IndexedTable(nn.Module):
    """A fixed (8, 4) buffer read at ``arange`` of an extent of the input, added to (``multiply``: multiplying) a
    projection of it."""

    def __init__(self, width, extent, multiply=False):
        super().__init__()
        self.extent, self.multiply = extent, multiply
        self.proj, self.out = nn.Linear(width, 4, bias=False), nn.Linear(4, 3, bias=False)
        self.register_buffer("table", torch.arange(32.0).view(8, 4) / 32)

    def forward(self, x):
        rows = self.table[torch.arange(x.shape[self.extent])]
        rows = rows[:, None] if self.extent == 0 else rows           # broadcast over the other extent
        y = self.proj(x)
        return self.out(y * rows if self.multiply else y + rows)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("multiply", [False, True])
def test_fixed_table_read_at_indices_built_from_the_batch_extent_rejects(multiply, use_export):
    """Its rows are chosen by the traced batch size, which a graph valid at every batch size cannot freeze; the same
    table read at position ids (the length extent) traces."""
    example = lambda m: (torch.randn(4, 5, m.proj.in_features),)  # noqa: E731
    with pytest.raises(FrontendError, match="a fixed table read at indices built from the batch extent would be "
                                            "frozen at the traced batch size"):
        trace(lambda width: _IndexedTable(width, 0, multiply), example, (8, 16), {"x": "BTF"}, use_export=use_export)
    traced = trace(lambda width: _IndexedTable(width, 1, multiply), example, (8, 16), {"x": "BTF"},
                   use_export=use_export)
    assert "scale" in _kinds(traced) if multiply else "offset" in _kinds(traced)


class _Grid(nn.Module):
    """A square buffer over the width added to a (width, width) view of the features, through ``view(buffer)``."""

    def __init__(self, width, view):
        super().__init__()
        self.width, self.view = width, view
        self.proj = nn.Linear(width * width, width * width, bias=False)
        self.out = nn.Linear(width * width, 3, bias=False)
        self.register_buffer("table", torch.randn(width, width))

    def forward(self, x):
        y = self.proj(x)
        return self.out((y.view(len(y), self.width, self.width) + self.view(self.table)).reshape(len(y), -1))


@pytest.mark.parametrize("view, name", [(lambda t: t.permute(1, 0), "permute"),
                                        (lambda t: t.transpose(0, 1), "transpose")])
def test_added_growing_buffer_read_through_a_reordering_view_rejects(view, name):
    """The loaded buffer is added in its stored axis order: a transpose or permute is rejected where it is read (a
    buffer symmetric at the base width would pass the graph check)."""
    with pytest.raises(FrontendError, match=f"the growing buffer 'table' is added through a {name}, which reorders"):
        trace(lambda width: _Grid(width, view), lambda m: (torch.randn(2, m.width ** 2),), (8, 16), {"x": "BF"},
              use_export=True)


class _RotaryBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)

    def forward(self, x, cos, sin):
        b, t, width = x.shape
        q = self.query(x).view(b, t, 2, width // 2).transpose(1, 2)
        q = q * cos + _rotate_half(q) * sin
        return x + F.scaled_dot_product_attention(q, q, q).transpose(1, 2).reshape(b, t, -1)


class _SharedRotary(nn.Module):
    """transformers' layout: the top module holds the frequency buffer and passes cos / sin to every block."""

    def __init__(self, width, depth):
        super().__init__()
        self.width, head_dim = width, width // 2
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim)))
        self.blocks = nn.ModuleList(_RotaryBlock(width) for _ in range(depth))
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        freqs = torch.arange(x.shape[1])[:, None].float() * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.out(x)


def test_top_level_frequency_buffer_serves_every_block():
    """Checked at width 16 and depth 2: each block's rope loads the one buffer of the top module."""
    from tensor_engine.frontend import _Recorder, _check_graph
    traced = trace(_SharedRotary, TOKENS, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)})
    assert next(op for op in traced.graph.ops if op.kind == "rope").attrs["buffer"] == "inv_freq"
    model = _SharedRotary(16, 2)
    inputs = (torch.randn(2, 4, 16),)
    gm = _symbolic_trace(model, inputs)
    recorder = _Recorder(gm)
    with torch.no_grad():
        recorder.run(*inputs)
    _check_graph(traced, model, inputs, gm, recorder.values, traced.ratios({"width": 16, "depth": 2}))


@pytest.mark.parametrize("expanded", [False, True])
def test_einsum_over_a_summed_label_is_rope_only_at_size_one(expanded):
    """``ik,jk->ij`` sums k: over the positions as one column it is their outer product with the frequencies (rope);
    expanded to 5 columns it is 5 t f, not a product of the two."""
    column = lambda positions: positions[:, None].float()  # noqa: E731
    first = (lambda positions: column(positions).expand(-1, 5)) if expanded else column
    angles = lambda positions, frequencies: torch.einsum(  # noqa: E731
        "ik,jk->ij", first(positions), frequencies[:, None])
    if not expanded:
        assert _rope(angles=angles, use_export=True)[1].attrs["buffer"] == "inv_freq"
        return
    with pytest.raises(FrontendError, match="its angle table is not cat.f, f. over the last axis"):
        trace(lambda width: _Rotary(width, angles=angles), TOKENS, (8, 16), {"x": "BTF"}, use_export=True)


class _OwnRotary(nn.Module):
    """Each block holds its own frequency buffer."""

    class Block(_RotaryBlock):
        def __init__(self, width):
            super().__init__(width)
            self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, width // 2, 2).float() / (width // 2))))

        def forward(self, x):
            freqs = torch.arange(x.shape[1])[:, None].float() * self.inv_freq
            emb = torch.cat((freqs, freqs), dim=-1)
            return super().forward(x, emb.cos()[None, None], emb.sin()[None, None])

    def __init__(self, width, depth):
        super().__init__()
        self.width = width
        self.blocks = nn.ModuleList(self.Block(width) for _ in range(depth))
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def test_lint_checks_liveness_with_the_buffers_a_trace_keeps():
    """A trace keeps the loaded buffers outside its stacks (the values liveness executes with); a bare graph holds
    none, and a block's buffer has a value per layer of which the trace holds one: both stay unchecked, with why."""
    from tensor_engine import lint
    unchecked = lambda model: [f.reason for f in lint(model) if f.kind == "unchecked"]  # noqa: E731
    why = "liveness: the graph loads module buffers ['{}'], whose values it does not hold"
    traced, _ = _rope()
    assert list(traced.buffers) == ["inv_freq"] and unchecked(traced) == []
    assert unchecked(traced.graph) == [why.format("inv_freq")]
    own = trace(_OwnRotary, TOKENS, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)})
    assert not own.buffers and unchecked(own) == [why.format("blocks.0.inv_freq")]


class _TwoRotations(_Rotary):
    """Two RoPEs (base 10^4 and 10^6 frequency buffers) of one query sharing its rotate_half."""

    def __init__(self, width):
        super().__init__(width)
        self.body = _TwoRotations.attend
        self.register_buffer("slow_freq", _inverse_frequencies(self.head_dim, 1e6))

    @staticmethod
    def attend(self, y):
        b, t, _ = y.shape
        q = y.view(b, t, -1, self.head_dim).transpose(1, 2)
        rotated = _rotate_half(q)
        outputs = []
        for frequencies in (self.inv_freq, self.slow_freq):
            freqs = _times(torch.arange(t), frequencies)
            emb = torch.cat((freqs, freqs), dim=-1)
            outputs.append(q * emb.cos()[None, None] + rotated * emb.sin()[None, None])
        q = outputs[0] + outputs[1]
        return F.scaled_dot_product_attention(q, q, q).transpose(1, 2).reshape(b, t, -1)


def test_two_rotations_sharing_rotate_half_leave_no_dead_ops():
    """The shared rotate_half is read only by the two ropes, so neither its slices nor its concat stay in the graph."""
    traced = trace(_TwoRotations, TOKENS, (8, 16), {"x": "BTF"}, use_export=True)
    kinds = _kinds(traced)
    assert kinds.count("rope") == 2 and "concat" not in kinds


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


class _ConvEdges(nn.Module):
    """A 3-wide convolution of 4 channels to ``width``, then a second 3-wide one with ``options(width)``, pooled over
    its spatial axes and read out."""

    def __init__(self, width, dim, options):
        super().__init__()
        conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[dim - 1]
        self.dim = dim
        self.first = conv(4, width, 3)
        self.second = conv(width, width, 3, **options(width))
        self.out = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        h = F.gelu(self.second(F.gelu(self.first(x))))
        return self.out(h.mean(tuple(range(2, 2 + self.dim))))


def _conv_edges(dim, options, use_export=False):
    layout = {1: "BCT", 3: "BCDHW"}[dim]
    return trace(lambda width: _ConvEdges(width, dim, options), lambda m: (torch.randn(2, 4, *(9,) * dim),), (8, 16),
                 {"x": layout}, use_export=use_export)


def _second_conv(traced):
    return next(op for op in traced.graph.ops if op.param is traced.graph.params["second.weight"])


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("dim, options, spatial, groups", [
    (1, lambda width: {"dilation": 2}, {"dilation": (2,)}, None),
    (1, lambda width: {"groups": 2}, {}, Mono()),
    (1, lambda width: {"groups": width}, {}, Mono.of(width=1)),
    (1, lambda width: {"padding": "same"}, {"padding": "same"}, None),
    (1, lambda width: {"padding": "same", "dilation": 2}, {"padding": "same", "dilation": (2,)}, None),
    (1, lambda width: {"bias": False}, {}, None),
    (3, lambda width: {"dilation": 2}, {"dilation": (2, 2, 2)}, None),
    (3, lambda width: {"groups": 2}, {}, Mono()),
    (3, lambda width: {"groups": width, "bias": False}, {}, Mono.of(width=1)),
], ids=["dilation", "groups", "depthwise", "same", "same-dilated", "no-bias", "3d-dilation", "3d-groups",
        "3d-depthwise"])
def test_convolution_options_trace_and_derive(dim, options, spatial, groups, use_export):
    """Dilation, groups (a fixed count, or the width for a depthwise convolution), 'same' padding and no bias: each
    passes the graph-equals-model check and derives coefficients for every parameter."""
    from tensor_engine import ADAM, derive, parameterize
    traced = _conv_edges(dim, options, use_export)
    attrs = dict(_second_conv(traced).attrs["spatial"])
    found = attrs.pop("groups", None)
    assert attrs == {"kernel_size": (3,) * dim} | spatial
    assert (found.size if found is not None else None) == groups
    assert ("second.bias" in traced.graph.params) == options(8).get("bias", True)
    assert set(parameterize(derive(traced.graph), ADAM)) == set(traced.graph.params)


@pytest.mark.parametrize("mode", ["reflect", "replicate", "circular"])
def test_convolution_padding_modes_trace_under_fx_and_reject_under_export(mode):
    """FX keeps the module's padding mode (a pre-padding of the input); Dynamo has already lowered it to F.pad."""
    options = lambda width: {"padding": 1, "padding_mode": mode}  # noqa: E731
    attrs = _second_conv(_conv_edges(1, options)).attrs["spatial"]
    assert attrs == {"kernel_size": (3,), "padding_mode": mode, "pre_padding": (1, 1)}
    with pytest.raises(FrontendError) as error:
        _conv_edges(1, options, use_export=True)
    assert str(error.value) == f"pad: F.pad supports only constant mode, not '{mode}'"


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
        elif self.extent == "feature":
            count = self.embedding(tokens).shape[2]
        elif self.extent == "opaque":
            count = self.embedding(tokens).numel()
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
    the batch axis (fails as a position axis), and a mean over it alone is rejected: a batch reduction is the module's
    objective, over every axis."""
    _trace_positions(replicate, extent, use_export)
    with pytest.raises(FrontendError, match="a reduction over the batch axis is the module's objective"):
        _trace_positions(replicate, extent, use_export, reduce=True)


@pytest.mark.parametrize("use_export", [False, True])
@pytest.mark.parametrize("extent", ["shape_slice", "size_slice", "torch_size"])
def test_position_ids_expanded_to_a_shape_slice_index_a_table(extent, use_export):
    _trace_positions("expand", extent, use_export)
    with pytest.raises(FrontendError, match="a reduction over the batch axis is the module's objective"):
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
    with pytest.raises(FrontendError, match="a reduction over the batch axis is the module's objective"):
        build(False, reduce=True)
    with pytest.raises(FrontendError, match="a literal size-1 extent may be the batch"):
        build(True)


@pytest.mark.parametrize("use_export", [False, True])
def test_a_grown_position_extent_with_a_batch_of_one_rejects(use_export):
    """Dynamo reduces ``tokens.shape[0] * tokens.shape[1]`` to the position extent when the batch is 1, so a position
    extent cannot be trusted; at batch 2 the mix of roles rejects on its own."""
    with pytest.raises(FrontendError, match=r"a position extent may be the batch|mixes the roles"):
        trace(lambda width: _PositionTable(width, "expand", "mixed", reduce=True),
              lambda m: (torch.randint(0, 16, (1, 4)),), (8, 16), {"tokens": "BT"}, use_export=use_export)


@pytest.mark.parametrize("extent, reason, use_export", [
    ("literal", "which reads no axis", False), ("literal", "which reads no axis", True),
    ("feature", "which reads a feat axis", False),          # Dynamo makes a feature extent a literal
    ("opaque", "which is not built from axis extents", False)])
def test_position_ids_grown_to_an_extent_that_is_no_batch_or_position_reject(extent, reason, use_export):
    with pytest.raises(FrontendError, match=f"grows an axis of ids to extent .*{reason}, not a batch or position"):
        _trace_positions("expand", extent, use_export, reduce=True)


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
    traced = trace(build(False), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export, objective=CROSS_ENTROPY)
    assert set(traced.graph.params) == {"layer.weight", "layer.bias"}
    with pytest.raises(FrontendError) as error:
        trace(build(True), TOKENS, (8, 16), {"x": "BTF"}, use_export=use_export, objective=CROSS_ENTROPY)
    assert str(error.value) == (
        "the forward branches on a random draw (e.g. LayerDrop: `if torch.rand([]) < p`); torch reports its condition "
        "computed by rand, lt: no single graph describes both outcomes, so no trace is made (trace with the branch "
        "off, e.g. in eval mode, or write it without Python control flow)")


@pytest.mark.parametrize("draw", ["python", "numpy"])
def test_python_and_numpy_random_control_flow_rejects_in_training(draw):
    """FX would bake the draw (a seed-dependent trace with the layer dropped): the guard sees the global Python and
    numpy generators too, and Dynamo rejects the draw."""
    uniform = {"python": random.random, "numpy": numpy.random.random}[draw]

    class Drop(_RandomBranch):
        def forward(self, x):
            return x if self.training and uniform() < self.probability else self.layer(x)

    for seed in range(3):
        random.seed(seed)
        numpy.random.seed(seed)
        with pytest.raises(FrontendError, match="FX tracing failed .the forward drew random numbers in Python"):
            trace(lambda width: Drop(width, 0.5).train(), TOKENS, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    traced = trace(lambda width: Drop(width, 0.5).eval(), TOKENS, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    assert set(traced.graph.params) == {"layer.weight", "layer.bias"}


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
    # nothing dead; the conv (weight and bias, zero padding) against the readout is a gauge
    assert [(f.kind, f.params) for f in lint(traced)] == [("gauge", ("conv.bias", "conv.weight", "out.weight"))]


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
    # nothing dead; the conv (weight and bias) against the readout is a gauge
    assert [(f.kind, f.params) for f in lint(traced)] == [("gauge", ("conv.bias", "conv.weight", "out.weight"))]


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



class _Spelled(nn.Module):
    """Attention scores, values and a parameter readout spelled with einsum, or with matmul / F.linear."""

    def __init__(self, width, spelling):
        super().__init__()
        self.width, self.spelling = width, spelling
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.readout = nn.Parameter(torch.randn(3, width) / width)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, 2, c // 2).permute(2, 0, 3, 1, 4)
        einsum = self.spelling == "einsum"
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) if einsum else q @ k.transpose(-2, -1)
        probs = (scores / math.sqrt(c // 2)).softmax(-1)
        o = (torch.einsum("bhqk,bhkd->bqhd", probs, v) if einsum else (probs @ v).transpose(1, 2)).reshape(b, t, c)
        if einsum:
            return torch.einsum("btf,of->bto", o, self.readout)
        return o @ self.readout.t() if self.spelling == "matmul" else F.linear(o, self.readout)


class _InBatch(nn.Module):
    """CLIP's in-batch logits."""

    def __init__(self, width, spelling):
        super().__init__()
        self.width, self.spelling = width, spelling
        self.image, self.text = nn.Linear(6, width), nn.Linear(5, width)

    def forward(self, image, text):
        i, t = F.normalize(self.image(image), dim=-1), F.normalize(self.text(text), dim=-1)
        return torch.einsum("bf,cf->bc", i, t) if self.spelling == "einsum" else i @ t.t()


class _Broadcast(nn.Module):
    """A gate's one feature contracted with a readout's ``width``: einsum broadcasts the size-1 label."""

    def __init__(self, width, spelling):
        super().__init__()
        self.width, self.spelling = width, spelling
        self.gate = nn.Linear(width, 1, bias=False)
        self.readout = nn.Parameter(torch.randn(width, width) / width)

    def forward(self, x):
        g = self.gate(x)
        return torch.einsum("btk,ok->bto", g if self.spelling == "einsum" else g.expand(-1, -1, self.width),
                            self.readout)


def _exponent_table(graph, optimizer):
    from tensor_engine import derive_for, parameterize
    return {name: (rule.multiplier, rule.init_std, rule.lr, rule.eps, rule.weight_decay)
            for name, rule in parameterize(derive_for(graph, optimizer), optimizer).items()}


@pytest.mark.parametrize("model, example, layouts, spellings, reduction", [
    (_Spelled, TOKENS, {"x": "BTF"}, ("matmul", "linear"), CROSS_ENTROPY),
    (_InBatch, lambda m: (torch.randn(4, 6), torch.randn(4, 5)), {"image": "BF", "text": "BF"}, ("matmul",), None),
    (_Broadcast, TOKENS, {"x": "BTF"}, ("expanded",), CROSS_ENTROPY),
], ids=["attention_and_readout", "in_batch_logits", "broadcast_contracted_label"])
def test_einsum_derives_as_its_matmul_spelling(model, example, layouts, spellings, reduction):
    """``einsum`` is its definition, a batched matmul between permutations; a parameter readout ``x @ W.t()`` is
    ``F.linear(x, W)``."""
    from tensor_engine import ADAM, MUON
    graphs = {s: trace(lambda width: model(width, s), example, (8, 16), layouts, objective=reduction).graph
              for s in ("einsum", *spellings)}
    assert all([op.kind for op in graphs[s].ops] == [op.kind for op in graphs["einsum"].ops] for s in spellings)
    for optimizer in (ADAM, MUON):
        tables = {s: _exponent_table(graph, optimizer) for s, graph in graphs.items()}
        assert all(tables[s] == tables["einsum"] for s in spellings)


@pytest.mark.parametrize("equation, shapes", [
    ("btk,ok->bto", ((2, 3, 1), (4, 5))), ("bqd,bkd->bqk", ((2, 3, 5), (2, 4, 1))), ("ik,jk->ij", ((3, 1), (4, 1))),
], ids=["first", "second", "both"])
def test_einsum_lowering_broadcasts_a_size_one_contracted_label(equation, shapes):
    """einsum broadcasts a size-1 contracted label against the other operand's; the lowering expands it to match."""
    class Einsum(nn.Module):
        def forward(self, a, b):
            return torch.einsum(equation, a, b)

    inputs = tuple(torch.randn(shape) for shape in shapes)
    gm = _symbolic_trace(Einsum(), inputs)
    assert not any(node.target is torch.einsum for node in gm.graph.nodes)
    torch.testing.assert_close(gm(*inputs), torch.einsum(equation, *inputs))


def test_einsum_lowerings_keep_the_users_node_names():
    """The lowered einsum and parameter matmul nodes keep the names the user's own FX trace gives them, so engine
    tensors and errors name them."""
    import torch.fx as fx

    for spelling in ("einsum", "matmul"):
        model = _Spelled(8, spelling)
        user = [n.name for n in fx.symbolic_trace(model).graph.nodes
                if n.target in (torch.einsum, operator.matmul)]
        assert set(user) <= {n.name for n in _symbolic_trace(model, TOKENS(model)).graph.nodes}
        traced = trace(lambda width: _Spelled(width, spelling), TOKENS, (8, 16), {"x": "BTF"})
        assert traced.linear_nodes["readout"][1] == user[-1]

    class Pairs(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width, self.proj = width, nn.Linear(width, width, bias=False)

        def forward(self, x):
            h = self.proj(x)
            return torch.einsum("btf,btg->bfg", h, h)

    (node,) = [n.name for n in fx.symbolic_trace(Pairs(8)).graph.nodes if n.target is torch.einsum]
    with pytest.raises(FrontendError, match=f"^{node}: "):
        trace(Pairs, TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("equation, reason", [
    ("btf,of->bt", "sums label 'o' of one operand alone"),
    ("btf,tf->b", "lowered to one matmul: one contracted label"),
    ("btf,tf->bt", "lowered to one matmul: one contracted label"),
    ("btt,of->bto", "repeats a label in one operand"),
    ("btf,of->btfo", "an einsum with no contracted label (an outer product) is modelled only as rope's angle table"),
], ids=["reduction", "two_contracted", "matrix_vector", "diagonal", "outer"])
def test_einsum_outside_one_batched_matmul_is_refused(equation, reason):
    class Einsum(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width, self.proj = width, nn.Linear(width, width, bias=False)
            self.other = nn.Parameter(torch.randn(4, width))

        def forward(self, x):
            h = self.proj(x)
            return torch.einsum(equation, h, self.other if ",of" in equation else h[0])

    with pytest.raises(FrontendError, match=re.escape(reason)):
        trace(Einsum, TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("equation, shapes", [
    ("...i,oi->...o", [(2, 3, 4), (5, 4)]), ("bij,bjk", [(2, 3, 4), (2, 4, 5)]), ("Bi,iA", [(3, 4), (4, 5)]),
    ("...ij,...jk->...ik", [(6, 2, 3, 4), (2, 4, 5)]), ("b...d,bd->b...", [(2, 3, 4, 5), (2, 5)]),
    ("i...", [(3, 4, 5)]),
])
def test_an_einsum_spelt_out_computes_the_same(equation, shapes):
    operands = [torch.randn(*shape) for shape in shapes]
    explicit = explicit_equation(equation, [len(shape) for shape in shapes])
    assert "." not in explicit and "->" in explicit
    torch.testing.assert_close(torch.einsum(explicit, *operands), torch.einsum(equation, *operands))


class _Forms(nn.Module):
    """One projection read through ``form``: the plain form, or the same function written another way."""

    def __init__(self, width, form):
        super().__init__()
        self.width, self.form, self.a, self.b = width, form, nn.Linear(width, width), nn.Linear(width, width)
        self.c = nn.Linear(width // 2, width)

    def forward(self, x):
        h, width = self.a(x), self.width
        if self.form == "einsum":
            h = torch.einsum("...i,oi->...o", h, self.b.weight)
        elif self.form == "linear":
            h = F.linear(h, self.b.weight)
        elif self.form == "narrow":
            h = self.c(torch.narrow(self.b(h), -1, -width // 2, width // 2))
        elif self.form == "slice":
            h = self.c(self.b(h)[..., width // 2:])
        elif self.form == "unflatten":
            h = self.b(h).unflatten(-1, (-1, 4)).flatten(-2)
        elif self.form == "view":
            h = self.b(h).view(*h.shape[:-1], -1, 4).flatten(-2)
        elif self.form == "stack_sum":
            h = torch.stack([h, self.b(h)]).sum(0)
        else:
            h = h + self.b(h)
        return h


@pytest.mark.parametrize("form, plain", [("einsum", "linear"), ("narrow", "slice"), ("unflatten", "view"),
                                         ("stack_sum", "add")])
def test_an_equivalent_form_gets_the_plain_forms_rules(form, plain):
    rules = [parameterize(derive_for(trace(lambda w, f=f: _Forms(w, f), TOKENS, (8, 16), {"x": "BTF"},
                                                   objective=CROSS_ENTROPY).graph, ADAM),
                          ADAM) for f in (form, plain)]
    fields = lambda r: {k: [str(getattr(rule, f)) for f in COMPARED] + [rule.role.role_key]  # noqa: E731
                        for k, rule in r.items()}
    assert fields(rules[0]) == fields(rules[1])


class _Pieces(nn.Module):
    """Two projections read directly, or split back out of their concat (``form``); their gradients differ in scale."""

    def __init__(self, width, form):
        super().__init__()
        self.width, self.form, self.a, self.b, self.c = width, form, *(nn.Linear(width, width) for _ in range(3))
        self.a4, self.b4, self.up = nn.Linear(width, 4), nn.Linear(width, 4), nn.Linear(4, width)

    def forward(self, x):
        u, v = self.a(x), self.b(x)
        if self.form == "split":
            u, v = torch.cat([u, v], -1).split(self.width, -1)
        elif self.form == "slice":
            u, v = torch.cat([u, v], -1)[..., :self.width], torch.cat([u, v], dim=2)[:, :, self.width:]
        elif self.form == "chunk":
            u, v = torch.cat([u, v], -1).chunk(2, -1)
        elif self.form == "tensor_split":
            u, v = torch.tensor_split(torch.cat([u, v], -1), 2, dim=-1)
        elif self.form == "keywords":
            pieces = torch.cat(tensors=[u, v], dim=-1).split(self.width, dim=-1)
            u, v = pieces[0], pieces[-1]
        elif self.form == "operand_written":      # the concat copied u before u is written
            joined = torch.cat([u, v], -1)
            u.mul_(2)
            u = u + joined[..., :self.width]
        elif self.form == "promoted":             # torch.cat promotes u to v's float64
            u, v = (p.float() for p in torch.cat([u, v.double()], -1).split(self.width, -1))
        elif self.form == "runtime_split":        # the first operand at the example's 4 positions only
            u, v = torch.cat([self.a4(x), self.b4(x)], -1).split(x.size(1), -1)
            u, v = self.up(u), self.up(v)
        elif self.form == "empty":
            u, v = torch.cat([u, torch.zeros(0), v], -1).split(self.width, -1)
        elif self.form == "straddling":
            u = torch.cat([u, v], -1)[..., self.width // 2:self.width // 2 + self.width]
        elif self.form == "base_width_cut":       # the first operand at the base width only
            u = u * torch.cat([u, v], -1)[..., :8].mean(-1, keepdim=True)
        elif self.form == "positions":            # the first operand at the example's 4 positions only
            u = torch.cat([u, v], 1)[:, :4]
        elif self.form == "in_place":             # writes the concat's storage, not u's
            p = torch.cat([u, v], -1)[..., :self.width]
            p.mul_(2)
            u = u + p
        return self.c(u * v.mean(-1, keepdim=True))    # v's gradient averaged over its features


def _concats(form):
    return any(op.kind == "concat" for op in trace(lambda w: _Pieces(w, form), TOKENS, (8, 16), {"x": "BTF"}).graph.ops)


@pytest.mark.parametrize("form", ["split", "slice", "chunk", "tensor_split", "keywords", "empty"])
def test_a_concat_split_back_into_its_parts_gets_the_parts_rules(form):
    assert not _concats(form)
    rules = [parameterize(derive_for(trace(lambda w, f=f: _Pieces(w, f), TOKENS, (8, 16), {"x": "BTF"},
                                                   objective=CROSS_ENTROPY).graph, ADAM),
                          ADAM) for f in (form, "direct")]
    fields = lambda r: {k: [str(getattr(rule, f)) for f in COMPARED] for k, rule in r.items()}  # noqa: E731
    assert fields(rules[0]) == fields(rules[1])


@pytest.mark.parametrize("form, refusal", [("straddling", None), ("positions", None),
                                           ("base_width_cut", "the slice keeps a different part of its axis"),
                                           ("in_place", "writes in place while another node reads it"),
                                           ("operand_written", "writes in place while another node reads it"),
                                           ("promoted", "unsupported op double"), ("runtime_split", None)])
def test_a_concat_piece_is_kept_unless_it_is_one_operand_in_every_build(form, refusal):
    """A piece straddling the operands, a cut of positions and a split at a runtime size (both fixed by the example,
    not the build) keep their concat;
    a piece matching an operand at the base width only, a piece or an operand written in place, and a promoting concat
    are refused, not rewritten."""
    if refusal is None:
        assert _concats(form)
    else:
        with pytest.raises(FrontendError, match=refusal):
            _concats(form)


def _recorded(gm, *inputs):
    """Each node's value on ``inputs``."""
    values = {}

    class Recorder(torch.fx.Interpreter):
        def run_node(self, n):
            values[n.name] = super().run_node(n)
            return values[n.name]

    Recorder(gm).run(*inputs)
    return values


@pytest.mark.parametrize("dtype, parts", [(torch.float32, (200.0, 100.0)), (torch.float64, (200.0, 100.0)),
                                          (torch.uint8, (200, 100)), (torch.float16, (65504.0, 65504.0, -65504.0)),
                                          (torch.bfloat16, (1.0, 2.0 ** -8, 2.0 ** -8))])
def test_a_stack_sum_is_an_addition_only_where_it_promotes_nothing(dtype, parts):
    """uint8 200 + 100 wraps to 44 while the stack's sum promotes to int64 (300); fp16 65504 + 65504 - 65504
    overflows to inf while the sum accumulates in float32 (65504): the additions a stack's sum is written as are
    refused unless the sum accumulates in its parts' own dtype."""
    def sum_of_stack(*xs):
        return torch.stack(list(xs)).sum(0)

    values = [torch.tensor([v], dtype=dtype) for v in parts]
    gm = stacks_as_cat(torch.fx.symbolic_trace((lambda a, b: torch.stack([a, b]).sum(0)) if len(parts) == 2 else
                                               (lambda a, b, c: torch.stack([a, b, c]).sum(0))))
    if dtype in (torch.float32, torch.float64):
        summed_stacks_promote_nothing(gm, _recorded(gm, *values))
        assert torch.equal(gm(*values), sum_of_stack(*values))
    else:
        with pytest.raises(FrontendError, match=rf"the sum of a stack of \['{dtype}'\] parts promotes or accumulates"):
            summed_stacks_promote_nothing(gm, _recorded(gm, *values))


@pytest.mark.parametrize("start, length, refused", [(1, "traced", False), (-2, "traced", True), ("traced", 2, True)])
def test_a_narrow_with_a_traced_bound_is_a_slice_from_a_literal_start(start, length, refused):
    """A traced length from a literal start of 0 or more is the slice x[start:start + length]; a traced start, or a
    negative one (whose slice end would be the axis end, not start + length), is refused."""
    def bound(value, n):
        return n if value == "traced" else value

    gm = torch.fx.symbolic_trace(lambda x, n: torch.narrow(x, -1, bound(start, n), bound(length, n)))
    if refused:
        with pytest.raises(FrontendError, match="traced start or length needs a literal start of 0 or more"):
            narrows_as_slices(gm)
        return
    x = torch.arange(6.0)
    torch.testing.assert_close(narrows_as_slices(gm)(x, 3), x[1:4])


@pytest.mark.parametrize("axis, layout", [(1, ("batch", ("add", 4, 3), "f")), (-2, ("batch", ("add", 4, 3), "f")),
                                          (2, None), (3, None), (-4, None)])
def test_a_position_concat_layout_reads_its_physical_axis(axis, layout):
    """The parts' extents add along the executed axis, negative as torch.cat takes it; the feature axis or one beyond
    the layout has none."""
    part = lambda extent: SimpleNamespace(physical_layout=("batch", extent, "f"))  # noqa: E731
    op = SimpleNamespace(attrs={"along": "positions", "physical_axis": axis}, inputs=[part(4), part(3)],
                         output=SimpleNamespace(dims=("f",)))
    assert Concat().output_layout(op) == layout
