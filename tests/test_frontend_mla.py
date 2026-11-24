"""Multi-head latent attention (DeepSeek-V3's MLA) through the frontend, and the general rules it needs: an
uninitialised buffer filled by slice writes is the cat of the written values (`fx_rewrites.filled_buffers_as_cat`), a
split keeps a pending head transpose, and a rotary key with an inserted size-1 head axis is rope."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.lint_demo import BATCHED, DECODER, LM, causal_lm, token_batch
from tensor_engine import ADAM, derive_for, format_table, parameterize, trace
from tensor_engine.frontend import FrontendError
from tensor_engine.fx_rewrites import OUT_OF_PLACE
from tests.cached import cache
from tests.test_community_model_corpus import require_pinned
from tests.test_frontend_reach import _check_at

pytestmark = pytest.mark.usefixtures("one_thread")

ROWS = lambda m: (torch.randn(3, m.width),)             # noqa: E731
TOKENS = lambda m: (torch.randn(2, 6, m.width),)        # noqa: E731
HALVES = {"cat_halves", "empty_like"}                   # half of each map's output joined, at the maps' width


def _table(traced) -> str:
    return format_table(parameterize(derive_for(traced.graph, ADAM), ADAM))


class _Joined(nn.Module):
    """Two maps' outputs joined along features, by ``torch.cat`` or by slice writes into an uninitialised buffer."""

    def __init__(self, width: int, how: str):
        super().__init__()
        self.width, self.how = width, how
        self.a, self.b = nn.Linear(width, width), nn.Linear(width, width)
        self.out = nn.Linear(width if how in HALVES else 2 * width, 4)

    def forward(self, x):
        a, b, w = self.a(x), self.b(x), self.width
        if self.how == "cat":
            return self.out(torch.cat((a, b), -1))
        if self.how == "cat_halves":
            return self.out(torch.cat((a[:, :w // 2], b[:, w // 2:]), -1))
        if self.how == "empty_like":
            y = torch.empty_like(a)
            y[:, :w // 2] = a[:, :w // 2]
            y[:, w // 2:] = b[:, w // 2:]
            return self.out(y)
        if self.how == "no_dims":
            y = a.new_empty(())
            y[...] = a.sum()
            return self.out(torch.cat((a, b), -1)) * y
        y = torch.empty(a.shape[0], 2 * w) if self.how == "empty" else a.new_empty(a.shape[0], 2 * w)
        if self.how == "setitem":                # the later slice first: the cat follows the slices, not the writes
            y[..., w:] = b
            y[:, :w] = a
        elif self.how == "gap":
            y[..., :w].copy_(a)
            y[..., w + 1:].copy_(b[..., 1:])
        elif self.how == "early":
            y[..., :w].copy_(a)
            read = y * 2
            y[..., w:].copy_(b)
            return self.out(read)
        elif self.how == "broadcast":
            y[..., :w].copy_(a)
            y[..., w:].copy_(b[:1])
        elif self.how == "strided":
            y[..., ::2].copy_(a)
            y[..., 1::2].copy_(b)
        elif self.how == "other_dim":
            y[:, :w] = a
            y[:2] = torch.cat((b, b), -1)[:2]
        elif self.how == "view":                 # the second half written through a view: the buffer's own leave a gap
            y[:, :w] = a
            y.view(-1, 2, w)[:, 1] = b
        else:
            y[..., :w].copy_(a)
            y[..., w:].copy_(b)
        if self.how == "rewritten":              # the filled buffer written whole into another
            z = a.new_empty(a.shape[0], 2 * w)
            z[...] = y
            return self.out(z)
        return self.out(y)


def _joined(how: str):
    return trace(lambda width: _Joined(width, how), ROWS, (8, 16), {"x": "BF"})


def _joins(traced) -> list:
    return [[x.name for x in op.inputs] for op in traced.graph.ops if op.kind == "concat"]


@pytest.mark.parametrize("how, cat", [("copy_", "cat"), ("setitem", "cat"), ("empty", "cat"), ("rewritten", "cat"),
                                      ("empty_like", "cat_halves")])
def test_a_buffer_filled_by_slice_writes_is_the_cat_of_the_written_values(how, cat):
    traced, reference = _joined(how), _joined(cat)
    assert _joins(traced)[0] == _joins(reference)[0] and len(_joins(reference)) == 1
    assert _table(traced) == _table(reference)


@pytest.mark.parametrize("how, node, reason", [
    ("gap", "new_empty", "the slices written to the uninitialised buffer, [(0, 8), (9, 16)] of dim 1, do not tile its 16 entries"),
    ("view", "y", "the slices written to the uninitialised buffer, [(0, 8)] of dim 1, do not tile its 16 entries"),
    ("early", "new_empty", "mul reads the uninitialised buffer before its last slice is written"),
    ("broadcast", "new_empty", "the write of (1, 8) torch.float32 into the uninitialised buffer's slice of shape (3, 8) "
                  "torch.float32 broadcasts or casts it"),
    ("strided", "new_empty", "an uninitialised buffer's in-place writes must each take one literal unit-step slice of the same "
                "dim"),
    ("other_dim", "y", "an uninitialised buffer's in-place writes must each take one literal unit-step slice of the same "
                  "dim"),
    ("no_dims", "y", "an uninitialised buffer with no dims is written in place"),
])
def test_a_buffer_its_slice_writes_do_not_fill_is_refused(how, node, reason):
    with pytest.raises(FrontendError) as error:
        _joined(how)
    assert str(error.value) == f"{node}: {reason}; {OUT_OF_PLACE}"


class _FusedHeads(nn.Module):
    """Attention whose keys and values are the halves of one projection's heads, taken after the head transpose by
    ``how`` (chunk, split or slices); ``shared``: one key for every head, copied along an inserted head axis."""

    def __init__(self, width: int, how: str, shared: bool = False):
        super().__init__()
        self.width, self.how, self.shared = width, how, shared
        self.q, self.kv, self.out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)
        self.k = nn.Linear(width, 4)

    def forward(self, x):
        b, t, w = x.shape
        q = self.q(x).view(b, t, -1, 4).transpose(1, 2)
        kv = self.kv(x).view(b, t, -1, 8).transpose(1, 2)
        k, v = kv.chunk(2, dim=-1) if self.how == "chunk" else kv.split([4, 4], dim=-1) if self.how == "split" \
            else (kv[..., :4], kv[..., 4:])
        if self.shared:
            k = k + self.k(x).view(b, 1, t, 4).expand(-1, q.shape[1], -1, -1)
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, w))


def _fused(how: str, shared: bool = False):
    return trace(lambda width: _FusedHeads(width, how, shared), TOKENS, (8, 16), {"x": "BTF"})


@pytest.mark.parametrize("how", ["chunk", "split"])
def test_fused_key_and_value_heads_split_after_the_transpose_derive_as_sliced(how):
    """The split keeps the pending transpose (the graph check executes the value in its stored order)."""
    traced = _fused(how)
    assert not any("order" in op.attrs for op in traced.graph.ops)
    assert _table(traced) == _table(_fused("slice"))


def test_head_copies_of_a_shared_key_execute_at_another_sequence_length():
    _check_at(_FusedHeads(8, "slice", shared=True), (torch.randn(3, 4, 8),), _fused("slice", shared=True))


def _rotated(x, positions, inv_freq):
    """transformers' RoPE: ``x * cos + rotate_half(x) * sin`` with tables over ``x``'s second-to-last axis."""
    freqs = positions[:, None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    half = x.shape[-1] // 2
    return x * emb.cos() + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * emb.sin()


class _LatentAttention(nn.Module):
    """Attention whose keys join a per-head part with one rotary part shared by the heads, keys and values the two
    halves of one projection's heads (4-wide parts). ``split``: the halves by ``torch.split`` (else slices);
    ``head_axis``: the shared part rotated with a size-1 head axis (else without one); ``two_terms``: one score
    contraction per key part (else one over their cat)."""

    def __init__(self, width: int, split: bool = False, head_axis: bool = False, two_terms: bool = False):
        super().__init__()
        self.width, self.split, self.head_axis, self.two_terms = width, split, head_axis, two_terms
        self.q, self.kv, self.shared = nn.Linear(width, 2 * width), nn.Linear(width, 2 * width), nn.Linear(width, 4)
        self.out = nn.Linear(width, width)
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, 4, 2, dtype=torch.float) / 4)))

    def forward(self, x):
        b, t, w = x.shape
        positions = torch.arange(t)
        q, kv = (p(x).view(b, t, -1, 8).transpose(1, 2) for p in (self.q, self.kv))
        q_own, q_rot = q[..., :4], _rotated(q[..., 4:], positions, self.inv_freq)
        k_own, v = kv.split([4, 4], dim=-1) if self.split else (kv[..., :4], kv[..., 4:])
        if self.head_axis:
            shared = _rotated(self.shared(x).view(b, 1, t, 4), positions, self.inv_freq)
        else:
            shared = _rotated(self.shared(x), positions, self.inv_freq).unsqueeze(1)
        shared = shared.expand(-1, q.shape[1], -1, -1)
        if self.two_terms:
            scores = (q_own @ k_own.transpose(-1, -2) + q_rot @ shared.transpose(-1, -2)) * 8 ** -0.5
            y = scores.softmax(-1) @ v
        else:
            y = F.scaled_dot_product_attention(torch.cat((q_own, q_rot), -1), torch.cat((k_own, shared), -1), v)
        return self.out(y.transpose(1, 2).reshape(b, t, w))


@cache
def _latent(split: bool = False, head_axis: bool = False, two_terms: bool = False):
    return trace(lambda width: _LatentAttention(width, split, head_axis, two_terms), TOKENS, (8, 16), {"x": "BTF"})


def test_a_split_after_the_head_transpose_keeps_the_pending_transpose():
    """The value half reaches the attention in the executed (batch, positions, heads, features) order: the graph
    check runs it, and the rules are the sliced halves'."""
    traced = _latent(split=True)
    assert not any("order" in op.attrs for op in traced.graph.ops)
    assert _table(traced) == _table(_latent())


def test_a_rotary_key_with_an_inserted_head_axis_is_rope():
    traced = _latent(head_axis=True)
    ropes = [op for op in traced.graph.ops if op.kind == "rope"]
    assert [op.inputs[0].physical_layout[op.attrs["position_axis"]] for op in ropes] == [("input", "x", 1)] * 2
    assert not any("table_value" in op.attrs for op in traced.graph.ops)
    assert _table(traced) == _table(_latent())
    _check_at(_LatentAttention(8, head_axis=True), (torch.randn(3, 4, 8),), traced)    # the head copies at 4 positions


def test_a_score_over_joined_key_parts_derives_as_the_sum_of_one_contraction_per_part():
    assert _table(_latent(two_terms=True)) == _table(_latent())


def _deepseek(q_lora_rank, rope_interleave: bool = False, widen=lambda width: {}):
    """`experiments.lint_demo`'s DeepSeek-V3 with a dense MLP in every layer (``widen``: config fields by width)."""
    def build(width: int, depth: int = 1):
        options = dict(kv_lora_rank=8, q_lora_rank=q_lora_rank, rope_interleave=rope_interleave) | widen(width)
        return causal_lm("DeepseekV3Config", BATCHED, kv_groups=1, n_routed_experts=4, num_experts_per_tok=2,
                         n_group=1, topk_group=1, moe_intermediate_size=8, first_k_dense_replace=99,
                         n_shared_experts=1, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=4,
                         **options)(width, depth)
    return build


class _SlicedLatentAttention(nn.Module):
    """transformers' ``DeepseekV3Attention`` on its own submodules, in ops the frontend read before it: sliced
    projections, the shared rotary key rotated without a head axis, keys and queries joined by ``torch.cat``."""

    def __init__(self, attention):
        super().__init__()
        for name, child in attention.named_children():
            setattr(self, name, child)
        self.low_rank, self.heads = attention.q_proj is None, attention.num_heads
        self.rank, self.own, self.scaling = attention.kv_lora_rank, attention.qk_nope_head_dim, attention.scaling

    def forward(self, hidden_states, position_embeddings, **kwargs):
        b, t, _ = hidden_states.shape
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states))) if self.low_rank \
            else self.q_proj(hidden_states)
        q = q.view(b, t, self.heads, -1).transpose(1, 2)
        latent = self.kv_a_proj_with_mqa(hidden_states)
        kv = self.kv_b_proj(self.kv_a_layernorm(latent[..., :self.rank]))
        kv = kv.view(b, t, self.heads, -1).transpose(1, 2)
        cos, sin = position_embeddings
        q_rot, shared = q[..., self.own:], latent[..., self.rank:]
        q_rot = q_rot * cos.unsqueeze(1) + self.rotate_half(q_rot) * sin.unsqueeze(1)
        shared = (shared * cos + self.rotate_half(shared) * sin).unsqueeze(1).expand(-1, self.heads, -1, -1)
        y = F.scaled_dot_product_attention(torch.cat((q[..., :self.own], q_rot), -1),
                                           torch.cat((kv[..., :self.own], shared), -1), kv[..., self.own:],
                                           is_causal=True, scale=self.scaling)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1)), None

    @staticmethod
    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _sliced(build):
    def rebuilt(width: int, depth: int = 1):
        model = build(width, depth)
        for layer in model.model.model.layers:
            layer.self_attn = _SlicedLatentAttention(layer.self_attn)
        return model
    return rebuilt


@pytest.mark.slow
@pytest.mark.parametrize("q_lora_rank", [None, 8])
def test_deepseek_latent_attention_derives_as_its_sliced_rewrite(q_lora_rank):
    """The real module traces (graph check on), every rotary part as rope, to its rewrite's rules."""
    require_pinned("transformers")
    traced = trace(_deepseek(q_lora_rank), token_batch, layouts=LM, **DECODER)
    assert [op.kind for op in traced.graph.ops].count("rope") == 2
    assert not traced.unused
    _check_at(_deepseek(q_lora_rank)(8), (torch.randint(0, 32, (4, 4)),), traced)        # at 4 positions, not 8
    rewrite = trace(_sliced(_deepseek(q_lora_rank)), token_batch, layouts=LM, **DECODER)
    assert _table(traced) == _table(rewrite)


@pytest.mark.slow
@pytest.mark.parametrize("options, refusal", [
    (dict(rope_interleave=True), "q1: a strided slice of a feature axis is not supported"),
    # the fused projection's output, a rank growing with the width plus the fixed rotary part
    (dict(widen=lambda width: {"kv_lora_rank": width // 2}),
     "compressed_kv: (8, 12, 20) is not a power law along width (e.g. a logarithm of a size)"),
])
def test_deepseek_latent_attention_refusals(options, refusal):
    require_pinned("transformers")
    with pytest.raises(FrontendError) as error:
        trace(_deepseek(None, **options), token_batch, layouts=LM, **DECODER)
    assert str(error.value) == refusal
