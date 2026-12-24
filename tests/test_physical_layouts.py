"""Ops on tensors in a recorded physical layout (NHWC / NCHW after a conv, windows, (B, B) similarities): each
spelling traces (with the graph-equals-model check) and derives the rules of an equivalent spelling the frontend
already reads."""
import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, TrainingScale, derive_for, lint, parameterize
from tensor_engine.assumptions import IN_BATCH_SCORES
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import trace

IMAGES = lambda m: (torch.randn(2, 3, 8, 8),)  # noqa: E731
TOKENS = lambda m: (torch.randint(0, 16, (2, 4)),)  # noqa: E731
PAIRS = lambda m: (torch.randn(4, 6), torch.randint(0, 16, (4, 3)))  # noqa: E731


def _rules(build, example, layouts):
    traced = trace(build, example, (8, 16), layouts)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    return {name: (r.multiplier, r.init_std, r.lr, r.eps, r.weight_decay) for name, r in rules.items()}


class LayerScale(nn.Module):
    """A conv stem, a per-token linear map and a per-channel gain (ConvNeXt's layer scale) in one of several layouts."""

    def __init__(self, width, layout):
        super().__init__()
        self.layout = layout
        self.stem = nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.fc = nn.Linear(width, width, bias=False)
        self.gamma = nn.Parameter(torch.ones(width))
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        x = self.stem(x)
        if self.layout == "tokens":                       # the canonical (batch, positions, features) reference
            tokens = x.flatten(2).transpose(1, 2)
            return self.head((tokens + self.fc(tokens) * self.gamma).mean(1))
        h = self.fc(x.permute(0, 2, 3, 1))
        if self.layout == "nhwc":
            h = (h * self.gamma).permute(0, 3, 1, 2)
        elif self.layout == "nhwc_view":
            h = (h * self.gamma.view(1, 1, 1, -1)).permute(0, 3, 1, 2)
        elif self.layout == "nchw_view":
            h = h.permute(0, 3, 1, 2) * self.gamma.view(1, -1, 1, 1)
        elif self.layout == "nchw_method":                 # timm's ConvNeXt block
            h = h.permute(0, 3, 1, 2).mul(self.gamma.reshape(1, -1, 1, 1))
        return self.head((x + h).mean((2, 3)))


@pytest.mark.parametrize("layout", ["nhwc", "nhwc_view", "nchw_view", "nchw_method"])
def test_a_per_channel_gain_on_a_conv_layout_derives_the_token_layout_rules(layout):
    expected = _rules(lambda w: LayerScale(w, "tokens"), IMAGES, {"x": "BCHW"})
    assert _rules(lambda w: LayerScale(w, layout), IMAGES, {"x": "BCHW"}) == expected


class TwoAxisGain(LayerScale):
    def __init__(self, width):
        super().__init__(width, "nchw_view")
        self.gamma = nn.Parameter(torch.ones(2, width // 2))

    def forward(self, x):
        h = self.fc(self.stem(x).permute(0, 2, 3, 1))
        b, hh, ww, c = h.shape
        h = h.permute(0, 3, 1, 2).reshape(b, 2, c // 2, hh, ww) * self.gamma.view(1, 2, -1, 1, 1)
        return self.head(h.reshape(b, c, hh, ww).mean((2, 3)))


def test_a_view_of_a_gain_over_two_feature_axes_of_a_physical_layout_is_refused():
    with pytest.raises(FrontendError, match="varying along several feature axes of a recorded physical layout"):
        trace(TwoAxisGain, IMAGES, (8, 16), {"x": "BCHW"})


class Scan(nn.Module):
    """A diagonal recurrence h_t = a_t h_(t-1) + b_t unrolled over positions and stacked."""

    def __init__(self, width, start):
        super().__init__()
        self.start = start
        self.emb = nn.Embedding(16, width)
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 16, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)
        a, b = torch.sigmoid(self.a(x)), self.b(x)
        if self.start == "zeros":
            h, outs, first = torch.zeros_like(b[:, 0]), [], 0
        else:
            h, first = b[:, 0], 1
            outs = [h]
        for i in range(first, 4):
            h = a[:, i] * h + b[:, i]
            outs.append(h)
        if self.start == "cat":
            return self.head(torch.cat([o.unsqueeze(1) for o in outs], 1))
        return self.head(torch.stack(outs, 1))


def test_stack_traces_as_a_concatenation_of_unsqueezed_operands():
    assert _rules(lambda w: Scan(w, "peeled"), TOKENS, {"tokens": "BT"}) == \
        _rules(lambda w: Scan(w, "cat"), TOKENS, {"tokens": "BT"})


def test_a_product_with_a_zeros_like_state_is_an_exact_zero():
    """0 * a_0 + b_0 = b_0: the zeros_like start derives the rules of the peeled first step."""
    assert _rules(lambda w: Scan(w, "zeros"), TOKENS, {"tokens": "BT"}) == \
        _rules(lambda w: Scan(w, "peeled"), TOKENS, {"tokens": "BT"})


class ZeroBroadcast(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(4, width, bias=False)
        self.register_buffer("zero", torch.zeros(3, 1, width))

    def forward(self, x):
        return self.fc(x) * self.zero


def test_a_zero_table_that_broadcasts_the_tensor_is_refused():
    with pytest.raises(FrontendError, match="identically zero fixed table that broadcasts"):
        trace(ZeroBroadcast, lambda m: (torch.randn(2, 4),), (8, 16), {"x": "BF"})


class LateMask(nn.Module):
    """h + m h for a mask of the positions from 6 on: zero at the traced 4 positions, not at 8."""

    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(3, width, bias=False)
        self.head = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        h = self.fc(x)
        return self.head(h + (torch.arange(x.shape[1]) >= 6).float()[None, :, None] * h)


def test_a_zero_table_computed_from_a_runtime_extent_is_refused():
    late = LateMask(8)
    x = torch.randn(2, 8, 3)
    h = late.fc(x)
    assert not torch.equal(late(x), late.head(h))       # the mask is not zero at 8 positions
    with pytest.raises(FrontendError, match="zero as traced, is computed from the input's values or runtime position"):
        trace(LateMask, lambda m: (torch.randn(2, 4, 3),), (8, 16), {"x": "BTF"})


class Contrastive(nn.Module):
    """Two towers' normalised embeddings and their (B, B) in-batch logits (CLIP at a fixed temperature: a learned
    log-temperature's own rule is not this lowering's), the loss left outside."""

    def __init__(self, width, spelling="t"):
        super().__init__()
        self.spelling = spelling
        self.image = nn.Linear(6, width, bias=False)
        self.emb = nn.Embedding(16, width)
        self.text = nn.Linear(width, width, bias=False)

    def forward(self, image, tokens):
        i = F.normalize(self.image(image), dim=-1)
        t = F.normalize(self.text(self.emb(tokens).mean(1)), dim=-1)
        keys = {"t": t.t(), "transpose": t.transpose(0, 1), "T": t.T}[self.spelling]
        return torch.matmul(i, keys) / 0.07


@pytest.mark.parametrize("spelling", ["transpose", "T"])
def test_in_batch_scores_read_any_transpose_spelling_alike(spelling):
    layouts = {"image": "BF", "tokens": "BT"}
    assert _rules(lambda w: Contrastive(w, spelling), PAIRS, layouts) == \
        _rules(lambda w: Contrastive(w), PAIRS, layouts)


def test_in_batch_scores_state_the_coupling_and_refuse_batch_rules():
    traced = trace(Contrastive, PAIRS, (8, 16), {"image": "BF", "tokens": "BT"})
    d = derive_for(traced.graph, ADAM)
    assert IN_BATCH_SCORES in d.stated
    assert list(traced.loss_roles.values()) == [("batch", "key")]
    for training in (TrainingScale(), TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))):
        with pytest.raises(DerivationError, match="batch and duration rules are not derived, even at the identity"):
            parameterize(d, ADAM, training=training)


WS = 2


class Windows(nn.Module):
    """Swin's window partition and reverse around a per-token map, or (``attend``) window attention with a relative
    position bias read at a fixed index table."""

    def __init__(self, width, mode, heads=2):
        super().__init__()
        self.mode, self.heads = mode, heads
        self.patch = nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.fc = nn.Linear(width, 3 * width if mode.startswith("attend") else width, bias=False)
        self.head = nn.Linear(width, 4, bias=False)
        if mode.startswith("attend"):
            self.bias = nn.Parameter(torch.zeros((2 * WS - 1) ** 2, heads))
            coords = torch.stack(torch.meshgrid(torch.arange(WS), torch.arange(WS), indexing="ij")).flatten(1)
            relative = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + WS - 1
            self.register_buffer("index", (relative[..., 0] * (2 * WS - 1) + relative[..., 1]).view(-1))

    def attend(self, s):
        n, c = s.shape[0], s.shape[-1]
        qkv = self.fc(s).view(n, WS * WS, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0) if self.mode == "attend_unbind" else (qkv[0], qkv[1], qkv[2])
        if self.mode == "attend_ellipsis":              # the (q, k, v) axis last, indexed through an Ellipsis
            last = self.fc(s).view(n, WS * WS, self.heads, c // self.heads, 3).permute(0, 2, 1, 3, 4)
            q, k, v = (last[..., j] for j in range(3))
        table = F.embedding(self.index, self.bias) if self.mode == "attend_embedding" else self.bias[self.index]
        scores = q @ k.transpose(-1, -2) / math.sqrt(c // self.heads)
        scores = scores + table.view(s.shape[1], s.shape[1], -1).permute(2, 0, 1).unsqueeze(0)    # runtime extents
        return (scores.softmax(-1) @ v).transpose(1, 2).reshape(n, WS * WS, c)

    def forward(self, x):
        x = self.patch(x).permute(0, 2, 3, 1)
        if self.mode == "tokens":                       # no partition: the per-token map alone
            return self.head((x + self.fc(x)).mean((1, 2)))
        b, hh, ww, c = x.shape
        s = x.view(b, hh // WS, WS, ww // WS, WS, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, WS * WS, c)
        o = self.attend(s) if self.mode.startswith("attend") else self.fc(s)
        o = o.view(b, hh // WS, ww // WS, WS, WS, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hh, ww, c)
        return self.head((x + o).mean((1, 2)))


def test_window_partition_and_reverse_around_a_per_token_map_derive_its_rules():
    assert _rules(lambda w: Windows(w, "partition"), IMAGES, {"x": "BCHW"}) == \
        _rules(lambda w: Windows(w, "tokens"), IMAGES, {"x": "BCHW"})


@pytest.mark.parametrize("mode", ["attend_unbind", "attend_ellipsis", "attend_embedding"])
def test_window_attention_reads_an_integer_feature_index_and_an_indexed_bias_table_alike(mode):
    """qkv[0] is qkv.unbind(0)[0] and, with the (q, k, v) axis last, qkv[..., 0]; bias[index] is
    F.embedding(index, bias)."""
    assert _rules(lambda w: Windows(w, "attend"), IMAGES, {"x": "BCHW"}) == \
        _rules(lambda w: Windows(w, mode), IMAGES, {"x": "BCHW"})


def test_one_traced_window_merged_into_the_batch_is_refused():
    """At 4 x 4 images the 2 x 2 grid is one window: its count, 1 at the traced size, would be merged away."""
    with pytest.raises(FrontendError, match=r"a position axis of traced extent 1 whose extent is not fixed "
                                            r"\(runtime lineage"):
        trace(lambda w: Windows(w, "partition"), lambda m: (torch.randn(2, 3, 4, 4),), (8, 16), {"x": "BCHW"})


class Merged(nn.Module):
    """Swin's patch merging: each 2 x 2 block of positions folded into the features (``fold``) or gathered by F.unfold,
    then a linear map of the 4 C features; or (``rows``) the grid flattened into one position axis by ``reshape(b, -1,
    c)``; or (``crop``) the grid padded to even extents at runtime and cropped back by a slice of both axes."""

    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        self.patch = nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.reduction = nn.Linear(4 * width if mode in ("fold", "unfold") else width, 2 * width, bias=False)
        self.head = nn.Linear(2 * width, 4, bias=False)

    def forward(self, x):
        h = self.patch(x)
        b, c, hh, ww = h.shape
        if self.mode == "unfold":
            return self.head(self.reduction(F.unfold(h, 2, stride=2).transpose(1, 2)).mean(1))
        h = h.permute(0, 2, 3, 1)
        if self.mode == "fold":
            h = h.reshape(b, hh // 2, 2, ww // 2, 2, c).permute(0, 1, 3, 2, 4, 5).flatten(3)
        elif self.mode == "rows":
            return self.head(self.reduction(h.reshape(b, -1, c)).mean(1))
        elif self.mode == "crop":
            h = F.pad(h, (0, 0, 0, ww % 2, 0, hh % 2))[:, :hh, :ww]
        return self.head(self.reduction(h).mean((1, 2)))


def test_positions_folded_into_the_features_derive_as_an_unfold():
    """Unfold's taps are channel-major, the fold's channel-minor: a fixed permutation of the reduction's fan-in."""
    assert _rules(lambda w: Merged(w, "fold"), IMAGES, {"x": "BCHW"}) == \
        _rules(lambda w: Merged(w, "unfold"), IMAGES, {"x": "BCHW"})


@pytest.mark.parametrize("mode", ["rows", "crop"])
def test_runtime_extents_of_merged_and_cropped_grids_execute_at_other_extents(mode):
    """``reshape(b, -1, c)`` of the grid has the product of both runtime extents; the crop replays both bounds."""
    from tests.test_frontend_reach import _check_at
    traced = trace(lambda w: Merged(w, mode), IMAGES, (8, 16), {"x": "BCHW"})
    assert _rules(lambda w: Merged(w, mode), IMAGES, {"x": "BCHW"}) == \
        _rules(lambda w: Merged(w, "plain"), IMAGES, {"x": "BCHW"})
    for size in (10, 12):
        _check_at(Merged(8, mode), (torch.randn(2, 3, size, size),), traced)


class MaskedWindows(Windows):
    """Window attention with a fixed -100 / 0 table over (window, query, key) added to the scores (Swin's shifted-window
    mask), or (``shared``) one table for every window."""

    def __init__(self, width, shared=False):
        super().__init__(width, "attend")
        mask = torch.zeros(4, WS * WS, WS * WS)
        mask[1:, 0, 1:] = -100.0
        self.register_buffer("mask", mask[1:2] if shared else mask)

    def attend(self, s):
        n, c = s.shape[0], s.shape[-1]
        q, k, v = self.fc(s).view(n, WS * WS, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)).view(n // 4, 4, self.heads, WS * WS, WS * WS) + self.mask.unsqueeze(1)
        probs = scores.view(n, self.heads, WS * WS, WS * WS).softmax(-1)
        return (probs @ v).transpose(1, 2).reshape(n, WS * WS, c)


class MaskedTokens(nn.Module):
    """The token-layout control: a fixed -100 / 0 table over (query, key) added to the scores."""

    def __init__(self, width):
        super().__init__()
        self.embed, self.qkv, self.head = nn.Embedding(16, width), nn.Linear(width, 3 * width), nn.Linear(width, 4)
        mask = torch.zeros(4, 4)
        mask[0, 1:] = -100.0
        self.register_buffer("mask", mask)

    def forward(self, tokens):
        q, k, v = self.qkv(self.embed(tokens)).chunk(3, -1)
        return self.head(((q @ k.transpose(-1, -2)) + self.mask).softmax(-1) @ v)


class BuildMaskedWindows(MaskedWindows):
    """The shifted-window mask at width 16 and over; at the base width every window has window 1's entries."""

    def __init__(self, width):
        super().__init__(width)
        if width < 16:
            self.mask[0] = self.mask[1]


def test_a_fixed_table_varying_along_a_batch_axis_in_any_build_is_refused():
    """The base build's table is equal along the windows; the other builds' vary along them."""
    with pytest.raises(FrontendError, match="a fixed table that varies along a batch axis"):
        trace(BuildMaskedWindows, IMAGES, (8, 16), {"x": "BCHW"})


class Pairs(nn.Module):
    """The grid's rows (runtime extents) merged with the features into rows of 4 (``reshape(b, -1, 4)``): a runtime
    position extent folded into features (the inferred extent hh ww c / 4 mixes both)."""

    def __init__(self, width):
        super().__init__()
        self.patch = nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.head = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        h = self.patch(x).permute(0, 2, 3, 1)
        return self.head(h.reshape(h.shape[0], -1, 4)).mean(1)


def test_an_inferred_extent_merging_runtime_positions_with_growing_features_is_refused():
    with pytest.raises(FrontendError, match=r"flattening into features a batch axis or a position axis whose extent is "
                                            r"not fixed \(read at runtime"):
        trace(Pairs, IMAGES, (8, 16), {"x": "BCHW"})


SCORE_TABLE = r"softmax of scores with a fixed table '\w+' added \(an additive mask or position bias\) is not modelled"


@pytest.mark.parametrize("build, example, layouts, reason", [
    (MaskedWindows, IMAGES, {"x": "BCHW"}, "a fixed table that varies along a batch axis gives each traced row its "
                                           "own entries"),
    (lambda w: MaskedWindows(w, shared=True), IMAGES, {"x": "BCHW"}, SCORE_TABLE),
    (MaskedTokens, TOKENS, {"tokens": "BT"}, SCORE_TABLE),
], ids=["per_window", "shared_by_windows", "token_control"])
def test_a_fixed_additive_score_table_is_refused_on_every_layout(build, example, layouts, reason):
    """A table over windows split back out of the batch varies along a batch axis; one shared by the windows, as on the
    token layout, reaches the softmax, which has no rule for an added fixed table."""
    with pytest.raises(FrontendError, match=reason):
        trace(build, example, (8, 16), layouts)


@pytest.mark.parametrize("select", [lambda h: h[:, 0], lambda h: h[..., 0], lambda h: h.unbind(1)[0]])
def test_one_coordinate_of_a_width_scaling_axis_is_refused(select):
    """Selecting 1 of n width-scaling coordinates has no rule, however it is spelled."""
    class Coordinate(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(3, width, bias=False)
            self.head = nn.Linear(1, 5, bias=False)

        def forward(self, x):
            return self.head(select(self.fc(x))[:, None])

    with pytest.raises(FrontendError, match="selecting 1 of n width-scaling coordinates has no rule"):
        trace(Coordinate, lambda m: (torch.randn(2, 3),), (8, 16), {"x": "BF"})


class ParameterRows(nn.Module):
    """A parameter read at a fixed table: through a view (its transpose) at integer rows, or at a bool mask."""

    def __init__(self, width, read):
        super().__init__()
        self.read = read
        self.fc = nn.Linear(3, width, bias=False)
        self.head = nn.Linear(width, 5, bias=False)
        self.table = nn.Parameter(torch.randn(width, 4) if read == "view" else torch.randn(6, width))
        self.register_buffer("index", torch.tensor([0, 2, 1, 3]))
        self.register_buffer("mask", torch.tensor([True, False, True, True, False, True]))

    def forward(self, x):
        rows = self.table.t()[self.index] if self.read == "view" else self.table[self.mask]
        return self.head(self.fc(x) + rows)


@pytest.mark.parametrize("read, message", [
    ("view", "a fixed index table reads parameter 'table' through a view"),
    ("mask", "getitem on parameter 'table' is not an elementwise map"),
])
def test_a_parameter_read_at_a_fixed_table_is_a_row_lookup_only_at_integer_rows_of_the_parameter(read, message):
    """One guarded path reads a parameter's rows at a fixed integer table; a view's rows are not the parameter's and a
    bool mask is no index table."""
    with pytest.raises(FrontendError, match=message):
        trace(lambda width: ParameterRows(width, read), lambda m: (torch.randn(2, 4, 3),), (8, 16), {"x": "BTF"})


class Modulated(nn.Module):
    """adaLN (a parameter-free norm scaled and shifted by maps of a conditioning vector) before multi-head attention;
    ``per_token``: the conditioning given at each position instead of broadcast over them."""

    def __init__(self, width, per_token=False):
        super().__init__()
        self.per_token = per_token
        self.embed = nn.Linear(3, width, bias=False)
        self.cond = nn.Linear(6, 2 * width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x, cond):
        h = self.embed(x)
        b, count, width = h.shape
        scale, shift = self.cond(cond).chunk(2, dim=-1)
        if not self.per_token:
            scale, shift = scale[:, None], shift[:, None]
        y = F.layer_norm(h, (width,)) * (1 + scale) + shift
        q, k, v = (m(y).view(b, count, 2, width // 2).transpose(1, 2) for m in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, count, width)
        return self.head(h + self.o(a))


def test_heads_split_after_a_modulation_broadcast_over_positions_derive_the_per_token_rules():
    """The broadcast records the executed (batch, positions, features) layout, whose features the head split regroups
    in place: the rules of the same modulation fed per position (no broadcast, no recorded layout)."""
    layouts = {"x": "BTF", "cond": "BF"}
    assert _rules(Modulated, lambda m: (torch.randn(2, 4, 3), torch.randn(2, 6)), layouts) == \
        _rules(lambda w: Modulated(w, True), lambda m: (torch.randn(2, 4, 3), torch.randn(2, 4, 6)),
               layouts | {"cond": "BTF"})


def test_liveness_executes_a_position_free_input_broadcast_over_positions():
    """``cond`` is executed on (batch, features) alone: laid out with a position axis of its own extent, the broadcast
    over the traced positions would not execute and nothing would be checked."""
    traced = trace(Modulated, lambda m: (torch.randn(2, 4, 3), torch.randn(2, 6)), (8, 16), {"x": "BTF", "cond": "BF"})
    assert [f.kind for f in lint(traced) if f.kind in ("unchecked", "dead")] == []


class Joint(nn.Module):
    """MMDiT's last joint attention: two modulated streams with their own q / k / v attended as one sequence, the image
    tokens read out; the heads split per stream before the concatenation (``heads_first``) or once after it."""

    def __init__(self, width, heads_first):
        super().__init__()
        self.heads_first = heads_first
        self.embed = nn.ModuleList(nn.Linear(features, width, bias=False) for features in (3, 5))
        self.cond = nn.Linear(6, 4 * width)
        self.q, self.k, self.v = (nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(2))
                                  for _ in range(3))
        self.o = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, image, text, cond):
        streams = [embed(x) for embed, x in zip(self.embed, (image, text))]
        b, count, width = streams[0].shape
        modulation = self.cond(cond).chunk(4, dim=1)
        ys = [F.layer_norm(x, (width,)) * (1 + modulation[2 * i][:, None]) + modulation[2 * i + 1][:, None]
              for i, x in enumerate(streams)]
        split = lambda t: t.view(b, -1, 2, width // 2).transpose(1, 2)  # noqa: E731
        if self.heads_first:
            q, k, v = (torch.cat([split(m(y)) for m, y in zip(maps, ys)], dim=2) for maps in (self.q, self.k, self.v))
        else:
            q, k, v = (split(torch.cat([m(y) for m, y in zip(maps, ys)], dim=1)) for maps in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, -1, width)
        return self.head(streams[0] + self.o(a[:, :count]))


def test_joint_attention_over_streams_concatenated_per_head_derives_the_one_sequence_rules():
    example = lambda m: (torch.randn(2, 4, 3), torch.randn(2, 3, 5), torch.randn(2, 6))  # noqa: E731
    layouts = {"image": "BTF", "text": "BTF", "cond": "BF"}
    assert _rules(lambda w: Joint(w, True), example, layouts) == _rules(lambda w: Joint(w, False), example, layouts)


class Unpatchify(nn.Module):
    """A DiT's output: each token's features unfolded into its 2 x 2 patch of 3 channels (``spelling``: how the shape
    is passed), or (``tokens``) left as the token features."""

    def __init__(self, width, spelling):
        super().__init__()
        self.spelling = spelling
        self.patch = nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.fc = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 12, bias=False)

    def forward(self, x):
        b, _, height, width = x.shape
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        y = self.out(tokens + self.fc(F.gelu(tokens)))
        if self.spelling == "tokens":
            return y
        shape = (b, height // 2, width // 2, 2, 2, 3)
        if self.spelling == "keyword":
            return y.view(size=shape).permute(0, 5, 1, 3, 2, 4).reshape(shape=(b, 3, height, width))
        return y.reshape(*shape).permute(0, 5, 1, 3, 2, 4).reshape(b, 3, height, width)


@pytest.mark.parametrize("spelling", ["keyword", "positional"])
def test_features_unfolded_into_positions_derive_the_token_output_rules(spelling):
    """The permutation moves the channels in front of the patch axes (a new feature order) and the reshape merges each
    patch axis into its grid axis: the same entries, at the runtime grid of other image sizes too."""
    from tests.test_frontend_reach import _check_at
    traced = trace(lambda w: Unpatchify(w, spelling), IMAGES, (8, 16), {"x": "BCHW"})
    assert _rules(lambda w: Unpatchify(w, spelling), IMAGES, {"x": "BCHW"}) == \
        _rules(lambda w: Unpatchify(w, "tokens"), IMAGES, {"x": "BCHW"})
    for size in (10, 12):
        _check_at(Unpatchify(8, spelling), (torch.randn(2, 3, size, size),), traced)


class FeaturePermute(nn.Module):
    """An NHWC map whose features, split as (2, C / 2), are permuted (``across``: the 2-axis in front of the positions;
    ``swap``: the two feature axes swapped) and then summed over the 2-axis (``sum``) or gated and permuted back
    (``back``); ``plain`` spells each without the permutation."""

    def __init__(self, width, mode, spelling):
        super().__init__()
        self.mode, self.spelling = mode, spelling
        self.patch = nn.Conv2d(3, width, 2, stride=2, bias=False)
        self.fc = nn.Linear(width // 2 if mode == "sum" else width, width, bias=False)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        h = self.patch(x).permute(0, 2, 3, 1)
        b, hh, ww, c = h.shape
        split = h.reshape(b, hh, ww, 2, c // 2)
        order, axis = {"across": ((0, 3, 1, 2, 4), 1), "swap": ((0, 1, 2, 4, 3), 4), "plain": (None, 3)}[self.spelling]
        moved = split if order is None else split.permute(*order)
        if self.mode == "sum":
            h = moved.sum(axis)
        else:
            gated = F.gelu(moved) * moved
            h = (gated if order is None else gated.permute(*(order.index(k) for k in range(5)))).reshape(b, hh, ww, c)
        return self.head(self.fc(h).mean((1, 2)))


@pytest.mark.parametrize("mode", ["sum", "back"])
@pytest.mark.parametrize("spelling", ["across", "swap"])
def test_feature_axes_permuted_in_a_physical_layout_derive_the_unpermuted_rules(mode, spelling):
    """A feature axis moved across the positions, or two unequal feature axes swapped, executes the model's entries
    (the graph check, at other image sizes too) and derives the rules of the same map without the permutation."""
    from tests.test_frontend_reach import _check_at
    traced = trace(lambda w: FeaturePermute(w, mode, spelling), IMAGES, (8, 16), {"x": "BCHW"})
    assert _rules(lambda w: FeaturePermute(w, mode, spelling), IMAGES, {"x": "BCHW"}) == \
        _rules(lambda w: FeaturePermute(w, mode, "plain"), IMAGES, {"x": "BCHW"})
    for size in (10, 12):
        _check_at(FeaturePermute(8, mode, spelling), (torch.randn(2, 3, size, size),), traced)


class Pairwise(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Conv1d(6, 3, 2, padding=1, bias=False)
        self.key = nn.Linear(6, 3, bias=False)
        self.left = nn.Linear(6, width, bias=False)
        self.right = nn.Linear(6, width, bias=False)
        self.values = nn.Linear(6, 2 * width, bias=False)
        self.readout = nn.Linear(2 * width, 3, bias=False)

    def forward(self, x):
        grid = self.left(x)[:, :, None, :] - self.right(x)[:, None, :, :]
        query = self.query(x.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2)
        weights = grid * (query @ self.key(x).transpose(1, 2))[..., None]
        values = self.values(x).reshape(x.shape[0], x.shape[1], -1, 2)
        return self.readout(torch.einsum("bijc,bjcd->bicd", weights, values).flatten(2))


def test_pairwise_permutations_link_the_copied_feature_through_recorded_layouts():
    from tensor_engine.assumptions import Assumptions, GradientScale
    from tensor_engine.primitives import of
    from tensor_engine.provenance import copy_sums

    graph = trace(Pairwise, lambda m: (torch.randn(2, 5, 6),), (8, 16), {"x": "BTF"}).graph
    attend, = (op for op in graph.ops if op.kind == "attend")
    restore = attend.inputs[0].producer
    move = restore.inputs[0].producer
    weights = move.inputs[0]
    for op in (move, restore):
        assert of(op).axis_links(op) == [[("out", 0), ("in", 0, 0)]]
    batch, query, key, feature = weights.placement
    assert batch == "batch" and query != key and (feature,) == weights.dims
    assert move.output.placement == (batch, feature, query, key)
    assert restore.output.placement == weights.placement
    copies, = copy_sums(graph)
    assert copies.over == weights.dims and not copies.identical and copies.bound is None
    expanded = graph.tensors[copies.site]
    source, = expanded.producer.inputs
    init = derive_for(graph, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert init.grad[source.name] == init.grad[expanded.name] + copies.count * Fraction(1, 2)


def test_copies_of_an_unrecorded_layout_sum_in_the_derived_gradient():
    """An expand of a tensor no layout is recorded for: `copy_sums` finds its copies and `derive_for` reads their sum
    at init (the copies' count over two on top of the output's gradient)."""
    from tensor_engine import ADAM, Graph, derive_for
    from tensor_engine.assumptions import Assumptions, GradientScale
    from tensor_engine.provenance import copy_sums

    graph = Graph()
    width, copies = graph.dim("width", width=1), graph.dim("copies", width=1)
    graph.input("x", graph.dim("feats"), encoding="dense").layout = None
    h = graph.linear(graph.tensors["x"], width, "W")
    expanded = graph.expand(h, (copies, width), "spread", new=(0,))
    graph.loss(graph.linear(expanded, graph.dim("out"), "R"))
    assert all(t.physical_layout is None for t in graph.tensors.values())
    sums, = copy_sums(graph)
    assert sums.over == (copies,) and not sums.identical and sums.bound is None
    init = derive_for(graph, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert init.grad[h.name] == init.grad[expanded.name] + sums.count * Fraction(1, 2)


def test_permutations_of_an_unrecorded_layout_link_the_feature_by_placement():
    """Without a recorded layout (an input of placement only), a permutation moving the feature across two position
    axes, and its inverse, link the feature's axis from the placement alone."""
    from tensor_engine import Graph
    from tensor_engine.primitives import of

    graph = Graph()
    feature = graph.dim("feature", width=1)
    weights = graph.input("weights", (feature,))
    weights.layout = None
    weights.placement = ("batch", object(), object(), feature)
    move = graph.reshape(weights, weights.dims, "move", order=(0, 3, 1, 2)).producer
    restore = graph.reshape(move.output, weights.dims, "restore", order=(0, 2, 3, 1)).producer
    for op in (move, restore):
        assert op.inputs[0].physical_layout is op.output.physical_layout is None
        assert of(op).axis_links(op) == [[("out", 0), ("in", 0, 0)]]
    assert restore.output.placement == weights.placement


def test_permutation_links_occurrences_of_a_repeated_feature_by_placement():
    from tensor_engine import Graph
    from tensor_engine.primitives import of

    graph = Graph()
    feature = graph.dim("feature", width=1)
    source = graph.input("source", (feature, feature))
    source.layout = None
    source.placement = ("batch", feature, object(), feature)
    move = graph.reshape(source, source.dims, "move", order=iter((0, 3, 1, 2))).producer
    assert move.output.placement == ("batch", feature, feature, source.placement[2])
    assert of(move).axis_links(move) == [[("out", 0), ("in", 0, 1)], [("out", 1), ("in", 0, 0)]]


def test_permutation_refuses_a_placement_of_the_wrong_rank():
    from tensor_engine import Graph
    from tensor_engine.errors import UnlinkedAxes
    from tensor_engine.primitives import of

    graph = Graph()
    feature = graph.dim("feature", width=1)
    source = graph.input("source", feature)
    source.layout = None
    source.placement = ("batch", object(), object(), feature)
    # This order would fit the canonical fallback, but contradicts the recorded placement.
    move = graph.reshape(source, (feature,), "move", order=(0, 2, 1)).producer
    assert move.output.placement is None
    with pytest.raises(UnlinkedAxes, match="does not permute"):
        of(move).axis_links(move)


def test_a_positions_concat_of_channels_first_parts_joins_their_position_axis():
    """A conv's output is placed channels-first, as torch's conv1d returns (N, C, L): a positions concat of two joins L
    (axis 1 holds the channels), so the term binds every feature slot and executes as the torch concat along L."""
    from tensor_engine import Graph
    from tensor_engine.defn import reads, run, term
    from tensor_engine.primitives import of
    g = Graph()
    x, n, kernel = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("kernel")
    parts = [g.conv(x, n, kernel, f"C{i}") for i in range(2)]
    op = g.concat(parts, (n,), "cat", along="positions").producer
    defn = of(op).defn(op)
    assert defn.out.ix.out.sort == term.POSITION
    assert reads.axis_links(op, defn)
    xs = [F.conv1d(torch.randn(2, 3, 6), torch.randn(5, 3, k)) for k in (2, 3)]
    assert torch.equal(defn.executes_as(xs, None, None), torch.cat(xs, dim=-1))
    assert torch.equal(run.interpret(defn, op, xs, None, None), torch.cat(xs, dim=-1))
