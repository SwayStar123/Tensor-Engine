"""Constructs on a recorded physical layout, or with a shape read as an argument, trace to the rules of the equivalent
form the frontend already traced (`tests/frontend_cases_layout.py`), or are refused with their reason."""
import re

import pytest
import torch

from tensor_engine import ADAM, core, derive_for, trace
from tensor_engine.errors import FrontendError
from tensor_engine.graph import exact_count
from tensor_engine.objectives import MSE
from tests.cached import cache
from tests.frontend_cases_layout import (AXES, FILM_LAYOUTS, LENGTH, LOWER, LOWEST, ChannelsFirstNorm, ConvGLU, FiLM,
                                         FixedScores, FusedHeads, MaskedAttention, MessagePassing, PixelAttention,
                                         SegmentSum, ShapeReadNorm, attention_example, film_example, image_example,
                                         nodes_example, sequence_example, signal_example, tied_scores_example,
                                         tokens_example)
from tests.test_frontend_cases import rendered

CASES = {
    "film": (FiLM, film_example, FILM_LAYOUTS, None),
    "norm": (ChannelsFirstNorm, image_example, {"x": "BCHW"}, None),
    "messages": (MessagePassing, nodes_example, {"x": "TF"}, None),
    "attention": (PixelAttention, image_example, {"x": "BCHW"}, None),
    "shape_read": (ShapeReadNorm, tokens_example, {"x": "BTF"}, MSE),   # width-wide outputs: their objective declared
    "masked": (MaskedAttention, attention_example, {"x": "BTF"}, MSE),
    "heads": (FusedHeads, signal_example, {"x": "BCT"}, None),
}


@cache
def derived(case, form, kind=None):
    module, example, layouts, objective = CASES[case]
    options = {} if kind is None else {"kind": kind}
    return derive_for(trace(lambda width: module(width, form, **options), example, None, layouts, axes=AXES,
                            objective=objective).graph, ADAM)


@pytest.mark.parametrize("form", ["chunk_after_unsqueeze", "scalar_add"])
def test_film_on_an_unsqueezed_embedding_is_the_film_unsqueezed_after(form):
    """A feature chunk and a scalar add on the (B, 2C, 1, 1) / (B, C, 1, 1) embedding act on its entries wherever its
    layout puts them."""
    assert rendered(derived("film", form)) == rendered(derived("film", "conceded"))


def test_a_feature_chunk_over_several_position_axes_is_refused_by_its_reason():
    with pytest.raises(FrontendError, match=r"chunk of the features of a tensor with 2 position axes in a recorded "
                                            r"physical layout \['batch', 'feat', 'pos', 'pos'\] is not executed"):
        trace(ConvGLU, image_example, None, {"x": "BCHW"}, axes=AXES)


@pytest.mark.parametrize("form,kind", [("mean", "layer"), ("var", "layer"), ("manual", "rms")])
def test_a_hand_written_channels_first_norm_is_the_norm_of_the_channels_moved_last(form, kind):
    assert rendered(derived("norm", form, kind)) == rendered(derived("norm", "permute", kind))


def test_index_select_at_a_fixed_table_is_indexing_by_it():
    assert rendered(derived("messages", "index_select")) == rendered(derived("messages", "getitem"))


def test_ddpm_conv1d_attention_on_the_channel_layout_is_the_token_attention():
    """1x1 Conv1d projections on (B, C, T), the einsum output read by proj_out in that layout (the graph check once fed
    it (B, T, C)), derive the token form's rules: a (C, C, 1) kernel is a (C, C) matrix."""
    assert rendered(derived("attention", "conv1d")) == rendered(derived("attention", "tokens"))


class FixedGrid(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("indices", torch.arange(6))
        self.conv = torch.nn.Conv2d(3, width, 1)
        self.shift = torch.nn.Linear(4, width)

    def forward(self, x, cond):
        grid = x[:, self.indices, :].transpose(1, 2).reshape(x.shape[0], 3, 2, 3)
        return self.conv(grid) + self.shift(cond)[:, :, None, None]


def _fixed_grid():
    return trace(FixedGrid, lambda _: (torch.randn(2, 8, 3), torch.randn(2, 4)), (4, 8),
                 {"x": "BTF", "cond": "BF"}, objective=MSE)


def test_literal_grid_survives_convolution_for_the_broadcast():
    grid = _fixed_grid().graph.loss_inputs[0]
    assert tuple(map(exact_count, grid.physical_layout[2:])) == (2, 3)


def test_literal_grid_without_core_keeps_the_unknown_broadcast(monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(FrontendError, match=r"the axes of operand conv\.bias are unknown"):
        _fixed_grid()


def test_unflatten_of_the_fused_channels_of_a_conv_layout_is_their_reshape():
    assert rendered(derived("heads", "unflatten")) == rendered(derived("heads", "reshape"))


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_a_norm_shape_read_from_the_input_is_the_norm_module(kind):
    assert rendered(derived("shape_read", "shape", kind)) == rendered(derived("shape_read", "module", kind))


@pytest.mark.parametrize("kind", ["causal", "window"])
@pytest.mark.parametrize("form", ["masked_fill", "where", "lowest", "lowest_where"])
def test_a_fixed_mask_filled_into_the_scores_is_sdpas_mask(form, kind):
    """The dtype's lowest value fills as -inf does wherever a row keeps a visible key (exp underflows to 0)."""
    assert rendered(derived("masked", form, kind)) == rendered(derived("masked", "sdpa", kind))


def test_sdpas_causal_flag_matches_a_visible_lower_triangle():
    assert rendered(derived("masked", "is_causal")) == rendered(derived("masked", "sdpa", "causal"))


@pytest.mark.parametrize("form", ["masked_fill", "where", "lowest", "lowest_where", "sdpa"])
def test_a_mask_leaving_a_query_no_key_is_refused_whatever_its_fill(form):
    """A row filled entirely with -inf softmaxes to NaN, one filled with the lowest value to uniform weights: the
    refusal keeps the finite fill exact."""
    with pytest.raises(FrontendError, match="attention mask leaves query row 0 with no visible source key"):
        derived("masked", form, "first_row_masked")


@pytest.mark.parametrize("example", [
    pytest.param(lambda model: (torch.randn(2, LENGTH, 8),), id="generic"),
    pytest.param(tied_scores_example, id="visible_score_at_lowest", marks=pytest.mark.xfail(
        strict=True, raises=FrontendError,
        reason="owner: frontend lead. A visible score equal to the dtype's lowest value ties with the finite fill in "
               "native softmax (equal mass on the hidden keys); the engine gives hidden keys zero mass"))])
def test_a_finite_fill_matches_native_softmax_at_a_visible_score_equal_to_it(example):
    """The traced graph reproduces the module's output (the trace's own check) at generic scores and, where a row's
    visible scores all equal the fill, at native's uniform weights over visible and hidden keys."""
    try:
        trace(FixedScores, example, None, {"x": "BTF"}, axes=AXES)
    except FrontendError as exc:
        assert "graph check output differs" in str(exc), exc
        raise


@pytest.mark.parametrize("form, reason", [
    ("large_negative", re.escape("read only by softmaxes over their last (key) axis (fills [-1000000000.0]")),
    ("masked_fill_", "masked_fill_ at masked_fill_ lowered to Core ATen reads _tensor_constant0, a fixed table")])
def test_a_finite_or_in_place_score_fill_is_refused(form, reason):
    with pytest.raises(FrontendError, match=reason):
        derived("masked", form, "causal")


@pytest.mark.parametrize("by_batch", [False, True])
def test_masked_exp_refuses_even_a_table_that_only_looks_causal_at_the_traced_batch(by_batch):
    """The batch-dependent mask hides the upper triangle at batch 2 and nothing at batch 4."""
    model = SegmentSum(32, by_batch=by_batch)
    u, = sequence_example(model)
    assert torch.equal(~model.hidden(u), LOWER)
    assert torch.equal(~model.hidden(u.repeat(2, 1, 1)), torch.ones_like(LOWER) if by_batch else LOWER)
    with pytest.raises(FrontendError, match=r"unnormalized masked exp is unsupported .*fills \[-inf\].*"
                                            r"for normalized attention .*is_causal=True or a fixed causal "
                                            r"or causal-window attn_mask \(True means visible\)"):
        trace(lambda width: SegmentSum(width, by_batch=by_batch), sequence_example, None, {"u": "BTF"}, axes=AXES)


@pytest.mark.parametrize("fill", [-1.0, LOWEST])
def test_a_finite_fill_read_by_exp_is_refused_without_suggesting_a_replacement(fill):
    reason = f"unnormalized masked exp is unsupported (fills [{fill}])"
    with pytest.raises(FrontendError, match=re.escape(reason) + "$"):
        trace(lambda width: SegmentSum(width, fill=fill), sequence_example, None, {"u": "BTF"}, axes=AXES)


def test_exp_with_an_input_mask_is_refused():
    class Masked(torch.nn.Module):
        def forward(self, h, mask):
            return h.masked_fill(mask, -torch.inf).exp()

    with pytest.raises(FrontendError, match="unnormalized masked exp is unsupported"):
        trace(lambda width: Masked(), lambda _: (torch.ones(1, 2), torch.tensor([[False, True]])), None,
              {"h": "BF", "mask": "BF"}, axes=AXES)
