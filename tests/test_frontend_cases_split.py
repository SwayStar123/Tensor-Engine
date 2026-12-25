"""Feature splits of tensors in a recorded physical layout (`tests/frontend_cases_split.py`) trace to the rules of the
equivalent form the frontend already traced, or are refused by their reason."""
import pytest

from tensor_engine import ADAM, derive_for, trace
from tensor_engine.errors import FrontendError
from tests.cached import cache
from tests.frontend_cases_split import (DIT_LAYOUTS, AttentionStack, ConvAttention, DiTBlock, HeadsAfterConv,
                                        LegacyQKVAttention, Unpatchify, conv_example, dit_example, heads_example,
                                        image_example, timm_name)
from tests.test_frontend_cases import rendered

WIDTH = {"width": (32, 64)}


def derived(build, example, layouts):
    return derive_for(trace(build, example, None, layouts, axes=WIDTH).graph, ADAM)


@cache
def dit(modulate, attention):
    rules, factors = rendered(derived(lambda width: DiTBlock(width, modulate, attention), dit_example, DIT_LAYOUTS),
                              timm_name)
    return rules, factors


@pytest.mark.parametrize("modulate", ["index_none", "view", "one_plus_first"])
def test_adaln_modulation_spellings_before_a_head_split_trace_alike(modulate):
    assert dit(modulate, "reshape") == dit("unsqueeze", "reshape")


def test_a_view_head_split_after_adaln_modulation_traces_as_the_reshape():
    assert dit("unsqueeze", "view") == dit("unsqueeze", "reshape")


@pytest.mark.parametrize("modulate", ["unsqueeze", "none"])
def test_a_hand_split_fused_qkv_derives_multihead_attentions_rules(modulate):
    """timm's fused qkv (one weight, one bias, then the same output projection and loss) against
    `nn.MultiheadAttention`'s packed in_proj, one use per slice: every coefficient (Adam eps at the smallest slice's
    gradient among them) and factor agree."""
    assert dit(modulate, "reshape") == dit(modulate, "mha")


def stack(attention):
    traced = trace(lambda width, depth: AttentionStack(width, depth, attention), image_example, None, {"x": "BCHW"},
                   axes=WIDTH | {"depth": (1, 2)})
    return rendered(derive_for(traced.graph, ADAM), timm_name)


def test_a_stacks_multihead_attention_reading_the_stream_derives_the_hand_split_rules():
    """Inside a stack, with the stream itself as query, key and value: every coefficient of every parameter (the
    packed projection's and the output projection's among them) and every factor agree."""
    rules, factors = stack("mha")
    assert {"blocks.0.attn.qkv.weight", "blocks.0.attn.proj.weight"} <= rules.keys()
    assert (rules, factors) == stack("reshape")


def test_heads_split_after_an_unfold_conv_trace_as_per_channel_copies():
    """Mamba-2's per-head dt on (heads, head_dim) against dt copied to each head's channels (`repeat_interleave`)."""
    def rules(form):
        return rendered(derived(lambda width: HeadsAfterConv(width, form), heads_example, {"u": "BTF"}))
    assert rules("split") == rules("repeat")


@pytest.mark.parametrize("fused", [False, True])
def test_heads_split_in_conv_layout_trace_as_heads_split_in_token_layout(fused):
    """The same 1x1 Conv1d q / k / v (three convs, or one fused qkv conv split per head), heads split on (batch,
    channels, positions) or after a transpose to tokens."""
    def rules(layout):
        return rendered(derived(lambda width: ConvAttention(width, layout, fused), conv_example, {"x": "BCHW"}))
    assert rules("conv") == rules("tokens")


def test_heads_merged_into_the_batch_are_refused_naming_the_mixed_axes():
    # the batch folded into features is refused at the reshape (8ff56cb), before the physical layout's regroup check
    with pytest.raises(FrontendError, match=r"reshape_1: flattening into features a batch axis .*: it regroups the axes "
                                            r"\['batch 2', 'feat 96'\] into axes of sizes \[4, 48\]"):
        trace(LegacyQKVAttention, conv_example, None, {"x": "BCHW"}, axes=WIDTH)


@cache
def unpatchified(form):
    return rendered(derived(lambda width: Unpatchify(width, form), image_example, {"x": "BCHW"}))


@pytest.mark.parametrize("form", ["einsum", "permute", "pixel_shuffle", "pixel_shuffle_keyword", "fold"])
def test_an_unpatchified_output_traces_as_the_per_patch_output(form):
    """Each patch's features moved to its image positions: the loss reads the same entries as the per-patch output."""
    assert unpatchified(form) == unpatchified("per_patch")


@pytest.mark.parametrize("form, name", [("pixel_shuffle_computed", "pixel_shuffle"), ("fold_computed", "fold")])
def test_a_depth_to_space_with_a_computed_factor_is_refused(form, name):
    with pytest.raises(FrontendError, match=f"{name} with a computed factor or kernel size"):
        trace(lambda width: Unpatchify(width, form), image_example, None, {"x": "BCHW"}, axes=WIDTH)


@pytest.mark.parametrize("form, refusal", [
    ("literal", r"reshape regroups a runtime position axis \(traced sizes \[16\] into \[4, 4\]\) into extents it does "
                r"not read from the runtime extents"),
    # DiT's grid side int(N ** 0.5): Dynamo's guard 2 * side != N // side, false at N = 8 below the traced extents, is
    # proved above them; the reshape's sizes are not read from the runtime extents
    ("dit", r"reshape regroups a runtime position axis \(traced sizes \[16\] into \[4, 4\]\) into extents it does not "
            r"read from the runtime extents \(literal sizes, or an expression other than products and floor quotients of "
            r"tensor sizes, e\.g\. int\(T \*\* 0\.5\)\)"),
])
def test_an_unpatchify_grid_not_read_from_the_runtime_extents_is_refused(form, refusal):
    with pytest.raises(FrontendError, match=refusal):
        trace(lambda width: Unpatchify(width, form), image_example, None, {"x": "BCHW"}, axes=WIDTH)
