"""The architecture-lint demo (`experiments/lint_demo.py`) on real Hugging Face / timm / diffusers models: the README's
claims, pinned at the versions of `requirements-corpus.txt`. Each model's lint findings (kind, parameters), or the exact
`FrontendError` the frontend rejects it with."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import pytest

from experiments.lint_demo import traced
from tensor_engine import lint
from tensor_engine.frontend import FrontendError
from tests.test_community_model_corpus import require_pinned

pytestmark = pytest.mark.usefixtures("one_thread")

K_BIAS = "model.vit.layers.0.attention.k_proj.bias"
ROUTER = ("router_probs: softmax over a feature axis (e.g. router scores over experts) is not supported; top-k routing "
          "traces through the route primitive")

LLAMA, LLAMA_LAYER = "model.model.", "model.model.layers.0."
LLAMA_GAUGES = [
    ("gauge", ("model.lm_head.weight", "model.model.norm.weight")),         # final RMSNorm gain against the head
    ("gauge", (LLAMA + "embed_tokens.weight", *(LLAMA_LAYER + p + ".weight" for p in (
        "input_layernorm", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "post_attention_layernorm",
        "self_attn.k_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.v_proj"))))]
VIT, VIT_LAYER = "model.vit.", "model.vit.layers.0."
VIT_GAUGES = [
    ("gauge", ("model.classifier.weight", VIT + "layernorm.bias", VIT + "layernorm.weight")),
    ("gauge", tuple(sorted((VIT + "embeddings.cls_token", VIT + "embeddings.position_embeddings",
                            *(VIT + "embeddings.patch_embeddings.projection." + s for s in ("bias", "weight")),
                            VIT_LAYER + "attention.k_proj.weight",
                            *(VIT_LAYER + p + s for s in ("bias", "weight") for p in (
                                "attention.o_proj.", "attention.q_proj.", "attention.v_proj.", "layernorm_before.",
                                "mlp.fc2.")))))),
    ("gauge", (VIT_LAYER + "layernorm_after.bias", VIT_LAYER + "layernorm_after.weight", VIT_LAYER + "mlp.fc1.weight"))]
TIMM_GAUGES = [
    ("gauge", ("model.blocks.0.attn.proj.bias", "model.blocks.0.attn.proj.weight", "model.blocks.0.mlp.fc2.bias",
               "model.blocks.0.mlp.fc2.weight", "model.cls_token", "model.patch_embed.proj.bias",
               "model.patch_embed.proj.weight", "model.pos_embed")),
    ("gauge", ("model.blocks.0.attn.qkv.weight", "model.blocks.0.norm1.bias", "model.blocks.0.norm1.weight")),
    ("gauge", ("model.blocks.0.mlp.fc1.weight", "model.blocks.0.norm2.bias", "model.blocks.0.norm2.weight")),
    ("gauge", ("model.head.weight", "model.norm.bias", "model.norm.weight"))]
EXPECTED = {
    "hf_llama": LLAMA_GAUGES,
    "hf_vit": [("dead", (K_BIAS,)), *VIT_GAUGES],
    "hf_vit_fixed_heads": [("dead", (K_BIAS,)), ("vanishing", (K_BIAS, "model.vit.layers.0.attention.q_proj.bias")),
                           *VIT_GAUGES],
    "timm_vit": TIMM_GAUGES,
    "timm_vit_fixed_heads": TIMM_GAUGES,
    "hf_mixtral": ROUTER,
    "hf_qwen3_moe": ROUTER,
    "hf_olmoe": ROUTER,
    "hf_deepseek_v3": ("k_rot_2: copies along axis 1 are ambiguous (positions or features?); copy along a size-1 axis "
                       "placed after the position axes, among the features"),
    "hf_glm4_moe": "unsupported op 'type' at type_1",
    "sd3_cropped_table": ("spatial_pos_embed_1: selecting from a fixed table with a selector computed from a runtime "
                          "extent needs executable selector expressions"),
    "sd3_sincos_table": "add: fixed table shape differs between builds [(1, 16, 8), (1, 16, 16)]; scalable tables are "
                        "not supported",
}
PACKAGES = {"hf": "transformers", "timm": "timm", "sd3": "diffusers"}


@pytest.mark.slow
@pytest.mark.parametrize("name", EXPECTED)
def test_lint_demo(name):
    require_pinned(PACKAGES[name.split("_")[0]])
    expected = EXPECTED[name]
    if isinstance(expected, str):
        with pytest.raises(FrontendError) as error:
            traced(name)
        assert str(error.value) == expected
        return
    assert [(f.kind, f.params) for f in lint(traced(name))] == expected
