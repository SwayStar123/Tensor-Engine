"""`lint` over small CPU traces of real Hugging Face / diffusers / timm models (the README's demo).

    python -m experiments.lint_demo [case ...]

Prints every finding per case, or the exact `FrontendError` of a model the frontend rejects.
"""
import functools
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import sys
import time
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import TrainingScale, lint, trace
from tensor_engine.frontend import FrontendError
from tensor_engine.objectives import CROSS_ENTROPY

WIDTHS = (8, 16)
DEPTH = {"widths": None, "axes": {"width": WIDTHS, "depth": (1, 2)}}   # a depth axis found by building


def growing(width: int) -> int:
    return width // 4       # heads of width 4 (a fixed head dim)


def fixed(width: int) -> int:
    return 2                # 2 heads of width / 2


class Logits(nn.Module):
    """The first output of a model called with ``return_dict=False`` (its logits), on named inputs for the layouts."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(tokens, return_dict=False)[0]


# one per input kind: `trace` keys the input layouts by forward's argument names
class Classes(Logits):
    def forward(self, image):
        return self.model(image, return_dict=False)[0]


class Image(Logits):
    def forward(self, image):
        return self.model(image)


class Velocity(Logits):
    def forward(self, latent, context, pooled, timestep):
        return self.model(latent, context, pooled, timestep, return_dict=False)[0]


@dataclass(frozen=True)
class Case:
    build: Callable[..., nn.Module]
    example: Callable[[nn.Module], tuple]
    layouts: dict[str, str]
    options: dict                   # `trace` keyword arguments
    lint: dict = field(default_factory=dict)    # `lint` keyword arguments


def causal_lm(config_name: str, load: dict | None = None, kv_groups: int = 2,
              **options) -> Callable[..., nn.Module]:
    """A ``transformers`` causal LM of width ``width`` with 4-wide heads in groups of ``kv_groups`` and an untied head
    (``options``: more config fields; ``load``: `from_config` keyword arguments)."""
    def build(width: int, depth: int = 1) -> nn.Module:
        import transformers
        heads = width // 4
        config = getattr(transformers, config_name)(
            vocab_size=32, hidden_size=width, intermediate_size=2 * width, num_hidden_layers=depth,
            num_attention_heads=heads, num_key_value_heads=max(1, heads // kv_groups), head_dim=4,
            max_position_embeddings=8, attention_dropout=0.0, tie_word_embeddings=False, **options)
        return Logits(transformers.AutoModelForCausalLM.from_config(config, **(load or {})))
    return build


def moe_experts(config_name: str, count: str = "num_experts", **options) -> Callable[..., nn.Module]:
    """A `causal_lm` MoE with ``experts`` routed experts (config field ``count``), 2 per token (transformers'
    ``batched_mm`` dispatch)."""
    def build(width: int, experts: int) -> nn.Module:
        return causal_lm(config_name, BATCHED, num_experts_per_tok=2, **{count: experts}, **options)(width)
    return build


def hf_gpt2(width: int, depth: int = 1) -> nn.Module:
    import transformers
    return Logits(transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=32, n_positions=8, n_embd=width, n_layer=depth, n_head=growing(width),
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)))


def hf_vit(heads: Callable[[int], int]) -> Callable[..., nn.Module]:
    """A ViT classifier of 4x4 patches on 8x8 images with ``heads(width)`` heads."""
    def build(width: int, depth: int = 1) -> nn.Module:
        import transformers
        return Classes(transformers.ViTForImageClassification(transformers.ViTConfig(
            image_size=8, patch_size=4, hidden_size=width, num_hidden_layers=depth, num_attention_heads=heads(width),
            intermediate_size=2 * width, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, num_labels=3)))
    return build


def timm_vit(heads: Callable[[int], int], eps: Callable[[int], float] | None = None,
             **options) -> Callable[..., nn.Module]:
    """A timm ViT with ``heads(width)`` heads (LayerNorm eps ``eps(width)``, timm's 1e-6 if None; ``options``: more
    `VisionTransformer` fields, e.g. the init)."""
    def build(width: int, depth: int = 1) -> nn.Module:
        from timm.models.vision_transformer import VisionTransformer
        norm = {} if eps is None else {"norm_layer": functools.partial(nn.LayerNorm, eps=eps(width))}
        return Image(VisionTransformer(img_size=8, patch_size=4, embed_dim=width, depth=depth, num_heads=heads(width),
                                       mlp_ratio=2, num_classes=3, **norm, **options))
    return build


def timm_convnext(width: int, depth: int = 1) -> nn.Module:
    """A 4-stage ConvNeXt (4x4 patch stem) of widths ``width`` .. 8 ``width``: a non-LLM CNN."""
    from timm.models.convnext import ConvNeXt
    return Image(ConvNeXt(in_chans=3, num_classes=3, depths=(1, 1, 1, 1), dims=tuple(width * 2 ** i for i in range(4)),
                          drop_path_rate=0.0))


def sd3_mmdit(pos_embed_max_size: int | None) -> Callable[..., nn.Module]:
    def build(width: int, depth: int = 1) -> nn.Module:
        import diffusers
        return Velocity(diffusers.SD3Transformer2DModel(
            sample_size=8, patch_size=2, in_channels=4, num_layers=depth, attention_head_dim=width // 2,
            num_attention_heads=2, joint_attention_dim=8, caption_projection_dim=width, pooled_projection_dim=8,
            out_channels=4, pos_embed_max_size=pos_embed_max_size))
    return build


def large_image_batch(_model) -> tuple:
    return (torch.randn(2, 3, 128, 128),)       # the last stage's 4x4 map: no 7x7 depthwise tap is dead by padding


def token_batch(_model) -> tuple:
    return (torch.randint(0, 32, (2, 8)),)


def image_batch(_model) -> tuple:
    return (torch.randn(2, 3, 8, 8),)


def latent_batch(_model) -> tuple:
    return torch.randn(2, 4, 8, 8), torch.randn(2, 3, 8), torch.randn(2, 8), torch.tensor([1.0, 2.0])


def stack(path: str) -> dict:
    return {"widths": WIDTHS, "stacks": {path: "depth"}}     # one block per build


LM, PIXELS = {"tokens": "BT"}, {"image": "BCHW"}
MMDIT = {"latent": "BCHW", "context": "BTF", "pooled": "BF", "timestep": "B"}
LM_LOSS = {"objective": CROSS_ENTROPY}      # a causal LM's next-token loss (`trace(objective=)`)
DECODER, ENCODER = {**stack("model.model.layers"), **LM_LOSS}, stack("model.vit.layers")
BATCHED = {"experts_implementation": "batched_mm"}                     # experts without a data-dependent loop
# the routed experts grow along their own axis, k = 2 fixed: the exposure k / N vanishes
EXPERTS = {"widths": None, "axes": {"width": WIDTHS, "experts": (4, 8)}, "stacks": {"model.model.layers": "depth"},
           **LM_LOSS}
# DeepSeek-V3's router (GLM-4-MoE's too): sigmoid scores selected with a zero bias in one group, beside a shared expert
SIGMOID_ROUTED = {"n_group": 1, "topk_group": 1, "moe_intermediate_size": 8, "first_k_dense_replace": 0,
                  "n_shared_experts": 1}
GLM4_MOE = {**SIGMOID_ROUTED, "partial_rotary_factor": 0.5}

# gamma_D is the user's to assert: None leaves the duration factors undetermined and invents nothing
TRAINED = dict(training=TrainingScale.noise_dominated("experts", duration_exponent=None))

CASES = {
    "hf_llama": Case(causal_lm("LlamaConfig"), token_batch, LM, DECODER),
    # at a target width: sign-like reads whose fan-in lies before the crossover ~ pi P / 2 of the example batch
    "hf_llama_target": Case(causal_lm("LlamaConfig"), token_batch, LM, DECODER, lint=dict(scale={"width": 1024})),
    "timm_convnext_target": Case(timm_convnext, large_image_batch, PIXELS, {"widths": (4, 8)},
                                 lint=dict(scale={"width": 64})),
    "hf_gpt2": Case(hf_gpt2, token_batch, LM, {**stack("model.transformer.h"), **LM_LOSS}),
    "hf_mixtral": Case(causal_lm("MixtralConfig", BATCHED, num_local_experts=4, num_experts_per_tok=2, router_jitter_noise=0.0),
                       token_batch, LM, DECODER),
    "hf_qwen3_moe": Case(causal_lm("Qwen3MoeConfig", BATCHED, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8),
                         token_batch, LM, DECODER),
    "hf_olmoe": Case(causal_lm("OlmoeConfig", BATCHED, num_experts=4, num_experts_per_tok=2), token_batch, LM, DECODER),
    # unnormalised top-k weights over a softmax of all N (Qwen3-MoE's and OLMoE's default): a dense router gradient
    "hf_qwen3_moe_experts": Case(moe_experts("Qwen3MoeConfig", moe_intermediate_size=8), token_batch, LM, EXPERTS,
                                 lint=TRAINED),
    "hf_qwen3_moe_normalized_experts": Case(moe_experts("Qwen3MoeConfig", moe_intermediate_size=8,
                                                        norm_topk_prob=True), token_batch, LM, EXPERTS,
                                 lint=TRAINED),
    "hf_olmoe_experts": Case(moe_experts("OlmoeConfig"), token_batch, LM, EXPERTS,
                                 lint=TRAINED),
    "hf_olmoe_normalized_experts": Case(moe_experts("OlmoeConfig", norm_topk_prob=True), token_batch, LM,
                                        EXPERTS, lint=TRAINED),
    "hf_deepseek_v3": Case(causal_lm("DeepseekV3Config", BATCHED, kv_groups=1, n_routed_experts=4,
                                     num_experts_per_tok=2, **SIGMOID_ROUTED, kv_lora_rank=8, q_lora_rank=None,
                                     qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=4, rope_interleave=False),
                           token_batch, LM, DECODER),
    "hf_glm4_moe": Case(causal_lm("Glm4MoeConfig", BATCHED, n_routed_experts=4, num_experts_per_tok=2, **GLM4_MOE),
                        token_batch, LM, DECODER),
    # sigmoid scores, weights normalised over the selected (the default) or raw
    "hf_glm4_moe_experts": Case(moe_experts("Glm4MoeConfig", "n_routed_experts", **GLM4_MOE), token_batch, LM,
                                EXPERTS, lint=TRAINED),
    "hf_glm4_moe_raw_experts": Case(moe_experts("Glm4MoeConfig", "n_routed_experts", norm_topk_prob=False,
                                                **GLM4_MOE), token_batch, LM, EXPERTS, lint=TRAINED),
    "hf_vit": Case(hf_vit(growing), image_batch, PIXELS, ENCODER),
    "hf_vit_fixed_heads": Case(hf_vit(fixed), image_batch, PIXELS, ENCODER),
    "timm_vit": Case(timm_vit(growing), image_batch, PIXELS, DEPTH),
    # the variants declare their block stack: only ``timm_vit`` finds the depth axis by building
    "timm_vit_fixed_heads": Case(timm_vit(fixed), image_batch, PIXELS, stack("model.blocks")),
    # the JAX init zeroes the head: every gradient upstream of it is one-sided at init
    "timm_vit_zero_head": Case(timm_vit(growing, weight_init="jax"), image_batch, PIXELS, stack("model.blocks")),
    "timm_vit_scaled_eps": Case(timm_vit(growing, lambda width: 1e-6 * 8 / width), image_batch, PIXELS,
                                stack("model.blocks")),
    "sd3_cropped_table": Case(sd3_mmdit(8), latent_batch, MMDIT, {"widths": WIDTHS}),
    "sd3_sincos_table": Case(sd3_mmdit(None), latent_batch, MMDIT, {"widths": WIDTHS}),
}


def traced(name: str):
    case = CASES[name]
    return trace(case.build, case.example, layouts=case.layouts, **case.options)


def run(name: str) -> None:
    start = time.time()
    print(f"== {name}")
    try:
        model = traced(name)
    except FrontendError as error:
        print(f"rejected: {error}")
        return
    found = lint(model, **CASES[name].lint)
    print(f"{len(model.graph.params)} parameters, {len(found)} findings, {time.time() - start:.0f}s")
    for finding in found:
        print(finding)


if __name__ == "__main__":
    for case in sys.argv[1:] or CASES:
        run(case)
