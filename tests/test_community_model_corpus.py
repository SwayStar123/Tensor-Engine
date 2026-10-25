"""Characterization corpus for small, randomly initialized community models."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import pytest
import torch
import torch.nn as nn

from tensor_engine.frontend import FrontendError, trace


@dataclass(frozen=True)
class CorpusCase:
    name: str
    package: str
    build: Callable[[int], nn.Module]
    example: Callable[[nn.Module], tuple]
    layouts: dict[str, str]
    expected_category: str
    expected_diagnostic: str | None


class _TokenOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(tokens, return_dict=False)[0]


class _ImageOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image)


class _DiffusionOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, sample, timestep):
        return self.model(sample, timestep, return_dict=False)[0]


def _gpt2(width: int) -> nn.Module:
    transformers = pytest.importorskip("transformers", reason="community corpus requires transformers")
    config = transformers.GPT2Config(
        vocab_size=32,
        n_positions=8,
        n_embd=width,
        n_layer=1,
        n_head=2,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = transformers.GPT2LMHeadModel(config)
    return _TokenOutput(model)


def _llama(width: int) -> nn.Module:
    transformers = pytest.importorskip("transformers", reason="community corpus requires transformers")
    config = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=width,
        intermediate_size=2 * width,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=8,
        attention_dropout=0.0,
    )
    model = transformers.LlamaForCausalLM(config)
    return _TokenOutput(model)


def _causal_lm(config_name: str, **options) -> Callable[[int], nn.Module]:
    def build(width: int) -> nn.Module:
        transformers = pytest.importorskip("transformers", reason="community corpus requires transformers")
        config = getattr(transformers, config_name)(
            vocab_size=32,
            hidden_size=width,
            intermediate_size=2 * width,
            num_hidden_layers=1,
            num_attention_heads=width // 4,
            num_key_value_heads=width // 8,
            head_dim=4,
            max_position_embeddings=8,
            attention_dropout=0.0,
            **options,
        )
        return _TokenOutput(transformers.AutoModelForCausalLM.from_config(config))
    return build


class _Seq2SeqOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, tokens, decoder_tokens):
        return self.model(tokens, decoder_input_ids=decoder_tokens, return_dict=False)[0]


def _t5(width: int) -> nn.Module:
    transformers = pytest.importorskip("transformers", reason="community corpus requires transformers")
    config = transformers.T5Config(
        vocab_size=32,
        d_model=width,
        d_kv=width // 2,
        d_ff=2 * width,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        relative_attention_num_buckets=4,
        relative_attention_max_distance=8,
        dropout_rate=0.0,
        decoder_start_token_id=0,
    )
    return _Seq2SeqOutput(transformers.T5ForConditionalGeneration(config))


def _hf_vit(width: int) -> nn.Module:
    transformers = pytest.importorskip("transformers", reason="community corpus requires transformers")
    config = transformers.ViTConfig(
        image_size=8,
        patch_size=4,
        num_channels=3,
        hidden_size=width,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=2 * width,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=3,
    )
    return _ImageOutput(_ReturnFirst(transformers.ViTForImageClassification(config)))


class _ReturnFirst(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        return self.model(*inputs, return_dict=False)[0]


class _MMDiTOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, latent, context, pooled, timestep):
        return self.model(latent, context, pooled, timestep, return_dict=False)[0]


def _sd3_mmdit(width: int) -> nn.Module:
    diffusers = pytest.importorskip("diffusers", reason="community corpus requires diffusers")
    return _MMDiTOutput(diffusers.SD3Transformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=4,
        num_layers=1,
        attention_head_dim=width // 2,
        num_attention_heads=2,
        joint_attention_dim=8,
        caption_projection_dim=width,
        pooled_projection_dim=8,
        out_channels=4,
        pos_embed_max_size=8,
    ))


def _timm_vit(width: int) -> nn.Module:
    timm = pytest.importorskip("timm.models.vision_transformer", reason="community corpus requires timm")
    return _ImageOutput(timm.VisionTransformer(
        img_size=8,
        patch_size=4,
        embed_dim=width,
        depth=1,
        num_heads=2,
        mlp_ratio=2,
        num_classes=3,
    ))


def _torchvision_resnet(width: int) -> nn.Module:
    resnet = pytest.importorskip("torchvision.models.resnet", reason="community corpus requires torchvision")
    return resnet.ResNet(
        resnet.Bottleneck,
        [1, 1, 1, 1],
        num_classes=3,
        width_per_group=width,
    )


def _diffusers_unet(width: int) -> nn.Module:
    diffusers = pytest.importorskip("diffusers", reason="community corpus requires diffusers")
    model = diffusers.UNet2DModel(
        sample_size=8,
        in_channels=3,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(width, 2 * width),
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
        norm_num_groups=4,
    )
    return _DiffusionOutput(model)


TOKEN_INPUT = lambda _model: (torch.randint(0, 32, (2, 4)),)  # noqa: E731
IMAGE_INPUT = lambda _model: (torch.randn(2, 3, 8, 8),)  # noqa: E731
SEQ2SEQ_INPUT = lambda _model: (torch.randint(0, 32, (2, 4)), torch.randint(0, 32, (2, 3)))  # noqa: E731
MMDIT_INPUT = lambda _model: (torch.randn(2, 4, 8, 8), torch.randn(2, 3, 8), torch.randn(2, 8),  # noqa: E731
                              torch.tensor([1.0, 2.0]))
DIFFUSION_INPUT = lambda _model: (torch.randn(2, 3, 8, 8), torch.tensor(1))  # noqa: E731

CASES = (
    CorpusCase("hf_gpt2", "transformers", _gpt2, TOKEN_INPUT, {"tokens": "BT"},
               "traced", None),
    CorpusCase("hf_llama", "transformers", _llama, TOKEN_INPUT, {"tokens": "BT"},
               "traced", None),
    CorpusCase("hf_qwen2", "transformers", _causal_lm("Qwen2Config"), TOKEN_INPUT, {"tokens": "BT"},
               "traced", None),
    CorpusCase("hf_qwen3", "transformers", _causal_lm("Qwen3Config"), TOKEN_INPUT, {"tokens": "BT"},
               "traced", None),
    CorpusCase("hf_mistral_sliding", "transformers", _causal_lm("MistralConfig", sliding_window=2), TOKEN_INPUT,
               {"tokens": "BT"}, "traced", None),
    CorpusCase("hf_gemma", "transformers", _causal_lm("GemmaConfig"), TOKEN_INPUT, {"tokens": "BT"},
               "traced", None),
    CorpusCase("hf_gemma3", "transformers", _causal_lm("Gemma3TextConfig", sliding_window=2), TOKEN_INPUT,
               {"tokens": "BT"}, "traced", None),
    CorpusCase("hf_mixtral", "transformers",
               _causal_lm("MixtralConfig", num_local_experts=4, num_experts_per_tok=2, router_jitter_noise=0.0),
               TOKEN_INPUT, {"tokens": "BT"}, "traced", None),
    CorpusCase("hf_qwen3_moe", "transformers",
               _causal_lm("Qwen3MoeConfig", num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8),
               TOKEN_INPUT, {"tokens": "BT"}, "traced", None),
    CorpusCase("hf_t5", "transformers", _t5, SEQ2SEQ_INPUT, {"tokens": "BT", "decoder_tokens": "BT"},
               "traced", None),
    CorpusCase("hf_vit", "transformers", _hf_vit, IMAGE_INPUT, {"image": "BCHW"},
               "traced", None),
    CorpusCase("diffusers_sd3_mmdit", "diffusers", _sd3_mmdit, MMDIT_INPUT,
               {"latent": "BCHW", "context": "BTF", "pooled": "BF", "timestep": "B"}, "traced", None),
    CorpusCase("timm_vit", "timm", _timm_vit, IMAGE_INPUT, {"image": "BCHW"},
               "traced", None),
    CorpusCase("torchvision_resnet", "torchvision", _torchvision_resnet, IMAGE_INPUT, {"x": "BCHW"},
               "traced", None),
    CorpusCase(
        "diffusers_unet",
        "diffusers",
        _diffusers_unet,
        DIFFUSION_INPUT,
        {"sample": "BCHW", "timestep": ""},
        "traced",
        None,
    ),
)


def _status(error: FrontendError | None) -> str:
    if error is None:
        return "traced"
    match = re.search(r"unsupported op (.+?) at |(?:operation|module) ([^ :]+).*not supported", str(error))
    if match:
        return f"unsupported op: {match.group(1) or match.group(2)}"
    return f"frontend error: {error}"


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_community_model_corpus(case, record_property):
    """Record a stable outcome even while unsupported community-model primitives remain visible."""
    pytest.importorskip(case.package, reason=f"community corpus requires {case.package}")
    error = None
    try:
        trace(case.build, case.example, (8, 16), case.layouts)
    except FrontendError as caught:
        error = caught
    status = _status(error)
    record_property("model", case.name)
    record_property("status", status)
    assert (None if error is None else str(error)) == case.expected_diagnostic
    if error is None:
        assert status == case.expected_category
    else:
        assert status.startswith(f"{case.expected_category}: ")
