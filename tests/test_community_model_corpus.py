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
DIFFUSION_INPUT = lambda _model: (torch.randn(2, 3, 8, 8), torch.tensor(1))  # noqa: E731

CASES = (
    CorpusCase("hf_gpt2", "transformers", _gpt2, TOKEN_INPUT, {"tokens": "BT"},
               "unsupported op", "unsupported op <built-in function le> at attention_mask"),
    CorpusCase("hf_llama", "transformers", _llama, TOKEN_INPUT, {"tokens": "BT"},
               "unsupported op", "unsupported op <built-in function le> at attention_mask"),
    CorpusCase("timm_vit", "timm", _timm_vit, IMAGE_INPUT, {"image": "BCHW"},
               "frontend error", "unbind: tuple output from unbind is not supported"),
    CorpusCase("torchvision_resnet", "torchvision", _torchvision_resnet, IMAGE_INPUT, {"x": "BCHW"},
               "frontend error",
               "graph check could not run an engine op: norm bn1.weight with batch_positions statistics"),
    CorpusCase(
        "diffusers_unet",
        "diffusers",
        _diffusers_unet,
        DIFFUSION_INPUT,
        {"sample": "BCHW", "timestep": ""},
        "frontend error",
        "sym_size_int: operation sym_size.int does not handle non-token physical layout",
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
