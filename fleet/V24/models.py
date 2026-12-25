"""F200-V24: untouched tiny-config community models, built at a width (the corpus's builders where it has them)."""
import importlib

import torch
import torch.nn as nn

from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tests.test_community_model_corpus import (IMAGE_INPUT, SEQ2SEQ_INPUT, TOKEN_INPUT, _gpt2, _hf_vit, _t5,
                                               _TokenOutput)


class _Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        return self.model(input_features=features, return_dict=False)[0]


def whisper_tiny_encoder(width: int) -> nn.Module:
    """Whisper-tiny's encoder (4 layers, ffn 4d, gelu), d_model = width, 2 heads (tiny's 6 does not divide 2^k)."""
    t = importlib.import_module("transformers")
    config = t.WhisperConfig(num_mel_bins=8, d_model=width, encoder_layers=4, encoder_attention_heads=2,
                             encoder_ffn_dim=4 * width, decoder_attention_heads=2, decoder_ffn_dim=4 * width, max_source_positions=8, dropout=0.0, attention_dropout=0.0,
                             activation_dropout=0.0, encoder_layerdrop=0.0)
    return _Encoder(t.WhisperModel(config).get_encoder()).eval()


# width = stage-3 channels, stages (w/4, w/2, w, 2w): timm's stem is a fixed 64 channels, so a stage-1 width of 64
# drops layer1's downsample (a structural change); the runs avoid it (w in 32, 64, 128 traced; 32, 128, 512 measured)
def resnet18(width: int) -> nn.Module:
    r = importlib.import_module("timm.models.resnet")
    return r.ResNet(r.BasicBlock, [2, 2, 2, 2], num_classes=3, channels=(width // 4, width // 2, width, 2 * width))


def convnext_tiny(width: int) -> nn.Module:
    c = importlib.import_module("timm.models.convnext")
    return c.ConvNeXt(num_classes=3, depths=(3, 3, 9, 3), dims=(width // 4, width // 2, width, 2 * width))


def mamba_block(width: int) -> nn.Module:
    """transformers' Mamba LM with one block (slow path: no CUDA kernels on CPU)."""
    t = importlib.import_module("transformers")
    config = t.MambaConfig(vocab_size=32, hidden_size=width, state_size=16, num_hidden_layers=1, expand=2,
                           conv_kernel=4, use_cache=False)
    return _TokenOutput(t.MambaForCausalLM(config))


SPEECH = lambda _m: (torch.randn(2, 8, 16),)  # noqa: E731  (mel bins 8, 16 frames -> 8 positions)
IMAGE32 = lambda _m: (torch.randn(2, 3, 32, 32),)  # noqa: E731

# name -> (build, example, layouts, objective, base width, ratios)
MODELS = {
    "gpt2": (_gpt2, TOKEN_INPUT, {"tokens": "BT"}, CROSS_ENTROPY),
    "t5": (_t5, SEQ2SEQ_INPUT, {"tokens": "BT", "decoder_tokens": "BT"}, CROSS_ENTROPY),
    "vit": (_hf_vit, IMAGE_INPUT, {"image": "BCHW"}, CROSS_ENTROPY),
    "whisper_tiny_encoder": (whisper_tiny_encoder, SPEECH, {"features": "BCT"}, MSE),
    "resnet18": (resnet18, IMAGE32, {"x": "BCHW"}, CROSS_ENTROPY),
    "convnext_tiny": (convnext_tiny, IMAGE32, {"x": "BCHW"}, CROSS_ENTROPY),
    "mamba_block": (mamba_block, TOKEN_INPUT, {"tokens": "BT"}, CROSS_ENTROPY),
}
