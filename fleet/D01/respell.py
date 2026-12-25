"""Equivalent respellings: move a fixed score scale into the q (and k) maps and compare the engine's Adam rows.
If W_A = c W_B (c a power of n) for the same function, Adam's rows must satisfy
init_A = c init_B, lr_A = c lr_B, eps_A = eps_B / c, wd_A = wd_B / c (decoupled decay: lr*wd invariant)."""
import sys, warnings
import torch
from torch import nn
from tests.test_community_model_corpus import _t5, _hf_vit, SEQ2SEQ_INPUT, IMAGE_INPUT
from tensor_engine import ADAM, derive_for, parameterize, trace, format_table
warnings.simplefilter("ignore")


class Scaled(nn.Module):
    """A linear followed by a fixed scalar `scale` (a module setting the trace reads)."""
    def __init__(self, linear, scale):
        super().__init__()
        self.linear, self.scale = linear, scale

    def forward(self, x):
        return self.linear(x) * self.scale


def vit_mup(width):
    """HF ViT with the scores scaled by 1/head_dim (muP's), the same function as stock ViT under q, k *= d^(1/4)."""
    model = _hf_vit(width)
    for layer in model.model.model.vit.layers:
        layer.attention.scaling = layer.attention.head_dim ** -1
    return model


def t5_mup(width):
    """HF T5 with every attention's q followed by 1/d_kv (muP's 1/d scores)."""
    model = _t5(width)
    for module in model.modules():
        if type(module).__name__ == "T5Attention":
            module.q = Scaled(module.q, module.key_value_proj_dim ** -1)
    return model


CASES = {"vit": (_hf_vit, IMAGE_INPUT, {"image": "BCHW"}), "vit_mup": (vit_mup, IMAGE_INPUT, {"image": "BCHW"}),
         "t5_mup": (t5_mup, SEQ2SEQ_INPUT, {"tokens": "BT", "decoder_tokens": "BT"})}
for name in sys.argv[1:]:
    build, example, layouts = CASES[name]
    traced = trace(build, example, (8, 16), layouts)
    print("=" * 20, name)
    print(format_table(parameterize(derive_for(traced.graph, ADAM), ADAM)))
