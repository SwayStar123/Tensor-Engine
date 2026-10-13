"""LoRA adapters (Hu et al. 2021) for the small GPT of tensor_engine/model_zoo/torch_models.py.

``LoRALinear`` wraps a (frozen) nn.Linear: y = base(x) + B(A(x)), A: d_in -> r, B: r -> d_out, B
zero-initialised so the adapted model starts as the base model. The usual alpha / r factor is left
at 1 (alpha = r): its width / rank scaling is for the engine to derive, not hard-coded here.

``lora_gpt(width, rank, ...)``: the GPT with adapters on every block's attention and MLP weights
(c_attn, c_proj, c_fc, c_out); base weights frozen. Load a pretrained GPT's state dict with
``load_base`` (its keys are the plain GPT's).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from tensor_engine.model_zoo.torch_models import GPT

TARGETS = ("c_attn", "c_proj", "c_fc", "c_out")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)     # the reference LoRA init
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x))


def add_lora(model: nn.Module, rank: int, targets=TARGETS) -> nn.Module:
    """Replace every nn.Linear named in ``targets`` by a LoRALinear around it; freeze everything else."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank))
    for name, p in model.named_parameters():
        p.requires_grad_(".A." in name or ".B." in name)
    return model


def base_key(lora_key: str) -> str:
    """The plain GPT's parameter name for a LoRA model's base parameter (h.0.c_attn.base.weight -> h.0.c_attn.weight)."""
    return lora_key.replace(".base.", ".")


@torch.no_grad()
def load_base(model: nn.Module, state: dict) -> None:
    """Copy a plain GPT state dict into a LoRA GPT's base weights (adapters untouched)."""
    params = dict(model.named_parameters())
    loaded = set()
    for key, p in params.items():
        if ".A." in key or ".B." in key:
            continue
        p.copy_(state[base_key(key)])
        loaded.add(base_key(key))
    missing = set(state) - loaded
    if missing:
        raise KeyError(f"base state has keys the LoRA model does not use: {sorted(missing)[:5]}")


def lora_gpt(width: int, rank: int = 8, n_layer: int = 4, vocab: int = 256, block_size: int = 128,
             head_dim: int = 16) -> nn.Module:
    return add_lora(GPT(width, n_layer=n_layer, vocab=vocab, block_size=block_size, head_dim=head_dim), rank)
