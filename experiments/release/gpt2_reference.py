"""Minimal GPT-2 reference forward used by parity evaluation."""

from __future__ import annotations
import torch
from torch.nn import functional as F


def forward(state, tokens, *, n_head=12):
    """Run GPT-2 from a Hugging Face-style state dictionary."""
    prefix = "transformer." if "transformer.wte.weight" in state else ""
    x = F.embedding(tokens, state[prefix + "wte.weight"]) + F.embedding(
        torch.arange(tokens.shape[1], device=tokens.device),
        state[prefix + "wpe.weight"],
    )
    layers = sorted({int(k.split(".h.")[1].split(".")[0]) for k in state if ".h." in k})
    for i in layers:
        p = f"{prefix}h.{i}."
        y = F.layer_norm(
            x, (x.shape[-1],), state[p + "ln_1.weight"], state[p + "ln_1.bias"]
        )
        qkv = F.linear(
            y, state[p + "attn.c_attn.weight"].T, state[p + "attn.c_attn.bias"]
        )
        q, k, v = qkv.chunk(3, -1)
        hd = x.shape[-1] // n_head

        def heads(z):
            return z.view(*z.shape[:2], n_head, hd).transpose(1, 2)

        a = (
            F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True)
            .transpose(1, 2)
            .reshape_as(x)
        )
        x = x + F.linear(
            a, state[p + "attn.c_proj.weight"].T, state[p + "attn.c_proj.bias"]
        )
        y = F.layer_norm(
            x, (x.shape[-1],), state[p + "ln_2.weight"], state[p + "ln_2.bias"]
        )
        y = F.gelu(
            F.linear(y, state[p + "mlp.c_fc.weight"].T, state[p + "mlp.c_fc.bias"]),
            approximate="tanh",
        )
        x = x + F.linear(
            y, state[p + "mlp.c_proj.weight"].T, state[p + "mlp.c_proj.bias"]
        )
    x = F.layer_norm(
        x, (x.shape[-1],), state[prefix + "ln_f.weight"], state[prefix + "ln_f.bias"]
    )
    weight = state.get("lm_head.weight", state[prefix + "wte.weight"])
    return F.linear(x, weight)


def load_checkpoint(directory):
    from safetensors.torch import load_file

    return load_file(str(directory / "model.safetensors"))


def loss(state, inputs, targets, **kwargs):
    logits = forward(state, inputs, **kwargs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item()
