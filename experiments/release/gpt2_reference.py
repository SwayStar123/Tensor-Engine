"""Minimal GPT-2 reference forward used by parity evaluation."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from . import sweep, train
from .data import Shards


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


def evaluate(source, data, variant, device, micro_seqs=16):
    """Test loss of the checkpoint on the windows and token count of the parity run's final test eval."""
    if not (source / "model.safetensors").exists():
        raise FileNotFoundError(f"no model.safetensors in {source}; run `preprocess download`")
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["tokenizer"] != "gpt2":
        raise ValueError(f"data tokenized with {manifest['tokenizer']!r}; the GPT-2 reference needs 'gpt2'")
    (config,) = sweep.generate(variant, "2", "parity", Path("/nonexistent"))    # no results: the parity config is generated, not read
    seq = config["seq"]
    shards = Shards(data, "test")
    world = sweep.GPUS_PER_NODE * config["nodes"]    # the parity run's final eval drops the windows beyond a multiple of its world
    windows = sorted(
        window
        for rank in range(world)
        for window in train._eval_windows(shards.windows(seq), config["final_eval_tokens"], seq, rank, world)
    )
    state = {k: v.to(device) for k, v in load_checkpoint(source).items()}
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(windows), micro_seqs):
            chunk = windows[start : start + micro_seqs]
            values = torch.from_numpy(np.stack([shards.window(i, seq) for i in chunk])).to(device)
            total += loss(state, values[:, :-1], values[:, 1:]) * len(chunk)
    return {"test_loss": total / len(windows), "tokens": len(windows) * seq, "data": shards.identity}


def main(argv=None):
    p = argparse.ArgumentParser(description="Write <root>/gpt2_reference.json, the parity gate's reference loss")
    p.add_argument("--source", required=True, help="directory with model.safetensors (preprocess download)")
    p.add_argument("--data", required=True, help="the tokenized data directory")
    p.add_argument("--variant", required=True)
    p.add_argument("--root", required=True)
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = evaluate(Path(a.source), Path(a.data), a.variant, device)
    target = Path(a.root) / "gpt2_reference.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(reference) + "\n")
    os.replace(temporary, target)


if __name__ == "__main__":
    main()
