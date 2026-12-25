"""F1's width row: shipped GPT-2 (default dropout 0.1) set up by the engine's rules; the first-step gradient RMS of the
query / key / value thirds of the fused c_attn.weight over widths, 3 seeds, against the rendered eps exponent.

    python fleet/C09/slice_gradients.py [shipped|nodrop]
"""
import math
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import table  # noqa: E402
from models import MODELS, NODROP  # noqa: E402

from tensor_engine import factor_branches  # noqa: E402

P = "model.transformer.h.0.attn.c_attn.weight"
WIDTHS, SEEDS = (32, 64, 128, 256, 512), (0, 1, 2)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "shipped"
    build, example, layouts = MODELS["gpt2"]
    if mode == "nodrop":
        build = partial(build, **NODROP["gpt2"])
    traced, derivation, rules = table(build, example, layouts)
    print(f"{mode}: rendered {P}: lr {rules[P].lr}, eps {rules[P].eps}")
    rms = {s: np.zeros((len(SEEDS), len(WIDTHS))) for s in "qkv"}
    for i, seed in enumerate(SEEDS):
        for j, width in enumerate(WIDTHS):
            torch.manual_seed(seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model, scale = build(width), {"width": width}
                traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                                         branches=factor_branches(derivation))
                traced.init_(model, rules, scale)
            torch.manual_seed(1000 + seed)
            tokens, targets = torch.randint(0, 32, (32, 4)), torch.randint(0, 32, (32, 4))
            model.train()
            F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten()).backward()
            grad = dict(model.named_parameters())[P].grad     # (n, 3n): columns are the q, k, v thirds
            for s, block in zip("qkv", grad.split(width, dim=1)):
                rms[s][i, j] = block.pow(2).mean().sqrt().item()
    x = np.log(np.array(WIDTHS, dtype=float))
    for s in "qkv":
        slopes = [np.polyfit(x, np.log(rms[s][i]), 1)[0] for i in range(len(SEEDS))]
        print(f"  {s} third: gradient RMS slope over widths {WIDTHS}: "
              f"{np.mean(slopes):+.2f} +- {np.std(slopes, ddof=1) / math.sqrt(len(SEEDS)):.2f} (3 seeds)")
