"""The Qwen replica's n-gram gate (k . RMSNorm(R)) / sqrt(d) over per-branch random keys: its spread over the branches
at init and in one Adam step's change, through the shipped setup path (`init_`, `apply_multipliers`, `param_groups`,
`EngineOptimizer`), as width slopes over seed sets against the derived copy deviation (exponent 0 at init). Measured at
widths 128-512, 8 seed sets: spread 0.87 over the 4 branches at init, slope -0.003 +- 0.008; one Adam step's change,
slope -0.61 +- 0.02.

    python -m experiments.ngram_gate_spread [--sets 8]
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install
from experiments.models.qwen import BRANCHES, QwenFlashNext, zero_centred
from tensor_engine import ADAM, EngineOptimizer, derive_for, parameterize, solve
from tensor_engine.primitives.grouped import grouped_linear
from tests.test_qwen_flash_next import _trace

WIDTHS = (128, 256, 512)
GATE = "sum_1"      # the gate's traced name


def gate(model, idx):
    """`NGramInjection.forward`'s gate per branch, on the stream it reads (the embedding, copied to the branches)."""
    n = model.ngram
    R = model.embed(idx).unsqueeze(2).expand(-1, -1, BRANCHES, -1)
    key = zero_centred(grouped_linear(n.ngram(idx), n.key), n.key_norm)
    return (key * zero_centred(R, n.query_norm)).sum(-1) / R.shape[-1] ** 0.5


def spread(y):
    return (y - y.mean(-1, keepdim=True)).square().mean().sqrt().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", type=int, default=8)
    sets = ap.parse_args().sets
    traced = _trace(gdn_layers=1, ngram=True)
    d = derive_for(traced.graph, ADAM)
    init = solve.evaluate(traced.graph, d.scales, replace(d.assumptions, gradient_scale="init"), d.evaluated_factors)
    print("derived deviation, trained / init:", {k: (v, init.deviation[k]) for k, v in d.deviation.items()
                                                  if k[0] == GATE})
    rules, slopes = parameterize(d, ADAM), {"init": [], "trained": []}
    for k in range(sets):
        spreads = {"init": [], "trained": []}
        for width in WIDTHS:
            torch.manual_seed(1000 * k + width)
            size = {"width": width, "depth": 1, "experts": 4}
            model = QwenFlashNext(**size, gdn_layers=1, ngram=True)
            traced.apply_multipliers(model, rules, size, factors=d.factors)
            traced.init_(model, rules, size)
            x, read = torch.randint(0, 256, (4, 64)), torch.randint(0, 256, (4, 64))
            with torch.no_grad():
                before = gate(model, read)
            spreads["init"].append(spread(before))
            optimizer = EngineOptimizer(traced.param_groups(model, rules, size, base_lr=0.01, base_eps=1e-8,
                                                            base_betas=(0.9, 0.99), optimizer=ADAM,
                                                            reference={"width": 64, "depth": 1, "experts": 4}))
            F.cross_entropy(model(x).flatten(0, 1), torch.randint(0, 256, (4 * 64,))).backward()
            optimizer.step()
            with torch.no_grad():
                spreads["trained"].append(spread(gate(model, read) - before))
        for key, values in spreads.items():
            slopes[key].append(np.polyfit(np.log(WIDTHS), np.log(values), 1)[0])
        print(k, {key: [f"{v:.4g}" for v in values] for key, values in spreads.items()}, flush=True)
    for key, values in slopes.items():
        print(f"{key}: width slope {np.mean(values):.3f} +- {np.std(values, ddof=1) / np.sqrt(len(values)):.3f}")


if __name__ == "__main__":
    main()
