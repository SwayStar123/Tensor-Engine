"""The rules the engine derives for the frontier replicas (no training), per optimizer: Adam (muP gauge), Muon, HyperP,
and the models' own published optimizer assignments rendered as engine optimizers (`geometry.MOONLIGHT`: RMS-matched
Muon + AdamW as Moonlight / Kimi K2; `geometry.BLOCK_UNIT_RMS`: Kimi K3's Per-Head Muon; `geometry.DEEPSEEK_V41`: RMS-matched Muon + the Sinkhorn-balanced update +
AdamW). The published *hyperparameters* (one global lr, no width / depth / expert exponents, init std 0.006 or
unknown) are references compared in docs/findings.md, never inputs.

    python -m experiments.frontier_rules [--model kimi_k3] [--out results/frontier_rules.txt]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, DUAL, MUON, derive_for
from tensor_engine.frontend import trace
from tensor_engine.geometry import BLOCK_UNIT_RMS, DEEPSEEK_V41, HYPERP, MOONLIGHT, PRESETS
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import format_table, parameterize

OPTIMIZERS = {"adam": ADAM, "muon": MUON, "dual": DUAL, "hyperp": HYPERP, "moonlight": MOONLIGHT,
              "block_unit_rms": BLOCK_UNIT_RMS, "deepseek_v41": DEEPSEEK_V41}


def cases():
    """Model/optimizer pairs exercised by the frontier derivation suite."""
    from experiments.models.frontier import REPLICAS
    # The headwise replica supplies the published optimizer case.
    return [(model, optimizer) for model in sorted(REPLICAS) if model != "deepseek_v41_headwise"
            for optimizer in ("adam", "muon", "dual")] + [
        ("deepseek_v4", "hyperp"),
        ("deepseek_v41_headwise", "deepseek_v41"),
        ("kimi_k3", "hyperp"),
        ("kimi_k3", "block_unit_rms"),
    ]


def derive(model: str, optimizer: str):
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    traced = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None,
                   {"idx": "BT"}, axes=rep.trace_axes, objective=CROSS_ENTROPY)     # a language-model loss
    opt = OPTIMIZERS[optimizer]
    d = derive_for(traced.graph, opt)
    gauge = PRESETS["hyperp"].gauge if optimizer == "hyperp" else PRESETS["mup"].gauge
    return traced, d, parameterize(d, opt, gauge)


def main():
    from experiments.models.frontier import REPLICAS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append")
    ap.add_argument("--optimizer", action="append")
    ap.add_argument("--out")
    args = ap.parse_args()
    lines = []
    for model in args.model or sorted(REPLICAS):
        for name in args.optimizer or OPTIMIZERS:
            _, d, rules = derive(model, name)
            lines += [f"== {model} / {name}: issues {d.issues}; stated: {', '.join(s.name for s in d.stated)}",
                      format_table(rules), ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
