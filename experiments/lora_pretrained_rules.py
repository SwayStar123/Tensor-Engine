"""LoRA adapter rules for a fresh-frozen, a pretrained-frozen and a fully trained base (traced `lora_gpt`).

Theory only: traces experiments/models/lora.py (one block, widths 64 / 128) and derives the rules for Adam (muP gauge)
and HyperP (`Sphere(MUON, edge=ADAM, exclude_input=True)`). Cases:

  fresh       base frozen at a fresh init (`trace` default: requires_grad=False is frozen);
  pretrained  base frozen after training with the same optimizer (`trace(pretrained=True)`);
  pre-adam    base frozen after training with Adam (HyperP only: the xarch LoRA bases are Adam / muP-trained);
  trained     everything trained (base and adapters).

Prints, per case, the adapters' (sigma, mu) and rendered lr / eps, the head's scales (with a pretrained head's grown
part), the logits' per-step change and the tensors the engine finds lazy.

    python -m experiments.lora_pretrained_rules
"""
from __future__ import annotations

from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.models.lora import lora_gpt
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS

RANK, SEQ, HEAD = 8, 32, 16
ADAPTERS = ("c_attn", "c_proj", "c_fc", "c_out")


def build(width: int, trained: bool = False):
    m = lora_gpt(width, RANK, n_layer=1, block_size=SEQ, head_dim=HEAD)
    if trained:
        m.requires_grad_(True)
    return m


def traced(case: str):
    pretrained = {"pretrained": True, "pre-adam": ADAM}.get(case)
    return trace(lambda w: build(w, case == "trained"), lambda m: (torch.randint(0, 256, (2, SEQ)),), (64, 128),
                 {"idx": "BT"}, stacks={"h": "depth"}, pretrained=pretrained)


def derive_case(case: str, preset: str):
    geometry = PRESETS[preset]
    t = traced(case)
    d = derive_for(t.graph, geometry.optimizer)
    return t, d, parameterize(d, geometry.optimizer, geometry.gauge)


def cell(m) -> str:
    return "-" if m is None else str(m)


def table(preset: str, cases: tuple[str, ...]) -> None:
    print(f"\n=== {preset} ===")
    results = {case: derive_case(case, preset) for case in cases}
    for case, (t, d, rules) in results.items():
        print(f"\n[{case}] issues: {d.issues or 'none'}")
        logits = d.graph.loss_inputs[0].name
        print(f"  logits change {cell(d.delta[logits])}   lazy: {sorted(d.lazy()) or 'none'}")
        print(f"  {'param':28s} {'sigma':10s} {'mu':12s} {'lr':14s} {'eps':12s}")
        for name, r in d.params.items():
            if not any(f".{a}.{s}." in name for a in ADAPTERS for s in ("A", "B")) and "lm_head" not in name:
                continue
            rule = rules[name]
            print(f"  {name:28s} {cell(r.sigma):10s} {cell(r.mu):12s} {cell(rule.lr):14s} {cell(rule.eps):12s}")
        if d.pretraining:
            head = [n for n in d.pretraining if "lm_head" in n]
            for n in head:
                print(f"  pretrained {n}: (sigma, grown) = {tuple(map(str, d.pretraining[n]))}")


def main():
    table("mup", ("fresh", "pretrained", "trained"))
    table("hyperp", ("fresh", "pretrained", "pre-adam", "trained"))


if __name__ == "__main__":
    main()
