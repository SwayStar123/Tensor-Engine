"""Arm (d)'s κ ratios on CPU-sized models: dense against a hybrid at `tests.test_demos_dryrun.tiny`'s shape (depth 4),
each group's width-limit κ (`tp.kappa.first_steps`) on both and κ_dense / κ_hybrid paired over the shared replicas
(`tp.kappa.ratio`), for the readout, every block's w2 and wo, and the hybrid's delta-layer groups (κ on the hybrid
only). A validation of the estimator's precision, never an input.

    python -m experiments.demos.kappa_ratios gdn [--replicas 16] [--virtual 16]

Writes results/kappa_ratios/<variant>.json (gitignored) and prints the table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.demos import architecture_part
from tensor_engine import ADAM
from tensor_engine.sde import Undetermined
from tensor_engine.tp.kappa import first_steps, ratio
from tests.test_demos_dryrun import tiny

OUT = Path(__file__).resolve().parents[2] / "results" / "kappa_ratios"
DEPTH = 4
SHARED = ("out.weight", *(f"blocks.{i}.{g}.weight" for i in range(DEPTH) for g in ("mlp.w2", "mixer.wo")))


def groups(model, cfg) -> list[str]:
    """`SHARED` and, of a hybrid, every mixer group of its non-attention blocks, in the model's order."""
    delta = {f"blocks.{i}.mixer." for i, mixer in enumerate(cfg.mixers) if mixer != "attention"}
    return [name for name in model.rules if name in SHARED or name[:len("blocks.0.mixer.")] in delta]


def _row(found) -> dict:
    if isinstance(found, Undetermined):
        return {"why": found.reason}
    return {"kappa": found.kappa, "error": found.error, "se": found.se, "particle_bias": found.bias}


def table(variant: str, replicas: int, virtual: int) -> dict:
    steps = {}
    for name in (variant, "dense"):
        cfg = tiny(name, depth=DEPTH)
        model = architecture_part.graph_model(cfg)
        steps[name] = first_steps(model, ADAM, betas=tuple(cfg.betas), batch=cfg.batch_seqs, seq_len=cfg.seq,
                                  data=architecture_part.data_law(model), replicas=replicas, virtual=virtual,
                                  groups=groups(model, cfg))
    rows = {}
    for name, found in steps[variant].items():
        row = {variant: _row(found)}
        dense = steps["dense"].get(name)
        if dense is not None:
            row["dense"] = _row(dense)
            if not isinstance(dense, Undetermined) and not isinstance(found, Undetermined):
                paired = ratio(dense, found)
                row["ratio"] = ({"why": paired.reason} if isinstance(paired, Undetermined) else
                                {"value": paired.value, "se": paired.se, "bounds": list(paired.bounds)})
        rows[name] = row
        shown = row.get("ratio", {})
        print(f"{name:32s} " + (f"{shown['value']:.3g} [{shown['bounds'][0]:.3g}, {shown['bounds'][1]:.3g}]"
                                 if "value" in shown else "; ".join(
                                     f"{side}: {r['why'][:90]}" for side, r in row.items() if "why" in r)
                                 or f"{variant} κ {row[variant]['kappa']:.3g} ± {row[variant]['error']:.2g}"),
              flush=True)
    return {"variant": variant, "replicas": replicas, "virtual": virtual, "depth": DEPTH, "groups": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("--replicas", type=int, default=16)
    p.add_argument("--virtual", type=int, default=16)
    a = p.parse_args()
    result = table(a.variant, a.replicas, a.virtual)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.variant}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
