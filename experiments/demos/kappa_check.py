"""Arm (d)'s κ against the executed first step: per group of a variant's tiny trace (`tests.test_demos_dryrun.tiny`),
`tp.kappa.first_steps`' width-limit κ with its error bound beside `tp.kappa.executed` at growing width, and the
standardised gap z = (executed - limit) / sqrt(se_exec^2 + (bound / 3)^2) at each width. A validation, never an input.

    python -m experiments.demos.kappa_check dense --widths 1 2 4 --seeds 32 [--groups a,b] [--virtual 32]

Writes results/kappa_check/<variant>.json (gitignored) and prints the table.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.demos import architecture_part
from tensor_engine import ADAM
from tensor_engine.assumptions import DataLaw
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel
from tensor_engine.tp.kappa import REPLICAS, VIRTUAL, executed, first_steps
from tests.test_demos_dryrun import tiny

OUT = Path(__file__).resolve().parents[2] / "results" / "kappa_check"


def check(variant: str, widths, seeds: int, groups=None, virtual: int = VIRTUAL, replicas: int = REPLICAS) -> dict:
    cfg = tiny(variant)
    model = architecture_part.graph_model(cfg)
    classes = min(model.shape.base[t.dims[-1].name] for t in model.graph.loss_inputs if t.dims)
    zipf = [1 / (i + 1) for i in range(classes)]    # a skewed target law (uniform targets refuse)
    probe = {"betas": tuple(cfg.betas), "batch": cfg.batch_seqs, "seq_len": cfg.seq,
             "data": DataLaw(targets=tuple(p / sum(zipf) for p in zipf))}
    limit = first_steps(model, ADAM, **probe, replicas=replicas, virtual=virtual, groups=groups)
    rows = {}
    for name, found in limit.items():
        if isinstance(found, Undetermined):
            rows[name] = {"refused": found.reason}
            print(f"{name:34s} refused: {found.reason[:160]}", flush=True)
            continue
        row = {"kappa": found.kappa, "se": found.se, "error": found.error, "bias": found.bias,
               "step_error": found.step_error, "stated": [s.name for s in found.stated], "executed": {}}
        for r in widths:
            at = GraphModel(model.graph, model.derivation, model.rules,
                            replace(model.shape, ratios={**model.shape.ratios, "width": float(r)}))
            try:
                ex = executed(at, ADAM, name, **probe, seeds=range(seeds))
            except ValueError as e:
                row["executed"][r] = {"refused": str(e)}
                continue
            z = (ex.kappa - found.kappa) / math.hypot(ex.se, found.error / 3)
            row["executed"][r] = {"kappa": ex.kappa, "se": ex.se, "z": z}
        rows[name] = row
        shown = "  ".join(f"r{r}: {e['kappa']:.4g}±{e['se']:.2g} (z {e['z']:+.1f})" if "kappa" in e else f"r{r}: refused"
                          for r, e in row["executed"].items())
        print(f"{name:34s} limit {found.kappa:.4g}±{found.error:.2g}  {shown}", flush=True)
    return {"variant": variant, "virtual": virtual, "replicas": replicas, "seeds": seeds, "groups": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("--widths", type=float, nargs="+", default=[1, 2, 4])
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--groups")
    p.add_argument("--virtual", type=int, default=VIRTUAL)
    p.add_argument("--replicas", type=int, default=REPLICAS)
    a = p.parse_args()
    result = check(a.variant, a.widths, a.seeds, a.groups.split(",") if a.groups else None, a.virtual, a.replicas)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.variant}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
