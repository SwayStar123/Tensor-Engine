"""Arm (d)'s κ against the executed first step: per group of a variant's tiny trace (`tests.test_demos_dryrun.tiny`),
`tp.kappa.first_steps`' width-limit κ with its error estimate beside `tp.kappa.executed` at growing width, and the
gap = (|executed - limit| - z se_exec) / error at each width, z the Student-t quantile at `tp.kappa.TAIL` for the
executed seeds; the limit is consistent with the run iff gap <= 1. A validation, never an input.

    python -m experiments.demos.kappa_check dense --widths 1 2 4 --seeds 32 [--groups a,b] [--virtual 32]

Writes results/kappa_check/<variant>.json (gitignored) and prints the table.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.demos import architecture_part
from scipy import stats

from tensor_engine import ADAM
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp.kappa import REPLICAS, TAIL, VIRTUAL, executed, first_steps
from tests.test_demos_dryrun import tiny

OUT = Path(__file__).resolve().parents[2] / "results" / "kappa_check"


def check(variant: str, widths, seeds: int, groups=None, virtual: int = VIRTUAL, replicas: int = REPLICAS) -> dict:
    cfg = tiny(variant)
    model = architecture_part.graph_model(replace(cfg, eps=DEFAULT_EPS))
    probe = {"betas": tuple(cfg.betas), "batch": cfg.batch_seqs, "seq_len": cfg.seq,
             "data": architecture_part.data_law(model)}
    limit = first_steps(model, ADAM, **probe, replicas=replicas, virtual=virtual, groups=groups)
    z = float(stats.t.ppf(1 - TAIL, seeds - 1))
    rows = {}
    for name, found in limit.items():
        if isinstance(found, Undetermined):
            rows[name] = {"refused": found.reason}
            print(f"{name:34s} refused: {found.reason[:160]}", flush=True)
            continue
        row = {"kappa": found.kappa, "se": found.se, "error": found.error, "bias": found.bias,
               "step_error": found.step_error, "a_error": found.a_error, "b_error": found.b_error,
               "stated": [s.name for s in found.stated], "executed": {}}
        for r in widths:
            at = GraphModel(model.graph, model.derivation, model.rules,
                            replace(model.shape, ratios={**model.shape.ratios, "width": float(r)}))
            try:
                ex = executed(at, ADAM, name, **probe, seeds=range(seeds))
            except UnsupportedMeasurementError as e:
                row["executed"][r] = {"refused": str(e)}
                continue
            gap = (abs(ex.kappa - found.kappa) - z * ex.se) / found.error
            row["executed"][r] = {"kappa": ex.kappa, "se": ex.se, "gap": gap, "inside": gap <= 1}
        rows[name] = row
        shown = "  ".join(f"r{r}: {e['kappa']:.4g}±{e['se']:.2g} (gap {e['gap']:.2f}, {'inside' if e['inside'] else 'OUTSIDE'})" if "kappa" in e else f"r{r}: refused"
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
