"""Per group of a model, the exact first-order gain a (`tp.kernel.first_order_gains`, or its refusal) beside the
particle estimate (`tp.kappa.first_steps`' a and kappa) and the executed first step's a at one width
(`tp.kappa.executed`). A validation, never an input.

    python -m experiments.demos.kernel_table kernel:tanh-sgd [--replicas 16] [--width 256] [--seeds 32]
    python -m experiments.demos.kernel_table dense|gdn [--replicas 4] [--virtual 16] [--width 0]

A case is a test graph, <module>:<case> over the `CASES` of the `tests.test_tp_kernel*` modules in `REGISTRY` (each
read by its adapter), or a demo variant at CPU sizes (`tests.test_demos_dryrun.tiny`, Adam). Writes results/kernel_table/<case>.json (gitignored), prints a markdown table.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tensor_engine import ADAM
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel
from tensor_engine.tp import kappa
from tensor_engine.tp.kappa import REPLICAS, VIRTUAL, executed, first_steps
from tensor_engine.errors import LimitRefusal, UnsupportedMeasurementError
from tensor_engine.tp.kernel import ExactGain, first_order_gains
from tests.test_tp_kappa import PROBE, _model

OUT = Path(__file__).resolve().parents[2] / "results" / "kernel_table"
DEMOS = ("dense", "gdn")


def _mlp(module, spec):
    build, optimizer = spec
    return build(), optimizer, module.MLP_BASE


def _attention(module, spec):
    return module.head(spec[0]), spec[1], module.BASE


def _delta(module, spec):
    return module.gdn(spec[0]), spec[1], module.BASE


def _maps(module, spec):
    build, optimizer = spec
    graph = build()
    return graph, optimizer, module._base(graph)


# short name -> (test module, its adapter from a `CASES` entry to (graph, optimizer, base sizes))
REGISTRY = {"kernel": ("tests.test_tp_kernel", _mlp), "attention": ("tests.test_tp_kernel_attention", _attention),
            "delta": ("tests.test_tp_kernel_delta", _delta), "maps": ("tests.test_tp_kernel_maps", _maps)}


def _test_cases() -> dict:
    """<short>:<case> -> (module, adapter, its `CASES` entry) over every registry module."""
    found = {}
    for short, (name, adapter) in REGISTRY.items():
        module = importlib.import_module(name)
        found.update({f"{short}:{case}": (module, adapter, spec) for case, spec in module.CASES.items()})
    return found


def _load(case: str):
    """The case's (model, optimizer, probe)."""
    if case in DEMOS:
        from experiments.demos import architecture_part
        from tests.test_demos_dryrun import tiny
        cfg = tiny(case)
        model = architecture_part.graph_model(cfg)
        return model, ADAM, {"betas": tuple(cfg.betas), "batch": cfg.batch_seqs, "seq_len": cfg.seq,
                             "data": architecture_part.data_law(model)}
    cases = _test_cases()
    if case not in cases:
        raise SystemExit(f"unknown case {case!r}: {sorted(cases) + list(DEMOS)}")
    module, adapter, spec = cases[case]
    graph, optimizer, base = adapter(module, spec)
    return _model(graph, optimizer, base), optimizer, PROBE


def _at_width(model: GraphModel, width: int) -> GraphModel:
    """``model`` with its first growing dimension at ``width``."""
    grown = next(d for d in model.graph.dims.values() if d.size.powers)
    ratio = width / model.shape.base[grown.name]
    return GraphModel(model.graph, model.derivation, model.rules,
                      replace(model.shape, ratios={**model.shape.ratios, "width": ratio}))


def _particle_a(model, optimizer, h: str, probe: dict, replicas: int, virtual: int):
    """The particle a beside kappa's verdict: per replica, `kappa._run`'s h-Richardson a at V/2, V, 2V (same seeds and
    batches, one 2V draw's leading particles) extrapolated over the widths (`kappa._nested`, linear in the replicas, so
    per replica); its mean and standard error, or the estimator's refusal."""
    rules = {name: rule if name == h else replace(rule, lr=None) for name, rule in model.rules.items()}
    widths, step, atoms = [], None, {}
    try:
        for v in (virtual // 2, virtual, 2 * virtual):
            runs = []
            for r in range(replicas):
                gen = torch.Generator().manual_seed(r)
                batches = [kappa.probe(model.graph, model.shape.base, probe["batch"], probe["seq_len"], probe["data"],
                                       gen) for _ in range(2)]
                runs.append(kappa._run(model, h, rules, optimizer, probe["betas"], v, 2 * virtual, r, probe["data"],
                                       batches, step, atoms))
                step = runs[0].step
            x = torch.tensor([run.row for run in runs], dtype=torch.float64)
            widths.append((4 * x[:, 2] - x[:, 0]) / 3)
    except LimitRefusal as e:
        return {"refused": str(e)}
    a = kappa._nested(lambda m, i: m[i])(torch.stack(widths))
    return {"a": float(a.mean()), "se": float(a.std(unbiased=True) / math.sqrt(len(a)))}


def table(case: str, replicas: int, virtual: int, width: int, seeds: int) -> dict:
    model, optimizer, probe = _load(case)
    exact = first_order_gains(model, optimizer, **probe, replicas=replicas)
    particle = first_steps(model, optimizer, **probe, replicas=replicas, virtual=virtual)
    wide = _at_width(model, width) if width else None
    rows = {}
    for h, found in exact.items():
        row = {"exact": {"a": found.a, "error": found.error, "se": found.se} if isinstance(found, ExactGain)
               else {"refused": found.reason}}
        if isinstance(particle[h], Undetermined):
            row["particle"] = {**_particle_a(model, optimizer, h, probe, replicas, virtual),
                               "kappa refused": particle[h].reason}
        else:
            row["particle"] = {"a": particle[h].a, "se": particle[h].a_se, "kappa": particle[h].kappa}
        if wide is not None:
            try:
                ex = executed(wide, optimizer, h, **probe, seeds=range(seeds))
                row["executed"] = {"a": ex.a, "se": ex.a_se}
            except UnsupportedMeasurementError as e:
                row["executed"] = {"refused": str(e)}
        rows[h] = row
    return {"case": case, "replicas": replicas, "virtual": virtual, "width": width, "seeds": seeds, "groups": rows}


def _cell(entry: dict | None, err: str = "se") -> str:
    if entry is None:
        return "-"
    if "refused" in entry:
        return f"refused: {entry['refused']}"
    se = f" (data se {entry['se']:.2g})" if err == "error" and entry.get("se") else ""
    return f"{entry['a']:.4g} ± {entry[err]:.2g}{se}"


def markdown(result: dict) -> str:
    lines = [f"`{result['case']}`: {result['replicas']} replicas, particle virtual {result['virtual']}, "
             f"executed width {result['width']} over {result['seeds']} seeds", "",
             "| group | exact a | particle a | particle kappa | executed a |", "|---|---|---|---|---|"]
    for h, row in result["groups"].items():
        particle = row["particle"]
        k = ("-" if "refused" in particle else "refused" if "kappa refused" in particle
             else f"{particle['kappa']:.4g}")
        lines.append(f"| {h} | {_cell(row['exact'], err='error')} | {_cell(particle)} | {k} | "
                     f"{_cell(row.get('executed'))} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--replicas", type=int, default=REPLICAS)
    p.add_argument("--virtual", type=int, default=VIRTUAL)
    p.add_argument("--width", type=int, default=256, help="executed width of the first growing dimension; 0 skips")
    p.add_argument("--seeds", type=int, default=32)
    a = p.parse_args()
    result = table(a.case, a.replicas, a.virtual, a.width, a.seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.case}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(markdown(result))


if __name__ == "__main__":
    main()
