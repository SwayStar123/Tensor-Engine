"""Conformance coverage map: every emitted coefficient of a model with its verdict per axis (`tensor_engine.coverage`)
from `validate.confirmed` (a pilot sizing a fixed confirmation run), with each cell's evidence.

python -m experiments.conformance_coverage [--case NAME ...] [--cases DIR] [--pilot-seeds S] [--max-seeds N]
    [--out DIR]
python -m experiments.conformance_coverage --unchecked DIR COMMIT   (Markdown: each unchecked cell of DIR's map, by
    case, coefficient, axis and reason, the map's commit named)

Cases: the zoo's torch models, the DeepSeek-V4.1 replica, and every directory of ``--cases`` holding a blind-wave case
(``model.py`` with ``Model``; ``engine_case.py`` with ``freeze()`` and ``example``). One JSON per case in ``--out``.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize, trace, validate
from tensor_engine.coverage import counts
from tensor_engine.model_zoo import torch_models as zoo

@dataclass
class Case:
    name: str
    build: Callable
    example: Callable
    freeze: Callable        # (optimizer=ADAM) -> (traced, derivation, rules, optimizer)
    seq_len: Callable = lambda: None    # a unit gauge's (`validate.module_conformance`)


def _zoo(name, build, example, layouts, axes):
    def freeze(optimizer=ADAM):
        traced = trace(build, example, None, layouts, axes=axes)
        derivation = derive_for(traced.graph, optimizer)
        return traced, derivation, parameterize(derivation, optimizer), optimizer
    return Case(name, build, example, freeze)


def _tokens(vocab, seq):
    return lambda model: (torch.randint(0, vocab, (2, seq)),)


def zoo_cases() -> list[Case]:
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS["deepseek_v41"]
    return [
        _zoo("zoo_mlp", lambda width: zoo.MLP(width), lambda m: (torch.randn(8, 32),), {"x": "BF"},
             {"width": (16, 32)}),
        _zoo("zoo_gpt", lambda width, depth: zoo.GPT(width, n_layer=depth, block_size=8), _tokens(64, 8),
             {"idx": "BT"}, {"width": (16, 32), "depth": (1, 2)}),
        _zoo("zoo_llama", lambda width, depth: zoo.Llama(width, n_layer=depth, block_size=8), _tokens(64, 8),
             {"idx": "BT"}, {"width": (32, 64), "depth": (1, 2)}),
        _zoo("zoo_cnn", lambda width: zoo.CNN(width), lambda m: (torch.randn(2, 3, 8, 8),), {"x": "BCHW"},
             {"width": (16, 32)}),
        _zoo("deepseek_v41", lambda **kw: rep.build(**kw), _tokens(256, rep.seq), {"idx": "BT"}, rep.trace_axes),
    ]


def _blind(folder: Path) -> Case:
    """A blind-wave case: its ``engine_case.freeze()``, measured on the build and example its own `trace` call took."""
    traced_with = {}

    def recording(build, example, *args, **kwargs):
        traced_with.update(build=build, example=example)
        return trace(build, example, *args, **kwargs)

    def freeze():
        sys.path.insert(0, str(folder))     # kept: a case may import its siblings later
        for module in ("model", "engine_case"):
            sys.modules.pop(module, None)
        case = importlib.import_module("engine_case")
        case.trace = recording
        frozen = case.freeze()
        return frozen["traced"], frozen["derivation"], frozen["rules"], frozen["optimizer"]
    return Case(folder.name, lambda *a, **kw: traced_with["build"](*a, **kw),
                lambda model: traced_with["example"](model), freeze,
                lambda: getattr(sys.modules["model"], "SEQ", None))


def blind_cases(root: Path) -> list[Case]:
    return [_blind(p) for p in sorted(root.iterdir())
            if (p / "engine_case.py").is_file() and (p / "model.py").is_file()]


def run(case: Case, pilot_seeds: int, max_seeds: int) -> dict:
    traced, derivation, rules, optimizer = case.freeze()
    found = validate.verify_traced(case.build, case.example, traced, derivation, rules, optimizer,
                                   pilot_seeds=pilot_seeds, max_seeds=max_seeds, seq_len=case.seq_len())
    return {"case": case.name, "axes": list(traced.build_axes), "pilot_seeds": pilot_seeds, "seeds": found.seeds,
            "refused": found.refused,
            # the default call (no ``allow_unobservable``) refuses a module with unobservable quantities
            "default_refuses": bool(found.result and found.result.unobservable),
            "counts": {s.value: n for s, n in counts(found.cells).items()},
            "cells": {p: {c: {a: {"status": cell.status.value, "reason": cell.reason, "checks": list(cell.checks),
                                  "regime": cell.regime}
                              for a, cell in by_axis.items()} for c, by_axis in by_coef.items()}
                      for p, by_coef in found.cells.items()}}


def unchecked(folder: Path, commit: str) -> str:
    """Every unchecked cell of the map in ``folder`` measured at ``commit``: one row per case, coefficient, axis and
    reason, with its parameters."""
    rows = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        for name, by_coef in report.get("cells", {}).items():
            for coefficient, by_axis in by_coef.items():
                for axis, cell in by_axis.items():
                    if cell["status"] == "unchecked":     # its own name read as "it", so reasons group
                        reason = cell["reason"].replace(f" {name}:", " it:")
                        rows.setdefault((report["case"], coefficient, axis, reason), []).append(name)
    lines = [f"# Unchecked coverage cells at {commit}", "",
             f"`experiments/conformance_coverage.py` at {commit}: {sum(map(len, rows.values()))} cells.", "",
             "| case | coefficient | axis | reason | parameters |", "|---|---|---|---|---|"]
    lines += [f"| {case} | {coefficient} | {axis} | {reason.replace('|', '/')} | {', '.join(f'`{n}`' for n in names)} |"
              for (case, coefficient, axis, reason), names in rows.items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unchecked", nargs=2, metavar=("DIR", "COMMIT"), help="print the unchecked cells' report")
    parser.add_argument("--case", action="append", help="run only these cases")
    parser.add_argument("--cases", type=Path, help="a directory of blind-wave case directories")
    parser.add_argument("--pilot-seeds", type=int, default=4)
    parser.add_argument("--max-seeds", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("runs/coverage"))
    args = parser.parse_args(argv)
    if args.unchecked:
        print(unchecked(Path(args.unchecked[0]), args.unchecked[1]), end="")
        return
    torch.set_num_threads(2)
    cases = zoo_cases() + (blind_cases(args.cases) if args.cases else [])
    if args.case:
        cases = [c for c in cases if c.name in args.case]
    args.out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        try:
            report = run(case, args.pilot_seeds, args.max_seeds)
        except Exception as error:
            report = {"case": case.name, "error": f"{type(error).__name__}: {error}"}
            traceback.print_exc()
        (args.out / f"{case.name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(case.name, report.get("counts", report.get("error")), flush=True)


if __name__ == "__main__":
    main()
