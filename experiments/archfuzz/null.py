"""The referee's calibration: its band and false-positive rate on a null, and its power on planted controls.

    python -m experiments.archfuzz.null --out results/archfuzz/null [--controls results/archfuzz/master]

Null: the model zoo's plain modules (`model_zoo.torch_models`, whose conformance the repository's tests assert), at the
fuzzer's sizes, under every optimizer. Llama is left out: its RoPE miss along width is a listed known miss
(`tests/known_misses.py`). Runs alternate between a calibration and a held-out half. The band is the 1 - ALPHA quantile
of the calibration half's run excesses (`gate.run_excess`), never below the engine's stated finite-size allowance
(`validate.SMALL_SIZES`); the false-positive rate is the held-out half's misses at that band.
Controls: a rule exponent of a module that passed, moved by half a power or a whole one along one axis (`plant`); the
referee fires if it reports a miss. A moved exponent the measured tensors do not identify at these sizes (a summand
that does not lead) does not fire: the rate is the referee's power, reported per field and size.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from experiments.fuzz.gate import clopper_pearson
from tensor_engine import Mono, derive_for, parameterize, trace
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP
from tensor_engine.validate import SMALL_SIZES

from . import gate, run, synth

WIDTHS, DEPTHS = (2, 4, 8), (2, 4, 8)       # ratios of the traced bases below
TOKENS = lambda model: (torch.randint(0, 64, (4, 8)),)      # noqa: E731
IMAGES = lambda model: (torch.randn(4, 3, 8, 8),)           # noqa: E731


def _mlp(d_in: int, d_out: int) -> synth.Case:
    return synth.Case(lambda width: MLP(width, d_in, d_out), lambda model: (torch.randn(8, d_in),), {"x": "BF"},
                      {"width": (16, 32)}, {"width": WIDTHS})


def _gpt(depth: bool, **options) -> synth.Case:
    axes = {"width": (16, 32)} | ({"depth": (1, 2)} if depth else {})
    return synth.Case(lambda width, depth=2: GPT(width, n_layer=depth, block_size=8, **options), TOKENS, {"idx": "BT"},
                      axes, {"width": WIDTHS} | ({"depth": DEPTHS} if depth else {}))


CASES = {
    "mlp": _mlp(32, 10),
    "mlp_narrow_ends": _mlp(8, 4),
    "gpt": _gpt(False),
    "gpt_depth": _gpt(True),
    "gpt_tied": _gpt(False, tied=True),
    "gpt_head8": _gpt(False, head_dim=8),
    "cnn": synth.Case(lambda width: CNN(width), IMAGES, {"x": "BCHW"}, {"width": (16, 32)}, {"width": WIDTHS}),
}


def null_runs() -> list[dict]:
    """Every null run's excess (the pilot, confirmation and scale-up measured unconditionally); a run the measurement
    refuses is listed with its refusal and joins no half."""
    rows, measured = [], 0
    for name, case in CASES.items():
        traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
        for optimizer, descriptor in gate.OPTIMIZERS.items():
            derivation = derive_for(traced.graph, descriptor)
            rules = parameterize(derivation, descriptor)
            try:
                looks = [gate.measure(case, traced, derivation, rules, descriptor, seeds=seeds, first_seed=first,
                                      scale=scale)
                         for seeds, first, scale in ((gate.PILOT, 0, 1), (gate.CONFIRM, gate.PILOT, 1),
                                                     (gate.CONFIRM, gate.PILOT + gate.CONFIRM, gate.SCALE_UP))]
            except run.REFUSALS as refusal:
                rows.append({"case": name, "optimizer": optimizer, "refusal": run.error_signature("measure", refusal)[1]})
                continue
            rows.append({"case": name, "optimizer": optimizer, "excess": gate.run_excess(*looks),
                         "half": ("calibration", "held_out")[measured % 2]})
            measured += 1
            print(rows[-1], flush=True)
    return rows


def calibrate(rows: list[dict]) -> dict:
    """The band from the calibration half and the held-out half's false-positive rate at it."""
    excesses = {half: [r["excess"] for r in rows if r.get("half") == half] for half in ("calibration", "held_out")}
    quantile = float(np.quantile(excesses["calibration"], 1 - gate.ALPHA, method="higher"))
    band = max(SMALL_SIZES, math.ceil(quantile / gate.BAND_STEP - 1e-9) * gate.BAND_STEP)
    false = sum(e > band for e in excesses["held_out"])
    return {"band": band, "calibration_quantile": quantile, "calibration_runs": len(excesses["calibration"]),
            "false_positives": false, "held_out_runs": len(excesses["held_out"]),
            "fpr_cp": clopper_pearson(false, len(excesses["held_out"]))}


SHIFTS = (Fraction(1, 2), Fraction(-1, 2), Fraction(1), Fraction(-1))
FIELDS = ("lr", "init_std")


def plant(rules: dict, axes, rng: random.Random):
    """A control: (description, edit) moving one stepped parameter's ``lr`` or ``init_std`` exponent by one of
    `SHIFTS` along one axis; None if no rule has a monomial there."""
    field, axis, shift = rng.choice(FIELDS), rng.choice(sorted(axes)), rng.choice(SHIFTS)
    names = sorted(n for n, r in rules.items() if isinstance(r.lr, Mono) and isinstance(getattr(r, field), Mono))
    if not names:
        return None
    name = rng.choice(names)

    def edit(rendered):
        rendered[name] = replace(rendered[name], **{field: getattr(rendered[name], field) + Mono.of(**{axis: shift})})
        return rendered
    return {"param": name, "field": field, "axis": axis, "shift": str(shift)}, edit


def control(record: dict, optimizer: str) -> dict | None:
    """Plant one control in a module that passed under ``optimizer`` and referee it on fresh seeds."""
    rng = random.Random(f"{record['seed']}:{optimizer}")
    _, (case, traced) = run.model(synth.from_json(record["spec"]))
    descriptor = gate.OPTIMIZERS[optimizer]
    planted = plant(parameterize(derive_for(traced.graph, descriptor), descriptor), traced.build_axes, rng)
    if planted is None:
        return None
    what, edit = planted
    result = run.optimizer_outcome(case, traced, optimizer, edit=edit, first_seed=1000)
    return what | {"seed": record["seed"], "optimizer": optimizer, "kind": result["kind"],
                   "findings": result.get("findings", [result.get("detail")])}


def controls(records: list[dict], count: int) -> list[dict]:
    """Controls in the first ``count`` (module, optimizer) runs that passed, optimizers taken in turn."""
    names, rows = list(gate.OPTIMIZERS), []
    passed = (r for r in records if r["model"]["kind"] == "ok")
    for i, record in enumerate(passed):
        if len(rows) == count:
            break
        optimizer = names[i % len(names)]
        if record["optimizers"][optimizer]["kind"] == "pass" and (row := control(record, optimizer)) is not None:
            rows.append(row)
    return rows


def power(rows: list[dict]) -> dict:
    """The rate at which planted controls are reported as misses, per field and size of the shift."""
    cells = {}
    for field in FIELDS:
        for size in sorted({abs(s) for s in SHIFTS}):
            selected = [r for r in rows if r["field"] == field and abs(Fraction(r["shift"])) == size]
            fired = sum(r["kind"] == "miss" for r in selected)
            cells[f"{field} +-{size}"] = {"fired": fired, "n": len(selected),
                                          "cp": clopper_pearson(fired, len(selected)) if selected else None}
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", type=Path, help="a fuzz run's directory: plant controls in its passing modules")
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.controls is None:
        rows = null_runs()
        report = {"runs": rows, "calibration": calibrate(rows)}
        name = "null.json"
    else:
        rows = controls(run.read(args.controls), args.count)
        report = {"controls": rows, "power": power(rows)}
        name = "controls.json"
    (args.out / name).write_text(json.dumps(report, indent=1))
    print(json.dumps(report[("calibration", "power")[args.controls is not None]], indent=1))
