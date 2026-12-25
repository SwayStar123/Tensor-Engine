"""Per run of the chosen cases: the case's own design against the chosen one (`design.plan`): verdicts, seconds and
power against a planted fault, analytic (each row tilted by SHIFT, `harness.planted`) and executed (the case's
primitive's forward rule raised by axis^1/2, derived and measured afresh). Writes one JSON per run under
results/generic_conformance/ (gitignored)."""
from __future__ import annotations

import json
import multiprocessing
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import torch

from tensor_engine.exponents import Mono
from tensor_engine.primitives import PRIMITIVES

from experiments.generic_conformance import design, harness

OUT = Path(__file__).resolve().parents[2] / "results" / "generic_conformance"
CASES = ("zero", "mix", "shortconv", "scan", "dropout", "score_bias", "stream_map", "keymask", "sink_softmax", "pool")


@contextmanager
def shifted_forward(kind: str, axis: str):
    """``kind``'s forward rule raised by axis^1/2 (tests/plants/validate.py's mutated rule)."""
    primitive, shift = PRIMITIVES[kind], Mono.of(**{axis: Fraction(1, 2)})
    original = primitive.forward

    def forward(*args, **kwargs):
        terms = original(*args, **kwargs)
        return [None if t is None else t + shift for t in terms] if isinstance(terms, list) else terms + shift
    vars(primitive)["forward"] = forward
    try:
        yield
    finally:
        del vars(primitive)["forward"]


def mutant(kind: str, axis: str, opt: str, ratios: tuple, seeds: int) -> dict:
    """The run under the mutated rule: detected if it raises or any row fails."""
    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        with shifted_forward(kind, axis):
            found = harness.run(kind, axis, opt, harness.Design(tuple(ratios), seeds), derive=harness.derive)
    except Exception as error:
        return {"detected": True, "how": f"raised {type(error).__name__}: {str(error)[:120]}",
                "seconds": time.perf_counter() - start}
    failing = [f"{r.quantity} {r.name}" for r in found.rows if r.status == "fail"]
    return {"detected": bool(failing), "how": failing[:6], "seconds": time.perf_counter() - start,
            "statuses": sorted({r.status for r in found.rows})}


def record(found: harness.Run) -> dict:
    out = asdict(found)
    out["slope_var"] = {" ".join(k): v for k, v in found.slope_var.items()}
    out["log_var"] = {" ".join(k): v for k, v in found.log_var.items()}
    return out


def compare(kind: str, axis: str, opt: str) -> dict:
    torch.set_num_threads(1)
    case = harness.conformance_cases()[kind]
    own = harness.case_design(case)
    baseline = harness.run(kind, axis, opt, own)
    planned = design.plan(kind, axis, opt)
    chosen = planned.final.design
    with multiprocessing.get_context("spawn").Pool(1) as pool:      # a fresh process: no memo of the shipped rule
        mutants = {name: pool.apply(mutant, (kind, axis, opt, d.ratios, d.seeds))
                   for name, d in (("baseline", own), ("planned", chosen))}
    return {"kind": kind, "axis": axis, "opt": opt, "allowance": case.allowance,
            "baseline": record(baseline), "planned": record(planned.final),
            "rounds": [asdict(r.design) | {"seconds": r.total} for r in planned.runs],
            "pilot": asdict(planned.pilot.design) | {"seconds": planned.pilot.total},
            "crossed": {str(k): sorted(map(" ".join, v)) for k, v in planned.crossed.items()},
            "predicted": {str(k): v for k, v in planned.predicted.items()},
            "planned_seconds": planned.seconds, "merged_seconds": planned.merged_seconds,
            "worst_case_seeds": {str(d.ratios): design.worst_case_seeds(d.ratios, case.allowance, r.level)
                                 for d, r in ((own, baseline), (chosen, planned.final))},
            "mutants": mutants}


def main(kinds) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in kinds or CASES:
        case = harness.conformance_cases()[kind]
        for axis in case.axes:
            for opt in case.optimizers:
                path = OUT / f"{kind}-{axis}-{opt}.json"
                if not path.exists():
                    path.write_text(json.dumps(compare(kind, axis, opt), indent=1, default=str))
                    print(path.name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
