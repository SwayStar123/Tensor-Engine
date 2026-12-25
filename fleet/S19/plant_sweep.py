"""F200-S19: plant one wrong coefficient at a time in `validate.conformance`'s run (the shipped `edit_rules` hook) and
record what the shipped gate says: FIRED (`validate.fired`), UNRESOLVED (only in `validate.off`), or SILENT (passes).

Usage: python fleet/S19/plant_sweep.py [mlp|step2|decay] [optimizer]"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from fractions import Fraction

from tensor_engine import Mono, validate
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.model_zoo.models import mlp
from tensor_engine.validate import conformance

OPTS = {"adam": ADAM, "sgd": SGD, "muon": MUON}
KW = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=12)
ALLOWANCE = 0.15        # tests/test_conformance.py MLP_SIZES
FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def shifted(name, quantity, shift, axis="width"):
    def edit(rules):
        rules[name] = replace(rules[name], **{quantity: getattr(rules[name], quantity) + Mono.of(**{axis: shift})})
        return rules
    return edit


def verdict(checks) -> tuple[str, list[str]]:
    failing, unresolved = validate.gate(checks, ALLOWANCE)
    return ("FIRED" if failing else "UNRESOLVED" if unresolved else "SILENT"), failing + unresolved


def main(mode: str, opt_name: str) -> None:
    opt = OPTS[opt_name]
    extra = {"mlp": {}, "step2": {"step": 2}, "decay": {"base_weight_decay": 0.1}}[mode]
    clean = conformance(mlp(), opt, "width", **KW, **extra)
    state, lines = verdict(clean)
    print(f"CLEAN {mode} {opt_name}: {state} rows={sorted({c.quantity for c in clean})} n={len(clean)}", flush=True)
    for line in lines:
        print("   ", line)
    names = sorted({c.name for c in clean if c.quantity == "param"})
    for name in names:
        for quantity in FIELDS:
            for shift in (Fraction(1, 2), Fraction(-1, 2), Fraction(1), Fraction(-1)):
                start = time.time()
                try:
                    checks = conformance(mlp(), opt, "width", **KW, **extra, edit_rules=shifted(name, quantity, shift))
                    state, lines = verdict(checks)
                    first = lines[0][:150] if lines else ""
                except Exception as error:      # a refusal is a loud outcome: recorded as such
                    state, first = "RAISED", f"{type(error).__name__}: {str(error)[:150]}"
                print(f"{state:10s} {name:6s} {quantity:16s} {float(shift):+.1f} [{time.time() - start:.0f}s] {first}",
                      flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mlp", sys.argv[2] if len(sys.argv) > 2 else "adam")
