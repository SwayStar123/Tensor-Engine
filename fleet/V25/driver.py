"""Plant n^(+-1/2) width errors, one (role, coefficient) class at a time, into the emitted rules and run the shipped
module conformance (`validate.module_conformance`, then `coverage.coverage`). One JSON line per run."""
import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from fractions import Fraction

import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize, trace
from tensor_engine.coverage import coverage
from tensor_engine.sde import Undetermined
from tensor_engine.validate import SMALL_SIZES, gate, module_conformance
from fleet.V25.models import MODELS

COEFFS = ("init_std", "multiplier", "lr", "eps", "weight_decay")
ROLE_FIELDS = ("position", "side", "fan_in", "fan_out", "vector", "input")


def role_class(rule) -> str:
    """The parameter's structural role, coarsened from `ParamRole.role_key` (no names)."""
    fields = dict(item.split(":", 1) for item in rule.role.role_key if item.split(":", 1)[0] in ROLE_FIELDS)
    return ",".join(f"{k}={fields[k]}" for k in ROLE_FIELDS if k in fields)


def setup(name):
    build, example, layouts = MODELS[name]
    traced = trace(build, example, None, layouts, axes={"width": (16, 32)})
    derivation = derive_for(traced.graph, ADAM)
    return build, example, traced, derivation, parameterize(derivation, ADAM)


def run(case, rules, seeds):
    build, example, traced, derivation, _ = case
    result = module_conformance(build, example, traced, derivation, rules, ADAM, ratios=(1, 2, 4), seeds=seeds,
                                allow_unobservable=True)
    failing, unresolved = gate(result["width"], SMALL_SIZES, result.level)
    cells = coverage(derivation, rules, result, traced.build_axes)
    return failing, unresolved, cells


def plant(rules, params, coefficient, sign):
    shift = Mono.of(width=Fraction(sign, 2))
    return {**rules, **{p: replace(rules[p], **{coefficient: getattr(rules[p], coefficient) + shift}) for p in params}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--only", help="comma list of role-class indices")
    ap.add_argument("--clean-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    case = setup(args.model)
    rules = case[4]
    groups = {}
    for p, r in rules.items():
        if not r.refused:
            groups.setdefault(role_class(r), []).append(p)
    t = time.time()
    clean_fail, clean_unres, clean_cells = run(case, rules, args.seeds)
    print(json.dumps({"model": args.model, "kind": "clean", "seeds": args.seeds, "secs": round(time.time() - t),
                      "failing": clean_fail, "unresolved": len(clean_unres),
                      "groups": {i: [c, ps] for i, (c, ps) in enumerate(groups.items())},
                      "cells": {p: {c: v["width"].status.value for c, v in cs.items() if "width" in v}
                                for p, cs in clean_cells.items()}}), flush=True)
    if args.clean_only:
        return
    only = None if args.only is None else {int(i) for i in args.only.split(",")}
    for i, (cls, params) in enumerate(groups.items()):
        if only is not None and i not in only:
            continue
        for coefficient in COEFFS:
            valued = [p for p in params if isinstance(getattr(rules[p], coefficient), Mono)]
            if not valued:
                print(json.dumps({"model": args.model, "kind": "skip", "class": cls, "coefficient": coefficient,
                                  "why": "no monomial value (zero init / envelope / undetermined / None)"}), flush=True)
                continue
            for sign in (1, -1):
                t = time.time()
                planted = plant(rules, valued, coefficient, sign)
                try:
                    failing, unres, cells = run(case, planted, args.seeds)
                except Exception as error:  # a refusal is a detection too: record it
                    print(json.dumps({"model": args.model, "kind": "plant", "class": cls, "params": valued,
                                      "coefficient": coefficient, "sign": sign,
                                      "error": f"{type(error).__name__}: {str(error)[:300]}"}), flush=True)
                    continue
                new = sorted(set(failing) - set(clean_fail))
                status = {p: cells[p][coefficient]["width"].status.value for p in valued}
                print(json.dumps({"model": args.model, "kind": "plant", "class": cls, "params": valued,
                                  "coefficient": coefficient, "sign": sign, "secs": round(time.time() - t),
                                  "new_failing": new, "cell": status}), flush=True)


if __name__ == "__main__":
    main()
