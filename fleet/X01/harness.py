"""Spelling-invariance harness: derive each spelling's coefficient table and compare within a family."""
from __future__ import annotations

import json
import sys
import time
import traceback
import warnings

import torch

from tensor_engine import ADAM, SGD, derive_for, parameterize, trace

FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
WIDTH_PAIRS = ((8, 16), (16, 32))


def table(build, example, layouts, objective, widths):
    """{optimizer: {param: {field: str}}} plus factors, or {"refused": message}."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = trace(build, example, widths=widths, layouts=layouts, objective=objective)
        out = {}
        for label, optimizer in (("adam", ADAM), ("sgd", SGD)):
            derivation = derive_for(traced.graph, optimizer)
            rules = parameterize(derivation, optimizer)
            out[label] = {name: {f: str(getattr(r, f)) for f in FIELDS} | {"refused": str(bool(r.refused))}
                          for name, r in rules.items()}
            out[label]["__factors__"] = {str(k): str(v) for k, v in sorted(
                (getattr(derivation, "factors", None) or {}).items(), key=str)}
            out[label]["__stated__"] = sorted({s.name for s in derivation.stated})
            out[label]["__numeric__"] = {str(k): str(v) for k, v in sorted(
                (getattr(derivation, "numeric_scales", None) or {}).items(), key=str)}
        return out


def equivalent(a, b, example, width=16):
    torch.manual_seed(0)
    ma = a(width)
    torch.manual_seed(0)
    mb = b(width)
    mb.load_state_dict(ma.state_dict())
    torch.manual_seed(1)
    xa = example(ma)
    with torch.no_grad():
        ya, yb = ma(*xa), mb(*xa)
    return float((ya - yb).abs().max() / (ya.abs().max() + 1e-12))


def run_family(name, spec, only=None):
    spellings, example, layouts, objective = spec["spellings"], spec["example"], spec["layouts"], spec["objective"]
    first = next(iter(spellings.values()))
    results = {}
    for label, build in spellings.items():
        if only and label not in only:
            continue
        entry = {"numeric_rel_diff": equivalent(first, build, example)}
        for widths in WIDTH_PAIRS:
            start = time.time()
            try:
                entry[str(widths)] = table(build, example, layouts, objective, widths)
            except Exception as error:  # a refusal is a legitimate answer; recorded with its type
                entry[str(widths)] = {"refused": f"{type(error).__name__}: {str(error)[:400]}",
                                      "where": traceback.format_exc().strip().splitlines()[-3:]}
            entry[f"seconds{widths}"] = round(time.time() - start, 1)
        results[label] = entry
        print(name, label, {k: ("REFUSED" if "refused" in v else "ok") for k, v in entry.items()
                            if isinstance(v, dict)}, f"numdiff={entry['numeric_rel_diff']:.1e}", flush=True)
    return results


def main():
    from spellings import FAMILIES as first
    from spellings2 import FAMILIES as second
    FAMILIES = first | second
    names = sys.argv[1:] or list(FAMILIES)
    for name in names:
        results = run_family(name, FAMILIES[name])
        with open(f"{sys.path[0]}/out/{name}.json", "w") as handle:
            json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
