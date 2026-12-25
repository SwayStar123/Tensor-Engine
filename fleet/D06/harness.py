"""F200-D06 probe harness: trace -> derive -> parameterize -> (optional) cheap conformance row."""
import sys
import traceback
import warnings

import torch
from torch import nn

from tensor_engine.assumptions import DataLaw
from tensor_engine import ADAM, MSE, SGD, derive_for, format_table, parameterize, trace, validate

warnings.simplefilter("ignore")
OPTS = {"adam": ADAM, "sgd": SGD}


def short(e: BaseException) -> str:
    return f"{type(e).__name__}: {' '.join(str(e).split())[:420]}"


def coeffs(rules):
    return {name: {f: str(getattr(r, f)) for f in ("multiplier", "init_std", "lr", "eps")} for name, r in rules.items()}


def run(label, build, example, layouts, *, objective=MSE, widths=(4, 8), axes=None, opt="adam", conf=True, seeds=2):
    print(f"\n=== {label} [{opt}]", flush=True)
    optimizer = OPTS[opt]
    try:
        traced = trace(build, example, widths=widths, layouts=layouts, objective=objective, axes=axes)
        derivation = derive_for(traced.graph, optimizer)
        rules = parameterize(derivation, optimizer)
    except Exception as e:
        print("REFUSED", short(e))
        return None
    print("ANSWERED aliases=", dict(traced.aliases), "unused=", traced.unused, "factors=", {k: str(v) for k, v in dict(derivation.factors).items()})
    for name, c in coeffs(rules).items():
        print(f"  {name:28s} {c}")
    if conf:
        try:
            result = validate.module_conformance(build, example, traced, derivation, rules, optimizer, seeds=seeds,
                                                 allow_unobservable=True,
                                                 data_law=DataLaw(gaussian_target_rms=1.0))
            for axis, checks in result.items():
                failing, unresolved = validate.gate(checks, validate.SMALL_SIZES)
                print(f"  CONF {axis}: {len(checks)} checks, {len(failing)} failing, {len(unresolved)} unresolved")
                for line in failing:
                    print("    FAIL", line[:300])
            print("  unobservable:", [str(u)[:110] for u in result.unobservable][:6])
        except Exception as e:
            print("  CONF REFUSED", short(e))
    return traced, derivation, rules


if __name__ == "__main__":
    import importlib
    module = importlib.import_module(sys.argv[1])
    for case in getattr(module, 'CASES2' if '--two' in sys.argv else 'CASES'):
        keys = [key for key in sys.argv[2:] if not key.startswith("--")]
        if keys and not any(key in case["label"] for key in keys):
            continue
        try:
            run(**{**case, **({"conf": False} if "--noconf" in sys.argv else {})})
        except Exception:
            traceback.print_exc()
